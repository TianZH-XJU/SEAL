"""Phase III WP4/WP5: GDN-340M four-arm end-to-end runtime harness.

Arms:
  A0 two_pass + torch conv + eager
  A1 fused + torch conv + eager
  A2 fused + fused conv + eager
  A3 fused + fused conv + CUDA Graph

Aligned protocol: canonical prefill 127 tokens, 128th prompt token as first
decode input, 16 greedy decode steps. All arms start from the same canonical cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch

if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
    raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0")

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "triadic-gdn-inference" / "src" / "models",
          ROOT / "triadic-gdn-inference" / "src" / "kernels",
          ROOT / "triadic-gdn-inference" / "scripts",
          ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention",
          ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"):
    if str(p) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(p))

from gdn340m_adapter import load_gdn340m  # noqa: E402
from gdn340m_arena import GDN340MArenaSession  # noqa: E402
from p8_gdn340m_canonical_prefill import canonical_prefill  # noqa: E402

ARMS = {
    "baseline_two_pass": ("two_pass", False),
    "fused_eager": ("fused", False),
    "fused_conv_eager": ("fused", True),
    "graph_fused_conv": ("fused", True),
}


def sha_tensor(t: torch.Tensor) -> str:
    a = t.detach().float().cpu().contiguous()
    return hashlib.sha256(a.numpy().tobytes()).hexdigest()


def state_digest(sess: GDN340MArenaSession) -> tuple[str, bool]:
    parts = []
    finite = True
    for i in range(len(sess.gpt.transformer.h)):
        buf = sess.arena.get_layer(i)
        S = buf.S.detach().float()
        C = buf.conv_hist.detach().float()
        finite = finite and bool(torch.isfinite(S).all().item() and torch.isfinite(C).all().item())
        parts.append(torch.stack([S.norm(), S.mean(), S.max(), S.min(),
                                  C.norm(), C.mean(), C.max(), C.min()]))
    return sha_tensor(torch.cat(parts)), finite


def capture(sess, cache, static):
    with torch.no_grad():
        for _ in range(3):
            sess.decode_step(static)
    torch.cuda.synchronize()
    sess.load_cache(cache)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gout = sess.decode_step(static)
    torch.cuda.synchronize()
    sess.load_cache(cache)
    return g, gout


def run_arm(gpt, cache, arm, first_token, n_tokens, seed):
    mode, fused_conv = ARMS[arm]
    sess = GDN340MArenaSession(gpt, device="cuda", decode_mode=mode, use_fused_conv=fused_conv)
    sess.load_cache(cache)
    # Equal pre-timed work for every arm: 3 base warmup steps plus 3 more
    # (capture warmup for the graph arm, extra warmup for eager arms).
    static = torch.tensor([[first_token]], dtype=torch.long, device=sess.device)
    with torch.no_grad():
        for _ in range(3):
            sess.decode_step(static)
    torch.cuda.synchronize()
    use_graph = arm == "graph_fused_conv"
    if use_graph:
        g, gout = capture(sess, cache, static)
    else:
        with torch.no_grad():
            for _ in range(3):
                sess.decode_step(static)
        torch.cuda.synchronize()
        g = gout = None
    sess.load_cache(cache)
    cur = first_token
    wall, gpu, gen = [], [], []
    first_logits = None
    first_sha = None
    chain = [state_digest(sess)[0]]
    all_steps_finite = True
    with torch.no_grad():
        for step in range(n_tokens):
            t0 = time.perf_counter()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            static.fill_(cur)
            if use_graph:
                g.replay()
                logits = gout
            else:
                logits = sess.decode_step(static)
            nxt = logits.argmax(dim=-1)
            e_ev.record()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            all_steps_finite = all_steps_finite and bool(torch.isfinite(logits).all().item())
            cur = int(nxt.item())
            gen.append(cur)
            wall.append((t1 - t0) * 1000.0)
            gpu.append(s_ev.elapsed_time(e_ev))
            if first_logits is None:
                first_logits = logits.detach().clone()
                first_sha = sha_tensor(first_logits)
            sd, sf = state_digest(sess)
            all_steps_finite = all_steps_finite and sf
            chain.append(sd)
    wall.sort(); gpu.sort()
    out = {
        "arm": arm,
        "decode_wall_ms_per_token": wall[len(wall) // 2],
        "decode_gpu_ms_per_token": gpu[len(gpu) // 2],
        "wall_ms_all": wall,
        "gpu_ms_all": gpu,
        "generated": gen,
        "first_logit_sha256": first_sha,
        "state_chain": chain,
        "pointer_stable": sess.arena.pointer_stable(),
        "logits_finite": bool(torch.isfinite(first_logits).all().item()),
        "all_steps_finite": bool(all_steps_finite),
        "graph_capture": bool(use_graph),
    }
    del sess
    torch.cuda.empty_cache()
    return out


def bootstrap_median_ci(vals, n_boot=10000, seed=20261205):
    rng = random.Random(seed)
    s = []
    for _ in range(n_boot):
        x = sorted(rng.choice(vals) for _ in vals)
        s.append(x[len(x) // 2] if len(x) % 2 else 0.5 * (x[len(x) // 2 - 1] + x[len(x) // 2]))
    s.sort()
    x = sorted(vals)
    med = x[len(x) // 2] if len(x) % 2 else 0.5 * (x[len(x) // 2 - 1] + x[len(x) // 2])
    return {"median": med, "ci_lower": s[int(0.025 * n_boot)],
            "ci_upper": s[int(0.975 * n_boot)], "n_bootstrap": n_boot,
            "n_samples": len(vals)}


def bootstrap_geo_ci(vals, n_boot=10000, seed=20261205):
    logs = [math.log(v) for v in vals]
    geo = math.exp(sum(logs) / len(logs))
    rng = random.Random(seed)
    s = []
    for _ in range(n_boot):
        x = [rng.choice(logs) for _ in logs]
        s.append(math.exp(sum(x) / len(x)))
    s.sort()
    return {"geometric_mean": geo, "ci_lower": s[int(0.025 * n_boot)],
            "ci_upper": s[int(0.975 * n_boot)], "n_bootstrap": n_boot,
            "n_samples": len(vals)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference/checkpoints/gdn340m/model.safetensors")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20266802, 20266852)))
    ap.add_argument("--n-tokens", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    gpt, cfg = load_gdn340m(args.ckpt.parent)
    gpt = gpt.to("cuda").eval()
    results = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        prompt = torch.randint(0, 32000, (1, 128), device="cuda")
        pre_logits, cache = canonical_prefill(gpt, prompt[:, :-1], torch.device("cuda"))
        first_token = int(prompt[0, -1].item())
        order = list(ARMS)
        random.Random(seed).shuffle(order)
        per = {"seed": seed, "arm_order": order, "first_token": first_token}
        for arm in order:
            r = run_arm(gpt, cache, arm, first_token, args.n_tokens, seed)
            per[arm] = r
            print(f"[P8] seed={seed} {arm} {r['decode_wall_ms_per_token']:.2f}ms "
                  f"ptr={r['pointer_stable']}", flush=True)
        base = per["baseline_two_pass"]
        per["ratios"] = {a: base["decode_wall_ms_per_token"] / per[a]["decode_wall_ms_per_token"]
                         for a in ARMS}
        per["correctness_graph_vs_conv"] = {
            "tokens": per["graph_fused_conv"]["generated"] == per["fused_conv_eager"]["generated"],
            "state_chain": per["graph_fused_conv"]["state_chain"] == per["fused_conv_eager"]["state_chain"],
            "first_logit_sha": per["graph_fused_conv"]["first_logit_sha256"] == per["fused_conv_eager"]["first_logit_sha256"],
        }
        results.append(per)
        del cache
        torch.cuda.empty_cache()

    agg = {}
    med = {}
    for arm in ARMS:
        vals = [r["ratios"][arm] for r in results]
        agg[arm] = bootstrap_geo_ci(vals)
        med[arm] = bootstrap_median_ci(vals)
    out = {
        "schema": "phase_iii_gdn340m_four_arm_v1",
        "metadata": {
            "ckpt": str(args.ckpt),
            "ckpt_sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
            "seeds": args.seeds, "n_tokens": args.n_tokens,
            "protocol": "aligned 127 prefill + 128th prompt token first decode + 16 decode",
            "metric": "decode TPOT, prefill excluded; canonical prefill shared by all arms",
            "warmup_steps_per_arm": 6,
            "static_input": True,
            "elapsed_s": time.time() - t0,
        },
        "results": results,
        "aggregate": {
            "decode_tpot_ratio_vs_baseline": agg,
            "median_ratio_vs_baseline": med,
            "correctness_graph_vs_conv_all": all(
                all(r["correctness_graph_vs_conv"].values()) for r in results),
            "n_seeds": len(results),
        },
        "n_seeds_completed": len(results),
        "peak_memory_mib": torch.cuda.max_memory_allocated() // (1024 ** 2),
        "exit_code": 0,
    }
    out["pass"] = bool(
        out["aggregate"]["correctness_graph_vs_conv_all"]
        and all(r[a]["pointer_stable"] and r[a]["logits_finite"] and r[a]["all_steps_finite"]
                for r in results for a in ARMS)
    )
    if not out["pass"]:
        out["exit_code"] = 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"aggregate": agg, "correctness": out["aggregate"]["correctness_graph_vs_conv_all"],
                      "peak_memory_mib": out["peak_memory_mib"], "pass": out["pass"]}, indent=2))
    return out["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
