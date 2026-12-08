"""Phase III WP3: GDN-340M multi-step Graph vs eager full-state correctness.

For 5 independent prompts/seeds:
- canonical prefill once;
- graph session captures one decode step;
- graph and fused-conv eager sessions replay 16 greedy steps from the same cache;
- compare full logits and full 24-layer S/conv_hist at steps 1/2/4/8/16.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
from p8_gdn340m_canonical_prefill import canonical_prefill, combined_state_sha  # noqa: E402

CAPTURE_STEPS = (1, 2, 4, 8, 16)


def sha_tensor(t: torch.Tensor) -> str:
    a = t.detach().float().cpu().contiguous()
    return hashlib.sha256(a.numpy().tobytes()).hexdigest()


def cmp(a: torch.Tensor, b: torch.Tensor) -> dict:
    a32, b32 = a.float(), b.float()
    d = a32 - b32
    return {
        "rel_l2": torch.linalg.vector_norm(d).item() / torch.linalg.vector_norm(b32).clamp_min(1e-12).item(),
        "max_abs": d.abs().max().item(),
        "sha_equal": sha_tensor(a32) == sha_tensor(b32),
        "top1_agree": bool(torch.equal(a32.argmax(-1), b32.argmax(-1))),
    }


def snapshot(sess: GDN340MArenaSession) -> dict:
    layers = []
    for i in range(len(sess.gpt.transformer.h)):
        buf = sess.arena.get_layer(i)
        S = buf.S.detach().float().cpu().clone()
        C = buf.conv_hist.detach().float().cpu().clone()
        layers.append({"layer": i, "S": S, "C": C,
                       "S_sha256": sha_tensor(S), "C_sha256": sha_tensor(C)})
    return {"layers": layers}


def compare_snapshots(g: dict, e: dict) -> dict:
    rows = []
    for gl, el in zip(g["state"]["layers"], e["state"]["layers"]):
        rows.append({"layer": gl["layer"], "S": cmp(gl["S"], el["S"]),
                     "C": cmp(gl["C"], el["C"])})
    logits_cmp = cmp(g["logits"], e["logits"])
    return {
        "logits": logits_cmp,
        "layers": rows,
        "all_logits_sha_equal": logits_cmp["sha_equal"],
        "all_S_sha_equal": all(r["S"]["sha_equal"] for r in rows),
        "all_C_sha_equal": all(r["C"]["sha_equal"] for r in rows),
        "max_logits_rel_l2": logits_cmp["rel_l2"],
        "max_S_rel_l2": max(r["S"]["rel_l2"] for r in rows),
        "max_C_rel_l2": max(r["C"]["rel_l2"] for r in rows),
    }


def capture_one_step(sess, cache, token):
    static = torch.tensor([[token]], dtype=torch.long, device=sess.device)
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
    return g, gout, static


def run_graph(sess, cache, g, gout, static, first_token, n_tokens):
    sess.load_cache(cache)
    cur = first_token
    snaps = {}
    tokens = []
    with torch.no_grad():
        for step in range(1, n_tokens + 1):
            static.fill_(cur)
            g.replay()
            torch.cuda.synchronize()
            logits = gout.clone()
            cur = int(logits.argmax(dim=-1).item())
            tokens.append(cur)
            if step in CAPTURE_STEPS:
                snaps[step] = {"logits": logits.float().cpu().clone(), "state": snapshot(sess)}
    return tokens, snaps


def run_eager(sess, cache, first_token, n_tokens):
    sess.load_cache(cache)
    cur = first_token
    snaps = {}
    tokens = []
    with torch.no_grad():
        for step in range(1, n_tokens + 1):
            logits = sess.decode_step(torch.tensor([[cur]], dtype=torch.long, device=sess.device))
            cur = int(logits.argmax(dim=-1).item())
            tokens.append(cur)
            if step in CAPTURE_STEPS:
                snaps[step] = {"logits": logits.float().cpu().clone(), "state": snapshot(sess)}
    return tokens, snaps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference/checkpoints/gdn340m/model.safetensors")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20265002, 20265007)))
    ap.add_argument("--n-tokens", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    t0 = time.time()
    gpt, cfg = load_gdn340m(args.ckpt.parent)
    gpt = gpt.to(args.device).eval()
    results = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        prompt = torch.randint(0, 32000, (1, 128), device=args.device)
        logits_pre, cache = canonical_prefill(gpt, prompt, torch.device(args.device))
        first_token = int(logits_pre[0, -1].argmax().item())
        cache_sha = combined_state_sha(cache)

        graph_sess = GDN340MArenaSession(gpt, device=args.device, decode_mode="fused")
        eager_sess = GDN340MArenaSession(gpt, device=args.device, decode_mode="fused")
        graph_sess.load_cache(cache)
        eager_sess.load_cache(cache)
        g, gout, static = capture_one_step(graph_sess, cache, first_token)

        gen_g, snaps_g = run_graph(graph_sess, cache, g, gout, static, first_token, args.n_tokens)
        gen_e, snaps_e = run_eager(eager_sess, cache, first_token, args.n_tokens)

        steps = {}
        for s in CAPTURE_STEPS:
            steps[str(s)] = compare_snapshots(snaps_g[s], snaps_e[s])
        per = {
            "seed": seed,
            "canonical_state_sha256": cache_sha,
            "first_token": first_token,
            "tokens_match": gen_g == gen_e,
            "generated": gen_g,
            "steps": steps,
            "all_logits_sha_equal": all(v["all_logits_sha_equal"] for v in steps.values()),
            "all_state_sha_equal": all(v["all_S_sha_equal"] and v["all_C_sha_equal"] for v in steps.values()),
            "max_logits_rel_l2": max(v["max_logits_rel_l2"] for v in steps.values()),
            "max_S_rel_l2": max(v["max_S_rel_l2"] for v in steps.values()),
            "max_C_rel_l2": max(v["max_C_rel_l2"] for v in steps.values()),
            "pointer_stable": graph_sess.arena.pointer_stable(),
        }
        per["pass"] = bool(per["tokens_match"] and per["all_logits_sha_equal"]
                           and per["all_state_sha_equal"] and per["max_logits_rel_l2"] == 0.0
                           and per["max_S_rel_l2"] == 0.0 and per["max_C_rel_l2"] == 0.0
                           and per["pointer_stable"])
        results.append(per)
        print(f"[P8-FS] seed={seed} tokens={per['tokens_match']} state={per['all_state_sha_equal']} "
              f"maxS={per['max_S_rel_l2']:.3e} pass={per['pass']}", flush=True)
        del graph_sess, eager_sess, cache, snaps_g, snaps_e
        torch.cuda.empty_cache()

    out = {
        "schema": "phase_iii_gdn340m_full_state_v1",
        "metadata": {
            "ckpt": str(args.ckpt),
            "ckpt_sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
            "device": args.device,
            "seeds": args.seeds,
            "n_tokens": args.n_tokens,
            "capture_steps": list(CAPTURE_STEPS),
            "protocol": "aligned 127 prefill + 128th prompt token first decode + 16 decode",
            "comparison": "graph_fused_conv vs fused_conv_eager, full logits + full 24-layer S/conv_hist",
            "elapsed_s": time.time() - t0,
        },
        "results": results,
        "summary": {
            "n_seeds": len(results),
            "n_pass": sum(1 for r in results if r["pass"]),
            "all_pass": all(r["pass"] for r in results),
            "max_logits_rel_l2": max(r["max_logits_rel_l2"] for r in results),
            "max_S_rel_l2": max(r["max_S_rel_l2"] for r in results),
            "max_C_rel_l2": max(r["max_C_rel_l2"] for r in results),
        },
        "exit_code": 0,
    }
    if not out["summary"]["all_pass"]:
        out["exit_code"] = 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["summary"], indent=2))
    return out["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
