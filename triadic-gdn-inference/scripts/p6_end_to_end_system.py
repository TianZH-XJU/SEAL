"""P6: end-to-end system integration and final speedup measurement.

Four arms, same weights, separate state arenas:
  1. baseline_two_pass   : two-pass recurrent kernel, unfused short-conv, eager
  2. fused_eager         : fused recurrent kernel, unfused short-conv, eager
  3. fused_conv_eager    : fused recurrent kernel, fused short-conv, eager
  4. graph_fused_conv    : fused recurrent kernel, fused short-conv, CUDA Graph replay

Protocol per seed (default legacy = P6 v4; --prompt-protocol aligned = v5):
  - legacy: prefill 128 tokens then re-feed the 128th token as first decode input
  - aligned: prefill 127 tokens then feed the 128th prompt token as first decode input
  - autoregressively generate N=16 tokens (greedy argmax fed back), which forces
    a device sync every step and therefore measures realistic token-to-token
    latency including host dispatch, CPU wall, and GPU execution
  - record per-step wall time (perf_counter) and total GPU time (events)
  - report decode TPOT (per generated token, prefill excluded) and the total
    128+16 loop

Correctness: first-step logits/top-1 vs baseline, and generated-token agreement.

Metrics follow PHASE_II_PLAN.md:285 (TPOT = token-to-token latency) and the
P5 gate rule (CI excludes 1.0; upper bound <1.2 or threshold met).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import struct
import json
import math
import os
import random
import socket
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
    raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0")

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention"
CUTE = ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"
MODELS = ROOT / "triadic-gdn-inference" / "src" / "models"
KERNELS = ROOT / "triadic-gdn-inference" / "src" / "kernels"
for p in (AUTHOR, CUTE, MODELS, KERNELS):
    if str(p) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(p))

import model as author_model  # noqa: E402
from triadic_gdn_decode import (  # noqa: E402
    install, set_mode, enable_stage_markers, reset_states,
    set_arena, register_layer_in_arena, set_fused_conv, get_arena,
)
from static_state_arena import StaticStateArena  # noqa: E402

ARMS = ("baseline_two_pass", "fused_eager", "fused_conv_eager", "graph_fused_conv")
ARM_CFG = {
    "baseline_two_pass": ("two_pass", False),
    "fused_eager": ("fused", False),
    "fused_conv_eager": ("fused", True),
    "graph_fused_conv": ("fused", True),
}


def _capture_safe_patch(gpt, total_tokens: int):
    orig_p = gpt.prepare_doc_batch
    orig_f = gpt.forward

    def prep(self, cu_seqlens, total_tokens=None):
        device = cu_seqlens.device
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
        if total_tokens is None:
            total_tokens = int(lengths.sum().item())
        doc_start = cu_seqlens[:-1].long().repeat_interleave(lengths, output_size=total_tokens)
        pos_ids = torch.arange(total_tokens, device=device, dtype=torch.long) - doc_start
        if getattr(self.config, 'mixer', '') != 'softmax':
            return pos_ids, None
        BS = 128
        nb = (total_tokens + BS - 1) // BS
        doc_ids = torch.full((nb * BS,), -1, device=device, dtype=torch.int32)
        doc_ids[:total_tokens] = torch.arange(len(lengths), device=device, dtype=torch.int32).repeat_interleave(lengths)

        def doc_causal(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (doc_ids[kv_idx] >= 0) & (doc_ids[q_idx] == doc_ids[kv_idx])
        qb = torch.arange(nb, device=device)
        lo = doc_start[qb * BS] // BS
        kv_idx = (lo[:, None] + qb[None, :]).clamp_(max=nb - 1).to(torch.int32)
        from model import BlockMask
        bm = BlockMask.from_kv_blocks(
            (qb - lo + 1).to(torch.int32)[None, None], kv_idx[None, None],
            BLOCK_SIZE=BS, mask_mod=doc_causal, seq_lengths=(total_tokens, total_tokens))
        return pos_ids, bm

    def fwd(self, idx, targets=None, cu_seqlens=None, pos_ids=None, block_mask=None):
        b, t = idx.size()
        x = self._hidden(idx, cu_seqlens, pos_ids, block_mask)
        if targets is not None:
            return None, author_model.cross_entropy(x[0], targets.reshape(-1), self.lm_head.weight)
        hidden = x.view(b, t, -1)
        hidden = hidden[:, -1:, :] if t == 1 else hidden[:, [-1], :]
        return self.lm_head(hidden), None

    gpt.prepare_doc_batch = lambda cu, _t=total_tokens: prep(gpt, cu, _t)
    gpt.forward = fwd.__get__(gpt, type(gpt))
    return orig_p, orig_f


def _unpatch(gpt, op, of):
    gpt.prepare_doc_batch = op
    gpt.forward = of


def build(ckpt: Path, device: str, n_arenas: int):
    cfg = json.loads((ckpt.parent / "config.json").read_text(encoding="utf-8"))
    gpt = author_model.GPT(author_model.GPTConfig(**cfg))
    gpt.load_state_dict(load_file(str(ckpt), device="cpu"), strict=True)
    gpt = gpt.to(torch.bfloat16).to(device).eval()
    install(author_model, gpt)
    n_layers = len(gpt.transformer.h)
    B = 1
    H = gpt.transformer.h[0].attn.n_head
    E = gpt.transformer.h[0].attn.E
    C = gpt.transformer.h[0].attn.qkv_proj.out_features
    arenas = [StaticStateArena(
        n_layers=n_layers, B=B, H=H, E=E, K=128, V=128, C=C, conv_size=3,
        device=torch.device(device), dtype=torch.float32, conv_dtype=torch.bfloat16,
    ) for _ in range(n_arenas)]
    set_arena(arenas[0])
    for i, block in enumerate(gpt.transformer.h):
        register_layer_in_arena(block.attn, i)
    return gpt, cfg, arenas


def use_arena(gpt, arena):
    set_arena(arena)
    for i, block in enumerate(gpt.transformer.h):
        register_layer_in_arena(block.attn, i)


def run_arm(gpt, arena, input_ids, arm: str, n_tokens: int, seed: int, use_graph: bool,
            state_evidence: bool = False, prompt_protocol: str = "legacy"):
    mode, fc = ARM_CFG[arm]
    prefill_ids = input_ids if prompt_protocol == "legacy" else input_ids[:, :-1]

    def set_arm():
        use_arena(gpt, arena)
        set_mode(mode)
        set_fused_conv(fc)

    def prefill():
        # must run WITHOUT the capture-safe patch (patch assumes 1 token)
        set_arm()
        reset_states()
        with torch.no_grad():
            _ = gpt(prefill_ids)

    prefill()
    t_pre0 = time.perf_counter()
    prefill()
    t_pre1 = time.perf_counter()
    prefill_ms = (t_pre1 - t_pre0) * 1000.0

    total_tokens = 1
    torch.manual_seed(seed)
    idx = input_ids[:, -1:].clone()

    g = None
    gout = None
    static_idx = None

    if use_graph:
        op, of = _capture_safe_patch(gpt, total_tokens)
        try:
            static_idx = idx.clone()
            with torch.no_grad():
                for _ in range(5):
                    _ = gpt(static_idx)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gout = gpt(static_idx)
            torch.cuda.synchronize()
        finally:
            _unpatch(gpt, op, of)
        prefill()  # restore the prefill state outside the patch
    else:
        op, of = _capture_safe_patch(gpt, total_tokens)
        try:
            with torch.no_grad():
                for _ in range(3):
                    _ = gpt(idx)
            torch.cuda.synchronize()
        finally:
            _unpatch(gpt, op, of)
        prefill()  # restore the prefill state outside the patch

    wall_ms = []
    gpu_ms = []
    generated = []
    first_logits = None
    state_chain = [state_digest()] if state_evidence else []
    first_logit_sha = None

    # timing loop: graph replay needs no Python patch; eager arms do.
    op = of = None
    if not use_graph:
        op, of = _capture_safe_patch(gpt, total_tokens)
    try:
        for step in range(n_tokens):
            t0 = time.perf_counter()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            if use_graph:
                static_idx.copy_(idx)
                with torch.no_grad():
                    g.replay()
                logits = gout[0]
            else:
                with torch.no_grad():
                    out = gpt(idx)
                logits = out[0]
            nxt = logits.argmax(dim=-1)
            e_ev.record()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            idx = nxt.clone()
            if first_logits is None:
                first_logits = logits.detach().clone()
                if state_evidence:
                    first_logit_sha = logit_digest(logits)
            generated.append(int(nxt.item()))
            wall_ms.append((t1 - t0) * 1000.0)
            gpu_ms.append(s_ev.elapsed_time(e_ev))
            if state_evidence:
                state_chain.append(state_digest())
    finally:
        if op is not None:
            _unpatch(gpt, op, of)

    wall_sorted = sorted(wall_ms)
    gpu_sorted = sorted(gpu_ms)
    return {
        "arm": arm,
        "prompt_protocol": prompt_protocol,
        "prefill_tokens": int(prefill_ids.shape[1]),
        "prefill_ms": prefill_ms,
        "decode_wall_ms_per_token": wall_sorted[len(wall_sorted) // 2],
        "decode_gpu_ms_per_token": gpu_sorted[len(gpu_sorted) // 2],
        "decode_wall_total_ms": sum(wall_ms),
        "decode_gpu_total_ms": sum(gpu_ms),
        "wall_ms_all": wall_ms,
        "gpu_ms_all": gpu_ms,
        "total_loop_ms": prefill_ms + sum(wall_ms),
        "generated": generated,
        "first_logits": first_logits,
        "state_chain": state_chain,
        "first_logit_sha256": first_logit_sha,
    }

def state_digest():
    """SHA256 over per-layer state summaries (norm/mean/max/min for S and conv_hist).

    Stats are stacked on GPU and transferred once to avoid per-scalar syncs.
    """
    arena = get_arena()
    parts = []
    for lid in range(len(arena._layers)):
        buf = arena.get_layer(lid)
        S = buf.S.detach().float()
        C = buf.conv_hist.detach().float()
        parts.append(torch.stack([
            S.norm(), S.mean(), S.max(), S.min(),
            C.norm(), C.mean(), C.max(), C.min(),
        ]))
    v = torch.cat(parts).cpu().numpy()
    return hashlib.sha256(v.tobytes()).hexdigest()

def logit_digest(t):
    a = t.detach().float().cpu().contiguous()
    return hashlib.sha256(a.numpy().tobytes()).hexdigest()


def logit_cmp(a, b):
    a32, b32 = a.float(), b.float()
    d = a32 - b32
    return {
        "rel_l2": torch.linalg.vector_norm(d).item() / torch.linalg.vector_norm(b32).clamp_min(1e-12).item(),
        "max_abs": d.abs().max().item(),
        "top1_agree": bool(torch.equal(a32.argmax(-1), b32.argmax(-1))),
    }


def bootstrap_geo_ci(values, n_boot=10000, seed=20261205):
    if not values:
        return {"geometric_mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "n_bootstrap": n_boot, "n_samples": 0}
    logs = [math.log(v) for v in values]
    geo = math.exp(sum(logs) / len(logs))
    rng = random.Random(seed)
    s = []
    for _ in range(n_boot):
        x = [rng.choice(logs) for _ in logs]
        s.append(math.exp(sum(x) / len(x)))
    s.sort()
    return {"geometric_mean": geo, "ci_lower": s[int(0.025 * n_boot)], "ci_upper": s[int(0.975 * n_boot)],
            "n_bootstrap": n_boot, "n_samples": len(values)}


def write_summary(out: Path, args, results, elapsed, status):
    import hashlib
    base = "baseline_two_pass"
    def ratio(r, arm):
        return r[base]["decode_wall_ms_per_token"] / r[arm]["decode_wall_ms_per_token"]
    arms = {}
    for arm in ARMS:
        vals = [ratio(r, arm) for r in results]
        arms[arm] = bootstrap_geo_ci(vals)
    total_ratios = {}
    for arm in ARMS:
        vals = [r[base]["total_loop_ms"] / r[arm]["total_loop_ms"] for r in results]
        total_ratios[arm] = bootstrap_geo_ci(vals)
    # cross-arm decode-TPOT ratios (relative to the fused+conv eager arm)
    def cross_ratio(num_arm, den_arm):
        return bootstrap_geo_ci([r[num_arm]["decode_wall_ms_per_token"] / r[den_arm]["decode_wall_ms_per_token"] for r in results])
    cross = {
        "graph_vs_fused_conv": cross_ratio("graph_fused_conv", "fused_conv_eager"),
        "graph_vs_fused": cross_ratio("graph_fused_conv", "fused_eager"),
        "fused_conv_vs_fused": cross_ratio("fused_conv_eager", "fused_eager"),
    }
    summary = {
        "schema": "p6_end_to_end_v1",
        "metadata": {
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "ckpt": str(args.ckpt),
            "ckpt_sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
            "device": args.device,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "triton_version": __import__("triton").__version__,
            "gpu_total_memory_mib": (torch.cuda.get_device_properties(0).total_memory // (1024**2)) if torch.cuda.is_available() else 0,
            "git_head": os.popen("git rev-parse HEAD").read().strip(),
            "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "n_tokens": args.n_tokens,
            "seeds": args.seeds,
            "metric": "decode TPOT = token-to-token wall latency, prefill excluded; total loop includes prefill",
            "prompt_protocol": args.prompt_protocol,
            "prefill_tokens": 128 if args.prompt_protocol == "legacy" else 127,
            "first_decode_input": "last prompt token (v4 legacy re-feed)" if args.prompt_protocol == "legacy" else "128th prompt token (aligned)",
        },
        "status": status,
        "n_seeds_completed": len(results),
        "results": results,
        "aggregate": {
            "decode_tpot_ratio_vs_baseline": arms,
            "total_loop_ratio_vs_baseline": total_ratios,
            "cross_arm_top1_agree_step0": all(
                all(r[a]["vs_baseline_first_logits"]["top1_agree"] for a in ARMS) for r in results
            ),
            "total_loop_note": "approximate: prefill_ms is CPU-side unsynchronized; graph capture/restore setup is excluded from the timed decode loop; use decode TPOT as the primary gate metric",
            "cross_arm_decode_tpot": cross,
            "gate_primary_arm": "graph_fused_conv",
            "gate_primary_ci_lower": arms["graph_fused_conv"]["ci_lower"],
            "correctness_gate_graph_vs_eager": all(
                r["graph_fused_conv"]["state_chain"] == r["fused_conv_eager"]["state_chain"]
                and r["graph_fused_conv"]["generated"] == r["fused_conv_eager"]["generated"]
                and r["graph_fused_conv"]["first_logit_sha256"] == r["fused_conv_eager"]["first_logit_sha256"]
                for r in results
            ),
            "gate_supported": bool(
                arms["graph_fused_conv"]["ci_lower"] > 1.2
                and all(
                    r["graph_fused_conv"]["state_chain"] == r["fused_conv_eager"]["state_chain"]
                    and r["graph_fused_conv"]["generated"] == r["fused_conv_eager"]["generated"]
                    and r["graph_fused_conv"]["first_logit_sha256"] == r["fused_conv_eager"]["first_logit_sha256"]
                    for r in results
                )
            ),
            "system_gate_1_2x": {
                "arms_with_ci_lower_above_1_2": [a for a in ARMS if arms[a]["ci_lower"] > 1.2],
                "arms_with_ci_upper_below_1_2": [a for a in ARMS if arms[a]["ci_upper"] < 1.2],
            },
        },
        "elapsed_s": elapsed,
        "run_id": out.stem,
        "exit_code": 0 if status == "complete" else None,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20263302, 20263352)))
    ap.add_argument("--n-tokens", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--state-evidence", action="store_true")
    ap.add_argument("--prompt-protocol", choices=["legacy", "aligned"], default="legacy",
                    help="legacy = P6 v4 (re-feeds last prompt token); aligned = P6 v5 (prefill 127, decode token 128)")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    gpt, cfg, arenas = build(args.ckpt, args.device, len(ARMS))
    arena_of = dict(zip(ARMS, arenas))
    vocab = cfg.get("vocab_size", 32000)
    t0 = time.time()
    results = []
    try:
        for i, seed in enumerate(args.seeds):
            torch.manual_seed(seed)
            input_ids = torch.randint(0, vocab, (1, 128), device=args.device)
            order = list(ARMS)
            random.Random(seed).shuffle(order)
            per = {}
            stats = {}
            for arm in order:
                r = run_arm(gpt, arena_of[arm], input_ids, arm, args.n_tokens, seed,
                            use_graph=(arm == "graph_fused_conv"), state_evidence=args.state_evidence,
                            prompt_protocol=args.prompt_protocol)
                per[arm] = r
                stats[arm] = {
                    "prefill_ms": r["prefill_ms"],
                    "decode_wall_ms_per_token": r["decode_wall_ms_per_token"],
                    "decode_gpu_ms_per_token": r["decode_gpu_ms_per_token"],
                    "decode_wall_total_ms": r["decode_wall_total_ms"],
                    "total_loop_ms": r["total_loop_ms"],
                    "wall_ms_all": r["wall_ms_all"],
                    "gpu_ms_all": r["gpu_ms_all"],
                    "generated": r["generated"],
                    "state_chain": r["state_chain"],
                    "first_logit_sha256": r["first_logit_sha256"],
                }
            base_logits = per["baseline_two_pass"]["first_logits"]
            for arm in ARMS:
                stats[arm]["vs_baseline_first_logits"] = logit_cmp(per[arm]["first_logits"], base_logits)
            base_gen = per["baseline_two_pass"]["generated"]
            for arm in ARMS:
                stats[arm]["token_agreement"] = sum(int(a == b) for a, b in zip(per[arm]["generated"], base_gen)) / len(base_gen)
            stats["seed"] = seed
            stats["arm_order"] = order
            results.append(stats)
            write_summary(args.out, args, results, time.time() - t0, "running")
            print(f"[P6] {i+1}/{len(args.seeds)} seed={seed} "
                  f"fused={stats['fused_eager']['decode_wall_ms_per_token']:.2f}ms "
                  f"fc={stats['fused_conv_eager']['decode_wall_ms_per_token']:.2f}ms "
                  f"graph={stats['graph_fused_conv']['decode_wall_ms_per_token']:.2f}ms "
                  f"base={stats['baseline_two_pass']['decode_wall_ms_per_token']:.2f}ms", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        del gpt, arenas
        gc.collect()
        torch.cuda.empty_cache()

    summary = write_summary(args.out, args, results, time.time() - t0, "complete")
    print(json.dumps(summary["aggregate"], indent=2), flush=True)
    return 0 if summary["aggregate"]["gate_supported"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
