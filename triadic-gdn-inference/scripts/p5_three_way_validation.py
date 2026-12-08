"""P5: three-way independent validation with interleaved timing.

Arms (same weights, separate recurrent-state arenas):
  1. two_pass  : two-pass recurrent kernel, baseline short-conv chain
  2. fused     : fused recurrent kernel, baseline short-conv chain
  3. fused_conv: fused recurrent kernel + P4 fused short-conv kernel

Design:
  - Each arm owns its own StaticStateArena, so all three advance in lockstep.
  - Timing measures ONE decode step per arm in round-robin order each
    iteration. This cancels slow GPU clock/thermal drift that otherwise
    swamps a 5-10% model-level effect.
  - Correctness is checked separately (pre-timing first decode step) with
    FP32 reductions and per-layer state comparison against the two_pass arm.
  - Incremental JSON after every seed; gc + empty_cache between seeds.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import socket
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

if __import__("os").environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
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
    set_arena, register_layer_in_arena, get_arena, _ARENA_LAYER_ID,
    set_fused_conv,
)
from static_state_arena import StaticStateArena  # noqa: E402

ARMS = ("two_pass", "fused", "fused_conv")
ARM_CFG = {
    "two_pass": ("two_pass", False),
    "fused": ("fused", False),
    "fused_conv": ("fused", True),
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


def build_model_and_arenas(ckpt: Path, device: str, n_arenas: int):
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
    arenas = []
    for _ in range(n_arenas):
        arenas.append(StaticStateArena(
            n_layers=n_layers, B=B, H=H, E=E, K=128, V=128, C=C, conv_size=3,
            device=torch.device(device), dtype=torch.float32, conv_dtype=torch.bfloat16,
        ))
    set_arena(arenas[0])
    for i, block in enumerate(gpt.transformer.h):
        register_layer_in_arena(block.attn, i)
    return gpt, cfg, arenas


def snapshot_state():
    arena = get_arena()
    out = {}
    for layer_id in range(len(arena._layers)):
        buf = arena.get_layer(layer_id)
        out[layer_id] = {"S": buf.S.detach().clone(), "conv_hist": buf.conv_hist.detach().clone()}
    return out


def state_cmp(a, b):
    if not a or len(a) != len(b):
        raise ValueError(f"state snapshots not comparable: {len(a)} vs {len(b)} layers")
    ms = mc = 0.0
    for lid in a:
        if lid not in b:
            continue
        sa, sb = a[lid]["S"].float(), b[lid]["S"].float()
        ca, cb = a[lid]["conv_hist"].float(), b[lid]["conv_hist"].float()
        ms = max(ms, (sa - sb).abs().max().item() / max(sa.abs().max().item(), 1e-12))
        mc = max(mc, (ca - cb).abs().max().item() / max(ca.abs().max().item(), 1e-12))
    return ms, mc


def logit_cmp(a: torch.Tensor, b: torch.Tensor) -> dict:
    a32, b32 = a.float(), b.float()
    d = a32 - b32
    return {
        "rel_l2": torch.linalg.vector_norm(d).item() / torch.linalg.vector_norm(b32).clamp_min(1e-12).item(),
        "max_abs": d.abs().max().item(),
        "top1_agree": bool(torch.equal(a32.argmax(-1), b32.argmax(-1))),
    }


def use_arena(gpt, arena):
    """Swap the global arena and re-register layers (set_arena clears the map)."""
    set_arena(arena)
    for i, block in enumerate(gpt.transformer.h):
        register_layer_in_arena(block.attn, i)


def prefill_arm(gpt, input_ids, arena, arm):
    use_arena(gpt, arena)
    mode, fc = ARM_CFG[arm]
    set_mode(mode)
    set_fused_conv(fc)
    reset_states()
    with torch.no_grad():
        _ = gpt(input_ids)


def bootstrap_geo_ci(values, n_boot=10000, seed=20261205):
    if not values:
        return {"geometric_mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "n_bootstrap": n_boot, "n_samples": 0}
    logs = [math.log(v) for v in values]
    geo = math.exp(sum(logs) / len(logs))
    rng = random.Random(seed)
    samples = []
    for _ in range(n_boot):
        s = [rng.choice(logs) for _ in logs]
        samples.append(math.exp(sum(s) / len(s)))
    samples.sort()
    return {
        "geometric_mean": geo,
        "ci_lower": samples[int(0.025 * n_boot)],
        "ci_upper": samples[int(0.975 * n_boot)],
        "n_bootstrap": n_boot,
        "n_samples": len(values),
    }


def write_summary(out: Path, args, results, elapsed: float, status: str, timed_iters: int):
    fused_speedups = [r["fused"]["speedup_vs_two_pass"] for r in results]
    fc_speedups = [r["fused_conv"]["speedup_vs_two_pass"] for r in results]
    conv_only = [r["fused"]["median_ms"] / r["fused_conv"]["median_ms"] for r in results]
    import hashlib
    ckpt_sha = hashlib.sha256(args.ckpt.read_bytes()).hexdigest()
    try:
        import triton
        triton_ver = triton.__version__
    except Exception:
        triton_ver = "unknown"
    summary = {
        "schema": "p5_three_way_v5_rotated",
        "metadata": {
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "ckpt": str(args.ckpt),
            "ckpt_sha256": ckpt_sha,
            "device": args.device,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "gpu_total_memory_mib": (torch.cuda.get_device_properties(0).total_memory // (1024**2)) if torch.cuda.is_available() else 0,
            "torch_version": torch.__version__,
            "triton_version": triton_ver,
            "timed_iters": timed_iters,
            "arm_order": "latin-square rotation per round, seed-shifted",
        },
        "metric_note": (
            "Timing is stream-elapsed single-step decode time (CUDA events, per-step sync), "
            "which includes in-stream launch gaps; prefill is excluded. E7 per-token TPOT "
            "amortizes a 128-token prefill over 16 decode steps (~154ms/token), so absolute "
            "values and ratios are not interchangeable with E7's 1.026-1.033x."
        ),
        "status": status,
        "ckpt": str(args.ckpt),
        "device": args.device,
        "n_seeds_requested": len(args.seeds),
        "n_seeds_completed": len(results),
        "seeds": args.seeds,
        "results": results,
        "aggregate": {
            "fused_vs_two_pass": bootstrap_geo_ci(fused_speedups),
            "fused_conv_vs_two_pass": bootstrap_geo_ci(fc_speedups),
            "conv_only_fused_over_fused_conv": bootstrap_geo_ci(conv_only),
            "cross_kernel_top1_agree_all": all(
                r["fused_vs_two_pass_cmp"]["top1_agree"] and r["fused_conv_vs_two_pass_cmp"]["top1_agree"]
                for r in results
            ),
            "conv_fusion_exact_all": all(r["fused_conv_vs_fused_cmp"]["rel_l2"] <= 1e-3 for r in results),
            "worst_conv_fusion_rel_l2": max((r["fused_conv_vs_fused_cmp"]["rel_l2"] for r in results), default=None),
        },
        "elapsed_s": elapsed,
        "run_id": out.stem,
        "exit_code": 0 if status == "complete" else None,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _round_order(round_idx: int, seed: int) -> list:
    """Latin-square rotation: each arm occupies each position equally often."""
    base = list(ARMS)
    shift = (round_idx + seed) % len(base)
    return base[shift:] + base[:shift]


def run_seed(gpt, arenas, ckpt: Path, seed: int, timed_iters: int) -> dict:
    torch.manual_seed(seed)
    cfg_json = json.loads((ckpt.parent / "config.json").read_text(encoding="utf-8"))
    vocab = cfg_json.get("vocab_size", 32000)
    input_ids = torch.randint(0, vocab, (1, 128), device=gpt.transformer.wte.weight.device)
    idx = input_ids[:, -1:].clone()
    total_tokens = idx.shape[1]

    arena_of = dict(zip(ARMS, arenas))

    # ---- Prefill all arms first (no patch: prefill is 128 tokens) ----
    for arm in ARMS:
        prefill_arm(gpt, input_ids, arena_of[arm], arm)

    # ---- Correctness pass: one pre-timing decode step per arm ----
    correct = {}
    op, of = _capture_safe_patch(gpt, total_tokens)
    try:
        for arm in ARMS:
            use_arena(gpt, arena_of[arm])
            mode, fc = ARM_CFG[arm]
            set_mode(mode)
            set_fused_conv(fc)
            with torch.no_grad():
                out = gpt(idx)
            correct[arm] = {
                "logits": out[0].detach().clone(),
                "state": snapshot_state(),
            }
    finally:
        _unpatch(gpt, op, of)

    # ---- Re-prefill all arms for timing ----
    for arm in ARMS:
        prefill_arm(gpt, input_ids, arena_of[arm], arm)

    op, of = _capture_safe_patch(gpt, total_tokens)
    times = {arm: [] for arm in ARMS}
    try:
        # warmup rounds (rotated order)
        for r in range(3):
            for arm in _round_order(r, seed):
                use_arena(gpt, arena_of[arm])
                mode, fc = ARM_CFG[arm]
                set_mode(mode)
                set_fused_conv(fc)
                with torch.no_grad():
                    gpt(idx)
        torch.cuda.synchronize()
        # interleaved single-step timing with per-round rotation
        for r in range(timed_iters):
            for arm in _round_order(r, seed):
                use_arena(gpt, arena_of[arm])
                mode, fc = ARM_CFG[arm]
                set_mode(mode)
                set_fused_conv(fc)
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                with torch.no_grad():
                    gpt(idx)
                e.record()
                torch.cuda.synchronize()
                times[arm].append(s.elapsed_time(e))
    finally:
        _unpatch(gpt, op, of)

    med = {}
    for arm in ARMS:
        t = sorted(times[arm])
        med[arm] = t[len(t) // 2]

    ref = correct["two_pass"]
    r = {
        "seed": seed,
        "two_pass_ms": med["two_pass"],
        "fused": {"median_ms": med["fused"]},
        "fused_conv": {"median_ms": med["fused_conv"]},
        "fused_vs_two_pass_cmp": logit_cmp(correct["fused"]["logits"], ref["logits"]),
        "fused_conv_vs_two_pass_cmp": logit_cmp(correct["fused_conv"]["logits"], ref["logits"]),
        "fused_conv_vs_fused_cmp": logit_cmp(correct["fused_conv"]["logits"], correct["fused"]["logits"]),
    }
    rs, rc = state_cmp(correct["fused_conv"]["state"], correct["fused"]["state"])
    r["fused_conv_vs_fused_state"] = {"rel_S": rs, "rel_conv": rc}
    rs2, rc2 = state_cmp(correct["fused"]["state"], correct["two_pass"]["state"])
    r["fused_vs_two_pass_state"] = {"rel_S": rs2, "rel_conv": rc2}
    r["fused"]["speedup_vs_two_pass"] = med["two_pass"] / med["fused"] if med["fused"] > 0 else 0.0
    r["fused_conv"]["speedup_vs_two_pass"] = med["two_pass"] / med["fused_conv"] if med["fused_conv"] > 0 else 0.0
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20263102, 20263152)))
    ap.add_argument("--timed-iters", type=int, default=50)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    t0 = time.time()
    results = []
    gpt, cfg, arenas = build_model_and_arenas(args.ckpt, args.device, len(ARMS))
    try:
        for i, seed in enumerate(args.seeds):
            r = run_seed(gpt, arenas, args.ckpt, seed, args.timed_iters)
            results.append(r)
            write_summary(args.out, args, results, time.time() - t0, status="running", timed_iters=args.timed_iters)
            print(f"[P5] {i+1}/{len(args.seeds)} seed={seed} "
                  f"fused={r['fused']['speedup_vs_two_pass']:.4f}x "
                  f"fused_conv={r['fused_conv']['speedup_vs_two_pass']:.4f}x "
                  f"conv_iso={r['fused_conv_vs_fused_cmp']['rel_l2']:.2e} "
                  f"top1={r['fused_vs_two_pass_cmp']['top1_agree']}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        del gpt, arenas
        gc.collect()
        torch.cuda.empty_cache()

    summary = write_summary(args.out, args, results, time.time() - t0, status="complete", timed_iters=args.timed_iters)
    print(json.dumps(summary["aggregate"], indent=2), flush=True)
    agg = summary["aggregate"]
    failed = (not agg["cross_kernel_top1_agree_all"]) or (not agg["conv_fusion_exact_all"])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
