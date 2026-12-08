"""P5 census: kernel count/duration comparison across the three arms.

Profiles one decode step per arm with torch.profiler (CUDA activity),
aggregates per-kernel counts and durations, and reports:
  - total kernel count per step
  - total kernel time per step
  - top families by duration
  - recurrent-kernel share

This explains why the in-model fused-vs-two_pass delta (~4 ms) is much
larger than the operator microbench delta (~1.1 ms for 24 layers).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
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
    set_arena, register_layer_in_arena, set_fused_conv,
)
from static_state_arena import StaticStateArena  # noqa: E402
from torch.profiler import profile, ProfilerActivity  # noqa: E402

ARMS = ("two_pass", "fused", "fused_conv")
ARM_CFG = {"two_pass": ("two_pass", False), "fused": ("fused", False), "fused_conv": ("fused", True)}


def patch(gpt, total_tokens):
    op, of = gpt.prepare_doc_batch, gpt.forward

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
    return op, of


def unpatch(gpt, op, of):
    gpt.prepare_doc_batch = op
    gpt.forward = of


def build(ckpt, device):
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
    arena = StaticStateArena(n_layers=n_layers, B=B, H=H, E=E, K=128, V=128, C=C,
                             conv_size=3, device=torch.device(device),
                             dtype=torch.float32, conv_dtype=torch.bfloat16)
    set_arena(arena)
    for i, block in enumerate(gpt.transformer.h):
        register_layer_in_arena(block.attn, i)
    return gpt, cfg, arena


def classify(name: str) -> str:
    n = name.lower()
    if "pass1_delta" in n or "pass2_update" in n:
        return "recurrent_two_pass"
    if "triadic_decode_fused" in n or "_fused_recurrent_decode" in n:
        return "recurrent_fused"
    if "two_pass" in n:
        return "recurrent_two_pass"
    if "fused_conv_update" in n:
        return "conv_fused"
    if "gemv" in n or "gemm" in n or "cutlass" in n:
        return "gemv_gemm"
    if "layer_norm" in n or "rms" in n:
        return "norm"
    if "silu" in n or "softplus" in n or "elementwise" in n or "direct_copy" in n or "copy" in n:
        return "elementwise_copy"
    if "reduce" in n:
        return "reduce"
    return "other"


def profile_arm(gpt, arena, input_ids, idx, arm, steps=5):
    mode, fc = ARM_CFG[arm]
    set_arena(arena)
    for i, block in enumerate(gpt.transformer.h):
        register_layer_in_arena(block.attn, i)
    set_mode(mode)
    set_fused_conv(fc)
    reset_states()
    with torch.no_grad():
        _ = gpt(input_ids)
    op, of = patch(gpt, idx.shape[1])
    try:
        with torch.no_grad():
            for _ in range(3):
                gpt(idx)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            with torch.no_grad():
                for _ in range(steps):
                    gpt(idx)
            torch.cuda.synchronize()
    finally:
        unpatch(gpt, op, of)

    agg = defaultdict(lambda: {"count": 0, "us": 0.0})
    top = []
    for evt in prof.key_averages():
        if evt.device_time_total <= 0:
            continue
        fam = classify(evt.key)
        agg[fam]["count"] += evt.count
        agg[fam]["us"] += evt.device_time_total
        top.append({"name": evt.key, "count": evt.count, "us": evt.device_time_total, "family": fam})
    top.sort(key=lambda x: x["us"], reverse=True)

    total_us = sum(v["us"] for v in agg.values())
    total_count = sum(v["count"] for v in agg.values())
    rec = agg.get("recurrent_fused", {"us": 0.0})["us"] + agg.get("recurrent_two_pass", {"us": 0.0})["us"]
    return {
        "arm": arm,
        "steps": steps,
        "total_kernel_us_per_step": total_us / steps,
        "total_kernel_count_per_step": total_count / steps,
        "recurrent_us_per_step": rec / steps,
        "recurrent_share_of_kernel_time": (rec / total_us) if total_us > 0 else 0.0,
        "families": {k: {"count_per_step": v["count"] / steps, "us_per_step": v["us"] / steps}
                     for k, v in sorted(agg.items())},
        "top_kernels": top[:20],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20263102)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    torch.manual_seed(args.seed)
    gpt, cfg, arena = build(args.ckpt, args.device)
    vocab = cfg.get("vocab_size", 32000)
    input_ids = torch.randint(0, vocab, (1, 128), device=args.device)
    idx = input_ids[:, -1:].clone()

    results = []
    for arm in ARMS:
        results.append(profile_arm(gpt, arena, input_ids, idx, arm, args.steps))

    summary = {"schema": "p5_census_v1", "seed": args.seed, "steps": args.steps, "arms": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for r in results:
        print(f"[CENSUS] {r['arm']}: kernels/step={r['total_kernel_count_per_step']:.0f} "
              f"kernel_ms/step={r['total_kernel_us_per_step']/1000:.2f} "
              f"recurrent_ms/step={r['recurrent_us_per_step']/1000:.2f} "
              f"share={r['recurrent_share_of_kernel_time']*100:.1f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
