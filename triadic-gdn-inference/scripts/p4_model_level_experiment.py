"""P4 model-level experiment: baseline short-conv chain vs fused kernel.

For each seed:
  - Load model, set arena, prefill
  - Measure median GPU time of one decode step (baseline conv)
  - Reload model, set arena, prefill, enable fused conv
  - Measure median GPU time of one decode step (fused conv)
  - Compare first-step logits and per-layer state

Reports paired speedup and correctness gate (rel_l2 <= 1e-3).
"""
from __future__ import annotations

import argparse
import json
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


def _capture_safe_patch(gpt, total_tokens: int):
    """Same capture-safe patch used by P3 (identity math, fixed shapes)."""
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


def load_model(ckpt: Path, device: str, fused: bool):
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
    arena = StaticStateArena(
        n_layers=n_layers, B=B, H=H, E=E, K=128, V=128, C=C, conv_size=3,
        device=torch.device(device), dtype=torch.float32, conv_dtype=torch.bfloat16,
    )
    set_arena(arena)
    for i, block in enumerate(gpt.transformer.h):
        register_layer_in_arena(block.attn, i)
    set_fused_conv(fused)
    reset_states()
    set_mode("fused")
    enable_stage_markers(False)
    return gpt, cfg


def snapshot_state(gpt):
    arena = get_arena()
    out = {}
    for i, block in enumerate(gpt.transformer.h):
        if id(block.attn) in _ARENA_LAYER_ID:
            lid = _ARENA_LAYER_ID[id(block.attn)]
            buf = arena.get_layer(lid)
            out[lid] = {"S": buf.S.clone(), "conv_hist": buf.conv_hist.clone()}
    return out


def state_cmp(a, b):
    ms = mc = 0.0
    for lid in a:
        if lid not in b:
            continue
        sa, sb = a[lid]["S"].float(), b[lid]["S"].float()
        ca, cb = a[lid]["conv_hist"].float(), b[lid]["conv_hist"].float()
        ms = max(ms, (sa - sb).abs().max().item() / max(sa.abs().max().item(), 1e-12))
        mc = max(mc, (ca - cb).abs().max().item() / max(ca.abs().max().item(), 1e-12))
    return ms, mc


def run_seed(ckpt: Path, device: str, seed: int, timed_iters: int = 50) -> dict:
    torch.manual_seed(seed)
    cfg_json = json.loads((ckpt.parent / "config.json").read_text(encoding="utf-8"))
    vocab = cfg_json.get("vocab_size", 32000)
    input_ids = torch.randint(0, vocab, (1, 128), device=device)
    idx = input_ids[:, -1:].clone()
    total_tokens = idx.shape[1]

    # Baseline
    gpt_b, _ = load_model(ckpt, device, fused=False)
    with torch.no_grad():
        _ = gpt_b(input_ids)
    op, of = _capture_safe_patch(gpt_b, total_tokens)
    try:
        with torch.no_grad():
            out_b = gpt_b(idx)
        logits_b = out_b[0].detach().clone()
        state_b = snapshot_state(gpt_b)
        # timing (state already advanced; timing only)
        for _ in range(5):
            with torch.no_grad():
                gpt_b(idx)
        torch.cuda.synchronize()
        tb = []
        for _ in range(timed_iters):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record()
            with torch.no_grad():
                gpt_b(idx)
            e.record()
            torch.cuda.synchronize()
            tb.append(s.elapsed_time(e))
    finally:
        _unpatch(gpt_b, op, of)
    del gpt_b
    torch.cuda.empty_cache()

    # Fused conv
    gpt_f, _ = load_model(ckpt, device, fused=True)
    with torch.no_grad():
        _ = gpt_f(input_ids)
    op, of = _capture_safe_patch(gpt_f, total_tokens)
    try:
        with torch.no_grad():
            out_f = gpt_f(idx)
        logits_f = out_f[0].detach().clone()
        state_f = snapshot_state(gpt_f)
        for _ in range(5):
            with torch.no_grad():
                gpt_f(idx)
        torch.cuda.synchronize()
        tf = []
        for _ in range(timed_iters):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record()
            with torch.no_grad():
                gpt_f(idx)
            e.record()
            torch.cuda.synchronize()
            tf.append(s.elapsed_time(e))
    finally:
        _unpatch(gpt_f, op, of)
    del gpt_f
    torch.cuda.empty_cache()

    b32, f32 = logits_b.float(), logits_f.float()
    d = (f32 - b32)
    rel = torch.linalg.vector_norm(d).item() / torch.linalg.vector_norm(b32).clamp_min(1e-12).item()
    top1 = bool(torch.equal(b32.argmax(-1), f32.argmax(-1)))
    rs, rc = state_cmp(state_b, state_f)
    tb.sort(); tf.sort()
    med_b = tb[len(tb) // 2]; med_f = tf[len(tf) // 2]
    return {
        "seed": seed,
        "baseline_median_ms": med_b,
        "fused_median_ms": med_f,
        "speedup": med_b / med_f if med_f > 0 else 0.0,
        "logits_rel_l2": rel,
        "logits_max_abs": d.abs().max().item(),
        "top1_agree": top1,
        "state_rel_S": rs,
        "state_rel_conv": rc,
        "correctness_pass": rel <= 1e-3 and rs <= 1e-3 and rc <= 1e-3,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, nargs="+", default=[20261202])
    ap.add_argument("--timed-iters", type=int, default=50)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    results = []
    t0 = time.time()
    for seed in args.seeds:
        r = run_seed(args.ckpt, args.device, seed, args.timed_iters)
        results.append(r)
        print(f"[P4-MODEL] seed={seed} speedup={r['speedup']:.3f} rel_l2={r['logits_rel_l2']:.6f} top1={r['top1_agree']} cpuX")

    speedups = [r["speedup"] for r in results if r["correctness_pass"]]
    import math
    geo = math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if speedups else 0.0
    summary = {
        "schema": "p4_model_level_v1",
        "ckpt": str(args.ckpt),
        "device": args.device,
        "n_seeds": len(args.seeds),
        "results": results,
        "aggregate": {
            "all_pass": all(r["correctness_pass"] for r in results),
            "n_pass": sum(1 for r in results if r["correctness_pass"]),
            "geometric_mean_speedup": geo,
        },
        "elapsed_s": time.time() - t0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
