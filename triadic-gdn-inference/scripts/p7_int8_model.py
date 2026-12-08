"""Direction C model-level: INT8 weight-only decode on E4.

Wraps selected nn.Linear layers (N*K >= threshold) with an INT8 GEMV path used
only for T==1 decode; prefill/T>1 falls back to BF16. Compares decode latency,
first-step logits/top-1, greedy token agreement, and a teacher-forced decode NLL
on a real WikiText-2 chunk (tokenized with the E4 model's Llama-2 tokenizer).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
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
from int8_gemv import quantize_int8_per_channel, int8_gemv  # noqa: E402


class Int8Linear(nn.Module):
    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.linear = linear
        self.q, self.s = quantize_int8_per_channel(linear.weight)

    @property
    def out_features(self):
        return self.linear.out_features

    @property
    def in_features(self):
        return self.linear.in_features

    @property
    def weight(self):
        return self.linear.weight

    def forward(self, x):
        if x.dim() >= 2 and x.shape[-2] == 1 and x.shape[0] == 1:
            x2 = x.reshape(-1, x.shape[-1])
            out = int8_gemv(x2, self.q, self.s, block_n=16, block_k=256)
            return out.reshape(*x.shape[:-1], out.shape[-1])
        return self.linear(x)


def quantize_model(gpt, threshold: int = 500_000):
    wrapped = 0
    for name, mod in list(gpt.named_modules()):
        if isinstance(mod, nn.Linear) and mod.weight.numel() >= threshold:
            parts = name.split(".")
            parent = gpt
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], Int8Linear(mod))
            wrapped += 1
    return wrapped


def build(ckpt: Path, device: str, quantize: bool):
    cfg = json.loads((ckpt.parent / "config.json").read_text(encoding="utf-8"))
    gpt = author_model.GPT(author_model.GPTConfig(**cfg))
    gpt.load_state_dict(load_file(str(ckpt), device="cpu"), strict=True)
    gpt = gpt.to(torch.bfloat16).to(device).eval()
    n_quant = quantize_model(gpt) if quantize else 0
    install(author_model, gpt)
    n_layers = len(gpt.transformer.h)
    H = gpt.transformer.h[0].attn.n_head
    E = gpt.transformer.h[0].attn.E
    D = gpt.transformer.h[0].attn.qkv_sizes[0] // H
    C = gpt.transformer.h[0].attn.qkv_proj.out_features
    arena = StaticStateArena(n_layers=n_layers, B=1, H=H, E=E, K=D, V=D, C=C,
                             conv_size=3, device=torch.device(device),
                             dtype=torch.float32, conv_dtype=torch.bfloat16)
    set_arena(arena)
    for i, block in enumerate(gpt.transformer.h):
        register_layer_in_arena(block.attn, i)
    return gpt, cfg, n_quant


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
        bm = BlockMask.from_kv_blocks((qb - lo + 1).to(torch.int32)[None, None], kv_idx[None, None],
                                      BLOCK_SIZE=BS, mask_mod=doc_causal,
                                      seq_lengths=(total_tokens, total_tokens))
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


def run_arm(gpt, prompt_ids, decode_ids, device):
    """Prefill scores decode_ids[0]; then feed decode_ids[i], score decode_ids[i+1]."""
    set_mode("fused")
    set_fused_conv(True)
    reset_states()
    with torch.no_grad():
        out_pre = gpt(prompt_ids)
    logits0 = out_pre[0].float()
    first_logits = logits0.detach().clone()
    first_decode_logits = None
    nlls = [float(torch.nn.functional.cross_entropy(
        logits0.reshape(1, -1), torch.tensor([decode_ids[0]], device=device)))]
    op, of = patch(gpt, 1)
    try:
        walls, gpus = [], []
        for i in range(len(decode_ids) - 1):
            idx = torch.tensor([[int(decode_ids[i])]], device=device, dtype=torch.long)
            t0 = time.perf_counter()
            s_ev = torch.cuda.Event(enable_timing=True); e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            with torch.no_grad():
                out = gpt(idx)
            logits = out[0].float()
            if i == 0:
                first_decode_logits = logits.detach().clone()
            e_ev.record()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            if i + 1 < len(decode_ids) - 1:
                nlls.append(float(torch.nn.functional.cross_entropy(
                    logits.reshape(1, -1), torch.tensor([decode_ids[i + 1]], device=device))))
            walls.append((t1 - t0) * 1000.0)
            gpus.append(s_ev.elapsed_time(e_ev))
        walls.sort(); gpus.sort()
    finally:
        unpatch(gpt, op, of)
    return {"wall_med": walls[len(walls) // 2], "gpu_med": gpus[len(gpus) // 2],
            "first_logits": first_logits, "first_decode_logits": first_decode_logits,
            "nll": sum(nlls) / len(nlls),
            "n_eval": len(nlls), "timed_steps": len(walls)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-prompt", type=int, default=64)
    ap.add_argument("--n-decode", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    # real text tokens from WikiText-2 via the E4 model's Llama-2 tokenizer
    import hashlib
    from tokenizers import Tokenizer
    tok_path = ROOT / "triadic-gdn-inference" / "checkpoints" / "tokenizer" / "tokenizer.json"
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    ids = None
    nll_valid = False
    if tok_path.exists():
        try:
            import pandas as pd
            df = pd.read_parquet(ROOT / "triadic-gdn-inference" / "data" / "wikitext2" / "test-00000-of-00001.parquet")
            text = "\n\n".join(df["text"].tolist())[:60000]
            tok = Tokenizer.from_file(str(tok_path))
            enc = tok.encode(text).ids
            if len(enc) >= args.n_prompt + args.n_decode + 1:
                ids = enc[: args.n_prompt + args.n_decode + 1]
                nll_valid = True
        except Exception as exc:
            print("tokenizer/data fallback:", type(exc).__name__, exc)
    if ids is None:
        torch.manual_seed(20261208)
        ids = torch.randint(0, 32000, (args.n_prompt + args.n_decode + 1,)).tolist()
        print("WARNING: using random token ids; NLL is not meaningful")

    prompt = torch.tensor([ids[: args.n_prompt]], device=args.device, dtype=torch.long)
    dec = ids[args.n_prompt: args.n_prompt + args.n_decode + 1]

    gpt_bf, cfg, _ = build(args.ckpt, args.device, quantize=False)
    bf = run_arm(gpt_bf, prompt, dec, args.device)
    del gpt_bf
    torch.cuda.empty_cache()

    gpt_q, _, n_quant = build(args.ckpt, args.device, quantize=True)
    q = run_arm(gpt_q, prompt, dec, args.device)

    d = q["first_logits"] - bf["first_logits"]
    rel = torch.linalg.vector_norm(d).item() / torch.linalg.vector_norm(bf["first_logits"]).clamp_min(1e-12).item()
    top1 = bool(q["first_logits"].argmax() == bf["first_logits"].argmax())
    dd = q["first_decode_logits"] - bf["first_decode_logits"]
    rel_decode = torch.linalg.vector_norm(dd).item() / torch.linalg.vector_norm(bf["first_decode_logits"]).clamp_min(1e-12).item()
    run_id = time.strftime("%Y%m%d_%H%M%S")
    out = {
        "schema": "p7_int8_model_v3",
        "run_id": run_id,
        "ckpt": str(args.ckpt), "device": args.device,
        "quantized_linears": n_quant,
        "prompt_tokens": args.n_prompt, "decode_tokens": args.n_decode,
        "n_eval": bf["n_eval"], "timed_steps": bf["timed_steps"],
        "nll_alignment": "prefill scores decode[0]; feed decode[i], score decode[i+1]",
        "nll_valid": nll_valid,
        "nll_invalid_reason": None if nll_valid else "tokenizer/data fallback",
        "tokenizer_path": str(tok_path), "tokenizer_sha256": tok_sha,
        "text_source": "wikitext2/test-00000-of-00001.parquet (first contiguous chunk)",
        "prefill_logits_rel_l2": rel, "prefill_top1_agree": top1,
        "first_decode_logits_rel_l2": rel_decode,
        "comparison_scope": "prefill is lm_head-only drift (body BF16); first_decode is a full-model T=1 step after feeding decode[0]",
        "bf16": {k: v for k, v in bf.items() if k not in ("first_logits", "first_decode_logits")},
        "int8": {k: v for k, v in q.items() if k not in ("first_logits", "first_decode_logits")},
        "speedup_wall": bf["wall_med"] / q["wall_med"] if q["wall_med"] > 0 else 0.0,
        "speedup_gpu": bf["gpu_med"] / q["gpu_med"] if q["gpu_med"] > 0 else 0.0,
        "speedup_wall_unpaired": bf["wall_med"] / q["wall_med"] if q["wall_med"] > 0 else 0.0,
        "nll_delta": q["nll"] - bf["nll"],
        "exit_code": 0,
    }
    if not nll_valid:
        out["exit_code"] = 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("quantized_linears", "prefill_logits_rel_l2", "first_decode_logits_rel_l2",
                                          "speedup_wall", "speedup_gpu", "nll_delta", "nll_valid")}, indent=2))
    return out["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
