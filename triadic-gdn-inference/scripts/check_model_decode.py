"""E4 real-model prefill/decode check: three-way logits + decode TPOT.

Windows only. Uses the author's 383M checkpoint, FLA chunkwise prefill and
selectable decode: fused / two_pass / reference.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention"
CUTE = ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"
MODELS = ROOT / "triadic-gdn-inference" / "src" / "models"
for p in (AUTHOR, CUTE, MODELS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CKPT = ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors"
CONFIG = CKPT.parent / "config.json"


def load_model():
    import model as author_model
    from triadic_gdn_decode import install
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    gpt = author_model.GPT(author_model.GPTConfig(**cfg))
    gpt.load_state_dict(load_file(str(CKPT), device="cpu"), strict=True)
    gpt = gpt.to(torch.bfloat16).to("cuda").eval()
    install(author_model, gpt)
    return cfg, gpt


def run_mode(gpt, prompt, tokens, mode):
    import triadic_gdn_decode as d
    d.reset_states()
    d.set_mode(mode)
    with torch.inference_mode():
        gpt._hidden(prompt, None, None, None)   # prefill -> states + conv history
        out = []
        for t in range(tokens.shape[1]):
            out.append(gpt.decode_step(tokens[:, t:t + 1]))
    torch.cuda.synchronize()
    return torch.cat(out, dim=1)


def per_token_us(total_us: float, n_tokens: int) -> float:
    """Convert CUDA Event elapsed ms to per-token microseconds.

    IMPORTANT: `len(tokens)` is the BATCH dimension, not the token count.
    The caller must pass `tokens.shape[1]`.
    """
    if n_tokens <= 0:
        raise ValueError("n_tokens must be positive")
    return total_us / n_tokens


def time_mode(gpt, prompt, tokens, mode, repeat=1):
    import triadic_gdn_decode as d
    d.reset_states()
    d.set_mode(mode)
    with torch.inference_mode():
        gpt._hidden(prompt, None, None, None)
        for t in range(2):
            gpt.decode_step(tokens[:, t:t + 1])
        torch.cuda.synchronize()
        samples = []
        for _ in range(repeat):
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record()
            for t in range(tokens.shape[1]):
                gpt.decode_step(tokens[:, t:t + 1])
            t1.record()
            t1.synchronize()
            samples.append(per_token_us(t0.elapsed_time(t1) * 1000.0,
                                        tokens.shape[1]))
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=32)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--timing-repeat", type=int, default=3)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    cfg, gpt = load_model()
    torch.manual_seed(20261126)
    prompt = torch.randint(0, cfg["vocab_size"], (1, args.length), device="cuda")
    tokens = torch.randint(0, cfg["vocab_size"], (1, args.steps), device="cuda")

    ref = run_mode(gpt, prompt, tokens, "reference")
    two = run_mode(gpt, prompt, tokens, "two_pass")
    fused = run_mode(gpt, prompt, tokens, "fused")

    def err(a, b):
        d = (a.float() - b.float()).abs()
        denom = float(b.float().abs().max().clamp_min(1e-6))
        return {"max": float(d.max()), "mean": float(d.mean()),
                "ref_max_abs": denom, "relative_max": float(d.max()) / denom}

    timings = {m: time_mode(gpt, prompt, tokens, m, args.timing_repeat)
               for m in ("reference", "two_pass", "fused")}
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_sha256": __import__("hashlib").sha256(CKPT.read_bytes()).hexdigest(),
        "config": cfg, "length": args.length, "steps": args.steps,
        "dtype": "bfloat16", "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION", "UNSET"),
        "seed": 20261126,
        "kernel_config": {
            "fused": {"block_v": 16, "num_warps": 8},
            "two_pass": {"block_v": 8, "num_warps": 4},
            "reference": "fla.naive_recurrent_triadic_gdn",
            "prefill": "fla.chunk_triadic_gdn (SM86 fallback for author CuTE)",
        },
        "state_count_per_mode": 24,
        "finite": {m: bool(torch.isfinite(x).all()) for m, x in
                   (("reference", ref), ("two_pass", two), ("fused", fused))},
        "logits_error": {"fused_vs_reference": err(fused, ref),
                         "fused_vs_two_pass": err(fused, two),
                         "two_pass_vs_reference": err(two, ref)},
        "us_per_token": {m: {"samples": s, "p50": statistics.median(s)}
                         for m, s in timings.items()},
        "peak_memory_mb": torch.cuda.max_memory_allocated() / 2**20,
    }
    out = args.out or (ROOT / "triadic-gdn-inference" / "results" / "end_to_end"
                       / f"decode_check_L{args.length}_S{args.steps}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
