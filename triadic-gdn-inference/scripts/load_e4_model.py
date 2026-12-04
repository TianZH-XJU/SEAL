"""Stage 4D: load author E4 checkpoint on CPU, convert BF16 there, GPU smoke.

Windows only. Uses the author's model.py / GPTConfig and the vendored
cute_triadic_gdn module. Does not use AutoModel.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention"
CUTE = ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"
FLA = ROOT / "triadic-gdn-inference" / "third_party" / "flash-linear-attention"
for p in (AUTHOR, CUTE, FLA, ROOT / "triadic-gdn-inference" / "src" / "models"):
    sys.path.insert(0, str(p))

CKPT = ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors"
CONFIG = CKPT.parent / "config.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    import model as author_model
    from sm86_fallback import install
    install(author_model)
    GPT, GPTConfig = author_model.GPT, author_model.GPTConfig
    state = load_file(str(CKPT), device="cpu")
    gpt = GPT(GPTConfig(**cfg))
    missing, unexpected = gpt.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"state mismatch missing={len(missing)} unexpected={len(unexpected)}")
    dtype = getattr(torch, args.dtype)
    # Convert on CPU: never put the FP32 weights on the 4GB GPU first.
    gpt = gpt.to(dtype).to("cuda").eval()
    torch.manual_seed(20261126)
    idx = torch.randint(0, cfg["vocab_size"], (1, args.length), device="cuda")
    with torch.inference_mode():
        logits, _ = gpt(idx)
    finite = bool(torch.isfinite(logits).all())
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_sha256": __import__("hashlib").sha256(CKPT.read_bytes()).hexdigest(),
        "config": cfg,
        "dtype": args.dtype,
        "length": args.length,
        "logits_shape": list(logits.shape),
        "finite": finite,
        "param_count_m": sum(p.numel() for p in gpt.parameters()) / 1e6,
        "peak_memory_mb": torch.cuda.max_memory_allocated() / 2**20,
        "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION", "UNSET"),
    }
    out = args.out or (ROOT / "triadic-gdn-inference" / "results" / "correctness"
                       / f"model_load_{args.dtype}_L{args.length}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
