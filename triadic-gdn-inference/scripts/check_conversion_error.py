"""Measure FP32 -> BF16 checkpoint weight conversion error on the E4 model."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors"


def main():
    state = load_file(str(CKPT), device="cpu")
    max_abs, max_rel, sum_abs, n = 0.0, 0.0, 0.0, 0
    worst = None
    for name, fp32 in state.items():
        bf16 = fp32.to(torch.bfloat16).float()
        d = (fp32 - bf16).abs()
        m = float(d.max())
        r = m / max(float(fp32.abs().max()), 1e-12)
        if m > max_abs:
            max_abs, worst = m, name
        max_rel = max(max_rel, r)
        sum_abs += float(d.mean())
        n += 1
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_sha256": hashlib.sha256(CKPT.read_bytes()).hexdigest(),
        "tensors": n,
        "max_abs_weight_error": max_abs,
        "mean_abs_weight_error": sum_abs / n,
        "max_relative_weight_error": max_rel,
        "worst_tensor": worst,
        "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION", "UNSET"),
        "note": "checkpoint weight conversion only; logits-level FP32 vs BF16 comparison requires model-dtype plumbing in SM86 fallback",
    }
    p = ROOT / "triadic-gdn-inference" / "results" / "correctness" / "conversion_error.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
