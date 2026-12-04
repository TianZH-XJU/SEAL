# -*- coding: utf-8 -*-
"""G1B NLL gate runner (plan §3, preregistered protocol):

- Side: official FLA GatedDeltaNetForCausalLM with attn_mode=fused_recurrent
- Dataset: WikiText2 validation, 1024 context, 8 samples
- Threshold: NLL > 9.5 -> ABORT_FLOOR
- Swap-probe: flip gate/up order for ALL 24 layers, then rerun
- Environment: assert TRITON_DEFAULT_FP_FUSION=0 at startup (do not silently set)
- Output: result JSON, refuse-overwrite
- Exit code: 0 = PASS, 2 = ABORT_FLOOR
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "models"))

import gdn1300m_adapter as g1b  # noqa: E402

DEFAULT_CKPT = ROOT / "checkpoints" / "gdn1300m"
DEFAULT_OUT = ROOT / "results" / "end_to_end" / "nll_gate_g1b_official_fused_recurrent.json"


def _assert_triton_env() -> None:
    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise SystemExit(
            "FATAL: TRITON_DEFAULT_FP_FUSION must be explicitly 0 at launch. "
            "Set it in your shell before running this script."
        )


def run(ckpt=DEFAULT_CKPT, out=DEFAULT_OUT, device="cpu", model_dtype=None):
    _assert_triton_env()
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"refuse-overwrite: {out}")
    # Use official FLA fused_recurrent side as preregistered.
    res = g1b.nll_gate_g1b(
        ckpt,
        out_path=out,
        device=device,
        swap_probe=True,
        official_fused_recurrent=True,
        n_samples=8,
        ctx_len=1024,
        model_dtype=model_dtype,
    )
    print(json.dumps(res, indent=2, default=str))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--model-dtype", default=None, choices=("float32", "bfloat16", "float16"))
    args = ap.parse_args()
    run(ckpt=args.ckpt, out=args.out, device=args.device, model_dtype=args.model_dtype)


if __name__ == "__main__":
    main()
