# -*- coding: utf-8 -*-
"""G1B Cross-Model Generalization Runner (340M scale, existing checkpoint).

Uses the verified gdn340m checkpoint and gdn340m_adapter to run acceptance
at 340M scale, complementing the 1.3B acceptance already completed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "models"))

import gdn340m_adapter as g1b  # noqa: E402
import torch

DEFAULT_CKPT = ROOT / "checkpoints" / "gdn340m"
DEFAULT_OUT = ROOT / "results" / "end_to_end" / "g1b_cross_model_340m.json"


def _assert_triton_env() -> None:
    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise SystemExit(
            "FATAL: TRITON_DEFAULT_FP_FUSION must be explicitly 0 at launch. "
            "Set it in your shell before running this script."
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_acceptance(ckpt: Path, mode: str, device: str = "cpu") -> dict:
    """Run acceptance via gdn340m_adapter.acceptance_check."""
    run_id = f"g1b_cross_model_340m_{mode}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    out_path = ROOT / "results" / "end_to_end" / f"{run_id}.json"

    try:
        result = g1b.acceptance_check(
            model_dir=ckpt,
            seq_len=512,
            greedy_tokens=200,
            device=device,
            decode_mode=mode,
            seed=20261201,
            fla_attn_mode="fused_recurrent",
        )
        criteria = result.get("criteria", {})
        a = criteria.get("a_logits_rel_l2", {})
        b = criteria.get("b_greedy_match_rate", {})
        c = criteria.get("c_state_finite_shape", {})
        return {
            "mode": mode,
            "status": result.get("overall", "FAIL"),
            "rel_l2_max": a.get("value"),
            "prefill_rel_l2_max": a.get("prefill_max"),
            "decode_rel_l2_max": a.get("decode_steps_max"),
            "greedy_match": b.get("value"),
            "state_verdict": c.get("verdict"),
            "run_id": result.get("run_id", run_id),
            "out_path": str(out_path),
        }
    except Exception as e:
        return {
            "mode": mode,
            "status": "FAILED",
            "error": str(e),
            "run_id": run_id,
        }


def run_cross_model(ckpt: Path = DEFAULT_CKPT, out: str | None = None,
                    device: str = "cpu", model_id: str | None = None):
    _assert_triton_env()

    if out is None:
        out = str(DEFAULT_OUT)
    out_path = Path(out)
    if out_path.exists():
        raise FileExistsError(f"refuse-overwrite: {out_path}")

    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")

    # Auto-detect model_id from checkpoint directory if not provided
    if model_id is None:
        model_id = ckpt.name

    # Run acceptance for both modes
    results = {}
    for mode in ("fused", "two_pass"):
        print(f"[cross_model] Running {mode} acceptance on {ckpt}...")
        results[mode] = _run_acceptance(ckpt, mode, device)
        print(f"[cross_model] {mode} result: {results[mode]}")

    # Compute overall verdict
    both_pass = all(r.get("status") == "PASS" for r in results.values())

    # Get checkpoint sha256
    ckpt_sha256 = None
    for fname in ("model.safetensors", "pytorch_model.bin"):
        if (ckpt / fname).exists():
            ckpt_sha256 = _sha256_file(ckpt / fname)
            break

    payload = {
        "model_id": model_id,
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": ckpt_sha256,
        "device": device,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "results": results,
        "overall": "PASS" if both_pass else "FAIL",
    }

    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(json.dumps(payload, indent=2, default=str))
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--model-id", default=None,
                    help="Model identifier (default: derived from ckpt directory name)")
    args = ap.parse_args()
    run_cross_model(ckpt=Path(args.ckpt), out=args.out, device=args.device,
                    model_id=args.model_id)


if __name__ == "__main__":
    main()
