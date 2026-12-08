"""P6 step-0 full-vocab logits sidecar.

Runs the same four arms / prefill / one decode step as the P6 correctness pass
for the confirmatory seeds, and saves the full-vocabulary logits as a single
.npz ([n_seeds, 4, vocab] float32). This supplies the PHASE_II_PLAN:250
step-0 logit sidecar without re-running the timed loop.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

if __import__("os").environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
    raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0")

import p6_end_to_end_system as p6  # noqa: E402

ARMS = p6.ARMS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=p6.ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20263702, 20263752)))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    gpt, cfg, arenas = p6.build(args.ckpt, args.device, len(ARMS))
    arena_of = dict(zip(ARMS, arenas))
    vocab = cfg.get("vocab_size", 32000)
    rows = []
    sha_rows = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        input_ids = torch.randint(0, vocab, (1, 128), device=args.device)
        idx = input_ids[:, -1:].clone()
        per_seed = []
        per_seed_sha = {}
        for arm in ARMS:
            mode, fc = p6.ARM_CFG[arm]
            p6.use_arena(gpt, arena_of[arm])
            p6.set_mode(mode)
            p6.set_fused_conv(fc)
            p6.reset_states()
            with torch.no_grad():
                _ = gpt(input_ids)
            op, of = p6._capture_safe_patch(gpt, 1)
            try:
                with torch.no_grad():
                    out = gpt(idx)
                logits = out[0].detach().float().cpu().contiguous()
            finally:
                p6._unpatch(gpt, op, of)
            per_seed.append(logits.reshape(-1).numpy())
            per_seed_sha[arm] = hashlib.sha256(logits.numpy().tobytes()).hexdigest()
        rows.append(np.stack(per_seed))
        sha_rows.append(per_seed_sha)
        print(f"[P6-LOGITS] seed={seed} ok", flush=True)

    arr = np.stack(rows)  # [n_seeds, 4, vocab]
    np.savez_compressed(
        args.out,
        logits=arr,
        seeds=np.array(args.seeds, dtype=np.int64),
        arms=np.array(ARMS),
        manifest=json.dumps({"schema": "p6_step0_logits_v1", "shape": list(arr.shape),
                             "dtype": str(arr.dtype), "sha_rows": sha_rows}),
    )
    print(f"[P6-LOGITS] saved {args.out} shape={arr.shape} bytes={args.out.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
