"""G1 cross-model replication probe (PHASE_G_PLAN G1 pre-registration).

Measures on GDN 340M (E=1 instance) with OUR fused decode kernels:
  - A/step: direct uninstrumented 16-step decode wall (OPT-3 Regime A protocol)
  - G_ub/step: GPU-busy lower bound = sum of CUDA kernel durations in a profiled
    16-step window / 16 (torch.profiler CUDA activities; wall not used from the
    profiled run — overhead does not enter the kernel-time sum)
  - kernel census: per-kernel GPU-time shares for the top-2 share test

Pre-registered verdicts (PHASE_G_PLAN G1):
  CROSS_MODEL_REPLICATED : top-2 kernel share > 50% AND A/step > G_ub*1.5
  PARTIAL_REPLICATION    : A/step > G_ub*1.5 but structure differs
  NOT_REPLICATED         : A/step <= G_ub*1.5
  (three-way A/step alignment tolerance 10% -> CONSISTENT/DIVERGENT reported as-is)

Usage:
  TRITON_DEFAULT_FP_FUSION=0 python scripts/g1_replication_probe.py
Exit: 0 on measurement complete (verdict is data, not a gate).
Refuses to overwrite results/end_to_end/opt_g1_replication.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for p in (HERE, ROOT / "triadic-gdn-inference" / "src" / "models",
          ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention",
          ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn",
          ROOT / "triadic-gdn-inference" / "third_party" / "flash-linear-attention"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
OUTDIR = ROOT / "triadic-gdn-inference" / "results" / "end_to_end"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT / "triadic-gdn-inference" /
                                                 "checkpoints" / "gdn340m"))
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--mode", default="fused", choices=("fused", "two_pass"))
    ap.add_argument("--side", default="ours", choices=("ours", "official"),
                    help="ours = our decode kernels; official = FLA fused_recurrent "
                         "(three-way A/step alignment, PHASE_G_PLAN G1 (f))")
    ap.add_argument("--out", type=Path, default=OUTDIR / "opt_g1_replication.json")
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0")
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    import torch
    import gdn340m_adapter as A

    import json as _json
    vocab = _json.loads(
        (Path(args.model_dir) / "config.json").read_text(encoding="utf-8")
    )["vocab_size"]
    if args.side == "official":
        sess = A.load_fla_reference(args.model_dir, device="cuda",
                                    attn_mode="fused_recurrent")
        prefill_impl = "fla_fused_recurrent_official"
    else:
        gpt, cfg = A.load_gdn340m(args.model_dir)
        sess = A.GDN340MSession(gpt, device="cuda", decode_mode=args.mode)
        prefill_impl = None  # filled from prefill() below
    torch.manual_seed(args.seed)
    prompt = torch.randint(0, vocab, (1, args.length),
                           device="cuda", dtype=torch.long)
    tokens = torch.randint(0, vocab, (1, args.warmup + args.steps),
                           device="cuda", dtype=torch.long)

    with torch.inference_mode():
        pref = sess.prefill(prompt)          # stepwise fp32 fallback as in acceptance
        prefill_impl = pref.get("prefill_impl", prefill_impl or "unknown")
        for t in range(args.warmup):
            sess.decode_one(int(tokens[0, t]))
        torch.cuda.synchronize()
        # ---- A/step: direct uninstrumented window ----
        t0 = time.perf_counter()
        for t in range(args.warmup, args.warmup + args.steps):
            sess.decode_one(int(tokens[0, t]))
        torch.cuda.synchronize()
        wall_us = (time.perf_counter() - t0) * 1e6
        a_step_ms = wall_us / args.steps / 1000.0

        # ---- G_ub: profiled window (kernel-time sum only) ----
        activities = [torch.profiler.ProfilerActivity.CPU,
                      torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as prof:
            for t in range(args.warmup, args.warmup + args.steps):
                sess.decode_one(int(tokens[0, t]))
            torch.cuda.synchronize()
        # exclusive CUDA time per event — E14 precedent: kernel-category events only.
        # CA replication audit: aten::* wrappers double-count child kernels
        # (aten::mm self_dev == ampere_sgemm self_dev). This torch build exposes no
        # `.cat`, so classify by name prefix (real kernels never start with aten::/cuda/c10::).
        EXCLUDE = ("aten::", "cuda", "c10::", "Activity", "Memcpy", "memcpy",
                   "plugin", "nvtx", "cudaDevice")
        kernel_us = 0.0
        per_kernel: dict[str, float] = defaultdict(float)
        for ev in prof.key_averages():
            key = ev.key
            if key.startswith(EXCLUDE) or "emcpy" in key:
                continue
            us = getattr(ev, "self_device_time_total", 0) or 0
            if us <= 0:
                continue
            kernel_us += us
            per_kernel[key] += us
        if kernel_us <= 0:
            raise RuntimeError("profiler produced no kernel-category GPU time — "
                               "classification filter must be fixed, not reported")
        g_ub_step_ms = (kernel_us / args.steps) / 1000.0

    total = sum(per_kernel.values()) or 1.0
    shares = sorted(((k, v / total) for k, v in per_kernel.items()),
                    key=lambda x: -x[1])
    top2 = sum(s for _, s in shares[:2])
    d_ratio = a_step_ms / g_ub_step_ms if g_ub_step_ms > 0 else float("inf")

    if d_ratio > 1.5 and top2 > 0.50:
        verdict = "CROSS_MODEL_REPLICATED"
    elif d_ratio > 1.5:
        verdict = "PARTIAL_REPLICATION"
    else:
        verdict = "NOT_REPLICATED"

    payload = {
        "schema_version": "g1_replication_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": "m-a-p/340M-20B-GatedDeltaNet-pure-baseline",
        "side": args.side,
        "mode": args.mode, "prefill_impl": prefill_impl,
        "length": args.length, "steps": args.steps, "warmup": args.warmup,
        "seed": args.seed,
        "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION"),
        "A_step_ms": a_step_ms, "G_ub_step_ms": g_ub_step_ms,
        "D_A_over_Gub": d_ratio,
        "top2_kernel_share": top2,
        "kernel_census": [{"kernel": k, "share": s} for k, s in shares[:15]],
        "verdict": verdict,
        "pre_registered": ("CROSS_MODEL_REPLICATED: top2>50% and D>1.5; "
                           "PARTIAL: D>1.5 only; NOT_REPLICATED: D<=1.5"),
        "note": "uninstrumented A/step + profiled kernel-time G_ub; wall from "
                "profiled run excluded; disclosure: prefill uses stepwise fallback "
                "(FLA chunk SMEM 132612>101376 on this GPU)",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in
                      ("A_step_ms", "G_ub_step_ms", "D_A_over_Gub",
                       "top2_kernel_share", "verdict", "prefill_impl")}, indent=2))
    print("top5:", shares[:5])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
