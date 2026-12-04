"""OPT-4 isolated GEMV/GEMM weight-streaming microbench (five-role loop #2, plan v2 CA-PASSed).

NO profiler, NO record_function. Isolated hot-loop timing of the real weight-stream
path of the E4 decode step, per family, using REAL checkpoint weights read lazily
from safetensors (F32 -> .to(bfloat16) -> .cuda(), same path as load_e4_model.py:48),
with BF16 inputs and torch.nn.functional.linear (same aten path as nn.Linear.__call__).

Pre-registered adjudication (all pinned before measurement):
  - adjudication basis: AGGREGATE utilization (sum bytes / sum wall_us, per-family weighted)
  - timing basis: wall (perf_counter, sync at block ends only); CUDA Event recorded in
    parallel as descriptive only - never added, never substituted
  - bytes = weight bytes + bias bytes (activation streams not counted - weight-stream view)
  - branches (aggregate util endpoints pinned): >=0.60 WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED;
    [0.30,0.60) WEIGHT_STREAM_SUB_ROOFLINE; <0.30 WEIGHT_STREAM_FAR_OFF_ROOFLINE
  - sanity anchor (aggregate): sum(family wall_us/call * calls/step) must be <= the E14
    G_ub constants (CUPTI-inflated upper bounds) - exceeding them triggers investigation
  - D2D memcpy reference band (>=256MB device-to-device; H2D forbidden - PCIe, not DRAM)
Isolated != in-situ: the census remains the structural evidence for in-situ shares.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from profile_model_decode import CKPT, OUTDIR, subprocess_check  # noqa: E402

SCHEMA_VERSION = "opt4_gemv_microbench_v1"
SPEC_GB_S = 192.0
SPEC_NOTE = "vendor spec ~192 GB/s (not measured in this repo)"
WARMUP_REPS = 20
FAMILIES = (  # name, weight key template, out_features, bias, calls_per_step
    ("qkv_proj", "transformer.h.{i}.attn.qkv_proj.weight", 3136, False, 24),
    ("gate_proj", "transformer.h.{i}.attn.gate_proj.weight", 168, False, 24),
    ("gate_out", "transformer.h.{i}.attn.gate_out.weight", 1024, True, 24),
    ("o_proj", "transformer.h.{i}.attn.o_proj.weight", 1024, False, 24),
    ("gate_up_proj", "transformer.h.{i}.mlp.gate_up_proj.weight", 5632, False, 24),
    ("down_proj", "transformer.h.{i}.mlp.down_proj.weight", 1024, False, 24),
    ("lm_head", "lm_head.weight", 32000, False, 1),
)
G_UB_US = {"L128_fused": 73_983.0, "L128_two_pass": 75_903.0,
           "L512_fused": 84_891.0, "L512_two_pass": 76_706.0}
N_LAYERS = 24


def classify_opt4(util: float) -> str:
    """Pre-registered aggregate-util branches; endpoints: 0.60 -> MEMORY_BOUND, 0.30 -> SUB_ROOFLINE."""
    if util >= 0.60:
        return "WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED"
    if util >= 0.30:
        return "WEIGHT_STREAM_SUB_ROOFLINE"
    return "WEIGHT_STREAM_FAR_OFF_ROOFLINE"


def family_bytes(out_features: int, in_features: int, bias: bool) -> int:
    """Weight-stream bytes: weights + bias (2 bytes/entry, BF16 after conversion)."""
    return (out_features * in_features + (out_features if bias else 0)) * 2


def aggregate_util(rows: list[dict]) -> float:
    """Adjudication basis: sum(bytes*reps) / sum(wall_us*reps) -> GB/s aggregate."""
    total_bytes = sum(r["bytes_per_call"] * r["reps"] for r in rows)
    total_us = sum(r["wall_us_per_call"] * r["reps"] for r in rows)
    return total_bytes / (total_us / 1e6) / 1e9 if total_us else 0.0  # GB/s


def aggregate_util_vs_spec(rows: list[dict], spec_gb_s: float = SPEC_GB_S) -> float:
    """UTILIZATION (dimensionless): aggregate GB/s / spec. The only verdict input."""
    return aggregate_util(rows) / spec_gb_s


def per_step_share_us(rows: list[dict]) -> float:
    return sum(r["wall_us_per_call"] * r["calls_per_step"] for r in rows)


def _load_family(name: str, key_tpl: str, out_features: int, bias: bool):
    """F32 lazy read -> BF16 -> cuda for all 24 layers (or the single lm_head)."""
    from safetensors import safe_open
    f = safe_open(str(CKPT), framework="pt", device="cpu")
    layers = []
    for i in range(N_LAYERS if "{i}" in key_tpl else 1):
        key = key_tpl.format(i=i) if "{i}" in key_tpl else key_tpl
        w = f.get_tensor(key).to(torch.bfloat16)
        b = f.get_tensor(key.replace(".weight", ".bias")).to(torch.bfloat16) if bias else None
        layers.append((w.cuda(), b.cuda() if b is not None else None))
    in_features = layers[0][0].shape[1]
    return name, layers, in_features


def time_family(layers, in_features: int, n: int):
    """Isolated hot loop: BF16 input, F.linear, wall + event dual-track, sync only at ends."""
    x = torch.randn(1, in_features, device="cuda", dtype=torch.bfloat16)
    for w, b in layers:  # warmup: every layer once, sync per layer (cuBLAS init + clocks)
        F.linear(x, w, b)
        torch.cuda.synchronize()
    for _ in range(WARMUP_REPS - 1):
        for w, b in layers:
            F.linear(x, w, b)
        torch.cuda.synchronize()
    ev_a, ev_b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ev_a.record()
    for _ in range(n):
        for w, b in layers:
            F.linear(x, w, b)
    ev_b.record()
    torch.cuda.synchronize()
    wall_us = (time.perf_counter() - t0) * 1e6
    event_us = ev_a.elapsed_time(ev_b) * 1e3
    calls = n * len(layers)
    return {"wall_us_per_call": wall_us / calls, "event_us_per_call": event_us / calls,
            "reps": n, "layers": len(layers)}


def memcpy_d2d_reference(min_bytes: int = 256 * 2**20) -> dict:
    """D2D copy_() bandwidth reference (descriptive; H2D forbidden - PCIe)."""
    src = torch.empty(min_bytes // 2, dtype=torch.bfloat16, device="cuda")
    dst = torch.empty_like(src)
    for _ in range(3):
        dst.copy_(src)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        dst.copy_(src)
    torch.cuda.synchronize()
    s = (time.perf_counter() - t0) / 10
    return {"mode": "D2D copy_()", "bytes": min_bytes, "seconds_per_copy": s,
            "gb_s": min_bytes / s / 1e9, "note": "descriptive reference; not a spec substitute"}


def run(n: int, smoke: bool, families: tuple = FAMILIES) -> dict:
    import os
    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise RuntimeError("TRITON_DEFAULT_FP_FUSION must be explicitly 0")
    rows = []
    for name, key_tpl, out_features, bias, calls_per_step in families:
        fam, layers, in_features = _load_family(name, key_tpl, out_features, bias)
        timing = time_family(layers, in_features, n)
        bytes_per_call = family_bytes(out_features, in_features, bias)
        gbps = bytes_per_call / (timing["wall_us_per_call"] / 1e6) / 1e9
        rows.append({"family": name, "in_features": in_features, "out_features": out_features,
                     "bias": bias, "calls_per_step": calls_per_step,
                     "bytes_per_call": bytes_per_call, **timing,
                     "gb_s_wall": gbps, "util_vs_spec": gbps / SPEC_GB_S,
                     "per_family_verdict": classify_opt4(gbps / SPEC_GB_S)})
    agg_util = aggregate_util_vs_spec(rows)
    per_step = per_step_share_us(rows)
    sanity = {k: ("pass" if per_step <= v else "FAIL") for k, v in G_UB_US.items()}
    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_commit": subprocess_check(),
        "fp_fusion": "0",
        "smoke": smoke, "n_reps": n, "warmup_reps": WARMUP_REPS,
        "weight_source": "real checkpoint (F32 lazy read -> .to(bfloat16) -> .cuda(), load_e4_model.py:48 path)",
        "isolated_not_in_situ": True,
        "families": rows,
        "aggregate_gb_s": aggregate_util(rows),
        "aggregate_util_vs_spec": agg_util,
        "aggregate_verdict": classify_opt4(agg_util),
        "per_step_weight_stream_us": per_step,
        "sanity_anchor_per_step_le_g_ub": sanity,
        "spec_note": SPEC_NOTE,
        "memcpy_d2d_reference": memcpy_d2d_reference() if not smoke else None,
        "correctness_rel_logits": "N/A (isolated operator timing; no model output involved)",
        "finite_guard": bool(all(torch.isfinite(torch.tensor(r["wall_us_per_call"])) for r in rows)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    n = 20 if args.smoke else args.n
    families = (("gate_up_proj", FAMILIES[4][1], 5632, False, 24),) if args.smoke else FAMILIES
    result = run(n, args.smoke, families)
    result["run_id"] = args.run_id
    OUTDIR.mkdir(parents=True, exist_ok=True)
    dst = OUTDIR / f"opt4_{args.run_id}.json"
    if dst.exists():
        raise SystemExit(f"refusing to overwrite {dst}")
    dst.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "run_id": args.run_id, "smoke": args.smoke,
        "aggregate_util_vs_spec": round(result["aggregate_util_vs_spec"], 4),
        "aggregate_verdict": result["aggregate_verdict"],
        "per_step_weight_stream_us": round(result["per_step_weight_stream_us"], 1),
        "sanity": result["sanity_anchor_per_step_le_g_ub"],
        "memcpy_d2d_gb_s": (round(result["memcpy_d2d_reference"]["gb_s"], 1)
                            if result["memcpy_d2d_reference"] else None),
        "families": [{"family": r["family"], "wall_us_per_call": round(r["wall_us_per_call"], 2),
                      "gb_s_wall": round(r["gb_s_wall"], 1), "util": round(r["util_vs_spec"], 3)}
                     for r in result["families"]],
    }, indent=2))


if __name__ == "__main__":
    main()
