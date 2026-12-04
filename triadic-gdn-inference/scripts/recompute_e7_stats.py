"""Offline recomputation of E7 statistics; reads preserved raw JSON only.

No GPU, no new experiment. Raw `us_per_token.samples` are total microseconds
for a 16-token decode loop; this script derives per-token statistics by
dividing by `steps` (tokens.shape[1]), the correct denominator.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
E2E = ROOT / "triadic-gdn-inference" / "results" / "end_to_end"


def custom_order_statistic(sorted_vals, frac):
    """Custom order statistic index `int(frac*n)-1`, NOT standard nearest-rank.

    With n=5, p90 and p95 both select the 4th sorted value. This is retained
    only to keep historical numbers reproducible; it is not a reliable tail
    latency estimate and must not be compared with other quantile methods.
    """
    return sorted_vals[int(frac * len(sorted_vals)) - 1]


def stats(vals):
    s = sorted(vals)
    return {"p50_us": statistics.median(s), "p90_us": custom_order_statistic(s, 0.9),
            "p95_us": custom_order_statistic(s, 0.95), "min_us": s[0], "max_us": s[-1],
            "mean_us": statistics.mean(s),
            "sd_us": statistics.stdev(s) if len(s) > 1 else 0.0}


def main():
    out = {"source": "raw E7 JSON preserved; no GPU rerun",
           "baseline_commit": "362ed120fee5f746332e67e222b96bde81c332fc",
           "denominator": "steps=16 = tokens.shape[1]; len(tokens)=1 is batch",
           "unit_rule": "elapsed_ms*1000 = total microseconds; /16 = microseconds per token; /1000 = ms per token",
           "quantile_definition": "custom order statistic int(frac*n)-1, NOT nearest-rank; n=5 -> p90=p95=4th sorted value; do not use as reliable tail latency",
           "lengths": {}}
    for L in (128, 512):
        raw = json.loads((E2E / f"decode_check_L{L}_S16.json").read_text(encoding="utf-8"))
        steps = int(raw["steps"])
        modes = {}
        for mode, rec in raw["us_per_token"].items():
            total = stats(rec["samples"])
            per = stats([v / steps for v in rec["samples"]])
            modes[mode] = {"total_16token_loop_us": total,
                           "per_token_us": per,
                           "per_token_ms_p50": per["p50_us"] / 1000.0}
        modes["speedup_two_pass_over_fused"] = (
            modes["two_pass"]["per_token_us"]["p50_us"]
            / modes["fused"]["per_token_us"]["p50_us"])
        modes["p90_speedup_two_pass_over_fused"] = (
            modes["two_pass"]["per_token_us"]["p90_us"]
            / modes["fused"]["per_token_us"]["p90_us"])
        modes["transfer_rate"] = (
            (modes["speedup_two_pass_over_fused"] - 1.0) / (1.809 - 1.0))
        out["lengths"][str(L)] = modes
    p = E2E / "e7_recomputed_stats.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({L: {m: round(modes[m]["per_token_ms_p50"], 3)
                          for m in ("fused", "two_pass", "reference")}
                      for L, modes in out["lengths"].items()}, indent=2))


if __name__ == "__main__":
    main()
