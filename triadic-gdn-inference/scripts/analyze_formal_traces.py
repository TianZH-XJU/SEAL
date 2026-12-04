"""E14 bottleneck census: CPU-only analysis of existing formal T3 Chrome traces.

Parses formal_L{128,512}_{fused,two_pass}_r{1,2}.trace.json (8 traces; r3 excluded
by pre-registered rule: L128 two_pass r3 = CUPTI kernel-duration contamination,
L512 fused r3 = clock confound). Groups kernel events under the six stage labels
via cat='gpu_user_annotation' intervals (pid/tid separated; innermost containing
interval wins; kernels outside any interval stay 'unattributed' — never forced).

Verdict rule (pre-registered, raw values only, no post-hoc reduction):
  kernel_sum_us_per_step / TPOT_ms_per_token(mode,L)  < 0.25   -> LAUNCH_BOUND_CONFIRMED
  0.25 <= ratio < 0.75                                    -> MIXED_GPU_LAUNCH
  ratio >= 0.75                                           -> GPU_DOMINATED
Endpoint ownership: 0.25 -> MIXED, 0.75 -> GPU_DOMINATED.
CUPTI inflates kernel durations (E13), so the raw ratio is an UPPER bound on the
GPU share and a LOWER bound on the launch share. No speedup/TPOT/gate claim.
"""
from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "triadic-gdn-inference" / "results" / "end_to_end"
STAGES = (
    "qkv_projection", "short_convolution", "gate_projection", "recurrent_kernel",
    "output_norm_projection", "residual_mlp_rmsnorm",
)
E7_TPOT_MS = {  # corrected E7 values, ms/token; denominators are mode-specific
    ("fused", 128): 153.691, ("two_pass", 128): 158.710,
    ("fused", 512): 154.265, ("two_pass", 512): 158.335,
}
PARAMS = 383_053_590
WEIGHT_BYTES = PARAMS * 2  # BF16 weights, one full read per decoded token
BANDWIDTH_GB_S = 192.0
BANDWIDTH_NOTE = "RTX 3050 Ti Laptop GDDR6 spec ~192 GB/s (vendor spec; not measured in this run)"
STEPS = 8


def classify_h1(ratio: float) -> str:
    """Pre-registered three-branch rule. Endpoints: 0.25 -> MIXED, 0.75 -> GPU_DOMINATED."""
    if ratio < 0.25:
        return "LAUNCH_BOUND_CONFIRMED"
    if ratio < 0.75:
        return "MIXED_GPU_LAUNCH"
    return "GPU_DOMINATED"


def roofline(tpot_ms: float) -> dict:
    floor_ms = WEIGHT_BYTES / (BANDWIDTH_GB_S * 1e9) * 1e3
    return {"weight_mb_per_token": WEIGHT_BYTES / 2**20,
            "bandwidth_note": BANDWIDTH_NOTE,
            "floor_ms_per_token": floor_ms,
            "gap_x": tpot_ms / floor_ms}


def parse_name(path: Path) -> tuple[str, int, int]:
    """formal_L512_two_pass_r2 -> ('two_pass', 512, 2); robust to the two_pass underscore."""
    stem = path.name.replace(".trace.json", "")
    head, rep = stem.rsplit("_r", 1)
    if head.endswith("_two_pass"):
        mode = "two_pass"
        head = head[: -len("_two_pass")]
    else:
        head, mode = head.rsplit("_", 1)  # rsplit returns [left, right]; mode is the tail
    length = int(head.split("_")[1][1:])
    return mode, length, int(rep)


def _percentile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def census_trace(path: Path) -> dict:
    events = json.loads(path.read_text(encoding="utf-8")).get("traceEvents", [])

    # Anchor intervals: GPU-side record_function ranges, keyed (pid, tid).
    anchors: dict[tuple, list] = {}
    for e in events:
        if e.get("cat") == "gpu_user_annotation" and e.get("name") in STAGES:
            a0, a1 = float(e["ts"]), float(e["ts"]) + float(e["dur"])
            anchors.setdefault((e.get("pid"), e.get("tid")), []).append((a0, a1, e["name"]))
    sorted_anchors = {}
    for key, ivs in anchors.items():
        ivs.sort()
        sorted_anchors[key] = ([iv[0] for iv in ivs], ivs)

    stage_count = {s: 0 for s in STAGES}
    stage_exec = {s: 0.0 for s in STAGES}
    stage_durs: dict[str, list[float]] = {s: [] for s in STAGES}
    una_count, una_exec = 0, 0.0
    una_durs: list[float] = []
    top: dict[str, dict] = {}
    kernels = [e for e in events if e.get("cat") == "kernel"]
    kts_all, kdur_all = [], []

    for k in kernels:
        kts, kdur = float(k["ts"]), float(k["dur"])
        kend = kts + kdur
        kts_all.append(kts)
        kdur_all.append(kdur)
        key = (k.get("pid"), k.get("tid"))
        stage = None
        if key in sorted_anchors:
            starts, ivs = sorted_anchors[key]
            i = bisect.bisect_right(starts, kts) - 1
            while i >= 0:  # innermost containing interval wins
                a0, a1, name = ivs[i]
                if a1 <= kts:
                    break
                if kts >= a0 and kend <= a1:
                    stage = name
                    break
                i -= 1
        if stage is None:
            una_count += 1
            una_exec += kdur
            una_durs.append(kdur)
        else:
            stage_count[stage] += 1
            stage_exec[stage] += kdur
            stage_durs[stage].append(kdur)
        rec = top.setdefault(k.get("name", "?"), {"count": 0, "exec_us": 0.0})
        rec["count"] += 1
        rec["exec_us"] += kdur

    total_exec = sum(stage_exec.values()) + una_exec
    total_count = sum(stage_count.values()) + una_count
    window_us = (max(kts_all) + max(kdur_all) - min(kts_all)) if kernels else 0.0
    return {
        "file": path.name,
        "kernels": total_count,
        "total_exec_us": total_exec,
        "window_us": window_us,
        "busy_fraction_window": (total_exec / window_us) if window_us else None,
        "unattributed_count": una_count,
        "unattributed_exec_us": una_exec,
        "attributed_exec_fraction": ((total_exec - una_exec) / total_exec) if total_exec else None,
        "unattributed_median_dur_us": median(una_durs) if una_durs else None,
        "stages": {
            s: {"kernel_count": stage_count[s], "exec_us": stage_exec[s],
                "exec_share": (stage_exec[s] / total_exec) if total_exec else None,
                "median_dur_us": median(stage_durs[s]) if stage_durs[s] else None,
                "p90_dur_us": _percentile(stage_durs[s], 0.9)} for s in STAGES},
        "top_kernels": sorted(({"name": n, "count": r["count"], "exec_us": r["exec_us"]}
                               for n, r in top.items()),
                              key=lambda r: r["exec_us"], reverse=True)[:20],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=OUTDIR)
    ap.add_argument("--out", type=Path, default=OUTDIR / "e14_kernel_census.json")
    args = ap.parse_args()
    files = sorted(p for p in args.root.glob("formal_L*_r[12].trace.json"))
    rows = [census_trace(p) for p in files]

    groups: dict[tuple, list] = {}
    for p, r in zip(files, rows):
        mode, length, _rep = parse_name(p)
        groups.setdefault((mode, length), []).append(r)

    config_rows = []
    for (mode, length), items in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        per_step = [i["total_exec_us"] / STEPS for i in items]
        tpot = E7_TPOT_MS[(mode, length)]
        ratios = [v / 1e3 / tpot for v in per_step]      # us/step -> ms/step / (ms/token)
        ratio_mean = sum(ratios) / len(ratios)
        config_rows.append({
            "mode": mode, "length": length, "n_runs": len(items),
            "run_files": [i["file"] for i in items],
            "kernel_sum_us_per_step_mean": sum(per_step) / len(per_step),
            "kernel_sum_over_tpot_raw_mean": ratio_mean,
            "per_run_ratios": ratios,
            "h1_branch": classify_h1(ratio_mean),
            "tpot_ms_per_token": tpot,
            "roofline": roofline(tpot),
            "busy_fraction_window_mean": (sum(i["busy_fraction_window"] for i in items
                                              if i["busy_fraction_window"] is not None) / len(items)),
            "kernels_per_step_mean": sum(i["kernels"] for i in items) / len(items) / STEPS,
            "attributed_exec_fraction_mean": (sum(i["attributed_exec_fraction"] for i in items
                                                  if i["attributed_exec_fraction"] is not None) / len(items)),
            "stage_exec_share_mean": {s: (sum(i["stages"][s]["exec_share"] or 0.0
                                              for i in items) / len(items)) for s in STAGES},
            "stage_kernel_count_per_step_mean": {s: (sum(i["stages"][s]["kernel_count"] for i in items)
                                                     / len(items) / STEPS) for s in STAGES},
            "stage_median_dur_us_mean": {s: (sum(i["stages"][s]["median_dur_us"] or 0.0
                                                 for i in items) / len(items)) for s in STAGES},
        })

    h8 = []
    for length in (128, 512):
        f = next((c for c in config_rows if c["length"] == length and c["mode"] == "fused"), None)
        t = next((c for c in config_rows if c["length"] == length and c["mode"] == "two_pass"), None)
        if not (f and t):
            continue
        stages = [s for s in STAGES if s != "recurrent_kernel"]
        diffs = [{
            "stage": s,
            "count_diff_pct": abs(f["stage_kernel_count_per_step_mean"][s]
                                  - t["stage_kernel_count_per_step_mean"][s])
            / max(1e-9, (f["stage_kernel_count_per_step_mean"][s]
                         + t["stage_kernel_count_per_step_mean"][s]) / 2) * 100,
            "exec_share_abs_diff": abs(f["stage_exec_share_mean"][s] - t["stage_exec_share_mean"][s]),
        } for s in stages]
        h8.append({"length": length,
                   "max_count_diff_pct": max(d["count_diff_pct"] for d in diffs),
                   "max_exec_share_abs_diff": max(d["exec_share_abs_diff"] for d in diffs),
                   "h8_consistent_lt5pct": max(d["count_diff_pct"] for d in diffs) < 5.0})

    out = {
        "schema_version": "e14_kernel_census_v1",
        "registered_rule": ("raw kernel-sum/TPOT: <0.25 LAUNCH_BOUND_CONFIRMED; "
                            "[0.25,0.75) MIXED_GPU_LAUNCH; >=0.75 GPU_DOMINATED; "
                            "CUPTI inflation makes the ratio an upper bound on GPU share"),
        "n_traces": len(rows),
        "excluded": "r3 runs (L128 two_pass r3 CUPTI contamination; L512 fused r3 clock confound)",
        "configs": config_rows,
        "h8_mode_consistency": h8,
        "traces": rows,
        "note": ("CPU-only census of existing traces; profile wall is NOT TPOT; no bootstrap/CI; "
                  "no speedup or gate claim; unattributed kernels kept, never forced into stages."),
    }
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "n_traces": len(rows),
        "configs": [{"mode": c["mode"], "L": c["length"],
                     "ratio": round(c["kernel_sum_over_tpot_raw_mean"], 4),
                     "branch": c["h1_branch"],
                     "kernels_per_step": round(c["kernels_per_step_mean"], 1),
                     "gap_x": round(c["roofline"]["gap_x"], 1),
                     "mlp_exec_share": round(c["stage_exec_share_mean"]["residual_mlp_rmsnorm"], 3),
                     "conv_exec_share": round(c["stage_exec_share_mean"]["short_convolution"], 3)}
                    for c in config_rows],
        "h8": h8,
    }, indent=2))


if __name__ == "__main__":
    main()
