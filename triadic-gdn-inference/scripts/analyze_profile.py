"""Pure-JSON analyzer for Phase 1 profile outputs (no GPU, no experiment)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "triadic-gdn-inference" / "results" / "end_to_end"
STAGE_LABELS = (
    "qkv_projection", "short_convolution", "gate_projection", "recurrent_kernel",
    "output_norm_projection", "residual_mlp_rmsnorm", "host_dispatch_launch_gap",
)
OP_SPEEDUP = 1.809
E7_OBSERVED = {"128": 1.032653, "512": 1.026383}


def amdahl_predicted(recurrent_share: float, op_speedup: float = OP_SPEEDUP) -> float:
    """fused-vs-two_pass device-total speedup = two_pass_time / fused_time.

    >1 means fused is faster — same direction as the E7 observed TPOT speedups.
    Never report its reciprocal; the direction is fixed by contract."""
    r = float(recurrent_share)
    if not 0.0 <= r <= 1.0:
        raise ValueError("recurrent_share must be within [0, 1]")
    return 1.0 / (r / op_speedup + (1.0 - r))


def summarize(files: list[Path]) -> dict:
    rows = []
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append({
            "file": p.name,
            "mode": d.get("mode"),
            "length": d.get("length"),
            "steps": d.get("steps"),
            "fp_fusion": d.get("fp_fusion"),
            "instrumented": d.get("instrumented"),
            "trace_backend": d.get("trace", {}).get("active"),
            "stage_status": d.get("stage_status"),
            "finite": d.get("finite"),
            "state_count": d.get("state_count"),
            "top_event": d["top_events"][0]["key"] if d.get("top_events") else None,
        })
    return {"n": len(rows), "rows": rows,
            "note": "T2 smoke only: no speedup, bootstrap or bottleneck claim"}


def summarize_gate_a(root: Path) -> dict:
    """Gate A: report stage identifiability only. No speedup, no bottleneck claim."""
    rows = []
    for p in sorted(root.glob("gateA_*_meta.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        stages = {s["stage"]: s["status"] for s in d.get("stage_table", [])}
        rows.append({
            "file": p.name,
            "run_id": d.get("run_id"),
            "mode": d.get("mode"),
            "mode_order": d.get("mode_order"),
            "length": d.get("length"), "steps": d.get("steps"),
            "stage_status": d.get("stage_status"),
            "missing_stages": d.get("missing_stages"),
            "stages": stages,
            "trace_backend": d.get("trace", {}).get("active"),
            "trace_error": d.get("trace", {}).get("error"),
            "finite": d.get("finite"), "state_count": d.get("state_count"),
            "peak_memory_mb_load": d.get("peak_memory_mb_load"),
            "peak_memory_mb_profile": d.get("peak_memory_mb_profile"),
            "instrumentation_overhead_us": d.get("instrumentation_overhead_us"),
            "independent": d.get("independent"),
        })
    all_stages_ok = bool(rows) and all(
        r["stage_status"] == "available" and not r["missing_stages"] for r in rows
    )
    return {
        "schema_version": "gate_a_summary_v1",
        "n": len(rows),
        "stage_labels": list(STAGE_LABELS),
        "all_stages_identifiable": all_stages_ok,
        "rows": rows,
        "note": "Gate A checks stage-marker availability only; NOT a TPOT/bottleneck measurement. "
                "No speedup, bootstrap or system-gate claim.",
    }


def compare_sidecars(path_a: Path, path_b: Path) -> dict:
    """Compare fused vs two_pass correctness sidecars (full-vocab logits)."""
    a = json.loads(path_a.read_text(encoding="utf-8"))
    b = json.loads(path_b.read_text(encoding="utf-8"))
    by_mode = {a["mode"]: a, b["mode"]: b}
    if set(by_mode) != {"fused", "two_pass"}:
        raise ValueError("expected one fused and one two_pass sidecar")
    fused, two = by_mode["fused"], by_mode["two_pass"]
    lf, lt = fused["final_logits"], two["final_logits"]
    if len(lf) != len(lt):
        raise ValueError("logits length mismatch")
    max_abs_diff = max(abs(x - y) for x, y in zip(lf, lt))
    denom = max(abs(x) for x in lt)
    rel_logits = max_abs_diff / denom if denom else float("inf")
    layer_rows = []
    for key in sorted(two["states"], key=lambda k: int(k)):
        s2 = two["states"][key]
        s1 = fused["states"].get(key, {})
        layer_rows.append({
            "layer": int(key),
            "S_finite_fused": s1.get("S", {}).get("finite"),
            "S_finite_two_pass": s2["S"]["finite"],
            "conv_finite_fused": s1.get("conv_hist", {}).get("finite"),
            "conv_finite_two_pass": s2["conv_hist"]["finite"],
            "S_shape_match": s1.get("S", {}).get("shape") == s2["S"]["shape"],
        })
    finite_ok = all(
        fused["logits_finite"] and two["logits_finite"]
        and fused["all_finite"] and two["all_finite"]
        and r["S_finite_fused"] and r["S_finite_two_pass"]
        and r["conv_finite_fused"] and r["conv_finite_two_pass"]
        and r["S_shape_match"] for r in layer_rows
    )
    state_ok = fused["state_count"] == two["state_count"] == 24
    passed = bool(finite_ok and state_ok and rel_logits <= 0.05)
    return {
        "schema_version": "gate_a_correctness_v1",
        "fused_run_id": fused.get("run_id"), "two_pass_run_id": two.get("run_id"),
        "mode_pair": ["fused", "two_pass"],
        "reference_denominator": "two_pass final-position full-vocab logits (NOT FLA reference)",
        "max_abs_diff": max_abs_diff,
        "max_abs_two_pass": denom,
        "rel_logits": rel_logits,
        "rel_threshold": 0.05,
        "finite_ok": finite_ok, "state_count": fused["state_count"],
        "state_count_ok": state_ok,
        "layers": layer_rows,
        "correctness_pass": passed,
        "note": "Correctness sidecar comparison only; no speedup/TPOT/bottleneck claim.",
    }


def summarize_formal(root: Path) -> dict:
    """Formal T3: per (mode,L) stage aggregates over r1-r3 runs; smoke rows excluded.
    Stability-only repeats; NO bootstrap/CI/speedup claim; shares use the six
    record_function stages' device-time sum (host gap stays derived, never summed)."""
    groups: dict[tuple, list] = {}
    for p in sorted(root.glob("formal_*_meta.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("smoke"):
            continue
        groups.setdefault((d.get("mode"), d.get("length")), []).append(d)
    six = [s for s in STAGE_LABELS if s != "host_dispatch_launch_gap"]
    config_rows = []
    for (mode, length), items in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        n = len(items)
        stages = {}
        for label in STAGE_LABELS:
            if label == "host_dispatch_launch_gap":
                gaps = [i.get("cpu_wall_us", 0.0) - i.get("cuda_event_us", 0.0) for i in items]
                stages[label] = {"status": "derived", "mean_gap_us": sum(gaps) / n,
                                 "note": "cpu_wall includes profiler overhead; not TPOT"}
                continue
            dev = [next((s.get("self_device_us") for s in i.get("stage_table", [])
                         if s.get("stage") == label), None) for i in items]
            if not dev or any(v is None for v in dev):
                stages[label] = {"status": "unavailable"}
            else:
                mean = sum(dev) / n
                stages[label] = {"status": "ok", "mean_device_us": mean,
                                "min_device_us": min(dev), "max_device_us": max(dev),
                                "spread_pct": ((max(dev) - min(dev)) / mean * 100) if mean else 0.0}
        total = sum(stages[s]["mean_device_us"] for s in six if stages[s]["status"] == "ok")
        config_rows.append({
            "mode": mode, "length": length, "n_runs": n,
            "run_ids": [i.get("run_id") for i in items],
            "finite_all": all(i.get("finite") for i in items),
            "state_count_all": all(i.get("state_count") == 24 for i in items),
            "stages": stages,
            "stage_share_of_six": {
                s: (stages[s]["mean_device_us"] / total if stages[s]["status"] == "ok" and total else None)
                for s in six},
            "six_stage_device_sum_us": total,
        })
    comparisons = []
    for length in sorted({c["length"] for c in config_rows}):
        f = next((c for c in config_rows if c["length"] == length and c["mode"] == "fused"), None)
        t = next((c for c in config_rows if c["length"] == length and c["mode"] == "two_pass"), None)
        if not (f and t):
            continue
        r = t["stage_share_of_six"].get("recurrent_kernel")
        comparisons.append({
            "length": length,
            "recurrent_share_two_pass": r,
            "recurrent_share_fused": f["stage_share_of_six"].get("recurrent_kernel"),
            "amdahl_predicted_fused_speedup": amdahl_predicted(r) if r is not None else None,
            "e7_observed_tpot_speedup": E7_OBSERVED.get(str(length)),
            "direction_note": "predicted and E7 values are both two_pass_time / fused_time (>1 = fused faster); direction fixed by contract",
            "stage_device_ratio_two_pass_over_fused": {
                s: (t["stages"][s]["mean_device_us"] / f["stages"][s]["mean_device_us"]
                    if t["stages"][s]["status"] == "ok" and f["stages"][s]["status"] == "ok"
                    and f["stages"][s]["mean_device_us"] else None)
                for s in six},
        })
    return {
        "schema_version": "formal_t3_summary_v1",
        "n_configs": len(config_rows),
        "configs": config_rows,
        "amdahl_comparisons": comparisons,
        "op_speedup_reference": OP_SPEEDUP,
        "note": "3 repeats per config are for timeline stability only, NOT independent TPOT samples; "
                "no bootstrap/CI/speedup claim; shares use the six record_function stages' "
                "device-time sum; profile wall-clock is not TPOT; shares never added across "
                "metric layers; smoke rows excluded by design.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=OUTDIR)
    ap.add_argument("--gate-a", action="store_true")
    ap.add_argument("--formal", action="store_true")
    ap.add_argument("--compare", nargs=2, type=Path, default=None)
    args = ap.parse_args()
    if args.compare is not None:
        out = compare_sidecars(args.compare[0], args.compare[1])
        dst = args.root / "phase1_correctness_state_snapshot.json"
        dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return
    if args.formal:
        out = summarize_formal(args.root)
        dst = args.root / "formal_t3_summary.json"
        dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return
    if args.gate_a:
        out = summarize_gate_a(args.root)
        dst = args.root / "gateA_summary.json"
        dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return
    files = sorted(args.root.glob("profile_*_L*_stages.json"))
    out = summarize(files)
    dst = args.root / "profile_t2_summary.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
