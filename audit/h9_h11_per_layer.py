"""DA G4 / H11: per-layer breakdown from EXISTING formal traces (CPU-only, read-only).

Stage markers fire per layer per step (192 gpu_user_annotation = 24 layers x 8 steps per
stage, verified). This script reconstructs, for each trace:
  - GPU-side marker union span per (step, layer)
  - CPU-side marker union span per (step, layer)  [cat='user_annotation', profiler-instrumented]
and reports per-layer distributions. No model run, no GPU, frozen results untouched.
Output: D:/experiment-tzh/audit/h9_h11_per_layer.json
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, pstdev, median

ROOT = Path(r"D:\experiment-tzh\triadic-gdn-inference\results\end_to_end")
OUT = Path(r"D:\experiment-tzh\audit\h9_h11_per_layer.json")
STAGES = {
    "qkv_projection", "short_convolution", "gate_projection", "recurrent_kernel",
    "output_norm_projection", "residual_mlp_rmsnorm",
}
STEPS = 8
LAYERS = 24


def union_len(intervals):
    if not intervals:
        return 0.0
    ivs = sorted(intervals)
    total, cur0, cur1 = 0.0, ivs[0][0], ivs[0][1]
    for a, b in ivs[1:]:
        if a > cur1:
            total += cur1 - cur0
            cur0, cur1 = a, b
        else:
            cur1 = max(cur1, b)
    return total + (cur1 - cur0)


def per_layer(path: Path, cat: str) -> dict:
    events = json.loads(path.read_text(encoding="utf-8")).get("traceEvents", [])
    markers = [e for e in events if e.get("cat") == cat and e.get("name") in STAGES]
    # group per (pid,tid); order by timestamp; layer index = position of qkv marker within step
    by_key: dict[tuple, list] = {}
    for e in markers:
        by_key.setdefault((e.get("pid"), e.get("tid")), []).append(e)
    layer_spans: dict[int, list[float]] = {i: [] for i in range(LAYERS)}
    step_totals: list[float] = []
    for key, evs in by_key.items():
        evs.sort(key=lambda e: float(e["ts"]))
        qkvs = [e for e in evs if e["name"] == "qkv_projection"]
        # anchor each marker to the most recent qkv start (layer index), assuming ordered loop
        starts = [float(e["ts"]) for e in qkvs]
        buckets: dict[int, list] = {i: [] for i in range(len(starts))}
        for e in evs:
            ts = float(e["ts"])
            idx = max((j for j, s in enumerate(starts) if s <= ts), default=None)
            if idx is not None:
                buckets[idx].append((ts, ts + float(e["dur"])))
        # chunk 24 qkvs = 1 step
        for si in range(len(starts) // LAYERS):
            step_total = 0.0
            for li in range(LAYERS):
                gi = si * LAYERS + li
                u = union_len(buckets.get(gi, []))
                layer_spans[li].append(u)
                step_total += u
            step_totals.append(step_total)
    return {
        "file": path.name, "cat": cat,
        "n_marker_events": len(markers),
        "per_layer_union_us": {
            str(i): {"n": len(v), "mean": mean(v), "sd": pstdev(v) if len(v) > 1 else 0.0,
                     "min": min(v), "max": max(v)} for i, v in layer_spans.items() if v},
        "layer_mean_profile": [mean(layer_spans[i]) for i in range(LAYERS) if layer_spans[i]],
        "step_total_mean_us": mean(step_totals) if step_totals else None,
        "step_total_sd_us": pstdev(step_totals) if len(step_totals) > 1 else None,
        "step_total_median_us": median(step_totals) if step_totals else None,
    }


def main():
    files = sorted(ROOT.glob("formal_L*_r[12].trace.json"))
    out = {"schema": "h9_h11_per_layer_v1",
           "note": "marker intervals are per-layer-per-step (192 = 24 layers x 8 steps); "
                   "union span avoids double counting nested markers; CPU-side spans are "
                   "profiler-instrumented (E13: profile wall ~5.3x distorted) and are "
                   "structural evidence for uniformity, NOT uninstrumented host time",
           "gpu": [], "cpu": []}
    for p in files:
        g = per_layer(p, "gpu_user_annotation")
        c = per_layer(p, "user_annotation")
        out["gpu"].append(g)
        out["cpu"].append(c)
        lm = g["layer_mean_profile"]
        cm = c["layer_mean_profile"]
        print(p.name,
              "GPU/layer mean=%.0fus sd=%.0f (%.2f%%)" % (mean(lm), pstdev(lm), 100 * pstdev(lm) / mean(lm)),
              "GPU/step=%.0fus" % g["step_total_mean_us"],
              "| CPU/layer mean=%.0fus sd=%.0f (%.2f%%)" % (mean(cm), pstdev(cm), 100 * pstdev(cm) / mean(cm)),
              "CPU/step=%.0fus" % c["step_total_mean_us"])
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
