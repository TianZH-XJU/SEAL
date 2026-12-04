# -*- coding: utf-8 -*-
"""Three-way A/step alignment label + summary artifact (PHASE_G_PLAN G1 (f))."""
import io
import json

base = "triadic-gdn-inference/results/end_to_end/"
runs = {}
for key, f in (("ours_fused", "opt_g1_replication_v2_fused.json"),
               ("ours_two_pass", "opt_g1_replication_v2_two_pass.json"),
               ("official", "opt_g1_replication_v2_official.json")):
    runs[key] = json.load(io.open(base + f, encoding="utf-8"))

a = {k: v["A_step_ms"] for k, v in runs.items()}
official = a["official"]
align = {}
for k in ("ours_fused", "ours_two_pass"):
    diff_pct = abs(a[k] - official) / official * 100.0
    align[k] = {"A_step_ms": a[k], "vs_official_diff_pct": round(diff_pct, 2),
                "label": "CONSISTENT" if diff_pct <= 10.0 else "DIVERGENT"}

label = ("CONSISTENT" if all(v["label"] == "CONSISTENT" for v in align.values())
         else "DIVERGENT")

out = {
    "schema_version": "g1_three_way_v1",
    "created_utc": "2026-12-01T10:00:00+00:00",
    "A_step_ms": a,
    "alignment_vs_official": align,
    "three_way_label": label,
    "verdicts": {k: v["verdict"] for k, v in runs.items()},
    "kernel_only": {"fused_G_ub": runs["ours_fused"]["G_ub_step_ms"],
                    "two_pass_G_ub": runs["ours_two_pass"]["G_ub_step_ms"],
                    "official_G_ub": runs["official"]["G_ub_step_ms"],
                    "note": "E14 kernel-category-only (name-prefix filter); v1 artifact "
                            "aten-wrapper double-counted (~1.8x) and is archived/disclosed; "
                            "CA confirmed verdict invariant under both treatments"},
    "top2_share": {k: v["top2_kernel_share"] for k, v in runs.items()},
    "note": "DIVERGENT = A/step difference vs official >10% (pre-registered label); "
            "direction: our kernels faster on this GPU. This is a three-way A/step "
            "report, NOT a speedup claim; 1.809x/1.03x boundaries unchanged.",
}
path = base + "opt_g1_replication_three_way.json"
import os
if os.path.exists(path):
    raise SystemExit(f"refusing to overwrite {path}")
io.open(path, "w", encoding="utf-8").write(json.dumps(out, indent=2))
print(json.dumps({"three_way_label": label, "A_step": a, "align": align,
                  "verdicts": out["verdicts"]}, indent=1))
