"""Artifact index builder: read-only glob + metadata extraction (copy-only, no GPU).

Builds results/DATA_TABLE_INDEX.json summarizing every result family without
touching or re-reading bulk data. Refuses to overwrite existing output.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "triadic-gdn-inference" / "results" / "end_to_end"


def build_index(root: Path = OUTDIR) -> dict:
    fams = {
        "gateA": ("gateA_*_meta.json", ["run_id", "mode", "length", "steps",
                                         "stage_status", "finite", "state_count"]),
        "formal_t3": ("formal_L*_r?_meta.json", ["run_id", "mode", "length", "steps",
                                                 "stage_status", "finite", "state_count", "smoke"]),
        "e14_census": ("e14_kernel_census.json", None),
        "opt3": ("opt3_*.json", ["run_id", "mode", "length", "smoke",
                                 "a_step_k16_us", "d_ratio_k16", "verdict_joint",
                                 "final_logits_finite", "state_count"]),
        "opt4": ("opt4_*.json", ["run_id", "smoke", "aggregate_util_vs_spec",
                                 "aggregate_verdict", "per_step_weight_stream_us"]),
        "correctness": ("phase1_correctness_state_snapshot.json", None),
    }
    index = {"schema_version": "artifact_index_v1",
             "created_utc": datetime.now(timezone.utc).isoformat(),
             "read_only": True, "note": "glob + metadata extraction only; no data copied",
             "families": {}}
    for name, (pattern, fields) in fams.items():
        rows = []
        for p in sorted(root.glob(pattern)):
            if fields is None:
                d = json.loads(p.read_text(encoding="utf-8"))
                rows.append({"file": p.name,
                             "top_keys": sorted(d.keys())[:20]})
            else:
                d = json.loads(p.read_text(encoding="utf-8"))
                rows.append({"file": p.name, **{f: d.get(f) for f in fields}})
        index["families"][name] = {"pattern": pattern, "n": len(rows), "rows": rows}
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=OUTDIR)
    ap.add_argument("--out", type=Path, default=OUTDIR.parent / "DATA_TABLE_INDEX.json")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    idx = build_index(args.root)
    args.out.write_text(json.dumps(idx, indent=2), encoding="utf-8")
    print(json.dumps({k: v["n"] for k, v in idx["families"].items()}, indent=2))


if __name__ == "__main__":
    main()
