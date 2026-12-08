"""Paired analysis for cross-model adapter session runs (E30).

Reads `p6x_session_*_n6_*.json`, computes per-seed two_pass/fused ratios,
paired geometric mean, percentile bootstrap CI, t-CI on log ratios, and
writes a self-describing analysis artifact.

Fail-closed: refuses empty input, mismatched seeds/lengths, non-12-token runs,
non-positive medians, and an existing --out path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "triadic-gdn-inference" / "results" / "phase_ii" / "p6_cross_model"
BOOT_SEED = 20261208
N_BOOT = 10000
N_TOKENS = 12
T_CRIT_DF5 = 2.570581835636314  # two-sided 95%, df=5 (n=6)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_stats(path: Path, boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    j = json.loads(path.read_text(encoding="utf-8"))
    modes = j.get("modes", {})
    if "two_pass" not in modes or "fused" not in modes:
        raise ValueError(f"{path.name}: missing modes.two_pass/fused")
    per = modes["two_pass"]["per_seed"]
    fused = modes["fused"]["per_seed"]
    if len(per) != len(fused) or len(per) < 2:
        raise ValueError(f"{path.name}: per_seed length mismatch ({len(per)} vs {len(fused)})")
    if j.get("n_tokens") not in (N_TOKENS, None):
        raise ValueError(f"{path.name}: n_tokens={j.get('n_tokens')} != {N_TOKENS}")
    seeds_a = [r.get("seed") for r in per]
    seeds_b = [r.get("seed") for r in fused]
    if seeds_a != seeds_b:
        raise ValueError(f"{path.name}: seed order mismatch {seeds_a} vs {seeds_b}")
    ratios = []
    for a, b in zip(per, fused):
        if not (a["median_ms"] > 0 and b["median_ms"] > 0):
            raise ValueError(f"{path.name}: non-positive median")
        ratios.append(a["median_ms"] / b["median_ms"])
    logs = [math.log(r) for r in ratios]
    geo = math.exp(sum(logs) / len(logs))
    rng = random.Random(seed)
    samples = []
    for _ in range(boot):
        s = [rng.choice(logs) for _ in logs]
        samples.append(math.exp(sum(s) / len(s)))
    samples.sort()
    mean_log = sum(logs) / len(logs)
    sd_log = statistics.stdev(logs)
    half = T_CRIT_DF5 * sd_log / math.sqrt(len(logs))
    t_ci = [math.exp(mean_log - half), math.exp(mean_log + half)]
    geo_ms_two = math.exp(sum(math.log(r["median_ms"]) for r in per) / len(per))
    geo_ms_fused = math.exp(sum(math.log(r["median_ms"]) for r in fused) / len(fused))
    n_reg = sum(1 for r in ratios if r < 1.0)
    return {
        "file": path.name,
        "n": len(ratios),
        "seeds": seeds_a,
        "n_tokens": j.get("n_tokens"),
        "paired_geomean": geo,
        "ci95": [samples[int(0.025 * boot)], samples[int(0.975 * boot)]],
        "t_ci95_df5": t_ci,
        "geomean_ms_two_pass": geo_ms_two,
        "geomean_ms_fused": geo_ms_fused,
        "per_seed_ratios": ratios,
        "n_regress": n_reg,
        "n_improve": len(ratios) - n_reg,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    files = sorted(args.base.glob("p6x_session_*_n6_*.json"))
    if not files:
        raise SystemExit(f"no p6x_session_*_n6_*.json under {args.base}")
    inputs = [
        {"path": str(f.relative_to(ROOT)).replace("\\", "/"),
         "sha256": sha256(f), "bytes": f.stat().st_size}
        for f in files
    ]
    results = [paired_stats(f, boot=args.boot) for f in files]
    out = {
        "schema": "p6x_paired_analysis_v3",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "ci_method": "paired percentile bootstrap over per-seed log ratios; t-interval on the same logs",
        "bootstrap_seed": BOOT_SEED,
        "n_boot": args.boot,
        "t_ci_df5": T_CRIT_DF5,
        "raw_field_notes": {
            "median_ms_geomean_proxy": "upper median (n=6 index 3; per-seed n=12 index 6); not the paired statistic",
            "speedup_fused_over_two_pass (raw JSON)": "unpaired ratio of the two upper medians; not cited",
        },
        "inputs": inputs,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
