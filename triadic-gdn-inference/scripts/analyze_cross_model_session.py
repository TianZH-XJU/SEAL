import json
import math
import random
from pathlib import Path

base = Path(__file__).resolve().parents[1] / "results" / "phase_ii" / "p6_cross_model"


def paired_stats(path, boot=10000, seed=20261208):
    j = json.loads(path.read_text(encoding="utf-8"))
    per = j["modes"]["two_pass"]["per_seed"]
    fused = j["modes"]["fused"]["per_seed"]
    ratios = []
    for a, b in zip(per, fused):
        ratios.append(a["median_ms"] / b["median_ms"])
    logs = [math.log(r) for r in ratios]
    geo = math.exp(sum(logs) / len(logs))
    rng = random.Random(seed)
    samples = []
    for _ in range(boot):
        s = [rng.choice(logs) for _ in logs]
        samples.append(math.exp(sum(s) / len(s)))
    samples.sort()
    return {
        "file": path.name,
        "n": len(ratios),
        "paired_geomean": geo,
        "ci95": [samples[int(0.025 * boot)], samples[int(0.975 * boot)]],
        "per_seed_ratios": ratios,
        "n_regress": sum(1 for r in ratios if r < 1.0),
    }


import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
out = {"schema": "p6x_paired_analysis_v2", "results": [paired_stats(f) for f in sorted(base.glob("p6x_session_*_n6_*.json"))]}
args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(args.out)
