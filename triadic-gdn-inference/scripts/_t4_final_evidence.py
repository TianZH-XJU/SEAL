# -*- coding: utf-8 -*-
"""Main-process RM/EA evidence for T4 final sign-off (independent implementation).

Deliberately does NOT import analyze_t4: recomputes statistics from raw JSONs with
its own bootstrap, and counts log evidence independently.
"""
import glob
import io
import json
import math
import random
from collections import Counter
from pathlib import Path

root = Path("triadic-gdn-inference/results/end_to_end")
report = []


def stats(config, suffix="_r2"):
    rows = []
    missing = []
    for i in range(50):
        f = root / f"opt_t4_{config}_block{i}_fused{suffix}.json"
        t = root / f"opt_t4_{config}_block{i}_two_pass{suffix}.json"
        if not (f.exists() and t.exists()):
            missing.append(i)
            continue
        a = json.loads(f.read_text(encoding="utf-8"))
        b = json.loads(t.read_text(encoding="utf-8"))
        assert a["finite"] and b["finite"]
        assert a["state_count"] == 24 and b["state_count"] == 24
        assert a["fp_fusion"] == "0" and b["fp_fusion"] == "0"
        assert a["seed"] == b["seed"], f"seed mismatch block {i}"
        assert a["token_hash"] == b["token_hash"], f"token mismatch block {i}"
        rows.append((i, b["wall_us"] / a["wall_us"]))  # two_pass/fused
    logs = [math.log(r) for _, r in rows]
    n = len(logs)
    mean = sum(logs) / n
    geo = math.exp(mean)
    rng = random.Random(20261126)
    means = []
    for _ in range(10000):
        means.append(sum(logs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo, hi = math.exp(means[250]), math.exp(means[9749])
    # window split: blocks 0-29 base vs 30-49 expansion
    base = [r for i, r in rows if i < 30]
    exp_ = [r for i, r in rows if i >= 30]

    def g(xs):
        return math.exp(sum(math.log(x) for x in xs) / len(xs))
    # dispersion per arm
    fw = [json.loads((root / f"opt_t4_{config}_block{i}_fused{suffix}.json")
                     .read_text(encoding="utf-8"))["wall_us"] for i, _ in rows]
    tw = [json.loads((root / f"opt_t4_{config}_block{i}_two_pass{suffix}.json")
                     .read_text(encoding="utf-8"))["wall_us"] for i, _ in rows]
    verdict = ("GATE_12X_NOT_SUPPORTED" if hi < 1.2 else
               ("GATE_12X_SUPPORTED" if lo > 1.2 else "INCONCLUSIVE"))
    report.append({
        "config": config, "n": n, "missing": missing,
        "geo": round(geo, 4), "ci": [round(lo, 4), round(hi, 4)],
        "median": round(sorted(r for _, r in rows)[n // 2], 4),
        "ci_contains_1.0": lo <= 1.0 <= hi, "verdict": verdict,
        "base30_geo": round(g(base), 4), "exp20_geo": round(g(exp_), 4),
        "disp_fused": round(max(fw) / min(fw), 2),
        "disp_two_pass": round(max(tw) / min(tw), 2),
        "outliers": [i for i, r in rows if not (0.5 < r < 2.0)],
    })


stats("L128")
stats("L512")
print(json.dumps(report, indent=1))

# ---- log evidence (EA) ----
log = (root / "phase1_profile_rm_r2.log").read_text(encoding="utf-8").splitlines()
starts = [l for l in log if l.startswith("START t4plan")]
ends = [l for l in log if l.startswith("END t4plan")]


def key(line, kind):
    parts = line.split()
    att = next((p for p in parts if p.startswith("attempt=")), "?")
    return (parts[2], parts[3], parts[4], att)


sk = Counter(key(l, "S") for l in starts)
ek = Counter(key(l, "E") for l in ends)
unmatched = [k for k in sk if k not in ek]
exits = Counter(l.split("exit=")[1].split()[0] for l in ends)
l512 = [l for l in log if " t4plan L512 " in l]
l128 = [l for l in log if " t4plan L128 " in l]
print("LOG:", {"L128_starts": sum(1 for l in l128 if l.startswith("START")),
               "L128_ends": sum(1 for l in l128 if l.startswith("END")),
               "L512_starts": sum(1 for l in l512 if l.startswith("START")),
               "L512_ends": sum(1 for l in l512 if l.startswith("END")),
               "unmatched": len(unmatched), "exits": dict(exits),
               "errtail": sum(1 for l in log if l.startswith("ERRTAIL"))})

# ---- plan summaries ----
for f in sorted(root.glob("opt_t4_plan_*_log.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    acts = Counter(r["action"] for r in d["rows"])
    print("PLAN", f.name, dict(acts), "aborted=", d["aborted"],
          "recon_equal=", d["reconciliation"]["counts_equal"])

# ---- artifacts referenced ----
for name in ("t4_paired_analysis_r2_n50.json", "t4_paired_analysis_r2_L512_n50.json",
             "t4_paired_analysis.json", "t4_paired_analysis_r2.json",
             "t4_paired_analysis_r2_L512_n30.json"):
    p = root / name
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        print("ART", name, "->", d.get("n_blocks_valid"), d.get("geometric_mean_speedup"),
              d.get("verdict"))
