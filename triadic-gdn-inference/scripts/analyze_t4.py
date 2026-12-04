"""T4 paired-block TPOT analysis (pure CPU, no GPU).

Collects per-config paired blocks (fused block i vs two_pass block i) and computes:
  - per-block speedup = t_two_step / t_fused_step (>1 = fused faster, same direction as E7)
  - paired log(speedup) mean + bootstrap 95% CI (10,000 resamples, percentile)
  - geometric mean speedup, median, all raw points
  - three-branch verdict: CI_lower>1.2 -> GATE_12X_SUPPORTED; CI_upper<1.2 -> GATE_12X_NOT_SUPPORTED; else INCONCLUSIVE
  - CI_contains_1.0 flag (no-difference zero hypothesis)
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "triadic-gdn-inference" / "results" / "end_to_end"
CONFIGS = ("L128", "L512")
N_BLOCKS = 30
N_BLOCKS_MIN = 30  # dynamic discovery floor (RM A3): expansion blocks 30-49 analyzed too
BOOTSTRAP_REPLICATES = 10_000
SEED = 20261126


def load_pairs(root: Path, config: str, suffix: str = "",
               n_blocks: int | None = None) -> list[dict]:
    """Return list of {block, fused_wall, two_pass_wall, speedup, log_speedup, finite_both}.

    A5 hardening (RM remediation #3): paired seed/token_hash equality and
    state_count/fp_fusion are ASSERTED here (a violation invalidates the block
    with a recorded reason — never silent); missing blocks are counted and
    reported (n_blocks_missing), never silently dropped.

    RM A3 fix (2026-12-01): block count is DYNAMIC — discovered from files on
    disk (up to n_blocks if given, else up to the largest block index present),
    so the pre-registered 30->50 expansion is fully analyzed instead of being
    silently truncated at 30."""
    suffix_norm = suffix if (not suffix or suffix.startswith("_")) else "_" + suffix
    if n_blocks is None:
        present = set()
        for arm in ("fused", "two_pass"):
            for p in root.glob(f"opt_t4_{config}_block*_{arm}{suffix_norm}.json"):
                name = p.stem  # opt_t4_<cfg>_block<i>_<arm><suffix>
                try:
                    middle = name[len(f"opt_t4_{config}_block"):]
                    idx = int(middle.split("_")[0])
                    present.add(idx)
                except ValueError:
                    continue
        n_blocks = (max(present) + 1) if present else 0
        n_blocks = max(n_blocks, N_BLOCKS_MIN)
    pairs = []
    missing = []
    for i in range(n_blocks):
        fp = root / f"opt_t4_{config}_block{i}_fused{suffix}.json"
        tp = root / f"opt_t4_{config}_block{i}_two_pass{suffix}.json"
        if not (fp.exists() and tp.exists()):
            missing.append({"block": i,
                            "fused_present": fp.exists(),
                            "two_pass_present": tp.exists()})
            continue
        f = json.loads(fp.read_text(encoding="utf-8"))
        t = json.loads(tp.read_text(encoding="utf-8"))
        # hard assertions (RM #3): pairing integrity + guardrails
        reasons = []
        if f.get("seed") != t.get("seed"):
            reasons.append(f"seed_mismatch({f.get('seed')}!={t.get('seed')})")
        if f.get("token_hash") != t.get("token_hash"):
            reasons.append("token_hash_mismatch")
        if f.get("state_count") != 24 or t.get("state_count") != 24:
            reasons.append(f"state_count({f.get('state_count')},{t.get('state_count')})")
        if f.get("fp_fusion") != "0" or t.get("fp_fusion") != "0":
            reasons.append(f"fp_fusion({f.get('fp_fusion')},{t.get('fp_fusion')})")
        if not (f.get("finite") and t.get("finite")):
            reasons.append("nonfinite")
        if reasons:
            pairs.append({"block": i, "fused_wall": f["wall_us"],
                          "two_pass_wall": t["wall_us"],
                          "speedup": None, "log_speedup": None, "valid": False,
                          "invalid_reason": ";".join(reasons),
                          "fused_state": f.get("state_count"),
                          "two_pass_state": t.get("state_count")})
            continue
        sp = t["wall_us"] / f["wall_us"]
        pairs.append({"block": i, "fused_wall": f["wall_us"], "two_pass_wall": t["wall_us"],
                      "speedup": sp, "log_speedup": math.log(sp), "valid": True,
                      "fused_state": f.get("state_count"), "two_pass_state": t.get("state_count")})
    if missing:
        import sys
        print(f"WARNING [{config}{suffix}]: {len(missing)} missing pair(s): "
              f"{[m['block'] for m in missing]}", file=sys.stderr)
    pairs.append({"_missing": missing, "_n_blocks": n_blocks})  # carrier, filtered by analyze_config
    return pairs


def bootstrap_ci(log_speedups: list[float], n_rep: int = BOOTSTRAP_REPLICATES,
                 seed: int = SEED) -> tuple[float, float]:
    """Percentile bootstrap 95% CI on the mean of log(speedup)."""
    if not log_speedups:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(log_speedups)
    means = []
    for _ in range(n_rep):
        sample = [log_speedups[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_rep)]
    hi = means[int(0.975 * n_rep)]
    return (lo, hi)


def classify_verdict(ci_lo: float, ci_hi: float) -> str:
    """Pre-registered three-branch verdict on CI of paired log(speedup).
    Arguments are exponentiated CI bounds (speedup space, not log space)."""
    if ci_lo > 1.2:
        return "GATE_12X_SUPPORTED"
    if ci_hi < 1.2:
        return "GATE_12X_NOT_SUPPORTED"
    return "INCONCLUSIVE"


def analyze_config(root: Path, config: str, suffix: str = "",
                   n_blocks: int | None = None) -> dict:
    pairs = load_pairs(root, config, suffix)
    carrier = pairs.pop() if pairs and "_missing" in pairs[-1] else {"_missing": [], "_n_blocks": N_BLOCKS}
    valid = [p for p in pairs if p["valid"]]
    invalid = [p for p in pairs if not p["valid"]]
    planned = n_blocks if n_blocks is not None else carrier.get("_n_blocks", N_BLOCKS)
    if not valid:
        return {"config": config, "n_blocks_planned": planned,
                "n_blocks_valid": 0, "n_blocks_invalid": len(invalid),
                "n_blocks_missing": len(carrier["_missing"]),
                "missing_blocks": carrier["_missing"],
                "invalid_blocks": invalid, "verdict": "NO_VALID_BLOCKS"}
    logs = [p["log_speedup"] for p in valid]
    mean_log = sum(logs) / len(logs)
    geo_mean = math.exp(mean_log)
    ci_lo_log, ci_hi_log = bootstrap_ci(logs)
    ci_lo, ci_hi = math.exp(ci_lo_log), math.exp(ci_hi_log)
    verdict = classify_verdict(ci_lo, ci_hi)
    # trimmed sensitivity (disclosure only — verdict NEVER computed on trimmed set)
    trimmed = [p for p in valid if 0.5 < p["speedup"] < 2.0]
    trim_geo = (math.exp(sum(p["log_speedup"] for p in trimmed) / len(trimmed))
                if trimmed else None)
    # per-arm dispersion (RM #4: per-arm, robust)
    def _disp(walls: list[float]) -> dict:
        if not walls:
            return {}
        m = median(walls)
        mad = median([abs(w - m) for w in walls])
        return {"max_min_ratio": max(walls) / min(walls) if min(walls) > 0 else None,
                "median": m, "mad": mad,
                "robust_cv": mad / m if m > 0 else None,
                "outliers_outside_0.5_2x_median":
                    sorted([w for w in walls if w < 0.5 * m or w > 2 * m])}
    return {
        "schema_version": "t4_paired_analysis_v2",
        "config": config, "suffix": suffix, "n_blocks_planned": planned,
        "n_blocks_valid": len(valid), "n_blocks_invalid": len(invalid),
        "n_blocks_missing": len(carrier["_missing"]),
        "missing_blocks": carrier["_missing"],
        "invalid_blocks": invalid,
        "geometric_mean_speedup": geo_mean,
        "median_speedup": median([p["speedup"] for p in valid]),
        "mean_log_speedup": mean_log,
        "ci_95": [ci_lo, ci_hi],
        "ci_contains_1.0": ci_lo <= 1.0 <= ci_hi,
        "all_speedups": [p["speedup"] for p in valid],
        "all_walls_fused_us": [p["fused_wall"] for p in valid],
        "all_walls_two_pass_us": [p["two_pass_wall"] for p in valid],
        "trimmed_sensitivity": {"rule": "0.5<speedup<2.0", "n": len(trimmed),
                                "geometric_mean": trim_geo,
                                "note": "disclosure only; verdict uses full set"},
        "speedup_outliers_outside_0.5_2": [
            {"block": p["block"], "speedup": p["speedup"]}
            for p in valid if not (0.5 < p["speedup"] < 2.0)],
        "dispersion_per_arm": {"fused": _disp([p["fused_wall"] for p in valid]),
                               "two_pass": _disp([p["two_pass_wall"] for p in valid])},
        "verdict": verdict,
        "note": "n independent paired blocks (full set); bootstrap percentile 95% CI "
                "on mean log(speedup); 10,000 resamples; CI contains 1.0 = no measurable "
                "fused-vs-two_pass difference. Not a speedup claim: statistical comparison only.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=OUTDIR)
    ap.add_argument("--config", choices=CONFIGS, default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--suffix", default="",
                    help="run-set suffix, e.g. _r2 (pre-registered confirmatory set)")
    ap.add_argument("--out-tag", default="",
                    help="extra tag for the analysis filename (e.g. _n50) so a "
                         "re-analysis after expansion never overwrites the prior artifact")
    args = ap.parse_args()
    if args.all or args.config is None:
        out = {cfg: analyze_config(args.root, cfg, args.suffix) for cfg in CONFIGS}
    else:
        out = analyze_config(args.root, args.config, args.suffix)
    dst = args.root / (f"t4_paired_analysis{args.suffix}{args.out_tag}.json"
                       if (args.suffix or args.out_tag) else "t4_paired_analysis.json")
    if dst.exists():
        raise SystemExit(f"refusing to overwrite {dst} "
                         f"(analysis artifacts are append-only; use a new suffix)")
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
