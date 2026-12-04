import json, glob, math, os, random, statistics, collections

ROOT = r"D:\experiment-tzh\triadic-gdn-inference\results\end_to_end"

D = {}
for f in glob.glob(os.path.join(ROOT, "opt_t4_L128_block*_r2.json")):
    d = json.load(open(f))
    D[(d["block"], d["arm"])] = d

issues = []
for b in range(50):
    f, t = D[(b, "fused")], D[(b, "two_pass")]
    if f["seed"] != t["seed"]:
        issues.append((b, "seed_mismatch"))
    if f["token_hash"] != t["token_hash"]:
        issues.append((b, "token_hash_mismatch"))
    if not math.isclose(f["wall_us"], 16 * f["step_wall_us"], rel_tol=1e-9):
        issues.append((b, "fused_step_x16"))
    if not math.isclose(t["wall_us"], 16 * t["step_wall_us"], rel_tol=1e-9):
        issues.append((b, "two_pass_step_x16"))
    if f["run_id"] != f"t4_L128_block{b}_fused_r2" or t["run_id"] != f"t4_L128_block{b}_two_pass_r2":
        issues.append((b, "run_id_shape"))
    if not (f["finite"] and t["finite"] and f["state_count"] == t["state_count"] == 24):
        issues.append((b, "finite_or_state"))
    if f["fp_fusion"] != "0" or t["fp_fusion"] != "0":
        issues.append((b, "fp_fusion"))
print("pair issues:", issues)

sp = [D[(b, "two_pass")]["wall_us"] / D[(b, "fused")]["wall_us"] for b in range(50)]
logs = [math.log(x) for x in sp]
geo = math.exp(sum(logs) / len(logs))
med = statistics.median(sp)

rng = random.Random(20261126)
means = []
n = len(logs)
for _ in range(10000):
    s = [logs[rng.randrange(n)] for _ in range(n)]
    means.append(sum(s) / n)
means.sort()
lo = math.exp(means[250])
hi = math.exp(means[9750])

trimmed = [x for x in sp if 0.5 < x < 2.0]
tgeo = math.exp(sum(math.log(x) for x in trimmed) / len(trimmed))
print("n=%d geo=%.10f median=%.10f CI=[%.10f, %.10f]" % (n, geo, med, lo, hi))
print("trimmed n=%d geo=%.10f" % (len(trimmed), tgeo))
print("outliers:", [(b, round(x, 4)) for b, x in enumerate(sp) if not 0.5 < x < 2.0])

disk = json.load(open(os.path.join(ROOT, "t4_paired_analysis_r2_n50.json")))
checks = {
    "n_blocks_planned": disk["n_blocks_planned"] == 50,
    "n_blocks_valid": disk["n_blocks_valid"] == 50,
    "n_blocks_invalid": disk["n_blocks_invalid"] == 0,
    "n_blocks_missing": disk["n_blocks_missing"] == 0,
    "geo": math.isclose(disk["geometric_mean_speedup"], geo, rel_tol=1e-12),
    "median": math.isclose(disk["median_speedup"], med, rel_tol=1e-12),
    "ci_lo": math.isclose(disk["ci_95"][0], lo, rel_tol=1e-12),
    "ci_hi": math.isclose(disk["ci_95"][1], hi, rel_tol=1e-12),
    "speedups": all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(disk["all_speedups"], sp)),
    "trim_geo": math.isclose(disk["trimmed_sensitivity"]["geometric_mean"], tgeo, rel_tol=1e-12),
    "trim_n": disk["trimmed_sensitivity"]["n"] == len(trimmed),
    "verdict": disk["verdict"] == "GATE_12X_NOT_SUPPORTED",
}
print("json checks:", checks)
print("verdict from recomputed CI (would be):", "GATE_12X_NOT_SUPPORTED" if hi < 1.2 else ("GATE_12X_SUPPORTED" if lo > 1.2 else "INCONCLUSIVE"))

# per-arm dispersion check
for arm in ("fused", "two_pass"):
    walls = [D[(b, arm)]["wall_us"] for b in range(50)]
    print(arm, "max/min=%.4f" % (max(walls) / min(walls)), ">=3x:", max(walls) / min(walls) >= 3)

# pid overlap check
import re
lines = open(os.path.join(ROOT, "phase1_profile_rm_r2.log"), encoding="utf-8", errors="replace").read().splitlines()
pat = re.compile(r"^(START|END) t4plan (\S+) block(\d+) (\w+) pid=(\d+) attempt=(\d+)(?: exit=(\d+))?")
events = []
for l in lines:
    m = pat.match(l)
    if m:
        events.append(m.groups())
running = {}
overlaps = []
for kind, cfg, b, arm, pid, att, exitc in events:
    if kind == "START":
        if pid in running:
            overlaps.append((pid, running[pid], (cfg, b, arm)))
        running[pid] = (cfg, b, arm)
    else:
        running.pop(pid, None)
print("concurrent pid overlaps:", overlaps)
print("pids still open:", running)
