# AGENTS.md — logs/

**Purpose**: Experiment execution logs (stdout/stderr) from formal runs. These complement JSON artifacts in `triadic-gdn-inference/results/`.

---

## What This Directory Contains

| Path | Contents | Key Experiments |
|------|----------|----------------|
| `48h/` | Formal experiment logs | E13, E14, E17 (T4), OPT-3, OPT-4, Gate A, G5 pluggable |
| `*.log` | Stdout/stderr captures | Named by experiment and run ID |
| `*.err.log` | Stderr captures | Paired with `.out.log` files |
| `frozen_before_*.txt` | Pre-run frozen state hashes | Verify no artifact tampering |

---

## Critical Constraints

1. **Logs are append-only** — Never delete or overwrite existing log files. If a run needs to be re-executed, use a new run ID and create new log files.

2. **Logs are evidence** — Every GPU experiment must have corresponding `.out.log` and `.err.log` files in this directory. Missing logs invalidate the experiment.

3. **Preserve timestamps** — Log files retain original creation/modification timestamps. Do not bulk-touch or re-save them.

4. **Paired logs** — Each experiment run should have matching `.out.log` and `.err.log` files with the same base name.

---

## Log Naming Conventions

| Pattern | Example | Description |
|---------|---------|-------------|
| `{experiment}_{config}.out.log` | `formal_L128_fused_r1.out.log` | Stdout from formal run |
| `{experiment}_{config}.err.log` | `formal_L128_fused_r1.err.log` | Stderr from formal run |
| `{experiment}_smoke.out.log` | `gateA_smoke.out.log` | Smoke test stdout |
| `frozen_before_{experiment}.txt` | `frozen_before_formal.txt` | Pre-run artifact hashes |

---

## Relation to Results Directory

| logs/ file | results/ counterpart |
|------------|---------------------|
| `formal_L128_fused_r1.out.log` | `results/end_to_end/formal_L128_fused_r1.json` |
| `opt3_L128_fused_r1.out.log` | `results/end_to_end/opt3_L128_fused_r1.json` |
| `gateA_compare.out.log` | `results/end_to_end/gateA_compare.json` |
| `frozen_before_formal.txt` | `results/correctness/golden_manifest.json` |

---

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Deleting logs to save space | Logs are evidence; never delete |
| Forgetting to capture stderr | Always redirect both stdout and stderr |
| Running without logging | Use `tee` or explicit log file redirection |
| Reusing log files for new runs | Create new log files with new run IDs |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
