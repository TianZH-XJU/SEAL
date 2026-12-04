# AGENTS.md — triadic-gdn-inference/results/

**Purpose**: All experiment outputs. This is the source of truth for numeric claims in the paper.

---

## What This Directory Contains

| Path | Contains | Key Files |
|------|----------|-----------|
| `end_to_end/` | Main experiment JSONs | acceptance, replication, T4, G1B, opt3, opt4 |
| `microbench/` | Operator-level benchmarks | fused_bv16_w8.json, two_pass_rerun.json |
| `correctness/` | Golden reference tensors | golden_manifest.json, *.pt files |
| `quality/` | Quality eval results | quality_full.json, LAMBADA results |
| `manifests/` | Environment/config manifests | environment_manifest.json, benchmark_manifest.json |
| `research/` | Literature notes | arxiv snapshots, related work notes |

---

## Critical Constraints

1. **Frozen artifacts are immutable** — Files with SHA256 in `golden_manifest.json` must not be overwritten. New results get new run IDs.

2. **New results go in new files** — Never overwrite an existing JSON. Use timestamped run IDs:
   - Good: `opt3_L128_fused_r2_20261205T120000.json`
   - Bad: overwriting `opt3_L128_fused_r2.json`

3. **Every JSON must have exit_code** — Scripts must capture OS exit code directly, not infer it later.

4. **Run IDs must be unique** — No two experiments may share the same `run_id` field.

5. **Large files (>100MB) are not in Git** — Use external storage with SHA256 verification. See `PHASE_II_ARTIFACT_INDEX.md`.

---

## File Naming Conventions

| Pattern | Example | Description |
|---------|---------|-------------|
| `{experiment}_{config}.json` | `t4_paired_analysis_r2_n50.json` | Analysis output |
| `{mode}_{run_id}.json` | `g1b_cross_model_340m_fused_20261201T223102.json` | Raw measurement |
| `{checkpoint}_{side}.json` | `opt_g1_replication_v2_fused.json` | Replication probe |
| `*_manifest.json` | `environment_manifest.json` | Configuration metadata |
| `*.log` | `stage_a_smoke.log` | Text logs |

---

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Overwriting existing JSON | Use new run IDs; scripts should refuse to overwrite |
| Missing exit_code field | Add `exit_code: 0` to every raw measurement JSON |
| Reusing run IDs | Run IDs must be globally unique across all experiments |
| Forgetting to update manifests | New artifacts must be added to `DATA_TABLE_INDEX.json` |
| Committing large files | `.gitignore` excludes `*.safetensors`, `*.bin`, `*.pt`, `official_bundle.npz` |

---

## Traceability

Every numeric claim in `PAPER_DRAFT.md` and `submission/paper/main.tex` must trace to a file in this directory. See:
- `submission/artifacts/TRACEABILITY_REPORT.md` — claim-by-claim mapping
- `submission/artifacts/CROSS_MODEL_REPLICATION_SUMMARY.md` — D-ratio provenance
- `submission/artifacts/PHASE_II_ARTIFACT_INDEX.md` — large file SHA256 values

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
