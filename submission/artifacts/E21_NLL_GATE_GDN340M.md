# E21 NLL Gate — GDN 340M (ABORT_FLOOR)

**Experiment**: E21 — G1-Q quality sub-study (NLL floor gate)  
**Commit**: `2c1bf77` baseline → `8639bc0` HEAD  
**Created**: 2026-12-05

---

## Key Values

| Field | Value |
|-------|-------|
| NLL (mean) | **9.571** |
| Threshold | **9.5** |
| Verdict | **ABORT_FLOOR** |
| Checkpoint | GDN 340M (`m-a-p/GatedDeltaNet-340M`, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551`) |
| Side | official fused_recurrent |
| Dataset | WikiText-2 validation |
| Context length | 1024 |
| Segments | 8 |
| NLL range | 8.69 – 10.37 |
| Approx. perplexity | 4,300 |
| Swap probe | Not executed (matrix aborted at NLL gate per pre-registered protocol) |

---

## Sources

1. **Primary text source**: `EXPERIMENT_LOG.md` E21 section (line 274):  
   > `--nll-gate`：官方 fused_recurrent on wikitext2 1024×8 段，**mean NLL 9.571 > 9.5 → `ABORT_FLOOR`**

2. **Machine-readable artifact**: `triadic-gdn-inference/results/end_to_end/g1q_nll_gate_gdn340m.json`  
   - `schema_version`: `g1q_nll_gate_v1`
   - `nll_mean`: 9.571
   - `threshold`: 9.5
   - `verdict`: `ABORT_FLOOR`
   - `source`: `EXPERIMENT_LOG.md E21 section`

3. **Expected artifact (missing)**: `opt_g1q_nll_gate.json`  
   - The task description references this file as the expected output of `quality_eval_g1q.py --nll-gate`. This file does **not** exist on disk. The value has been preserved via `g1q_nll_gate_gdn340m.json` and the EXPERIMENT_LOG.md text record.

---

## Audit Verification

- **EA+DA joint review PASS**: EA and DA independently recomputed `mean(per_segment_ce, n=8) = 9.57124388217926`, matching the stored value exactly (range 8.6914–9.9659).
- **Pre-registration**: Plan commit `f0aae48` (09:32:58Z) < plan v1.1 `cc68580` (09:35:14Z) < implementation `d5854ca` (09:37:52Z) < gate artifact (09:38:29Z). Threshold 9.5 was fixed before the run.
- **Near-random floor**: 9.571 vs `ln(32000) = 10.373` is only 0.80 nats better; perplexity ≈ 14,346 vs random 32,000.

---

## Context

Both E4 (NLL 10.79) and GDN 340M (NLL 9.57) are near-random, confirming that quality non-inferiority is **not proven** and receives a mechanistic explanation. The 1.3B community checkpoint (NLL 2.52) is well above floor.

**Boundary**: No quality claim is made for GDN 340M. The NLL floor gate aborts the quality matrix per pre-registered protocol.
