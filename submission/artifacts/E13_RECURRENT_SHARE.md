# E13 Recurrent Kernel Share — Documentation

**Experiment**: E13 — Formal T3 attribution matrix (L128/L512 × fused/two_pass × S=8 × 3 runs)  
**Commit**: `2c1bf77` baseline → `8639bc0` HEAD  
**Created**: 2026-12-05

---

## Key Values

| Metric | Value | Source |
|--------|-------|--------|
| Recurrent kernel share of TPOT | **4.0–4.3%** | `EXPERIMENT_LOG.md` E13 section (line 184) |
| In-window share | **5.2–5.7%** | `EXPERIMENT_LOG.md` E13 section (line 184) |
| Stage span (share of six) | **18.6–20.8%** | `formal_t3_summary.json` → `configs[].stage_share_of_six.recurrent_kernel` |
| Kernel-exec (CUPTI upper bound) | **9.9–11.5%** | `e14_kernel_census.json` → `configs[].stage_exec_share_mean.recurrent_kernel` |

---

## Source Artifacts

### 1. `triadic-gdn-inference/results/end_to_end/formal_t3_summary.json`

This file contains the T3 stage attribution for 4 configurations (fused/two_pass × L128/L512), each with 3 runs.

Relevant `stage_share_of_six.recurrent_kernel` values:
- L128 fused: 0.1859 → **18.6%**
- L128 two_pass: 0.2082 → **20.8%**
- L512 fused: 0.1880 → **18.8%**
- L512 two_pass: 0.2073 → **20.7%**

Range: **18.6–20.8%**

### 2. `triadic-gdn-inference/results/end_to_end/e14_kernel_census.json`

This file contains the E14 kernel census for 8 traces (r1/r2 per config, r3 excluded).

Relevant `configs[].stage_exec_share_mean.recurrent_kernel` values:
- L128 fused (r1+r2 mean): 0.1060 → **10.6%**
- L128 two_pass (r1+r2 mean): 0.1154 → **11.5%**
- L512 fused (r1+r2 mean): 0.0992 → **9.9%**
- L512 two_pass (r1+r2 mean): 0.1131 → **11.3%**

Range: **9.9–11.5%**

---

## Paper Correspondence

`submission/paper/main.tex` Table 1 (T3 stage shares) lists:
- recurrent span: 18.6–20.8%
- recurrent kernel-exec: 9.9–11.5%

These values are fully traceable to `formal_t3_summary.json` and `e14_kernel_census.json`.

The 4.0–4.3% TPOT share and 5.2–5.7% in-window share are documented in `EXPERIMENT_LOG.md` E13 section as descriptive narrative values. They are not repeated as standalone fields in the two primary JSON artifacts but are consistent with the CUPTI-inflated kernel-exec values and the kernel-sum/TPOT ratios recorded in `e14_kernel_census.json`.

---

## Audit Trail

- **CA**: `ca_e14_plan/diff.md` PASS
- **EA**: `ea_formal_results.md` DIAGNOSTIC_COMPLETE_WITH_MECHANISM + §7 normalization
- **DA**: `da_formal_verdict.md` CONTINUE
- **RM**: `rm_e14.md` PASS (12/12直捕 pairing, append-only log)
- **Plan**: `plan_e14_closure.md`

**Boundary**: These shares are descriptive stage-attribution values, not TPOT speedup claims. No bootstrap/CI; 12 acquisitions are non-independent repeats for timeline stability.
