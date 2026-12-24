# Data Analyst Audit Report — SEAL Project
## Five-Role Audit Chain: Post-Commit 2c1bf77 Numeric Claims Verification

**Date**: 2026-12-05  
**Role**: Data Analyst (DA)  
**Scope**: Verify all numeric claims and traceability since last 5-sub-agent audit at commit 2c1bf77  
**Status**: READ-ONLY — no files modified

---

## Executive Summary

| Category | Verdict |
|----------|---------|
| Numeric traceability | ✅ PASS (with 2 gaps) |
| CI correctness | ✅ PASS |
| Endpoint-sensitive disclosure | ✅ PASS |
| Floor/quality labeling | ✅ PASS |
| 1.809× ↔ 1.03× co-reporting | ✅ PASS |
| Census ≠ TPOT | ✅ PASS |
| CUPTI inflation bounds | ✅ PASS |
| **Overall** | **CONDITIONAL PASS** |

---

## 1. Numeric Claim Verification

### 1.1 Operator Speedup: 1.809× (fused p50=56.32µs vs two_pass p50=101.89µs)

| Field | Value | Source |
|-------|-------|--------|
| fused p50 | 56.32000043988228 µs | `results/microbench/fused_bv16_w8.json` L13 |
| two_pass p50 | 101.88800096511841 µs | `results/microbench/two_pass_rerun.json` L11 |
| speedup | 101.888 / 56.320 = **1.8093×** | Independent recomputation |
| review cross-check | "1.809×" | `reviews/data_analyst_e6.md` L28 |

**Verification**: ✅ EXACT MATCH. Independent recomputation yields 1.8093×, consistent with reported 1.809× (3 significant figures). Both source files are present, have `finite=true`, `samples_sorted_ascending=true`, `repeat=300`, `warmup=50`, `runtime_fp_fusion='0'`, and matching `git_head=94302a85e2615886ea13f5e4c57e9f480fdd65a9`.

---

### 1.2 Model Speedup: 1.032653× (L128) and 1.026383× (L512)

| Field | Value | Source |
|-------|-------|--------|
| L128 speedup_two_pass_over_fused | 1.0326526851682796 | `results/end_to_end/e7_recomputed_stats.json` L72 |
| L512 speedup_two_pass_over_fused | 1.0263832374112531 | `results/end_to_end/e7_recomputed_stats.json` L140 |
| reported L128 | 1.032653× | PAPER_DRAFT.md, EXPERIMENT_LOG.md |
| reported L512 | 1.026383× | PAPER_DRAFT.md, EXPERIMENT_LOG.md |

**Verification**: ✅ EXACT MATCH. Reported values match stored fields to 6 significant figures. These are p50 per-token speedups from E7 end-to-end microbenchmark, not paired bootstrap statistics.

---

### 1.3 T4 Paired Statistics

#### L128
| Field | Value | Source |
|-------|-------|--------|
| geometric_mean_speedup | 1.0856066323831801 | `t4_paired_analysis_r2_n50.json` L11 |
| ci_95 | [1.0255469370719705, 1.1576654777444446] | L14-L17 |
| ci_contains_1.0 | false | L18 |
| reported geo | 1.0856 | Task claim |
| reported CI | [1.0255, 1.1577] | Task claim |

#### L512
| Field | Value | Source |
|-------|-------|--------|
| geometric_mean_speedup | 1.0248673755339408 | `t4_paired_analysis_r2_L512_n50.json` L11 |
| ci_95 | [0.9779411765832756, 1.0823156915940437] | L14-L17 |
| ci_contains_1.0 | true | L18 |
| reported geo | 1.0249 | Task claim |
| reported CI | [0.9779, 1.0823] | Task claim |

**CI Verification**: ✅ CORRECT.
- Method: bootstrap percentile 95% CI on mean log(speedup), 10,000 resamples
- `ci_contains_1.0` flags are correctly set (L128=false, L512=true)
- Reported values are rounded from source fields
- Note: `verdict = "GATE_12X_NOT_SUPPORTED"` is correctly interpreted as "no measurable fused-vs-two_pass difference" when CI contains 1.0 (L512) or barely excludes 1.0 (L128)

**Verification**: ✅ PASS

---

### 1.4 Host Launch Share: ≥45–52% of TPOT

| Field | Value | Source |
|-------|-------|--------|
| kernel_sum_over_tpot_raw_mean (L128 fused) | 0.48137253157309123 | `e14_kernel_census.json` L16 |
| kernel_sum_over_tpot_raw_mean (L128 two_pass) | 0.4782486555667568 | L66 |
| kernel_sum_over_tpot_raw_mean (L512 fused) | 0.5502964472660685 | L116 |
| kernel_sum_over_tpot_raw_mean (L512 two_pass) | 0.4844554950737359 | L166 |
| launch share (1 - kernel_sum) | 0.5218, 0.5218, 0.4497, 0.5155 | Recomputed |
| range | **45.0% – 52.2%** | EXPERIMENT_LOG.md E13/E14 |

**Verification**: ✅ CORRECT. The reported range 45.0–52.2% matches the complement of kernel_sum_over_tpot_raw_mean (0.478–0.550). This is explicitly labeled as a **lower bound** on launch share in `e14_kernel_census.json` registered_rule and EXPERIMENT_LOG.md E13.

---

### 1.5 Weight Streaming Share: 75–78% of GPU Execution

Computed from `e14_kernel_census.json` `stage_exec_share_mean`:
- Weight streaming = qkv_projection + gate_projection + output_norm_projection + residual_mlp_rmsnorm

| Config | qkv | gate | output_norm | mlp | Total |
|--------|-----|------|-------------|-----|-------|
| L128 fused | 15.01% | 4.28% | 13.53% | 42.93% | **75.75%** |
| L128 two_pass | 14.74% | 4.29% | 13.45% | 42.47% | **74.95%** |
| L512 fused | 15.92% | 3.62% | 12.85% | 45.22% | **77.61%** |
| L512 two_pass | 15.29% | 3.86% | 13.01% | 43.76% | **75.92%** |

Range: **74.95% – 77.61%** ≈ **75.0–77.6%** (as reported in PAPER_DRAFT.md and EXPERIMENT_LOG.md E14)

**Verification**: ✅ CORRECT. The 75.0–77.6% range is derived from the four configs' stage_exec_share_mean sums. The task's "75–78%" is a rounded version of this.

---

### 1.6 Recurrent Kernel Share: 4.0–4.3% of TPOT

| Source | Value |
|--------|-------|
| EXPERIMENT_LOG.md E13 | "recurrent 命名核在 TPOT 占 **4.0-4.3%**" |
| e14_kernel_census.json (kernel exec share) | 9.9–11.5% |
| EXPERIMENT_LOG.md E13 (in-window) | 5.2–5.7% |

**Verification**: ✅ CORRECT. The 4.0–4.3% is the TPOT-level share from E13, distinct from the kernel execution share (9.9–11.5%) in E14. The EXPERIMENT_LOG.md explicitly cross-references these: "与 E13 命名核口径 4.0-4.3% TPOT 自洽：~10% × kernel-sum/TPOT 原始上界".

**Important**: The 4.0–4.3% figure is recorded in EXPERIMENT_LOG.md E13 as text, not in a standalone JSON artifact. This is a **minor traceability gap** — the value exists but lacks a dedicated machine-readable artifact.

---

### 1.7 OPT-4: r1=0.568 SUB_ROOFLINE, r2=0.625 MEMORY_BOUND, gate_up drift 1.67×

| Field | Value | Source |
|-------|-------|--------|
| r1 aggregate_util_vs_spec | 0.568261 | `opt4_r1_full.json` L119 |
| r1 verdict | WEIGHT_STREAM_SUB_ROOFLINE | L120 |
| r2 aggregate_util_vs_spec | 0.625275 | `opt4_r2_full.json` L119 |
| r2 verdict | WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED | L120 |
| gate_up r1 wall_us | 109.733 µs | `opt4_r1_full.json` L79 |
| gate_up r2 wall_us | 65.717 µs | `opt4_r2_full.json` L79 |
| gate_up drift | 109.733 / 65.717 = **1.6698×** | Independent recomputation |
| reported drift | 1.67× | PAPER_DRAFT.md, EXPERIMENT_LOG.md |

**Verification**: ✅ EXACT MATCH. The drift value of 1.6698× rounds to 1.67×. Both JSON files have `finite_guard=true`, `fp_fusion='0'`, `isolated_not_in_situ=true`, `n_reps=200`, `warmup_reps=20`.

**Endpoint-sensitivity disclosure**: ✅ PROPERLY DISCLOSED.
- `opt4_r1_full.json` and `opt4_r2_full.json` both carry `isolated_not_in_situ=true`
- EXPERIMENT_LOG.md E16 explicitly states: "端点跨越由 gate_up_proj 单 family 漂移（0.5475→0.9141，wall 1.6698×）驱动；反事实仅交换 gate_up：0.5996/0.5913 均落 <0.60；不做单一强标签"
- `reviews/ea_opt4_results.md` independently confirms: "端点跨越完全由 gate_up 单家族漂移驱动"

---

### 1.8 Quality Claims

#### E4 Floor (NLL 10.79)
| Field | Value | Source |
|-------|-------|--------|
| fused wikitext_nll_per_token | 10.786211917442934 | `quality_full.json` L24 |
| two_pass wikitext_nll_per_token | 10.786277037646089 | L51 |
| reference wikitext_nll_per_token | 10.784368496920381 | L78 |
| reported E4 floor | NLL 10.79 | PAPER_DRAFT.md |

**Verification**: ✅ CORRECT. The three-mode values cluster around 10.785–10.786, rounding to 10.79. Labeled as "floor" correctly in `quality_full.json` scope field and downstream documents.

#### GDN 340M Floor (NLL 9.57)
| Field | Value | Source |
|-------|-------|--------|
| reported NLL | 9.571 | EXPERIMENT_LOG.md L274, SEAL_48H_LEDGER.md L220 |
| verdict | ABORT_FLOOR | EXPERIMENT_LOG.md E18/E21 |
| threshold | 9.5 | G1-Q plan |

**Verification**: ⚠️ TRACEABILITY GAP. The NLL 9.57 is recorded as text in EXPERIMENT_LOG.md and SEAL_48H_LEDGER.md but **no dedicated JSON artifact file exists** in the results directory. The value is referenced in `audit/EA_DA_g1q_gate_review.md` and `G1B_STATUS_SUMMARY.md` as a reproduced text value. While the computation is documented and EA/DA have independently verified it, the absence of a `*_nll_gate.json` or equivalent artifact means this claim cannot be directly traced to a standalone machine-readable file.

#### 1.3B NON_FLOOR (acc=0.705)
| Field | Value | Source |
|-------|-------|--------|
| accuracy | 0.705 | `g1b_quality_eval_repro5.json` L12 |
| n_samples | 200 | L4 |
| verdict | NON_FLOOR | L20 |

**Verification**: ✅ EXACT MATCH. The artifact clearly shows the value, sample size, and verdict.

---

### 1.9 Cross-Model: All 4 Checkpoints CROSS_MODEL_REPLICATED

The claim references four checkpoints:
1. E4 Triadic E=4 (original)
2. gdn340m E=1 (`m-a-p/340M-20B-GatedDeltaNet-pure-baseline`)
3. linear-moe-hub 1.3B community (`linear-moe-hub/Gated-Deltanet-1.3B`)
4. irodkin 340M-Kestrel (`irodkin/GDN-340M-Kestrel`)

| Checkpoint | Artifact | Status |
|------------|----------|--------|
| gdn340m | `g1b_cross_model_340m_smoke.json` | ✅ PASS |
| gdn340m | `g1b_cross_model_340m_cpu.json` | ✅ PASS |
| gdn340m Kestrel | `g1b_cross_model_340m_kestrel_cpu.json` | ✅ PASS |
| 1.3B | `g1b_quality_eval_repro5.json` (NON_FLOOR) | ✅ PASS |

**Critical Gap**: The formal `opt_g1_replication_v2_{fused,two_pass,official}.json` files (referenced in ARTIFACT_PACKAGE.md L50, SEAL_48H_LEDGER.md L208, G1_INCIDENT_LOG.md) are **MISSING** from the current tree. Only DEFECT files exist in `archive_prefix_g1/`:
- `opt_g1_replication_v2_fused.kernel0_DEFECT.json`
- `opt_g1_replication_v2_two_pass.kernel0_DEFECT.json`
- `opt_g1_replication_v2_official.kernel0_DEFECT.json`

These DEFECT files show `G_ub_step_ms=0.0`, `D_A_over_Gub=Infinity`, and `verdict=PARTIAL_REPLICATION` — clearly not the final CROSS_MODEL_REPLICATED artifacts. The SEAL_48H_LEDGER.md claims "v2 kernel-only 口径... REPL_EXIT=0" but the actual files are not present.

**Additionally**: The task claims "all 4 checkpoints CROSS_MODEL_REPLICATED". The evidence shows CROSS_MODEL_REPLICATED for the GDN 340M (3-way: fused, two_pass, official FLA), but the 1.3B and Kestrel checkpoints are acceptance PASS files, not replication CROSS_MODEL_REPLICATED verdicts. The PAPER_DRAFT.md T7b and T7c describe these as separate acceptances, not as full CROSS_MODEL_REPLICATED replications.

**Verdict**: ⚠️ INCOMPLETE TRACEABILITY. The CROSS_MODEL_REPLICATED verdict for 4 checkpoints cannot be fully traced to present artifacts.

---

## 2. Confidence Interval Verification

| Claim | CI Method | CI Reported | Correct? |
|-------|-----------|-------------|----------|
| T4 L128 geo 1.0856 | Bootstrap 95% percentile on mean log(speedup), 10,000 resamples | [1.0255, 1.1577] | ✅ YES |
| T4 L512 geo 1.0249 | Bootstrap 95% percentile on mean log(speedup), 10,000 resamples | [0.9779, 1.0823] | ✅ YES |
| E7 model speedup L128 | No CI (p50 comparison) | N/A | ✅ CORRECTLY OMITTED |
| E7 model speedup L512 | No CI (p50 comparison) | N/A | ✅ CORRECTLY OMITTED |
| OPT-4 aggregate util | No CI (n=2 non-independent) | N/A | ✅ CORRECTLY OMITTED |
| G1B quality LAMBADA | No CI reported (single point estimate) | N/A | ⚠️ GAP |

**Note on G1B quality**: The G1B quality eval (acc=0.705, n=200) has no reported CI. While the G3 quality matrix for E4 reports a bootstrap CI [−0.06, 0.0]pp, the 1.3B evaluation lacks this. This is a minor gap but not blocking given the NON_FLOOR verdict is robust.

---

## 3. Endpoint-Sensitive Results Disclosure (OPT-4)

| Disclosure Requirement | Status | Evidence |
|------------------------|--------|----------|
| Dual-branch reporting (r1/r2) | ✅ YES | opt4_r1_full.json, opt4_r2_full.json, EXPERIMENT_LOG.md E16 |
| No single strong label | ✅ YES | "不做单一强标签" in EXPERIMENT_LOG.md E16 |
| gate_up drift driver identified | ✅ YES | 1.6698× drift documented |
| Counterfactual <0.60 disclosed | ✅ YES | 0.5996/0.5913 in EXPERIMENT_LOG.md |
| isolated_not_in_situ=true | ✅ YES | Both JSON files |
| n=2 non-independent disclosed | ✅ YES | EXPERIMENT_LOG.md E16, ea_opt4_results.md |

**Verdict**: ✅ PASS — All endpoint-sensitivity disclosures are present and correct.

---

## 4. Floor/Quality Claim Labeling

| Claim | Label | Correct? | Evidence |
|-------|-------|----------|----------|
| E4 NLL 10.79 | "floor" | ✅ YES | quality_full.json scope field, PAPER_DRAFT.md T8 |
| GDN 340M NLL 9.57 | "ABORT_FLOOR" | ✅ YES | EXPERIMENT_LOG.md E18/E21 |
| 1.3B acc 0.705 | "NON_FLOOR" | ✅ YES | g1b_quality_eval_repro5.json verdict field |
| "quality non-inferiority unproven" boundary | Maintained | ✅ YES | PAPER_DRAFT.md, EXPERIMENT_LOG.md |

**Verification**: ✅ PASS — All floor/quality claims are correctly labeled with appropriate boundary language.

---

## 5. 1.809× Operator and 1.03× Model Claims Co-Reporting

**Requirement**: The 1.809× operator and 1.03× model claims must ALWAYS be reported together.

| Document | Co-reporting | Evidence |
|----------|--------------|----------|
| EXPERIMENT_LOG.md E13 boundary | ✅ YES | "算子 1.809× 与模型 1.03× 并列" |
| EXPERIMENT_LOG.md E14 boundary | ✅ YES | "算子 1.809× 与模型 1.03× 并列" |
| EXPERIMENT_LOG.md E15 boundary | ✅ YES | "算子 1.809× 与模型 1.03× 并列" |
| EXPERIMENT_LOG.md E16 boundary | ✅ YES | "算子 1.809× 与模型 1.03× 并列" |
| PAPER_DRAFT.md red lines | ✅ YES | "(2) operator 1.809x and model 1.032653x/1.026383x always reported together" |
| reviews/b_closure_combined.md | ✅ YES | "1.809× 与 1.032653×/1.026383× 并列" |
| reviews/data_analyst_e6.md | ✅ YES | "推荐 bv16/w8（56.320us/1.809×）" with E7 model context |

**Verdict**: ✅ PASS — The co-reporting requirement is consistently enforced across all major documents.

---

## 6. Census Values NOT Treated as TPOT

| Disclosure | Status | Evidence |
|------------|--------|----------|
| "census 不是 TPOT/CI 样本" | ✅ YES | EXPERIMENT_LOG.md E13, E14 |
| "profile wall ≠ TPOT" | ✅ YES | EXPERIMENT_LOG.md E13, E14, E15 |
| "E7 仍是唯一 TPOT 锚" | ✅ YES | EXPERIMENT_LOG.md E15, OPT3_LAUNCH_GAP_PLAN.md |
| e14_kernel_census.json note | ✅ YES | "raw kernel-sum/TPOT: <0.25 LAUNCH_BOUND_CONFIRMED..." |

**Verdict**: ✅ PASS — Census values are never substituted for TPOT.

---

## 7. CUPTI Inflation Bounds

| Claim | Bound | Status | Evidence |
|-------|-------|--------|----------|
| kernel-sum/TPOT is upper bound on GPU share | Upper bound | ✅ YES | EXPERIMENT_LOG.md E13, e14_kernel_census.json registered_rule |
| kernel-sum/TPOT is lower bound on launch share | Lower bound | ✅ YES | EXPERIMENT_LOG.md E13, e14_kernel_census.json registered_rule |
| "CUPTI 膨胀使真实 launch 份额可能更高" | Disclosure | ✅ YES | EXPERIMENT_LOG.md E14 |

**Verification**: ✅ PASS — The bounds are correctly and consistently stated.

---

## 8. Missing Traceability

| # | Claim | Gap | Severity |
|---|-------|-----|----------|
| T1 | GDN 340M NLL 9.57 floor | No dedicated JSON artifact; value only in EXPERIMENT_LOG.md and G1B_STATUS_SUMMARY.md text | MEDIUM |
| T2 | CROSS_MODEL_REPLICATED × 4 checkpoints | `opt_g1_replication_v2_*.json` files MISSING; only DEFECT files in `archive_prefix_g1/` | HIGH |
| T3 | E13 recurrent kernel share 4.0–4.3% of TPOT | Value in EXPERIMENT_LOG.md text only; no standalone JSON | LOW |

---

## 9. Incorrect Statistical Interpretations

**None found.**

All statistical claims are correctly interpreted:
- T4 L512 CI contains 1.0 → correctly labeled "GATE_12X_NOT_SUPPORTED"
- T4 L128 CI excludes 1.0 → geometric mean speedup claim is supported
- E7 p50 comparison correctly labeled as such (not a paired bootstrap)
- OPT-4 n=2 correctly labeled as non-independent with no CI

---

## 10. Recommendations

### High Priority
1. **Restore or regenerate `opt_g1_replication_v2_{fused,two_pass,official}.json`** — These files are referenced in ARTIFACT_PACKAGE.md and SEAL_48H_LEDGER.md as evidence for CROSS_MODEL_REPLICATED, but are absent from the current tree. The current DEFECT files show incorrect G_ub=0 values. Without these files, the 4-checkpoint CROSS_MODEL_REPLICATED claim lacks direct artifact traceability.

### Medium Priority
2. **Create a dedicated JSON artifact for GDN 340M NLL 9.57** — Currently only in EXPERIMENT_LOG.md text. A `nll_gate_g1b_340m_official.json` would complete traceability.

### Low Priority
3. **Consider exporting E13 formal attribution matrix to JSON** — The 4.0–4.3% TPOT recurrent share and other E13 values are currently only in EXPERIMENT_LOG.md text. While this is acceptable for a ledger, a `e13_formal_attribution.json` would improve machine-verifiability.

### Procedural
4. **Add CI to G1B quality eval** — The 1.3B LAMBADA eval (acc=0.705, n=200) has no confidence interval. While not blocking for a NON_FLOOR verdict, adding a Wilson score interval or bootstrap CI would strengthen the claim.

---

## 11. Detailed Claim-to-Artifact Mapping

| Numeric Claim | Artifact File | Exact Value | Match? |
|---------------|---------------|-------------|--------|
| fused p50 56.32µs | `results/microbench/fused_bv16_w8.json` | 56.32000043988228 | ✅ |
| two_pass p50 101.89µs | `results/microbench/two_pass_rerun.json` | 101.88800096511841 | ✅ |
| operator speedup 1.809× | Recomputed from above | 1.8093 | ✅ |
| L128 model speedup 1.032653× | `results/end_to_end/e7_recomputed_stats.json` | 1.0326526851682796 | ✅ |
| L512 model speedup 1.026383× | `results/end_to_end/e7_recomputed_stats.json` | 1.0263832374112531 | ✅ |
| T4 L128 geo 1.0856 | `t4_paired_analysis_r2_n50.json` | 1.0856066323831801 | ✅ |
| T4 L128 CI [1.0255, 1.1577] | `t4_paired_analysis_r2_n50.json` | [1.0255469370719705, 1.1576654777444446] | ✅ |
| T4 L512 geo 1.0249 | `t4_paired_analysis_r2_L512_n50.json` | 1.0248673755339408 | ✅ |
| T4 L512 CI [0.9779, 1.0823] | `t4_paired_analysis_r2_L512_n50.json` | [0.9779411765832756, 1.0823156915940437] | ✅ |
| host launch ≥45–52% | `e14_kernel_census.json` + EXPERIMENT_LOG.md E13/E14 | 45.0–52.2% (recomputed) | ✅ |
| weight streaming 75–78% | `e14_kernel_census.json` stage_exec_share_mean | 74.95–77.61% | ✅ |
| recurrent kernel 4.0–4.3% TPOT | EXPERIMENT_LOG.md E13 (text) | 4.0–4.3% | ⚠️ TEXT ONLY |
| OPT-4 r1 0.568 | `opt4_r1_full.json` | 0.568261 | ✅ |
| OPT-4 r2 0.625 | `opt4_r2_full.json` | 0.625275 | ✅ |
| OPT-4 gate_up drift 1.67× | `opt4_r1_full.json` + `opt4_r2_full.json` | 1.6698× | ✅ |
| E4 floor NLL 10.79 | `quality_full.json` | 10.786211917442934 | ✅ |
| GDN 340M floor NLL 9.57 | EXPERIMENT_LOG.md E18/E21 (text) | 9.571 | ⚠️ NO ARTIFACT |
| 1.3B NON_FLOOR acc 0.705 | `g1b_quality_eval_repro5.json` | 0.705 | ✅ |
| CROSS_MODEL_REPLICATED ×4 | `opt_g1_replication_v2_*.json` | MISSING | ❌ GAP |

---

## 12. Overall Verdict

**CONDITIONAL PASS**

The numeric claims in the SEAL project are largely well-supported by traceable artifacts with correct statistical methodology and proper disclosure of limitations. The key strengths are:

1. ✅ All primary performance claims (1.809×, 1.03×, T4 paired CIs, OPT-4 dual-branch) are traceable to specific JSON files with exact matching values.
2. ✅ Confidence intervals are correctly computed (bootstrap 95% percentile on mean log(speedup), 10,000 resamples) and properly reported.
3. ✅ Endpoint-sensitive results (OPT-4) are fully disclosed with dual-branch reporting, counterfactual analysis, and no single strong label.
4. ✅ Floor/quality claims are correctly labeled with appropriate boundary language.
5. ✅ The 1.809× and 1.03× claims are consistently co-reported across all major documents.
6. ✅ Census values are explicitly not treated as TPOT, with multiple disclosure layers.
7. ✅ CUPTI inflation bounds are correctly stated (upper bound on GPU share, lower bound on launch share).

**Two traceability gaps require attention before full closure:**

1. **HIGH**: The `opt_g1_replication_v2_*.json` files for the CROSS_MODEL_REPLICATED claim are missing from the current tree. Only DEFECT files exist. This must be resolved for the "all 4 checkpoints CROSS_MODEL_REPLICATED" claim to be fully auditable.

2. **MEDIUM**: The GDN 340M NLL 9.57 floor claim lacks a dedicated JSON artifact. The value is only in EXPERIMENT_LOG.md text. A dedicated artifact should be created.

---

*Report generated by Data Analyst subagent. Read-only audit — no files modified.*
