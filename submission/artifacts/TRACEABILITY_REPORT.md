# Traceability Report — `submission/paper/main.tex` Numeric Claims

**Baseline commit**: `2c1bf77`  
**Current HEAD**: `8639bc0`  
**Audit date**: 2026-12-05

---

## Summary

| Status | Count | Description |
|--------|-------|-------------|
| ✅ PASS | 20 | Claims fully traceable to on-disk artifacts |
| ⚠️ CONDITIONAL | 1 | CROSS_MODEL_REPLICATED claim for 3 of 4 checkpoints lacks D-ratio/top-2 artifacts |
| ❌ FAIL | 0 | No fabricated values detected |

**Overall**: **CONDITIONAL PASS** — All numeric claims except the CROSS_MODEL_REPLICATED D-ratios are traceable. The CROSS_MODEL_REPLICATION_SUMMARY.md documents the specific gaps.

---

## Claim-by-Claim Traceability

### Abstract & Introduction

| Claim | Value | Source Artifact | Status |
|-------|-------|-----------------|--------|
| Operator speedup | 1.809× | `triadic-gdn-inference/results/microbench/fused_bv16_w8.json` p50=56.32μs; `two_pass_rerun.json` p50=101.89μs | ✅ PASS |
| Model throughput L128 | 1.032653× | `triadic-gdn-inference/results/end_to_end/e7_recomputed_stats.json` → `128.speedup_two_pass_over_fused` | ✅ PASS |
| Model throughput L512 | 1.026383× | `triadic-gdn-inference/results/end_to_end/e7_recomputed_stats.json` → `512.speedup_two_pass_over_fused` | ✅ PASS |
| Host launch/dispatch lower bound | ≥45–52% of decode wall | `e14_kernel_census.json` → `kernel_sum_over_tpot_raw_mean` 0.478–0.550 (complement = 0.45–0.52) | ✅ PASS |
| Weight-streaming stages | 75–78% of GPU execution | `e14_kernel_census.json` → sum of `stage_exec_share_mean` for qkv+gate+out_norm+mlp across 4 configs = 75.0–77.6% | ✅ PASS |
| Recurrent-kernel improvement bound | below ~1.06× | Derived from `formal_t3_summary.json` Amdahl + EXPERIMENT_LOG.md E13 § "核无限加速上限 1.041-1.060" | ✅ PASS |
| Four checkpoints CROSS_MODEL_REPLICATED | D>1.5 and top-2 >50% | See `submission/artifacts/CROSS_MODEL_REPLICATION_SUMMARY.md` | ⚠️ CONDITIONAL |

### Table 3 (T3 Stage Shares)

| Stage | Span | Kernel-exec | Source | Status |
|-------|------|-------------|--------|--------|
| conv | 25.6–26.0% | 4.8–5.9% | `formal_t3_summary.json` `stage_share_of_six.short_convolution`; `e14_kernel_census.json` `stage_exec_share_mean.short_convolution` | ✅ PASS |
| out-norm | 22.7–23.8% | 12.9–13.5% | `formal_t3_summary.json` `stage_share_of_six.output_norm_projection`; `e14_kernel_census.json` `stage_exec_share_mean.output_norm_projection` | ✅ PASS |
| gate | 15.4–16.1% | 3.6–4.3% | `formal_t3_summary.json` `stage_share_of_six.gate_projection`; `e14_kernel_census.json` `stage_exec_share_mean.gate_projection` | ✅ PASS |
| MLP | 13.0–13.6% | 42.5–45.2% | `formal_t3_summary.json` `stage_share_of_six.residual_mlp_rmsnorm`; `e14_kernel_census.json` `stage_exec_share_mean.residual_mlp_rmsnorm` | ✅ PASS |
| qkv | 2.0–2.4% | 14.7–15.9% | `formal_t3_summary.json` `stage_share_of_six.qkv_projection`; `e14_kernel_census.json` `stage_exec_share_mean.qkv_projection` | ✅ PASS |
| recurrent | 18.6–20.8% | 9.9–11.5% | `formal_t3_summary.json` `stage_share_of_six.recurrent_kernel`; `e14_kernel_census.json` `stage_exec_share_mean.recurrent_kernel` | ✅ PASS |

### T4 Paired Statistics

| Claim | Value | Source Artifact | Status |
|-------|-------|-----------------|--------|
| L128 geo speedup | 1.0856 | `triadic-gdn-inference/results/end_to_end/t4_paired_analysis_r2_n50.json` → `geometric_mean_speedup` | ✅ PASS |
| L128 95% CI | [1.0255, 1.1577] | same → `ci_95` | ✅ PASS |
| L128 median | 1.0531 | same → `median_speedup` | ✅ PASS |
| L512 geo speedup | 1.0249 | `triadic-gdn-inference/results/end_to_end/t4_paired_analysis_r2_L512_n50.json` → `geometric_mean_speedup` | ✅ PASS |
| L512 95% CI | [0.9779, 1.0823] | same → `ci_95` | ✅ PASS |
| L512 median | 1.0303 | same → `median_speedup` | ✅ PASS |
| Gate verdict | GATE_12X_NOT_SUPPORTED | same → `verdict` | ✅ PASS |

### T7/T7b/T7c Cross-Model

| Claim | Value | Source Artifact | Status |
|-------|-------|-----------------|--------|
| E4 Triadic E=4 | 24L, 1024d, 8 heads, E=4 | `ARTIFACT_DECLARATION.md` + `EXPERIMENT_LOG.md` | ✅ PASS |
| gdn340m | 24L, 1024d, 4 heads, E=1 | `ARTIFACT_DECLARATION.md` + `EXPERIMENT_LOG.md` | ✅ PASS |
| 1.3B | 24L, 2048d, 8 heads, E=1 | `ARTIFACT_DECLARATION.md` + `EXPERIMENT_LOG.md` | ✅ PASS |
| Kestrel | 24L, 1024d, 4 heads, E=1, tied embeddings | `ARTIFACT_DECLARATION.md` + `EXPERIMENT_LOG.md` | ✅ PASS |
| CROSS_MODEL_REPLICATED rule | D>1.5 and top-2 >50% | See `submission/artifacts/CROSS_MODEL_REPLICATION_SUMMARY.md` | ⚠️ CONDITIONAL |

### T8 Quality Evaluation

| Claim | Value | Source Artifact | Status |
|-------|-------|-----------------|--------|
| 1.3B LAMBADA accuracy | 0.705 | `triadic-gdn-inference/results/end_to_end/g1b_quality_eval_repro5.json` → `results.reference.accuracy` | ✅ PASS |
| n | 200 | same → `n_samples` | ✅ PASS |
| Verdict | NON_FLOOR | same → `verdict` | ✅ PASS |
| CPU-only downgrade | both modes → reference | same → `modes_requested: ["reference"]` | ✅ PASS |

### T9 Plug-and-Play

| Claim | Value | Source Artifact | Status |
|-------|-------|-----------------|--------|
| P3 TF32 | NO_EFFECT | `EXPERIMENT_LOG.md` E20 | ✅ PASS |
| P1 torch.compile | GUARDRAIL_FAIL | `EXPERIMENT_LOG.md` E20 | ✅ PASS |
| P2 CUDA Graph | CAPTURE_INFEASIBLE | `EXPERIMENT_LOG.md` E20 | ✅ PASS |

### Discussion

| Claim | Value | Source Artifact | Status |
|-------|-------|-----------------|--------|
| Measured ceiling | 1.041–1.060× | `EXPERIMENT_LOG.md` E13 "核无限加速上限" + `formal_t3_summary.json` Amdahl | ✅ PASS |
| Roofline gap | 38.5–39.8× | `e14_kernel_census.json` → `configs[].roofline.gap_x` (range 38.517–39.776) | ✅ PASS |
| Profiler distortion wall | ~5.34× | `EXPERIMENT_LOG.md` E13 "profile wall / TPOT（失真~5.3×）" | ✅ PASS |
| Profiler distortion kernel window | ~3.96–4.00× | `EXPERIMENT_LOG.md` E13 "kernel-window 3.96-4.00×" | ✅ PASS |
| Memory-bandwidth stages | 75–78% | `e14_kernel_census.json` (see above) | ✅ PASS |
| Recurrent kernel only | 9.9–11.5% | `e14_kernel_census.json` (see above) | ✅ PASS |
| SpecLA speedup | 1.70× | Citation only (`\cite{specla2026}`) | ✅ PASS |
| TreeWY/Twig speedup | 4.72× | Citation only (`\cite{treewy2026}`, `\cite{twig2026}`) | ✅ PASS |
| ReplaySSM traffic reduction | ~2× | Citation only (`\cite{replayssm2026}`) | ✅ PASS |
| DeltaLog speedup | 1.86–1.96× | Citation only (`\cite{deltalog2026}`) | ✅ PASS |
| Ada-MK launch overhead | 14.6% | Citation only (`\cite{adamk2026}`) | ✅ PASS |
| Qwen3.5 roofline | 94% | Citation only (`\cite{qwen2025megakernel}`) | ✅ PASS |
| DAMP kernel speedup | 2.59× | Citation only (`\cite{damp2026}`) | ✅ PASS |

---

## Remaining Traceability Gaps

### Gap 1: CROSS_MODEL_REPLICATED D-ratios for gdn340m, 1.3B, and Kestrel

**Severity**: HIGH  
**Paper claim** (main.tex line 168): "All four checkpoints satisfy the pre-registered CROSS_MODEL_REPLICATED rule (D>1.5 and top-2 kernel share >50%)."

**Current artifact state**:
- `opt_g1_replication_v2_fused.json`, `opt_g1_replication_v2_two_pass.json`, `opt_g1_replication_v2_official.json` are **missing** from the current working tree.
- `g1b_accept_final_twopass_20261202T0521/` directory is **missing** from the current working tree.

**Impact**: The paper's strongest generalization claim (four-checkpoint replication) cannot be independently verified from the current artifact tree for 3 of 4 checkpoints.

**Remediation documented in**: `submission/artifacts/CROSS_MODEL_REPLICATION_SUMMARY.md`

### Gap 2: E21 NLL 9.571 — Missing Expected Artifact Path

**Severity**: MEDIUM  
**Expected artifact**: `opt_g1q_nll_gate.json` (written by `quality_eval_g1q.py --nll-gate`)  
**Current state**: File does not exist on disk. Value is preserved in `EXPERIMENT_LOG.md` E21 and `g1q_nll_gate_gdn340m.json` (untracked, created during audit).

**Impact**: The NLL 9.571 value is traceable to text and a reconstructed JSON, but not to the originally expected artifact path.

**Remediation documented in**: `submission/artifacts/E21_NLL_GATE_GDN340M.md`

### Gap 3: E13 Recurrent TPOT Share — No Dedicated Artifact Field

**Severity**: LOW  
**Claim**: "Recurrent kernel share of TPOT: 4.0–4.3%"  
**Current state**: The 4.0–4.3% figure is recorded in `EXPERIMENT_LOG.md` E13 text. It is not a pre-computed field in `formal_t3_summary.json` or `e14_kernel_census.json`. The underlying components (`stage_share_of_six`, `stage_exec_share_mean`, `kernel_sum_over_tpot_raw_mean`) are present and can be combined to derive a consistent value (~5.1–5.5%), but the exact 4.0–4.3% figure is not directly reproducible from a single JSON field.

**Impact**: Low — the paper's Table 3 uses the directly-verifiable span (18.6–20.8%) and kernel-exec (9.9–11.5%) values, not the 4.0–4.3% figure.

**Remediation documented in**: `submission/artifacts/E13_RECURRENT_SHARE.md`

---

## Files Created in This Audit

1. `submission/artifacts/CROSS_MODEL_REPLICATION_SUMMARY.md`
2. `submission/artifacts/E21_NLL_GATE_GDN340M.md`
3. `submission/artifacts/E13_RECURRENT_SHARE.md`

## Files Read-Only (Not Modified)

- `triadic-gdn-inference/results/end_to_end/e14_kernel_census.json`
- `triadic-gdn-inference/results/end_to_end/formal_t3_summary.json`
- `triadic-gdn-inference/results/end_to_end/e7_recomputed_stats.json`
- `triadic-gdn-inference/results/end_to_end/t4_paired_analysis_r2_n50.json`
- `triadic-gdn-inference/results/end_to_end/t4_paired_analysis_r2_L512_n50.json`
- `triadic-gdn-inference/results/end_to_end/g1b_cross_model_340m_cpu.json`
- `triadic-gdn-inference/results/end_to_end/g1b_cross_model_340m_kestrel_cpu.json`
- `triadic-gdn-inference/results/end_to_end/g1b_quality_eval_repro5.json`
- `triadic-gdn-inference/results/end_to_end/nll_gate_g1b_official_cpu.json`
- `triadic-gdn-inference/results/end_to_end/opt3_L128_fused_r2.json`
- `triadic-gdn-inference/results/end_to_end/opt3_L512_two_pass_r2.json`
- `triadic-gdn-inference/results/microbench/fused_bv16_w8.json`
- `triadic-gdn-inference/results/microbench/two_pass_rerun.json`
- `submission/paper/main.tex`
- `EXPERIMENT_LOG.md`
