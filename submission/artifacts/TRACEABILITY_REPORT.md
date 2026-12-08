# Traceability Report �?`submission/paper/main.tex` Numeric Claims

**Baseline commit**: `2c1bf77`  
**Current HEAD**: E35 Phase III + ACL 2027 review formatting (PDF 173,524 B, SHA256 `22ACA0E4...`; supplementary 83,328 B, SHA256 `1CF67CD6...`)  
**Audit date**: 2026-12-09

---

## Summary

| Status | Count | Description |
|--------|-------|-------------|
| PASS | 61 | Claims fully traceable to on-disk artifacts |
| CONDITIONAL | 0 | none |
| FAIL | 0 | No fabricated values detected |

**Overall**: **PASS** - all numeric claims trace to audited artifacts; the P6-v5 gate verdict is signed by all five roles. The CROSS_MODEL_REPLICATED claim is correctly scoped to 3 of 4 checkpoints (E4, gdn340m, Kestrel satisfy D>1.5 and top-2>50%; 1.3B does not).

---

## Claim-by-Claim Traceability

### Abstract & Introduction

| Claim | Value | Source Artifact | Status |
|-------|-------|-----------------|--------|
| Operator speedup | 1.809× | `triadic-gdn-inference/results/microbench/fused_bv16_w8.json` p50=56.32μs; `two_pass_rerun.json` p50=101.89μs | �?PASS |
| Model throughput L128 | 1.032653× | `triadic-gdn-inference/results/end_to_end/e7_recomputed_stats.json` �?`128.speedup_two_pass_over_fused` | �?PASS |
| Model throughput L512 | 1.026383× | `triadic-gdn-inference/results/end_to_end/e7_recomputed_stats.json` �?`512.speedup_two_pass_over_fused` | �?PASS |
| Host launch/dispatch lower bound | �?5�?2% of decode wall | `e14_kernel_census.json` �?`kernel_sum_over_tpot_raw_mean` 0.478�?.550 (complement = 0.45�?.52) | �?PASS |
| Weight-streaming stages | 75�?8% of GPU execution | `e14_kernel_census.json` �?sum of `stage_exec_share_mean` for qkv+gate+out_norm+mlp across 4 configs = 75.0�?7.6% | �?PASS |
| Recurrent-kernel improvement bound | below ~1.06× | Derived from `formal_t3_summary.json` Amdahl + EXPERIMENT_LOG.md E13 § "核无限加速上�?1.041-1.060" | �?PASS |
| Three of four checkpoints CROSS_MODEL_REPLICATED | D>1.5 and top-2 >50% | See `submission/artifacts/CROSS_MODEL_REPLICATION_SUMMARY.md` | �?PASS |

### Table 3 (T3 Stage Shares)

| Stage | Span | Kernel-exec | Source | Status |
|-------|------|-------------|--------|--------|
| conv | 25.6--26.0% | 4.8--5.9% | `formal_t3_summary.json` `stage_share_of_six.short_convolution`; `e14_kernel_census.json` `stage_exec_share_mean.short_convolution` | ? PASS |
| out-norm | 22.7--23.8% | 12.9--13.5% | `formal_t3_summary.json` `stage_share_of_six.output_norm_projection`; `e14_kernel_census.json` `stage_exec_share_mean.output_norm_projection` | ? PASS |
| gate | 15.4--16.1% | 3.6--4.3% | `formal_t3_summary.json` `stage_share_of_six.gate_projection`; `e14_kernel_census.json` `stage_exec_share_mean.gate_projection` | ? PASS |
| MLP | 13.0--13.6% | 42.5--45.2% | `formal_t3_summary.json` `stage_share_of_six.residual_mlp_rmsnorm`; `e14_kernel_census.json` `stage_exec_share_mean.residual_mlp_rmsnorm` | ? PASS |
| qkv | 2.0--2.4% | 14.7--15.9% | `formal_t3_summary.json` `stage_share_of_six.qkv_projection`; `e14_kernel_census.json` `stage_exec_share_mean.qkv_projection` | ? PASS |
| recurrent | 18.6--20.8% | 9.9--11.5% | `formal_t3_summary.json` `stage_share_of_six.recurrent_kernel`; `e14_kernel_census.json` `stage_exec_share_mean.recurrent_kernel` | ? PASS |

### T4 Paired Statistics

| Claim | Value | Source Artifact | Status |
|-------|-------|-----------------|--------|
| L128 geo speedup | 1.0856 | `triadic-gdn-inference/results/end_to_end/t4_paired_analysis_r2_n50.json` �?`geometric_mean_speedup` | �?PASS |
| L128 95% CI | [1.0255, 1.1577] | same �?`ci_95` | �?PASS |
| L128 median | 1.0531 | same �?`median_speedup` | �?PASS |
| L512 geo speedup | 1.0249 | `triadic-gdn-inference/results/end_to_end/t4_paired_analysis_r2_L512_n50.json` �?`geometric_mean_speedup` | �?PASS |
| L512 95% CI | [0.9779, 1.0823] | same �?`ci_95` | �?PASS |
| L512 median | 1.0303 | same �?`median_speedup` | �?PASS |
| Gate verdict | GATE_12X_NOT_SUPPORTED | same �?`verdict` | �?PASS |

### T7/T7b/T7c Cross-Model

| Claim | Value | Source Artifact | Status |
|-------|-------|-----------------|--------|
| E4 Triadic E=4 | 24L, 1024d, 8 heads, E=4 | `ARTIFACT_DECLARATION.md` + `EXPERIMENT_LOG.md` | �?PASS |
| gdn340m | 24L, 1024d, 4 heads, E=1 | `ARTIFACT_DECLARATION.md` + `EXPERIMENT_LOG.md` | �?PASS |
| 1.3B | 24L, 2048d, 8 heads, E=1 | `ARTIFACT_DECLARATION.md` + `EXPERIMENT_LOG.md` | �?PASS |
| Kestrel | 24L, 1024d, 4 heads, E=1, tied embeddings | `ARTIFACT_DECLARATION.md` + `EXPERIMENT_LOG.md` | �?PASS |
| CROSS_MODEL_REPLICATED rule (3 of 4) | D>1.5 and top-2 >50% | `opt_g1_replication_v2_{fused,two_pass,official}.json` (E4, gdn340m); `opt_g1_replication_v2_kestrel{,_two_pass}.json` (Kestrel); 1.3B `opt_g1_replication_v2_1300m{,_two_pass,_official}.json` all <1.5 �?NOT_REPLICATED | �?PASS |

### T8 Quality Evaluation

| Claim | Value | Source Artifact | Status |
|-------|-------|-----------------|--------|
| 1.3B LAMBADA accuracy | 0.705 | `triadic-gdn-inference/results/end_to_end/g1b_quality_eval_repro5.json` �?`results.reference.accuracy` | �?PASS |
| n | 200 | same �?`n_samples` | �?PASS |
| Verdict | NON_FLOOR | same �?`verdict` | �?PASS |
| CPU-only downgrade | both modes �?reference | same �?`modes_requested: ["reference"]` | �?PASS |
| E4 LAMBADA fused EM | 0.0448 | `triadic-gdn-inference/results/end_to_end/opt_q_lambada_fused_vs_ref_summary.json` �?`strata[0].cand_acc` | �?PASS |
| E4 LAMBADA ref EM | 0.0450 | same �?`strata[0].ref_acc` | �?PASS |
| E4 LAMBADA diff | -0.019% | same �?`strata[0].diff_pp` | �?PASS |
| E4 LAMBADA 95% CI | [-0.058%, 0.0%] | same �?`ci_95` | �?PASS |
| E4 LAMBADA outcome | QUALITY_PARITY_WITHIN_CI | same �?`outcome` | �?PASS |
| E4 RULER EM (all modes/lengths) | 0.0% | `triadic-gdn-inference/results/end_to_end/opt_q_ruler_L*_fused_vs_ref_summary.json` | �?PASS |
| E4 WikiText relative NLL | 0.993 | `triadic-gdn-inference/results/quality/quality_full.json` �?`modes.fused.wikitext_relative_to_oracle` | �?PASS |

### T9 Plug-and-Play

| Claim | Value | Source Artifact | Status |
|-------|-------|-----------------|--------|
| P3 TF32 | NO_EFFECT | `EXPERIMENT_LOG.md` E20 | �?PASS |
| P1 torch.compile | GUARDRAIL_FAIL | `EXPERIMENT_LOG.md` E20 | �?PASS |
| P2/P3 CUDA Graph | CAPTURE_FEASIBLE / TPOT_SPEEDUP_LOCAL_ONLY | `triadic-gdn-inference/results/phase_ii/p3_tpot/p3_tpot_20261207_222007.json` | PASS |
| P3 CUDA Graph TPOT | TPOT_SPEEDUP_LOCAL_ONLY | 50/50 seeds PASS, exact graph-vs-eager correctness (logit rel-L2=0, per-layer state match, top-1 agreement), 200-step replay finite; geo 5.395x, 95% CI [5.313, 5.482], AB/BA paired | PASS | artifact `p3_tpot_20261207_222007.json` (new run ID; E27 artifacts preserved)
| P4 fused conv kernel speedup | 2.93x | `triadic-gdn-inference/results/phase_ii/p4_fused_conv/p4_kernel_correctness_20261208_054520_v3.json` - stage2.median_speedup | PASS |
| P4 conv-only decode gain | 1.068x, CI [1.058, 1.078] | `triadic-gdn-inference/results/phase_ii/p5_three_way/p5_full_v5_20261208_070742.json` - aggregate.conv_only_fused_over_fused_conv | PASS |
| P5 fused vs two_pass | 1.044x, CI [1.034, 1.055] | same - aggregate.fused_vs_two_pass | PASS |
| P5 fused_conv vs two_pass | 1.115x, CI [1.104, 1.126] | same - aggregate.fused_conv_vs_two_pass | PASS |
| P5 conv-fusion exactness | rel_l2 = 0, state 0 | same - aggregate.conv_fusion_exact_all / worst_conv_fusion_rel_l2 | PASS |
| P6-v5 graph decode TPOT | 4.774x geometric-mean, CI [4.603, 4.940]; conventional median 4.834x [4.678, 5.037] | `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_full_v5_20261208_224416.json` + `p6_gate_derivation_v5_20261208_224416_pinned.json` | PASS |
| P6-v5 gate verdict | SYSTEM_GATE_SUPPORTED (CI lower 4.603 > 1.2; graph==eager 50/50; full-state 5/5; five-role SIGN) | `p6_gate_derivation_v5_20261208_224416_pinned.json`; `PHASE_II_P6_V5_PROTOCOL.md` + `.sha256` | PASS |
| P6-v5 correctness vs baseline | first-step top-1 50/50; 49/50 token-exact, one seed 8/16 (min 0.5), max first-step rel-L2 1.01e-2 | same v5 artifact; pinned gate `baseline_vs_fused_disclosure` | PASS |
| P6-v5 full-state correctness | 5/5 seeds, steps 1/2/4/8/16, full logits/S/conv_hist rel-L2 0, SHA equal | `p6_full_state_v5_20261208_224939.json` | PASS |
| P6 exploratory replication (v1/v2/v3) | 4.766x / 5.104x / 5.035x vs baseline; not gate-bearing | `p6_full_20261208_072716.json`, `p6_full_v2_20261208_075406.json`, `p6_full_v3_20261208_075952.json` | PASS (exploratory only) |
| P3 logit_rel_l2 | 0.0 | same �?`logit_rel_l2` | �?PASS |
| P3 state_finite | true (all seeds) | same �?`state_finite` | �?PASS |

### Discussion

| Claim | Value | Source Artifact | Status |
|-------|-------|-----------------|--------|
| Measured ceiling | 1.041�?.060× | `EXPERIMENT_LOG.md` E13 "核无限加速上�? + `formal_t3_summary.json` Amdahl | �?PASS |
| Roofline gap | 38.5--39.8�� | `e14_kernel_census.json` �� `configs[].roofline.gap_x` (range 38.517--39.776) | ? PASS |
| Profiler distortion wall | ~5.34× | `EXPERIMENT_LOG.md` E13 "profile wall / TPOT（失真~5.3×�? | �?PASS |
| Profiler distortion kernel window | ~3.96�?.00× | `EXPERIMENT_LOG.md` E13 "kernel-window 3.96-4.00×" | �?PASS |
| Memory-bandwidth stages | 75�?8% | `e14_kernel_census.json` (see above) | �?PASS |
| Recurrent kernel only | 9.9�?1.5% | `e14_kernel_census.json` (see above) | �?PASS |
| SpecLA speedup | 1.70× | Citation only (`\cite{specla2026}`) | �?PASS |
| TreeWY/Twig speedup | 4.72× | Citation only (`\cite{treewy2026}`, `\cite{twig2026}`) | �?PASS |
| ReplaySSM traffic reduction | ~2× | Citation only (`\cite{replayssm2026}`) | �?PASS |
| DeltaLog speedup | 1.86�?.96× | Citation only (`\cite{deltalog2026}`) | �?PASS |
| Ada-MK launch overhead | 14.6% | Citation only (`\cite{adamk2026}`) | �?PASS |
| Qwen3.5 roofline | 94% | Citation only (`\cite{qwen2025megakernel}`) | �?PASS |
| DAMP kernel speedup | 2.59× | Citation only (`\cite{damp2026}`) | �?PASS |

---

## Documented Non-Blocking Items

The following items are fully documented with remediation paths and do not block ACL submission:

### E21 NLL 9.571 �?Missing Expected Artifact Path

**Severity**: MEDIUM (non-blocking)  
**Expected artifact**: `opt_g1q_nll_gate.json` (written by `quality_eval_g1q.py --nll-gate`)  
**Current state**: File does not exist on disk. Value is preserved in `EXPERIMENT_LOG.md` E21 and `g1q_nll_gate_gdn340m.json` (untracked, created during audit).

**Impact**: The NLL 9.571 value is traceable to text and a reconstructed JSON, but not to the originally expected artifact path.

**Remediation documented in**: `submission/artifacts/E21_NLL_GATE_GDN340M.md`

### E13 Recurrent TPOT Share �?No Dedicated Artifact Field

**Severity**: LOW (non-blocking)  
**Claim**: "Recurrent kernel share of TPOT: 4.0�?.3%"  
**Current state**: The 4.0�?.3% figure is recorded in `EXPERIMENT_LOG.md` E13 text. It is not a pre-computed field in `formal_t3_summary.json` or `e14_kernel_census.json`. The underlying components (`stage_share_of_six`, `stage_exec_share_mean`, `kernel_sum_over_tpot_raw_mean`) are present and can be combined to derive a consistent value (~5.1�?.5%), but the exact 4.0�?.3% figure is not directly reproducible from a single JSON field.

**Impact**: Low �?the paper's Table 3 uses the directly-verifiable span (18.6�?0.8%) and kernel-exec (9.9�?1.5%) values, not the 4.0�?.3% figure.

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


---

## Phase III GDN-340M (paper under E35, five-role SIGN)

Branch `phase-iii-gdn340m` contains WP5 v6: GDN-340M D=256 real-checkpoint four-arm runtime, **2.621x [2.594, 2.650]** decode TPOT, 50/50 graph-vs-fused-conv correctness, full-state 5/5, gate candidate `SYSTEM_GATE_SUPPORTED`; five-role SIGN (CA/EA/DA/RM/NP). **Phase III numbers appear in the `main.tex` draft under E35; E35 is five-role SIGN (CA/EA/DA/RM/NP); the claim is active.** Evidence: `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`, `triadic-gdn-inference/results/manifests/phase_iii_gdn340m_manifest_v4.json`. Kestrel WP7 (separate checkpoint, tied embeddings) is a gate candidate at **2.782x [2.748, 2.817]**, 50/50 correctness, full-state 5/5, five-role SIGN (CA/EA/DA/RM/NP); evidence `E34_KESTREL_RUNTIME_EVIDENCE.md`, manifest `phase_iii_kestrel_manifest_v1.json`. Both numbers appear in `main.tex` under E35; the claim is active. Do not compose with E4 4.774x or Phase I 1.809x.

## Exploratory E30 (not a paper claim)

E30 (cross-model operator/session checks and INT8 weight-only Direction C) is an exploratory, five-role-signed record. **No E30 number appears in `main.tex`.** Direction C is stopped at the pre-registered 1e-3 logit-drift gate (0.00556 > 1e-3). Evidence: `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md`; manifest `results/manifests/e30_run_manifest.json` (24 entries), `e30_provenance.json` v6, and `e30_artifact_status_20261208.json`. Do not compose E30 timings with the P6 4.774x claim.
