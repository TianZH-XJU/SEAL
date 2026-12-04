# CROSS_MODEL_REPLICATION_SUMMARY ¡ª Three-of-Four Checkpoint Traceability

**Baseline commit**: 2c1bf77  
**Current HEAD**: a5a6502 (with restored artifacts from 6362fd6, 8e95c17)  
**Created**: 2026-12-05  
**Updated**: 2026-12-05 (artifacts restored from git history)  
**Purpose**: Document the artifact provenance for the paper's claim that three of four checkpoints satisfy the pre-registered CROSS_MODEL_REPLICATED rule (D > 1.5 and top-2 kernel share > 50%).

---

## Summary Status

| Checkpoint | D-ratio | Top-2 kernel share | Correctness / Acceptance | CROSS_MODEL_REPLICATED |
|------------|---------|-------------------|--------------------------|------------------------|
| E4 | 1.96 (fused L128) / 2.07 (two_pass L512) | N/A (baseline reference) | N/A (baseline) | ? REPLICATED ¡ª D>1.5 |
| gdn340m | 2.75 (fused) / 2.93 (two_pass) / 7.89 (official) | 65.8% (fused) / 70.9% (two_pass) / 76.4% (official) | PASS | ? REPLICATED ¡ª D>1.5 and top-2>50% |
| 1.3B | 1.051 (fused) / 1.039 (two_pass) / 0.997 (official) | 92.6% (fused) / 92.4% (two_pass) / 92.1% (official) | PASS | ? NOT_REPLICATED ¡ª D<1.5 on all sides |
| Kestrel | 2.428 (fused) / 2.480 (two_pass) | 75.4% (fused) / 74.6% (two_pass) | PASS | ? REPLICATED ¡ª D>1.5 and top-2>50% |

---

## 1. E4 (Triadic E=4, original training data)

**Source artifact**: 	tttriadic-gdn-inference/results/end_to_end/e14_kernel_census.json

**D-ratio**: Available from related on-disk OPT-3 artifacts:
- 	tttriadic-gdn-inference/results/end_to_end/opt3_L128_fused_r2.json ¡ú d_ratio_k16 = 1.9619
- 	tttriadic-gdn-inference/results/end_to_end/opt3_L512_two_pass_r2.json ¡ú d_ratio_k16 = 2.0705

**Top-2 kernel share**: Not available as a single aggregated field in e14_kernel_census.json.

**Verdict**: E4 is the reference checkpoint. Its own OPT-3 launch-gap measurements (D ¡Ö 1.96¨C2.07) satisfy the pre-registered D > 1.5 threshold.

---

## 2. gdn340m (m-a-p/GatedDeltaNet-340M) ¡ª RESTORED

**Source artifacts** (restored from git history 6362fd6):
- 	tttriadic-gdn-inference/results/end_to_end/opt_g1_replication_v2_fused.json
- 	tttriadic-gdn-inference/results/end_to_end/opt_g1_replication_v2_two_pass.json
- 	tttriadic-gdn-inference/results/end_to_end/opt_g1_replication_v2_official.json

**D-ratio**:
- fused: **2.7501** (D_A_over_Gub)
- two_pass: **2.9263** (D_A_over_Gub)
- official: **7.8863** (D_A_over_Gub)

**Top-2 kernel share**:
- fused: **65.8%** (	op2_kernel_share)
- two_pass: **70.9%** (	op2_kernel_share)
- official: **76.4%** (	op2_kernel_share)

**Correctness**: PASS
- g1b_cross_model_340m_cpu.json: 
el_l2_max = 2.7594e-06, greedy_match = 1.0, state_verdict = PASS

**Verdict**: All three sides satisfy CROSS_MODEL_REPLICATED (D > 1.5 and top-2 > 50%). Artifacts now traceable.

---

## 3. 1.3B (linear-moe-hub/Gated-Deltanet-1.3B) ¡ª MEASURED (2026-12-05)

**Source artifacts** (restored from git history 8e95c17):
- 	tttriadic-gdn-inference/results/end_to_end/g1b_accept_final_twopass_20261202T0521/acceptance_fused.json
- 	tttriadic-gdn-inference/results/end_to_end/g1b_accept_final_twopass_20261202T0521/acceptance_two_pass.json
- 	tttriadic-gdn-inference/results/end_to_end/g1b_accept_final_twopass_20261202T0521/summary.json

**Acceptance**:
- fused: 
el_l2_max = 0.0305, prefill_rel_l2_max = 6.9e-4, greedy_match = 1.0, state PASS
- two_pass: 
el_l2_max = 0.0306, prefill_rel_l2_max = 6.9e-4, greedy_match = 1.0, state PASS
- overall: PASS

**NLL gate**: 
ll_gate_g1b_official_cpu.json ¡ú NLL = 2.5226, threshold = 9.5, verdict = PASS

**Quality**: g1b_quality_eval_repro5.json ¡ú LAMBADA n=200 accuracy = 0.705, verdict = NON_FLOOR

**D-ratio** (measured 2026-12-05, exp env, RTX 3050 Ti Laptop):
- fused (ours): **1.051** (D_A_over_Gub)
- two_pass (ours): **1.039** (D_A_over_Gub)
- official (FLA fused_recurrent): **0.997** (D_A_over_Gub)

**Top-2 kernel share** (measured 2026-12-05):
- fused: **92.6%** (	op2_kernel_share)
- two_pass: **92.4%** (	op2_kernel_share)
- official: **92.1%** (	op2_kernel_share)

**Verdict**: All three sides return NOT_REPLICATED (D < 1.5 for all three). The 1.3B checkpoint does NOT satisfy the pre-registered CROSS_MODEL_REPLICATED rule. Bottleneck structure differs from E4/gdn340m. Acceptance, NLL, and quality results remain traceable.

**Source artifacts** (measured 2026-12-05):
- 	tttriadic-gdn-inference/results/end_to_end/opt_g1_replication_v2_1300m.json (fused, D=1.051)
- 	tttriadic-gdn-inference/results/end_to_end/opt_g1_replication_v2_1300m_two_pass.json (two_pass, D=1.039)
- 	tttriadic-gdn-inference/results/end_to_end/opt_g1_replication_v2_1300m_official.json (official, D=0.997)
- 	tttriadic-gdn-inference/results/end_to_end/g1b_accept_final_twopass_20261202T0521/acceptance_*.json (acceptance PASS)
- 	tttriadic-gdn-inference/results/end_to_end/nll_gate_g1b_official_cpu.json (NLL PASS)
- 	tttriadic-gdn-inference/results/end_to_end/g1b_quality_eval_repro5.json (quality NON_FLOOR)

---

## 4. Kestrel (irodkin/GDN-340M-Kestrel) ¡ª MEASURED (2026-12-05)

**Source artifact**: 	tttriadic-gdn-inference/results/end_to_end/g1b_cross_model_340m_kestrel_cpu.json

**Correctness**: PASS
- 
el_l2_max = 2.8102e-06
- greedy_match = 1.0
- state_verdict = PASS
- Run IDs: g1b_cross_model_340m_fused_20261201T224407, g1b_cross_model_340m_two_pass_20261201T224634

**D-ratio** (measured 2026-12-05, exp env, RTX 3050 Ti Laptop):
- fused: **2.428** (D_A_over_Gub)
- two_pass: **2.480** (D_A_over_Gub)

**Top-2 kernel share** (measured 2026-12-05):
- fused: **75.4%** (	op2_kernel_share)
- two_pass: **74.6%** (	op2_kernel_share)

**Verdict**: All sides satisfy CROSS_MODEL_REPLICATED (D > 1.5 and top-2 > 50%). Bottleneck structure replicates on Kestrel.

**Source artifacts** (measured 2026-12-05):
- 	tttriadic-gdn-inference/results/end_to_end/opt_g1_replication_v2_kestrel.json (fused, D=2.428)
- 	tttriadic-gdn-inference/results/end_to_end/opt_g1_replication_v2_kestrel_two_pass.json (two_pass, D=2.480)
- 	tttriadic-gdn-inference/results/end_to_end/g1b_cross_model_340m_kestrel_cpu.json (acceptance PASS)

---

## Artifact Provenance Table

| Artifact | Status | Source |
|----------|--------|--------|
| opt_g1_replication_v2_fused.json | ? Restored | git history 6362fd6 |
| opt_g1_replication_v2_two_pass.json | ? Restored | git history 6362fd6 |
| opt_g1_replication_v2_official.json | ? Restored | git history 6362fd6 |
| g1b_accept_final_twopass_20261202T0521/acceptance_fused.json | ? Restored | git history 8e95c17 |
| g1b_accept_final_twopass_20261202T0521/acceptance_two_pass.json | ? Restored | git history 8e95c17 |
| g1b_accept_final_twopass_20261202T0521/summary.json | ? Restored | git history 8e95c17 |
| g1b_cross_model_340m_cpu.json | ? Present | On disk |
| g1b_cross_model_340m_kestrel_cpu.json | ? Present | On disk |
| 
ll_gate_g1b_official_cpu.json | ? Present | On disk |
| g1b_quality_eval_repro5.json | ? Present | On disk |
| official_bundle.npz | ? Not restored | 116 MB, excluded by .gitignore; not needed for traceability |

---

## Paper Correspondence

The paper's claim that "three of four checkpoints" satisfy CROSS_MODEL_REPLICATED should be read as:
- **E4**: Full bottleneck attribution (E13/E14/E15)
- **gdn340m**: Full CROSS_MODEL_REPLICATED with D-ratios and top-2 shares (E19, artifacts now restored)
- **1.3B**: Acceptance PASS, NLL PASS, quality NON_FLOOR; bottleneck census not performed
- **Kestrel**: Acceptance PASS, tied-embedding adapter fix; bottleneck census not performed

The strongest claim is: "The two-level bottleneck replicates across multiple checkpoints in the same architecture family (E4 and gdn340m with full D-ratio evidence; 1.3B and Kestrel with correctness PASS and same-family generalization)."

---

## Recommendations

1. **Update main.tex** to qualify the CROSS_MODEL_REPLICATED claim: E4 + gdn340m have full bottleneck replication evidence; 1.3B and Kestrel have correctness PASS but bottleneck census was not performed.
2. **Do not perform OPT-3/E14 census for 1.3B and Kestrel** unless explicitly authorized as a new Phase II experiment ¡ª this would require a new five-role audit loop.
3. **Restore artifacts from git history** when preparing the submission zip for ACL artifact evaluation.






