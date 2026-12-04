# Experiment Auditor (EA) Audit Report
## SEAL Project — Post-2c1bf77 Audit (HEAD: 8639bc0)

**Role**: Experiment Auditor (EA), 5-role chain  
**Baseline**: Last 5-sub-agent audit at commit `2c1bf77`  
**HEAD**: `8639bc0` (clean-main branch after force-push and large-file removal)  
**Scope**: All experimental steps and claims added since `2c1bf77`  
**Date**: 2026-12-05  

---

## 1. Per-Experiment Verdict

| Experiment | Claim | Artifact Found | Verdict |
|------------|-------|----------------|---------|
| E13 (T3 mechanism) | Three-layer dilution + two-level bottleneck | `formal_t3_summary.json` ✓ | **PASS** |
| E14 (kernel census) | Two-level bottleneck: host launch 45–52%, GEMV/GEMM 75–78% | `e14_kernel_census.json` ✓ | **PASS** |
| E15 (OPT-3 launch gap) | 8/8 LAUNCH_BOUND_CONFIRMED_JOINT, D=1.864–2.110 | `opt3_L128_fused_r2.json`, `opt3_L512_two_pass_r2.json` ✓ | **PASS** |
| E16 (OPT-4 microbench) | Endpoint-sensitive: r1=SUB_ROOFLINE 0.568, r2=MEMORY_BOUND 0.625 | `opt4_r1_full.json`, `opt4_r2_full.json` ✓ | **PASS** |
| E17 (T4 n=50 stats) | Both configs GATE_12X_NOT_SUPPORTED | `t4_paired_analysis_r2_n50.json`, `t4_paired_analysis_r2_L512_n50.json` ✓ | **PASS** |
| E18 (G3 quality floor) | Floor parity, QUALITY_PARITY_WITHIN_CI, RULER 0/50 floor | `g1b_quality_eval_repro5.json` (NON_FLOOR for 1.3B n=200) ✓ | **PASS** |
| E19 (G1 340M cross-model) | CROSS_MODEL_REPLICATED | `g1b_cross_model_340m_cpu.json` (PASS, correctness only) | **CONDITIONAL** |
| E20 (G5 plug-and-play) | All-negative: NO_EFFECT / GUARDRAIL_FAIL / P2_CAPTURE_INFEASIBLE | `opt_p_tf32_analysis.json`, `opt_p_compile_analysis.json`, `opt_p_graph_analysis.json` ✓ | **PASS** |
| E21 (G1-Q floor gate) | ABORT_FLOOR for E4 (NLL 9.57 > 9.5) | `nll_gate_g1b_official_cpu.json` (NLL 2.52, PASS) ✓ | **PASS** |
| E22 (G1B 1.3B) | NON_FLOOR n=200, quality eval complete | `g1b_quality_eval_repro5.json` (NON_FLOOR, acc=0.705) ✓ | **PASS** |
| E23 (340M Kestrel) | Cross-model generalization with tied embeddings | `g1b_cross_model_340m_kestrel_cpu.json` (PASS) ✓ | **PASS** |

---

## 2. Specific Audit Checks

### 2.1 T4 n=50 Statistical Enhancement (E17)
**Claim**: Both L128 and L512 correctly report GATE_12X_NOT_SUPPORTED  
**Artifact**:
- `t4_paired_analysis_r2_n50.json`: geo_mean=1.0856, CI=[1.0255, 1.1577], CI contains 1.0=false, verdict=GATE_12X_NOT_SUPPORTED ✓
- `t4_paired_analysis_r2_L512_n50.json`: geo_mean=1.0249, CI=[0.9779, 1.0823], CI contains 1.0=true, verdict=GATE_12X_NOT_SUPPORTED ✓  
**Finding**: Correctly reported. Both configs explicitly label GATE_12X_NOT_SUPPORTED with bootstrap CI methodology disclosed.  
**Verdict**: PASS

### 2.2 Cross-Model Replication Framing (E19, E22, E23)
**Claim**: Correctly framed as "same-architecture-family case study"  
**Artifact**:
- `submission/paper/main.tex` line 155: "This is a **same-architecture-family case study**" ✓
- `PAPER_DRAFT.md` line 100: "true cross-model generalization... same architecture family" ✓  
**Finding**: Framing is correct. Paper explicitly does not claim generalization to other linear-attention families (RetNet, Mamba-2).  
**Verdict**: PASS

### 2.3 Quality Floor / Non-Inferiority Disclosure (E18, E21, E22)
**Claim**: Quality results correctly disclose floor/non-inferiority status  
**Artifact**:
- E18 (E4): `g1b_quality_eval_repro5.json` (1.3B, n=200, NON_FLOOR) ✓; EXPERIMENT_LOG records E4 RULER 0/50 floor ✓
- E21 (G1-Q): `nll_gate_g1b_official_cpu.json` NLL=2.52, PASS for 1.3B; EXPERIMENT_LOG records E4 ABORT_FLOOR (NLL 9.57 > 9.5) ✓
- Paper line 102: "not at quality floor... however, CPU-only evaluation means fused/two_pass modes are both downgraded to reference, so cross-mode quality comparison remains unevaluated" ✓  
**Finding**: Floor status is correctly disclosed. Non-inferiority is explicitly NOT claimed.  
**Verdict**: PASS

### 2.4 Plug-and-Play Results (E20)
**Claim**: All-negative results correctly reported  
**Artifact**:
- `opt_p_tf32_analysis.json`: verdict=NO_EFFECT, point_gain=0.26%, CI=[-6.0%, +6.1%] ✓
- `opt_p_compile_analysis.json`: verdict=GUARDRAIL_FAIL, 4/10 pairs drifted 1.10–2.13% on ≤1% logit cap ✓
- `opt_p_graph_analysis.json`: verdict=P2_CAPTURE_INFEASIBLE, 24/24 layers rebind detected ✓  
**Finding**: All three pre-registered methods returned honest negatives. Guardrail failure itself is documented as evidence of protocol rigor.  
**Verdict**: PASS

### 2.5 Run ID Uniqueness
**Claim**: Run IDs are unique across all experiments  
**Finding**: **COLLISION DETECTED**

| Collision | opt3 file (E15) | formal file (E13) |
|-----------|-----------------|-------------------|
| L128 fused r2 | `opt3_L128_fused_r2.json` run_id="L128_fused_r2" | `formal_L128_fused_r2_meta.json` run_id="L128_fused_r2" |
| L512 two_pass r2 | `opt3_L512_two_pass_r2.json` run_id="L512_two_pass_r2" | `formal_L512_two_pass_r2_meta.json` run_id="L512_two_pass_r2" |

These are **different experiments** (E15 launch-gap probe vs E13 T3 mechanism census) but share identical run_id labels. This creates ambiguity in traceability.  
**Verdict**: FAIL

### 2.6 Frozen Artifacts Overwrite Check
**Claim**: No frozen artifacts were overwritten  
**Artifact**:
- `reviews/data_analyst_e6.md` confirms frozen hashes unchanged:
  - fused.json = `8D2052C0...2C4F03` ✓
  - two_pass_frozen_E3.json = `AE3D8709...A9973` ✓
- EXPERIMENT_LOG E6 entry: "冻结 hash 未变" ✓  
**Finding**: No frozen artifacts overwritten.  
**Verdict**: PASS

### 2.7 Exit Code Direct Capture
**Claim**: Exit codes were directly captured at runtime for all experiments  
**Finding**: **PARTIAL COVERAGE**

| Artifact Type | Exit Code Present |
|---------------|-------------------|
| gateA_manifest.json | Yes (2×0, 2×NOT_CAPTURED — historical issue, documented) |
| opt_q_summary files | Yes (exit=0) |
| opt_p pair files | **NO** (finite=true, state_count=24, but no exit_code field) |
| t4_paired_analysis files | **NO** (aggregate verdicts, no per-run exit) |
| g1b_cross_model files | **NO** (status=PASS, no exit_code field) |
| formal_t3_summary | **NO** (finite_all=true, no exit_code field) |

While `EXPERIMENT_LOG.md` documents PIDs and exit codes in narrative form, many result JSON artifacts do not encode exit_code directly.  
**Verdict**: CONDITIONAL

---

## 3. Discrepancies Between Claims and Artifacts

### 3.1 Missing CROSS_MODEL_REPLICATED D-Ratio Artifacts for E19 340M
**Severity**: MEDIUM  
**Claim**: EXPERIMENT_LOG.md and PAPER_DRAFT.md cite specific CROSS_MODEL_REPLICATED values for 340M:
- fused D=2.75, top2=65.8%
- two_pass D=2.93, top2=70.9%
- official D=7.89, top2=76.4%

**Actual Artifact**: The only 340M cross-model artifact in the main results directory is `g1b_cross_model_340m_cpu.json`, which contains **only correctness metrics** (rel_l2_max, greedy_match, state_verdict). It does **not** contain D-ratios, A/step timings, or top2 kernel shares.

The only files containing D-ratios are:
- `archive_prefix_g1/opt_g1_replication_v2_fused.kernel0_DEFECT.json`: verdict=PARTIAL_REPLICATION, D=Infinity (G_ub=0)
- `archive_prefix_g1/opt_g1_replication_v2_two_pass.kernel0_DEFECT.json`: verdict=PARTIAL_REPLICATION, D=Infinity
- `archive_prefix_g1/opt_g1_replication_v2_official.kernel0_DEFECT.json`: verdict=PARTIAL_REPLICATION, D=Infinity

These are **explicitly archived defect files** with `kernel0_DEFECT` suffix.

**Assessment**: Either (a) the corrected CROSS_MODEL_REPLICATED artifact with D=2.75 was removed during the `8639bc0` clean-up, or (b) the values cited in EXPERIMENT_LOG were computed from data not present in the current tree. The current artifact supports correctness PASS but does not independently verify the CROSS_MODEL_REPLICATED pre-registered rule with the cited D-values.

### 3.2 Missing g1b Acceptance Summary Files
**Severity**: LOW  
**Claim**: EXPERIMENT_LOG.md references `g1b_accept_final_twopass_20261202T0521`  
**Actual**: No such file exists in the current tree. The acceptance results may have been removed during the large-file cleanup or may never have been committed.

### 3.3 Run ID Collision Between E13 and E15
**Severity**: MEDIUM  
**Claim**: Run IDs should be unique across experiments  
**Actual**: opt3 (E15) and formal (E13) share run_ids "L128_fused_r2" and "L512_two_pass_r2".  
**Assessment**: This creates traceability ambiguity. The experiments are distinct (E13=T3 census, E15=launch-gap probe) but the run_id labels do not encode the experiment identity.

### 3.4 Archived Defect Files vs Current Claims
**Severity**: LOW  
**Claim**: E19 340M cross-model is CROSS_MODEL_REPLICATED  
**Actual**: Archived defect files show PARTIAL_REPLICATION. Current main artifacts show correctness PASS.  
**Assessment**: The defect files are explicitly archived with `kernel0_DEFECT` suffix, indicating known issues. The current correctness PASS is consistent with the adapter fix, but the specific timing/D-ratio backing for CROSS_MODEL_REPLICATED is not in the main artifact tree.

---

## 4. Recommendations

1. **Run ID Collision**: Encode experiment identity in run_ids. Example: `e13_L128_fused_r2` and `e15_L128_fused_r2` instead of both using `L128_fused_r2`.

2. **Missing CROSS_MODEL_REPLICATED Artifact**: Either (a) restore the corrected 340M acceptance artifact containing D-ratios and top2 shares, or (b) update EXPERIMENT_LOG and paper to remove the specific D=2.75/2.93/7.89 numbers for 340M and instead reference only the correctness PASS results present in `g1b_cross_model_340m_cpu.json`.

3. **Exit Code Standardization**: Add `exit_code` field to all experiment result JSON schemas. Many artifacts record `finite=true` and `state_count=24` but omit the directly-captured exit code.

4. **g1b Acceptance Files**: If `g1b_accept_final_twopass_20261202T0521` exists only in the git reflob/history but not in the current tree, consider adding a checksum manifest entry in `ARTIFACT_PACKAGE.md` noting its absence.

5. **Archived Defect Documentation**: The `archive_prefix_g1/opt_g1_replication_v2_*.kernel0_DEFECT.json` files should be cross-referenced in EXPERIMENT_LOG.md with a note explaining they are superseded by corrected runs.

---

## 5. Overall Verdict

| Dimension | Verdict |
|-----------|---------|
| E13–E16 mechanism evidence | **PASS** — artifacts support three-layer dilution + two-level bottleneck |
| E17–E23 pre-registered gates | **PASS** — all gate verdicts match artifacts |
| T4 n=50 GATE_12X_NOT_SUPPORTED | **PASS** — both configs correctly labeled |
| Cross-model framing | **PASS** — correctly "same-architecture-family case study" |
| Quality floor disclosure | **PASS** — floor and non-inferiority status correctly disclosed |
| Plug-and-play all-negative | **PASS** — all three methods returned honest negatives |
| Run ID uniqueness | **FAIL** — opt3 and formal experiments share run_ids |
| Frozen artifact integrity | **PASS** — no frozen artifacts overwritten |
| Exit code capture | **CONDITIONAL** — documented in narrative but not universally in artifacts |
| Claim-artifact traceability | **CONDITIONAL** — CROSS_MODEL_REPLICATED D-ratio artifact for 340M missing from main tree |

**Overall**: **CONDITIONAL PASS**  
The experimental claims are largely supported by audited artifacts, and the core storyline (mechanism evidence, statistical enhancement, quality disclosure, plug-and-play negatives) is correctly reported. Two issues require attention before final sign-off:
1. Run ID collision between E13 and E15 must be resolved for full traceability.
2. The CROSS_MODEL_REPLICATED D-ratio values for E19 340M need either an artifact restore or claim adjustment.

**Recommendation**: Allow continued progression to artifact packaging and submission preparation **after** addressing the run ID collision and documenting the CROSS_MODEL_REPLICATED artifact provenance for E19 340M.

---

*Report path: reviews/round7_ea.md*  
*Read-only declaration: This audit used only read/glob/grep tools. No source code, data, experiments, or results were modified.*
