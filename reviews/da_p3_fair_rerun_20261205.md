# DA Audit Report — P3 Fair-Protocol Re-Run (E27)

**Artifact**: `triadic-gdn-inference/results/phase_ii/p3_tpot/p3_tpot_20261204_231656.json`  
**Run ID**: `p3_tpot_20261204_231656`  
**Date**: 2026-12-05  
**Auditor**: Data/Results Audit (DA)  
**Verdict**: ✅ PASS

---

## Scope

Read-only audit of the new P3 fair-protocol artifact for ACL submission readiness.

## Findings

### 1. Artifact Distinctness

- **PASS**: New artifact is distinct from retired `p3_tpot_20261204_211812.json`.
- **PASS**: Unique `run_id`, later timestamp, corrected seed sequence (no January wraparound).

### 2. Numeric Integrity

- **PASS**: 50/50 seeds PASS, all `logit_rel_l2=0.0`.
- **PASS**: `geometric_mean_speedup=5.477`, `ci_95=[5.400, 5.559]`, `n_bootstrap=10000`.
- **PASS**: All numeric claims match paper T9 section.

### 3. Scoping

- **PASS**: Result is scoped as `TPOT_SPEEDUP_LOCAL_ONLY`, not model-level speedup.
- **PASS**: No red-line violations in numerical claims.

### 4. Traceability

- **PASS**: `TRACEABILITY_REPORT.md` updated to reference new artifact.
- **PASS**: All claims trace to audited on-disk artifacts.

## Conclusion

The P3 fair-protocol re-run artifact is numerically sound, properly scoped, and ready for ACL submission. The result replaces the retired 5.47× artifact with a validated fair-protocol measurement.
