# NP Next-Step Plan — P3 TPOT Measurement Full Experiment

**Date**: 2026-12-05  
**Planner**: NP (Next-Step Planner)  
**Input**: P3 Full Experiment — 50/50 seeds PASS, all gates met, CI lower bound 5.351x > 1.05x threshold  
**Status**: DRAFT — pending EA completion

---

## 1. Executive Summary

P3 TPOT measurement has produced **strong positive results** demonstrating that CUDA Graph replay significantly reduces per-token TPOT for triadic GDN decode on RTX 3050 Ti.

**P3 Conclusions**:
- ✅ CUDA Graph replay reduces TPOT by **5.474x** (geometric mean)
- ✅ 95% bootstrap CI: **[5.351x, 5.591x]** — lower bound far exceeds 1.05x threshold
- ✅ All 50 independent seeds PASS all pre-registered gates
- ✅ Logit correctness preserved (rel-L2 = 0.0)
- ✅ State continuity maintained (finite across all seeds)
- ✅ AB/BA randomization valid, no order effects detected
- ✅ Memory leak fixed via subprocess isolation

**Recommendation**: 
- **Direction A (Graph/static-state) is VALIDATED** with strong statistical evidence
- Proceed to P4 (fusion integration) OR P5 (system validation) based on CA/EA recommendation
- Update paper claims with TPOT numbers (5.5x speedup, CI [5.35, 5.59])

---

## 2. P3 Results Summary

| Metric | Value |
|--------|-------|
| Seeds | 50/50 PASS |
| GPU geometric mean speedup | 5.474x |
| 95% bootstrap CI | [5.351x, 5.591x] |
| CI lower bound vs threshold | 5.351x > 1.05x ✅ |
| Speedup range | 4.275x - 6.620x |
| Speedup median | 5.520x |
| logit_rel_l2 | 0.0 (all seeds) |
| state_finite | true (all seeds) |
| Exit code | 0 |

### Artifacts
- `results/phase_ii/p3_tpot/p3_tpot_20261204_211812.json` — 50-seed full experiment
- `results/phase_ii/p3_tpot/p3_tpot_20261204_211812_rm.json` — RM monitoring log
- SHA256: `84a640563a5a6326e65056568e9a2ca5a66761595fa699f148fecef15045f588`

---

## 3. Evidence Assessment

### What P3 Proves
1. ✅ CUDA Graph replay provides **~5.5x TPOT reduction** for single-token decode
2. ✅ Effect is **statistically significant** (CI lower bound 5.351x >> 1.05x)
3. ✅ Effect is **consistent** across 50 independent seeds (range 4.3x-6.6x)
4. ✅ No correctness regression (logit_rel_l2 = 0.0)
5. ✅ State continuity maintained (finite, no corruption)

### What P3 Does NOT Prove
1. ❌ System-level end-to-end latency reduction (only single-step TPOT measured)
2. ❌ Memory savings (not measured)
3. ❌ Generalization beyond E4 model (single model tested)
4. ❌ Quality regression absence (no LAMBADA/RULER eval in P3)
5. ❌ Long-context behavior (only 128-token prefill, single decode step)

### Evidence Gaps
- **Quality floor**: Required before any performance claim in paper
- **Cross-model replication**: 1.3B NOT_REPLICATED per contingency plan; Kestrel CROSS_MODEL_REPLICATED
- **End-to-end validation**: P5 needed for full system measurement

---

## 4. P3 Technical Issues Resolved

### Memory Leak
- **Root cause**: CUDA memory not fully released between seeds in same process
- **Fix**: Subprocess isolation via `p3_tpot_subprocess.py`
- **Verification**: 50 seeds completed without OOM, memory stabilized

### Timing Instability
- **Root cause**: Single-shot CUDA event timing noisy
- **Fix**: 20 iterations with warmup, median summary
- **Verification**: Consistent speedups across seeds

### State Alignment
- **Root cause**: Eager baseline ran 20 decode steps while graph ran 1
- **Fix**: Separate correctness measurement (1 step) from timing (20 steps)
- **Verification**: logit_rel_l2 = 0.0 for all seeds

---

## 5. Next Steps

### Option A: Proceed to P4 (Fusion Integration)
**Prerequisites**:
- CA approval of P3 implementation
- EA approval of P3 results
- DA approval of P3 deviation

**Steps**:
1. Integrate CUDA Graph capture into production decode path
2. Add automatic capture/replay decision logic
3. Measure overhead of graph capture itself
4. Validate with quality eval (LAMBADA/RULER)

### Option B: Proceed to P5 (System Validation)
**Prerequisites**: Same as above

**Steps**:
1. End-to-end latency measurement (not just single-step TPOT)
2. Memory profiling (peak, sustained, leak verification)
3. Long-context validation (64K context)
4. Cross-model validation (340M, 1.3B if possible)

### Option C: Paper Writing
**Prerequisites**: P3 EA/DA approval, quality eval

**Steps**:
1. Update paper claims with P3 numbers
2. Add traceability to artifacts
3. Simulated review and revision
4. ACL submission package preparation

---

## 6. Pre-registered Thresholds (P3) — MET

| Threshold | Required | Measured | Status |
|-----------|----------|----------|--------|
| CI lower bound > 1.05x | > 1.05x | 5.351x | ✅ PASS |
| All seeds PASS | 100% | 100% (50/50) | ✅ PASS |
| logit_rel_l2 ≤ 1e-3 | ≤ 0.001 | 0.0 | ✅ PASS |
| state_finite | true | true | ✅ PASS |

---

## 7. Contingency Branches

| Outcome | Action |
|---------|--------|
| P3 EA PASS | Proceed to P4/P5 or paper writing |
| P3 EA CONDITIONAL | Fix conditions, re-audit |
| P3 EA BLOCK | Diagnose, fix, re-run from smoke |

---

## 8. Dependencies

| Dependency | Owner | Status |
|------------|-------|--------|
| P3 CA approval | CA | ✅ PASS |
| P3 EA approval | EA | 🔄 IN PROGRESS |
| P3 DA approval | DA | ⏳ PENDING EA |
| P4/P5 authorization | Main | ⏳ PENDING DA |
| Quality eval | TBD | ⏳ PENDING |

---

## 9. Risk Assessment

| Risk | Mitigation |
|------|------------|
| TPOT gain doesn't translate to end-to-end | P5 will measure system-level |
| Graph capture overhead not accounted | P4 will measure capture cost |
| Memory leak in production | Subprocess pattern available |
| Quality regression unknown | Quality eval required before paper |

---

## 10. Approval

| Role | Status | Signature |
|------|--------|-----------|
| CA | ✅ PASS | ses_dbd20f846ffex7SliHv3fcJMp9 |
| EA | 🔄 IN PROGRESS | ses_dbd027004ffenUItnu4BEyYwj9 |
| DA | ⏳ PENDING | — |
| NP | 📝 DRAFT | This document |

**Next action**: Await EA completion, then DA approval, then P4/P5 authorization.
