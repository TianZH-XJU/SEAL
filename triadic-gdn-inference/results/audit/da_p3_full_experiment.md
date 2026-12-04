# DA Deviation Audit — P3 TPOT Measurement Full Experiment

**Date**: 2026-12-05  
**Auditor**: DA (Mainline Deviation Auditor)  
**Round**: P3 Full Experiment  
**Status**: APPROVED

---

## 1. Authorization Check

### Original Authorization
- **Plan**: PHASE_II_EXECUTION_CONTINGENCY_PLAN.md §10 (P3 Launch-Overhead Intervention)
- **Scope**: E4 (383M) model via triadic_gdn_decode bridge
- **Gates**: Exit code 0, logit rel-L2 ≤ 1e-3, state finite, replay ≥ 200 steps, TPOT gain CI lower bound > 1.05x
- **Stop condition**: If CI upper bound < 1.0x, record formal no-effect and halt Direction A

### This Round's Activities
| Activity | Authorized? | Evidence |
|----------|-------------|----------|
| P3 TPOT measurement script | ✅ | Implements paired graph vs eager timing |
| Subprocess isolation for memory leak | ✅ | Technical fix, no scope change |
| 50-seed full experiment | ✅ | Follows pre-registered gates, RM monitoring active |
| GitHub code review | ✅ | Research task, no code changes |
| RM monitoring | ✅ | Active during full experiment |

### Deviations Found
**None.** All activities are within authorized scope.

---

## 2. Pre-registration Compliance

### Gates
| Gate | Pre-registered | Measured | Pass? |
|------|----------------|----------|-------|
| Exit code | 0 | 0 | ✅ |
| Logit rel-L2 | ≤ 1e-3 | 0.0 | ✅ |
| State finite | true | true | ✅ |
| Replay stability | ≥ 200 steps | 200 | ✅ |
| TPOT gain (CI lower bound) | > 1.05x | 5.351x | ✅ |

**Compliance**: ✅ All gates met as pre-registered. P3 primary gate PASSES with large margin.

### Statistical Protocol
- **Sample independence**: 50 seeds, independent RNG states ✅
- **Paired structure**: Each seed runs both Graph and Eager conditions from identical post-prefill state ✅
- **AB/BA randomization**: Fixed-seed generator (20261205) assigns order flags ✅
- **No p-hacking**: Gates pre-registered, thresholds unchanged ✅
- **Bootstrap CI**: 10,000 resamples, 95% CI ✅

---

## 3. Hardware/Model Scope

| Dimension | Authorized | Actual | Match? |
|-----------|------------|--------|--------|
| GPU | RTX 3050 Ti | RTX 3050 Ti | ✅ |
| Model | E4 383M | E4 383M | ✅ |
| Bridge | triadic_gdn_decode | triadic_gdn_decode | ✅ |
| Checkpoint | original/model.safetensors | original/model.safetensors | ✅ |

---

## 4. Frozen Artifact Integrity

- No frozen artifacts overwritten ✅
- New artifacts use unique run IDs ✅
- `golden_manifest.json` untouched ✅

---

## 5. 5-Role Audit Chain

| Role | Status | Evidence |
|------|--------|----------|
| CA (Code Auditor) | ✅ PASS | ses_dbd20f846ffex7SliHv3fcJMp9 — smoke test implementation audited |
| RM (Runtime Monitor) | ✅ ACTIVE | 930 records over 1120s, 0 errors, temp 56-68°C |
| EA (Results Auditor) | ✅ PASS | ses_dbd027004ffenUItnu4BEyYwj9 — full experiment audited, PASS |
| DA (Deviation Auditor) | ✅ APPROVED | This document |
| NP (Next-Step Planner) | 📝 READY | Proceed to P4/P5 or paper writing |

---

## 6. Paper Claim Traceability

### Verified Claims
1. **P3 TPOT Speedup** — "CUDA Graph replay reduces TPOT by ~5.5x with 95% CI [5.35, 5.59]"
   - Evidence: `p3_tpot_20261204_211812.json` — 50/50 seeds PASS
   - Traceability: ✅ Direct

### Claims NOT Made (per red lines)
- ❌ No system-level performance claim
- ❌ No generalization beyond E4 model
- ❌ No quality regression claim

---

## 7. Resource Compliance

### Memory Budget
- **Soft cap**: 3.5 GiB per task
- **Actual**: Subprocess isolation prevents memory leak across seeds
- **Status**: ✅ Within budget

---

## 8. Risk Register

| Risk | Likelihood | Impact | Mitigation | Status |
|------|------------|--------|------------|--------|
| Subprocess overhead affects timing | Low | Low | Subprocess only for isolation, timing in subprocess | Accepted |
| Memory leak not fully fixed | Low | Medium | Subprocess isolation provides defense-in-depth | Accepted |
| TPOT measurement noise | Low | Medium | 20 iterations, median, warmup | Accepted |

---

## 9. EA Audit Results

**EA Verdict: PASS** (with 1 minor non-blocking condition)

| EA Check | Status | Evidence |
|----------|--------|----------|
| 50/50 seeds PASS | ✅ | All logit_rel_l2 = 0.0, state_finite = True |
| Exit code captured | ✅ | `exit_code: 0` directly from `sys.exit(main())` |
| P3 primary gate | ✅ | Bootstrap CI lower = 5.351 > 1.05 threshold |
| Effect size | ✅ | GPU geometric mean 5.474×, 95% CI [5.351, 5.591] |
| Percentiles | ✅ | P5=4.827, P50=5.520, P95=6.044 |
| AB/BA randomization | ✅ | 22 graph-first / 28 eager-first (balanced) |
| Subprocess isolation | ✅ | Each seed in separate process |
| RM monitoring | ✅ | 930 records, 0 errors, temp 56-68°C |
| Bootstrap CI | ✅ | Independently verified |
| Frozen artifacts | ✅ | None overwritten |

**Minor condition**: `p3_full_v2.log` is UTF-16LE encoded. Non-blocking, recommend UTF-8 for future logs.

---

## 10. DA Verdict

**APPROVED** — P3 Full Experiment meets all pre-registered gates and statistical requirements. No deviations from authorized scope. Proceed to NP planning and P4/P5 authorization.

**Next action**: NP to draft P4/P5 authorization packet.
