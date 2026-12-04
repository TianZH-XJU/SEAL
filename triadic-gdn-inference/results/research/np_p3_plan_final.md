# NP Next-Step Plan — P3 Launch-Overhead Intervention

**Date**: 2026-12-05  
**Planner**: NP (Next-Step Planner)  
**Input**: P2 Full Experiment v3 — 3/3 seeds PASS, all gates met, EA PASS, DA APPROVED  
**Status**: FINAL — ready for P3 authorization

---

## 1. Executive Summary

P2 has demonstrated that CUDA Graph capture is **feasible and correct** for triadic GDN decode with the P1 static-state redesign. All pre-registered gates pass with exact numerical agreement across 3 independent seeds. The capture-safe monkey-patches address vendored model capture-unsafe patterns without modifying third_party/ code.

**P2 Conclusions**:
- ✅ CUDA Graph capture is legal and stable for E4 model
- ✅ Logit correctness preserved (rel-L2 = 0.0)
- ✅ State continuity maintained (finite, shape-equal across 200 steps)
- ✅ Conv-history integrity verified (no cross-step corruption)

**P3 Objective**: Measure whether graph replay actually reduces launch overhead and TPOT compared to eager decode, using paired timing measurements with proper RM monitoring and statistical analysis.

---

## 2. P2 Artifacts (Frozen)

| Artifact | Path | SHA256 |
|----------|------|--------|
| P2 Full Experiment v3 | `results/phase_ii/p2_full/p2_full_20261204_205406.json` | `a26d8e1829778def6aa9cc46ba9674fb9a85750b5bb0487acce6178d7f4921e6` |
| RM Log v3 | `results/phase_ii/p2_full/p2_full_20261204_205406_rm.json` | — |
| Smoke Test | `results/end_to_end/p2_graph_smoke.json` | — |
| CA Audit | `results/audit/ca_p2_smoke.md` | — |
| EA Audit v3 | `results/audit/ea_p2_full_v3.md` | — |
| DA Approval v3 | `results/audit/da_p2_full_experiment_v3.md` | — |

---

## 3. P3 Experimental Design

### 3.1 Hypothesis
H₁: CUDA Graph replay reduces per-token TPOT compared to eager decode for single-token decode steps in triadic GDN.

H₀: CUDA Graph replay does not reduce TPOT (speedup ≤ 1.0×).

### 3.2 Independent Variable
- **Condition A (Graph)**: Decode step executed via captured CUDA Graph replay
- **Condition B (Eager)**: Decode step executed via standard eager forward

### 3.3 Dependent Variables
1. **Primary**: Per-step TPOT (time per output token) in milliseconds
2. **Secondary**: CPU wall-clock time (host dispatch overhead)
3. **Guardrail**: Logit correctness (rel-L2 ≤ 1e-3 vs eager baseline)

### 3.4 Controls
- Same checkpoint: `checkpoints/original/model.safetensors`
- Same model instance (reloaded per seed to reset CUDA context)
- Same prefill length (128 tokens)
- Same capture-safe patches (scoped, restored after capture)
- Same device: CUDA on RTX 3050 Ti

---

## 4. P3 Pre-registered Gates

| Gate | Pass Criterion | Abort Criterion |
|------|----------------|-----------------|
| Exit code | 0 | Non-zero exit |
| Logit correctness | rel-L2 ≤ 1e-3 vs eager | Drift > 1e-3 |
| State continuity | Finite + shape-equal | Non-finite or shape mismatch |
| Replay stability | ≥ 200 steps | Capture infeasible |
| TPOT gain | Bootstrap CI lower bound > 1.05× | CI upper bound < 1.0× |
| CPU wall | Significant decrease vs eager | No decrease |
| Sample independence | New seeds, new token sequences | Sample reuse from P2 |

**Stop condition**: If CI upper bound < 1.0×, record as formal no-effect demonstration, close Direction A, escalate to Direction B.

---

## 5. Statistical Protocol

### Sample Size
- **Minimum**: n = 50 independent seeds
- **Maximum**: n = 100 (one pre-registered expansion allowed if CI spans 1.0)
- **Current**: n = 3 (pilot only; P3 requires full n≥50)

### Analysis Method
1. **Paired comparison**: Each seed runs both Graph and Eager conditions in AB/BA random order
2. **Log-transform**: `log(speedup)` where speedup = eager_TPOT / graph_TPOT
3. **Bootstrap CI**: 10,000 resamples, 95% CI
4. **Geometric mean**: Primary effect size metric
5. **Outlier handling**: Blocks with speedup outside [0.5, 2.0] flagged but not discarded; sensitivity analysis reported

### Pre-registered Threshold
- **Option 1**: Bootstrap CI lower bound > 1.05× (moderate effect, conservative for SM86)

---

## 6. P3 Implementation Plan

### Step 0: Research/Re-baseline
1. Review PyTorch CUDA event timing best practices
2. Review NVIDIA dl-cuda-graph-doc for TPOT measurement guidance
3. Review FlashRT timing patterns

### Step 1: Implement
1. Add CUDA event timing to graph replay path:
   - `start = torch.cuda.Event(enable_timing=True)`
   - `end = torch.cuda.Event(enable_timing=True)`
   - `start.record(); g.replay(); end.record(); torch.cuda.synchronize();`
   - `elapsed = start.elapsed_time(end)` (ms)
2. Add matching eager timing for paired comparison
3. Add CPU wall timing (`time.perf_counter()`)
4. Ensure proper synchronization between measurements

### Step 2: Smoke
1. CPU test: verify timing API calls work
2. GPU smoke: 3 seeds, verify timing stability
3. Check for timer granularity issues on Windows

### Step 3: CA Audit
1. CA reviews timing instrumentation
2. CA verifies no capture-unsafe patterns introduced
3. CA checks that timing doesn't alter capture behavior

### Step 4: Full Experiment
1. Run n≥50 seeds with AB/BA randomization
2. RM monitoring active throughout
3. Save raw timing data per seed per condition
4. Compute bootstrap CI and geometric mean

### Step 5: EA Audit
1. Verify raw timing JSON
2. Check paired structure
3. Compute effect sizes and CI
4. Report p50/p95, outliers, sensitivity analysis

### Step 6: DA Audit
1. Verify P3 stays within authorized scope
2. Check paper claims match evidence
3. Verify no red-line violations

### Step 7: NP Plan (next round)
1. If P3 meets threshold: proceed to P4/P5 or paper writing
2. If P3 fails: close Direction A, escalate to B/C

---

## 7. Contingency Branches

| P3 Outcome | Action |
|------------|--------|
| CI lower bound > 1.05× | Record Phase II win, proceed to P4/P5 |
| CI upper bound < 1.0× | Formal no-effect, close Direction A, escalate to B/C |
| CI spans 1.0 | One pre-registered sample expansion (n=50→100) |
| OOM or device reset | Abort P3, preserve evidence, diagnose before retry |

---

## 8. Dependencies

| Dependency | Owner | Status |
|------------|-------|--------|
| P2 CA approval | CA | ✅ PASS |
| P2 EA approval | EA | ✅ PASS |
| P2 DA approval | DA | ✅ APPROVED |
| P3 authorization packet | Main | ⏳ REQUIRED |
| P3 RM monitoring | RM | ⏳ PENDING authorization |

---

## 9. Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Windows timer granularity | Medium | Medium | Use CUDA events for GPU timing |
| RM overhead affects TPOT | Low | Low | RM in separate process, minimal overhead |
| State alignment bug in timing | Low | High | EA verifies paired structure |
| Graph replay overhead > eager | Medium | Low | Pre-registered stop condition handles this |

---

## 10. Approval

| Role | Status | Signature |
|------|--------|-----------|
| CA | ✅ PASS | ses_dbd33352effe1Eqi0ALbbeHTEo |
| EA | ✅ PASS | ses_dbd2b454fffepqCHJkDvWa3nGY |
| DA | ✅ APPROVED | da_p2_full_experiment_v3.md |
| NP | 📝 FINAL | This document |

**Next action**: Main to create P3 authorization packet and proceed to Step 0 (Research/Re-baseline).
