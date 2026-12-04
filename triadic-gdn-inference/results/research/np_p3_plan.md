# NP Next-Step Plan — P2 CUDA Graph Capture Full Experiment

**Date**: 2026-12-05  
**Planner**: NP (Next-Step Planner)  
**Input**: P2 Full Experiment results (3/3 seeds PASS)  
**Status**: DRAFT — pending DA approval

---

## 1. Executive Summary

P2 CUDA Graph capture feasibility is **demonstrated** for the E4 model with P1 static-state redesign. All pre-registered gates pass across 3 independent seeds. The capture-safe monkey-patches address vendored model capture-unsafe patterns without modifying third_party/ code.

**Recommendation**: 
- **Direction A (Graph/static-state) is FEASIBLE** at the proof-of-concept level
- Proceed to P3 (Launch-Overhead Intervention) to measure actual TPOT benefit
- Do NOT claim system-level speedup until P3/P5 gates are met

---

## 2. P2 Results Summary

| Seed | logit_rel_l2 | state_finite | replay_steps | exit_code | verdict |
|------|--------------|--------------|--------------|-----------|---------|
| 20261202 | 0.0 | true | 200 | 0 | PASS |
| 20261203 | 0.0 | true | 200 | 0 | PASS |
| 20261204 | 0.0 | true | 200 | 0 | PASS |

**Aggregate**: 3/3 PASS, all_capture=true, exit_code=0

### Artifacts
- `results/phase_ii/p2_full/p2_full_20261204_204629.json` — SHA256: `7c52064ed1bf9a336ff10175756cb2866eefe7f7be3af788436dc4c14cb8a082`
- `results/end_to_end/p2_graph_smoke.json` — smoke test PASS
- `results/end_to_end/p2_graph_smoke.log` — full run log

---

## 3. Evidence Assessment

### What P2 Proves
1. ✅ CUDA Graph capture is **legal** for triadic GDN decode with static-state arena
2. ✅ Logit correctness is **preserved** (rel-L2 = 0.0, exact match)
3. ✅ State continuity is **maintained** (finite, shape-equal across 200 steps)
4. ✅ Replay is **stable** (200 steps without corruption)

### What P2 Does NOT Prove
1. ❌ TPOT improvement over eager decode (not measured)
2. ❌ Host dispatch overhead reduction (not measured)
3. ❌ Generalization beyond E4 model (single model tested)
4. ❌ Quality regression (no LAMBADA/RULER eval in P2)
5. ❌ Memory savings (no memory profiling in P2)

### Evidence Gaps
- **TPOT measurement**: Required for P3 gates
- **Quality floor**: Required before any performance claim
- **Cross-model replication**: 1.3B NOT_REPLICATED per contingency plan; Kestrel CROSS_MODEL_REPLICATED

---

## 4. Next Steps (P3 Launch-Overhead Intervention)

### Step 0: Research/Re-baseline
1. Download and review PyTorch CUDAGraph trees documentation
2. Review NVIDIA dl-cuda-graph-doc for best practices
3. Review FlashRT graph_runner.py for mempool management patterns
4. Review cuDNN frontend pygraph for pointer rebinding patterns

### Step 1: Implement
1. Add TPOT measurement to P2 capture path (graph replay timing)
2. Add eager baseline timing for paired comparison
3. Add CPU wall-clock measurement (host dispatch)
4. Ensure all measurements are in `no_grad()` and properly synchronized

### Step 2: Smoke
1. CPU test: verify timing functions work
2. GPU smoke: 3 seeds, verify TPOT numbers are stable
3. Check for timer granularity issues on Windows

### Step 3: CA Audit
1. CA reviews timing instrumentation
2. CA verifies no capture-unsafe patterns introduced
3. CA checks that timing doesn't alter capture behavior

### Step 4: Full Experiment
1. **Sample size**: n≥50 independent paired blocks per contingency plan §3
2. **Seeds**: 50 independent seeds (or 50 paired blocks with AB/BA order)
3. **RM monitoring**: PID, GPU, VRAM, temperature, exit code
4. **Statistical protocol**: Paired `log(speedup)` analysis, geometric mean, bootstrap 95% CI (10,000 resamples)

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
2. If P3 fails threshold: record as local gain, proceed to B (fusion) or C (GEMV)
3. If CI spans 1.0: at most one pre-registered sample expansion

---

## 5. Pre-registered Thresholds (P3)

Per PHASE_II_EXECUTION_CONTINGENCY_PLAN.md §10:

| Option | Threshold | Selected? |
|--------|-----------|-----------|
| Option 1 | Bootstrap CI lower bound > 1.05× | **YES** (recommended for SM86) |
| Option 2 | Bootstrap CI upper bound < 1.0× | No |
| Option 3 | CI excludes 1.0, upper bound < 1.2× | No |

**Rationale**: Option 1 is conservative and appropriate for RTX 3050 Ti SM86 constraints.

---

## 6. Contingency Branches

### If P3 Succeeds (CI lower bound > 1.05×)
- Record as Phase II win
- Proceed to P4 (fusion) OR P5 (system validation) based on CA/EA recommendation
- Update paper claims with TPOT numbers

### If P3 Fails (CI upper bound < 1.0×)
- Record as formal no-effect demonstration
- Close Direction A
- Escalate to Direction B (fusion) or C (GEMV) with new authorization

### If P3 Uncertain (CI spans 1.0)
- At most one pre-registered sample expansion (n=50 → n=100)
- If still uncertain: record as statistical uncertainty, close Direction A

---

## 7. Dependencies

| Dependency | Owner | Status |
|------------|-------|--------|
| CA approval of P2 smoke | CA | ✅ PASS |
| EA audit of P2 full | EA | 🔄 IN PROGRESS |
| DA approval of P2 | DA | ⏳ PENDING EA |
| P3 authorization packet | Main | ⏳ PENDING DA |
| RM monitoring for P3 | RM | ⏳ PENDING P3 authorization |

---

## 8. Risk Assessment

| Risk | Mitigation |
|------|------------|
| P3 measurement noise on Windows timers | Use CUDA events for GPU timing, `time.perf_counter()` for CPU |
| Sample size insufficient for CI | Pre-register n≥50, expand to 100 max if needed |
| State alignment bug in timing | EA will verify paired structure |
| RM overhead affects timing | RM runs in separate process, minimal overhead |

---

## 9. Approval

| Role | Status | Signature |
|------|--------|-----------|
| CA | ✅ PASS | ses_dbd33352effe1Eqi0ALbbeHTEo |
| EA | 🔄 IN PROGRESS | ses_dbd305153ffeyYSxjgWxfBgrjQ |
| DA | ⏳ PENDING | — |
| NP | 📝 DRAFT | This document |

**Next action**: Await EA completion, then DA approval, then P3 authorization.
