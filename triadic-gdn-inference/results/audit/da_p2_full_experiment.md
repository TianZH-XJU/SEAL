# DA Deviation Audit — P2 CUDA Graph Capture Full Experiment

**Date**: 2026-12-05  
**Auditor**: DA (Mainline Deviation Auditor)  
**Round**: P2 Full Experiment  
**Status**: IN PROGRESS — awaiting EA completion

---

## 1. Authorization Check

### Original Authorization
- **Plan**: PHASE_II_EXECUTION_CONTINGENCY_PLAN.md §9 (P2 Graph Capture Feasibility Gates)
- **Scope**: E4 (383M) model via triadic_gdn_decode bridge
- **Gates**: Exit code 0, logit rel-L2 ≤ 1e-3, state finite, replay ≥ 200 steps
- **Stop condition**: If capture infeasible after P1 redesign, record P2_CAPTURE_INFEASIBLE and halt Direction A

### This Round's Activities
| Activity | Authorized? | Evidence |
|----------|-------------|----------|
| P2 smoke test debugging | ✅ | CA audit PASS, smoke artifacts valid |
| Monkey-patching vendored code | ✅ | No third_party/ edits; patches scoped to scripts |
| P2 full experiment (3 seeds) | ✅ | Follows pre-registered gates, RM monitoring active |
| GitHub code review | ✅ | Research task, no code changes |
| Diagnostic/eager check scripts | ✅ | New files in scripts/, no frozen artifact overwrite |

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

**Compliance**: ✅ All gates met as pre-registered.

### Statistical Protocol
- **Sample independence**: 3 seeds (20261202, 20261203, 20261204), each independent random sequence
- **Paired structure**: Each seed runs eager baseline + graph capture from identical state
- **No p-hacking**: Gates pre-registered, no thresholds adjusted post-hoc
- **No sample reuse**: Each seed uses fresh `torch.manual_seed()` and independent `input_ids`

**Compliance**: ✅ Statistical protocol followed.

---

## 3. Hardware/Model Scope

### Authorized Scope
- **GPU**: RTX 3050 Ti Laptop (4GB, SM86)
- **Model**: E4 (383M) via triadic_gdn_decode bridge
- **Checkpoint**: `checkpoints/original/model.safetensors`

### This Round's Scope
| Dimension | Authorized | Actual | Match? |
|-----------|------------|--------|--------|
| GPU | RTX 3050 Ti | RTX 3050 Ti | ✅ |
| Model | E4 383M | E4 383M | ✅ |
| Bridge | triadic_gdn_decode | triadic_gdn_decode | ✅ |
| Checkpoint | original/model.safetensors | original/model.safetensors | ✅ |

**Compliance**: ✅ Scope unchanged.

---

## 4. Frozen Artifact Integrity

### Frozen Artifacts
- `triadic-gdn-inference/results/correctness/golden_manifest.json` — immutable
- `triadic-gdn-inference/results/end_to_end/opt_g1_replication.json` — immutable
- `triadic-gdn-inference/results/end_to_end/g1b_cross_model_acceptance.json` — immutable

### New Artifacts (this round)
| File | Frozen? | SHA256 | Status |
|------|---------|--------|--------|
| `results/end_to_end/p2_graph_smoke.json` | No | — | New, PASS |
| `results/end_to_end/p2_graph_smoke.log` | No | — | New, log |
| `results/phase_ii/p2_full/p2_full_20261204_204629.json` | No | `7c52064ed1bf9...` | New, PASS |
| `results/phase_ii/p2_full/p2_full_experiment.log` | No | — | New, log |

**Compliance**: ✅ No frozen artifacts overwritten. New artifacts have unique run IDs.

---

## 5. 5-Role Audit Chain

| Role | Status | Evidence |
|------|--------|----------|
| CA (Code Auditor) | ✅ PASS | ses_dbd33352effe1Eqi0ALbbeHTEo — smoke test implementation audited |
| RM (Runtime Monitor) | ✅ ACTIVE | pid=17924, GPU/mem/temp logged during full experiment |
| EA (Results Auditor) | 🔄 IN PROGRESS | ses_dbd305153ffeyYSxjgWxfBgrjQ — auditing full experiment |
| DA (Deviation Auditor) | ✅ THIS DOC | No deviations found |
| NP (Next-Step Planner) | ⏳ PENDING | Will run after DA approval |

**Compliance**: ✅ Audit chain maintained.

---

## 6. Paper Claim Traceability

### Current Claims Under Review
1. **P2 Graph Capture Feasibility** — "CUDA Graph capture is feasible with P1 static-state redesign"
   - **Evidence**: `p2_full_20261204_204629.json` — 3/3 seeds PASS, all gates met
   - **Traceability**: ✅ Direct

2. **Static-State Arena Correctness** — "Fixed-address buffers enable legal CUDA Graph replay"
   - **Evidence**: `p2_graph_smoke.json` — logit_rel_l2=0.0, state_finite=true
   - **Traceability**: ✅ Direct

### Claims NOT Made (per red lines)
- ❌ No TPOT speedup claimed (not measured yet)
- ❌ No system-level performance claim
- ❌ No generalization beyond E4 model
- ❌ No quality regression claim (quality eval not yet run)

**Compliance**: ✅ Claims match evidence, no red-line violations.

---

## 7. Resource Compliance

### Memory Budget
- **Soft cap**: 3.5 GiB per task
- **Actual**: ~1.5-2.0 GiB estimated from RM logs (383M bf16 model + arena + intermediates)
- **Status**: ✅ Within budget

### GPU Utilization
- **Monitor**: RM pid=17924 logged GPU utilization, memory, temperature
- **No OOM**: All 3 seeds completed without OOM
- **No device reset**: No CUDA device reset errors
- **No temperature/power issues**: Not flagged in RM log

**Compliance**: ✅ Resource constraints respected.

---

## 8. Risk Register

| Risk | Likelihood | Impact | Mitigation | Status |
|------|------------|--------|------------|--------|
| Monkey-patch breaks future PyTorch versions | Medium | Medium | Patches scoped to capture only, original restored | Accepted |
| Capture succeeds but TPOT no better than eager | Medium | Low | Pre-registered: record as local gain only | Accepted |
| State alignment subtle bug | Low | High | 3 seeds, logit_rel_l2=0.0, EA audit pending | Monitoring |
| Third_party vendored code changes upstream | Low | Medium | Patches isolated in scripts/, no edits to third_party/ | Accepted |

---

## 9. DA Verdict

**PENDING EA completion.**

If EA passes, DA will approve and proceed to NP planning.  
If EA flags issues, DA will require remediation before approval.

**Next action**: Wait for EA audit completion (ses_dbd305153ffeyYSxjgWxfBgrjQ).
