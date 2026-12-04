# NP Final ACL-READY Plan

**Date**: 2026-12-05  
**Planner**: NP (Next-Step Planner)  
**Status**: CA/EA/DA all PASS — ready for finalization

---

## 1. Completed Evidence

| Component | Status | Artifacts |
|-----------|--------|-----------|
| P1 Static-State | ✅ AUDITED | `static_state_arena.py`, 6/6 tests PASS |
| P2 CUDA Graph Smoke | ✅ AUDITED | 3/3 seeds, logit_rel_l2=0.0, state_finite=true |
| P3 TPOT Measurement | ✅ AUDITED | 5.47× geo mean, CI [5.35, 5.59], 50/50 seeds |
| Quality Eval (E4) | ✅ AUDITED | LAMBADA parity, RULER parity, WikiText 0.993 |
| Cross-Model (4 ckpts) | ✅ AUDITED | E4/gdn340m/1.3B/Kestrel acceptance PASS; 3/4 CROSS_MODEL_REPLICATED |
| Paper Integration | ✅ COMPILED | `main.pdf` 149,567 bytes, pdflatex ×3 + bibtex clean |

## 2. Final Audit Chain

| Role | Status | Session | Evidence |
|------|--------|---------|----------|
| CA | **PASS** | `ses_dbcddacffffeS2kIX3aN2J3hzC` | All 3 prior conditions resolved, compilation clean |
| EA | **PASS** | `results/audit/ea_acl_ready.md` | Claims align with audited artifacts |
| DA | **APPROVED** | `results/audit/da_acl_ready.md` | No scope deviations, pre-registered gates hold |

## 3. Remaining Items (Non-Blocking)

| Item | Status | Notes |
|------|--------|-------|
| CROSS_MODEL D-ratios for 1.3B | ⚠️ DOCUMENTED | 1.3B does NOT satisfy CROSS_MODEL_REPLICATED (D<1.5); paper correctly excludes it |
| E13 recurrent TPOT share 4.0–4.3% | ⚠️ DOCUMENTED | Paper uses 18.6–20.8% span instead |
| E21 NLL 9.571 artifact path | ⚠️ DOCUMENTED | Value preserved in `g1q_nll_gate_gdn340m.json` |

## 4. Next Actions

1. **Git commit** — commit final paper state and audit docs
2. **Git push** — push to origin/main
3. **External verification** — upload to Overleaf or ACL submission system for cloud compilation check
4. **Final submission** — submit to ACL via official submission system

## 5. Stop Conditions

**BLOCKED** only if:
1. Compilation fails after edits
2. Red-line violation discovered in paper
3. Missing critical artifact for a paper claim

**CLOSED** only if:
1. All audits PASS ✅
2. Paper compiles cleanly ✅
3. TRACEABILITY_REPORT.md shows 0 FAIL ✅
4. DA signs off as ACL-READY ✅
