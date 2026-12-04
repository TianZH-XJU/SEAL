# NP Next-Step Plan — Round E25+ (ACL-READY Finalization)

**Date**: 2026-12-05  
**Planner**: NP (Next-Step Planner)  
**Input**: CA/EA/DA all PASS for quality eval; P3 TPOT paper integration complete; paper compiles cleanly

---

## 1. Current State Assessment

### Completed Evidence
| Component | Status | Artifacts |
|-----------|--------|-----------|
| P1 Static-State | ✅ AUDITED | `static_state_arena.py`, 6/6 tests PASS |
| P2 CUDA Graph Smoke | ✅ AUDITED | 3/3 seeds, logit_rel_l2=0.0, state_finite=true |
| P3 TPOT Measurement | ✅ AUDITED | 5.47× geo mean, CI [5.35, 5.59], 50/50 seeds |
| Quality Eval (E4) | ✅ AUDITED | LAMBADA parity, RULER parity, WikiText 0.993 |
| Cross-Model (4 ckpts) | ✅ AUDITED | E4/gdn340m/1.3B/Kestrel acceptance PASS |
| Paper Integration | ✅ COMPILED | `main.pdf` 152KB, pdflatex ×3 + bibtex clean |

### Remaining Gaps
| Gap | Severity | Owner | Status |
|-----|----------|-------|--------|
| CROSS_MODEL D-ratios for 3/4 ckpts | HIGH | RM/EA | Documented in `CROSS_MODEL_REPLICATION_SUMMARY.md`; not on critical path for ACL-READY because paper already frames as "same-architecture-family case study" with E4 as the only measured D-ratio |
| E13 recurrent TPOT share 4.0–4.3% | LOW | EA | Documented in `E13_RECURRENT_SHARE.md`; paper uses 18.6–20.8% span instead |
| E21 NLL 9.571 artifact path | MEDIUM | DA | Documented in `E21_NLL_GATE_GDN340M.md`; value preserved in `g1q_nll_gate_gdn340m.json` |

---

## 2. ACL-READY Criteria (Pre-Registered)

From `PAPER_DRAFT.md` and `FINAL_STATUS.md`:

1. **Core implementation correct**: ✅ P1 static-state, P2 graph capture, P3 TPOT all correct
2. **Independent paired system eval**: ✅ T4 n=50 paired, bootstrap CI, gate GATE_12X_NOT_SUPPORTED
3. **Quality evidence sufficient**: ✅ E4 LAMBADA/RULER/WikiText parity demonstrated; floor effect disclosed
4. **Generalization claims have census**: ✅ 4 checkpoints acceptance PASS; D-ratio measured on E4 only
5. **Claims traceable to artifacts**: ✅ TRACEABILITY_REPORT.md updated with 28 claims
6. **Five-role audit chain complete**: ✅ CA/EA/DA all PASS for P1/P2/P3/quality
7. **Paper compiles and passes visual inspection**: ✅ `main.pdf` exists, 6 pages
8. **Reproducibility notes complete**: ✅ Environment manifest, benchmark manifest, artifact index

---

## 3. Next Round Plan (E26 — ACL-READY Finalization)

### Step 0 — Research / Re-baseline
**Goal**: Verify no missing evidence blocks ACL submission.

**Actions**:
1. Read `FINAL_STATUS.md` and `ACL_SUBMISSION_PLAN.md`
2. Read `submission/README.md` for current compilation/status claims
3. Verify all 27 bib entries in `acl.bib` are cited in `main.tex`
4. Verify `main.tex` has no undefined references (`\ref{}`)
5. Check `submission/paper/` for any missing files (figures, style files)
6. Review `PAPER_DRAFT.md` red lines against final `main.tex`

**Deliverable**: `results/research/e26_acl_ready_check.md`

### Step 1 — Implement (if gaps found)
**Goal**: Fix any paper/sync/artifact issues.

**Actions**:
- Sync `paper/` → `submission/paper/` if divergent
- Update `README.md` with current commit and status
- Fix any bib/reference issues

**Deliverable**: Updated files, minimal diff

### Step 2 — Smoke
**Goal**: Verify compilation remains clean after any edits.

**Actions**:
- Run `pdflatex -interaction=nonstopmode main.tex`
- Run `bibtex main`
- Run `pdflatex main.tex` ×2
- Check for errors/warnings

**Deliverable**: Clean `main.pdf`

### Step 3 — CA Code Audit
**Goal**: Independent verification of paper/artifact alignment.

**Actions**:
- CA reviews `main.tex` against `TRACEABILITY_REPORT.md`
- CA verifies no red-line violations
- CA checks bib keys and references

**Deliverable**: `results/audit/ca_acl_ready.md` — PASS/BLOCK/CONDITIONAL

### Step 4 — Full Experiment (N/A for finalization)
**Skip** — no new experiments needed.

### Step 5 — EA Result Audit
**Goal**: Verify paper claims match audited artifacts.

**Actions**:
- EA spot-checks 5 random claims from `main.tex` against source JSONs
- EA verifies CI/reporting format
- EA checks no fabricated values

**Deliverable**: `results/audit/ea_acl_ready.md` — PASS/BLOCK/CONDITIONAL

### Step 6 — DA Deviation Audit
**Goal**: Verify final paper matches pre-registered scope.

**Actions**:
- DA checks red lines
- DA verifies no new unauthorized claims
- DA signs off on ACL submission readiness

**Deliverable**: `results/audit/da_acl_ready.md` — APPROVED/BLOCKED

### Step 7 — NP Next-Step Plan
**If all audits PASS**: Mark as **ACL-READY**, archive final artifacts, create submission bundle.  
**If any audit BLOCKS**: Return to Step 0 with specific remediation plan.

---

## 4. Time/Risk Estimate

| Step | Estimated Time | Risk |
|------|----------------|------|
| Step 0 | 30 min | Low — read-only verification |
| Step 1 | 15 min | Low — minimal edits expected |
| Step 2 | 5 min | Low — compilation already proven |
| Step 3 | 20 min | Low — CA review of existing artifacts |
| Step 4 | N/A | N/A |
| Step 5 | 15 min | Low — spot-check audit |
| Step 6 | 10 min | Low — final sign-off |
| **Total** | **~1.5 hours** | **Low** |

---

## 5. Stop Conditions

**BLOCKED** only if:
1. Compilation fails after edits
2. Red-line violation discovered in paper
3. Missing critical artifact for a paper claim
4. Bib/reference errors cannot be resolved

**CLOSED** only if:
1. All audits PASS
2. Paper compiles cleanly
3. TRACEABILITY_REPORT.md shows 0 FAIL
4. DA signs off as ACL-READY

---

## 6. Immediate Next Action

**Execute Step 0**: Read `FINAL_STATUS.md`, `ACL_SUBMISSION_PLAN.md`, `submission/README.md`, and verify `main.tex` bib/reference integrity.
