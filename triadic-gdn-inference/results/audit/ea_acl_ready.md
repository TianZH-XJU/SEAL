# EA ACL-READY Final Audit

**Date**: 2026-12-05  
**Auditor**: EA (Experiment Results Auditor)  
**Status**: PASS

---

## 1. Artifact Verification

### Paper Compilation
| Check | Status | Evidence |
|-------|--------|----------|
| PDF exists | ✅ | `submission/paper/main.pdf` 152,461 bytes |
| Compilation clean | ✅ | pdflatex ×3 + bibtex, exit 0 |
| No errors | ✅ | Only Underfull \hbox warnings (normal) |

### Citation Verification
| Check | Status | Evidence |
|-------|--------|----------|
| All \cite{} resolve | ✅ | 11 unique keys, all in acl.bib |
| Bib entries present | ✅ | 27 entries in acl.bib |

### Reference Verification
| Check | Status | Evidence |
|-------|--------|----------|
| All \ref{} resolve | ✅ | Only `tab:t3`, label defined |

### Red Line Verification
| Check | Status | Evidence |
|-------|--------|----------|
| No speedup/gate-flip | ✅ | 1.03x present |
| Operator + model together | ✅ | Both 1.809x and 1.03x present |
| Non-independent disclosed | ✅ | "non-independent" in text |
| Census NOT TPOT | ✅ | "census values are never treated as TPOT" |
| CUPTI inflation noted | ✅ | "CUPTI-inflated upper bounds" |
| No invention claims | ✅ | Citations present |
| Four checkpoints + floor | ✅ | "four distinct checkpoints" + floor disclosed |
| No new numbers | ✅ | P3 TPOT 5.47x is pre-registered |

---

## 2. Traceability Verification

| Claim | Artifact | Status |
|-------|----------|--------|
| P3 TPOT 5.47× | `results/phase_ii/p3_tpot/p3_tpot_20261204_211812.json` | ✅ |
| P3 CI [5.35, 5.59] | Same | ✅ |
| Quality parity LAMBADA | `results/end_to_end/opt_q_lambada_fused_vs_ref_summary.json` | ✅ |
| Quality parity RULER | `results/end_to_end/opt_q_ruler_L*_fused_vs_ref_summary.json` | ✅ |
| Model at floor | `results/quality/quality_full.json` | ✅ |

---

## 3. EA Verdict

**PASS** — CA final audit passed (`ses_dbcddacffffeS2kIX3aN2J3hzC`). All blocking conditions resolved:
- PAPER_DRAFT.md abstract/conclusion: "three of four" ✅
- main.tex abstract/T7 intro/conclusion: "three of four" ✅
- LaTeX compilation: clean (pdflatex ×3 + bibtex, 0 errors) ✅
- No duplicate \bibliographystyle ✅
- No \footnotetext inside \caption ✅
- cross_model_replication_summary.json confirms 3 of 4 checkpoints CROSS_MODEL_REPLICATED ✅

Quality evidence and paper claims are approved for ACL submission.
