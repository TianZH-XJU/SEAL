# CA Re-Audit Verdict — ACL Phase II Finalization (2026-12-05)

**Verdict**: ⚠️ **CONDITIONAL**

**Previous verdict**: CONDITIONAL (blocking issues B1 and B2)  
**Re-audit date**: 2026-12-05  
**Auditor**: CA (Code Auditor)  
**Scope**: `submission/paper/main.tex`, `submission/paper/acl.bib`, `PAPER_DRAFT.md`, `submission/artifacts/TRACEABILITY_REPORT.md`, `submission/artifacts/CROSS_MODEL_REPLICATION_SUMMARY.md`, `triadic-gdn-inference/results/end_to_end/cross_model_replication_summary.json`, `submission/README.md`

---

## Summary

The two previously blocking issues have been **fixed in the submission paper** (`main.tex`), and the package compiles cleanly. However, the source-of-truth document `PAPER_DRAFT.md` has not been fully aligned with the corrected claim, and a residual internal inconsistency remains in the paper body. These are **non-blocking for the paper itself** but must be resolved before final sign-off.

---

## Verification Checklist

| Check | Status | Evidence |
|-------|--------|----------|
| **B1**: Abstract claims "three of four" | ✅ FIXED | `main.tex` line 37: "replicates across **three of four checkpoints** in a same-architecture-family case study (E4, gdn340m, and Kestrel satisfy the pre-registered `CROSS_MODEL_REPLICATED` rule; the 1.3B community checkpoint does not)" |
| **B1**: Conclusion claims "three of four" | ✅ FIXED | `main.tex` line 217: identical corrected wording |
| **B2**: Kimi cited with server/FLA context | ✅ FIXED | `main.tex` line 54: `\cite{kimi2024linear}` with "server GPUs, vLLM", "4K-context TPOT curve", "KV-cache elimination, not per-step compute" |
| **B2**: KLA cited with server/FLA context | ✅ FIXED | `main.tex` line 54: `\cite{kla2024}` with "32K on the FLA stack from a coefficient-level change", followed by "Neither work attributes decode time to stages" |
| **PAPER_DRAFT.md matches corrected claim** | ⚠️ PARTIAL | Line 100 (T7c) correctly says "three of the four studied checkpoints". **Lines 16 and 130 still say "four distinct checkpoints" / "replicates across four distinct checkpoints"** |
| **TRACEABILITY_REPORT.md scope** | ✅ PASS | Correctly scoped to 3 of 4 (lines 14, 17, 66, 118-129) |
| **cross_model_replication_summary.json** | ✅ PASS | `paper_claim` field: "Three of four checkpoints satisfy CROSS_MODEL_REPLICATED... the 1.3B community checkpoint does not" (line 7) |
| **Compilation** | ✅ PASS | `pdflatex` + `bibtex` + `pdflatex` × 2 → 6-page PDF, 155,589 bytes. Only typographic underfull-hbox warnings; no errors. |
| **All citations resolve** | ✅ PASS | 22 unique `\cite{}` keys verified against `acl.bib`. No undefined citations in final pdflatex pass. |
| **All references resolve** | ✅ PASS | `\ref{tab:t3}` matches `\label{tab:t3}` (line 131). No undefined references. |
| **Red lines satisfied** | ✅ PASS | Red lines #1–#8 are satisfied in `main.tex`. Kimi/KLA citation context satisfies red line #6. Four-checkpoint scope satisfies red line #7 (study scope, not replication claim). |
| **Frozen artifacts** | ✅ PASS | No artifacts under `results/` with SHA256 in `golden_manifest.json` were overwritten. |
| **No unauthorized new claims** | ✅ PASS | All numeric claims trace to pre-registered experiments E6/E7/T4/T7–T9 or to cited literature. |

---

## Remaining Issues

### Issue 1 (CONDITIONAL): PAPER_DRAFT.md not fully aligned

**Severity**: MEDIUM  
**Location**: `PAPER_DRAFT.md` lines 16 and 130

The abstract draft (line 16) still reads:
> "the bottleneck structure **replicates across four distinct checkpoints in a same-architecture-family case study**"

The conclusion draft (line 130) still reads:
> "the two-level structure **replicates across four distinct checkpoints in a same-architecture-family case study**"

Both should match the corrected paper claim in `main.tex`:
> "replicates across **three of four checkpoints** in a same-architecture-family case study (E4, gdn340m, and Kestrel satisfy the pre-registered `CROSS_MODEL_REPLICATED` rule; the 1.3B community checkpoint does not)"

**Impact**: `PAPER_DRAFT.md` is the root `AGENTS.md`-declared "single source of truth for paper claims & red lines". A mismatch between the source of truth and the submitted paper creates traceability risk.

### Issue 2 (CONDITIONAL): Residual overstatement in `main.tex` body

**Severity**: LOW  
**Location**: `submission/paper/main.tex` line 164

Line 164 states:
> "This is a **same-architecture-family case study**: the two-level bottleneck replicates across **four distinct checkpoints** of the GatedDeltaNet/Triadic GDN family:"

This is immediately followed by the correct qualification in line 173:
> "The two-level bottleneck replicates across **three** of the four checkpoints..."

The first sentence overstates replication across all four; the second corrects it. The net section is accurate, but the internal contradiction is a drafting artifact from the pre-correction text.

**Impact**: A reader scanning only line 164 would receive the old, incorrect claim. The abstract and conclusion are correct, so the paper's overall claim is sound, but body text should not contradict itself within a 10-line span.

---

## Conditions for PASS

To upgrade this verdict to **PASS**, the following exact changes are required:

1. **`PAPER_DRAFT.md` line 16** — In the Abstract draft, replace:
   > "the bottleneck structure **replicates across four distinct checkpoints** in a same-architecture-family case study"
   
   with:
   > "the bottleneck structure **replicates across three of four checkpoints** in a same-architecture-family case study (E4, gdn340m, and Kestrel satisfy the pre-registered `CROSS_MODEL_REPLICATED` rule; the 1.3B community checkpoint does not)"

2. **`PAPER_DRAFT.md` line 130** — In the Conclusion, replace:
   > "the two-level structure **replicates across four distinct checkpoints** in a same-architecture-family case study (E4 Triadic E=4, gdn340m E=1, 1.3B community, irodkin 340M-Kestrel)"
   
   with:
   > "the two-level structure **replicates across three of four checkpoints** in a same-architecture-family case study (E4, gdn340m, and Kestrel satisfy the pre-registered `CROSS_MODEL_REPLICATED` rule; the 1.3B community checkpoint does not)"

3. **`submission/paper/main.tex` line 164** — Replace:
   > "the two-level bottleneck replicates across four distinct checkpoints of the GatedDeltaNet/Triadic GDN family:"
   
   with wording that does not assert replication across all four before the qualification in line 173. Suggested fix:
   > "this same-architecture-family case study spans four distinct checkpoints of the GatedDeltaNet/Triadic GDN family:"

---

## Artifact Integrity

- No frozen artifacts overwritten.
- `cross_model_replication_summary.json` is consistent with `main.tex`.
- `TRACEABILITY_REPORT.md` accurately reflects the corrected scope.
- Compilation produces a clean 6-page PDF.

---

## Conclusion

The previously blocking issues **B1** and **B2** are resolved in the submission paper. The package compiles, all citations and references resolve, and red lines are satisfied. The remaining gaps are documentation alignment (`PAPER_DRAFT.md`) and a minor body-text cleanup (`main.tex` line 164). Both are straightforward text edits with no numerical, experimental, or artifact implications.

**Re-audit verdict**: ⚠️ **CONDITIONAL** — three exact text edits required before final PASS.
