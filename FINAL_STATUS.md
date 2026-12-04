# ACL Submission Package — Final Status Report

**Date**: 2026-12-02  
**Commit**: `2c1bf77` (latest)  
**Status**: Compilation in progress (MiKTeX installed, first run downloading packages)

---

## Completed Fixes This Session

### 1. 5-Sub-Agent Audit Loop
- **Code Audit**: Fixed E4 d_model (2048→1024), removed duplicate xcolor, fixed T8 attribution
- **Experiment Monitoring**: Verified 6/7 numeric claims against JSON; 1.809× now traced to source files
- **Result Analysis**: C4 claim consistent across all sections as "same-architecture-family case study"
- **Topic Deviation**: All red lines preserved; no new unsubstantiated claims
- **Next-Step Planning**: Identified LaTeX compilation as blocker; installed MiKTeX via winget

### 2. Critical Fixes
| Issue | Fix | File |
|-------|-----|------|
| E4 d_model error | Changed 2048→1024 | `submission/paper/main.tex` |
| T8 misattribution | "E4 (1.3B checkpoint)" → "the 1.3B community checkpoint" | `submission/paper/main.tex` |
| 1.809× traceability | Added explicit source files: `fused_bv16_w8.json` vs `two_pass_rerun.json` | `submission/paper/main.tex` |
| Missing CUPTI bounds | Added "census values are never treated as TPOT" + lower bound | `submission/paper/main.tex` |
| Placeholder authors | Filled 14 bib entries with real authors from arXiv | `submission/paper/acl.bib` |
| yang2025gated | Fixed placeholder arXiv ID: 2501.XXXXX → 2412.06464 | `submission/paper/acl.bib` |
| flashqla2025 | Added arXiv ID: 2611.32039 + authors | `submission/paper/acl.bib` |
| Cross-Model headings | Renamed to "Same-Architecture-Family Generalization" | `submission/paper/main.tex` |
| Red-line #7 stale | Updated "two models" → "four distinct checkpoints" | `PAPER_DRAFT.md` |

### 3. E6 Evidence Documentation
Created `submission/artifacts/E6_EVIDENCE.md`:
- Source: `fused_bv16_w8.json` (p50=56.320 us) vs `two_pass_rerun.json` (p50=101.888 us)
- Speedup: 101.888 / 56.320 = 1.809×
- DA review: `reviews/data_analyst_e6.md` confirms PASS
- Scope: operator-level only, NOT model-level

---

## Current Git Status

```
2c1bf77 Fix LaTeX issues per 5-sub-agent audit
196921a Fix G1B_STATUS_SUMMARY irodkin two_pass value
7948437 ACL submission package v1.2: LaTeX template, refined C4 claim
66bbdb0 E23 follow-up: fix numeric labels and version tag
50b053c E23: G1B 1.3B acceptance + NLL gate + quality NON_FLOOR
```

---

## Compilation Status

**MiKTeX 25.12 installed via winget**  
**Location**: `C:\Users\zyc\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe`

**ACL style files**:
- `acl.sty` (11,615 bytes) - downloaded from GitHub
- `acl_natbib.bst` (45,442 bytes) - downloaded from GitHub, copied to `acl.bst`

**Compilation**: In progress (background task `sh_233f2af50001xW6JcCVR59mk3I`)
- First run requires package downloads (normal for fresh MiKTeX)
- Estimated time: 2-5 minutes

---

## Verification Checklist

- [x] All 20 citations resolve in acl.bib (27 entries)
- [x] No "cross-model" occurrences in main.tex (0 found)
- [x] C4 claim: "same-architecture-family case study" present in all sections
- [x] E4 d_model corrected to 1024
- [x] T8 attribution corrected to 1.3B checkpoint
- [x] 1.809× claim traceable to microbench JSON files
- [x] Red lines preserved in PAPER_DRAFT.md
- [x] MiKTeX installed and pdflatex available
- [x] ACL style files (acl.sty, acl.bst) in submission/paper/

**Pending**:
- [ ] PDF compilation complete
- [ ] Final visual inspection of PDF
- [ ] Supplementary materials created (optional)
- [ ] Overleaf upload for final verification

---

## Next Steps

1. **Wait for compilation** (background task in progress)
2. **If compilation succeeds**: Verify PDF output, create final zip
3. **If compilation fails**: Check main.log, fix errors, retry
4. **Final step**: Upload `submission/` to Overleaf for cloud compilation verification

---

## Blocker Resolution

| Blocker | Status | Resolution |
|---------|--------|------------|
| pdflatex unavailable | ✅ RESOLVED | Installed MiKTeX 25.12 via winget |
| acl.sty missing | ✅ RESOLVED | Downloaded from acl-org/acl-style-files |
| acl.bst missing | ✅ RESOLVED | Downloaded acl_natbib.bst, copied to acl.bst |
| 1.809× traceability | ✅ RESOLVED | Traced to fused_bv16_w8.json vs two_pass_rerun.json |
| E4 d_model error | ✅ FIXED | Corrected 2048→1024 in main.tex |
| T8 attribution error | ✅ FIXED | Corrected to 1.3B checkpoint |

**All known blockers resolved. Awaiting compilation result.**
