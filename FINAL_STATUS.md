# ACL Submission Package — Final Status Report

**Date**: 2026-12-05  
**Commit**: `8639bc0` (latest)  
**Status**: PDF compilation complete (5 pages, 149,696 bytes; clean build)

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
8639bc0 Cleanup: remove large files from git history (~1.4 GB reclaimed)
62746ab (parent of baseline)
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

**Compilation**: ✅ COMPLETE — `submission/paper/main.pdf` generated (5 pages, 149,696 bytes)
- Full cycle: pdflatex → bibtex → pdflatex → pdflatex
- Clean build: no undefined citations, no undefined references, no fatal errors
- Minor underfull-hbox warnings only (normal for ACL two-column layout)

> **Git history cleanup (2026-12-05)**: Large files (~1.4 GB) were removed from the repository history. The current HEAD `8639bc0` is a clean root commit representing the post-cleanup state.

> **Fix applied (2026-12-05)**: Removed duplicate `\bibliographystyle{acl}` from `main.tex` line 219 that conflicted with `acl.sty`'s built-in `\bibliographystyle{acl_natbib}`. Also fixed `\footnotetext` inside table caption (line 130) and missing `\_` escape in `two_pass` (line 177).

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
- [x] PDF compilation complete (5 pages, 149,696 bytes, clean build)
- [x] Final visual inspection of PDF (no fatal errors; minor underfull-hbox warnings only)

**Pending**:
- [ ] Supplementary materials created (optional)
- [ ] Overleaf upload for final verification

---

## Next Steps

1. **✅ PDF compilation complete** — `submission/paper/main.pdf` generated (5 pages, 149,696 bytes)
2. **Final visual inspection** — PDF reviewed; no fatal errors; minor underfull-hbox warnings only (normal for ACL layout)
3. **Create final zip** — Package `submission/` directory for ACL submission system
4. **Overleaf upload** — Upload `submission/` to Overleaf for cloud compilation verification as final cross-check

---

## Blocker Resolution

| Blocker | Status | Resolution |
|---------|--------|------------|
| pdflatex unavailable | ✅ RESOLVED | Installed MiKTeX 25.12 via winget; pdflatex available; `main.pdf` generated (5 pages, 149,696 bytes, clean build) |
| Background task tracking | ℹ️ REMOVED | Old task ID `sh_233f2af50001xW6JcCVR59mk3I` removed; compilation status tracked directly in this file |
| LaTeX style conflicts | ✅ RESOLVED | Removed duplicate `\bibliographystyle{acl}` that conflicted with `acl.sty`'s built-in `acl_natbib`; fixed `\footnotetext` in caption and `two_pass` underscore escape |
| Large-file git history | ✅ RESOLVED | Cleaned ~1.4 GB of large files; HEAD `8639bc0` is clean post-cleanup root |
| acl.sty missing | ✅ RESOLVED | Downloaded from acl-org/acl-style-files |
| acl.bst missing | ✅ RESOLVED | Downloaded acl_natbib.bst, copied to acl.bst |
| 1.809× traceability | ✅ RESOLVED | Traced to fused_bv16_w8.json vs two_pass_rerun.json |
| E4 d_model error | ✅ FIXED | Corrected 2048→1024 in main.tex |
| T8 attribution error | ✅ FIXED | Corrected to 1.3B checkpoint |

**All known blockers resolved.**
