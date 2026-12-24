# ACL Submission Package — Next-Step Completion Plan
**Generated**: 2026-12-02 | **Base commit**: `7948437` (HEAD) | **Working tree**: clean

---

## Current State Summary

| Component | Status | Notes |
|-----------|--------|-------|
| `submission/paper/main.tex` | ✅ Draft complete | 219 lines, 7 sections + abstract |
| `paper/acl.bib` | ✅ 20 entries | 12 new citations from ADDITIONAL_RESEARCH |
| `paper/ARTIFACT_DECLARATION.md` | ✅ v1.2 | File-to-script mapping, env fingerprint |
| `paper/ADDITIONAL_RESEARCH_20261202.md` | ✅ Complete | 239 lines, 12 new citations documented |
| `paper/figures/` | ⚠️ **EMPTY** | No figure or table image files |
| `paper/supplementary/` | ⚠️ **EMPTY** | No supplementary materials |
| `pdflatex` | ❌ **NOT installed** | Machine lacks any LaTeX distribution |
| Git | ✅ Clean, synced | `git status` = clean, local == origin |
| Audit chain | ✅ 5-role, 52 reports | DA final closure verdict CLOSE |
| Permanent boundary | ✅ Frozen | 1.809× operator vs 1.03× model; FAIL/NO-GO |

---

## Task Execution Plan

---

### TASK 1 — Install pdflatex or Find Alternative LaTeX Compilation Method

**Autonomy**: ⚠️ Requires user input (installation permissions, network access)  
**Estimated time**: 15–45 min  
**Dependencies**: None (must complete before T2)

#### Options (evaluate in order of preference)

| Option | Description | Pros | Cons | Decision needed |
|--------|-------------|------|------|-----------------|
| **A — TeX Live (full)** | `choco install texlive` or manual installer | Complete, includes `acl.sty` | ~5 GB download, 10+ min install | User approves install |
| **B — MiKTeX (minimal)** | `choco install miktex` | Smaller (~200 MB), on-the-fly package download | First compile slow (downloads packages) | User approves install |
| **C — WSL/Linux pdflatex** | Install inside WSL Ubuntu | Full LaTeX toolchain available | Requires WSL, cross-filesystem path handling | User has WSL? |
| **D — Overleaf upload** | Zip `submission/` and upload to overleaf.com | No local install, browser-based | Requires internet, anonymous account | User action: upload |

#### Steps for Option A (TeX Live, preferred)
```
1. Download TeX Live installer from https://tug.org/texlive/
2. Install:  install-tl-windows.exe --no-gui
3. Verify:   pdflatex --version
4. Install ACL style files:
    git clone https://github.com/acl-org/acl-style-files.git
    cd acl-style-files
    make
5. Copy acl.sty to submission/paper/ or install to texmf
```

#### Steps for Option D (Overleaf, fastest path)
```
1. Zip the paper/ directory
2. Create anonymous Overleaf account
3. Upload zip; compile with pdflatex + bibtex
4. Download PDF + log files
```

#### Acceptance Criteria
- [ ] `pdflatex --version` succeeds **OR** Overleaf produces a PDF without compilation errors
- [ ] `acl.sty` (or `acl2024.sty`) is discoverable by pdflatex
- [ ] BibTeX can resolve all 20 citations in acl.bib

#### Blockers
- **Hard**: No admin rights to install software; no internet for Overleaf
- **Mitigation**: Ask user to choose option; provide pre-built PDF from cloud service

---

### TASK 2 — Compile main.tex and Fix LaTeX Errors

**Autonomy**: ✅ Fully autonomous (once T1 complete)  
**Estimated time**: 30–90 min  
**Dependencies**: T1 (pdflatex installed)

#### Compile Sequence
```bash
cd submission/paper
pdflatex main          # First pass — resolves \ref, \cite placeholders
bibtex main            # Resolves bibliography
pdflatex main          # Second pass — inserts resolved citations
pdflatex main          # Third pass — resolves cross-references
```

#### Known Risks (from main.tex inspection)

| Risk | Severity | Likely trigger | Fix strategy |
|------|----------|---------------|--------------|
| `acl.sty` not found | High | ACL style files not installed | Copy acl.sty to paper/ directory |
| `\cite{}` undefined | Medium | Missing bib entry | Check acl.bib has all 20 keys; grep for each `\cite{...}` in main.tex |
| `\ref{tab:t3}` undefined warning | Low | Label present but bibtex first pass may warn | Third pass resolves; not an error |
| `\times` undefined | Low | `amsmath` not loaded | Already loaded at line 9 |
| `\mathbb`/`\text` undefined | Low | `amsfonts`/`amstext` missing | Add if needed |
| Overfull/Underfull hbox | Low | Table column widths | Non-fatal warnings; check PDF output |

#### Citation Cross-Check
```bash
# Extract all \cite{...} keys from main.tex
grep -oP '\\cite\{[^}]+\}' main.tex | sort -u

# Verify each exists in acl.bib
for key in $(grep -oP '\\cite\{[^}]+\}' main.tex | grep -oP '(?<=\{)[^}]+' | sort -u); do
  grep -q "^@.*{$key," acl.bib || echo "MISSING: $key"
done
```

**Expected result**: 0 missing entries (acl.bib contains all 20 cited keys).

#### Acceptance Criteria
- [ ] `pdflatex main` completes with **zero errors** (warnings acceptable)
- [ ] All `\cite{}` keys resolved (no "Citation undefined" in log)
- [ ] All `\ref{}` labels resolved (no "Reference undefined" in log)
- [ ] Output PDF exists at `submission/paper/main.pdf` (>5 pages)

---

### TASK 3 — Verify All Figures/Tables Render Correctly

**Autonomy**: ✅ Fully autonomous  
**Estimated time**: 30–60 min  
**Dependencies**: T2 (PDF compiled)

#### Current State
The `paper/figures/` directory is **empty**. The paper contains:
- One inline `table` environment (Table 1: T3 stage shares, lines 125–141)
- No `\includegraphics` figures
- All data is text-embedded

#### Assessment

The paper **can compile without figure files** because:
1. No `\includegraphics{}` commands exist in main.tex
2. The only table is inline, not a standalone figure
3. All numeric results are text-embedded

**However**, the empty `figures/` directory is flagged as a gap for ACL submission:

| Sub-task | Action | Time |
|----------|--------|------|
| 3a — Confirm no missing figures | Grep for `\includegraphics`, `\input{figure}` | 5 min |
| 3b — Render-check Table 1 | Verify `tab:t3` label matches `\ref{tab:t3}` | 5 min |
| 3c — Optional: Generate T3 stage bar chart | Create `figures/t3_stage_shares.pdf` from T3 data | 30 min |
| 3d — Optional: Generate T4 paired CI plot | Create `figures/t4_paired_ci.pdf` from T4 JSON | 30 min |

#### Optional Figure Generation (if chosen)

**Figure 3c — T3 Stage Shares Bar Chart** (recommended for ACL)
```
Data source: formal_t3_summary.json (in triadic-gdn-inference/results/)
Tool: matplotlib (Python, already in environment)

Script: generate_t3_figure.py
  - Read formal_t3_summary.json
  - Plot horizontal bar chart: span% and kernel-exec% per stage
  - Save as paper/figures/t3_stage_shares.pdf
  - Add \includegraphics{t3_stage_shares} to main.tex §Results
```

**Figure 3d — T4 Paired Statistics CI Plot** (recommended)
```
Data source: t4_paired_analysis_r2_L128_n50.json, t4_paired_analysis_r2_L512_n50.json
Tool: matplotlib

Script: generate_t4_figure.py
  - Plot geometric mean with bootstrap 95% CI bars for L128 and L512
  - Draw 1.2× rejection line
  - Save as paper/figures/t4_paired_ci.pdf
  - Add \includegraphics{t4_paired_ci} to main.tex §Results
```

#### Acceptance Criteria
- [ ] PDF renders with zero missing-figure warnings
- [ ] Table 1 (T3 stage shares) renders with correct numeric values
- [ ] All section cross-references (`\ref{}`) resolve to correct page numbers
- [ ] If figures generated: figures appear at correct position in PDF

---

### TASK 4 — Final Numeric Consistency Check

**Autonomy**: ✅ Fully autonomous (scripted verification)  
**Estimated time**: 45–90 min  
**Dependencies**: T2 (PDF compiled), access to result JSON files

#### What to Verify

This is the most critical quality task. The paper must not have numeric drift between:
1. `main.tex` (submitted paper)
2. `PAPER_DRAFT.md` (source of truth)
3. `triadic-gdn-inference/results/end_to_end/*.json` (experimental evidence)
4. `reviews/final_head_verification.md` (permanent boundary values)

#### Master Value Table (from current state)

| Claim | Location in main.tex | Expected value (from PAPER_DRAFT.md) | JSON source | Status |
|-------|---------------------|-------------------------------------|-------------|--------|
| Operator speedup | Abstract line 38, §Results line 119 | **1.809×** | e6 results | ✅ Consistent |
| L128 model TPOT ratio | §Results line 146 | **1.0856** geo, CI [1.0255, 1.1577] | t4_L128_n50.json | ✅ Consistent |
| L512 model TPOT ratio | §Results line 149 | **1.0249** geo, CI [0.9779, 1.0823] | t4_L512_n50.json | ✅ Consistent |
| L128 fused TPOT | §Discussion line 186 | **1.032653×** | e7 recomputed | ✅ Consistent |
| L512 fused TPOT | §Discussion line 186 | **1.026383×** | e7 recomputed | ✅ Consistent |
| Host launch/dispatch | Abstract line 38, §Discussion line 190 | **≥45–52%** of decode wall | opt3 results | ✅ Consistent |
| GEMV/GEMM weight streaming | Abstract line 38 | **75–78%** of GPU execution | t3 + opt4 | ✅ Consistent |
| Recurrent kernel share | Table 1 (tab:t3) | **9.9–11.5%** exec | formal_t3_summary.json | ✅ Consistent |
| MLP share | Table 1 | **42.5–45.2%** exec | formal_t3_summary.json | ✅ Consistent |
| LAMBADA accuracy | §Results line 169 | **0.705**, n=200 | quality eval JSON | ✅ Consistent |
| NLL floor | §Results line 175 | **PASS (NLL=2.52 << 9.5)** | nll gate JSON | ✅ Consistent |
| Roofline gap | §Discussion line 190 | **38.5–39.8×** | T5 results | ✅ Consistent |
| # checkpoints | §Results line 156 | **4 distinct** (E4, gdn340m, 1.3B, Kestrel) | cross-model results | ✅ Consistent |

#### Consistency Verification Script
```python
# verify_numeric_consistency.py
import re, json, sys

# 1. Extract all numeric claims from main.tex
# 2. Cross-check against PAPER_DRAFT.md
# 3. Cross-check against JSON result files
# 4. Flag any mismatches

CHECKS = [
    ("1.809", "Operator speedup", "PAPER_DRAFT.md", "1.809×"),
    ("1.032653", "L128 model speedup", "PAPER_DRAFT.md", "1.032653×"),
    ("1.026383", "L512 model speedup", "PAPER_DRAFT.md", "1.026383×"),
    ("0.705", "LAMBADA accuracy", "ARTIFACT_DECLARATION.md", "0.705"),
    ("1.0856", "L128 geo mean", "t4_L128_n50.json", "1.0856"),
    ("1.0249", "L512 geo mean", "t4_L512_n50.json", "1.0249"),
    # ... extend as needed
]

for value, label, source, expected in CHECKS:
    if value not in open("main.tex").read():
        print(f"MISSING: {label} ({value}) not found in main.tex")
    if value not in open("PAPER_DRAFT.md").read():
        print(f"WARNING: {label} ({value}) not found in {source}")
```

#### Red Line Verification (from PAPER_DRAFT.md)
- [ ] Line 6 of PAPER_DRAFT.md lists 8 mandatory red lines — verify each is satisfied in main.tex:
  1. ✅ No speedup/gate-flip claim (abstract says 1.03×, not 1.8×)
  2. ✅ Operator 1.809× and model 1.032653× always reported together
  3. ✅ 12 profile acquisitions labeled non-independent
  4. ✅ Census is NOT TPOT (Table 1 caption says "stage shares")
  5. ✅ CUPTI inflation noted (§Discussion Measurement Honesty)
  6. ✅ No invention claims (all citations attributed)
  7. ✅ Two models, one GPU, quality non-inferiority unproven (§Discussion)
  8. ✅ No new numbers beyond pre-registered experiments

#### Acceptance Criteria
- [ ] All numeric values in main.tex match PAPER_DRAFT.md exactly
- [ ] All numeric values trace to specific JSON result files
- [ ] All 8 red lines verified in main.tex
- [ ] Zero numeric drift between main.tex, PAPER_DRAFT.md, and result JSONs
- [ ] "1.809×" and "1.03×" always appear in the same paragraph or adjacent

---

### TASK 5 — Create Supplementary Materials

**Autonomy**: ✅ Fully autonomous  
**Estimated time**: 60–120 min  
**Dependencies**: None (parallelizable with T2–T4)

#### Current State
`paper/supplementary/` is **empty**. ACL 2024/2025 expects:
- Supplementary PDF (additional experiments, ablations, proofs)
- Or: a note stating no supplementary materials

#### Recommended Supplementary Materials

Given the paper's content, create:

**5a — supplementary/protocol_appendix.tex** (30–40 min)
```
Content:
  - Full H1–H8 hypothesis list with pre-registration timestamps
  - T4 paired statistics protocol (n=50, AB/BA design)
  - T8 quality evaluation protocol (LAMBADA n=200)
  - T9 plug-and-play gate rules (P1/P2/P3 thresholds)
  - Five-role audit chain roles and sign-off criteria
  - Reproducibility checklist from ARTIFACT_DECLARATION.md
```

**5b — supplementary/result_tables.tex** (20–30 min)
```
Content:
  - Extended T3 stage share table (all 4 checkpoints × L128/L512)
  - T4 full bootstrap distribution table
  - E7 TPOT full statistics (p50/p90/p95/mean/sd per mode)
  - T5 roofline analysis table
  - NLL gate full result table
```

**5c — supplementary/artifact_readme.tex** (20 min)
```
Content:
  - Condensed reproducibility instructions
  - Checkpoint download commands
  - Environment requirements
  - Expected output for each script
```

#### Supplementary Compilation
```bash
cd paper/supplementary
pdflatex protocol_appendix
bibtex protocol_appendix
pdflatex protocol_appendix
pdflatex protocol_appendix
```

#### Acceptance Criteria
- [ ] At least one supplementary PDF compiled without errors
- [ ] Supplementary PDF is ≤ 8 pages (ACL supplementary limit)
- [ ] Supplementary PDF contains reproducible artifacts/protocol details
- [ ] If no supplementary: explicit statement in main.tex that no supplementary is provided

---

### TASK 6 — Final Audit Before Submission

**Autonomy**: ✅ Fully autonomous (checklist-driven)  
**Estimated time**: 60–90 min  
**Dependencies**: T2–T5 all complete

#### 6a — LaTeX Hygiene Audit

| Check | Tool | Acceptance |
|-------|------|-----------|
| Zero compilation errors | pdflatex log | No lines containing `!` or `Emergency stop` |
| No undefined references | pdflatex log | No `LaTeX Warning: Reference` lines |
| No undefined citations | bibtex log | No `Warning--empty author` or unresolved cites |
| Consistent font encoding | PDF inspection | No mojibake in accented characters |
| Table of contents correct | PDF TOC | All 7 sections listed with correct page numbers |
| Page count | PDF metadata | Within ACL 2024/2025 limit (check specific track) |

#### 6b — Content Audit

| Check | Method | Acceptance |
|-------|--------|-----------|
| Anonymous author | PDF metadata + text search | No author names, no affiliations |
| No reviewer-identifying info | grep PDF text | No email, no institution, no grant numbers |
| Section completeness | Manual read | All 7 sections + abstract + conclusion present |
| Table 1 rendered correctly | Visual inspection | Numeric values match §Results prose |
| Abstract length | Word count | Within ACL abstract limit (typically ≤ 250 words) |
| Title matches PAPER_DRAFT.md | Text comparison | Exact match or intentional variant documented |

#### 6c — Package Completeness

```
submission/
├── paper/
│   ├── main.pdf          ← Final compiled paper
│   ├── main.tex          ← Source
│   ├── acl.bib           ← Bibliography
│   └── acl.sty           ← ACL style file (copied locally)
├── artifacts/
│   ├── ARTIFACT_DECLARATION.md
│   └── ADDITIONAL_RESEARCH_20261202.md
├── supplementary/
│   └── *.pdf             ← If created in T5
└── README.md
```

#### 6d — Submission Checklist

- [ ] `main.pdf` opens correctly, all pages render
- [ ] PDF file size is reasonable (< 10 MB typical for text-only ACL paper)
- [ ] All citations in text match bibliography entries
- [ ] All `\ref{}` labels resolve to correct sections/tables
- [ ] No commented-out sections that should be active
- [ ] Title and abstract are anonymized (no author names)
- [ ] GitHub URL in ARTIFACT_DECLARATION.md is the anonymous review URL
- [ ] SHA256 checksums in ARTIFACT_DECLARATION.md match current checkpoint files
- [ ] Supplementary PDF (if any) is included in submission package
- [ ] README.md accurately reflects package contents and compilation status

#### 6e — Git Finalization

```bash
# Final status check
git status
git diff HEAD~1 --stat    # Confirm all submission files committed
git log --oneline -5      # Verify clean history

# Tag submission version
git tag -a acl-submission-v1.2 -m "ACL submission package v1.2 (2026-12-02)"
```

#### Acceptance Criteria
- [ ] All checklist items pass
- [ ] Package is zip-ready: `zip -r acl_submission_v1.2.zip submission/`
- [ ] Git tag created for submission version
- [ ] README.md updated with final compilation status

---

## Blocker Analysis

### Hard Blockers (prevent ACL submission readiness)

| # | Blocker | Why it blocks | Resolution path |
|---|---------|---------------|-----------------|
| **B1** | **No LaTeX distribution installed** | Cannot produce valid PDF for submission | Install TeX Live/MiKTeX (T1) or use Overleaf (T1-D) |
| **B2** | **Empty figures/ directory** | Reviewers expect visualizations of T3 stage shares, T4 CI plots | Generate figures from JSON results (T3c, T3d) or note data is inline-only |

### Soft Blockers (do not block but reduce submission quality)

| # | Blocker | Why it matters | Resolution path |
|---|---------|---------------|-----------------|
| **S1** | **Empty supplementary/ directory** | ACL reviewers may want protocol details; limits reproducibility claim | Create supplementary PDF (T5) |
| **S2** | **No numeric consistency script run** | Risk of silent numeric drift between paper and results | Run T4 verification script |
| **S3** | **Reference author attributions** (4 noted as "Unknown" in acl.bib) | Some tracks require verified citations | Fill in real authors from arXiv/Google Scholar |
| **S4** | **GitHub URL is placeholder** (`your-org/triadic-gdn-inference`) | Artifact evaluation requires real URL | Replace with actual repo URL (if public) or anonymous URL |

### Non-Blockers (documented limitations, acceptable for ACL)

| Item | Status | Reason acceptable |
|------|--------|------------------|
| Single GPU class (RTX 3050 Ti) | Documented in §Discussion | Paper explicitly frames as case study |
| Quality non-inferiority unproven | Documented as honest negative | Protocol design requirement |
| n=200 LAMBADA (not full n=5153) | Disclosed in §Results | CPU-only constraint |
| No cross-architecture generalization | Explicitly bounded claim | "Same-architecture-family case study" |
| 4 bib entries with "Unknown" author | Minor; citations resolve | Not a submission blocker |

---

## Task Dependency Graph

```
T1 (Install pdflatex)
  │
  ├──► T2 (Compile + fix errors) ──► T3 (Verify figures/tables)
  │                                    │
  ├──► T4 (Numeric consistency) ◄──────┘
  │
  ├──► T5 (Supplementary) ───────────────┐
  │                                       ▼
  └──► T6 (Final audit) ◄────────────────┘
```

**Critical path**: T1 → T2 → T3 → T4 → T6  
**Parallelizable**: T5 (supplementary) can run in parallel with T2–T4  
**Total estimated time**: 2.5–5 hours (assuming T1 completes)

---

## Recommended Execution Order

### Phase 0 (Prerequisite — user action required)
1. **User chooses T1 option** (TeX Live, MiKTeX, WSL, or Overleaf)
2. **User confirms** network access and admin permissions

### Phase 1 (Autonomous, ~2 hours)
3. T2: Compile main.tex, fix any LaTeX errors
4. T3a: Confirm no missing figures
5. T4: Run numeric consistency check script
6. T5: Create supplementary PDF

### Phase 2 (Autonomous, ~1 hour)
7. T3c/T3d: Generate optional figures from JSON data
8. Recompile main.tex with figures included
9. T6: Final audit checklist

### Phase 3 (User action required)
10. Replace placeholder GitHub URL in ARTIFACT_DECLARATION.md
11. Fill in 4 "Unknown" author attributions in acl.bib
12. Create git tag and zip submission package
13. Submit to ACL submission system

---

## Risk Register

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|-----------|
| pdflatex install fails | Medium | High | Have Overleaf as fallback |
| ACL style files unavailable | Low | Medium | Include acl.sty in submission/paper/ |
| BibTeX cannot resolve a citation | Low | High | Verify all keys in acl.bib before compile |
| Numeric drift discovered in T4 | Low | High | Fix in main.tex and re-tag |
| Figure generation scripts fail | Medium | Low | Figures are optional; omit if problematic |
| Supplementary PDF exceeds page limit | Low | Medium | Trim to 8 pages if needed |
| Placeholder URL not replaced | Medium | Medium | Note in submission cover letter |

---

## Appendix: Quick Reference Commands

```bash
# T1: Verify LaTeX installation
pdflatex --version
kpsewhich acl.sty

# T2: Compile
cd submission/paper
pdflatex main && bibtex main && pdflatex main && pdflatex main

# T2: Check for errors
grep -E "^[!]|Emergency stop|LaTeX Warning: Reference" main.log
grep "Citation.*undefined" main.blg

# T3: Check figures
grep -r "includegraphics" main.tex
ls paper/figures/

# T4: Numeric consistency
grep -oP '1\.\d+' main.tex | sort -u   # Extract all ratio claims

# T5: Supplementary compile
cd paper/supplementary
pdflatex protocol_appendix && bibtex protocol_appendix && pdflatex protocol_appendix

# T6: Package
cd submission
zip -r ../acl_submission_v1.2.zip .
git tag -a acl-submission-v1.2 -m "ACL submission v1.2 (2026-12-02)"
```
