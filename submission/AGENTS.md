# AGENTS.md — submission/

**Purpose**: The submission package. This directory holds the single authoritative copy of
the paper plus the evidence documentation reviewers read.

---

## What This Directory Contains

| Path | Purpose | Key Constraints |
|------|---------|-----------------|
| `paper/main.tex` | Canonical LaTeX source | Must compile as-is; test any new package before adding it |
| `paper/main.pdf` | Compiled review PDF, 11 pages | Recompile after any `main.tex` edit |
| `paper/acl.bib` | Bibliography | 28 entries; all 28 `\cite` keys resolve, none unused |
| `paper/acl.sty`, `acl.bst`, `acl_natbib.bst` | ACL style files | Vendored; do not modify or download a replacement |
| `paper/figures/*.tikz` | Figure sources (3) | `fig2_soar_final.tikz` is the architecture figure |
| `artifacts/` | Claim-to-evidence documentation | Every number in `main.tex` must trace here |
| `supplementary/` | Cross-model confirmatory protocol (2 pages) | Built from `phase_iii_protocol.tex` |
| `README.md` | Submission overview | Keep version, page count, and hashes current |

---

## Critical Constraints

1. **This is the only copy of the paper.** The former `paper/` and `paper-new/` trees were
   duplicates and were deleted. Edit `paper/main.tex` in place; there is nothing to sync.

2. **The PDF must compile.** The submission is not ready until `main.pdf` builds and passes
   visual inspection:
   ```bash
   cd submission/paper
   pdflatex -interaction=nonstopmode main.tex
   bibtex main
   pdflatex -interaction=nonstopmode main.tex
   pdflatex -interaction=nonstopmode main.tex
   ```

3. **Numeric claims must trace to artifacts.** Every number in `main.tex` needs a backing
   JSON or log under `triadic-gdn-inference/results/`.
   `artifacts/TRACEABILITY_REPORT.md` is the map. If you change a number in the paper,
   change the evidence or the claim — do not leave them inconsistent.

4. **Venue constraints.** NAACL 2027 SRW long papers allow 8 pages of content; references
   and appendix are unlimited. The body currently ends on page 8 of an 11-page PDF. Confirm
   the boundary after any edit.

5. **Review version stays anonymous.** No acknowledgements, no self-identifying links, no
   author names. `\usepackage[review]{acl}` is intentional.

6. **Bibliography keys must match.** Renaming a key in `acl.bib` requires updating every
   `\cite{}` in `main.tex`. The verification snippet is in `README.md`.

---

## Compilation Quirks

| Issue | Fix |
|-------|-----|
| `\footnotetext` inside `\caption{}` | Move the footnote below the table as a `\small` paragraph |
| Underscore in prose (`two_pass`) | Escape as `\texttt{two\_pass}` |
| Duplicate `\bibliographystyle{acl}` | Remove it; `acl.sty` already defines the style |
| Stale `main.aux` / `main.bbl` after a bib edit | Delete both, then run the full 4-step sequence |

---

## Artifact Documentation

| File | Purpose |
|------|---------|
| `artifacts/TRACEABILITY_REPORT.md` | Claim-by-claim mapping to backing JSON, with status flags |
| `artifacts/ARTIFACT_DECLARATION.md` | File-to-script-to-result mapping, environment provenance |
| `artifacts/PHASE_II_ARTIFACT_INDEX.md` | Large-file SHA256 + download locations |
| `artifacts/CROSS_MODEL_REPLICATION_SUMMARY.md` | Four-checkpoint D-ratio and top-2 share |
| `artifacts/RESPONSIBLE_NLP_CHECKLIST.md` | Ethics and reproducibility checklist |
| `artifacts/E6_EVIDENCE.md` | 1.809x operator speedup traceability |
| `artifacts/E13_RECURRENT_SHARE.md` | Recurrent-kernel share documentation |
| `artifacts/E21_NLL_GATE_GDN340M.md` | GDN-340M NLL floor gate |
| `artifacts/E28`-`E36_*.md` | Per-experiment evidence notes |

Some of these documents were written against earlier drafts and still carry earlier
version headers. `TRACEABILITY_REPORT.md` is the current authority for whether a specific
number is reproducible; read its status column, not a document's self-declared version.

---

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Editing a number without updating evidence | Re-check `artifacts/TRACEABILITY_REPORT.md` afterwards |
| Assuming an evidence doc is current | Its header may describe an earlier draft version |
| Adding a LaTeX package | Test the build first; keep the dependency set minimal |
| Letting the body spill past page 8 | SRW limit; re-check after every edit |
| Editing `artifacts/` files to fix encoding without care | Preserve content; encoding-only changes are fine, wording changes are not |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
