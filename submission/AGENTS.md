# AGENTS.md — submission/

**Purpose**: Folder-specific guidance for the ACL submission package.

---

## What This Directory Contains

| Path | Purpose | Key Constraints |
|------|---------|-----------------|
| `paper/main.tex` | ACL LaTeX source | Must compile as-is; do not introduce new packages without testing |
| `paper/acl.bib` | Bibliography | 27 entries; all citations in main.tex must resolve |
| `paper/acl.sty` / `acl.bst` | ACL style files | Downloaded from acl-org/acl-style-files |
| `artifacts/` | Evidence docs for reviewers | Must stay in sync with `PAPER_DRAFT.md` claims |
| `README.md` | Submission readme | Must reflect current commit and compilation status |

---

## Critical Constraints

1. **Do not modify `paper/main.tex` without updating `paper/`** — `submission/paper/` is the canonical LaTeX source. The working copy at `../paper/` must be synced before compilation.

2. **PDF compilation must succeed** — The submission is not ready until `main.pdf` exists and passes visual inspection. Compile with:
   ```bash
   cd submission/paper
   pdflatex -interaction=nonstopmode main.tex
   bibtex main
   pdflatex main.tex
   pdflatex main.tex
   ```

3. **All numeric claims trace to audited artifacts** — Every number in `main.tex` must have a corresponding JSON or log file under `triadic-gdn-inference/results/`. See `artifacts/TRACEABILITY_REPORT.md`.

4. **Red lines are in `PAPER_DRAFT.md`** — The 8 mandatory red lines govern every claim. Do not weaken them in `main.tex`.

5. **Bibliography keys must match** — If you rename a bib entry in `acl.bib`, update all `\cite{}` references in `main.tex`.

---

## Compilation Quirks

| Issue | Fix |
|-------|-----|
| Missing `caption.sty` | Install via MiKTeX package manager or run `pdflatex` twice to allow auto-install |
| Duplicate `\bibliographystyle{acl}` | Remove duplicate; `acl.sty` already defines it |
| `\footnotetext` inside `\caption{}` | Move footnote below table as `\small` paragraph |
| Underscore in text (`two_pass`) | Escape as `\texttt{two\_pass}` |

---

## Artifact Documentation

| File | Purpose |
|------|---------|
| `artifacts/E6_EVIDENCE.md` | 1.809× operator speedup traceability |
| `artifacts/CROSS_MODEL_REPLICATION_SUMMARY.md` | Four-checkpoint D-ratio and top-2 share |
| `artifacts/PHASE_II_ARTIFACT_INDEX.md` | Large file SHA256 + download URLs |
| `artifacts/TRACEABILITY_REPORT.md` | Claim-by-claim traceability audit |
| `artifacts/E13_RECURRENT_SHARE.md` | Recurrent kernel share documentation |
| `artifacts/E21_NLL_GATE_GDN340M.md` | GDN 340M NLL floor gate |

---

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Forgetting to sync `paper/` changes | Always copy changes to `submission/paper/` before compiling |
| Breaking citation keys | Run `grep -r "cite{" paper/main.tex` and verify all keys exist in `acl.bib` |
| Introducing new LaTeX packages | Test compilation locally first; Overleaf may not have all packages |
| Changing numeric values without artifact update | All numbers must trace to `triadic-gdn-inference/results/` |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
