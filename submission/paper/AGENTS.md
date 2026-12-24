# AGENTS.md — submission/paper/

**Purpose**: Canonical directory for the paper. This is the only copy — the former top-level
`paper/` and `paper-new/` trees were duplicates and were removed.

---

## What This Directory Contains

| File | Purpose | Key Notes |
|------|---------|-----------|
| `main.tex` | Canonical LaTeX source | Must compile cleanly |
| `main.pdf` | Compiled review PDF | 11 pages; body ends on page 8 |
| `acl.bib` | Canonical bibliography | 28 entries, all cited, none unused |
| `acl.sty` / `acl.bst` / `acl_natbib.bst` | ACL style files | Vendored; keep unaltered |
| `figures/fig2_soar_final.tikz` | Figure 2, SOAR architecture | Full-width `figure*` |
| `figures/bottleneck.tikz` | Figure 1, bottleneck attribution | Single column |
| `figures/progression.tikz` | Figure 3, cumulative speedup | Single column |
| `SOAR_final.pdf` | Figure-embedded archival copy | Not the review build |

---

## Critical Constraints

1. **Compilation sequence**:
   ```bash
   pdflatex -interaction=nonstopmode main.tex
   bibtex main
   pdflatex -interaction=nonstopmode main.tex
   pdflatex -interaction=nonstopmode main.tex
   ```

2. **No two-way sync any more.** `main.tex` here is the single source. Do not create a
   sibling working copy elsewhere.

3. **Clean build**: no overfull boxes that push content, no missing references, no undefined
   citations. Check `main.log` after compiling.

4. **Page budget**: NAACL 2027 SRW long papers get 8 pages of content. The body
   (`Introduction` … `Limitations`) must end by page 8; `\bibliography{acl}` and
   `\appendix` follow and are unlimited.

5. **Keep the review version anonymous**: no acknowledgements, no author names, no
   self-identifying links.

---

## Editing Quirks

| Issue | Fix |
|-------|-----|
| `\footnotetext` inside `\caption{}` | Move the footnote below the table as a `\small` paragraph |
| Underscore in prose (`two_pass`) | Escape as `\texttt{two\_pass}` |
| Stale `main.aux` / `main.bbl` | Delete both, rerun the full sequence |
| PDF hash differs after rebuild | Expected: PDFs embed timestamps and font-subset IDs. Compare page count and content instead |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
