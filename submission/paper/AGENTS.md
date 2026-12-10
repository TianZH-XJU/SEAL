# AGENTS.md — submission/paper/

**Purpose**: Canonical directory for compiling the final ACL submission PDF.

---

## What This Directory Contains

| File | Purpose | Key Notes |
|------|---------|-----------|
| `main.tex` | Canonical LaTeX source for ACL submission | Must compile cleanly without errors |
| `acl.bib` | Canonical bibliography database | All `\cite{}` keys in `main.tex` must exist |
| `acl.sty` / `acl_natbib.bst` / `acl.bst` | ACL template style files | Keep unaltered |
| `main.pdf` | Final compiled PDF | Compiled target |

---

## Critical Constraints

1. **Compilation sequence**:
   ```bash
   pdflatex -interaction=nonstopmode main.tex
   bibtex main
   pdflatex -interaction=nonstopmode main.tex
   pdflatex -interaction=nonstopmode main.tex
   ```
2. **Two-way sync with `paper/`**: When modifying `submission/paper/main.tex`, keep `paper/main.tex` synchronized.
3. **No overfull boxes or missing references**: Check `main.log` after compilation.

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
