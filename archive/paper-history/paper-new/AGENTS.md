# AGENTS.md — paper-new/

**Purpose**: Working directory for the StateArena narrative rewrite targeting ACL 2027.

---

## What This Directory Contains

| Path | Purpose | Key Constraints |
|------|---------|-----------------|
| `main.tex` | StateArena LaTeX source | Must compile cleanly with `pdflatex` (0 overfull boxes) |
| `references.bib` | Merged bibliography (87 entries) | All citations in `main.tex` must resolve |
| `acl.sty` / `acl_natbib.bst` | Official ACL 2027 style files | Do not modify without verifying template compatibility |
| `audit_*.md` | Evidenced rewrite round logs (truth & story) | 58 English audit rounds tracked in `AUDIT_ROUNDS.md` |
| `WRITING_REPORT.md` | Style metrics, claim calibration, and author notes | Check against `@bestpaper-writing` guidelines |

---

## Critical Constraints

1. **Compilation command**:
   ```bash
   pdflatex -interaction=nonstopmode main.tex
   bibtex main
   pdflatex -interaction=nonstopmode main.tex
   pdflatex -interaction=nonstopmode main.tex
   ```
2. **Numeric grounding**: All speedup ratios (GDN-340M 2.621× [2.594, 2.650], Kestrel 2.782× [2.748, 2.817]) trace directly to `triadic-gdn-inference/results/phase_iii/` JSON logs.
3. **Best-paper style rules**: Confident story without defensive self-undermining in Abstract/Introduction. No em dashes or spaced en dashes. Weaknesses belong in Limitations.

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
