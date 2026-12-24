# AGENTS.md — figures/ (paper/figures, paper-new/figures, submission/paper/figures)

**Purpose**: TikZ figure sources included by `main.tex` via `\input{figures/...}`.

---

## What This Directory Contains

| File | Used as | Content |
|------|---------|---------|
| `fig2_soar_final.tikz` | Figure 2 (figure*) | SOAR architecture: (a) session-owned static arena with fixed-address states $S^{(\ell)}$/conv histories $C^{(\ell)}$, (b) single decode step captured as static CUDA Graph, (c) compact four-stage progression |
| `bottleneck.tikz` | Figure 1 (single column) | Panel (a) per-step wall split (device execution vs host launch gaps, adjudicated bands); panel (b) device execution by kernel family |
| `progression.tikz` | Figure 3 (single column) | Cumulative decode speedup bars for the three models across the four stages |

---

## Critical Constraints

1. **Three copies must stay identical** — `paper/figures/`, `paper-new/figures/`, and `submission/paper/figures/` hold the same three `.tikz` files. Sync all three when editing.
2. **Numbers inside the TikZ files are paper claims** — Bar heights and labels (1.041/1.101/4.774, 1.056/1.126/2.621, 1.059/1.127/2.782, 47.4-53.6/46.4-52.6, 42.5-45.2 etc.) trace to `p6_full_v5_20261208_224416.json`, `gdn340m_confirmatory_v6_50seed_*.json`, `kestrel_confirmatory_50seed_*.json`, `e14_kernel_census.json`, and the OPT-3 adjudication in `PAPER_DRAFT.md`. Do not eyeball-adjust.
3. **Panels (a) and (b) of `bottleneck.tikz` use different denominators** — never merge them into one 100% stacked bar.
4. **No new packages** — figures use plain TikZ; `main.tex` loads `arrows.meta,positioning,calc,backgrounds,fit,shapes.geometric` (the last four are required by `fig2_soar_final.tikz`).
5. **Compile check** — after editing a `.tikz` file, recompile `main.tex` in `submission/paper/` and confirm 0 overfull boxes and unchanged page count (11 pages).

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
