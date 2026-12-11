# paper-new: SOAR ACL 2027 Draft

This folder holds the SOAR rewrite of the linear-attention decoding paper. It is kept in sync with `paper/` and `submission/paper/` (identical `main.tex` blobs).

## Files

| File | Purpose |
|---|---|
| `main.tex` | ACL 2027 draft: 7 sections + Limitations + References + Appendix A (request matrix) |
| `main.pdf` | Compiled review-mode PDF (11 pages) |
| `acl.bib` | Bibliography synced from `submission/paper/acl.bib` (note annotations removed) |
| `acl.sty`, `acl_natbib.bst` | Official ACL style files (local copy) |
| `WRITING_REPORT.md` | Claim map, checker results, limitations notes, author confirmation items |
| `figures/ladder.tikz` | Figure 2: two-layer SOAR progression (Static State Arena spans all four stages) |
| `figures/bottleneck.tikz` | Figure 1: two-panel bottleneck attribution (per-step wall split; device execution by kernel family) |
| `figures/progression.tikz` | Figure 3: cumulative decode speedup bars across three models |

## Compile

```bash
cd paper-new
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

Current draft at time of writing:
- 11 pages, A4 (main content through Conclusion ends on p.8; Limitations + References p.9; Appendix A + Table 5 p.10-11)
- 312,563 bytes
- SHA256 `1CAEA8E4E8EE867246C05030E13AA73BD977C18345D7A206B75B89F7CD1DBCB5`
- 0 overfull boxes, 0 undefined citations/references
- `check_draft.py`: 0 errors
- 4 main tables + 1 appendix table + 3 figures

## Scope

- Three checkpoints: 383M Triadic GDN (E=4) plus GDN-340M (Base, untied) and Kestrel (tied), both D=256.
- Cumulative four-stage protocol unified on P6 v5 / E32 / E34 JSONs: median TPOT 38.16/36.56/34.20/7.83 ms (E4), 25.92/24.53/22.85/9.93 ms (GDN-340M), 27.28/25.92/24.32/9.94 ms (Kestrel).
- Speedups: E4 4.774x [4.603, 4.940]; GDN-340M 2.621x [2.594, 2.650]; Kestrel 2.782x [2.748, 2.817]; graph-only increments 4.336x / 2.328x / 2.468x.
- All four stages share an independently allocated StaticStateArena; state ownership is the substrate that legitimizes graph replay, not a separately measured increment.
- Correctness anchored to the fused-conv eager reference arm: 50/50 tokens/state/first-logit; 49/50 vs Two-Pass Eager with the single divergent seed inherited from fused-kernel BF16 reduction order.
- E36 request study (Appendix) is exploratory: one real text per cell, no per-cell CI, SOAR-vs-eager-fused contrast only.

## Source evidence

- `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_full_v5_20261208_224416.json`
- `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_full_state_v5_20261208_224939.json`
- `triadic-gdn-inference/results/microbench/two_pass_rerun.json`, `fused_bv16_w8.json`
- `triadic-gdn-inference/results/phase_ii/p4_fused_conv/` (short-conv operator)
- `triadic-gdn-inference/results/phase_iii/gdn340m_confirmatory_v6_50seed_20261209_030655.json`
- `triadic-gdn-inference/results/phase_iii/kestrel_confirmatory_50seed_20261209_034848.json`
- `triadic-gdn-inference/results/phase_iii/*_real_request_L*.json`
- `submission/artifacts/E6_EVIDENCE.md`, `E13_RECURRENT_SHARE.md`, `E28_P3_P4_EVIDENCE.md`, `E29_P6_END_TO_END.md`, `E31_P6_V5_ALIGNED.md`, `E32_GDN340M_RUNTIME_EVIDENCE.md`, `E34_KESTREL_RUNTIME_EVIDENCE.md`, `E36_REAL_REQUEST_EVIDENCE.md`
