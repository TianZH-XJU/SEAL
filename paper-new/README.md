# paper-new: StateArena ACL 2027 Draft

This folder contains a from-scratch rewrite of the Phase III runtime paper. It does not modify the existing `paper/`, `submission/paper/`, or v2.4 package.

## Files

| File | Purpose |
|---|---|
| `main.tex` | New ACL 2027 draft: six sections + Limitations + References |
| `main.pdf` | Compiled review-mode PDF (10 pages) |
| `references.bib` | Merged bibliography: 60-paper ACL catalog + existing project bibliography (87 entries; 32 cited) |
| `acl.sty`, `acl_natbib.bst` | Official ACL style files (local copy) |
| `PLAN_PLAIN_LANGUAGE.md` | Plain-language version of the reorganization plan |
| `WRITING_REPORT.md` | Claim map, checker results, limitations notes, author confirmation items |
| `figures/` | Optional; the current draft uses one inline TikZ figure |

## Compile

```bash
cd paper-new
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

Final draft at time of writing:
- 10 pages, A4 (Conclusion ends p.8; References from p.9)
- 326,779 bytes
- SHA256 `6CB66C41ACA31BE966567829A3AB9707C5512D10E5285473165DD6500010372B`
- 0 overfull boxes, 0 undefined citations/references
- Abstract: about 200 words
- All cited keys resolve in `references.bib`

## Scope

- Two same-family D=256 Gated DeltaNet checkpoints: GDN-340M and Kestrel.
- Decode TPOT: 2.621x [2.594, 2.650] and 2.782x [2.748, 2.817].
- Four arms A0-A3; graph vs fused-conv 50/50; full-state 5/5.
- E36 request study is exploratory (one text source, n=1/cell); it is not a system-level throughput claim.
- No E4 4.774x or Phase I 1.809x composition; no all-linear-attention claim.

## Source evidence

- `triadic-gdn-inference/results/phase_iii/gdn340m_confirmatory_v6_50seed_20261209_030655.json`
- `triadic-gdn-inference/results/phase_iii/kestrel_confirmatory_50seed_20261209_034848.json`
- `triadic-gdn-inference/results/phase_iii/*_real_request_L*.json`
- `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`
- `submission/artifacts/E34_KESTREL_RUNTIME_EVIDENCE.md`
- `submission/artifacts/E36_REAL_REQUEST_EVIDENCE.md`
- `submission/planning/ACL_60_REFERENCE_CATALOG.md`
