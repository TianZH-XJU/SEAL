# Submission Package — NAACL 2027 Student Research Workshop

**Paper**: SOAR: Breaking the Autoregressive Decode Bottleneck in Recurrent Linear Attention
**Venue**: NAACL 2027 Student Research Workshop (SRW), long-paper track
**Status**: anonymous review version, `\usepackage[review]{acl}`
**Content length**: 8 pages of content + references + appendix (11 PDF pages total)

This directory is the single authoritative copy of the paper. Everything a reviewer or
an author needs in order to read, rebuild, or check the submission lives here.

---

## Contents

```
submission/
├── README.md                          # this file
├── paper/
│   ├── main.tex                       # the paper (canonical LaTeX source)
│   ├── main.pdf                       # compiled review PDF, 11 pages
│   ├── acl.bib                        # bibliography
│   ├── acl.sty                        # ACL/NAACL style file (unmodified)
│   ├── acl_natbib.bst, acl.bst        # bibliography styles
│   ├── SOAR_final.pdf                 # figure-embedded archival copy
│   └── figures/
│       ├── fig2_soar_final.tikz       # Figure 2 — SOAR architecture
│       ├── bottleneck.tikz            # Figure 1 — bottleneck attribution
│       └── progression.tikz           # Figure 3 — cumulative speedup
├── artifacts/                         # claim-to-evidence documentation
│   ├── TRACEABILITY_REPORT.md         # every numeric claim -> backing JSON
│   ├── ARTIFACT_DECLARATION.md        # file-to-script-to-result mapping
│   ├── RESPONSIBLE_NLP_CHECKLIST.md   # ethics / reproducibility checklist
│   ├── PHASE_II_ARTIFACT_INDEX.md     # large-file index with SHA256 + URLs
│   └── E*_EVIDENCE.md                 # per-experiment evidence notes
└── supplementary/
    ├── phase_iii_protocol.tex         # cross-model confirmatory protocol
    └── phase_iii_protocol.pdf         # 2 pages
```

The code, experiments, and raw results are **not** duplicated here. They live in
[`../triadic-gdn-inference/`](../triadic-gdn-inference/); reproduction steps are in
[`../REPRODUCE.md`](../REPRODUCE.md).

---

## Build the PDF

Requires a TeX distribution with `pdflatex` and `bibtex` (TeX Live 2024+ or MiKTeX).
`acl.sty` is vendored, so no style-file download is needed.

```bash
cd submission/paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

Expected: `main.pdf`, 11 pages, 356,760 bytes.

**Committed reference build**

| File | Pages | Bytes | SHA256 |
|------|-------|-------|--------|
| `paper/main.pdf` | 11 | 356760 | `aebb8cd84cddf2d26c297afa65e44e344e415fbfe05f88f508998cd37d4d50b1` |
| `supplementary/phase_iii_protocol.pdf` | 2 | 83328 | `1cf67cd652e105136973a319828f8ff35d81a34e95fd8ef598444cc987be5a78` |

An exact rebuild will not reproduce these hashes byte-for-byte, because PDF output
embeds timestamps and font-subset IDs. Compare page count and content, not the hash.

---

## What the paper claims

The paper separates two questions that efficiency work often conflates: does a kernel
get faster, and does the model get faster?

1. **Isolated kernel fusion hits a ceiling.** A 1.809x operator-level speedup realizes
   only 1.041x at the model level under eager dispatch.
2. **The missing time is host-side.** Launch and dispatch overhead consumes 46-53% of
   decode wall time across more than 1,300 kernel launches per step, and dynamic state
   rebinding blocks static graph replay.
3. **Runtime state ownership removes it.** A fixed-address recurrent state arena,
   in-place fused short convolution (144 dispatcher calls coalesced per step), and a
   fully captured CUDA Graph place the whole decode step in one replay.
4. **The result is model-level, and numerically exact.** Across 50 paired seeds the
   eager fused reference trajectory is reproduced exactly and all 1,225 audited tensor
   snapshots are bit-identical.

### Headline numbers

| Model | Decode speedup | 95% CI | Seeds |
|-------|----------------|--------|-------|
| Triadic GDN (383M) | 4.774x | [4.603, 4.940] | 50 paired |
| GDN-340M (D=256) | 2.621x | [2.594, 2.650] | 50 paired |
| Kestrel (D=256) | 2.782x | [2.748, 2.817] | 50 paired |

Scope is deliberately narrow: single-batch decoding, one consumer GPU (RTX 3050 Ti),
16 generated tokens, greedy sampling. Prefill is not accelerated, and the request-level
appendix is explicitly exploratory (one measurement per cell). `\section*{Limitations}`
in `main.tex` states these boundaries.

---

## Where each number comes from

`artifacts/TRACEABILITY_REPORT.md` maps every quantitative claim in `main.tex` to the
JSON or log file that contains it, and flags any claim whose support is weaker than a
directly reproducible field. Raw evidence is under
[`../triadic-gdn-inference/results/`](../triadic-gdn-inference/results/).

Start there if you are checking a specific figure. Start with
[`../REPRODUCE.md`](../REPRODUCE.md) if you want to re-run the experiments.

---

## Check the submission package

Every citation resolves against `acl.bib` (28 cited keys, 28 bib entries, none missing,
none unused). To re-check after an edit:

```bash
python3 - <<'EOF'
import re
tex = open('submission/paper/main.tex', encoding='utf-8').read()
bib = open('submission/paper/acl.bib', encoding='utf-8').read()
cited = {k.strip() for m in re.finditer(r'\\cite[pt]?\{([^}]*)\}', tex) for k in m.group(1).split(',')}
have = set(re.findall(r'@\w+\{([^,]+),', bib))
print('missing:', sorted(cited - have))
print('unused :', sorted(have - cited))
EOF
```

`artifacts/RESPONSIBLE_NLP_CHECKLIST.md` covers the ethics and reproducibility items.

---

## Before uploading to OpenReview

- [ ] `\author{Anonymous ACL Submission}` in `main.tex` still says *ACL, not NAACL 2027
      SRW. Update the anonymous author block, or confirm the SRW template accepts it.
- [ ] Confirm the venue's current page limit. SRW long papers are 8 pages of content,
      which this draft meets exactly; references and appendix are unlimited.
- [ ] Recompile and confirm the body still ends on page 8.
- [ ] Confirm no acknowledgements and no self-identifying links remain (review version).
- [ ] Check that `main.pdf` in the repo matches the file you upload.

---

## Integrity notes

- Files under `../triadic-gdn-inference/results/` whose SHA256 appears in a manifest are
  frozen evidence. Do not edit or overwrite them; new runs get new run IDs.
- Model weights and generated datasets are gitignored (>100 MB, and licensing).
  `artifacts/PHASE_II_ARTIFACT_INDEX.md` records their SHA256 and download locations.
- No redistribution of model weights. Artifact documentation is included in-package, so
  no external URL is required for review.
