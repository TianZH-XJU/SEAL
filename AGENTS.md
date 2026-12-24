# AGENTS.md — Root Index

**Purpose**: Index for this repository. Explains what each top-level directory is for and
which constraints an agent would otherwise get wrong. Each subdirectory has its own
`AGENTS.md` with folder-specific guidance.

Project: **SOAR**, an inference runtime for single-batch decoding in recurrent
linear-attention models. Target venue: **NAACL 2027 Student Research Workshop**, long-paper
track (8 pages of content). Read [`README.md`](README.md) for the project overview and
[`REPRODUCE.md`](REPRODUCE.md) for the runnable steps.

---

## Repository Architecture

```
.
├── README.md                  Project overview
├── REPRODUCE.md               Step-by-step reproduction guide
├── AGENTS.md                  This file
│
├── submission/                **The submission package. One paper, one place.**
│   ├── paper/                 Canonical LaTeX source (main.tex) + compiled main.pdf
│   ├── artifacts/             Claim-to-evidence documentation
│   └── supplementary/         Cross-model confirmatory protocol
│
├── triadic-gdn-inference/     **All code, experiments, and raw results**
│   ├── scripts/               Runnable entry points (123 files)
│   ├── src/                   Triton kernels, model adapters, static state arena
│   ├── tests/                 pytest suite
│   ├── results/               Experiment JSON, logs, manifests (immutable when hashed)
│   ├── checkpoints/           Model weights (gitignored)
│   ├── docs/                  Architecture design specs
│   └── third_party/           Vendored upstream — read-only
│
├── protocols/                 Pre-registered protocols; **inputs** to the gate scripts
└── archive/                   Everything historical or internal. Not part of the submission.
    ├── internal/acl-zh/       Chinese translation of the paper
    ├── internal/research/     Writing-style corpus and templates
    └── planning/ status/ experiments/ audits/ 48h-window/ misc-scripts/ paper-history/
```

There is exactly **one** copy of the paper in use: `submission/paper/`. The earlier `paper/`,
`paper-new/`, `acl-zh/`, and `research/` trees were **moved, not deleted** — they are
preserved intact under `archive/`. Do not edit them and do not recreate them at the root;
edit `submission/paper/main.tex` in place.

---

## Critical Constraints

1. **The paper lives only in `submission/paper/`.** Compile there with
   `pdflatex → bibtex → pdflatex → pdflatex`. `acl.sty` is vendored; do not download it.

2. **Red lines were in the old draft.** The claim rules that governed the pre-SOAR paper are
   now historical: `archive/paper-history/PAPER_DRAFT.md`. Current claim boundaries are the
   paper's `\section*{Limitations}` plus
   `submission/artifacts/TRACEABILITY_REPORT.md`.

3. **Frozen artifacts are immutable.** Files under `triadic-gdn-inference/results/` whose
   SHA256 appears in a manifest must not be overwritten. New results get new run IDs. Most
   scripts refuse to overwrite `--out`; **`benchmark_operator.py` and
   `prepare_datasets.py` do not** — always pass an explicit output path.

4. **`TRITON_DEFAULT_FP_FUSION=0` is mandatory.** Triton 3.9 defaults FP fusion on. Most GPU
   scripts `raise SystemExit` at import if the variable is unset. Set it before every run.

5. **Hardware is constrained.** SM86 only (reference RTX 3050 Ti, 4 GiB); Python 3.12,
   torch 2.14.1+cu130, triton 3.9.0; Windows 11. `pytest` asserts compute capability `(8, 6)`
   and fails on A100/H100/RTX 40-series.

6. **One GPU experiment at a time.** Concurrent load has already caused two quarantined runs
   (first P3, and the v5 Phase III confirmatory). Quarantine lists live in
   `triadic-gdn-inference/results/manifests/phase_iii_*_manifest_v*.json`.

7. **Never edit `third_party/`.** FLA, TriadicLinearAttention, and cute-triadic-gdn are
   vendored. Patch behaviour through the adapters in `src/models/`.

8. **Do not compose headline numbers.** 4.774x, 2.621x, 2.782x, 1.809x and the operator-to-model
   ratios come from different models and protocols.

9. **Large files are not in Git.** Weights (`*.safetensors`), datasets (`data/`), and golden
   tensors (`results/correctness/*.pt`) are gitignored and referenced by SHA256. See
   `submission/artifacts/PHASE_II_ARTIFACT_INDEX.md`.

---

## Common Tasks

| Task | Command |
|------|---------|
| Rebuild the paper | `cd submission/paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex` |
| Check all citations resolve | see the snippet in [`submission/README.md`](submission/README.md) |
| Run the test suite | `export TRITON_DEFAULT_FP_FUSION=0 && pytest triadic-gdn-inference/tests/ -v` |
| Run only CPU-safe tests | `pytest triadic-gdn-inference/tests/ -v -k "not fused and not two_pass and not ablation_params and not minimal_triton"` |
| Prepare data | `python triadic-gdn-inference/scripts/prepare_datasets.py --smoke` |
| Verify data | `python triadic-gdn-inference/scripts/verify_datasets.py` |
| Verify a checkpoint | `python triadic-gdn-inference/scripts/_g1b_verify_download.py` (run from repo root) |
| Reproduce a headline number | [`REPRODUCE.md`](REPRODUCE.md) §6-§8 |
| Check a paper claim | [`submission/artifacts/TRACEABILITY_REPORT.md`](submission/artifacts/TRACEABILITY_REPORT.md) |

---

## Subdirectory AGENTS.md Files

| Path | Focus |
|------|-------|
| `submission/AGENTS.md` | Submission package overview and compilation |
| `submission/paper/AGENTS.md` | Canonical LaTeX source, compilation sequence |
| `submission/paper/figures/AGENTS.md` | TikZ figure sources |
| `submission/artifacts/AGENTS.md` | Evidence documents and traceability |
| `submission/supplementary/AGENTS.md` | Supplementary protocol build |
| `triadic-gdn-inference/AGENTS.md` | Codebase overview, env, scripts, tests |
| `triadic-gdn-inference/checkpoints/AGENTS.md` | Weights, download, SHA256 verification |
| `triadic-gdn-inference/results/AGENTS.md` | Experiment outputs, manifests, immutability |
| `triadic-gdn-inference/scripts/AGENTS.md` | Entry points, CLI flags, conventions |
| `triadic-gdn-inference/src/AGENTS.md` | Adapters, kernels, reference oracles |
| `triadic-gdn-inference/src/kernels/AGENTS.md` | Triton kernels (fused decode, two-pass, fused conv) |
| `triadic-gdn-inference/src/models/AGENTS.md` | Architecture adapters, static state arena |
| `triadic-gdn-inference/src/reference/AGENTS.md` | FLA semantic correctness oracle |
| `triadic-gdn-inference/tests/AGENTS.md` | pytest suite, CUDA requirements, markers |
| `triadic-gdn-inference/docs/AGENTS.md` | Inference optimization and arena specs |
| `archive/internal/research/AGENTS.md` | Writing-style corpus and templates |
| `archive/internal/acl-zh/AGENTS.md` | Chinese translation and HTML/PDF rendering |
| `archive/audits/audit/AGENTS.md` | Five-role audit reports (historical) |
| `archive/audits/reviews/AGENTS.md` | Signed review rounds (historical) |
| `archive/48h-window/logs/AGENTS.md` | Sealed 48h-window logs (historical) |

---

## Working In The Archive

`archive/` is history. Do not cite it as current evidence and do not "fix" its stale paths —
its documents describe the layout as it existed when they were written. Four archived
documents contain irreversibly damaged characters (U+FFFD); see
[`archive/README.md`](archive/README.md).

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
