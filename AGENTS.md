# AGENTS.md — Root Index

**Purpose**: Master index for this repository. Each subdirectory has its own `AGENTS.md` with folder-specific guidance. This file explains the repo architecture and how the pieces relate.

---

## Repository Architecture

```
D:\experiment-tzh/
├── AGENTS.md                          ← this file (root index)
├── PAPER_DRAFT.md                     ← single source of truth for paper claims & red lines
├── EXPERIMENT_LOG.md                  ← chronological experiment ledger (E0–E23, OPT-3/4, E28-E36)
├── RESEARCH_STATUS.md                 ← current state of all experiments and boundaries
├── FINAL_STATUS.md                    ← submission readiness checklist
├── PHASE_II_PLAN.md                   ← Phase II research plan (A/B/C directions)
├── PHASE_II_EXECUTION_CONTINGENCY_PLAN.md ← Phase II failure playbook
├── ARTIFACT_PACKAGE.md                ← artifact packaging and reproducibility commands
├── ACL_SUBMISSION_PLAN.md             ← ACL submission workflow
│
├── submission/                        ← **ACL submission package**
│   ├── AGENTS.md                      ← submission guide
│   ├── paper/                         ← compiled PDF + LaTeX source + bib (has AGENTS.md)
│   ├── artifacts/                     ← evidence docs, summaries, indexes for reviewers (has AGENTS.md)
│   └── supplementary/                 ← supplementary protocols and PDFs (has AGENTS.md)
│
├── paper/                             ← **working copy of paper** (has AGENTS.md)
│   ├── main.tex                       ← working LaTeX source
│   ├── acl.bib                        ← working bibliography
│   ├── figures/                       ← working figures (has AGENTS.md)
│   └── supplementary/                 ← working supplementary (has AGENTS.md)
│
├── paper-new/                         ← **StateArena ACL 2027 draft rewrite** (has AGENTS.md)
│   ├── main.tex                       ← 10-page StateArena ACL draft (clean pdflatex)
│   ├── references.bib                 ← merged 87-entry bibliography
│   └── audit_*.md                     ← 58-round English rewrite audit ledger
│
├── acl-zh/                            ← **Chinese translations and previews** (has AGENTS.md)
│   ├── paper-zh.html / paper-zh.pdf   ← rendered Chinese full-paper artifacts
│   └── audit_*.md                     ← 42-round Chinese rewrite audit ledger
│
├── research/                          ← **ACL empirical corpus & writing research** (has AGENTS.md)
│   ├── ACL_100_WRITING_STYLE.md       ← 100 ACL papers analysis & 5-paragraph Intro model
│   └── EXEMPLARS_ACL_FAMILY.md        ← award-winning rhythm and phrasing patterns
│
├── audit/                             ← **audit working files** (has AGENTS.md)
│   └── *.md / *.json                  ← audit checklists, signed-off verdicts
│
├── reviews/                           ← **five-role audit reports** (has AGENTS.md)
│   └── *.md                           ← code audit, experiment audit, data audit, etc.
│
├── checkpoints/                       ← **model weights directory** (has AGENTS.md)
├── logs/                              ← **execution and 48h sealed logs** (has AGENTS.md)
│
└── triadic-gdn-inference/             ← **main code + experiments + results** (has AGENTS.md)
    ├── checkpoints/                   ← model weights (see AGENTS.md)
    ├── data/                          ← generated/quality datasets (gitignored, has AGENTS.md)
    ├── docs/                          ← architecture design specs (has AGENTS.md)
    ├── results/                       ← all experiment outputs (JSON, logs, manifests, has AGENTS.md)
    ├── scripts/                       ← runnable experiment scripts (entry points, has AGENTS.md)
    ├── src/                           ← source code (has AGENTS.md)
    │   ├── kernels/                   ← Triton fused & baseline kernels (has AGENTS.md)
    │   ├── models/                    ← adapters, static state arena (has AGENTS.md)
    │   └── reference/                 ← FLA verification oracle (has AGENTS.md)
    ├── tests/                         ← pytest suite (has AGENTS.md)
    └── third_party/                   ← vendored upstream (has AGENTS.md)
        ├── flash-linear-attention/    ← FLA library (has AGENTS.md)
        ├── cute-triadic-gdn/          ← CuTe/Triton training kernels (has AGENTS.md)
        └── TriadicLinearAttention/    ← reference model implementation (has AGENTS.md)
```

---

## Key Directory Relationships

| Directory | What it contains | How it relates to others |
|-----------|------------------|-------------------------|
| `triadic-gdn-inference/` | All code, experiments, results | Source of truth for all numeric claims; feeds `submission/artifacts/` and `PAPER_DRAFT.md` |
| `submission/` | ACL-ready package | Must be compilable as-is; `paper/` is working copy, not submission-ready |
| `paper/` | Working LaTeX + notes | Syncs critical changes to `submission/paper/` before compilation |
| `reviews/` | Audit reports | Each audit signs off on artifacts in `triadic-gdn-inference/results/` |
| `checkpoints/` | Model weights | Large files gitignored; see `triadic-gdn-inference/AGENTS.md` for download/verify policy |

---

## Critical Constraints (Read These First)

1. **Red lines are in `PAPER_DRAFT.md`** — the 8 mandatory red lines govern every claim in `submission/paper/main.tex`. Do not weaken them.
2. **Frozen artifacts are immutable** — files under `triadic-gdn-inference/results/` with SHA256 in `golden_manifest.json` must not be overwritten. New results get new run IDs.
3. **Large files (>100MB) are not in Git** — checkpoints and bundles are referenced by SHA256 + HuggingFace URL in `PHASE_II_ARTIFACT_INDEX.md`.
4. **Five-role audit chain** — every experiment needs CA → EA → RM → DA → Plan sign-off. See `reviews/` for prior patterns.
5. **Windows + conda `exp` environment** — GPU runs require `conda activate exp` with `torch 2.14.1+cu130`, `triton`, `TRITON_DEFAULT_FP_FUSION=0`.
6. **Git history was rewritten** — HEAD is `c3357b5`; large files were purged in `8639bc0`. Do not re-add >100MB files.

---

## Common Tasks

| Task | Command / Location |
|------|-------------------|
| Run smoke tests | `conda activate exp && cd triadic-gdn-inference && pytest tests/ -m smoke` |
| Run full test suite | `conda activate exp && cd triadic-gdn-inference && pytest tests/` |
| Compile ACL paper | `cd submission/paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex` |
| Create environment manifest | `conda activate exp && python triadic-gdn-inference/scripts/create_env_manifest.py` |
| Download datasets | See `triadic-gdn-inference/scripts/download_*.py` and `prepare_datasets.py` |
| Verify large file integrity | `sha256sum <file>` against values in `submission/artifacts/PHASE_II_ARTIFACT_INDEX.md` |

---

## Subdirectory AGENTS.md Files

| Path | Focus |
|------|-------|
| `submission/AGENTS.md` | ACL submission package overview, compilation, artifact links |
| `submission/paper/AGENTS.md` | Canonical ACL LaTeX source (`main.tex`), compilation flags |
| `submission/artifacts/AGENTS.md` | Audit evidence files, traceability reports |
| `submission/supplementary/AGENTS.md` | Protocol appendices and supplementary materials |
| `paper/AGENTS.md` | Working paper copy vs submission copy, sync checklist |
| `paper/figures/AGENTS.md` | TikZ sources, figures, and plots |
| `paper/supplementary/AGENTS.md` | Working supplementary source |
| `paper-new/AGENTS.md` | StateArena ACL 2027 draft, 10-page layout, audit ledger |
| `acl-zh/AGENTS.md` | Chinese translation, HTML/PDF rendering, ref mapping |
| `research/AGENTS.md` | ACL 100-paper corpus metrics, writing style templates |
| `audit/AGENTS.md` | Audit working files, checklists, role scratchpads |
| `reviews/AGENTS.md` | Signed-off five-role audit reports (immutable) |
| `checkpoints/AGENTS.md` | Model weights, download procedures, SHA256 verification |
| `logs/AGENTS.md` | Log files, 48h sealed ledgers |
| `triadic-gdn-inference/AGENTS.md` | Main codebase overview, env setup, scripts, tests |
| `triadic-gdn-inference/data/AGENTS.md` | Generated/downloaded datasets, regeneration commands |
| `triadic-gdn-inference/docs/AGENTS.md` | Inference optimization and static state arena specs |
| `triadic-gdn-inference/results/AGENTS.md` | Experiment JSON outputs, golden manifests, immutability |
| `triadic-gdn-inference/scripts/AGENTS.md` | Runnable entrypoints, benchmark scripts, CLI flags |
| `triadic-gdn-inference/src/AGENTS.md` | Model adapters, kernel wrappers, reference oracles |
| `triadic-gdn-inference/src/kernels/AGENTS.md` | Custom Triton kernels (fused decode, two-pass, fused conv) |
| `triadic-gdn-inference/src/models/AGENTS.md` | Architecture adapters, static state arena implementations |
| `triadic-gdn-inference/src/reference/AGENTS.md` | FLA semantic correctness oracle |
| `triadic-gdn-inference/tests/AGENTS.md` | Pytest test suite, smoke tests, CUDA requirements |
| `triadic-gdn-inference/third_party/AGENTS.md` | Vendored repositories policy |
| `triadic-gdn-inference/third_party/flash-linear-attention/AGENTS.md` | Flash-Linear-Attention library guidance |
| `triadic-gdn-inference/third_party/cute-triadic-gdn/AGENTS.md` | CuTe training kernels notes |
| `triadic-gdn-inference/third_party/TriadicLinearAttention/AGENTS.md` | Triadic architecture reference notes |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
