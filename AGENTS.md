# AGENTS.md — Root Index

**Purpose**: Master index for this repository. Each subdirectory has its own `AGENTS.md` with folder-specific guidance. This file explains the repo architecture and how the pieces relate.

---

## Repository Architecture

```
D:\experiment-tzh/
├── AGENTS.md                          ← this file (root index)
├── PAPER_DRAFT.md                     ← single source of truth for paper claims & red lines
├── EXPERIMENT_LOG.md                  ← chronological experiment ledger (E0–E23, OPT-3/4)
├── RESEARCH_STATUS.md                 ← current state of all experiments and boundaries
├── FINAL_STATUS.md                    ← submission readiness checklist
├── PHASE_II_PLAN.md                   ← Phase II research plan (A/B/C directions)
├── PHASE_II_EXECUTION_CONTINGENCY_PLAN.md ← Phase II failure playbook
├── ARTIFACT_PACKAGE.md                ← artifact packaging and reproducibility commands
├── ACL_SUBMISSION_PLAN.md             ← ACL submission workflow
│
├── triadic-gdn-inference/             ← **main code + experiments + results**
│   ├── AGENTS.md                      ← code/experiment guide
│   ├── checkpoints/                   ← model weights (see AGENTS.md for large-file policy)
│   ├── data/                          ← generated/quality datasets (gitignored, regenerated)
│   ├── results/                       ← all experiment outputs (JSON, logs, manifests)
│   ├── scripts/                       ← runnable experiment scripts (entry points)
│   ├── src/                           ← source code (adapters, kernels, reference)
│   ├── tests/                         ← pytest suite
│   └── third_party/                   ← vendored upstream (FLA, TriadicLinearAttention, cute-triadic-gdn)
│
├── submission/                        ← **ACL submission package**
│   ├── AGENTS.md                      ← submission guide
│   ├── paper/                         ← compiled PDF + LaTeX source + bib
│   └── artifacts/                     ← evidence docs, summaries, indexes for reviewers
│
├── paper/                             ← **working copy of paper** (not submission-ready)
│   ├── main.tex                       ← working LaTeX source
│   ├── acl.bib                        ← working bibliography
│   ├── ADDITIONAL_RESEARCH_20261202.md← additional research notes
│   └── ARTIFACT_DECLARATION.md        ← artifact mapping for reviewers
│
├── reviews/                           ← **five-role audit reports**
│   └── *.md                           ← code audit, experiment audit, data audit, etc.
│
└── audit/                             ← **audit working files** (if present)
    └── *.md / *.json                  ← audit checklists, signed-off verdicts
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
| `triadic-gdn-inference/AGENTS.md` | Code layout, adapters, kernels, scripts, results, tests, env |
| `submission/AGENTS.md` | ACL package structure, compilation, artifact docs |
| `paper/AGENTS.md` | Working paper copy vs submission copy |
| `reviews/AGENTS.md` | Audit report conventions and signing |
| `checkpoints/AGENTS.md` | Model weights, download, SHA256 verification |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
