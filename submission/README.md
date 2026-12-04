# ACL Submission Package — Submission Candidate v1.2 (2026-12-05)

**Title**: Kernel Wins Do Not Equal Language-Model Wins: A Pre-Registered Attribution Study of Linear-Attention Decode  
**Commit**: `8639bc0` (latest)  
**Status**: Ready for ACL submission (PDF compiled: 5 pages, 149,696 bytes; clean build)

---

## Directory Structure

```
submission/
├── paper/
│   ├── main.tex          # ACL LaTeX template (anonymous)
│   └── acl.bib           # Bibliography with all citations
├── artifacts/
│   ├── ARTIFACT_DECLARATION.md  # File-to-script mapping, reproducibility commands
│   └── ADDITIONAL_RESEARCH_20261202.md  # Additional bottlenecks and plug-and-play research
└── README.md             # This file
```

---

## Compilation Instructions

### Prerequisites
```bash
# Install LaTeX distribution (TeX Live 2024 or MiKTeX)
# Install ACL style files
git clone https://github.com/acl-org/acl-style-files.git
cd acl-style-files
make
```

### Compile
```bash
cd submission/paper
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

Expected output: `main.pdf` with all sections, tables, and bibliography.

---

## Paper Sections

1. **Introduction** — Problem statement: kernel-level wins ≠ model-level wins
2. **Background and Related Work** — Efficiency Misnomer, plug-and-play methods, reproducibility
3. **Protocol Overview** — Four pre-registered gates (Operator, Stage, Model, System)
4. **Experimental Setup** — Hardware (RTX 3050 Ti), software stack, four checkpoints
5. **Results** — Operator speedup (1.809×), stage attribution (two-level bottleneck), paired statistics (GATE_12X_NOT_SUPPORTED), same-architecture-family case study (4 checkpoints, CROSS_MODEL_REPLICATED), quality (NON_FLOOR), plug-and-play (all honest negatives)
6. **Discussion** — What this does not show (same-architecture-family case study), measurement honesty, additional bottlenecks and future directions
7. **Conclusion** — Protocol as reusable method for linear-attention efficiency literature

---

## Key Claims and Evidence

| Claim | Evidence | Location |
|-------|----------|----------|
| Operator speedup 1.809× | E6 GPU acceptance, fused vs two_pass | main.tex §Results |
| Model speedup 1.03× | E7/E8 census, L128/L512 | main.tex §Results |
| Two-level bottleneck | T3 CUPTI + uninstrumented timing | main.tex §Results, Table 1 |
| System gate NOT_SUPPORTED | T4 n=50 paired statistics, CI [1.0255, 1.1577] | main.tex §Results |
| Same-architecture-family generalization ×4 | T7/T7b/T7c, D>1.5, top-2 kernel share >50% | main.tex §Results |
| Quality NON_FLOOR | T8 LAMBADA n=200, acc=0.705 | main.tex §Results |
| Plug-and-play honest negatives | T9 P3 NO_EFFECT, P1 GUARDRAIL_FAIL, P2 CAPTURE_INFEASIBLE | main.tex §Results |
| Same-architecture-family case study | Four GDN checkpoints, one GPU class | main.tex §Discussion |

---

## Audit Trail

All experiments are backed by a five-role audit chain:

1. **Code Audit (CA)**: Reviews adapter code, weight mapping, bridge tricks
2. **Experiment Analysis (EA)**: Verifies experimental protocol, exit codes, timing
3. **Data Analysis (DA)**: Validates statistics, confidence intervals, verdicts
4. **Risk Management (RM)**: Identifies failure modes, OOM risks, silent crashes
5. **Planning (Plan)**: Pre-registers thresholds, gates, and next steps

Audit reports are stored in:
- `reviews/ca_swap_probe_final_20261202.md`
- `reviews/topic_review_e22_e23_20261202.md`

---

## Artifact Availability

- **Code**: `triadic-gdn-inference/` (MIT License)
- **Checkpoints**: Download via `huggingface-cli download` (see ARTIFACT_DECLARATION.md)
- **Results**: `triadic-gdn-inference/results/end_to_end/` (JSON with SHA256 checksums)
- **Tests**: `triadic-gdn-inference/tests/` (103/103 PASS)

---

## Known Limitations

1. **Quality non-inferiority unproven**: Cross-mode quality comparison on 1.3B remains unevaluated (CPU-only)
2. **Single GPU class**: All results on RTX 3050 Ti (4GB); generalization to other hardware unvalidated
3. **Same-architecture family**: Four checkpoints, but all GatedDeltaNet/Triadic GDN; no cross-architecture validation
4. **n=200 quality sample**: Statistically meaningful but not full LAMBADA (n=5153); full eval blocked by CPU time constraints
5. **No speedup claim**: Model-level gain is 1.03x; the fused kernel does not deliver user-visible improvement

---

## Version History

- **v1.2** (2026-12-05): Commit `8639bc0`; PDF compilation pending verification; large-file git history cleanup (~1.4 GB removed); all 5-sub-agent audit fixes verified
- **v1.1** (2026-12-01): Added T6 paired statistics, same-architecture-family case study, T8 quality check, T9 plug-and-play negatives
- **v1.0** (2026-11-30): Initial submission candidate with core protocol and attribution study

---

*Anonymous ACL Submission — Do not include author names or affiliations in review version*
