# ACL Submission Package ??Submission Candidate v1.5 (2026-12-06)

**Title**: Kernel Wins Do Not Equal Language-Model Wins: A Pre-Registered Attribution Study of Linear-Attention Decode  
**Commit**: `d25a35b` (latest)  
**Status**: E27 closure round v2: state alignment bug fixed; graph replay correctness FAIL confirmed with fair comparison (rel_l2 0.19®C1.63); paper compiles cleanly (6 pages, ~154 KB); five-role v2 audit complete.

---

## Directory Structure

```
submission/
©¿©§©§ paper/
??  ©¿©§©§ main.tex          # ACL LaTeX template (anonymous)
??  ©∏©§©§ acl.bib           # Bibliography with all citations
©¿©§©§ artifacts/
??  ©¿©§©§ ARTIFACT_DECLARATION.md  # File-to-script mapping, reproducibility commands
??  ©¿©§©§ ADDITIONAL_RESEARCH_20261202.md  # Additional bottlenecks and plug-and-play research
??  ©¿©§©§ TRACEABILITY_REPORT.md  # Claim-by-claim traceability to audited artifacts
??  ©¿©§©§ CROSS_MODEL_REPLICATION_SUMMARY.md  # Three-of-Four checkpoint generalization evidence
??  ©¿©§©§ E6_EVIDENCE.md    # 1.809°¡ operator speedup traceability
??  ©¿©§©§ E13_RECURRENT_SHARE.md  # Recurrent TPOT share documentation
??  ©∏©§©§ E21_NLL_GATE_GDN340M.md  # GDN 340M NLL floor gate documentation
©∏©§©§ README.md             # This file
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
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

Expected output: `main.pdf` with all sections, tables, and bibliography.

---

## Paper Sections

1. **Introduction** ??Problem statement: kernel-level wins ??model-level wins
2. **Background and Related Work** ??Efficiency Misnomer, plug-and-play methods, reproducibility
3. **Protocol Overview** ??Four pre-registered gates (Operator, Stage, Model, System)
4. **Experimental Setup** ??Hardware (RTX 3050 Ti), software stack, three of four checkpoints
5. **Results** ??Operator speedup (1.809°¡), stage attribution (two-level bottleneck), paired statistics (GATE_12X_NOT_SUPPORTED), same-architecture-family case study (3 of 4 checkpoints, CROSS_MODEL_REPLICATED), quality (statistical parity at model floor), CUDA Graph capture (graph replay correctness FAIL on SM86; 5.477°¡ local timing preserved as honest negative), plug-and-play (all honest negatives)
6. **Discussion** ??What this does not show (same-architecture-family case study), measurement honesty, additional bottlenecks and future directions
7. **Conclusion** ??Protocol as reusable method for linear-attention efficiency literature

---

## Key Claims and Evidence

| Claim | Evidence | Location |
|-------|----------|----------|
| Operator speedup 1.809°¡ | E6 GPU acceptance, fused vs two_pass | main.tex °ÏResults |
| Model speedup 1.03°¡ | E7/E8 census, L128/L512 | main.tex °ÏResults |
| Two-level bottleneck | T3 CUPTI + uninstrumented timing | main.tex °ÏResults, Table 1 |
| System gate NOT_SUPPORTED | T4 n=50 paired statistics, CI [1.0255, 1.1577] | main.tex °ÏResults |
| Same-architecture-family generalization °¡3 of 4 | T7/T7b/T7c, D>1.5, top-2 kernel share >50% | main.tex °ÏResults |
| Quality parity (E4) | T8 LAMBADA n=5153, fused vs ref QUALITY_PARITY_WITHIN_CI | main.tex °ÏResults |
| CUDA Graph TPOT reduction | P3 n=50, 5.47°¡ geo mean, CI [5.35, 5.59], local only | main.tex °ÏResults |
| Plug-and-play honest negatives | T9 P3 NO_EFFECT, P1 GUARDRAIL_FAIL, P2 CAPTURE_FEASIBLE but P3 GRAPH_REPLAY_CORRECTNESS_FAIL (honest negative) | main.tex °ÏResults |
| Same-architecture-family case study | Three of four GDN checkpoints, one GPU class | main.tex °ÏDiscussion |

---

## Audit Trail

All experiments are backed by a five-role audit chain:

1. **Code Audit (CA)**: Reviews adapter code, weight mapping, bridge tricks
2. **Experiment Analysis (EA)**: Verifies experimental protocol, exit codes, timing
3. **Data Analysis (DA)**: Validates statistics, confidence intervals, verdicts
4. **Risk Management (RM)**: Identifies failure modes, OOM risks, silent crashes
5. **Planning (Plan)**: Pre-registers thresholds, gates, and next steps

Audit reports are stored in:
- `triadic-gdn-inference/results/audit/`
- `triadic-gdn-inference/results/research/`
- `reviews/`

---

## Artifact Availability

- **Code**: `triadic-gdn-inference/` (MIT License)
- **Checkpoints**: Download via `huggingface-cli download` (see ARTIFACT_DECLARATION.md)
- **Results**: `triadic-gdn-inference/results/end_to_end/` (JSON with SHA256 checksums)
- **Tests**: `triadic-gdn-inference/tests/` (103/103 PASS)

---

## Known Limitations

1. **Quality non-inferiority unproven**: Cross-mode quality comparison on E4 demonstrates statistical parity, but model sits at floor (LAMBADA 4.5% EM, RULER 0.0% EM); non-inferiority explicitly not claimed
2. **Single GPU class**: All results on RTX 3050 Ti (4GB); generalization to other hardware unvalidated
3. **Same-architecture family**: Three of four checkpoints, but all GatedDeltaNet/Triadic GDN; no cross-architecture validation
4. **CUDA Graph local gain only**: 5.47°¡ single-step TPOT reduction does not translate to system-level speedup due to replicated two-level bottleneck
5. **No system-level speedup claim**: Model-level gain is 1.03°¡; the fused kernel does not deliver user-visible improvement

---

## Version History

- **v1.4** (2026-12-05): Commit `6034e08`; E27 closure round: graph replay correctness FAIL on SM86 disclosed as honest negative; P3 T9 updated to `GRAPH_REPLAY_CORRECTNESS_FAIL`; Kimi/KLA citations added; paper compiles cleanly (6 pages, 154,112 bytes); EA report rewrite pending
- **v1.3** (2026-12-05): Commit `8639bc0`; P3 TPOT 5.47°¡ (CI [5.35, 5.59]) integrated; quality parity audit complete (CA/EA/DA PASS); 6-page PDF clean build; traceability report updated to 28 claims
- **v1.1** (2026-12-01): Added T6 paired statistics, same-architecture-family case study, T8 quality check, T9 plug-and-play negatives
- **v1.0** (2026-11-30): Initial submission candidate with core protocol and attribution study

---

*Anonymous ACL Submission ??Do not include author names or affiliations in review version*

