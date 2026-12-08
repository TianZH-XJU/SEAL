# ACL Submission Package - Submission Candidate v2.4 (2026-12-09)

**Title**: Kernel Wins Do Not Equal Language-Model Wins: A Pre-Registered Attribution Study of Linear-Attention Decode  
**Commit**: `5619e29` (PDF build; pre-tag v2.4)  
**Status**: E28/E29/P6-v5 complete; E30 exploratory closed after a five-agent group audit (all five remediation rechecks PASS). P3 idle rerun 5.395x CI [5.313, 5.482]. P4 conv 2.93x kernel. P5 v4/v5 1.114x/1.115x. P6-v5 aligned confirmatory (five-role SIGN): **4.774x [4.603, 4.940]**, full-state 5/5, `SYSTEM_GATE_SUPPORTED`; P6-v4 4.838x remains historical for its legacy protocol. E30: cross-model operator/session evidence; INT8 Direction C stopped at the pre-registered logit-drift gate; no paper claim. v1.9 submitted PDF: 6 pages, 157,088 B, SHA256 `14552EA4...`.

**ACL package audit v2.4 five-role SIGN** (CA/EA/DA/RM/NP; repository/PDF PASS; external OpenReview actions remain).

**Phase III (E35, five-role SIGN)**: GDN-340M 2.621x [2.594, 2.650] and Kestrel 2.782x [2.748, 2.817] decode TPOT; PDF 7 pages, 173,524 B, SHA256 `22ACA0E4...` (ACL 2027 review mode, line numbers, Limitations section; supplementary `phase_iii_protocol.pdf` 2 pages, 83,328 B, SHA256 `1CF67CD6...`).

---

## Directory Structure

```
submission/
������ paper/
??  ������ main.tex          # ACL LaTeX template (anonymous)
??  ������ acl.bib           # Bibliography with all citations
������ artifacts/
??  ������ ARTIFACT_DECLARATION.md  # File-to-script mapping, reproducibility commands
??  ������ ADDITIONAL_RESEARCH_20261202.md  # Additional bottlenecks and plug-and-play research
??  ������ TRACEABILITY_REPORT.md  # Claim-by-claim traceability to audited artifacts
??  ������ CROSS_MODEL_REPLICATION_SUMMARY.md  # Three-of-Four checkpoint generalization evidence
??  ������ E6_EVIDENCE.md    # 1.809�� operator speedup traceability
??  ������ E13_RECURRENT_SHARE.md  # Recurrent TPOT share documentation
??  ������ E21_NLL_GATE_GDN340M.md  # GDN 340M NLL floor gate documentation
������ README.md             # This file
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
5. **Results** - Operator speedup (1.809x), stage attribution (two-level bottleneck), paired statistics (GATE_12X_NOT_SUPPORTED for kernel-only), same-architecture-family case study (3 of 4 checkpoints, CROSS_MODEL_REPLICATED), CUDA Graph P3 (5.395x local), P4 conv fusion (2.93x kernel), P6-v5 runtime stack (4.774x decode TPOT, SYSTEM_GATE_SUPPORTED)
6. **Discussion** ??What this does not show (same-architecture-family case study), measurement honesty, additional bottlenecks and future directions
7. **Conclusion** ??Protocol as reusable method for linear-attention efficiency literature

---

## Key Claims and Evidence

| Claim | Evidence | Location |
|-------|----------|----------|
| Operator speedup 1.809�� | E6 GPU acceptance, fused vs two_pass | main.tex ��Results |
| Model speedup 1.03�� | E7/E8 census, L128/L512 | main.tex ��Results |
| Two-level bottleneck | T3 CUPTI + uninstrumented timing | main.tex ��Results, Table 1 |
| System gate NOT_SUPPORTED | T4 n=50 paired statistics, CI [1.0255, 1.1577] | main.tex ��Results |
| Same-architecture-family generalization ��3 of 4 | T7/T7b/T7c, D>1.5, top-2 kernel share >50% | main.tex ��Results |
| Quality parity (E4) | T8 LAMBADA n=5153, fused vs ref QUALITY_PARITY_WITHIN_CI | main.tex ��Results |
| CUDA Graph TPOT reduction | P3 n=50, 5.395x geo mean, CI [5.313, 5.482], local only | main.tex Results |
| Plug-and-play / runtime | T9 P3 NO_EFFECT, P1 GUARDRAIL_FAIL, P2 CAPTURE_FEASIBLE, P3 TPOT_SPEEDUP_LOCAL_ONLY, P4 conv fusion, P6-v5 SYSTEM_GATE_SUPPORTED | main.tex Results |
| Same-architecture-family case study | Three of four GDN checkpoints, one GPU class | main.tex ��Discussion |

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
4. **CUDA Graph**: P3 local 5.395x single-step; the P6-v5 runtime stack reaches 4.774x end-to-end decode TPOT [4.603, 4.940] and meets the pre-registered 1.2x gate (scoped to E4/RTX 3050 Ti/batch=1; five-role SIGN); P4 conv fusion is 1.07x
5. **No kernel-only system speedup claim**: the Phase I fused-kernel path is 1.03x; the P6 graph-runtime stack is a separate Phase II result and is never composed with the 1.809x/1.03x Phase I numbers

---

## Phase III (paper, E35 five-role SIGN)

Branch `phase-iii-gdn340m` ports the four-arm runtime to a real D=256 GDN-340M checkpoint. WP5 v6 quiet confirmatory: **2.621x decode TPOT [2.594, 2.650]**, median 2.605x [2.564, 2.641], 50/50 correctness, full-state 5/5, gate candidate `SYSTEM_GATE_SUPPORTED`; five-role SIGN (CA/EA/DA/RM/NP). Evidence: `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`; manifest `phase_iii_gdn340m_manifest_v4.json` (29 current, 16 quarantined, 12 superseded). Kestrel WP7: **2.782x [2.748, 2.817]**, 50/50 correctness, full-state 5/5, gate candidate `SYSTEM_GATE_SUPPORTED`, five-role SIGN (CA/EA/DA/RM/NP); evidence `E34_KESTREL_RUNTIME_EVIDENCE.md`, manifest `phase_iii_kestrel_manifest_v1.json`. Phase III is now in the paper draft (abstract, T9 transfer bullet, conclusion/limitations) under red-line amendment E35; E35 is five-role SIGN (CA/EA/DA/RM/NP); the Phase III claim is active. PDF: 7 pages, 173,524 B, SHA256 `22ACA0E4...`; supplementary 2 pages, 83,328 B, SHA256 `1CF67CD6...`. E36 real-text request (exploratory): 1.007-1.059x at 16 tokens, 1.056-1.386x at 128 tokens; prefill-bound.

---

## Version History

- **v2.4** (2026-12-09): ACL 2027 submission formatting (review mode, line numbers, required Limitations section), E4 metric label corrected to geometric mean with conventional median 4.834x, supplementary Phase III protocol PDF; PDF 7 pages, 173,524 B, SHA256 22ACA0E4...; supplementary 2 pages, 83,328 B, SHA256 1CF67CD6...
- **v2.2** (2026-12-09): Phase III E35 paper integration (GDN-340M 2.621x, Kestrel 2.782x, five-role SIGN); PDF 7 pages, 158,418 B, SHA256 BAA7712A...
- **v1.9** (2026-12-08): P6-v5 protocol-corrected confirmatory (127-token prefill + 128th token first decode; 4.774x [4.603, 4.940], full-state 5/5, five-role SIGN); paper updated from v4 4.838x to v5 4.774x; PDF 6 pages, 157,088 B, SHA 14552EA4...
- **v1.8** (2026-12-08): Five-agent group audit of E30 (cross-model conv/head_dim, session stats, INT8 GEMV, NLL/graph, process/provenance): no CRITICAL/HIGH; 7 MEDIUM fixes applied (per-instance head_dim, fail-closed analysis, metadata/t-CI, artifact status sidecar, provenance HEAD/hash representation, post-sign addenda, FINAL_STATUS checklist). E30 remains exploratory; Direction C STOPPED; no paper claim.
- **v1.7** (2026-12-08): E30 exploratory closed with five-role SIGN (cross-model conv 2.91x exact at C=3072; adapter session n=6 preliminary 1.079x/1.039x; INT8 lm_head 1.75x; NLL +0.00068 nats; logit drift 0.00556 > 1e-3 -> Direction C STOPPED; no paper claim). P6 five-role SIGN reflected in the status header.
- **v1.6** (2026-12-08): P6-v4 confirmatory (graph runtime 4.838x decode TPOT [4.647, 5.024], `SYSTEM_GATE_SUPPORTED`, 50/50 graph-vs-eager correctness); P3 idle 5.395x; P5 v4/v5; manifest n=19; five-role P6 sign-off complete (DA/EA/RM/NP/CA SIGN); final PDF 6 pages, 156,842 B, SHA A8B7160B...
- **v1.5** (2026-12-08): E28 correction (decode-step + arena dtype bugs fixed); P3 5.395x idle rerun; P4 conv 2.93x; P5 v4/v5
- **v1.4** (2026-12-05): Commit `6034e08`; E27 closure round: graph replay correctness FAIL on SM86 disclosed as honest negative; P3 T9 updated to `GRAPH_REPLAY_CORRECTNESS_FAIL`; Kimi/KLA citations added; paper compiles cleanly (6 pages, 154,112 bytes); EA report rewrite pending
- **v1.3** (2026-12-05): Commit `8639bc0`; P3 TPOT 5.47�� (CI [5.35, 5.59]) integrated; quality parity audit complete (CA/EA/DA PASS); 6-page PDF clean build; traceability report updated to 28 claims
- **v1.1** (2026-12-01): Added T6 paired statistics, same-architecture-family case study, T8 quality check, T9 plug-and-play negatives
- **v1.0** (2026-11-30): Initial submission candidate with core protocol and attribution study

---

*Anonymous ACL Submission ??Do not include author names or affiliations in review version*
