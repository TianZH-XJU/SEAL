# Artifact Declaration — Submission Candidate

**Version**: v2.4 (2026-12-09)  
**Commit**: `5619e29` (PDF build)  
**Package PDF**: 7 pages, 173,524 B, SHA256 `22ACA0E4...`; supplementary 2 pages, 83,328 B, SHA256 `1CF67CD6...`  
**License**: Research-use only; no redistribution of model weights  
**Artifact availability**: artifact documentation is included in the submission package; no external URL is required for review.

---

## 1. File-to-Script Mapping

### Core Protocol Implementation

| File | Purpose | Invocation |
|------|---------|------------|
| `triadic-gdn-inference/src/models/gdn1300m_adapter.py` | G1B 1.3B adapter with all bridge tricks (T7-T10) | `import gdn1300m_adapter as g1b` |
| `triadic-gdn-inference/src/models/gdn340m_adapter.py` | 340M adapter with TIED_COPY support | `import gdn340m_adapter as g340` |
| `triadic-gdn-inference/scripts/run_g1b_acceptance.py` | GPU acceptance runner (fused + two_pass) | `python run_g1b_acceptance.py --device cuda` |
| `triadic-gdn-inference/scripts/run_g1b_cross_model_acceptance.py` | Same-architecture-family acceptance (340M + Kestrel) | `python run_g1b_cross_model_acceptance.py --ckpt <path>` |
| `triadic-gdn-inference/scripts/run_g1b_quality_eval.py` | LAMBADA quality evaluation | `python run_g1b_quality_eval.py --device cpu --n 200` |
| `triadic-gdn-inference/scripts/run_g1b_nll_gate.py` | NLL floor gate (WikiText2) | `python run_g1b_nll_gate.py --device cpu` |
| `triadic-gdn-inference/tests/test_gdn1300m_adapter.py` | 103 unit tests for adapter | `pytest triadic-gdn-inference/tests/ -v` |


### Phase II Runtime Implementation (E28/E29)

| File | Purpose | Invocation |
|------|---------|------------|
| `triadic-gdn-inference/scripts/p3_tpot_measurement.py` | 50-seed single-step TPOT measurement (idle-GPU gate) | `python p3_tpot_measurement.py --seeds 50` |
| `triadic-gdn-inference/scripts/p4_fused_conv_experiment.py` | Fused short-conv kernel correctness + microbench | `python p4_fused_conv_experiment.py` |
| `triadic-gdn-inference/scripts/p5_three_way_validation.py` | Two-pass vs fused vs fused_conv, 50 seeds | `python p5_three_way_validation.py --seeds 50` |
| `triadic-gdn-inference/scripts/p6_end_to_end_system.py` | Four-arm end-to-end runtime (prefill + 16 greedy tokens) | `python p6_end_to_end_system.py --seeds 50` |
| `triadic-gdn-inference/scripts/p6_gate_derivation.py` | Pre-registered gate derivation and verdict | `python p6_gate_derivation.py` |

### Pre-Registered Experiment Plans

| File | Purpose |
|------|---------|
| `G1B_COMMUNITY_PLAN.md` | G1B community checkpoint protocol (pre-registered thresholds, acceptance criteria) |
| `archive/audits/reviews/ca_swap_probe_final_20261202.md` | CA diff review for swap-probe fix |
| `archive/audits/reviews/topic_review_e22_e23_20261202.md` | Topic deviation audit for E22/E23 |

### Results Directory

All results are stored in `triadic-gdn-inference/results/end_to_end/`:

| Result File | Experiment | Key Finding |
|-------------|------------|-------------|
| `cross_model_replication_summary.json` | Cross-model replication (E19/E22/E23) | D-ratios + correctness sources for E4/gdn340m/1.3B/Kestrel |
| `g1q_nll_gate_gdn340m.json` | E21 GDN 340M NLL gate | ABORT_FLOOR (NLL=9.571 > 9.5); matrix aborted |
| `g1b_accept_final_twopass_20261202T0521/` | 1.3B GPU acceptance | fused/two_pass PASS (path to be confirmed on runner machine) |
| `g1b_cross_model_340m_cpu.json` | 340M same-architecture-family case study | PASS (fused: 2.76e-6, two_pass: 2.76e-6) |
| `g1b_cross_model_340m_kestrel_cpu.json` | Kestrel same-architecture-family case study | PASS (fused: 2.81e-6, two_pass: 2.81e-6) |
| `g1b_quality_eval_repro5.json` | Quality eval n=200 | NON_FLOOR (acc=0.705) |
| `nll_gate_g1b_official_cpu.json` | NLL gate | PASS (NLL=2.52 << 9.5) |
| `formal_t3_summary.json` | T3 mechanism | Two-level bottleneck confirmed |
| `t4_paired_analysis_r2_L128_n50.json` | T4 statistics (L128) | geo=1.0856, CI [1.0255, 1.1577] (file stored as `t4_paired_analysis_r2_n50.json`) |
| `t4_paired_analysis_r2_L512_n50.json` | T4 statistics | geo=1.0249, CI [0.9779, 1.0823] |


### Phase II Results (E28/E29/E30)

| Result File | Experiment | Key Finding |
|-------------|------------|-------------|
| `phase_ii/p3_tpot/p3_tpot_20261207_222007.json` | P3 idle-GPU TPOT | 5.395x [5.313, 5.482], 50/50, exact |
| `phase_ii/p4_fused_conv/p4_kernel_correctness_20261208_054520_v3.json` | P4 fused short-conv | 18/18 correct (2.58e-08), 2.93x microbench |
| `phase_ii/p5_three_way/p5_full_v4_20261208_065122.json` | P5 three-way | 1.0352x / 1.1136x; conv 1.0757x; 50/50 |
| `phase_ii/p6_end_to_end/p6_full_v4_20261208_081043.json` | P6 v4 confirmatory | 4.8377x [4.6468, 5.0241] decode TPOT; SYSTEM_GATE_SUPPORTED; 50/50 correctness |
| `submission/artifacts/E29_P6_END_TO_END.md` | E29 P6 evidence | Claim boundary + five-role sign-off record |
| `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md` | E30 exploratory | Cross-model operator/session; INT8 Direction C STOPPED; no paper claim |
| `results/manifests/e30_run_manifest.json` | E30 provenance | 24 entries with status flags; `e30_provenance.json` v6 + `e30_artifact_status_20261208.json` annotation sidecar |

**Phase II boundary**: the Phase I operator path remains `GATE_12X_NOT_SUPPORTED`; the P6 runtime claim is `SYSTEM_GATE_SUPPORTED` only for E4/RTX 3050 Ti/batch=1/16-token decode, and is never composed with the 1.809x operator or E7 1.026-1.033x. E30 is exploratory and not in the paper.

---

## 2. Environment Fingerprint

```json
{
  "platform": "win32",
  "python": "3.12.16",
  "pytorch": "2.14.1+cu130",
  "cuda": "12.x",
  "gpu": "NVIDIA RTX 3050 Ti (4GB, SM86)",
  "triton": "3.9.0 (TRITON_DEFAULT_FP_FUSION=0)",
  "transformers": "4.47.1",
  "safetensors": "0.4.x"
}
```

---

## 3. Checkpoint Provenance

| Checkpoint | Source | SHA256 | Download Command |
|------------|--------|--------|------------------|
| `gdn1300m` | linear-moe-hub/Gated-Deltanet-1.3B | `05aaf44a...` | `huggingface-cli download linear-moe-hub/Gated-Deltanet-1.3B` |
| `gdn340m` | Original 340M checkpoint | `57845cde...` | Local checkpoint |
| `gdn340m_kestrel` | irodkin/GDN-340M-Kestrel | `9a4ef958...` | `huggingface-cli download irodkin/GDN-340M-Kestrel` |

**Note**: Model weights are NOT included in this repository due to size. Checkpoints must be downloaded separately using the commands above. SHA256 checksums are registered in the result JSON files.

---

## 4. Reproducibility Commands

### Step 1: Environment Setup
```bash
conda create -n exp python=3.12
conda activate exp
pip install torch transformers triton safetensors pytest huggingface_hub
```

### Step 2: Download Checkpoints
```bash
# 1.3B community checkpoint
huggingface-cli download linear-moe-hub/Gated-Deltanet-1.3B --local-dir triadic-gdn-inference/checkpoints/gdn1300m

# 340M original (local)
# Place checkpoint in triadic-gdn-inference/checkpoints/gdn340m/

# Kestrel (tied embeddings)
huggingface-cli download irodkin/GDN-340M-Kestrel --local-dir triadic-gdn-inference/checkpoints/gdn340m_kestrel
```

### Step 3: Run Tests
```bash
cd triadic-gdn-inference
python -m pytest tests/ -v
# Expected: 103 passed
```

### Step 4: Run Acceptance (1.3B GPU)
```bash
cd triadic-gdn-inference/scripts
$env:TRITON_DEFAULT_FP_FUSION='0'
python run_g1b_acceptance.py --device cuda --seq-len 512
# Expected: fused/two_pass PASS
```

### Step 5: Run Cross-Model Acceptance (340M CPU)
```bash
python run_g1b_cross_model_acceptance.py --ckpt ../checkpoints/gdn340m --device cpu
# Expected: fused/two_pass PASS
```

### Step 6: Run Quality Evaluation
```bash
python run_g1b_quality_eval.py --device cpu --n 200
# Expected: NON_FLOOR (acc >= 0.7)
```

### Step 7: Run NLL Gate
```bash
python run_g1b_nll_gate.py --device cpu
# Expected: NLL < 9.5 (PASS)
```

---

## 5. Audit Chain

All experiments are backed by a five-role audit chain:

1. **Code Audit (CA)**: Reviews adapter code, weight mapping, bridge tricks
2. **Experiment Analysis (EA)**: Verifies experimental protocol, exit codes, timing
3. **Data Analysis (DA)**: Validates statistics, confidence intervals, verdicts
4. **Risk Management (RM)**: Identifies failure modes, OOM risks, silent crashes
5. **Planning (Plan)**: Pre-registers thresholds, gates, and next steps

Audit reports are stored in:
- `archive/audits/audit/CA_g1b_adapter_v2_review.md`
- `archive/audits/reviews/ca_swap_probe_final_20261202.md`
- `archive/audits/reviews/topic_review_e22_e23_20261202.md`

---

## 6. Limitations and Honest Negatives

1. **Quality non-inferiority unproven**: Cross-mode quality comparison on 1.3B remains unevaluated (CPU-only)
2. **Single GPU class**: All results on RTX 3050 Ti (4GB); generalization to other hardware unvalidated
3. **Same-architecture family**: Four checkpoints, but all GatedDeltaNet/Triadic GDN; no cross-architecture validation
4. **n=200 quality sample**: Statistically meaningful but not full LAMBADA (n=5153); full eval blocked by CPU time constraints
5. **No speedup claim**: Model-level gain is 1.03x; the fused kernel does not deliver user-visible improvement

---


## 6. Corrections (2026-12-05)

### E15 Run ID Collision Fix

The 8 E15 result files (opt3_L*_r[12].json) originally contained 
un_id values that were identical to the E13 canonical run IDs in ormal_L*_r[12]_meta.json. This created ambiguity when indexing results by 
un_id.

**Fix applied**: All 8 E15 
un_id field values have been prefixed with opt3_ (e.g. L128_fused_r2 → opt3_L128_fused_r2). File paths are unchanged; only the internal 
un_id JSON field was updated. E13 run_ids remain unmodified.

**Affected files**:
- 	riadic-gdn-inference/results/end_to_end/opt3_L128_fused_r1.json
- 	riadic-gdn-inference/results/end_to_end/opt3_L128_fused_r2.json
- 	riadic-gdn-inference/results/end_to_end/opt3_L128_two_pass_r1.json
- 	riadic-gdn-inference/results/end_to_end/opt3_L128_two_pass_r2.json
- 	riadic-gdn-inference/results/end_to_end/opt3_L512_fused_r1.json
- 	riadic-gdn-inference/results/end_to_end/opt3_L512_fused_r2.json
- 	riadic-gdn-inference/results/end_to_end/opt3_L512_two_pass_r1.json
- 	riadic-gdn-inference/results/end_to_end/opt3_L512_two_pass_r2.json

## Phase III Runtime Evidence (paper under E35, five-role SIGN)

Branch `phase-iii-gdn340m`/`phase-iii-wp6-wp7` ports the four-arm runtime to two real same-family D=256 checkpoints:

| Checkpoint | Result | Artifacts |
|---|---|---|
| GDN-340M | 2.621x [2.594, 2.650] decode TPOT, 50/50 correctness, full-state 5/5, five-role SIGN | `E32_GDN340M_RUNTIME_EVIDENCE.md`, `phase_iii_gdn340m_manifest_v4.json` |
| Kestrel (tied embeddings) | 2.782x [2.748, 2.817], 50/50, full-state 5/5, five-role SIGN (CA/EA/DA/RM/NP) | `E34_KESTREL_RUNTIME_EVIDENCE.md`, `phase_iii_kestrel_manifest_v1.json` |

Phase III is in the `main.tex` draft under red-line amendment E35 (five-role SIGN: CA/EA/DA/RM/NP). Do not compose with E4 4.774x or Phase I 1.809x.

## 7. License

- **Code**: MIT License (see LICENSE file)
- **Model weights**: Research-use only; checkpoints are subject to their original licenses (Apache-2.0 for linear-moe-hub, research-use for irodkin/Kestrel)
- **Data**: WikiText2 (MIT License), LAMBADA (CC BY 4.0)

### Step 8: E30 cross-model / Direction C (exploratory)

```powershell
$env:TRITON_DEFAULT_FP_FUSION='0'
# synthetic width probes (no checkpoint)
python triadic-gdn-inference/scripts/p4_cross_model_conv.py --out results/phase_ii/p4_fused_conv/p4_cross_model_conv_<run>.json
# adapter session (12 tokens, n=6; FP32/stepwise)
python triadic-gdn-inference/scripts/p6_cross_session.py --model-dir triadic-gdn-inference/checkpoints/gdn340m --seeds 20264002 20264003 20264004 20264005 20264006 20264007 --n-tokens 12 --warmup 0 --prefill-impl stepwise --out results/phase_ii/p6_cross_model/p6x_session_gdn340m_n6_<run>.json
python triadic-gdn-inference/scripts/analyze_cross_model_session.py --out results/phase_ii/p6_cross_model/p6x_paired_analysis_v3_<run>.json
# INT8 GEMV / NLL (Direction C; stopped at the logit-drift gate)
python triadic-gdn-inference/scripts/p7_int8_gemv.py --out results/phase_ii/p7_int8/p7_int8_gemv_v5_<run>.json
python triadic-gdn-inference/scripts/p7_int8_nll.py --prompt-len 128 --target-len 1024 --out results/phase_ii/p7_int8/p7_int8_nll_v5_<run>.json
# model-level eager timing / graph+INT8 (exploratory; v5/v3/v2 scripts are future-schema)
python triadic-gdn-inference/scripts/p7_int8_model.py --n-prompt 32 --n-decode 16 --out results/phase_ii/p7_int8/p7_int8_model_v3_<run>.json
python triadic-gdn-inference/scripts/p7_int8_graph.py --out results/phase_ii/p7_int8/p7_int8_graph_v2_<run>.json
```

E30 is exploratory and is not a paper claim. Direction C is stopped at `PHASE_II_PLAN.md:76`; do not compose the exploratory 1.45x graph timing with P6's 4.838x.
