# Artifact Declaration — Submission Candidate

**Version**: v1.2 (2026-12-05)  
**Commit**: `8639bc0`  
**License**: Research-use only; no redistribution of model weights  
**URL**: https://github.com/your-org/triadic-gdn-inference (anonymous URL for review)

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

### Pre-Registered Experiment Plans

| File | Purpose |
|------|---------|
| `G1B_COMMUNITY_PLAN.md` | G1B community checkpoint protocol (pre-registered thresholds, acceptance criteria) |
| `reviews/ca_swap_probe_final_20261202.md` | CA diff review for swap-probe fix |
| `reviews/topic_review_e22_e23_20261202.md` | Topic deviation audit for E22/E23 |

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

---

## 2. Environment Fingerprint

```json
{
  "platform": "win32",
  "python": "3.12.16",
  "pytorch": "2.x",
  "cuda": "12.x",
  "gpu": "NVIDIA RTX 3050 Ti (4GB, SM86)",
  "triton": "2.x (TRITON_DEFAULT_FP_FUSION=0)",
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
- `audit/CA_g1b_adapter_v2_review.md`
- `reviews/ca_swap_probe_final_20261202.md`
- `reviews/topic_review_e22_e23_20261202.md`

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

## 7. License

- **Code**: MIT License (see LICENSE file)
- **Model weights**: Research-use only; checkpoints are subject to their original licenses (Apache-2.0 for linear-moe-hub, research-use for irodkin/Kestrel)
- **Data**: WikiText2 (MIT License), LAMBADA (CC BY 4.0)
