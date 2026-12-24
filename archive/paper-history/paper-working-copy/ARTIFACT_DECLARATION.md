# Artifact Declaration — Submission Candidate

**Version**: v1.9 + E35 (five-role SIGN, 2026-12-09)  
**Commit**: current main HEAD  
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
| `g1b_accept_final_twopass_20261202T0521/` | 1.3B GPU acceptance | fused/two_pass PASS |
| `g1b_cross_model_340m_cpu.json` | 340M same-architecture-family case study | PASS (fused: 2.76e-6, two_pass: 2.76e-6) |
| `g1b_cross_model_340m_kestrel_cpu.json` | Kestrel same-architecture-family case study | PASS (fused: 2.81e-6, two_pass: 2.81e-6) |
| `g1b_quality_eval_repro5.json` | Quality eval n=200 | NON_FLOOR (acc=0.705) |
| `nll_gate_g1b_official_cpu.json` | NLL gate | PASS (NLL=2.52 << 9.5) |
| `g1q_nll_gate_gdn340m.json` | E21 GDN 340M NLL gate | ABORT_FLOOR (NLL=9.571 > 9.5) |
| `cross_model_replication_summary.json` | Cross-model replication (E19/E22/E23) | D-ratios + correctness for E4/gdn340m/1.3B/Kestrel |
| `formal_t3_summary.json` | T3 mechanism | Two-level bottleneck confirmed |
| `t4_paired_analysis_r2_L128_n50.json` | T4 statistics | geo=1.0856, CI [1.0255, 1.1577] |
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

---

## 6. Corrections (2026-12-05)

### E15 Run ID Collision Fix

All 8 E15 result files had run_id values colliding with E13 canonical run IDs. Fixed by adding opt3_ prefix to all E15 run_id fields. E13 run_ids unchanged.
## 7. Phase III Runtime Evidence (paper under E35, five-role SIGN)

Branch `phase-iii-gdn340m` ports the four-arm runtime to the real GDN-340M D=256 checkpoint.

| File | Purpose | Invocation |
|------|---------|------------|
| `triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py` | WP5 four-arm confirmatory harness | `python p8_gdn340m_four_arm.py --seeds 20266802 ... 20266851 --out <json>` |
| `triadic-gdn-inference/scripts/p8_gdn340m_full_state.py` | Multi-step full-state checker | `python p8_gdn340m_full_state.py --seeds 20266902 ... 20266906 --out <json>` |
| `triadic-gdn-inference/scripts/p8_gdn340m_gate.py` | Fail-closed gate derivation | `python p8_gdn340m_gate.py --confirmatory <json> --full-state <json> --protocol PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V6.md ...` |
| `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md` | Evidence summary | read-only |
| `triadic-gdn-inference/results/manifests/phase_iii_gdn340m_manifest_v4.json` | 29 current + 16 quarantine + 12 superseded | read-only |

WP5 v6: 2.621x [2.594, 2.650] decode TPOT, 50/50 correctness, full-state 5/5, gate candidate `SYSTEM_GATE_SUPPORTED`, five-role SIGN (CA/EA/DA/RM/NP). Kestrel WP7 (tied embeddings, independent checkpoint): 2.782x [2.748, 2.817], 50/50, full-state 5/5, five-role SIGN (CA/EA/DA/RM/NP); see `E34_KESTREL_RUNTIME_EVIDENCE.md`. Phase III is in the `main.tex` draft under red-line amendment E35 (five-role SIGN: CA/EA/DA/RM/NP). Do not compose with E4 4.774x or Phase I 1.809x.

## 8. License

- **Code**: MIT License (see LICENSE file)
- **Model weights**: Research-use only; checkpoints are subject to their original licenses (Apache-2.0 for linear-moe-hub, research-use for irodkin/Kestrel)
- **Data**: WikiText2 (MIT License), LAMBADA (CC BY 4.0)
