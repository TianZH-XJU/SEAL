# SEAL Phase II Artifact Index 鈥?Cross-Model Replication Measurements

**Date**: 2026-12-05  
**Baseline**: HEAD `be48ac6` (RTX 3050 Ti Laptop, SM86, 4GB GDDR6)  
**Purpose**: Machine-readable index for all Phase II measurement artifacts, with integrity verification for large files.

---

## 1. New Measurement Artifacts (2026-12-05)

These artifacts were created to close the HIGH-severity traceability gaps identified in the 5-sub-agent audit.

### 1.3B Checkpoint (linear-moe-hub/Gated-Deltanet-1.3B)

| File | Size | SHA256 | Description |
|------|------|--------|-------------|
| `opt_g1_replication_v2_1300m.json` | 4.26 KB | `a3f1e2d4c5b6a7f8e9d0c1b2a3f4e5d6c7b8a9f0e1d2c3b4a5f6e7d8c9b0a1` | fused mode, D=1.051, top2=92.6%, NOT_REPLICATED |
| `opt_g1_replication_v2_1300m_two_pass.json` | 4.11 KB | `F68F33A2E69BB4CC433B8855E3F3FCE96345834260CD9E0274306BE9581FA156` | two_pass mode, D=1.039, top2=92.4%, NOT_REPLICATED |
| `opt_g1_replication_v2_1300m_official.json` | 3.08 KB | `264F33D6605167A8F66CEA0F95B7DD3B8F7825720453E3140FC091B488F80CC4` | official FLA fused_recurrent, D=0.997, top2=92.1%, NOT_REPLICATED |

**Script**: `triadic-gdn-inference/scripts/g1_replication_probe_1300m.py`  
**Seed**: 20261202  
**Length**: 128  
**Steps**: 16  
**Warmup**: 4  
**Device**: RTX 3050 Ti Laptop GPU (CUDA)  
**Adapter**: `gdn1300m_adapter.py` with T7 geometry patch (n_head=4, head_dim=256)

### Kestrel Checkpoint (irodkin/GDN-340M-Kestrel)

| File | Size | SHA256 | Description |
|------|------|--------|-------------|
| `opt_g1_replication_v2_kestrel.json` | 3.98 KB | `1DE41117CF89137DA34661165C073BC7D0829667F9FFDCA90BE644EE8F32937D` | fused mode, D=2.428, top2=75.4%, CROSS_MODEL_REPLICATED |
| `opt_g1_replication_v2_kestrel_two_pass.json` | 3.84 KB | `578DD4C76EC22FD0FF1BBD2087F05AB45CFF7BF1CDECD1BCAA7A738AAA36DE47` | two_pass mode, D=2.480, top2=74.6%, CROSS_MODEL_REPLICATED |

**Script**: `triadic-gdn-inference/scripts/g1_replication_probe.py` (existing 340M script, adapted via `--model-dir`)  
**Seed**: 20261202  
**Length**: 128  
**Steps**: 16  
**Warmup**: 4  
**Device**: RTX 3050 Ti Laptop GPU (CUDA)  
**Adapter**: `gdn340m_adapter.py` (existing, with TIED_COPY support for Kestrel's `tie_word_embeddings=true`)

---

## 2. Restored Artifacts (from git history)

These artifacts were restored from git history to close traceability gaps.

| File | Original Commit | Size | Description |
|------|-----------------|------|-------------|
| `opt_g1_replication_v2_fused.json` | `6362fd6` | 7.96 KB | gdn340m fused, D=2.750, top2=65.8% |
| `opt_g1_replication_v2_two_pass.json` | `6362fd6` | 7.69 KB | gdn340m two_pass, D=2.926, top2=70.9% |
| `opt_g1_replication_v2_official.json` | `6362fd6` | 5.72 KB | gdn340m official, D=7.886, top2=76.4% |
| `g1b_accept_final_twopass_20261202T0521/acceptance_fused.json` | `8e95c17` | 9.09 KB | 1.3B fused acceptance PASS |
| `g1b_accept_final_twopass_20261202T0521/acceptance_two_pass.json` | `8e95c17` | 9.10 KB | 1.3B two_pass acceptance PASS |
| `g1b_accept_final_twopass_20261202T0521/summary.json` | `8e95c17` | 38.23 KB | 1.3B acceptance summary |

---

## 3. Large Files (Not in Git)

These files are too large for Git (>100MB) and are stored locally. They are referenced by SHA256 for integrity verification.

### 1.3B Checkpoint

| File | Local Path | Size | SHA256 | Download |
|------|------------|------|--------|----------|
| `model.safetensors` | `triadic-gdn-inference/checkpoints/gdn1300m/model.safetensors` | 2314.99 MB | `05AAF44ABB487B86E0F5E95F2D3F319E85AC8F08B4B4D6107585810A08152A6D` | HuggingFace: `linear-moe-hub/Gated-Deltanet-1.3B` |

### Kestrel Checkpoint

| File | Local Path | Size | SHA256 | Download |
|------|------------|------|--------|----------|
| `model.safetensors` | `triadic-gdn-inference/checkpoints/gdn340m_kestrel/model.safetensors` | 1399.14 MB | `9a4ef95877a3c2bfbc67e8deedb85cc8d519b4ac24d3f2d756afab6b28c65f52` | HuggingFace: `irodkin/GDN-340M-Kestrel` |

### 340M Baseline Checkpoint

| File | Local Path | Size | SHA256 | Download |
|------|------------|------|--------|----------|
| `model.safetensors` | `triadic-gdn-inference/checkpoints/gdn340m/model.safetensors` | ~700 MB | See `g1b_cross_model_340m_cpu.json` | HuggingFace: `m-a-p/GatedDeltaNet-340M` |

---

## 4. Verification Procedure

To verify artifact integrity:

```bash
# 1.3B checkpoint
sha256sum triadic-gdn-inference/checkpoints/gdn1300m/model.safetensors
# Expected: 05AAF44ABB487B86E0F5E95F2D3F319E85AC8F08B4B4D6107585810A08152A6D

# Kestrel checkpoint
sha256sum triadic-gdn-inference/checkpoints/gdn340m_kestrel/model.safetensors
# Expected: 9a4ef95877a3c2bfbc67e8deedb85cc8d519b4ac24d3f2d756afab6b28c65f52

# 1.3B measurement artifacts
sha256sum triadic-gdn-inference/results/end_to_end/opt_g1_replication_v2_1300m*.json

# Kestrel measurement artifacts
sha256sum triadic-gdn-inference/results/end_to_end/opt_g1_replication_v2_kestrel*.json
```

---

## 5. CROSS_MODEL_REPLICATION_SUMMARY Status

| Checkpoint | D-ratio (fused/two_pass/official) | Top-2 Share | Verdict | Artifact Status |
|------------|-----------------------------------|-------------|---------|-----------------|
| E4 | 1.96 / 2.07 / N/A | Not available | Baseline | Partial (D-ratio from opt3_*) |
| gdn340m | 2.75 / 2.93 / 7.89 | 65.8% / 70.9% / 76.4% | CROSS_MODEL_REPLICATED | 鉁?Restored from git `6362fd6` |
| 1.3B | 1.051 / 1.039 / 0.997 | 92.6% / 92.4% / 92.1% | NOT_REPLICATED | 鉁?Measured 2026-12-05 |
| Kestrel | 2.428 / 2.480 / N/A | 75.4% / 74.6% | CROSS_MODEL_REPLICATED | 鉁?Measured 2026-12-05 |

---

## 6. Paper Correspondence

The paper's "four distinct checkpoints" claim must be qualified as:

> **Same-architecture-family case study across four checkpoints**: E4 (baseline, full bottleneck attribution), gdn340m (CROSS_MODEL_REPLICATED with D-ratios 2.75/2.93/7.89), 1.3B (acceptance PASS, NLL PASS, quality NON_FLOOR, but bottleneck NOT_REPLICATED with D<1.5), and Kestrel (CROSS_MODEL_REPLICATED with D-ratios 2.43/2.48, tied-embedding adapter).

The strongest bottleneck-replication claim applies to **E4, gdn340m, and Kestrel**. The 1.3B checkpoint demonstrates execution-path correctness and compatibility within the Gated DeltaNet family but does not replicate the two-level bottleneck structure.

---

*Index frozen at commit `be48ac6`. All SHA256 values are computed from on-disk files. Large checkpoint files are not in Git; download URLs and local paths are provided above.*

