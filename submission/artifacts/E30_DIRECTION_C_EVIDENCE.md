# E30 Evidence: Cross-Model Checks and Direction C (INT8 Weight-Only)

**Date**: 2026-12-08  
**Status**: exploratory; CA/EA audits in flight; no paper claim yet.

---

## 1. Cross-model checks

### 1.1 Fused short-conv kernel generalizes across geometries

Artifact: `triadic-gdn-inference/results/phase_ii/p4_fused_conv/p4_cross_model_conv_*.json`

| Geometry | C | head_dim | conv rel-L2 | torch ms | fused ms | speedup |
|---|---|---|---|---|---|---|
| E4 (Triadic) | 3136 | 128 | 0.0 | 0.1669 | 0.0532 | **3.13x** |
| GDN-340M / Kestrel | 3072 | 256 | 0.0 | 0.1432 | 0.0492 | **2.91x** |
| 1.3B geometry | 6144 | 512 | 0.0 | 0.1454 | 0.0500 | **2.91x** |

The kernel is exact at all three widths. This is a kernel-level generalization claim only.

### 1.2 Session-level decode (adapter GDN340MSession, D=256, E=1)

Artifacts: `results/phase_ii/p6_cross_model/p6x_session_gdn340m_*.json`, `*_kestrel_*.json`

| Checkpoint | two_pass | fused | fused speedup | reference | graph capture |
|---|---|---|---|---|---|
| GDN-340M (n=2) | 32.21 ms | 31.18 ms | **1.033x** | 35.30 ms | infeasible |
| GDN-340M (n=6) | 30.27 ms | 26.86 ms | **1.127x** | 34.08 ms | infeasible |
| Kestrel (n=2) | 28.96 ms | 26.89 ms | **1.077x** | 33.53 ms | infeasible |
| Kestrel (n=6) | 28.17 ms | 26.81 ms | **1.051x** | 31.32 ms | infeasible |

n=2/6 seeds, 8/12 tokens: **preliminary only**. The 1.03-1.13x range is consistent with the E4 Phase I result (~1.03x from the recurrent kernel alone); n is too small for a CI.

**Graph infeasibility (honest negative)**: the adapter session rebinds state tensors each step and performs CPU→CUDA copies during capture (`Cannot copy between CPU and CUDA tensors during CUDA graph capture`). The E4 graph runtime is therefore not portable to these checkpoints without porting the arena/static-state design into the adapter path.

### 1.3 Full four-arm cross-model: blocked

The bridge prefill uses the FLA chunk kernel, which asserts `D == 128`; GDN-340M/Kestrel are D=256. The adapter has a stepwise fallback but its state management is separate from the arena. A full four-arm runtime on D=256 is not claimed.

---

## 2. Direction C: INT8 weight-only GEMV

### 2.1 Kernel microbench

Artifact: `results/phase_ii/p7_int8/p7_int8_gemv_*.json`

| Layer | Shape | output rel-L2 | top-1 | BF16 ms | INT8 ms | speedup |
|---|---|---|---|---|---|---|
| lm_head | 32000x1024 | 0.0083 | agree | 0.3707 | 0.2171 | **1.71x** |
| qkv | 3136x1024 | 0.0080 | agree | 0.0809 | 0.0553 | **1.46x** |
| mlp_down | 1024x5632 | 0.0090 | agree | 0.0962 | 0.0686 | **1.40x** |
| mlp_gate_up | 5632x1024 | 0.0083 | agree | 0.0799 | 0.0686 | **1.16x** |
| gate | 160x1024 | 0.0096 | agree | 0.0319 | 0.0502 | **0.64x** |

Per-output-channel symmetric INT8; FP32 accumulation; on-the-fly dequantization. Small layers are slower and are left in BF16 in the model.

### 2.2 Model-level, eager

Artifact: `results/phase_ii/p7_int8/p7_int8_model_*.json`

| Run | quantized linears | first-step rel-L2 | top-1 | speedup | NLL delta |
|---|---|---|---|---|---|
| 16-token decode | 97 | 0.0057 | agree | **0.98x** | -0.007 |
| 64-token decode | 97 | 0.0065 | agree | **0.91x** | -0.005 |

**Honest negative**: eager INT8 is neutral-to-slower. The decode step is launch-gap dominated; the extra Triton launches per linear cancel the memory-bandwidth saving.

### 2.3 Model-level, CUDA Graph replay

Artifact: `results/phase_ii/p7_int8/p7_int8_graph_*.json`

- Graph BF16 decode step: 6.343 ms
- Graph INT8 decode step: 4.375 ms
- **Speedup 1.45x**
- First-step top-1 agrees; logits rel-L2 5.9% after multi-step state
- 97 linears quantized (N*K >= 500k), prefill/T>1 falls back to BF16

**Interpretation**: removing launch overhead with CUDA Graph exposes the INT8 memory saving. This is a runtime-layer result; it does not by itself establish a model-level throughput win.

### 2.4 Quality

- First-step top-1 agrees in all runs; logits rel-L2 0.57-0.65% on a single decode step, 5.9% after multi-step state.
- Teacher-forced decode NLL on 63 real WikiText-2 tokens: delta **-0.005 nats** (not statistically meaningful at this sample size).
- **No quality non-inferiority claim is made.** A larger NLL/LAMBADA evaluation is required.

---

## 3. Claim boundary

Permitted:
- "The fused short-conv kernel is exact and ~2.9x faster at D=256/D=512 geometries."
- "On GDN-340M/Kestrel, the fused recurrent kernel gives a preliminary 1.03-1.08x session-level speedup (n=2); graph replay is infeasible in the adapter path."
- "INT8 weight-only GEMV is 1.16-1.71x faster on the main GEMV shapes; eager model-level is neutral-to-slower; under CUDA Graph it is 1.45x faster with top-1 preserved."
- "No quality claim: NLL delta is within noise on 63 tokens."

Forbidden:
- "INT8 gives a model-level speedup" without the graph qualifier.
- "Cross-model graph runtime works" (it does not; honest negative).
- "Quality non-inferiority" from a 63-token NLL.
- Composing the 1.45x with P6's 4.84x (different arms, not measured together).
