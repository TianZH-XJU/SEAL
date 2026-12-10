# AGENTS.md — triadic-gdn-inference/src/kernels/

**Purpose**: Custom Triton GPU kernels for fused recurrent decoding, fused short convolution, and baselines.

---

## What This Directory Contains

| File | Purpose | Performance / Notes |
|------|---------|---------------------|
| `triadic_decode_fused.py` | Single-pass fused recurrent Triton kernel | 1.809× speedup over two-pass baseline in isolation |
| `triadic_decode_two_pass.py` | Fair two-pass recurrent Triton baseline | Same mathematical formulation, two memory passes |
| `fused_conv_update.py` | Fused short-convolution kernel | Removes 144 dispatcher calls per step; 2.93× local speedup |
| `int8_gemv.py` | Experimental INT8 GEMV microbenchmark | Direction C exploratory work |
| `minimal_triton_smoke.py` | Smoke test verifying Triton compilation on SM86 | Quick environment health check |

---

## Critical Constraints

1. **`$env:TRITON_DEFAULT_FP_FUSION = "0"`**: Must be set prior to running any Triton kernels on Windows/CUDA.
2. **Kernel immutability**: `triadic_decode_fused.py` and `triadic_decode_two_pass.py` are frozen artifacts backing E6 results. Do not modify in place.
3. **In-place updates**: `fused_conv_update.py` updates convolution history in place to maintain address invariance for CUDA Graph capture.

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
