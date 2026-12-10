# AGENTS.md — triadic-gdn-inference/third_party/cute-triadic-gdn/

**Purpose**: Vendored upstream CuTe/Triton implementation for Triadic Gated DeltaNet training.

---

## Critical Constraints

1. **Vendored code**: Do not modify files in this directory.
2. **SM90+ target**: Upstream CuTe kernels target server GPUs (Hopper, SM90+) and chunkwise training; they do not address consumer GPU (SM86) single-token decode.

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
