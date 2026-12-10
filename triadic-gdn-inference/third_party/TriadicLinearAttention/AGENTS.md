# AGENTS.md — triadic-gdn-inference/third_party/TriadicLinearAttention/

**Purpose**: Vendored upstream reference implementation of the Triadic Linear Attention model architecture.

---

## Critical Constraints

1. **Vendored code**: Do not modify files in this directory directly.
2. **Runtime patching**: Global constants (`HEAD_DIM`, `NORM_EPS`) are dynamically configured at runtime via `src/models/gdn1300m_adapter.py:_configure_author_module()`.
3. **Square assertion workaround**: The 1.3B adapter initializes with `n_head=8` to pass initial assertions, then adjusts to `n_head=4`.

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
