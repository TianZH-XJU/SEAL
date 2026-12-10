# AGENTS.md — triadic-gdn-inference/docs/

**Purpose**: Technical architecture design documents and specifications for inference optimizations.

---

## What This Directory Contains

| File | Purpose | Key Notes |
|------|---------|-----------|
| `P1_static_state_design.md` | Specification for static-state arena and address invariance | Foundations for eliminating allocation churn and enabling CUDA Graph replay |

---

## Critical Constraints

1. **Address invariance**: Any design modifications to state buffers must guarantee static `data_ptr` invariance across autoregressive steps.
2. **Synchronize with implementation**: Specs here directly govern `src/models/static_state_arena.py` and `src/models/gdn340m_arena.py`.

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
