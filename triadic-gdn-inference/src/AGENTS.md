# AGENTS.md — triadic-gdn-inference/src/

**Purpose**: Source code for adapters, kernels, and reference implementations.

---

## What This Directory Contains

| Path | Purpose | Key Constraints |
|------|---------|-----------------|
| `models/gdn340m_adapter.py` | 340M adapter + session classes | Handles TIED_COPY for Kestrel; do not edit |
| `models/gdn1300m_adapter.py` | 1.3B adapter + session classes | T7 geometry patch; do not edit author module |
| `models/triadic_gdn_decode.py` | Decode bridge (fused/two_pass) | Kernel dispatch, state management |
| `models/sm86_fallback.py` | SM86 fallback logic | Consumer GPU constraints |
| `kernels/triadic_decode_fused.py` | Fused Triton kernel | E6 1.809× speedup; immutable |
| `kernels/triadic_decode_two_pass.py` | Two-pass Triton kernel | Baseline; immutable |
| `kernels/minimal_triton_smoke.py` | Triton smoke test | SM86 validation |
| `reference/fla_reference.py` | FLA oracle | Correctness reference only |
| `models/*.md` | Weight maps | CA-reviewed mapping tables |

---

## Critical Constraints

1. **Never edit `third_party/`** — FLA, TriadicLinearAttention, and cute-triadic-gdn are vendored upstream. Use adapters in `src/models/` to bridge differences.

2. **Adapter T7 patch is sensitive** — `gdn1300m_adapter.py` constructs with `n_head=8` then rewrites to `n_head=4` to satisfy the author module's square assert. Do not change this without CA review.

3. **Kernels are frozen** — `triadic_decode_fused.py` and `triadic_decode_two_pass.py` produced the E6 microbench results. Any change requires a new experiment with new run ID.

4. **TIED_COPY handling** — `gdn340m_adapter.py` automatically handles `tie_word_embeddings=true` checkpoints (Kestrel). Do not duplicate this logic elsewhere.

5. **No direct third_party imports in scripts** — Scripts should import via adapters, not directly from `third_party/`.

---

## Adapter API

| Adapter | Key Classes/Functions |
|---------|----------------------|
| `gdn340m_adapter` | `GDN340MSession`, `FLAReferenceSession`, `acceptance_check()` |
| `gdn1300m_adapter` | `GDN1300MSession`, `load_gdn1300m()`, `acceptance_check_g1b()`, `nll_gate_g1b()` |

---

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Editing vendored code | Use adapters; never touch `third_party/` |
| Changing kernel code without new experiment | Kernels are frozen; new code = new experiment |
| Forgetting T7 patch | 1.3B adapter requires `_apply_t7_glue()` after construction |
| Breaking TIED_COPY | Kestrel needs `lm_head.weight` copied from embeddings |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
