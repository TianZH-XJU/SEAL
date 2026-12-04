# AGENTS.md — triadic-gdn-inference/third_party/

**Purpose**: Vendored upstream code. Do not edit these directories directly.

---

## What This Directory Contains

| Directory | Source | Purpose |
|-----------|--------|---------|
| `flash-linear-attention/` | FLA library | Official fused_recurrent reference; provides `fla_fused_recurrent_official` |
| `TriadicLinearAttention/` | Author implementation | Baseline model architecture; used for correctness golden |
| `cute-triadic-gdn/` | Cute/Triadic GDN | Additional reference kernels |

---

## Critical Constraints

1. **Never edit files in `third_party/`** — These are vendored upstream code. All customizations must go through adapters in `src/models/`.

2. **Git submodule-like behavior** — These directories are part of the main repo, not submodules. Do not run `git submodule` commands on them.

3. **FLA is used for official reference** — `flash-linear-attention/` provides the `fused_recurrent` official side for cross-model acceptance tests. Do not modify its kernels.

4. **Author module is patched at runtime** — `gdn1300m_adapter.py` patches `TriadicLinearAttention/model.py` globals (HEAD_DIM, NORM_EPS) via `_configure_author_module()`. No file edits needed.

5. **Keep commits separate** — If you must update a vendored library, do it in a separate commit with clear documentation.

---

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Editing vendored code | Use adapters in `src/models/` instead |
| Running git submodule commands | These are not submodules; they are regular directories |
| Assuming FLA kernels work on CPU | FLA Triton kernels require CUDA; CPU path uses shim in adapters |
| Modifying author module globals | Use `_configure_author_module()` at runtime; do not edit files |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
