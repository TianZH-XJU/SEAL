# AGENTS.md — triadic-gdn-inference/src/models/

**Purpose**: Model wrappers, architecture adapters, and static state arenas for decode execution.

---

## What This Directory Contains

| File | Purpose | Key Notes |
|------|---------|-----------|
| `static_state_arena.py` | StateArena implementation for E4 Triadic GDN | Fixed-address buffers for recurrent state & convolution history |
| `gdn340m_arena.py` | StateArena implementation for GDN-340M and Kestrel | Supports 48 fixed-address layer buffers; enables CUDA Graph replay |
| `gdn340m_adapter.py` | Checkpoint adapter for GDN-340M & Kestrel | Handles TIED_COPY for Kestrel (`tie_word_embeddings=true`) |
| `gdn1300m_adapter.py` | Checkpoint adapter for 1.3B community model | Applies T7 geometry patch (`n_head=8` -> `n_head=4`) |
| `triadic_gdn_decode.py` | Decode execution bridge | Dispatches eager, fused, and graphed execution arms |
| `sm86_fallback.py` | Fallback execution routines | Handles consumer GPU limitations |
| `*.md` | Weight maps | Document key mapping between HuggingFace checkpoints and internal model |

---

## Critical Constraints

1. **State Ownership Contract**:
   - Allocation: Static buffers allocated once during session initialization.
   - Lifetime: Buffers live for the entire decoding session.
   - Writer: Kernels write into buffers in-place (`copy_` or in-place kernel).
   - Binding: Pointers never rebind across tokens, guaranteeing graph replay safety.
2. **Never edit `third_party/` directly**: Implement all model-specific patches and bridges within these adapter files.

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
