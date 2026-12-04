# P1: Static-State Runtime Design

**Date**: 2026-12-05  
**Baseline**: main `810b4d7`  
**Status**: Design only — no code changes to production paths yet  
**Purpose**: Enable CUDA Graph capture by eliminating Python-level tensor rebinding in decode

---

## Problem Statement

Current `triadic_gdn_decode.py` rebinds state tensors every decode step:

```python
st["S"] = S.detach()                          # line 170
st["conv_hist"] = hist[:, 1:, :].detach().clone()  # line 171
```

This Python-level rebinding makes CUDA Graph replay illegal: the graph captured at step `t` holds pointers to the tensors from step `t`, but step `t+1` rebinds `st["S"]` to a new tensor object.

**P1 Goal**: Design a static-state arena where all buffers are pre-allocated and updated in-place, enabling legal CUDA Graph capture in P2.

---

## Design: StaticStateArena

### Memory Layout

```
StaticStateArena
├── layers: dict[int, LayerArena]
│   ├── layer_id
│   │   ├── S: Tensor[B, H, E, K, V]       # recurrent state, fp32
│   │   └── conv_hist: Tensor[B, CONV_SIZE, C]  # conv history, fp32
│   └── ...
└── device: torch.device
```

### Key Invariants

1. **Fixed addresses**: Once allocated, `S` and `conv_hist` tensors keep the same `id()` for their lifetime.
2. **In-place updates only**: No `st["S"] = new_tensor`; use `st["S"][:] = updated_S`.
3. **No new allocations in decode**: All intermediate tensors (`hist`, `w`, `conv`, etc.) must be pre-allocated or reused from a scratch buffer.
4. **Pointer stability proof**: The arena's `__init__` records `id(S)` and `id(conv_hist)` for each layer; any test that shows `id` change fails immediately.

### API

```python
class StaticStateArena:
    def __init__(self, n_layers: int, B: int, H: int, E: int, K: int, V: int,
                 C: int, conv_size: int, device: torch.device, dtype: torch.dtype):
        # Pre-allocate all buffers
        ...

    def get_layer(self, layer_id: int) -> LayerBuffer:
        # Return fixed-address buffers for one layer
        ...

    def reset(self) -> None:
        # Zero all buffers (for new sequence)
        ...

    def pointer_stable(self) -> bool:
        # Verify no rebinding occurred since last call
        ...

class LayerBuffer:
    S: torch.Tensor          # [B, H, E, K, V]
    conv_hist: torch.Tensor  # [B, conv_size, C]
```

### Integration Point

`triadic_gdn_decode.py`'s `decode_forward` will be modified to:

1. Accept `arena: StaticStateArena` instead of using `_STATE[id(self)]`
2. Use `layer_buf.S[:] = new_S` instead of `st["S"] = new_S`
3. Use `layer_buf.conv_hist[:] = new_conv_hist` instead of `st["conv_hist"] = new_conv_hist`

**Scope**: This is a P1 design change. It does NOT modify kernel code (`triadic_decode_fused.py`, `triadic_decode_two_pass.py`). It only changes the bridge's state management.

---

## Fallback Specification

| Condition | Fallback |
|-----------|----------|
| In-place update fails (e.g., stride mismatch) | Raise `RuntimeError` with layer_id and tensor shape; do not silently fall back to rebinding |
| Graph capture fails in P2 after P1 redesign | Record `P2_CAPTURE_INFEASIBLE` with evidence; halt Direction A; escalate to Direction B |
| Memory budget exceeded | Arena pre-allocates exactly the same amount of memory as current dict-based state; if `StaticStateArena` uses more, it is a design bug |

---

## Pointer Stability Proof

The proof is empirical and test-based:

1. **Test A**: After `arena.get_layer(layer_id)`, record `id(buf.S)` and `id(buf.conv_hist)`.
2. **Test B**: Run 200 decode steps using the arena.
3. **Test C**: Verify `id(buf.S)` and `id(buf.conv_hist)` are unchanged.
4. **Test D**: Verify `torch.isfinite(buf.S).all()` and `torch.isfinite(buf.conv_hist).all()` at every step.

If any test fails, pointer stability is not proven, and P1 is not complete.

---

## CPU Logic Tests

See `tests/test_static_state_arena.py` for implementation. Tests must pass on CPU only (no CUDA required).

| Test | Purpose |
|------|---------|
| `test_arena_allocation` | Verify shapes, dtypes, and device |
| `test_pointer_stability` | Verify ids unchanged after 200 steps |
| `test_finiteness` | Verify all tensors finite at every step |
| `test_reset` | Verify reset zeros all buffers |
| `test_no_rebind_in_decode` | Verify decode_forward uses in-place ops only |
| `test_memory_budget` | Verify arena uses <= current dict-based state memory |

---

## Authorization

- **CA design review**: Required before implementation
- **EA sign-off**: Required after tests pass
- **DA approval**: Required before P2

**No GPU required for P1.**

---

*This document is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
