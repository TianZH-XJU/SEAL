# CA — P1 Static-State Design Review

**Date**: 2026-12-05  
**Baseline**: main `810b4d7`  
**Scope**: `src/models/static_state_arena.py`, `tests/test_static_state_arena.py`, `docs/P1_static_state_design.md`  
**Status**: PASS (conditional)

---

## Review Summary

Reviewed P1 static-state arena design and CPU tests. Design is sound and tests pass. Conditional approval pending one clarification.

## Findings

### HIGH — None

### MEDIUM — None

### LOW — None

### Conditions

1. **Clarify fallback policy in design doc**: The current design doc says "Raise RuntimeError" for in-place update failures, but does not specify whether the caller should fall back to rebinding or abort. Recommendation: add explicit abort-only policy (no fallback to rebinding) to prevent silent graph invalidation.

2. **Document scratch buffer policy**: The design mentions "all intermediate tensors must be pre-allocated or reused from a scratch buffer" but does not specify scratch buffer ownership or lifetime. Recommendation: add scratch buffer to `StaticStateArena` API or document that the bridge manages it.

## Verdict

**CONDITIONAL PASS** — Design is structurally correct (fixed addresses, in-place updates, pointer stability proof). Tests cover all required invariants (allocation, pointer stability, finiteness, reset, no rebind, memory budget). Conditions above are documentation clarifications, not code changes.

**Recommendation**: Merge P1 design after conditions are addressed in a follow-up commit (no code changes required).

## Evidence

- `src/models/static_state_arena.py`: 79 lines, dataclass-based LayerBuffer + StaticStateArena
- `tests/test_static_state_arena.py`: 6 tests, all PASS on CPU
- `docs/P1_static_state_design.md`: Design doc with invariants, API, fallback spec, pointer stability proof

## CA Checklist

- [x] Reviewed design doc
- [x] Reviewed implementation
- [x] Reviewed tests
- [x] Verified pointer stability proof (empirical)
- [x] Verified memory budget invariant
- [x] Verified no kernel code changes
- [ ] Conditions addressed (follow-up)

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
