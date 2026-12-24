# AGENTS.md — triadic-gdn-inference/tests/

**Purpose**: pytest suite for correctness and smoke tests.

---

## What This Directory Contains

| Test File | Purpose | Requires CUDA |
|-----------|---------|---------------|
| `test_fused.py` | Fused decode correctness | Yes |
| `test_two_pass.py` | Two-pass decode correctness | Yes |
| `test_gdn340m_adapter.py` | 340M adapter mapping | No (CPU) |
| `test_gdn1300m_adapter.py` | 1.3B adapter mapping | No (CPU) |
| `test_minimal_triton_smoke.py` | Triton kernel smoke | Yes |
| `test_profile_tool.py` | Profiler tool correctness | Yes |
| `test_ablation_params.py` | Ablation parameter sweeps | Yes |

---

## Running Tests

```bash
# From repo root
conda activate exp
cd triadic-gdn-inference
pytest tests/ -v

# Single test file
pytest tests/test_fused.py -v

# Single test
pytest tests/test_fused.py::test_fused_decode -v

# Deselect the GPU files (there is no "cuda" marker in this suite)
pytest tests/ -v -k "not fused and not two_pass and not ablation_params and not minimal_triton"
```

---

## Critical Constraints

1. **CUDA required for most tests** — If `torch.cuda.is_available()` is False, most tests will skip or fail. Check GPU availability first.

2. **TRITON_DEFAULT_FP_FUSION=0** — Some tests assert this environment variable. Set it before running:
   ```bash
   $env:TRITON_DEFAULT_FP_FUSION = "0"
   pytest tests/ -v
   ```

3. **Checkpoints must be present** — Tests load models from `checkpoints/`. Verify checkpoints exist before running:
   - `checkpoints/gdn340m/`
   - `checkpoints/gdn1300m/`
   - `checkpoints/original/`

4. **Tests are not exhaustive** — Passing tests does not guarantee correctness of new experiments. Run full audit chain for new measurements.

---

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Running without CUDA | Check `torch.cuda.is_available()` first |
| Forgetting TRITON_DEFAULT_FP_FUSION=0 | Some tests assert this and fail immediately |
| Missing checkpoints | Verify `checkpoints/` has required model files |
| Assuming tests catch everything | Tests are smoke tests; audit chain is required for new experiments |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
