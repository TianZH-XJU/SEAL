# AGENTS.md — triadic-gdn-inference/scripts/

**Purpose**: Runnable experiment scripts. Each script is a standalone entry point for a specific experiment or analysis.

---

## What This Directory Contains

| Category | Scripts | Purpose |
|----------|---------|---------|
| **E6/E7 microbench** | `benchmark_operator.py`, `gemv_microbench.py` | Operator-level timing |
| **E13/E14 profiling** | `profile_model_decode.py`, `profile_fused.py`, `profile_two_pass.py`, `analyze_profile.py` | Kernel census, stage attribution |
| **OPT-3 launch gap** | `launch_gap_probe.py` | Direct timing, D-ratio measurement |
| **OPT-4 GEMV** | `gemv_microbench.py` | Roofline microbench |
| **T4 paired stats** | `t4_paired_blocks.py`, `analyze_t4.py` | Paired block statistics |
| **G1/G1B acceptance** | `run_g1_acceptance.py`, `run_g1b_acceptance.py`, `run_g1b_cross_model_acceptance.py` | Cross-model correctness |
| **G1B quality** | `run_g1b_quality_eval.py`, `quality_eval.py`, `quality_eval_g1q.py` | LAMBADA, NLL gate |
| **G5 pluggable** | `pluggable_probe.py` | Honest-negative studies |
| **Diagnostics** | `check_*.py`, `_diag_*.py` | Smoke tests, correctness checks |
| **Utilities** | `create_env_manifest.py`, `prepare_datasets.py`, `artifact_index.py` | Environment, data, indexing |

---

## Critical Constraints

1. **Every script asserts `TRITON_DEFAULT_FP_FUSION=0`** — Do not remove this check. It prevents silent correctness bugs.

2. **Scripts refuse to overwrite outputs** — Many scripts use `_write_json_refuse_overwrite()` or explicit `if out.exists(): raise SystemExit(...)`. Use new output paths instead of forcing overwrite.

3. **Run from repo root** — Scripts use `Path(__file__).resolve().parents[2]` to find the repo root. Running from wrong directory breaks path resolution.

4. **Windows-only** — Scripts use Windows paths and may have shell-specific behavior. Test on Windows before assuming correctness.

5. **Exit codes matter** — Scripts must return `sys.exit(0)` on success, non-zero on failure. This is audited.

---

## Common Script Patterns

```python
# All scripts follow this pattern:
ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "triadic-gdn-inference" / "results" / "end_to_end"

# Environment assertion:
if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
    raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0")

# Output refusal:
if args.out.exists():
    raise SystemExit(f"refusing to overwrite {args.out}")

# Direct exit capture:
return 0  # on success
raise SystemExit(1)  # on failure
```

---

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Forgetting `TRITON_DEFAULT_FP_FUSION=0` | Script exits immediately; check env before debugging |
| Running from wrong directory | Use repo root as CWD |
| Overwriting outputs | Use new run IDs or `--out` with timestamp |
| Editing `third_party/` | Never edit vendored code; use adapters in `src/models/` |
| Assuming CUDA available | Check `torch.cuda.is_available()`; many scripts work on CPU but are slow |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
