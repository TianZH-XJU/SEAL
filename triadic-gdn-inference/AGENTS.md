# AGENTS.md — triadic-gdn-inference/

**Purpose**: Folder-specific guidance for the main code, experiments, and results directory.

---

## What This Directory Contains

| Folder/File | Purpose | Key Constraints |
|-------------|---------|-----------------|
| `scripts/` | Runnable experiment entry points | Each script is standalone; most require `TRITON_DEFAULT_FP_FUSION=0` |
| `src/` | Source code | `src/models/` has adapters; `src/kernels/` has Triton kernels; `third_party/` is vendored |
| `results/` | All experiment outputs | JSON artifacts, logs, manifests; **do not overwrite frozen artifacts** |
| `checkpoints/` | Model weights | Large files gitignored; see below for download/verify |
| `data/` | Generated datasets | Gitignored; regenerate via scripts |
| `tests/` | pytest suite | Run from repo root; requires `conda activate exp` |
| `third_party/` | Vendored upstream | Do not edit FLA/TriadicLinearAttention/cute-triadic-gdn directly |

---

## Critical Constraints

1. **TRITON_DEFAULT_FP_FUSION=0** — Every GPU script asserts this environment variable. Set it before running any script:
   ```bash
   conda activate exp
   cd triadic-gdn-inference
   $env:TRITON_DEFAULT_FP_FUSION = "0"  # PowerShell
   # or: export TRITON_DEFAULT_FP_FUSION=0  # bash
   ```

2. **Frozen artifacts are immutable** — Files under `results/` with SHA256 in `golden_manifest.json` must not be overwritten. New results get new run IDs. If a script refuses to overwrite, use a new output path.

3. **Large files (>100MB) are not in Git** — Checkpoints and bundles are referenced by SHA256 + HuggingFace URL. See `PHASE_II_ARTIFACT_INDEX.md` for values. The `gdn340m_kestrel/` checkpoint directory is gitignored but present on disk.

4. **Windows-only** — This project runs on Windows 11 with CUDA. WSL2, Linux, and macOS are not supported without porting.

5. **Python 3.12, torch 2.14.1+cu130, triton 3.9.0** — Use conda env `exp`. Other Python versions will fail on Triton kernel compilation.

---

## Script Entry Points

| Script | Purpose | Key Args |
|--------|---------|----------|
| `scripts/g1_replication_probe.py` | OPT-3 D-ratio for 340M | `--model-dir`, `--mode`, `--steps`, `--seed` |
| `scripts/g1_replication_probe_1300m.py` | OPT-3 D-ratio for 1.3B | Same as above, default model-dir is `checkpoints/gdn1300m` |
| `scripts/launch_gap_probe.py` | OPT-3 direct timing | `--mode`, `--length`, `--steps` |
| `scripts/profile_model_decode.py` | E13/E14 profiling | `--mode`, `--length`, `--steps`, `--gate-a`, `--formal` |
| `scripts/run_g1b_acceptance.py` | G1B 1.3B acceptance | `--device cpu|cuda` |
| `scripts/run_g1b_cross_model_acceptance.py` | G1B 340M/Kestrel acceptance | `--ckpt`, `--device` |
| `scripts/run_g1b_nll_gate.py` | NLL floor gate | `--model-dir` |
| `scripts/run_g1b_quality_eval.py` | Quality eval (LAMBADA) | `--model-dir`, `--device` |
| `scripts/t4_paired_blocks.py` | T4 paired statistics | `--mode`, `--length`, `--n` |
| `scripts/pluggable_probe.py` | G5 plug-and-play | `--method`, `--mode` |
| `scripts/gemv_microbench.py` | E6 operator microbench | `--config` |
| `scripts/quality_eval.py` | E18 quality matrix | `--model-dir` |

---

## Adapters

| Adapter | Checkpoint | Key Notes |
|---------|-----------|-----------|
| `src/models/gdn340m_adapter.py` | `checkpoints/gdn340m/` | Handles TIED_COPY for Kestrel (`tie_word_embeddings=true`) |
| `src/models/gdn1300m_adapter.py` | `checkpoints/gdn1300m/` | T7 geometry patch (n_head=4, head_dim=256); T10 tied lm_head |

**Important**: The 1.3B adapter constructs with `n_head=8` then rewrites to `n_head=4` to satisfy the author module's square assert. Do not edit `third_party/TriadicLinearAttention/model.py`.

---

## Results Directory Structure

| Path | Contains |
|------|----------|
| `results/end_to_end/` | Main experiment JSONs (acceptance, replication, T4, etc.) |
| `results/microbench/` | Operator-level benchmarks (fused, two_pass, bv16_w8, etc.) |
| `results/correctness/` | Golden reference tensors + `golden_manifest.json` |
| `results/quality/` | Quality eval results (LAMBADA, RULER) |
| `results/manifests/` | `environment_manifest.json`, `benchmark_manifest.json`, etc. |
| `results/research/` | Literature notes, arXiv snapshots |

---

## Tests

```bash
# From repo root
conda activate exp
cd triadic-gdn-inference
pytest tests/ -v

# Single test file
pytest tests/test_fused.py -v

# Single test
pytest tests/test_fused.py::test_fused_decode -v
```

**Note**: Some tests require CUDA. If `torch.cuda.is_available()` is False, they will skip or fail.

---

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Forgetting `TRITON_DEFAULT_FP_FUSION=0` | Every script checks this and exits immediately |
| Running from wrong directory | Scripts assume repo root as CWD; use absolute paths or `cd` first |
| Overwriting frozen artifacts | Scripts refuse to overwrite; use new run IDs/output paths |
| Editing `third_party/` files | Never edit vendored code; use adapters in `src/models/` |
| Assuming CUDA available | Check with `torch.cuda.is_available()`; many scripts work on CPU but are slow |

---

## Subdirectory AGENTS.md Files

| Path | Focus |
|------|-------|
| `checkpoints/AGENTS.md` | Model weights, download, SHA256 verification |
| `results/AGENTS.md` | Experiment outputs, manifests, traceability |
| `scripts/AGENTS.md` | Script conventions, entry points, arguments |
| `src/AGENTS.md` | Adapters, kernels, reference implementations |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
