# E31 P6 v5: Aligned Prompt Decode + Full-State Correctness

**Date**: 2026-12-08  
**Status**: P6 v5 confirmatory run complete; `SYSTEM_GATE_SUPPORTED`; protocol/stats/full-state/process audits PASS; five-role SIGN (CA/EA/DA/RM/NP).  
**Scope**: E4 383M, RTX 3050 Ti Laptop 4GB, batch=1, BF16, 16-token decode. No cross-model or cold-start claim.

## 1. Why v5

P6 v4 pre-filled all 128 prompt tokens and then fed the 128th prompt token again as the first decode input. All four arms did this identically, so v4's relative comparison was internally valid, but the executed workload differed from the described "128-token prompt + 16 generated tokens".

v5 fixes this without touching v4:

- prefill **127** prompt tokens;
- feed the **128th prompt token** as the first decode input;
- run 16 greedy decode steps (16 generated tokens);
- all four arms use the same sequence.

Protocol: `PHASE_II_P6_V5_PROTOCOL.md`, SHA256 `ecf6b2ad859ec1ca...`; frozen before the run.

## 2. Confirmatory result (50 new seeds: 20264302-20264351)

Primary: `baseline_two_pass / graph_fused_conv` **median decode TPOT**. Each per-seed value is the upper median of the 16 decode-step wall times; the aggregate is the 50-seed geometric mean.

| Arm | Speedup vs baseline | 95% CI |
|---|---|---|
| fused_eager | 1.041× | [1.025, 1.056] |
| fused_conv_eager | 1.101× | [1.084, 1.118] |
| **graph_fused_conv** | **4.774×** | **[4.603, 4.940]** |

Cross-arm decomposition (inverse of the stored time ratios):

| Contrast | Speedup | 95% CI |
|---|---|---|
| graph_fused_conv vs fused_conv_eager | **4.336×** | [4.163, 4.501] |
| graph_fused_conv vs fused_eager | 4.588× | [4.429, 4.739] |
| fused_conv_eager vs fused_eager (conv layer) | 1.058× | [1.042, 1.075] |

Correctness in the 50 seeds: graph vs fused-conv eager generated tokens, state-digest chain, and step-0 logit SHA **50/50 identical**. Baseline-vs-optimized disclosure: first-step top-1 **50/50**; token agreement **49/50 exact**, one seed **8/16** (min 0.5); first-step logits max rel-L2 **1.01e-2** (8/50 nonzero).

Approximate total-loop ratio: **3.824x [3.732, 3.917]**, descriptive only; prefill is CPU-side unsynchronized and graph capture/restore setup is excluded.

## 3. Full-state correctness (5 seeds: 20264402-20264406)

Artifact: `results/phase_ii/p6_end_to_end/p6_full_state_v5_20261208_224939.json`

For steps **1, 2, 4, 8, 16**, compared graph_fused_conv vs fused_conv_eager:

- full-vocabulary bf16 logits compared after an injective FP32 cast: SHA equal on all 5 seeds × 5 steps;
- full per-layer recurrent state `S` and `conv_hist`: SHA equal on all layers and steps;
- full-tensor rel-L2 and max-abs: **0.0** for logits, S, and conv_hist;
- generated tokens match on all 5 seeds.

| Check | Result |
|---|---|
| seeds | 5/5 pass |
| steps | 1, 2, 4, 8, 16 |
| max logits rel-L2 | 0.0 |
| max S rel-L2 | 0.0 |
| max conv_hist rel-L2 | 0.0 |
| full-state gate | **PASS** |

## 4. Gate

`p6_gate_derivation_v5_20261208_224416_pinned.json`:

- primary CI lower **4.603 > 1.2**;
- 50/50 correctness gate;
- 5/5 full-state gate;
- verdict: **SYSTEM_GATE_SUPPORTED**.

## 5. Artifacts and provenance

| Artifact | SHA256 (prefix) | Bytes |
|---|---|---|
| `p6_full_v5_20261208_224416.json` | `6c20351a191f9fbc...` | 671,142 (worktree) |
| `p6_full_state_v5_20261208_224939.json` | `8b2a660b87df6087...` | 259,616 (worktree) |
| `p6_gate_derivation_v5_20261208_224416_pinned.json` | `e84f24f9f61dd65a...` | 2,331 (worktree) |
| `PHASE_II_P6_V5_PROTOCOL.md` | `ecf6b2ad859ec1ca...` | 2,919 |
| `p6_end_to_end_system.py` | `2dd7b8b41b84eeca...` | 20,187 (worktree) |
| `p6_full_state_correctness.py` | `a17b8f5e3450f2b2...` | 9,183 (worktree) |

The table hashes are canonical LF Git-blob hashes; bytes are worktree sizes (CRLF differs). Manifest: `results/manifests/p6_v5_manifest_v2.json` (10 entries, includes the pinned gate generator and protocol sidecar); provenance: `results/manifests/p6_v5_provenance_v2.json`. The v1 manifest/provenance are historical. Pinned v5 gate generator: `triadic-gdn-inference/scripts/p6_gate_derivation.py` with `--full-state`; the pinned reproduction is `p6_gate_derivation_v5_20261208_224416_pinned.json`. Checkpoint `295ecd66...`, GPU `RTX 3050 Ti`, torch `2.14.1+cu130`, triton `3.9.0`.

## 6. Boundary

- v4 artifact is unchanged and still valid for its own protocol; v5 is a new aligned protocol.
- v5 is still E4/3050 Ti/batch=1/16-token decode. It does not establish cross-model runtime, cold-start, or long-sequence behavior.
- Phase I remains **1.809x** operator and **1.032653x/1.026383x** model (L128/L512), always reported together; the operator path remains `GATE_12X_NOT_SUPPORTED`. Do not compose v5 4.774x with Phase I or E7 1.026-1.033x.
- Cross-model Graph+fused-conv runtime remains not implemented; see `archive/audits/reviews/P6_CROSS_MODEL_RUNTIME_BLOCKERS_20261208.md`.
