# Phase II P6 v5 Pre-Registration: Aligned Prompt Decode + Full-State Evidence

**Status**: frozen before run
**Date**: 2026-12-08
**Supersedes for new runs**: P6 v4 protocol (v4 artifact remains frozen and is not modified)

## 1. Why v5 exists

P6 v4 pre-filled the full 128-token prompt and then fed the 128th prompt token again as the
first decode input. All four arms did this identically, so the relative comparison is still
internally valid, but the executed workload is not the described "128-token prompt + 16
generated tokens". v5 fixes the alignment and adds stronger multi-step correctness evidence.

## 2. Aligned protocol

Per seed:

1. Draw a 128-token prompt `input_ids` (same generator/seed as v4).
2. Prefill the first **127** tokens: `input_ids[:, :-1]`.
3. Use the 128th prompt token `input_ids[:, -1:]` as the first decode input.
4. Run **16 greedy decode steps**; each step feeds the previous token and selects `argmax`.
5. 16 generated tokens are recorded; the last generated token is not fed again.
6. All four arms use this same sequence and the same seed/input.

This preserves 16 timed decode steps while making the first decode consume the final prompt
token exactly once.

## 3. Arms and metrics

Arms (unchanged):

| Arm | Recurrent | Short conv | Runtime |
|---|---|---|---|
| baseline_two_pass | two-pass | Torch chain | Eager |
| fused_eager | fused | Torch chain | Eager |
| fused_conv_eager | fused | Fused conv | Eager |
| graph_fused_conv | fused | Fused conv | CUDA Graph |

Primary metric: **decode TPOT** = token-to-token wall latency, prefill excluded.
Total-loop ratio is descriptive only; graph capture/restore setup is excluded.
Correctness is graph_fused_conv vs fused_conv_eager (its own eager path), not vs baseline.

## 4. Seeds

New disjoint 50 seeds: **20264302–20264351**. No v4/E30 seed is reused.

## 5. Pre-registered gate

- Primary: bootstrap 95% CI lower bound of `baseline_two_pass / graph_fused_conv` decode TPOT
  **> 1.2** (same gate as v4).
- Correctness: for every seed, graph and fused_conv_eager must agree on:
  - generated token sequence;
  - step-0 logits SHA256;
  - state digest chain.
- Full-state evidence (separate artifact, 5 seeds): at steps 1/2/4/8/16, full-vocabulary
  logits and full per-layer S/conv_hist hashes must match exactly, with rel-L2/max-abs
  reported. If the full-state check fails, v5 cannot claim `SYSTEM_GATE_SUPPORTED`.
- If the gate fails, record it as an honest negative; do not tune on the 50 seeds.

## 6. Artifacts

- `results/phase_ii/p6_end_to_end/p6_full_v5_<run>.json` (new run ID)
- `results/phase_ii/p6_end_to_end/p6_full_state_v5_<run>.json`
- `results/manifests/p6_v5_manifest.json` + provenance sidecar
- v4 artifacts remain untouched.

## 7. Scope

E4 383M, RTX 3050 Ti Laptop 4GB, batch=1, BF16, 16-token decode. No cross-model or
cold-start claim. No composition with Phase I 1.809x or E7 1.026–1.033x.
