# Phase III — GDN-340M WP5 Confirmatory Protocol

**Status**: pre-registered before the 50-seed run  
**Date**: 2026-12-09  
**Branch**: `phase-iii-gdn340m`  
**Checkpoint**: `triadic-gdn-inference/checkpoints/gdn340m/model.safetensors`, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551`.

## 1. Scope

GDN-340M, H=4, D=256, E=1, C=3072, 24 layers, conv_size=4, batch=1, FP32 adapter contract, RTX 3050 Ti Laptop 4GB.

Primary question: does the P6 v5 runtime design (fixed-address arena + fused short-conv + CUDA Graph) transfer to this real D=256 checkpoint with a system-level decode-TPOT gain?

## 2. Protocol

Aligned prompt/decode:

1. 128-token prompt.
2. Canonical prefill 127 tokens.
3. 128th prompt token as the first decode input exactly once.
4. 16 greedy decode steps; 16 generated tokens; last generated token not fed again.
5. All arms start from the same canonical prefill cache (S/conv_hist hashes equal).

Arms:

| Arm | Recurrent | Conv | Runtime |
|---|---|---|---|
| A0 baseline_two_pass | two-pass | Torch chain | eager |
| A1 fused_eager | fused | Torch chain | eager |
| A2 fused_conv_eager | fused | fused short-conv | eager |
| A3 graph_fused_conv | fused | fused short-conv | CUDA Graph |

Arm order randomized per seed; order persisted.

## 3. Seeds

- Confirmatory: **20265202–20265251** (50 new seeds).
- Full-state check: **20265302–20265306** (5 separate seeds), steps 1/2/4/8/16.
- Pilot seeds 20265102–20265111 are excluded from confirmatory statistics.

## 4. Metrics and statistics

- Primary: per-seed decode TPOT = token-to-token wall latency, prefill excluded; median of 16 decode steps (P6-compatible upper median, 9th sorted).
- Report conventional median (average of 8th/9th) as sensitivity.
- Paired per-seed ratio `A0 / A3`; geometric mean; 10,000-resample paired bootstrap, seed 20261205; 95% CI.
- Report absolute latency, p50/p90/p95, regression count, arm order, peak memory, exit code.
- Secondary: A1/A2 vs A0; A3 vs A2; total loop descriptive only.

## 5. Gate

`SYSTEM_GATE_SUPPORTED` requires all:

1. A3 vs A0 decode-TPOT CI lower **> 1.2**;
2. A3 vs A2 generated tokens, state-digest chain, first-logit SHA **50/50**;
3. 5-seed full-state (steps 1/2/4/8/16, full logits + 24-layer S/conv_hist) **5/5** exact;
4. no OOM/non-finite/pointer corruption.

If CI upper <1.2: `GATE_12X_NOT_SUPPORTED` (honest negative).
If CI overlaps 1.2: `INCONCLUSIVE`; no ad hoc extra seeds.

## 6. Artifacts

- `results/phase_iii/gdn340m_confirmatory_50seed_<run>.json`
- `results/phase_iii/gdn340m_full_state_<run>.json` (new 5 seeds)
- `results/phase_iii/gdn340m_gate_<run>.json`
- `results/manifests/phase_iii_gdn340m_wp5_manifest.json` + provenance.

## 7. Stop rules

- Any correctness/full-state failure stops timing analysis; fix and rerun with new IDs.
- No threshold or seed changes after inspecting confirmatory results.
- No paper/system-gate claim before five-role review.
- No composition with E4 4.774x or Phase I 1.809x.
