# E34 — Kestrel Full-Pipeline Runtime Evidence (Phase III WP7)

**Date**: 2026-12-09  
**Status**: WP5 gate candidate; five-role SIGN (CA/EA/DA/RM/NP); Kestrel WP6 pending.  
**Branch**: `phase-iii-wp6-wp7`  
**Checkpoint**: `gdn340m_kestrel/model.safetensors`, SHA256 `9a4ef95877a3c2bfbc67e8deedb85cc8d519b4ac24d3f2d756afab6b28c65f52` (1,467,099,456 B)  
**Config SHA256**: `69958e3836076866cff54eb6f3a953a1522fdafcfa126443dff34439fb3a37f9`  
**Tokenizer SHA256**: `a2699839c243202a04a90537576fc719283f638e90fe80feb469888275289575`  
**Scope**: Kestrel (GDN-340M fine-tune, tied embeddings), H=4, D=256, E=1, C=3072, 24 layers, conv_size=4, batch=1, FP32 adapter contract, RTX 3050 Ti 4GB.

## 1. What this adds

GDN-340M v6 proved the four-arm runtime on one real D=256 checkpoint. Kestrel repeats WP0–WP5 with an independent checkpoint (tied embeddings, same geometry) under the frozen `PHASE_III_KESTREL_PROTOCOL.md`. No GDN-340M state buffers, seeds, or aggregates are reused.

## 2. WP0: checkpoint, mapping, tied embeddings

- `kestrel_wp0_geometry_v2_20261209_034427.json`: `pass=true`.
- Geometry: 24 layers, H=4, D=256, E=1, C=3072, conv=4, vocab 32000.
- Mapping: **434/434** source keys mapped, **0** dropped, 24 bridge entries, 73 target-only zero-init entries.
- `tie_word_embeddings=true`: `lm_head.weight` produced by **TIED_COPY** from `model.embeddings.weight`.
- The first WP0 attempt (`kestrel_wp0_geometry_20261209_034352.json`) is quarantined: it reused the GDN-340M untied pass condition, not a geometry failure.

## 3. WP1: canonical prefill + oracle parity

- `kestrel_canonical_prefill_v2_20261209_034535.json`: `pass=true`.
- Canonical stepwise FP32 prefill deterministic across two runs.
- Four named arms start from identical combined state SHA `11f828dc...e3725e8`; all logits/state finite.
- `kestrel_oracle_parity_20261209_034455.json`: FLA reference path max positional logits rel-L2 **6.26e-7**, top-1 agree, `pass=true`.

## 4. WP2/WP3: arena, Graph, stress

- `kestrel_arena_smoke_20261209_034611.json`: graph vs eager logits/state exact, pointers stable, peak 1,681 MiB.
- `kestrel_graph_stress_20261209_034611.json`: 200 steps finite/pointer-stable.
- `kestrel_isolation_20261209_034611.json`: C0/C2 exact.
- `kestrel_full_state_wp3_20261209_034726.json`: 5 seeds `20267202–20267206`, steps 1/2/4/8/16, 24 layers, rel-L2 **0.0**.

## 5. WP5: 50-seed confirmatory (quiet run)

Seeds `20266402–20266451`; aligned 127 prefill + 128th prompt token first decode + 16 decode steps; **6 pre-timed decode steps per arm**; static token buffer for every arm; randomized arm order; canonical cache reload.

| Arm / contrast | Speedup vs baseline | 95% CI |
|---|---|---|
| fused_eager | 1.059× | [1.046, 1.072] |
| fused_conv_eager | 1.127× | [1.110, 1.145] |
| **graph_fused_conv** | **2.782×** | **[2.748, 2.817]** |

Median sensitivity: graph **2.745× [2.704, 2.806]**.

Cross-arm:

| Contrast | Speedup | 95% CI |
|---|---|---|
| graph vs fused_conv_eager | **2.468×** | [2.443, 2.495] |
| graph vs fused_eager | 2.626× | [2.607, 2.647] |
| fused_conv vs fused_eager | 1.064× | [1.052, 1.076] |

Correctness: graph vs fused_conv_eager tokens, state-digest chain, first-logit SHA **50/50**; 200/200 arm rows pointer/finite/all-steps finite; peak 1,658 MiB; `pass=true`, `exit_code=0`.

## 6. Gate

`kestrel_gate_20261209_035626.json`:

- CI lower **2.748 > 1.2**;
- correctness 50/50;
- full-state 5/5 (`n_seeds=5`, `n_pass=5`);
- health: pointer/finite/all-steps finite, exit codes 0, 50 seeds, checkpoint SHA match;
- protocol fields: n_tokens=16, warmup=6, static_input=true, aligned, capture_steps=[1,2,4,8,16];
- verdict: **SYSTEM_GATE_SUPPORTED**.

## 6b. WP6 exploratory (Kestrel)

`kestrel_amortization_v2_20261209_043621.json`: L=128/512/1024 x N=16/64/128, 5 prompts/cell, tokens all match. Decode ratio 2.48-2.71; capture 20.6-23.8 ms; canonical stepwise prefill 4.05/16.50/32.66 s; warm-request graph saving only 0.25-0.32 s at N=16, so the request-level gain is prefill-bound. Breakeven 1.30-1.55 decode tokens. Exploratory, not gate-bearing.

## 7. Artifacts

- `kestrel_confirmatory_50seed_20261209_034848.json` (+ `.log`)
- `kestrel_full_state_wp5_20261209_035538.json`
- `kestrel_gate_20261209_035626.json`
- `kestrel_wp0_geometry_v2_20261209_034427.json`
- `kestrel_canonical_prefill_v2_20261209_034535.json`
- `kestrel_oracle_parity_20261209_034455.json`
- `kestrel_arena_smoke_20261209_034611.json`
- `kestrel_graph_stress_20261209_034611.json`
- `kestrel_isolation_20261209_034611.json`
- `kestrel_full_state_wp3_20261209_034726.json`
- `phase_iii_kestrel_manifest_v1.json` (21 entries, canonical LF; 1 quarantined, 1 superseded)
- `kestrel_amortization_v2_20261209_043621.json` (WP6 exploratory)
- `phase_iii_kestrel_manifest_v1_provenance.json`

## 8. Boundary

- Two same-family D=256 checkpoints only (GDN-340M and Kestrel); no "all linear-attention models" claim.
- Do not compose 2.782× with E4 4.774×, GDN-340M 2.621×, or Phase I 1.809×.
- Kestrel five-role SIGN complete; paper under E35 (five-role SIGN).
- Kestrel WP6 (L=128/512/1024) is exploratory and pending.
- Direction C / INT8 remains STOPPED.
