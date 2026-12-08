# E32 — GDN-340M Full-Pipeline Runtime Evidence (Phase III)

**Date**: 2026-12-09  
**Status**: WP5 v4 gate candidate; five-role review pending; v2/v3 quarantined.
**Branch**: `phase-iii-gdn340m`  
**Checkpoint**: `gdn340m/model.safetensors`, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` (1,598,174,184 B)  
**Scope**: GDN-340M H=4, D=256, E=1, C=3072, 24 layers, conv_size=4, batch=1, FP32 adapter contract, RTX 3050 Ti Laptop 4GB.

## 1. What this adds

P6 v5 proved the runtime design on E4 (D=128). E32 ports the same four-arm design to a real D=256 checkpoint:

- fixed-address `StaticStateArena` with K=V=256, C=3072;
- fixed device token buffer;
- in-place S/conv_hist updates;
- fused short-conv;
- CUDA Graph replay;
- one canonical prefill shared by all arms.

## 2. WP1: canonical prefill + oracle parity

- Canonical implementation: shared stepwise FP32 reference prefill, independent of arm `decode_mode`.
- 128-token prompt; deterministic across two runs: logits SHA equal, state SHA equal.
- Four named arms start from identical state hashes:
  `baseline_two_pass`, `fused_eager`, `fused_conv_eager`, `graph_fused_conv`.
- Official FLA `fused_recurrent` oracle on 32 tokens:
  - max positional logits rel-L2 **1.83e-6** (tolerance 1e-2);
  - 24 recurrent states max rel-L2 **9.46e-7**;
  - 24 conv histories max rel-L2 **5.85e-7**;
  - top-1 100%.
- WP0 pytest: 20/20 passed.

## 3. WP2/WP3: arena, Graph, stress

- Aligned smoke: graph vs arena eager logits/state SHA equal, rel-L2 0, pointers stable, peak 1,681 MiB.
- 200-step Graph stress: finite, pointers unchanged, pointer-stable at steps 1/2/8/32/200.
- Isolation C0/C2: two arena sessions exact; arena vs dict logits exact.
- Full-state v2: 5 seeds `20265902–20265906`, steps 1/2/4/8/16, 24 layers:
  - full logits, S, conv_hist: all SHA equal, max rel-L2 **0.0**;
  - tokens match 5/5.

## 4. WP5 v2: 50-seed confirmatory

Seeds `20265802–20265851`; aligned 127 prefill + 128th prompt token first decode + 16 decode steps; 3 warmup steps per arm; randomized arm order.

| Arm / contrast | Speedup vs baseline | 95% CI |
|---|---|---|
| fused_eager | 1.043× | [1.025, 1.062] |
| fused_conv_eager | 1.132× | [1.110, 1.156] |
| **graph_fused_conv** | **2.849×** | **[2.801, 2.901]** |

Cross-arm:

| Contrast | Speedup | 95% CI |
|---|---|---|
| graph vs fused_conv_eager | **2.515×** | [2.480, 2.555] |
| graph vs fused_eager | 2.732× | [2.694, 2.771] |
| fused_conv vs fused_eager | 1.086× | [1.065, 1.108] |

Correctness: graph vs fused_conv_eager tokens, state-digest chain, first-logit SHA **50/50**; all pointer/finite checks pass; peak 1,656 MiB.

## 5. Gate

`gdn340m_gate_v4b_20261209_024432.json`:

- CI lower **2.801 > 1.2**;
- correctness 50/50;
- full-state 5/5;
- verdict: **SYSTEM_GATE_SUPPORTED**.

## 6. Artifacts

- `gdn340m_confirmatory_v4_50seed_20261209_023746.json`
- `gdn340m_full_state_v4_20261209_024432.json`
- `gdn340m_gate_v4b_20261209_024432.json`
- `gdn340m_arena_smoke_aligned_20261209_015941.json`
- `gdn340m_graph_stress_20261209_015906.json`
- `gdn340m_isolation_20261209_020949.json`
- `gdn340m_canonical_prefill_20261209_014428.json`
- `gdn340m_oracle_parity_state_20261209_021055.json`
- `phase_iii_gdn340m_manifest_v3.json` (27 entries, canonical LF; 11 quarantined v1/v2/v3/pilot/non-b-gate artifacts)
- `phase_iii_gdn340m_manifest_v3_provenance.json`

## 7. Quarantine

Pre-fix artifacts are marked `quarantined` in the consolidated manifest and must not be cited:

- old smoke/full-state with mislabeled 128-prefill protocol;
- v1 50-seed confirmatory and gate (pre-warmup/pre-fix);
- v1 full-state.

## 8. Boundary

- This is GDN-340M only; no Kestrel, no cross-model generality, no cold-start, no long-sequence claim.
- Do not compose 2.929× with E4 4.774× or Phase I 1.809×.
- Paper claim requires five-role review and a separate paper integration.
- Direction C / INT8 remains STOPPED.
