# E32 — GDN-340M Full-Pipeline Runtime Evidence (Phase III)

**Date**: 2026-12-09  
**Status**: WP5 v6 gate candidate; five-role SIGN (CA/EA/DA/RM/NP); paper integration pending red-line amendment; v1–v5 quarantined.  
**Branch**: `phase-iii-gdn340m`  
**Checkpoint**: `gdn340m/model.safetensors`, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` (1,598,174,184 B)  
**Scope**: GDN-340M H=4, D=256, E=1, C=3072, 24 layers, conv_size=4, batch=1, FP32 adapter contract, RTX 3050 Ti Laptop 4GB.

## 1. What this adds

P6 v5 proved the runtime design on E4 (D=128). E32 ports the same four-arm design to a real D=256 checkpoint:

- fixed-address `StaticStateArena` with K=V=256, C=3072;
- fixed device token buffer (static input for every arm);
- in-place S/conv_hist updates;
- fused short-conv;
- CUDA Graph replay;
- one canonical prefill shared by all arms.

## 2. WP1: canonical prefill + oracle parity

- Canonical implementation: shared stepwise FP32 reference prefill, independent of arm `decode_mode`.
- 128-token prompt; deterministic across two runs: logits SHA equal, state SHA equal.
- Four named arms start from identical state hashes:
  `baseline_two_pass`, `fused_eager`, `fused_conv_eager`, `graph_fused_conv`.
- FLA reference path (`fused_recurrent` semantics; CPU shim, see oracle artifact) on 32 tokens:
  - max positional logits rel-L2 **1.83e-6** (tolerance 1e-2);
  - 24 recurrent states max rel-L2 **9.46e-7**;
  - 24 conv histories max rel-L2 **5.85e-7**;
  - top-1 100%.
- WP0 pytest: 20/20 passed.

## 3. WP2/WP3: arena, Graph, stress

- Aligned smoke: graph vs arena eager logits/state SHA equal, rel-L2 0, pointers stable, peak 1,681 MiB.
- 200-step Graph stress: finite, pointers unchanged, pointer-stable at steps 1/2/8/32/200.
- Isolation C0/C2: two arena sessions exact; arena vs dict logits exact.
- Full-state v6: 5 seeds `20266902–20266906`, steps 1/2/4/8/16, 24 layers:
  - full logits, S, conv_hist: all SHA equal, max rel-L2 **0.0**;
  - tokens match 5/5; summary `n_seeds=5`, `n_pass=5`.

## 4. WP5 v6: 50-seed confirmatory (quiet run)

Seeds `20266802–20266851`; aligned 127 prefill + 128th prompt token first decode + 16 decode steps; **6 pre-timed decode steps per arm** (3 base + 3 capture/extra warmup); **static token buffer for every arm**; randomized arm order; canonical cache reload. Graph capture records one additional forward inside the graph capture; the canonical cache is reloaded before the timed loop, so that recorded step is not part of the 6 warmup decodes and cannot affect timed state. The run had no concurrent GPU jobs or heavy audit I/O.

| Arm / contrast | Speedup vs baseline | 95% CI |
|---|---|---|
| fused_eager | 1.056× | [1.042, 1.071] |
| fused_conv_eager | 1.126× | [1.111, 1.141] |
| **graph_fused_conv** | **2.621×** | **[2.594, 2.650]** |

Median sensitivity (per-seed ratio median, 10k bootstrap): graph **2.605× [2.564, 2.641]**. Per-seed TPOT is the upper median (9th of 16) of per-token wall times; the aggregate is a geometric mean of per-seed ratios.

Cross-arm:

| Contrast | Speedup | 95% CI |
|---|---|---|
| graph vs fused_conv_eager | **2.328×** | [2.306, 2.351] |
| graph vs fused_eager | 2.481× | [2.460, 2.504] |
| fused_conv vs fused_eager | 1.066× | [1.052, 1.080] |

Correctness: graph vs fused_conv_eager tokens, state-digest chain, first-logit SHA **50/50**; all pointer/finite/all-steps-finite checks pass (200/200 arm rows); peak 1,658 MiB; `pass=true`, `exit_code=0`.

## 5. Gate

`gdn340m_gate_v6_20261209_031444.json`:

- CI lower **2.594 > 1.2**;
- correctness 50/50;
- full-state 5/5 (`n_seeds=5`, `n_pass=5`);
- health: pointer/finite/all-steps finite, exit codes 0, 50 seeds, checkpoint SHA match;
- protocol fields: n_tokens=16, warmup=6, static_input=true, aligned, capture_steps=[1,2,4,8,16];
- verdict: **SYSTEM_GATE_SUPPORTED**.

## 6. Artifacts

- `gdn340m_confirmatory_v6_50seed_20261209_030655.json` (+ `.log`)
- `gdn340m_full_state_v6_20261209_031353.json`
- `gdn340m_gate_v6_20261209_031444.json`
- `gdn340m_arena_smoke_aligned_20261209_015941.json`
- `gdn340m_graph_stress_20261209_015906.json`
- `gdn340m_isolation_20261209_020949.json`
- `gdn340m_canonical_prefill_v3_20261209_023642.json`
- `gdn340m_oracle_parity_state_20261209_021055.json`
- `phase_iii_gdn340m_manifest_v4.json` (29 entries, canonical LF; 16 quarantined, 12 superseded)
- `phase_iii_gdn340m_manifest_v4_provenance.json`

## 7. Quarantine

`phase_iii_gdn340m_manifest_v4.json` marks 16 artifacts `quarantined`; they must not be cited:

- v1: misaligned 128-prefill smoke/full-state, pre-fix 50-seed confirmatory and gate;
- v2: order/gate-defect confirmatory, full-state, fail-open gate;
- v3: pre-finite-hardening confirmatory;
- v4: post-freeze gate fix and its gate artifacts;
- v5: concurrent-load contaminated confirmatory (`gdn340m_confirmatory_v5_50seed_20261209_025801.json`);
- pilot and harness smoke (not gate-bearing).

Twelve superseded protocol/manifest files are listed separately in the manifest.

## 8. Boundary

- This is GDN-340M only; no Kestrel, no cross-model generality, no cold-start, no long-sequence claim.
- Do not compose 2.621× with E4 4.774× or Phase I 1.809×.
- Paper claim requires five-role review, a new Phase III red-line amendment, and a separate paper integration.
- Direction C / INT8 remains STOPPED.
- Companion Kestrel WP7 evidence: `submission/artifacts/E34_KESTREL_RUNTIME_EVIDENCE.md` (five-role SIGN (CA/EA/DA/RM/NP)).
