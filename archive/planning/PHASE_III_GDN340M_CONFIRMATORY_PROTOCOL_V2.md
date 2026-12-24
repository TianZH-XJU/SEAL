# Phase III — GDN-340M WP5 Confirmatory Protocol v2

**Status**: pre-registered before the v2 run  
**Supersedes**: `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL.md` (v1, seeds 20265202–51)  
**Reason**: WP2/WP3 aligned-prefill labels were corrected; all arms now receive 3 warmup decode steps; full-state checker now uses prefill 127 + 128th prompt token. v1 timing remains a valid exploratory run but is not the gate-bearing confirmation.

## 1. Fixed setup

- Checkpoint `gdn340m/model.safetensors`, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551`.
- Geometry H=4, D=256, E=1, C=3072, 24 layers, conv_size=4, batch=1, FP32 adapter contract, RTX 3050 Ti 4GB.
- Aligned protocol: canonical prefill 127 tokens; 128th prompt token as first decode input exactly once; 16 greedy decode steps.
- All arms start from the same canonical cache.
- Each arm receives 3 warmup decode steps, then the cache is reloaded before timed decode.
- Arm order randomized per seed.

## 2. New seeds

- Confirmatory: **20265402–20265451** (50 new seeds).
- Full-state: **20265502–20265506** (5 new seeds), steps 1/2/4/8/16.
- v1 seeds (20265202–51) and pilot seeds (20265102–11) are excluded.

## 3. Gate

`SYSTEM_GATE_SUPPORTED` requires:

1. A3 graph_fused_conv vs A0 baseline_two_pass decode-TPOT CI lower **> 1.2**;
2. A3 vs A2 fused_conv_eager tokens, state-digest chain, first-logit SHA **50/50**;
3. 5-seed full-state 5/5 exact (full logits + 24-layer S/conv_hist, rel-L2 0);
4. no OOM/non-finite/pointer instability.

If CI upper <1.2: `GATE_12X_NOT_SUPPORTED`. If CI overlaps 1.2: `INCONCLUSIVE`; no ad hoc extra seeds.

## 4. Artifacts

- `gdn340m_confirmatory_v2_50seed_<run>.json`
- `gdn340m_full_state_v2_<run>.json`
- `gdn340m_gate_v2_<run>.json`
- `phase_iii_gdn340m_wp5_manifest_v2.json` + provenance.

## 5. Boundary

No paper claim until five-role review; no composition with E4 4.774x or Phase I 1.809x; no cross-model generalization.
