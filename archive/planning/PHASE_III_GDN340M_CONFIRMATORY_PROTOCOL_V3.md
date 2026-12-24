# Phase III — GDN-340M WP5 Confirmatory Protocol v3

**Status**: pre-registered before the v3 run  
**Supersedes**: v2 (seeds 20265402–51)  
**Reason**: v2 timing started before oracle state/conv parity, 200-step stress and isolation were complete; the gate did not encode protocol condition 4. v3 closes order and gate-integrity conditions with fresh seeds.

## Preconditions already closed before v3

- WP1 four-arm canonical state parity + FLA logits/24-state/conv parity (`gdn340m_oracle_parity_state_20261209_021055.json`).
- WP2 aligned smoke (`gdn340m_arena_smoke_aligned_202609...`).
- WP3 200-step stress (`gdn340m_graph_stress_20261209_015906.json`) and C0/C2 isolation (`gdn340m_isolation_20261209_020949.json`).
- WP3 full-state v2 5/5 (seeds 20265502–06).

## v3 run

- Checkpoint `57845cde...e41551`, H=4/D=256/E=1/C=3072/24 layers/conv4.
- Seeds: **20265602–20265651** (50 new).
- Full-state: **20265702–20265706** (5 new).
- Aligned 127 prefill + 128th prompt token first decode + 16 decode steps.
- 3 warmup steps per arm; cache reloaded before timed loop; randomized arm order.
- All arms start from one canonical cache.

## Gate (fail-closed)

`SYSTEM_GATE_SUPPORTED` requires ALL:

1. graph vs baseline decode-TPOT CI lower > 1.2;
2. graph vs fused_conv_eager tokens/state-chain/first-logit SHA 50/50;
3. full-state 5/5 exact, steps 1/2/4/8/16, full logits + 24-layer S/conv_hist;
4. health: all arms pointer-stable and logits finite; no OOM/non-finite/pointer instability;
5. protocol fields: n_tokens=16, warmup=3, aligned protocol, capture_steps=[1,2,4,8,16].

Gate script enforces seeds, protocol fields, conditions 1–4. No ad hoc seeds after inspection.

## Artifacts

`gdn340m_confirmatory_v3_50seed_<run>.json`, `gdn340m_full_state_v3_<run>.json`, `gdn340m_gate_v3_<run>.json`, manifest/provenance v3.

## Boundary

GDN-340M only; no paper claim before five-role review; no composition with E4 4.774x or Phase I 1.809x; no Kestrel/cross-model generalization.
