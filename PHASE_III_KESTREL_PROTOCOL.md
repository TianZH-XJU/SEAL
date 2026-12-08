# Phase III — Kestrel WP7 Protocol (frozen)

**Status**: frozen before the Kestrel WP5 run  
**Supersedes**: `PHASE_III_KESTREL_PROTOCOL_DRAFT.md`  
**Checkpoint**: `triadic-gdn-inference/checkpoints/gdn340m_kestrel/model.safetensors`  
**Checkpoint SHA256**: `9a4ef95877a3c2bfbc67e8deedb85cc8d519b4ac24d3f2d756afab6b28c65f52` (1,467,099,456 B)  
**Config SHA256**: `69958e3836076866cff54eb6f3a953a1522fdafcfa126443dff34439fb3a37f9`  
**Tokenizer SHA256**: `a2699839c243202a04a90537576fc719283f638e90fe80feb469888275289575`  
**Geometry**: 24 layers, H=4, D=256, E=1, C=3072, conv_size=4, vocab 32000, `tie_word_embeddings=true`.

## WP0–WP3 preconditions (closed before WP5)

- WP0 `kestrel_wp0_geometry_v2_20261209_034427.json`: geometry matches; `pass=true`; 434/434 source keys mapped, 0 dropped; TIED_COPY present for `lm_head.weight`; tied embeddings and short conv confirmed.
- WP1 `kestrel_canonical_prefill_v2_20261209_034535.json`: canonical stepwise FP32 prefill deterministic; four arm initial-state SHA all `11f828dc...e3725e8`; logits finite; `pass=true`.
- WP1 oracle `kestrel_oracle_parity_20261209_034455.json`: FLA reference path max positional logits rel-L2 **6.26e-7**, top-1 agree, `pass=true`.
- WP2 `kestrel_arena_smoke_20261209_034611.json`: graph vs eager exact, pointers stable, peak 1,681 MiB, `pass=true`.
- WP3 `kestrel_graph_stress_20261209_034611.json`: 200 steps finite/pointer-stable, `pass=true`.
- WP3 `kestrel_isolation_20261209_034611.json`: C0/C2 exact, `pass=true`.
- WP3 `kestrel_full_state_wp3_20261209_034726.json`: 5/5 seeds (20267202–06), steps 1/2/4/8/16, 24 layers, rel-L2 0.

No GDN-340M state buffers, seeds, or aggregates are reused.

## WP5 confirmatory (Kestrel)

- Fresh seeds: **20266402–20266451** (50); full-state **20266502–20266506** (5).
- Aligned 127 prefill + 128th prompt token first decode + 16 decode steps.
- 6 pre-timed decode steps per arm (3 base + 3 capture/extra); static token buffer for every arm; randomized arm order; canonical cache reload.
- Per-step logits finite + per-step full state finite/pointer checks.

## Gate (fail-closed, identical to GDN-340M v6)

`SYSTEM_GATE_SUPPORTED` requires ALL:

1. graph vs baseline decode-TPOT CI lower > 1.2;
2. graph vs fused_conv_eager tokens/state-chain/first-logit SHA 50/50;
3. full-state 5/5 exact (`n_seeds=5`, `n_pass=5`, `all_pass=true`) at steps 1/2/4/8/16, full logits + 24-layer S/conv_hist;
4. health: all arms pointer-stable, logits finite, all-steps finite; pass and exit 0; no OOM;
5. protocol fields: n_tokens=16, warmup=6, static_input=true, aligned, capture_steps=[1,2,4,8,16], n_seeds_completed=50, checkpoint SHA match.

The gate script is `p8_gdn340m_gate.py` at the frozen GDN v6 hash; no Kestrel-specific gate relaxation.

## WP6 (Kestrel, exploratory)

After WP5 correctness closes: L=128/512/1024, N=16/64/128, 5 prompts/cell, cold capture vs warm request.

## Artifacts

`kestrel_confirmatory_50seed_<run>.json`, `kestrel_full_state_wp5_<run>.json`, `kestrel_gate_<run>.json`, `phase_iii_kestrel_manifest_v1.json`.

## Boundary

Two same-family D=256 checkpoints only (GDN-340M and Kestrel). No "all linear-attention models" claim. No composition with E4 4.774x or Phase I 1.809x. No paper claim before the Kestrel five-role review and a Phase III red-line amendment.
