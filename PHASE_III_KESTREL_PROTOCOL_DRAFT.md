# Phase III — Kestrel WP7 Protocol (draft; freeze only after GDN-340M five-role sign)

**Status**: draft, not frozen, no Kestrel GPU run yet  
**Checkpoint**: `triadic-gdn-inference/checkpoints/gdn340m_kestrel/model.safetensors`  
**Checkpoint SHA256**: `9a4ef95877a3c2bfbc67e8deedb85cc8d519b4ac24d3f2d756afab6b28c65f52`  
**Config SHA256**: `69958e3836076866cff54eb6f3a953a1522fdafcfa126443dff34439fb3a37f9`  
**Geometry**: 24 layers, H=4, D=256, E=1, C=3072, conv_size=4, vocab 32000, tied embeddings.

## Preconditions (WP0–WP3 for Kestrel, all before any WP5 timing)

1. WP0: geometry/config/tokenizer/mapping freeze; `tie_word_embeddings=true` TIED_COPY verified; checkpoint SHA and tokenizer SHA recorded; pytest suite green.
2. WP1: canonical stepwise FP32 prefill deterministic; four arm initial-state hashes equal; FLA logits + 24-layer S/conv parity; logits finite.
3. WP2: aligned arena smoke graph vs eager exact; pointer stable.
4. WP3: 200-step stress finite/pointer-stable; C0/C2 isolation; multi-step full-state exact at steps 1/2/4/8/16.
5. No GDN-340M state buffers, seeds or aggregates reused.

## WP5 confirmatory (Kestrel)

No WP7 run or paper claim before the GDN-340M v6 five-role sign and a new Phase III red-line amendment.

- Fresh seeds: **20266402–20266451** (50); full-state **20266502–20266506** (5).
- Aligned 127 prefill + 128th prompt token first decode + 16 decode steps.
- 6 pre-timed decode steps per arm; static token buffer for all arms; randomized arm order; canonical cache reload.
- Per-step logits finite + per-step full state finite/pointer checks.

## Gate (fail-closed, identical to GDN-340M v6)

`SYSTEM_GATE_SUPPORTED` requires ALL:

1. graph vs baseline decode-TPOT CI lower > 1.2;
2. graph vs fused_conv_eager tokens/state-chain/first-logit SHA 50/50;
3. full-state 5/5 exact (`n_seeds=5`, `n_pass=5`, `all_pass=true`) at steps 1/2/4/8/16, full logits + 24-layer S/conv_hist;
4. health: all arms pointer-stable, logits finite, all-steps finite; pass and exit 0; no OOM;
5. protocol fields: n_tokens=16, warmup=6, static_input=true, aligned, capture_steps=[1,2,4,8,16], n_seeds_completed=50, checkpoint SHA match.

## WP6 (Kestrel)

After WP5 correctness closes: L=128/512/1024, N=16/64/128, 5 prompts/cell, cold capture vs warm request; exploratory.

## Boundary

Two same-family D=256 checkpoints only. No "all linear-attention models" claim. No composition with E4 4.774x or Phase I 1.809x. No paper claim before Kestrel five-role review.

## Freeze checklist (fill before run)

- [ ] Kestrel WP0 artifact hash pinned
- [ ] Kestrel WP1 oracle parity artifact hash pinned
- [ ] Kestrel WP2/WP3 artifacts pinned
- [ ] Kestrel protocol SHA256 sidecar committed
- [ ] harness/gate script hashes recorded (identical to GDN v6 or explicitly versioned)
