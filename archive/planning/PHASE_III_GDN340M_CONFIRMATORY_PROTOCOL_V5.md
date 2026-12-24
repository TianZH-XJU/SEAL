# Phase III — GDN-340M WP5 Confirmatory Protocol v5

**Status**: pre-registered before the v5 run  
**Supersedes**: v4 (seeds 20265802–51)  
**Reason**: v4's gate script was corrected after the v4 protocol freeze (the frozen gate produced a false-negative `health_gate=false` because `n_seeds_completed` was absent). v5 freezes the final fail-closed gate and closes the warmup/static-input asymmetry before any timing.

## Preconditions already closed

- WP1 four-arm canonical state parity + FLA logits/24-state/conv parity.
- WP2 aligned smoke; WP3 200-step stress, C0/C2 isolation, full-state.
- WP0 v2 geometry/config freeze; WP1 v3 canonical prefill with logits_finite.
- v2/v3/v4 runs are exploratory/quarantined, not gate-bearing.

## v5 fairness changes (frozen before run)

- Every arm receives **6 pre-timed decode steps**: 3 base warmup + 3 additional (graph capture warmup for A3, extra warmup for eager arms).
- Every arm uses a **preallocated static token buffer** (`fill_` per step); no per-step tensor allocation in any arm.
- All arms start from the same canonical cache after warmup.
- 3 capture warmup steps are counted in the 6; no arm gets extra pre-timed work.

## v5 run

- Checkpoint `57845cde...e41551`, H=4/D=256/E=1/C=3072/24 layers/conv4.
- Seeds: **20266202–20266251** (50 new).
- Full-state: **20266302–20266306** (5 new).
- Aligned 127 prefill + 128th prompt token first decode + 16 decode steps.
- Randomized arm order; canonical cache reload before timed loop.
- Per-step logits finite + per-step full state finite/pointer checks.

## Gate (fail-closed, frozen before run)

`SYSTEM_GATE_SUPPORTED` requires ALL:

1. graph vs baseline decode-TPOT CI lower > 1.2;
2. graph vs fused_conv_eager tokens/state-chain/first-logit SHA 50/50;
3. full-state 5/5 exact, steps 1/2/4/8/16, full logits + 24-layer S/conv_hist;
4. health: all arms pointer-stable, logits finite, all-steps finite; no OOM/non-finite/pointer instability; `pass` and `exit_code=0` for both artifacts;
5. protocol fields: n_tokens=16, warmup=6, static_input=true, aligned protocol, capture_steps=[1,2,4,8,16], n_seeds_completed=50, checkpoint SHA match.

Gate script enforces seeds, protocol fields, conditions 1–4. No ad hoc seeds after inspection.

## Artifacts

`gdn340m_confirmatory_v5_50seed_<run>.json`, `gdn340m_full_state_v5_<run>.json`, `gdn340m_gate_v5_<run>.json`, manifest/provenance v4.

## Boundary

GDN-340M only; no paper claim before five-role review; no composition with E4 4.774x or Phase I 1.809x; no Kestrel/cross-model generalization.
