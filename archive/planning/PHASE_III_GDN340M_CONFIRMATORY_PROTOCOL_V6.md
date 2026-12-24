# Phase III — GDN-340M WP5 Confirmatory Protocol v6

**Status**: pre-registered before the v6 run  
**Supersedes**: v5 (seeds 20266202–51)  
**Reason**: the v5 timing run overlapped concurrent audit activity; several seeds show 2–3x baseline inflation (25–30 ms → 52–75 ms), widening the CI and inflating the geomean. v6 is the same fairness-fixed protocol run without concurrent workload, with the gate's full-state count check made fail-closed before freeze.

## Preconditions already closed

- WP0 v2 geometry/config freeze; WP1 v3 canonical prefill with logits_finite.
- WP1 FLA logits + 24-state/conv oracle parity.
- WP2 aligned smoke; WP3 200-step stress, C0/C2 isolation, full-state.
- v1–v5 artifacts are historical/quarantined; none is gate-bearing.

## v6 fairness (unchanged from v5)

- Every arm receives **6 pre-timed decode steps**: 3 base + 3 additional (graph capture warmup for A3, extra warmup for eager arms).
- Every arm uses a preallocated static token buffer; no per-step tensor allocation.
- All arms start from the same canonical cache after warmup; randomized arm order.

## v6 run (quiet)

- Checkpoint `57845cde...e41551`, H=4/D=256/E=1/C=3072/24 layers/conv4.
- Seeds: **20266802–20266851** (50 new).
- Full-state: **20266902–20266906** (5 new).
- Aligned 127 prefill + 128th prompt token first decode + 16 decode steps.
- Per-step logits finite + per-step full state finite/pointer checks.
- No concurrent subagent audits, GPU jobs, or heavy file I/O during timing; only log-tail monitoring.

## Gate (fail-closed, frozen before run)

`SYSTEM_GATE_SUPPORTED` requires ALL:

1. graph vs baseline decode-TPOT CI lower > 1.2;
2. graph vs fused_conv_eager tokens/state-chain/first-logit SHA 50/50;
3. full-state 5/5 exact (`n_seeds=5`, `n_pass=5`, `all_pass=true`), steps 1/2/4/8/16, full logits + 24-layer S/conv_hist;
4. health: all arms pointer-stable, logits finite, all-steps finite; pass and exit 0 for both artifacts; checkpoint SHA match;
5. protocol fields: n_tokens=16, warmup=6, static_input=true, aligned, capture_steps=[1,2,4,8,16], n_seeds_completed=50.

Gate script enforces seeds, protocol fields, conditions 1–4. No ad hoc seeds after inspection.

## Artifacts

`gdn340m_confirmatory_v6_50seed_<run>.json`, `gdn340m_full_state_v6_<run>.json`, `gdn340m_gate_v6_<run>.json`, manifest/provenance v4.

## Boundary

GDN-340M only; no paper claim before five-role review; no composition with E4 4.774x or Phase I 1.809x; no Kestrel/cross-model generalization.
