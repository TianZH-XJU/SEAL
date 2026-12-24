# Phase III — GDN-340M WP5 Confirmatory Protocol v4

**Status**: pre-registered before the v4 run  
**Supersedes**: v3 (seeds 20265602–51)  
**Reason**: v3 completed before per-step finite/state checks and gate condition-4 hardening. v4 uses the fail-closed harness and fresh seeds.

## Preconditions closed

- WP1 four-arm canonical state + FLA logits/24-state/conv parity.
- WP2 aligned smoke; WP3 200-step stress, C0/C2 isolation, full-state v2.
- v2/v3 runs are exploratory/quarantined, not gate-bearing.

## v4 run

- Checkpoint `57845cde...e41551`, H=4/D=256/E=1/C=3072/24 layers/conv4.
- Seeds: **20265802–20265851** (50 new).
- Full-state: **20265902–20265906** (5 new).
- Aligned 127 prefill + 128th prompt token first decode + 16 decode steps.
- 3 warmup steps per arm; canonical cache reload; randomized order.
- Per-step logits finite + per-step full state finite/pointer checks.
- Gate enforces CI lower >1.2, correctness, full-state, health/pointer/finite, protocol fields, seeds, exit codes, ckpt SHA.

## Boundary

GDN-340M only; no paper claim before five-role review; no composition with E4 4.774x or Phase I 1.809x; no Kestrel/cross-model generalization.
