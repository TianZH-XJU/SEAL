# DA Final Sign — Phase III WP7 Kestrel (HEAD 4a9421d)

**Role**: Data Analyst (DA) · **Date**: 2026-12-09 · **Scope**: independent numeric/statistical recompute of the Kestrel confirmatory, full-state, gate, manifest v1, and GDN-340M separation. Read-only: no artifact or source file was modified; no GPU run; only this report was created.

**Verdict: PASS — DA sign.** All six requested blocks recompute exactly at `4a9421d4ff4df74887760c8261f3181bc2427186`; only LOW wording/provenance notes, none blocking.

## Recompute (independent, from raw per-seed fields)

| Claim | Reported | Recompute | Result |
|---|---:|---:|---|
| graph geomean | 2.781564 | 2.781563759265050 | exact |
| graph 95% CI | [2.748161, 2.817290] | [2.7481614342654006, 2.8172904501393767] | exact |
| graph median (sensitivity) | 2.744660 | 2.7446599758908206 | exact |
| median 95% CI | [2.703641, 2.806248] | [2.7036414394042794, 2.806247909495721] | exact |
| fused_eager / fused_conv geomeans | 1.059135 / 1.126919 | 1.0591347339848096 / 1.1269191523227866 (CIs exact) | exact |
| graph / fused_conv (time ratio) | — | 0.405139 [0.400768, 0.409323] → 2.468290× [2.443071, 2.495216] | exact |
| graph / fused (time ratio) | — | 0.380770 [0.377796, 0.383595] → 2.626261× [2.606978, 2.646948] | exact |
| fused_conv / fused (time ratio) | — | 0.939850 [0.929113, 0.950914] → 1.064000× [1.051620, 1.076308] | exact |
| fused / fused_conv (time ratio) | — | 1.064000 [1.051620, 1.076308] → arm-speedup ratio 0.939850 [0.929113, 0.950914] | exact |

Per-seed ratios were rebuilt from the 16-entry `wall_ms_all` arrays using the 9th-of-16 upper median (`p8_gdn340m_four_arm.py:135,138`); stored `ratios` match to 0 ulp. Bootstrap reproduced with `random.Random(20261205)`, 10,000 percentile resamples, order statistics 250/9750 (`:169-180`). Graph ratio range 2.592036 (seed 20266451) – 3.122323 (20266404); leave-one-out geomean 2.775011–2.785573; speedup CV 4.65% (baseline timing CV 4.66%, graph 0.13%). GPU-only graph ratio 2.794493 [2.760833, 2.830470].

## Requested blocks

- **Confirmatory** (`kestrel_confirmatory_50seed_20261209_034848.json`): 50 seeds 20266402–51; graph-vs-`fused_conv_eager` tokens, state-chain and first-logit SHA **50/50** (recomputed from arrays, not the aggregate flag); **200/200** arm rows `pointer_stable`, `logits_finite`, `all_steps_finite`; `pass=true`, `exit_code=0`, `n_seeds_completed=50`, `peak_memory_mib=1658` (`:17778-17784`).
- **Full-state** (`kestrel_full_state_wp5_20261209_035538.json`): seeds 20266502–06, **5/5 pass**, 25 step records × 24 layers = **600 S + 600 C + 25 logits**; every `sha_equal=true`, `top1_agree=true`, max abs/rel-L2 exactly 0.0; tokens 5/5, pointer stable, `exit_code=0` (`summary` at `:9593-9601`).
- **Gate** (`kestrel_gate_20261209_035626.json`): 50 confirmatory / 5 full-state seeds; CI lower 2.748161 > 1.2; correctness, full-state (n_seeds=5, n_pass=5) and health gates true; protocol fields 16/6/aligned/static/[1,2,4,8,16], exits 0/0, n_seeds=50, ckpt-match; **`SYSTEM_GATE_SUPPORTED`** (`:118-119`). Gate numbers are bit-identical to the confirmatory aggregate; recorded raw SHAs match the files (confirmatory `cec00080…`, full-state `1bd93ff…`, protocol `42ceefc1…`).
- **Manifest v1** (`phase_iii_kestrel_manifest_v1.json`): **21/21** canonical SHA256 **and** byte counts, plus every raw `worktree_sha256`/`worktree_bytes` present (the remaining files are LF-only, so raw = canonical); **1 quarantine** (WP0 v1, untied pass) and **1 superseded** (protocol draft), no overlap with current entries. Checkpoint `9a4ef958…` (1,467,099,456 B), config `69958e38…`, tokenizer `a2699839…` all re-hashed from the actual files; provenance records `git_head=e8c4fc0`. Model identity lives in the provenance entry (`:7-9`) and protocol sidecar (`:8-10`), not the manifest header.
- **No GDN-340M reuse**: Kestrel seed sets {20266402–51, 20266502–06, 20267202–06} are disjoint from every GDN-340M Phase III run (20265002–20266906; v6 is 20266802–51). Kestrel ckpt `9a4ef958…` ≠ GDN `57845cde…`; Kestrel canonical prefill state `11f828dc…` ≠ GDN `9e40d162…`. No cache/state file is read: canonical prefill is recomputed in-process from the Kestrel checkpoint (`p8_gdn340m_four_arm.py:201`; the deterministic prefill check is `p8_kestrel_canonical_prefill.py:149-157`). Shared `GDN340M*` adapter/harness code is code reuse, not state reuse.

## Findings (all LOW, non-blocking)

1. **All-four-arm token identity is 49/50, not 50/50.** On seed 20266448, decode index 1, `baseline_two_pass` and `fused_eager` emit 3425 while `graph_fused_conv` and `fused_conv_eager` emit 27493 (`...034848.json:16305`); graph == conv 50/50, but the first-logit SHAs differ (`24376d39…` graph/conv; `4d7fd15e…` baseline; `2af8fef1…` fused). Wording must be “graph vs fused_conv bit-identical”, never “all four arms identical”. This mirrors the GDN v6 baseline divergence.
2. **50-seed `state_chain` is a summary digest** — 8 scalars per layer (S/C norm, mean, max, min; `p8_gdn340m_four_arm.py:54-64`), not a full-tensor hash. Full-tensor equality is established only by the 5-seed full-state artifact.
3. **TPOT definition** — per-arm `decode_wall_ms_per_token` is the 9th of 16 sorted step times (upper median; `p8_gdn340m_four_arm.py:135,138`), not a mean. Both arms use the same statistic, so the ratio is fair; a paper sentence calling it “mean latency” would be wrong.
4. **Hash-mode duality** — the gate artifact cites raw worktree SHAs for the confirmatory (`cec00080…`) and full-state (`1bd93ff…`) files (its own raw SHA is `c5690a5…`), while the manifest records canonical LF/BOM-normalized SHAs (`bb5bd95…`, `d08634e…`, `7bcad7c…`); both verify. The gate script is BOM-bearing (canonical `4a84ecf2…` / raw `d465a801…`). Do not compare hashes across modes.
5. **Gate trusts precomputed blocks** — the CI, correctness boolean and full-state summary are read from aggregates, not recomputed from per-seed rows (`p8_gdn340m_gate.py:57-61`). Independently recomputed here, so no impact, but it is fail-open against a doctored aggregate.

## Overall

All requested numbers, counts, hashes, and the gate state recompute exactly at HEAD `4a9421d`; the bootstrap is correctly seeded and paired, the gate is fail-closed on the pre-registered fields, the manifest and checkpoint verify, and the GDN seed/state separation holds. No rerun needed. **PASS, DA signed at `4a9421d4ff4df74887760c8261f3181bc2427186`.** Boundary: Kestrel 380.68M, D=256, batch 1, 16-token greedy decode, RTX 3050 Ti 4 GB, decode loop only; no composition with E4 4.774× or Phase I 1.809×.

*Worktree note: HEAD advanced to `91ea76f` during this audit (CA/NP reports and status text only); `git diff 4a9421d..91ea76f` touches no `results/`, manifest, protocol or script file, so this sign remains pinned to `4a9421d`.*
