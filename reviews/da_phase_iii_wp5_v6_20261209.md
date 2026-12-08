# DA Final Sign — Phase III GDN-340M WP5 v6 (HEAD 6d40ee3)

**Role**: Data Analyst (DA) · **Date**: 2026-12-09 · **Scope**: independent numeric/statistical recompute of v6 confirmatory, full-state, gate, manifest v4, and v5 quarantine rationale. Read-only: no artifact or source file was modified; only this report was created.

**Verdict: PASS — DA sign.**

## Recompute (independent, from raw per-seed fields)

| Claim | Reported | Recompute | Result |
|---|---:|---:|---|
| graph geomean | 2.621092 | 2.621092089657426 | exact |
| graph 95% CI | [2.593837, 2.650437] | [2.593836780498980, 2.650437380571993] | exact |
| graph median (sensitivity) | 2.604731 | 2.6047313697695103 | exact |
| median 95% CI | [2.564496, 2.641127] | [2.564496492275113, 2.641127272463599] | exact |
| fused_conv / fused geomeans | 1.125899 / 1.056458 | 1.125898652213 / 1.056457952798 (CIs exact) | exact |

Per-seed ratios rebuilt from `decode_wall_ms_per_token` for all 50 seeds; stored `ratios` match to 0 ulp. Bootstrap reproduced with `random.Random(20261205)`, 10,000 percentile resamples, order statistics 250/9750 (`p8_gdn340m_four_arm.py:155-180`). Seedwise cross-arm ratios: **graph/fused_conv 2.328000 [2.305929, 2.351417]**, **graph/fused 2.481019 [2.460021, 2.504368]**, **fused_conv/fused 1.065730 [1.051877, 1.079889]**; GPU-time-only graph ratio 2.632880 [2.605573, 2.662341] (wall-vs-GPU gap = launch overhead, expected). Ratio range 2.4655 (seed 20266845) – 2.8752 (20266802); leave-one-out geomean 2.616148–2.624369 (±0.19%).

- **Correctness 50/50**: graph vs `fused_conv_eager` tokens 50/50, state-chain 17-entry digest 50/50, first-logit SHA256 50/50 (recomputed from the arrays, not from the flags); `aggregate.correctness_graph_vs_conv_all=true` (`...030655.json:17778`).
- **Health 200/200**: `pointer_stable`, `logits_finite`, `all_steps_finite` true for all 50×4 arm runs; `graph_capture=true` only for the primary arm; `pass=true`, `exit_code=0`, `n_seeds_completed=50`, `peak_memory_mib=1658` (`:17781-17784`), consistent with the 4095 MiB RTX 3050 Ti.
- **Full-state** (`gdn340m_full_state_v6_20261209_031353.json`): seeds 20266902–20266906 (5), **5/5 `pass`**, 25 step records, 24 layers each, **600 S + 600 C + 25 logits** comparisons, every `sha_equal=true`, max rel-L2 exactly 0.0, tokens match, pointer stable, `exit_code=0`.
- **Gate v6** (`...031444.json`): `SYSTEM_GATE_SUPPORTED` (`:119`); CI lower 2.593837 > 1.2 (`:86`); correctness/full-state/health gates true (`:98-100`), full-state summary n_seeds=5, n_pass=5, all_pass=true (`:68-69`); protocol fields n_tokens=16, warmup=6, aligned, static_input, capture_steps [1,2,4,8,16], both exits 0; gate cites the exact confirmatory (`c8456d75…`), full-state (`f03de548…`) and protocol (`dc2d52ef…`) hashes.
- **Manifest v4**: **29/29** canonical SHA256 **and** byte counts match, plus all 25 entries carrying raw `worktree_sha256`/`worktree_bytes` (the other 4 are LF-only, raw = canonical); 16 quarantine / 12 superseded, all present, zero overlap with current entries; provenance artifacts (28) and scripts (12) hash-clean. Checkpoint `57845cde…e41551` re-hashed from the actual 1.598 GB `checkpoints/gdn340m/model.safetensors` — match.
- **v5 quarantine rationale confirmed**: baseline 75.10 / 54.98 / 52.37 ms on seeds 20266203/06/07 (`gdn340m_confirmatory_v5_...025801.log:9,19,22`), geo **2.872537** vs median **2.678419** (right-tail inflation, geo–median gap 0.194). Trimming only those 3 seeds still gives geo 2.748 > v6 2.621, so the contamination was diffuse — quarantining the whole run (not outlier-trimming) is the correct call. Baseline CV 29.2% (v5) vs 4.0% (v6) independently supports the quiet-run claim.

## Findings (all LOW, none blocking)

1. **Baseline is not bit-identical** — on seed 20266841 `baseline_two_pass` diverges from the other three arms at decode index 10 (all agree on the first token); graph/fused_conv/fused_eager are identical 50/50. Excluding that seed geomean = 2.619106. Claim wording must be "graph vs fused_conv bit-identical", never "all four arms identical".
2. **State-chain scope** — the 50-seed `state_chain` is a digest of 8 summary scalars per layer (S/C norm, mean, max, min; `p8_gdn340m_four_arm.py:54-64`), not a full-tensor hash. Full-tensor equality is established only by the 5-seed full-state artifact. Say "per-layer state digest", reserve "full state" for WP3.
3. **TPOT definition** — per-seed `decode_wall_ms_per_token` is the 9th of 16 sorted step times (upper median, `p8_gdn340m_four_arm.py:135,138`), not a mean; both arms use the same statistic, so the ratio is fair, but a paper sentence calling it "mean per-token latency" would be wrong.
4. **Traceability asymmetry** — 9 historical files in `results/phase_iii/` are unlisted in manifest v4, including `gdn340m_confirmatory_v5_50seed_...log`, whose tail still prints the quarantined 2.872537 geomean while its JSON is quarantined.
5. **Gate trusts precomputed blocks** — `correctness_gate` and `full_state_gate` read the aggregate boolean/summary rather than recomputing per-seed (`p8_gdn340m_gate.py:59-61`); independently recomputed here, so no impact, but it is fail-open against a doctored aggregate.

## Overall

All six requested blocks recompute exactly at HEAD `6d40ee3`; the bootstrap is correctly seeded and paired, the gate is fail-closed on the pre-registered fields, manifest hashes and the checkpoint itself verify, and the v5 quarantine is quantitatively justified. No rerun needed. **PASS, DA signed at 6d40ee3d6aa37d33b5b9cea3a36b3100ed556a15.** Boundary: GDN-340M (380.68M), batch 1, 16-token greedy decode, RTX 3050 Ti 4 GB, decode loop only (capture/restore excluded); no composition with E4 4.774× or Phase I 1.809×.
