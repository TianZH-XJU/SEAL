# T4 L128 Paired Measurement — RM (Reproducibility/Measurement) Audit

Date: 2026-12-01 · Auditor: RM subagent (adversarial, numbers-focused)
Scope: `D:\experiment-tzh\triadic-gdn-inference` — L128 paired-block fused vs two_pass analysis.
Artifacts reviewed: `scripts/analyze_t4.py`, `scripts/t4_paired_blocks.py`,
`results/end_to_end/opt_t4_L128_block{0..29}_{fused,two_pass}.json` (60 files),
`results/end_to_end/phase1_profile_rm.log`, `D:\experiment-tzh\logs\48h\opt_t4_*.log`.

---

## Finding 1 — Independent re-run reproduces exactly · PASS

Command run (as specified):

```
python -c "import sys; sys.path.insert(0,'scripts'); from analyze_t4 import analyze_config;
from pathlib import Path; r=analyze_config(Path('results/end_to_end'),'L128'); print(r)"
```

Observed vs expected from prior run:

| field | expected | observed | match |
|---|---|---|---|
| n_blocks_valid | 30/30 | 30 | ✓ |
| n_blocks_invalid | 0 | 0 | ✓ |
| geometric_mean_speedup | ≈1.1399 | 1.1398646082254764 | ✓ |
| ci_95 | ≈[0.96, 1.3712] | [0.9599647998199459, 1.371154803788615] | ✓ |
| verdict | INCONCLUSIVE | INCONCLUSIVE | ✓ |
| ci_contains_1.0 | True | True | ✓ |
| median_speedup | ≈1.043 | 1.043000228380831 | ✓ |

**Bootstrap is deterministically seeded**: `SEED = 20261126` (`analyze_t4.py:24`), passed to
`bootstrap_ci(...)` (`analyze_t4.py:49-54`) which builds `random.Random(seed)` per call.
10,000 resamples (`BOOTSTRAP_REPLICATES`, line 23). Re-run is bit-identical → the
non-reproducible-bootstrap FAIL trigger does **not** apply.

## Finding 2 — Analysis method review · PASS (with caveats below)

- **Speedup definition**: `sp = t["wall_us"] / f["wall_us"]` (`analyze_t4.py:42`) = two_pass wall /
  fused wall over the identical 16-step profile window (harness `PROFILE_STEPS=16`, warmup 4,
  `t4_paired_blocks.py:32`). Ratio of totals ≡ ratio of per-step means since both arms use 16
  steps; >1 = fused faster; matches E7 direction. Verified `step_wall_us == wall_us/16` exactly
  in the raw JSONs. **Correct.**
- **Pairing**: pairs built by block index from `opt_t4_{cfg}_block{i}_{arm}.json`
  (`analyze_t4.py:30-33`). Independently verified for **all 30 pairs**: `seed == 2026112600+i`
  identical across arms, `token_hash` identical across arms (identical pinned token sequence),
  single `baseline_commit ad714b86`, `fp_fusion='0'` in both arms. **Correct.**
- **CI method**: percentile bootstrap on mean log(speedup), 10,000 resamples, exponentiated to
  speedup space (`analyze_t4.py:87-88`). Standard and appropriate. Minor: percentile (not BCa)
  coverage is marginal at n=30 with heavy tails; quantile indexing `int(0.025*10000)` is fine.
- **Estimator**: geometric mean of paired ratios = exp(mean of log ratios) — the right estimator
  for multiplicative, right-skewed timing ratios; pairing makes the log-ratio the natural unit.
  **Sound.**
- **Caveat (statistical, not a code bug)**: fixed within-block execution order — fused always
  runs before two_pass — so slow drift (thermal/clock) is confounded with arm; no order
  randomization or interleaving.
- **Caveat**: `load_pairs` silently skips blocks where either file is missing (they are neither
  "valid" nor "invalid" — they vanish; `analyze_t4.py:33-34`). Currently benign for L128 (all 60
  files present) but L512 is already missing `block18_fused`, so its n will silently be < 30 and
  `n_blocks_invalid` will report 0 regardless. Should be surfaced as `n_blocks_missing`.
- **Caveat**: analysis validates `finite` only; it does not check `state_count==24`, seed/token
  match across arms, or `fp_fusion`. Those checks were performed manually by this audit (all pass).

## Finding 3 — Raw result spot-check (blocks 0, 15, 29) · PASS

| block | arm | seed | wall_us | step_wall_us | finite | state_count | steps/len | fp_fusion |
|---|---|---|---|---|---|---|---|---|
| 0 | fused | 2026112600 | 2,691,220.4 | 168,201.27 | true | 24 | 16/128 | 0 |
| 0 | two_pass | 2026112600 | 3,697,144.4 | 231,071.53 | true | 24 | 16/128 | 0 |
| 15 | fused | 2026112615 | 2,517,813.7 | 157,363.36 | true | 24 | 16/128 | 0 |
| 15 | two_pass | 2026112615 | 2,610,116.7 | 163,132.29 | true | 24 | 16/128 | 0 |
| 29 | fused | 2026112629 | 2,218,780.0 | 138,673.75 | true | 24 | 16/128 | 0 |
| 29 | two_pass | 2026112629 | 5,116,620.9 | 319,788.81 | true | 24 | 16/128 | 0 |

- `step_wall_us == wall_us / 16` exactly; seeds follow `2026112600 + block` (matches harness
  `--seed` convention documented in `t4_paired_blocks.py:4-5`), paired seeds equal in both arms.
- Extended to **all 30 pairs**: state_count ∈ {24} everywhere, finite = True everywhere,
  one commit (`ad714b86`), token_hash matches within every pair, no seed violations. **PASS.**

## Finding 4 — Execution log (phase1_profile_rm.log) · FAIL

Parsed all `START/END t4 L128_*` lines (60 distinct block×arm keys):

- All 60 keys have ≥1 START and ≥1 END — but:
- **Missing END (2)**: `L128_block14 arm=fused` (STARTs 05:19:02 & 05:19:31, only 1 END) and
  `L128_block16 arm=fused` (STARTs 05:21:55 & 05:22:31, only 1 END). A started run never got an
  END record.
- **Unlogged successful run (1)**: `L128_block20 arm=two_pass` has exactly one logged attempt,
  `exit=1` at 05:28:19 (9.4 s, genuine mid-run failure — too slow to be the refuse-overwrite
  path). Yet `opt_t4_L128_block20_two_pass.json` exists with `created_utc = 05:32:13+08:00` and
  no `START/END` for that arm appears anywhere in the log (nor in any other repo log; only
  `logs\48h\opt_t4_L128_block{0,1,2}_*` out/err logs exist). The successful retry that produced
  a **used** measurement is not recorded → provenance of block20 two_pass cannot be verified
  from the log (JSON is internally consistent: correct seed, token_hash, commit, finite, 24).
- **Non-zero exits (5 keys)**:
  - blocks 0/1/2 `fused` @04:49:24 — three parallel attempts failing in 0.07–0.14 s
    (signature of the harness "refusing to overwrite" `SystemExit`, i.e. files existed);
    superseded by successful sequential runs 04:50–04:55.
  - `block20 fused` — 2nd process exit=1 at 05:28:20 after overlapping a successful run;
    no JSON from it (harness writes only on success).
  - `block24 fused` — known transient: **first** run succeeded (exit=0 @05:31:51, JSON
    `created_utc 05:31:49.99` ← from it); a later duplicate failed instantly (0.09 s,
    refuse-overwrite, exit=1). Only the successful run's JSON is used. **Confirmed OK.**
- **Deleted first-batch results (undocumented)**: blocks 0–2 both arms ran successfully
  (exit=0) 04:23–04:34 with stdout preserved in `logs\48h\`, but their JSONs no longer exist
  anywhere in the repo and the 04:49 attempts prove they did exist (refuse-overwrite). The data
  were deleted and re-run at 04:50+. Recoverable batch-1 numbers differ materially (block0
  fused 390,098 µs/step vs used 168,201 µs/step → different clock regime), so this is a real
  undisclosed data discard with an undocumented reason → selection risk.
- **Duplicate concurrent launches (25 of 60 keys have ≥2 STARTs)**: for blocks 14, 16, 20–29
  (most arms), **two distinct PIDs ran the same block+arm concurrently for their entire
  lifetime** and both recorded `exit=0` (e.g. block29 fused: pid 54752 @05:40:16.789 and
  pid 52652 @05:40:16.826, both END 05:41:26; block29 two_pass likewise, with one END line
  literally duplicated at an identical timestamp). Two processes racing the
  `if dst.exists(): raise` check means both passed the check and both wrote the same output
  file (last writer wins) → (a) mutual GPU contention during the timed window for ≥13 blocks,
  violating the harness's stated "one arm, one process, independent per block" design, and
  (b) ambiguous which of the two successful processes's numbers are in the used JSON.
- Log header itself warns START/END stamps and exit codes were "NOT captured" for the Gate A
  section; the t4 section shows the log is written by multiple concurrent writers (interleaved,
  duplicated, mispaired lines) — it is not a reliable paired record.

## Finding 5 — Data quality / variance (numbers) · FAIL-flag (measurement validity)

- Wall time for the identical 16-step workload spans **0.59 s → 5.94 s (≈10×)** across blocks
  with no recorded environmental control (GPU clocks, power state, contention). Speedup ratios
  span **0.26 → 5.09**.
- The estimate is dominated by 4 outlier pairs (sp ≈ 5.09, 4.14, 2.31, 0.26):
  - geometric mean 1.140 vs **median 1.043**; mean log 0.131, sd log 0.506 (CV ≈ 386%);
  - excluding regime-mismatch outliers (0.5 < sp < 2, n=26): geo ≈ **1.055**,
    sd 0.165, parametric CI ≈ **[0.99, 1.12]** — i.e. the "1.14×" headline is an artifact of
    ~4 contaminated/extreme pairs; the central effect is ≈1.05, essentially no difference.
- Several outlier pairs coincide exactly with the duplicated/concurrent-launch region
  (blocks 21–29) and with runs whose sibling arm sat in a different wall-time regime,
  consistent with contention/clock-regime contamination rather than real speedup.
- Fixed fused-then-two_pass order means any within-pair regime change biases one direction
  non-randomly.

## Finding 6 — Verdict interpretation and power · PASS (verdict is honest)

- Bootstrap CI [0.960, 1.371] contains 1.0 → `ci_contains_1.0 = True`; pre-registered three-way
  rule (lower>1.2 → SUPPORTED; upper<1.2 → NOT_SUPPORTED; else INCONCLUSIVE) correctly yields
  **INCONCLUSIVE**. The analysis explicitly labels itself "statistical comparison only, not a
  speedup claim" — the reported verdict is honest and matches the numbers.
- **Power at n=30** (mean log 0.131, sd 0.506, se 0.092):
  - n needed for the 95% CI to exclude 1.0 at the *observed* effect: **≈58 blocks**;
    n for 80% power vs 1.0: **≈117**. n=30 (se 0.092) can never exclude 1.0 at this effect/sd.
  - GATE_12X_SUPPORTED is **unreachable at any n** given the observed point estimate
    (geo 1.140 < 1.2; as n→∞ the CI collapses to ≈1.14 < 1.2).
  - GATE_12X_NOT_SUPPORTED (upper < 1.2) at current variance requires **n ≈ 377** paired
    blocks. Even reaching plain significance (CI excluding 1.0, n≈58) would leave the verdict
    INCONCLUSIVE, because the CI would still straddle 1.2.
  - Caveat: these projections assume the outlier-generating process persists; if the outliers
    are contamination (Finding 5) the honest central estimate (1.05) implies NOT_SUPPORTED is
    reachable at moderate n (core-subset sd 0.165 → CI upper < 1.2 at n ≈ 16), once measurement
    isolation is fixed.
- **L512 does not change L128's verdict**: `analyze_config` is called per config; L512 blocks
  are a separate 30-block experiment at length 512 (currently 18/30 pairs on disk; `block18`
  fused missing). Completing L512 yields an *independent* second verdict, adds **zero** to the
  L128 n, and pooling lengths would be statistically inappropriate anyway. Do not describe
  "30 more L512 blocks" as increasing power for the L128 CI.

---

## Summary table

| # | Check | Verdict |
|---|---|---|
| 1 | Exact numeric reproduction; seeded deterministic bootstrap | PASS |
| 2 | Speedup definition, pairing, CI method, estimator | PASS (caveats: fixed arm order, silent missing-block drop, no seed/token/state validation in code) |
| 3 | Raw JSON spot-check (3 blocks + all-pairs extension) | PASS |
| 4 | Execution log completeness / provenance | **FAIL** — 2 missing ENDs; successful block20 two_pass run unlogged; batch-1 blocks 0–2 JSONs deleted; ≥25 duplicate launches (≥13 with two concurrent same-arm processes, both exit=0, racing the output file) |
| 5 | Measurement validity / variance | **FAIL-flag** — 10× wall-time regime spread, sp 0.26–5.09, geo mean 1.14 driven by 4 outliers (core subset geo 1.05, CI [0.99,1.12]), consistent with contention/clock contamination |
| 6 | Verdict honesty / power analysis | PASS — INCONCLUSIVE correct; n≈58–117 needed to exclude 1.0; GATE_12X_SUPPORTED unreachable at observed effect; L512 adds nothing to L128 |

**Required remediation before any re-claim**: (a) enforce one-process-per-block-and-arm (lock
file / PID check), log every attempt with exit code, never delete result files without a
recorded reason; (b) randomize arm order within pairs and pin GPU clocks / record clock state;
(c) re-run or at minimum re-verify the affected blocks (14, 16, 20–29) under isolated execution;
(d) add `n_blocks_missing` reporting and in-code seed/token_hash/state_count assertions.

RM_VERDICT: FAIL (execution log provenance incomplete — unlogged successful block20 two_pass run, 2 missing ENDs, undocumented deletion of batch-1 blocks 0–2 results; ≥13 blocks measured by two concurrent duplicate processes racing the same output file, violating measurement isolation; 10× unexplained wall-time spread makes the 1.14 geometric-mean point estimate outlier-driven and unreliable. Analysis code, numeric reproduction, pairing/seed/raw-data checks, and the honest INCONCLUSIVE verdict themselves pass.)