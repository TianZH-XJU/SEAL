# T4 L128 r2 Confirmatory Dataset — RM (Reproducibility/Measurement) Audit

Date: 2026-12-01 · Auditor: RM subagent (adversarial, numbers-first)
Scope: `D:\experiment-tzh\triadic-gdn-inference` — L128 r2 30-pair confirmatory set (blocks 0–29 only; A3 expansion to 50 is running concurrently and is not included in the n=30 statistics).
Artifacts reviewed: `results/end_to_end/opt_t4_L128_block{0..29}_{fused,two_pass}_r2.json` (60 files), `results/end_to_end/opt_t4_plan_L128_r2_20261130T223122Z_log.json`, `results/end_to_end/phase1_profile_rm_r2.log`, `results/end_to_end/t4_paired_analysis_r2.json`, `scripts/analyze_t4.py`, `scripts/t4_paired_blocks.py`, `D:\experiment-tzh\audit\T4_L128_RM_review.md`, `D:\experiment-tzh\T4_REMEDIATION_PLAN.md` (A2/A3/A5/A10), `D:\experiment-tzh\T4_INCIDENT_LOG.md`, `D:\experiment-tzh\SEAL_48H_LEDGER.md` §13.

## Summary (≤25 lines)

| # | Check | Verdict |
|---|---|---|
| 1 | Independent `analyze_config(...,'L128','_r2')` re-run; exact equality with artifact; seeded deterministic bootstrap | **PASS** |
| 2 | A2 QC: 60/60 finite/state_count=24/fp_fusion="0"; 30/30 paired seed+token_hash; 60/60 START/END; 0 claim conflicts; attempts all [0] | **PASS** (provenance conditions below) |
| 3 | Dispersion: fused 2.6578×, two_pass 2.3379× (<3× gate); r1 was 10.2586×/15.8627×; two speedups >2 | **PASS** (<3×) / **CONDITION** (block-level list missing) |
| 4 | Clock: SM 210→210 MHz (0.00% drift), mem 405→405, temp 48→46°C, power 6.72→6.73 W; no >10% trigger | **PASS** / **CONDITION** (idle-to-idle boundary samples only) |
| 5 | r1/r2 co-reporting: no "r2 replaces r1" claim; ledger forbids replacement/pooling; no T4 significance claim in ledger/paper/log | **PASS** / **CONDITION** (r1 values not carried in analysis_r2 JSON) |
| 6 | CI [1.0299,1.2301] excludes 1.0 but crosses 1.2 → pre-registered verdict INCONCLUSIVE; 1.0 exclusion is secondary/exploratory/interim and fragile | **PASS** (numbers) / **CONDITION** (wording/misreading risk) |
| 7 | A3 expansion: execution capped at 50 (correct); analysis code hardcodes `N_BLOCKS=30` and silently ignores blocks 30–49; n=50 projection is a coin flip, not "near-certain INCONCLUSIVE" | **PASS** (execution) / **FAIL** (analysis path) |

**Bottom line:** the 30-block r2 dataset is data-clean and numerically reproducible; all A2 acceptance gates pass. The overall RM verdict is **FAIL on A3 readiness**: the committed analysis code cannot compute the pre-registered n=50 endpoint (hardcoded 30 blocks), the required A2 block-level list of speedups >2 is absent, and the A3 text's "almost certain INCONCLUSIVE" is contradicted by the much smaller r2 dispersion. These are fixable without re-running blocks 0–29.

## Finding 1 — Independent recomputation · PASS

Command run (from `triadic-gdn-inference`):

```
python -c "import sys; sys.path.insert(0,'scripts'); from analyze_t4 import analyze_config; from pathlib import Path;
r=analyze_config(Path('results/end_to_end'),'L128','_r2'); print(r)"
```

| field | expected | observed | match |
|---|---|---|---|
| n_blocks_valid / invalid / missing | 30 / 0 / 0 | 30 / 0 / 0 | ✓ |
| geometric_mean_speedup | ≈1.1145 | 1.1144505311505506 | ✓ |
| ci_95 | [1.0299, 1.2301] | [1.0299390310634724, 1.230129708684984] | ✓ |
| median_speedup | ≈1.053 | 1.053050979707114 | ✓ |
| mean_log_speedup | — | 0.10836148627325384 | — |
| ci_contains_1.0 | false | false | ✓ |
| verdict | INCONCLUSIVE | INCONCLUSIVE | ✓ |

- The full returned dict is **exactly equal** to `t4_paired_analysis_r2.json` (`a == b` → True), not merely the headline fields. All raw walls, speedups, trimmed sensitivity, and per-arm dispersion match.
- **Bootstrap is deterministically seeded**: `SEED = 20261126` (`analyze_t4.py:24`), `random.Random(seed)` per call (`analyze_t4.py:78-90`), 10,000 resamples (`BOOTSTRAP_REPLICATES`, line 23). Two consecutive re-runs are bit-identical. Re-running with other seeds changes only Monte-Carlo noise: lower bound 1.029–1.032, upper 1.226–1.231; the 1.0 exclusion and 1.2 crossing are stable to the seed.
- Dispersion of the log-ratios: sd = 0.25214, se = 0.04603, skew = 2.23. The percentile CI is asymmetric (lower half-width 0.0789, upper 0.0988 in log space), consistent with the two high outliers; the method is the pre-registered percentile bootstrap, not BCa. This is a disclosure point, not a reproduction failure.
- **PASS.** No deterministic-bootstrap or numeric-reproduction defect.

## Finding 2 — A2 QC gates · PASS (with provenance conditions)

### 2.1 Raw files (60/60)

All 60 files: `finite=true`, `state_count=24`, `fp_fusion="0"`, `config=L128`, `length=128`, `steps=16`, `batch=1`, `schema_version=t4_paired_block_v1`, single `tokenizer_revision=d02ad6c...`, `peak_memory_mb=1029.786`, 21-key schema, `step_wall_us == wall_us/16` exactly. All 30 pairs: `seed` equal across arms and equal to `2026112600+block`; `token_hash` equal across arms; `run_id` suffix `_r2` and block/arm labels consistent. **0 problems in 60 files.**

### 2.2 Log and plan summary

Parsed `phase1_profile_rm_r2.log`, scoped to blocks 0–29 (the file is append-only and already contains A3 block-30+ lines):

- 60 distinct `(cfg, block, arm, attempt)` keys; **60 START / 60 END**, one START per key, one END per key.
- 60 unique child PIDs; START pid == END pid for every key; no duplicate STARTs; no orphan ENDs; no unmatched STARTs.
- All 60 exits are 0; **0 ERRTAIL lines** (expected when stderr is empty — the evidence chain is log + plan summary + JSON, not ERRTAIL); **0 occurrences of "claim held by LIVE pid"**; no STALE/ABORT/failed_output lines; all `attempt=1` in the log (the summary's `attempts:[0]` are exit codes; the log's `attempt=1` is the attempt ordinal — both correct under A2).
- Strictly serial within each block: every first-arm END timestamp precedes the second-arm START; min gap 0.003 s, no overlap; no cross-pair interleaving. Run durations 54.2–125.0 s (model load dominates).
- Every JSON `created_utc` falls inside its own START/END interval (60/60), so there is no cross-contamination between arms.
- Plan summary `opt_t4_plan_L128_r2_20261130T223122Z_log.json`: 60 rows, all `action="ran"`, all `attempts=[0]`, all `exit=0`, all `output_present=true`, all `output_valid=true`, `aborted=false`; `reconciliation = {start:60, end:60, unmatched_start:[], orphan_end:[], counts_equal:true}`. Summary rows exactly match the log sequence and the seeded AB/BA order (0 mismatches; first arm 16 two_pass / 14 fused).

### 2.3 Provenance conditions (do not invalidate the numbers, must be disclosed)

- **HEAD moved during the run.** `baseline_commit` is split: block0 two_pass = `4a7f5aa`; block0 fused + blocks 1–23 + block24 two_pass = `9ac5049` (48 files); block24 fused + blocks 25–29 = `cd5182c` (11 files). The field is a **write-time** `git rev-parse HEAD` snapshot, not launch-time: block0 fused launched at 22:33:27 under `4a7f5aa` but recorded `9ac5049` after the commit at 22:34:47. The two mid-run commits touch **no T4 measurement-path file** (`9ac5049`: analyze_t4.py, t4_paired_blocks.py claim-message/clock-drift fields, docs; `cd5182c`: GDN-340M adapter/tests/G1 wrapper, docs). The T4 runtime imports (`model.py`, `triadic_gdn_decode.py`, Triton kernels) are unchanged, so the 30-block timing comparison is still valid. Freeze HEAD for the A3 expansion and disclose the split; do not interpret `baseline_commit` as the executed code version.
- **Plan summary schema is older than the committed code.** The 30-block parent was launched at 22:31:22 under `4a7f5aa`; the summary has `clock_samples` but **no `clock_drift`** and **no `partial_residue`** because the parent kept the pre-`9ac5049` code in memory. The current committed code would emit both. I computed the drift manually (Finding 4). No `.partial` residue and no stale 0–29 claims remain on disk.
- **`_reconcile` has a latent duplicate-START blind spot**: it stores `starts[key] = line` / `ends[key] = line` in dicts, so two STARTs for the same `(cfg,block,arm,attempt)` would overwrite each other and could still report 60/60. The raw log for blocks 0–29 has exactly 60 START lines and no duplicates, so this does not affect this dataset, but the A3 audit should count raw lines and key on pid as well.
- **PASS on every A2 acceptance gate** (finite/state_count/fp_fusion, seed+token_hash pairing, counts_equal, zero claim conflicts, attempts [0], no retries). The provenance items are disclosure/hardening conditions, not data failures.

## Finding 3 — Dispersion and outliers · PASS (<3×) / CONDITION (disclosure)

Recomputed from raw walls (per-arm, 30 values each):

| arm | max/min | median (µs) | MAD (µs) | robust CV | outliers outside 0.5–2× median |
|---|---|---|---|---|---|
| fused | **2.6578** | 6,150,412.7 | 1,719,603.7 | 0.2796 | none |
| two_pass | **2.3379** | 6,835,490.5 | 1,205,168.0 | 0.1763 | none |

- Both <3× gate → **PASS**. Comparison with r1 (same computation on the unsuffixed files): fused 10.2586×, two_pass 15.8627× → r2 improves by **3.86× / 6.78×**. Note the prior RM report quoted 10.26× (fused); the r1 **two_pass** arm was even worse at 15.86×, so the improvement is larger than the headline comparison.
- **Speedups outside [0.5, 2]:** block **10 = 2.3670** (fused 3.33 s, two_pass 7.88 s, within-pair wall ratio 2.37) and block **15 = 2.6054** (fused 3.39 s, two_pass 8.83 s, ratio 2.61). No pair is below 0.5 (min 0.8890, block3). Block16 = 1.7342 is inside [0.5,2] but is the third high-leverage pair (fused 3.15 s, two_pass 5.46 s).
- The analysis artifact discloses the **range 0.889–2.605** and `trimmed_sensitivity.n=28`, and the commit message repeats the range; **neither names blocks 10 and 15**. A2 requires an explicit `speedup∉[0.5,2]` pair list (and a wall-outside-0.5–2×median list; the latter is correctly empty). **CONDITION: add the explicit block list before T4 close.**
- Outlier leverage: full-set geo **1.1145**, median **1.0531**, trimmed (0.5<sp<2, n=28) geo **1.0525**, excluding all sp>1.5 (n=27) geo **1.0332**. The full-set geometric mean is denominator-sensitive: log speedup correlates −0.543 with fused wall time and only +0.224 with two_pass wall time. The two high pairs are exactly the within-pair regime mismatches (fused in the ~3.3 s regime, two_pass in the ~7.9–8.8 s regime). AB/BA worked (fused-first geo 1.1115 vs two_pass-first 1.1170; no time trend, corr with block index −0.019), but order balancing cannot remove within-pair clock-regime changes across the ~2–3 min pair duration.
- The <3× gate passes and the verdict correctly uses the full set (A5), but the final report must present full-set geo, median, trimmed sensitivity, and blocks 10/15 side by side. Do not present 1.1145 as a stable single speedup.

## Finding 4 — Clock samples · PASS (0.00% drift) / CONDITION (boundary-only evidence)

Plan summary `clock_samples` (fields: clocks.sm, clocks.mem, temperature.gpu, power.draw):

- start: `"210, 405, 48, 6.72"` → SM 210 MHz, mem 405 MHz, 48°C, 6.72 W
- end: `"210, 405, 46, 6.73"` → SM 210 MHz, mem 405 MHz, 46°C, 6.73 W
- **SM drift = |210−210|/210 = 0.00%**; mem 0.00%; temperature −2°C (−4.17%); power +0.01 W (+0.15%). The >10% disclosure threshold is **not triggered**.
- However, both samples are **idle-state** (210/405 MHz, ~6.7 W). Independent `nvidia-smi` samples during the concurrent expansion (08:00 local) also show idle 210/405 MHz, 7.0 W, 50–51°C. A 0.00% boundary-to-boundary drift is therefore not evidence that clocks were stable inside the timed 16-step windows; the 2.66× per-arm wall spread and the high-speedup pairs are consistent with in-window clock/power-state variation that this sampling cannot see.
- The 30-block summary lacks the `clock_drift` field (old parent code, see Finding 2.3); I computed it manually. The final report must report these actual values and the limitation ("clock sampled at plan start/end only; both idle; no in-window clock record; dispersion may contain clock-state variation"). **PASS on A10's record-or-disclose letter; CONDITION on the limitation disclosure.**

## Finding 5 — r1/r2 co-reporting and significance grep · PASS / CONDITION

- `t4_paired_analysis_r2.json` does **not** claim r2 replaces r1; it contains no "replace"/"supersede" text. Commit `1e156d2` does **not** claim replacement; it presents r2 as "confirmatory set complete" and cites the r1 speedup range (0.26–5.09) only for dispersion comparison.
- `SEAL_48H_LEDGER.md` §13 (E17 skeleton) explicitly states: **r1 = exploratory, r2 = sole confirmatory analysis set, r1+r2 unconditional co-report, no pooling, no result-based set selection, no re-run for "ugly" CI; r1 values were known at declaration (geo 1.14 / CI [0.96,1.37])**. Permanent boundary: r2 values may not replace the 1.03× model anchor and may not be presented as a speedup claim ("只有 CI 判定"). This is consistent with the pre-registration and is not a replacement claim.
- No document yet claims T4 significance. The grep over `SEAL_48H_LEDGER.md`, `PAPER_DRAFT.md`, `EXPERIMENT_LOG.md` found no "significant/显著/证明" claim near T4. `PAPER_DRAFT.md:73` is the unrelated H1–H8 hypothesis table; `PAPER_DRAFT.md:112` lists "T4 statistical strengthening" as still remaining. `EXPERIMENT_LOG.md:231` keeps T4 pending. `T4_INCIDENT_LOG.md:71` records the prior DA grep PASS ("无任何文档对 T4 声称统计显著性"). **PASS.**
- **CONDITION:** the analysis_r2 JSON itself carries no r1 reference block, and commit `1e156d2` cites only r1's range, not r1 geo/CI/median/trimmed. The r1 analysis artifact `t4_paired_analysis.json` is absent (only the r2 file exists; r1 numbers are reproducible from the unsuffixed raw files and the prior RM report). The final T4 report must cite, side by side: r1 exploratory geo **1.1399** / CI **[0.9600,1.3712]** / median **1.0430** / trimmed (n=26) **1.0548**; r2 confirmatory geo **1.1145** / CI **[1.0299,1.2301]** / median **1.0531** / trimmed (n=28) **1.0525**. No pooling; r2 does not replace r1. Ideally commit a regenerated r1 analysis artifact (suffix `""`) or an explicit r1 reference block so the co-report is machine-checkable.

## Finding 6 — CI excludes 1.0 but verdict is INCONCLUSIVE · PASS (numbers) / CONDITION (wording)

### What the CI does and does not mean

- The **only pre-registered confirmatory endpoint** is the 1.2× gate, three branches: `CI_lo > 1.2` → GATE_12X_SUPPORTED; `CI_hi < 1.2` → GATE_12X_NOT_SUPPORTED; otherwise INCONCLUSIVE (`analyze_t4.py:classify_verdict`; A2/A3). At n=30, `CI_hi = 1.2301 > 1.2`, so the pre-registered verdict is **INCONCLUSIVE**. The CI excluding 1.0 does **not** change or strengthen that branch; it is not the gate.
- The 1.0 exclusion is a **secondary, exploratory, interim** observation, not a confirmatory claim: (i) no >1.0 endpoint is pre-registered; the code merely reports `ci_contains_1.0` as a flag; (ii) n=30 is the A3 **interim** look whose only pre-registered role is to trigger expansion when the CI crosses 1.2; the final confirmatory analysis is n=50; (iii) a post-hoc 1.0 test adds a second inference with no multiplicity control.
- The 1.0 exclusion is **fragile to outlier handling**: full-set CI [1.0299,1.2301]; trimmed (0.5<sp<2, n=28) CI [**1.0077**,1.1097]; excluding all sp>1.5 (n=27) CI [**1.0005**,1.0685]. It is stable to the bootstrap seed (1.029–1.032) but hinges on the two high-leverage pairs (blocks 10, 15). The sign test (22/30 speedups >1, two-sided p=0.016) supports direction, not magnitude; it is also secondary.
- Therefore the sentence **"fused is statistically faster than two_pass at n=30" is not allowed as a confirmatory claim**. It may be rephrased only as an explicitly exploratory/secondary observation, or omitted. The pre-registration supports exactly: **1.2× gate INCONCLUSIVE at n=30 → expand to 50**; nothing about a confirmatory 1.0 difference.

### Misreading risk in current text

Moderate. Commit `1e156d2` leads with "CI excludes 1.0 but crosses 1.2", and the JSON field `ci_contains_1.0: false` is visually prominent before `verdict: INCONCLUSIVE`. The generic note ("CI contains 1.0 = no measurable difference") does not explain the reverse or state that the verdict is governed by the 1.2 gate. A skimmer can overread the 1.0 flag as "fused is significantly faster" and ignore the 1.2 crossing. Fix by adding a `verdict_basis` field/note and leading with the 1.2 branch.

### Recommended exact final-report wording constraints

1. Lead with: **"Pre-registered 1.2× gate: INCONCLUSIVE — r2 n=30 geometric-mean speedup 1.1145, 95% CI [1.0299, 1.2301], upper bound 1.2301 > 1.2; A3 expansion to 50 is triggered."**
2. Then, separately: **"The same CI excludes 1.0. This is a secondary/exploratory, interim observation, not the pre-registered endpoint; it is sensitive to the two high-leverage pairs (blocks 10 and 15): trimmed (0.5<sp<2) CI [1.0077,1.1097], excluding sp>1.5 [1.0005,1.0685]."**
3. Co-report exactly: **"r1 exploratory: geo 1.1399, CI [0.9600,1.3712], median 1.0430, trimmed 1.0548. r2 confirmatory: geo 1.1145, CI [1.0299,1.2301], median 1.0531, trimmed 1.0525. No pooling; r2 does not replace r1."**
4. Do **not** write: "fused is significantly faster", "证明 fused 更快", "T4 显著", "1.14× speedup", "r2 replaces r1", or "1.2× gate not supported" at n=30 (it is INCONCLUSIVE, not NOT_SUPPORTED).
5. Keep the 1.809×/1.03× anchors and the "CI-only, no speedup claim" boundary; the 1.2 gate is a 16-step decode-window ratio, not TPOT or end-to-end speedup.
6. At n=50, apply the rule mechanically and report the exact CI to at least 4 decimals: `CI_hi < 1.2` is NOT_SUPPORTED, `CI_hi > 1.2` is INCONCLUSIVE; do not round an upper bound of 1.1999 to 1.20. If NOT_SUPPORTED, say "1.2× gate not supported", not "no difference" (the CI may still exclude 1.0).

## Finding 7 — A3 expansion review (early) · PASS (execution) / FAIL (analysis path)

### n=50 projection is a coin flip, not "near-certain INCONCLUSIVE"

- Observed r2 log-scale mean = 0.10836, sd = 0.25214 (n=30), se = 0.04603. At n=50, se = 0.03566; normal 95% half-width = 0.06989 → projected CI **≈[1.0392, 1.1951]** at the point mean. Scaling the observed asymmetric bootstrap upper half-width (0.0988) by √(30/50) gives upper **≈1.2031**. The truth is between these: the bootstrap percentile upper is right at 1.2.
- Predictive simulation (20 new blocks drawn from the empirical/normal r2 distribution, 4,000 sims, percentile bootstrap): median n=50 upper **1.196**, 90% predictive interval **[1.147, 1.264]**; **P(CI_hi < 1.2) ≈ 0.54**, P(INCONCLUSIVE) ≈ 0.46, P(GATE_12X_SUPPORTED) ≈ 0. So the pre-registered endpoint is **not near-certain INCONCLUSIVE**; NOT_SUPPORTED is slightly more likely than INCONCLUSIVE, and either is possible.
- The A3 text's "几乎必然 INCONCLUSIVE" and n≈377 power estimate were based on r1's sd 0.506. r2's sd is 0.252, roughly half; at the observed mean/sd, the normal-approximation n needed for an upper bound <1.2 is **≈44.6** (and ≈20.8 for a lower bound >1.0), not 377. The A3 parenthetical prediction is stale and must not be treated as a pre-ordained result. The rule itself (cap 50; if upper still >1.2 → INCONCLUSIVE terminal) remains valid.
- Because the result is boundary-sensitive, the final report must print the n=50 CI to ≥4 decimals and state the exact branch; do not pre-commit to INCONCLUSIVE and do not round 1.1999 to 1.20.

### A3 execution is correct (cap 50, no extension)

- Expansion process launched 19 s after the 30-block plan ended: `python scripts/t4_paired_blocks.py --plan --config L128 --blocks 50 --suffix r2 --seed-base 2026112600` (PID 33316, 07:55:47 local). At audit time it was running block 32; blocks 30–31 had completed START/END pairs. `run_plan` iterates `range(args.blocks)` (`t4_paired_blocks.py:229`), so the hard cap is 50; there is no automatic extension path. Blocks 0–29 are `skip_exists` after `_json_ok` validation, so the 30-block data are reused, as A3 intends. **PASS on execution.**
- Scope caveats for the 50-block summary: rows for skipped blocks 0–29 have `exit: null` and no `attempts` key; the A3 "attempts all [0]" check must be scoped to blocks 30–49. Reconciliation will count the shared log (100/100 if all complete), not just the 20 new pairs; the 30-block 60/60 is a snapshot at 23:55:29 and the log has since been appended (block 30+). Report both scopes explicitly.

### Analysis path is not ready · FAIL

`analyze_t4.py` **cannot analyze the 50-block set as written**:

- `N_BLOCKS = 30` (line 22); `load_pairs` iterates `range(N_BLOCKS)` (line 36) regardless of the `n_blocks` argument; `analyze_config` accepts `n_blocks` but only uses it for the `n_blocks_planned` metadata (line 112); `main()` has `--suffix` and `--out-tag` but **no `--blocks`/`--n-blocks`** (lines 172–177). The `n_blocks` parameter is dead.
- Consequence: `python scripts/analyze_t4.py --config L128 --suffix r2 --out-tag _n50` after the expansion will silently read only blocks 0–29, report `n_blocks_valid=30`, `n_blocks_missing=0`, and emit an n=30 verdict under an n=50 filename. Blocks 30–49 will not be counted as missing because they are outside the hardcoded range — the exact silent-truncation failure A5 was supposed to eliminate.
- Fix before the n=50 analysis (CPU-only, no GPU re-run): add `--blocks` (default 50 for the expansion artifact), pass it through `analyze_config` → `load_pairs`, and change the loop to `range(n_blocks)`. Commit the change **before** unblinding/analyzing blocks 30–49; verify the n=30 r2 artifact is unchanged (it should be, since blocks 30+ are absent at n=30). Also assert `seed == seed_base + block`, `run_id`, `length`, and `steps` for the new files; the current hard assertions cover only cross-arm seed/token equality, state_count, fp_fusion, and finite.
- Pre-registration status: A3 says "追加 block 30–49 (`--plan --blocks 50`), 上限 50 即停"; execution follows that. But the pre-registered **endpoint** cannot be computed by the committed code; until fixed, the A3 path is not complete. **FAIL on analysis readiness**, not on the 30-block data.

## Required actions before T4 close / n=50 analysis

1. **Fix `analyze_t4.py` block count** (add `--blocks` / thread `n_blocks` into `load_pairs`), commit before n=50 analysis; confirm the n=30 artifact remains bit-identical. This is the blocking item.
2. Add an explicit `speedup_outliers` list to the analysis artifact/report: **block 10 = 2.3670**, **block 15 = 2.6054** (only pairs outside [0.5,2]); note block16 = 1.7342 as high-leverage but inside. Include the per-pair wall regime (10: 3.33 vs 7.88 s; 15: 3.39 vs 8.83 s).
3. Co-report r1 and r2 unconditionally (geo/CI/median/trimmed), add an r1 reference block or commit a regenerated `t4_paired_analysis.json` (r1), and keep the "no pooling / no replacement / no speedup claim" boundary.
4. Correct the A3 language: remove "几乎必然 INCONCLUSIVE" as a prediction; state that at n=50 the projected upper is ≈1.196–1.203 and the branch is genuinely open (P(NOT_SUPPORTED)≈0.54). Apply the rule mechanically; print ≥4 decimals.
5. Disclose the `baseline_commit` split (4a7f5aa/9ac5049/cd5182c; no measurement-path diff) and the idle-to-idle clock sampling limitation (SM 210→210 = 0.00%, but boundary-only; no in-window clock record).
6. Harden `_reconcile` to count raw START/END lines and key on pid (the dict-overwrite blind spot); scope the A3 attempt/ reconciliation checks to blocks 30–49 and report the shared-log 100/100 separately from the n=30 60/60 snapshot.

RM_VERDICT: FAIL (the r2 30-block dataset passes every A2 QC gate and reproduces exactly: geo 1.1144505, CI [1.0299390,1.2301297], median 1.0530510, n=30, missing=0, 60/60 balanced, zero claim conflicts, attempts [0]; the FAIL is on A3 readiness: analyze_t4.py hardcodes N_BLOCKS=30 and silently ignores blocks 30–49, so the pre-registered n=50 endpoint cannot be computed as written; the required A2 block-level list of speedups >2 (blocks 10, 15) is missing; and A3's "near-certain INCONCLUSIVE" is contradicted by the r2 dispersion — projected n=50 upper ≈1.196–1.203, P(NOT_SUPPORTED)≈0.54. No re-run of blocks 0–29 is required.)
