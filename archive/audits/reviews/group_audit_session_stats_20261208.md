# Group Audit: Cross-Model Adapter Session Benchmark + Paired Analysis (E30 §1.2)

**Date**: 2026-12-08
**Auditor**: Code/statistics audit (read-only subagent)
**Commit range**: `f031504^..d4d5ba6` (HEAD `d4d5ba6`, tag `v1.7`)
**Verdict**: **CONDITIONAL** — no HIGH finding; every number in E30 §1.2 reproduces
exactly, but five MEDIUM protocol/provenance gaps must be closed before the 1.079x/1.039x
numbers are reused outside the exploratory note.

**One-line answer on E30 §1.2**: **supported as written.** The paired geomeans, percentile
CIs, `n_regress`, 12-token protocol, upper-median labeling, and the 1.0063 t-CI are all
correct. The "stepwise prefill" half of the regime sentence is *not recorded in the
artifact* (it is corroborated by wall-clock, see M5). The claim must stay "preliminary /
borderline"; it is not a confirmed speedup.

---

## 1. Scope, files, hashes

| Item | Path | SHA256 | Bytes |
|---|---|---|---|
| Benchmark | `triadic-gdn-inference/scripts/p6_cross_session.py` | `bcce7efa830b12141ddc7287ad982a03dd578b4bfef60de9065c8c94ff677acb` | — |
| Analysis | `triadic-gdn-inference/scripts/analyze_cross_model_session.py` | `c6e4c609da84503e7a5bac920d8f4e526ac9057117abe01c0e62831a4e02bc99` | — |
| 340M n=6 | `results/phase_ii/p6_cross_model/p6x_session_gdn340m_n6_20261208_153252.json` | `f06823f9c47d0e726cfe22a3343839c46b97c446b3d57a0a5fefc42b08c77bb3` | 7,448 |
| Kestrel n=6 | `results/phase_ii/p6_cross_model/p6x_session_kestrel_n6_20261208_153432.json` | `a094e843f90738e499d02b50d3da5a6378cc3aba4d3fa38ea1c911161c564d05` | 7,303 |
| Paired v2 | `results/phase_ii/p6_cross_model/p6x_paired_analysis_v2_20261208_163140.json` | `dc914a7aab9957dd9e7fa7c0a4753f9827e68128c9d6824eb7d88b2b11b0639e` | 969 |
| Paired v1 (superseded) | `results/phase_ii/p6_cross_model/p6x_paired_analysis_20261208_161655.json` | `411628a83fabf83a9dee90552c7ab695bc72094db524dd84075e779b9fb65c22` | 1,944 |
| Manifest sidecar | `results/manifests/e30_run_manifest.json` | 22/22 entries verified | — |
| Provenance sidecar | `results/manifests/e30_provenance.json` | in-scope script hashes `:14,16` verified | — |

The two script hashes match `e30_provenance.json:14,16`; all 22 manifest entries match
their recorded SHA256 and byte counts. The v2 analysis artifact is **byte-identically
reproduced** by the committed analysis script (see §8).

Read-only: no source, result, manifest, or doc was modified. `python -m py_compile` wrote
only gitignored `__pycache__` entries. The only repo file written by this audit is this
report. (An untracked sibling report, `reviews/group_audit_int8_gemv_20261208.md`, was
already present and was not touched.)

Method: static read of both scripts and the adapter; independent Python recomputation from
the stored arrays; exact bootstrap by enumeration; `py_compile` under `conda run -n exp`.
No GPU benchmark was re-run (as instructed), so the 12 per-step timings behind each
per-seed median are **not independently verifiable** — they are not stored (L7).

---

## 2. Protocol verification

| Check | Result | Evidence |
|---|---|---|
| 128-token prefill | **PASS** | `p6_cross_session.py:32` `torch.randint(0, 32000, (1, 128), ...)`; vocab is 32000 in both `config.json` files, so the range is valid |
| 12 greedy tokens | **PASS (artifact), stale default** | artifact `n_tokens: 12` (`..._153252.json:12`); script default is 16 (`p6_cross_session.py:79`) and the docstring says "16-token" (`:3-4`). The 12 was a CLI override and is recorded |
| Identical seeds per mode | **PASS** | `torch.manual_seed(seed)` at `:31` is re-executed for every mode; the same `randint` follows, so both modes see the same 128 ids |
| Identical generated tokens | **PASS (verified), but not checked by the script** | all 6 seeds × 3 modes are token-identical (e.g. 340M seed 20264002 = `28733, 28760, 3329, ...` in `two_pass`, `fused`, `reference`; Kestrel seed 20264002 = `753, 24685, 2, ...`). The script initializes `tokens_match = 0` (`:28`) but never uses it — there is no cross-mode assertion |
| Warmup | **FAIL (none in the timed loop)** | `run_mode` (`:26-47`) has no warmup; the 3 warmups at `:59-60` belong to `graph_feasibility` and happen after all timing. The first decode of every seed is cold, and the first seed of a mode block is visibly elevated (M1) |
| CUDA synchronization | **IMPLICIT ONLY** | no `torch.cuda.synchronize()` in the timed path. The `nxt = int(out["logits"][0, -1].argmax())` at `:42` forces a D2H sync *inside* the timed window, which is what makes the reading valid; there is no sync *before* `t0` at `:40` |
| Timer section | **decode + token selection + H2D copy** | `t0` at `:40` → `decode_one` → argmax → `int()` → `t1` at `:43`. `decode_one` itself builds a new CUDA token tensor per step (`gdn340m_adapter.py:772`), so the measured 26–30 ms includes an unpinned H2D copy, argmax, and sync. That is a defensible end-to-end token latency, but it is not pure decode-kernel time |
| Prefill excluded | **PASS** | `int(out["logits"][0, -1].argmax())` at `:35` syncs the prefill before `t0` at `:40` |
| `median_ms_geomean_proxy` is an upper median | **PASS** | per-file `per_seed` n=6 → `sorted(vals)[3]` = 4th of 6 (`:93`); per-seed n=12 → `sorted(walls)[6]` = 7th of 12 (`:45`). Recomputed for all 3 modes in both files: field == upper median exactly |
| Mode order | **FIXED, not randomized, not recorded** | hard-coded `two_pass → fused → reference` at `:90`. No `arm_order` field in the JSON (the sibling P6 v4 artifact records `arm_order` per seed) |

**Consequence of no warmup.** In the 340M n=6 run the first seed of each block is 11–22 %
above the within-mode median: `two_pass` seed 1 = 32.75 ms vs 29.43 ms median of seeds 2–6
(+11.2 %), `fused` seed 1 = 32.57 ms vs 26.59 ms (+22.5 %). The same pattern appears in the
superseded n=2 run (32.21 vs 29.82; 31.18 vs 27.44). The `reference` block does not show it
(seed 1 = 31.59 ms vs 31.63 ms median of seeds 2–6), so the cause is not simply a global
clock ramp — it is un-instrumented (Triton first-call/allocator/clocks are all candidates).
Leave-one-out
geomeans: 340M `[1.0625, 1.0993]`, Kestrel `[1.0256, 1.0609]`. Dropping seed 1 **raises**
the 340M estimate from 1.0795 to 1.0949, so the cold-start bias is conservative for the
headline, not inflating it — but the point estimate is protocol-dependent by ~1.5 %.

---

## 3. Paired-statistics verification (independent recomputation)

Recomputed from `per_seed_ratios` and from the raw `per_seed[].median_ms` of the two n=6
files. Every stored digit matches.

| Quantity | Stored | Recomputed |
|---|---|---|
| 340M per-seed ratios | 1.0055274059, 1.1100396382, 0.9854808751, 1.0923738732, 1.1268583934, 1.1685337331 | identical |
| 340M geomean | 1.0794696018225247 | **1.0794696018225247** |
| 340M percentile CI | [1.0275686604487342, 1.1299248739452117] | **[1.0275686604, 1.1299248739]** (same 10k MC: `random.Random(20261208)`, 10,000 `rng.choice(logs)`) |
| 340M `n_regress` | 1 | **1** (seed 20264004, 0.985481) |
| 340M t-CI on log ratios (df=5, t=2.570582) | prose: lower 1.0063 | **[1.006270, 1.157994]** |
| Kestrel per-seed ratios | 1.0717831699, 1.1056160443, 0.9337941796, 1.0582501154, 1.0317603010, 1.0385637173 | identical |
| Kestrel geomean | 1.038549303301564 | **1.038549303301564** |
| Kestrel percentile CI | [0.9899679141108435, 1.0771133532026573] | **[0.9899679141, 1.0771133532]** |
| Kestrel `n_regress` | 1 | **1** (seed 20264004, 0.933794) |
| Kestrel t-CI | not stated | [0.977595, 1.103304] |

**Anti-conservativeness is real and disclosed.** The bootstrap interval is ~67 % of the
t-interval width on the same six log ratios; 340M bootstrap lower 1.02757 vs t lower
1.00627. Disclosed at
`submission/artifacts/E30_DIRECTION_C_EVIDENCE.md:29`, `:86`, `EXPERIMENT_LOG.md:498`, and
`FINAL_STATUS.md:69`. This is correct and unusually candid.

**Exact bootstrap (new check).** With n=6 the bootstrap has only 46,656 ordered resamples,
so I enumerated them exactly. Exact percentile endpoints:
340M **[1.027569, 1.131849]**; Kestrel **[0.991984, 1.077113]**. The stored 10k Monte
Carlo endpoints differ slightly at the non-claim end (340M upper 1.129925 vs 1.131849;
Kestrel lower 0.989968 vs 0.991984). The 340M lower bound — the endpoint the claim depends
on — is exact to four decimals (exact mass below it = 0.0254). No claim impact; the CI is
simply a MC draw, not the exact percentile.

**Other inferential context (not disclosed, but consistent with "borderline")**: 5/6 ratios
> 1 in both models; two-sided sign test p = 0.2188; one-sample t on log ratios gives 340M
t = 2.7994 (p = 0.0380) and Kestrel t = 1.6075 (p = 0.1689). With two checkpoints tested,
a Bonferroni ×2 on 340M gives p = 0.0760. "Borderline" is therefore appropriate, and
arguably generous.

---

## 4. Artifact / schema / manifest

**UTF-8 vs UTF-16.** All *current* artifacts are strict UTF-8 without BOM: the two n=6
session files and `p6x_paired_analysis_v2_*.json`. The **superseded v1** analysis artifact
is **UTF-16LE with BOM** (`ff fe 7b 00 ...`, 971 NUL bytes); `json.loads(...read_text(
encoding="utf-8"))` fails on it. Root cause is provable from git: the v1 script
(`64984a6:analyze_cross_model_session.py`) **printed JSON to stdout** and hard-coded
`base = Path(r"D:\experiment-tzh\...")`; the artifact was created by PowerShell stdout
redirection at 16:16:57, 37 s before the script was committed. The v2 script fixed both
(the current `:6` is script-relative, `:39` writes UTF-8). So the UTF-16 defect is confined
to the superseded file; L1/L2 record it because it is still in the manifest.

**Relative paths.** `model_dir` is `triadic-gdn-inference\checkpoints\gdn340m[_kestrel]`
(relative, Windows separators). No absolute path appears in any p6x artifact. The analysis
script has no absolute path (`:6` uses `Path(__file__).resolve().parents[1]`). Latent risk:
`p6_cross_session.py:88` stores `str(args.model_dir)` verbatim, so an absolute `--model-dir`
would embed one (L8).

**Glob / empty-input behavior.** The analysis globs only `p6x_session_*_n6_*.json` (`:38`),
so the superseded n=2 files (`p6x_session_gdn340m_20261208_152359.json`,
`p6x_session_kestrel_20261208_153110.json`) and both analysis files are excluded. Confirmed
the glob returns exactly the two n=6 files. **If none match, it does not crash**: the list
comprehension is empty, the script writes `{"schema": "p6x_paired_analysis_v2", "results":
[]}`, prints the path, and exits 0. I reproduced this in an isolated temp tree. This is a
silent-success failure mode (M4).

**Manifest status flags** (`e30_run_manifest.json`): the two n=2 files are
`superseded_by_n6` (`:13-16, :25-28`); the two n=6 files are `current` (`:19-22, :31-34`);
analysis v1 is `superseded_by_v2` (`:103-106`); v2 is `current` (`:127-130`). All correct.
Note: the superseded files are **n=2 seeds × 8 tokens**, not n=1; the flag name is still
accurate. All 22 manifest hashes/bytes verify.

**Missing metadata.** The raw p6x JSONs have only `schema`, `model_dir`, `seeds`,
`n_tokens`, `modes`, `speedup_fused_over_two_pass`, `graph_feasibility`. They lack
`run_id`, `exit_code`, `git_head`, GPU/torch/triton, `prefill_impl`, `kernel_dtype`,
`warmup`, and `arm_order` — all of which the sibling `p6_full_v4_20261208_081043.json`
carries (`metadata`, `run_id`, `exit_code: 0`, per-seed `arm_order`). E30 §4 justifies this
by saying the E30 JSONs "predate the P6-style metadata block", but the p6x files were
written at 15:23–15:36, about **seven hours after** `p6_full_v4` (08:10) established that
block. The sidecar supplies git/GPU/torch and script hashes, but not exit code or prefill
regime. (M5)

---

## 5. Raw JSON vs analysis output

There are two different speedups, and only one is cited:

| Model | Raw `speedup_fused_over_two_pass` (ratio of upper medians) | Paired geomean (analysis v2, cited) | Delta |
|---|---|---|---|
| 340M | **1.1268583933727447** | **1.0794696018225247** | +4.39 % |
| Kestrel | **1.0505367365228** | **1.038549303301564** | +1.15 % |

The raw field is not wrong for its definition (`tp/fu` of the two
`median_ms_geomean_proxy` fields, `p6_cross_session.py:96-98`), but the field name
`speedup_fused_over_two_pass` reads like the headline and it is **not** the paired estimate.
`median_ms_geomean_proxy` is also a misnomer: it is the upper median, not a geomean, and the
analysis never reads it. E30 §1.2 labels the table values as upper medians (`:29`), which is
good, but nothing in the JSON labels the 1.1269/1.0505 fields, and no artifact records the
conversion. A downstream consumer who reads the raw JSON will get a number 4.4 % larger than
the paper-facing claim. (M2)

Constructive fix: the per-mode **geometric means** are 340M 30.1005 / 27.8845 and Kestrel
28.2216 / 27.1740; their ratios are exactly the paired geomeans (1.079470 / 1.038549).
Replacing the table's upper medians with these values would make the table arithmetically
reproduce the cited ratio (currently 30.27/26.86 = 1.127, not 1.079). (L4)

---

## 6. Findings by severity

### MEDIUM

**M1 — No warmup; fixed, unrandomized mode order; order not stored.**
`p6_cross_session.py:26-47` times every decode from the first call; `:90` runs modes in a
fixed `two_pass → fused → reference` order. There is no warmup and no `arm_order` field.
The first seed of a block is 11–22 % above the within-mode median in two of three modes,
reproducibly across the n=2 and n=6 runs; leave-one-out geomeans span
`[1.0625, 1.0993]` (340M) and `[1.0256, 1.0609]` (Kestrel). The direction survives, and
dropping seed 1 *raises* the 340M estimate, but mode and time are confounded and the
protocol is not reproducible without the CLI. Evidence:
`p6x_session_gdn340m_n6_20261208_153252.json:19,132`; contrasting `p6_full_v4` records
`arm_order`. This is the main threat to treating 1.079x as a stable magnitude.

**M2 — The raw artifact's only speedup field is the unpaired 1.1269 / 1.0505, not the cited
1.0795 / 1.0385; `median_ms_geomean_proxy` is an upper median.**
`p6x_session_gdn340m_n6_...json:15,128,354`; `kestrel...:15,128,354`. The analysis script
ignores the field entirely (`analyze_cross_model_session.py:11-15` recomputes from
`per_seed[].median_ms`). E30 §1.2 labels the *table* (`:29`) but the artifact itself is
unlabeled. See §5.

**M3 — The analysis artifact is not self-describing; the 1.0063 t-CI exists only in prose.**
`p6x_paired_analysis_v2_...json:5-39` records `file, n, paired_geomean, ci95,
per_seed_ratios, n_regress` but **not** `ci_method`, `bootstrap_seed`, `n_boot`, the t-CI,
or input SHA256. The anti-conservative disclosure (the reason the claim is "borderline")
therefore cannot be regenerated from the artifact alone, unlike the NLL v4 artifact which
the same E30 doc praises for carrying method/seed (`E30...:58`). The committed script does
not emit a t-CI anywhere (grep of `scripts/*.py` for `t_ci|t-interval|1.0063` returns
nothing). The stored 10k MC interval also differs slightly from the exact interval
(§3). Low numeric impact, but it breaks the "self-describing artifact" standard.

**M4 — The analysis script silently succeeds on empty input and does not validate pairing.**
`analyze_cross_model_session.py:38` builds `results` from a list comprehension; if the glob
is empty it writes `{"schema": ..., "results": []}` and exits 0 (verified in an isolated
tree). `:14` pairs by `zip(per, fused)` with no check that lengths match, that the seed lists
are equal, that `n_tokens` is the expected 12, or that `n>=2`. A renamed run, a partially
written JSON, or a future n6 rerun dropped into the directory would silently change or
empty the headline. `:39` also overwrites `--out` without the refusal guard used by the
benchmark script (`p6_cross_session.py:82-83`), contrary to `scripts/AGENTS.md`.

**M5 — Raw artifacts lack the P6-style metadata block and the justification for that is
chronologically false.**
The p6x JSONs (15:23–15:36) contain no `run_id`/`exit_code`/`git_head`/GPU/torch/
`prefill_impl`/`arm_order`, while `p6_full_v4_20261208_081043.json` (08:10) does. E30 §4
(`E30_DIRECTION_C_EVIDENCE.md:99`) says the E30 JSONs "predate the P6-style metadata
block"; they postdate it by ~7 h. The sidecar (`e30_provenance.json:3-22`,
`e30_run_manifest.json`) covers git/GPU/torch and script hashes, but not exit code and not
the prefill regime. `results/AGENTS.md` requires `exit_code` in every JSON.

### LOW

**L1 — Superseded v1 analysis artifact is UTF-16LE.**
`p6x_paired_analysis_20261208_161655.json` begins `ff fe 7b 00`, 1,944 bytes, 971 NULs;
strict UTF-8 parsers fail. It is `superseded_by_v2` in the manifest, so no current claim
depends on it. Root cause: the v1 script printed to stdout and hard-coded an absolute path
(§4). v2 is clean UTF-8 and machine-reproduces byte-for-byte.

**L2 — UTF-8 BOMs.** `analyze_cross_model_session.py` starts with `ef bb bf` (Python
tolerates it; `py_compile` passes), and `e30_run_manifest.json` also has a BOM (my
`json.loads(read_text("utf-8"))` needed `utf-8-sig`). Strict JSON consumers will reject the
manifest. Minor, but inconsistent with the p6x artifacts' plain UTF-8.

**L3 — Benchmark script hygiene.** Docstring says "16-token" and the default is 16
(`:3-4, :79`) while the cited protocol is 12; `tokens_match = 0` (`:28`) is dead and there
is no cross-mode token assertion; `model_dir` is an unused parameter of `run_mode` (`:26`);
`graph_feasibility` calls `sess.prefill(ids)` at `:55` **outside** the `try` at `:57`, so a
prefill failure after 90 s of measurements aborts the run before the artifact is written;
the analysis script has no `if __name__ == "__main__"` guard (`:34-39`), so importing it
executes argparse.

**L4 — E30 §1.2 table columns do not reproduce the cited ratio.**
30.27/26.86 = 1.127 and 28.17/26.81 = 1.051, not 1.079/1.039. The text labels the columns
as upper medians (`:29`) and calls 1.079 the paired statistic, so this is not a false claim,
but a reader who divides the table gets a different speedup. Using per-mode geomeans
(30.10/27.88 and 28.22/27.17) makes the table exact (§5). Also flagged by EA/DA/CA; still
open.

**L5 — No multiplicity or sign-test note.** 340M t p = 0.0380, Bonferroni ×2 = 0.0760;
sign test 5/6, p = 0.2188. "Borderline" is honest and arguably generous; the doc does not
say which test produced "borderline" (it is the t-interval). Kestrel p = 0.1689, so
"non-significant" is safe.

**L6 — `git_head_at_generation` is mislabeled.**
`e30_provenance.json:3` records `e5e832b` (commit time 16:37:49, introduced in `6fb6b23` at
16:38:12) while the p6x artifacts were generated 15:23–15:36 and `f031504` (which first
committed the benchmark) is 15:37:01. The field is the HEAD at *provenance* generation, not
at artifact generation. Script hashes pin the actual code, so impact is low.

**L7 — Only per-seed medians are archived, not the 12 timings.**
`per_seed` stores `seed`, `median_ms`, `generated` only (`p6x_session...:16-34`); the 12
`walls` values per seed (`p6_cross_session.py:43`) are discarded. The medians, and hence the
1.079x, cannot be recomputed from the artifact; only the *analysis of the medians* is
auditable. This matches the P6 v4 per-seed-median convention, but it limits independent
audit of the measurement itself.

**L8 — Latent absolute path.** `p6_cross_session.py:88` stores `str(args.model_dir)`; the
current artifact is relative, but an absolute `--model-dir` would embed a machine path.
Cosmetic now; a schema rule should normalize to repo-relative.

### INFO

**I1 — Exact bootstrap endpoints** (46,656 ordered resamples): 340M
`[1.027569, 1.131849]`, Kestrel `[0.991984, 1.077113]`. The stored 10k MC interval is
slightly different at the non-claim end; the 340M lower bound is exact to 4 dp.

**I2 — Per-mode geomeans equal the paired geomean by construction.** 340M
30.100466/27.884496 = 1.079470; Kestrel 28.221562/27.174023 = 1.038549. This is the
cleanest way to make §1.2's table self-consistent.

**I3 — n=6 bootstrap is coarse by design.** 46,656 ordered resamples, 462 distinct
multisets; the 2.5/97.5 endpoints are determined by a handful of order statistics. This is
the mechanical reason the percentile interval is narrow, and reinforces the t-CI caveat.

**I4 — Superseded files are n=2, not n=1.** `p6x_session_gdn340m_20261208_152359.json:5-11`
and the Kestrel twin contain 2 seeds × 8 tokens. The manifest's `superseded_by_n6` flag is
correct, and the n6 glob excludes them.

---

## 7. E30 §1.2 claim-by-claim

| E30 §1.2 claim | Evidence | Verdict |
|---|---|---|
| GDN-340M two_pass 30.27 ms / fused 26.86 ms | raw fields `30.272599949967116` / `26.86459996039048` = upper medians | **SUPPORTED** (labeled as upper medians) |
| 340M paired geomean 1.079x [1.028, 1.130], 1/6 | recomputed 1.0794696018 [1.0275686604, 1.1299248739], 1/6 | **SUPPORTED exact** |
| Kestrel 28.17 / 26.81 ms; 1.039x [0.990, 1.077], 1/6 | recomputed 1.0385493033 [0.9899679141, 1.0771133532], 1/6 | **SUPPORTED exact** |
| 12 tokens/seed | `n_tokens: 12` in both artifacts | **SUPPORTED** |
| Per-mode ms are upper medians | n=6 index 3, n=12 index 6; verified for all 3 modes | **SUPPORTED** |
| Percentile bootstrap, seed 20261208 | `analyze_cross_model_session.py:9,18-28`; byte-identical reproduction | **SUPPORTED** |
| t-CI 340M lower 1.0063 | recomputed [1.006270, 1.157994] | **SUPPORTED exact** |
| Percentile CI anti-conservative at n=6 | width ratio ~67 %; exact bootstrap confirms | **SUPPORTED**; disclosed at `E30:29,:86`, `EXPERIMENT_LOG:498`, `FINAL_STATUS:69` |
| "adapter session runs FP32 with a stepwise prefill fallback at D=256" | FP32 weights/activations: `load_gdn340m` returns fp32 (`gdn340m_adapter.py:527-554`) and `p6_cross_session.py:86` keeps them fp32; decode kernels cast q/k/v to **bf16** at the boundary (`gdn340m_adapter.py:652,674-683`); stepwise is the adapter's OOR fallback (`:724-759`) but `prefill_impl` is **not stored** | **SUBSTANTIALLY SUPPORTED**, but (a) "FP32" means weights/activations, not the kernel boundary; (b) the stepwise half is not artifact-traceable |
| "not the BF16 arena runtime" | arena does `gpt.to(torch.bfloat16)` (`p6_end_to_end_system.py:120`); p6x keeps FP32 weights | **SUPPORTED** |
| Graph capture "not implemented", not "infeasible" | `feasible: false` with the unpinned-copy `RuntimeError` (`..._153252.json:355-358`); doc `:31-33` is careful | **SUPPORTED** |

Corroboration for stepwise prefill: the 340M n=6 run took 94 s (run ID 15:32:52 → file
mtime 15:34:26) for 18 × (128-token prefill + 12 decodes). At ~27 ms/decode that is ~62 s
of stepwise prefill; a working chunk prefill would be sub-second. The n=2 run (43 s) follows
the same scaling. This is strong circumstantial evidence, but still not recorded data.

---

## 8. Reproduction

```powershell
conda run -n exp python -m py_compile `
  triadic-gdn-inference\scripts\p6_cross_session.py `
  triadic-gdn-inference\scripts\analyze_cross_model_session.py      # exit 0

conda run -n exp python triadic-gdn-inference\scripts\analyze_cross_model_session.py `
  --out C:\Users\zyc\AppData\Local\Temp\opencode\repro_v2.json
# SHA256 == dc914a7aab9957dd9e7fa7c0a4753f9827e68128c9d6824eb7d88b2b11b0639e
# byte-identical to p6x_paired_analysis_v2_20261208_163140.json
```

Recomputation used only the Python standard library (`json`, `math`, `random`,
`itertools`, `statistics`); the t-CI uses df=5, t=2.5705818; the exact bootstrap enumerates
all 6^6 ordered resamples. No GPU run, no source/result/manifest/doc change.

---

## 9. Overall

**CONDITIONAL.** The statistics are correct: every stored geomean, CI, ratio, and
regression count reproduces to the last digit, the paired design is genuinely paired
(identical inputs and identical generated tokens in all 18 seed-mode cells), prefill is
excluded, and the anti-conservative n=6 interval is disclosed in four places. The E30 §1.2
numbers are supported **as exploratory, preliminary evidence**, not as a confirmed speedup.

The conditional status is for disclosure/traceability/robustness, not for a numeric error:

1. **C1 (M1/M5)** Record the timing protocol in the artifact or a sidecar: `warmup=0`,
   `mode_order`, `prefill_impl`, `kernel_dtype`, `run_id`, `exit_code`, `git_head`,
   `arm_order`. A one-line addition to `res` would have made the "stepwise prefill" claim
   self-verifying.
2. **C2 (M2/L4)** Rename `median_ms_geomean_proxy` to `median_ms_upper` and label or drop
   `speedup_fused_over_two_pass`; add `geomean_ms` per mode. Replace the §1.2 table's ms
   columns with per-mode geomeans (30.10/27.88; 28.22/27.17) so the table reproduces
   1.079/1.039 exactly.
3. **C3 (M3)** Extend the analysis artifact with `ci_method`, `bootstrap_seed`,
   `n_boot`, `t_ci95`, and input SHA256; emit the t-CI from the script so the "borderline"
   caveat is machine-reproducible.
4. **C4 (M4)** Make the analysis fail closed: non-zero exit on zero matched files, assert
   equal lengths/seed lists and `n_tokens==12`, and refuse to overwrite `--out`.
5. **C5 (L1/L2)** Re-encode the superseded v1 analysis as UTF-8 (or add a manifest note
   that it is UTF-16LE and non-machine-readable); strip the BOM from the analysis script and
   `e30_run_manifest.json`.

With C1–C4 (and ideally C5), the 1.079x/1.039x numbers would be fully traceable and reproducible; the
verdict could then be unconditional **for the exploratory record**. Even with them, the
claim should remain "preliminary, borderline" — the 340M result does not survive a
two-checkpoint multiplicity correction, and the 12-token, no-warmup, fixed-order protocol
is not a confirmatory design.

---

# Post-remediation recheck (2026-12-08)

This section supersedes the verdict in §0 for the post-remediation state; the original
findings above are retained as the audit history.

**Snapshot**: requested at `945d487`; the tree advanced during the recheck through
`ac5b162` (remediation) -> `e4ffd22` (provenance v6) -> `945d487` -> BOM hygiene
(`d7ebbcf`) -> provenance/manifest refreshes -> `c8c0751` (EA `scripts_at_generation`
correction). All file:line evidence below is at **`c8c0751`** unless stated. Several review
files, `EXPERIMENT_LOG.md`, `gdn340m_adapter.py`, and a new `tests/test_head_dim.py` were
being edited concurrently by other agents; none of them affects the p6x numbers, and none
was touched by this recheck. The p6x raw session JSONs are byte-identical to the original
audit (`f06823f9...` / `a094e843...`).

**Verdict: PASS for the remediation.** M1-M5 and the table item are closed; no HIGH or
MEDIUM finding remains. The only requested item still open is the **superseded v1 analysis
encoding (UTF-16LE)**, which is LOW, uncited, and manifest-marked `superseded_by_v2`; two
new LOW hygiene residuals are recorded below.

## R1. What was verified

| Check | Result | Evidence |
|---|---|---|
| Analysis script rewritten, v3 schema | **PASS** | `analyze_cross_model_session.py:1-124`; output `p6x_paired_analysis_v3_20261208_212057.json:2-11` |
| v3 numbers | **PASS exact** | 340M `1.0794696018225247` [1.0275686604487342, 1.1299248739452117], t-CI [1.0062702767, 1.1579936805]; Kestrel `1.038549303301564` [0.9899679141108435, 1.0771133532026573], t-CI [0.9775951276, 1.1033040416]; `n_regress` 1/1 (`v3:37-57,71-91`) |
| v3 self-description | **PASS** | `ci_method`, `bootstrap_seed`, `n_boot`, `t_ci_df5`, per-mode `geomean_ms_*`, input SHA256/bytes, `raw_field_notes` (`v3:3-23,46-47,76-80`) |
| v3 reproducibility | **PASS** | rerun is identical to the committed artifact except `generated_utc`; input SHA256/bytes all match; `py_compile` exit 0 |
| Fail-closed: empty input | **PASS** | `analyze_cross_model_session.py:94-96`; tested rc=1, no output file |
| Fail-closed: seed/length/n_tokens/non-positive | **PASS** | `:41-52`; function-level tests raise the intended `ValueError` for seed mismatch, 6-vs-5 lengths, `n_tokens=8`, and median 0 (the CLI propagates as rc=1) |
| Fail-closed: existing `--out` | **PASS** | `:92-93`; tested rc=1, file untouched |
| Benchmark schema v2 | **PASS** | `p6_cross_session.py:101-116` records `run_id`, `exit_code`, `git_head`, `warmup`, `mode_order`/`arm_order`, `prefill_impl`, `kernel_dtype`, `measurement`, `geomean_ms`, `tokens_match` |
| Default 12 tokens + warmup switch | **PASS** | `p6_cross_session.py:82-83` (`--n-tokens 12`, `--warmup 0`); docstring `:3-4` now says 12 |
| Token-mismatch exit | **PASS** | `p6_cross_session.py:134-138` (`tokens_match` across all three modes, `exit_code=1` on mismatch, returned at `:144`) |
| Status sidecar annotates raw files | **PASS** | `e30_artifact_status_20261208.json:33-54,66-87` record `warmup: 0`, `mode_order`, `n_tokens: 12`, `prefill_impl_recorded: false`, `kernel_dtype`, raw-field note |
| E30 §1.2 updated | **PASS** | `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md:24-33` (geomeans 30.10/27.88, 28.22/27.17; raw-field caveat; no warmup/fixed order; LOO; t-CI 1.0063; Bonferroni 0.076) |
| E30 §4 "predate" removed | **PASS** | `E30_DIRECTION_C_EVIDENCE.md:108` now says "written after the P6 metadata block ... an omission, not a pre-P6 artifact" |
| Manifest | **PASS** | 24/24 entries match SHA256/bytes at snapshot; v3 `a48ad571...` (2,694 B) and sidecar `98d4152f...` (14,207 B) current |
| Provenance script hashes | **PASS** | all 7 `scripts` entries match the current worktree (`e30_provenance.json:9-17`); `paired_analysis_v3` and `annotation_sidecar` hashes match (`:57-66`) |
| L6 generation-head label | **PASS (clarified)** | `e30_provenance.json:3` now names the v4-generation commit 5342990 (`:18` generation note), with `git_base` 88c1746 and `git_head_at_freeze` e5e832b (`:24-25`); `scripts_at_generation` pins the v4-producing code (`:67-97`) |
| UTF-8 / BOM of current artifacts | **PASS** | v3, manifest, provenance, sidecar are plain UTF-8; analysis script BOM removed (`d7ebbcf`) |

## R2. M1-M5 closure

| ID | Status | Evidence / residual |
|---|---|---|
| **M1** no warmup, fixed order, order not stored | **CLOSED** | The cited runs are still warmup=0 and fixed-order, but this is now disclosed and recorded: `E30:33`; sidecar `:41-46,74-79`; script supports `--warmup` and records `warmup`/`mode_order` (`p6_cross_session.py:83,109-111`). No claim change; the first-seed effect and LOO range are disclosed. |
| **M2** raw unpaired speedup / upper-median misnomer | **CLOSED** | `v3:8-11` labels `median_ms_geomean_proxy` as upper median and `speedup_fused_over_two_pass` as unpaired/not cited; sidecar `:50,83`; `E30:31` states 1.1269/1.0505 are unpaired and not cited; script adds `median_ms_upper`, `geomean_ms`, `_unpaired`, `paired_analysis_required` (`p6_cross_session.py:122-133`). |
| **M3** analysis not self-describing; t-CI in prose only | **CLOSED** | `v3:3-23` carries method/seed/n_boot/t-CI critical value/inputs; each result has `t_ci95_df5`, `geomean_ms_two_pass/fused`, `n_improve` (`v3:42-57,76-91`); rerun exact except timestamp. |
| **M4** silent empty success; no pairing checks; overwrite | **CLOSED** | `analyze_cross_model_session.py:41-52,92-96,123-124`; all five guards tested rc=1. **LOW residual** below: missing/null `n_tokens` still passes. |
| **M5** missing metadata; false "predate" justification | **CLOSED** | Sidecar `:33-54,66-87` records the protocol for the frozen raw files; `E30:108` retracts "predate"; future schema records the fields (`p6_cross_session.py:101-115`). **LOW residual** below: `prefill_impl` is a CLI default, not the adapter's measured value. |

## R3. LOW items from the original report

| Item | Status | Evidence |
|---|---|---|
| **Table ms columns do not reproduce the ratio** | **CLOSED** | `E30:26-29` now uses per-mode geomeans (30.10/27.88; 28.22/27.17), and `:31` says they reproduce the paired ratios "using unrounded values". Cosmetic: the 2-dp values divide to 1.0796/1.0387, so a reader who divides the displayed table gets 1.080/1.039; the unrounded values 30.100466/27.884496 and 28.221562/27.174023 give 1.079470/1.038549 exactly. |
| **UTF-16 superseded v1 analysis** | **OPEN (LOW)** | `p6x_paired_analysis_20261208_161655.json` is still UTF-16LE (`ff fe`, 1,944 B). Neither `e30_run_manifest.json:135-138` nor `e30_artifact_status_20261208.json:230-238` records the encoding; both say only `superseded_by_v2`. Strict UTF-8 consumers still fail on it. It is uncited, so no claim impact. |
| **BOMs** | **PARTIAL (LOW)** | Analysis script is clean (`"""` at byte 0, 4,707 B) and the manifest/provenance/sidecar are plain UTF-8. `p6_cross_session.py:1` still starts with `ef bb bf` (6,057 B worktree; present already at `f031504`, missed by the `d7ebbcf` hygiene pass). `py_compile` tolerates it. |

## R4. New LOW residuals introduced/left by the remediation

1. **Status sidecar has one stale self-hash.** `e30_artifact_status_20261208.json:204-206`
   records `e30_provenance.json` as `437718cc...` / 1,746 B, but at `c8c0751` it is
   `58c28461...` / 5,484 B (and was 5,269 B at `ba82337`). The other 21/22 sidecar entries
   match, and the manifest's provenance entry is current (24/24). The stale record is
   self-referential (the sidecar lists the provenance that lists the sidecar); drop the
   provenance entry from the sidecar or mark it `self_hash_excluded`.
2. **`prefill_impl` is asserted, not measured.** `p6_cross_session.py:84` defaults
   `--prefill-impl` to `"stepwise"` and `:112` writes `args.prefill_impl`, while `:35`
   already receives the adapter's measured value in `out["prefill_impl"]`
   (`gdn340m_adapter.py:759,766`). A future chunk-prefill run that omits the flag would be
   mislabeled. Current claims are unaffected: the sidecar says
   `prefill_impl_recorded: false` for the cited runs, and `E30:33` says so explicitly.
3. **Missing/null `n_tokens` passes the fail-closed check.**
   `analyze_cross_model_session.py:43` tests `j.get("n_tokens") not in (12, None)`, so a
   file with the key absent or null is accepted and recorded as `n_tokens: null`. Tested:
   both pass through. This narrows the docstring claim "refuses ... non-12-token runs"
   (`:7`). The two cited files have 12, so the current analysis is valid.
4. **`--base` outside the repo root fails with a raw `ValueError`.** `:98` calls
   `f.relative_to(ROOT)`; a temp `--base` produced
   `ValueError: ... is not in the subpath of ...` instead of a clean message. It is
   fail-closed (rc=1, no output), but the new option is only usable under the repo root.
   Minor; the default base is correct.

## R5. E30 §1.2 after remediation

The rechecked §1.2 is **supported and materially stronger** than at the original audit:

- Per-mode geomeans and paired ratios are mutually consistent (unrounded values reproduce
  1.079470/1.038549 exactly); the table no longer implies 1.127/1.051.
- The raw-field caveats (upper median; unpaired 1.1269/1.0505 not cited) are stated in the
  artifact, the sidecar, and the doc.
- The protocol is explicit: no warmup, fixed order, first-seed 11-22%, LOO 1.0625-1.0993.
- The statistical fragility is explicit: percentile CI anti-conservative at n=6, t-CI lower
  1.0063, 340M t p~0.038, Bonferroni x2~0.076; Kestrel non-significant.
- The regime is correct: FP32 weights/activations, bf16 q/k/v kernel boundary, stepwise
  prefill, not the BF16 arena runtime; `prefill_impl` is disclosed as absent from the raw
  JSON and supplied by the annotation sidecar.
- The claim remains "preliminary/borderline"; nothing here upgrades it to a confirmed
  speedup.

**Post-snapshot update (HEAD 84731e3)**: the sidecar/provenance hash cascade was resolved
after the snapshot by labelling the provenance entry `status: metadata_snapshot` and
pointing to the manifest as authoritative (`e30_artifact_status_20261208.json:306-312`); the
manifest re-verifies 24/24. **R4-1 is therefore closed at 84731e3.** The UTF-16 v1 remains
open: the sidecar's v1 entry (`:222-229`) still has no encoding note, and the file is still
`ff fe` UTF-16LE (1,944 B). R4-2/R4-3 and the `p6_cross_session.py` BOM are unchanged.

**Final line: PASS for the remediation** (LOW-only residuals after 84731e3: UTF-16 v1
remains unannotated; `prefill_impl` not instrumented; `n_tokens` null passthrough; BOM on
`p6_cross_session.py`).
