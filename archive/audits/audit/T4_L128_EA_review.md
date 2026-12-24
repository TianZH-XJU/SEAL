# EA Evidence Audit — T4 L128 (30 blocks × {two_pass, fused} = 60 artifacts)

- Auditor role: EA (Evidence Auditor), adversarial pass, 5-role chain.
- Date of audit: 2026-12-01 (run day).
- Scope: raw logs, exit codes, completeness of the T4 L128 evidence chain.
- Primary evidence sources:
  - `triadic-gdn-inference/results/end_to_end/opt_t4_L128_block{0..29}_{two_pass,fused}.json` (60 artifacts)
  - `triadic-gdn-inference/results/end_to_end/phase1_profile_rm.log` (the ONLY file containing `START t4 L128…` / `END t4 L128…` lines)
  - `logs/48h/*.log` (checked; contains **no** T4 START/END lines)
  - git object store (`ad714b8` snapshot of the RM log) for append-only verification
- Method: scripted parse (`json.load` + duplicate-key hook), line-numbered log parse, interval-overlap analysis, mtime/`created_utc` correlation, git diff of the log.

---

## Finding 1 — Result-file completeness & validity — **PASS**

| Check | Result |
|---|---|
| 60 files present, 0 missing, 0 unexpected | PASS (glob = 60; expected-set diff = ∅) |
| `json.load` succeeds | PASS 60/60 (no parse errors, no duplicate JSON keys) |
| Key-set uniformity across files | PASS — exactly **1 distinct key set** (22 keys) over 60 files: `arm, baseline_commit, batch, block, config, correctness_note, created_utc, final_state_sha256, finite, fp_fusion, length, peak_memory_mb, run_id, schema_version, seed, state_count, step_wall_us, steps, token_hash, tokenizer_revision, wall_us` |
| `finite == true` | PASS 60/60 |
| `state_count == 24` | PASS 60/60 |
| `schema_version == t4_paired_block_v1` | PASS 60/60 |
| filename ↔ `block`/`arm`/`run_id` consistency | PASS 60/60 |
| pairing invariants | PASS — `token_hash` and `seed` take exactly 30 distinct values (one per block, shared by both arms); `steps=16`, `batch=1`, `config=L128`, `length=128`, `baseline_commit` and `tokenizer_revision` constant |

No file with a divergent schema was found.

## Finding 2 — Exit codes directly captured (never backfilled); START vs END balance — **FAIL**

**2a. Where the evidence lives.** `grep 'START t4|END t4' logs/48h/*.log` → **0 matches**. The `logs/48h` directory only holds per-arm stdout/stderr for **blocks 0–2** (`opt_t4_L128_block{0,1,2}_{fused,two_pass}.{out,err}.log`, 6 files, stdout = printed result JSON, err = 0 bytes); blocks 3–29 have **no raw logs at all**. Consequently `phase1_profile_rm.log` is the single source of START/END/exit evidence — a single-point-of-failure in the chain (disclosure, not by itself a FAIL).

**2b. Counts (mandated FAIL criterion).**
- `START t4 L128_block…` = **89**
- `END t4 L128_block…` = **87**  → **89 ≠ 87 ⇒ FAIL (per audit brief: mismatch = FAIL)**
- Exit histogram over the 87 END lines: `exit=0` × **81**, `exit=1` × **6** (L74, L76, L78, L165, L167, L195).

**2c. Unmatched lines (exit never recorded for these attempts):**
- `phase1_profile_rm.log:136` `START t4 L128_block14 arm=fused pid=56092 05:19:31.7729081` — **no matching END**.
- `phase1_profile_rm.log:145` `START t4 L128_block16 arm=fused pid=55408 05:22:31.4942191` — **no matching END**.
(Both arms also carry an earlier START; only one END each.)

**2d. Arms lacking an END with `exit=0`:** **`L128_block20` / `two_pass`** — its only END is
`:164 START … pid=37260 05:28:09.6858662` → `:165 END … exit=1 05:28:19.0776358`.
59/60 arms have at least one `exit=0` END; block20 two_pass does not.

**2e. Artifact without a captured successful run (backfill risk):** `opt_t4_L128_block20_two_pass.json`
- `created_utc = 2026-11-30T21:32:13.513533+00:00` (= 2026-12-01 **05:32:13.51 +08**), mtime 05:32:13.579.
- There is **no** `START t4 L128_block20 arm=two_pass` at/near 05:32:13 anywhere in the log; the only logged attempt for this arm failed at 05:28:19 (`exit=1`).
- ⇒ The surviving artifact was produced by a process whose START/END/exit were **not captured**. The requirement "exit code directly captured for every arm" is **not met** for this arm.

**2f. Evidence *for* live (non-backfilled) capture — recorded, so the FAIL is bounded:**
- `git show ad714b8:…/phase1_profile_rm.log` (commit `ad714b8`, 2026-12-01 04:49:08, mid-run) = 72 lines ending at `END t4 L128_block2 arm=two_pass exit=0 04:34:25`; `git diff --numstat` vs working tree = **248 insertions, 0 deletions** ⇒ the T4 section was persisted incrementally and **no historical line was rewritten**.
- For 57/60 artifacts the file mtime precedes its paired END line by 1.7–3.6 s (write → process exit → END stamp), i.e. END lines follow their artifacts rather than being derived from them.
- The header disclaimer `phase1_profile_rm.log:2` ("START/END live stamps and child exit codes were NOT captured … artifact mtimes … exit inferred") is scoped to the Gate A **L64** section: lines 3–6 are explicitly tagged `artifact_trace_mtime` / `artifact_meta_mtime` / `exit=NOT_CAPTURED`. No equivalent disclaimer covers the T4 section; no other NOTE/WARNING/backfill marker exists anywhere in the file.
- START lines carry live child PIDs (e.g. `pid=46128`), which cannot be reconstructed from artifact metadata.

## Finding 3 — Known-incident log verification (retries were full re-runs, not patches) — **FAIL**

**3a. Stated incident vs log — the retry claim is not supported:**

| Claimed | What the log shows | Verdict |
|---|---|---|
| `block20 two_pass` transient failure, retried to fresh `exit=0` | `:164 START 05:28:09.685` → `:165 END exit=1 05:28:19.077`. **No second START/END for this arm exists.** Artifact `created_utc=05:32:13.51` has no logged run (see 2e). | **FAIL** — no captured fresh `exit=0`; the retry (if any) is unlogged ⇒ cannot exclude patching/backfill for this file |
| `block24 fused` transient failure, retried to fresh `exit=0` | `:190 START 05:31:09.403` → `:192 END exit=0 05:31:51.782` (artifact mtime 05:31:50.06 = this run); **then** `:194 START 05:32:24.837` → `:195 END exit=1 05:32:24.928`. The failure comes *after* the success; no later `exit=0`. | **FAIL as stated** (order inverted); artifact itself does trace to a clean `exit=0` run |

**3b. Failures present in the log but NOT in the stated incident (disclosure gap):** `exit=1` also at
- `:74` block0 fused 04:49:24.305 (dur 0.07 s), `:76` block1 fused 04:49:24.440, `:78` block2 fused 04:49:24.584 — all three re-run: `:79–:90` blocks 0/1/2 fused+two_pass 04:50:14 → 04:55:37, all `exit=0`, artifacts overwritten (mtimes 04:50:57–04:55:35 = re-run). **This part is a properly evidenced full re-run.**
- `:167` block20 fused `exit=1` 05:28:20 (second attempt of that arm).
- Total `exit=1` lines = 6; the stated incident covers only 2 of them and mis-states both.

**3c. Stated incident (and the manual edit) is documented nowhere in the repo:** grep for `block20|block24|block26|block27|block29|trailing brace|strip` across `*.md`/`reviews/` → no incident record. The RM log has no NOTE about it either. ⇒ chain-of-custody disclosure gap.

**3d. Manual `'}'` strip on 3 files — CONFIRMED by timestamps:**

| File | `created_utc` (+08) | logged END | mtime (last write) | drift |
|---|---|---|---|---|
| `opt_t4_L128_block26_fused.json` | 05:34:41.458 | `:209` exit=0 05:34:44.683 | **05:43:06.019** | +505 s |
| `opt_t4_L128_block27_two_pass.json` | 05:37:06.068 | `:221` exit=0 05:37:08.308 | **05:43:06.021** | +360 s |
| `opt_t4_L128_block29_two_pass.json` | 05:42:26.173 | `:236` exit=0 05:42:31.729 | **05:43:06.024** | +35 s |

All other 57 files: `|mtime − created_utc| ≤ 2.6 s`. The three files were touched **together, within 5 ms, at 05:43:06** — i.e. a single post-hoc edit outside any logged run (between the last L128 END 05:42:31 and the first L512 START 05:43:27). Assessment:
- The *content* of all three is consistent with real `exit=0` runs (`created_utc` falls inside the logged run window; schema/values identical to the 57 untouched files).
- Byte-level: all 60 files now end `...\r\n}` — the three edited files are byte-structurally indistinguishable from untouched ones ⇒ no residual anomaly.
- **But** there is no before-image/backup and no log entry, so the scope of the edit ("only one extra `}` removed") cannot be independently verified. Disclosed as an unverifiable post-hoc modification.

## Finding 4 — `TRITON_DEFAULT_FP_FUSION` environment discipline — **PASS (with disclosure: no log echo)**

- **Log evidence absent:** `grep TRITON_DEFAULT_FP_FUSION logs/48h/*.log` → 0 matches; `grep fp_fusion` over `opt_t4_*.log` → 0 matches; the only `fp_fusion` line in `phase1_profile_rm.log` is `:7 ORCHESTRATOR pid=42956 fp_fusion=0`, which belongs to the **Gate A** orchestrator, not the T4 runs.
- **Runtime artifact evidence present:** every one of the 60 JSONs records `"fp_fusion": "0"`. That field is read from `os.environ` *inside the child process* (`triadic-gdn-inference/scripts/t4_paired_blocks.py:97`) and the script hard-fails otherwise (`t4_paired_blocks.py:56-57` — `if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0": raise RuntimeError`). A run with the variable unset/non-zero could not have produced a JSON at all.
- Verdict: **PASS on runtime evidence, conditionally** — the requested *log-level* confirmation does not exist and is disclosed here as a condition.

## Finding 5 — GPU contention / one-process-per-arm — **FAIL (flagged)**

Window `05:27:59.962 → 05:42:31.729` contains overlapping START/END intervals with **distinct child PIDs**:

- **Same-arm concurrent pairs (17):** blocks **21,22,23,25,26,27,28,29 (both arms)** plus **20 fused** and **24 fused** each have two STARTs only ~50–130 ms apart with different PIDs and two ENDs ~50–60 ms apart, i.e. two logged executions of the same arm overlapping end-to-end. Example: `:166 START block21 fused pid=32120 05:28:19.094` + `:168 START block21 fused pid=44868 05:28:20.286` → `:169 END 05:29:02.659` / `:171 END 05:29:02.719`.
- **Cross-arm overlaps (18):** e.g. block20 fused run1 `05:27:59.962–05:28:20.216` overlaps block20 two_pass `05:28:09.685–05:28:19.077` (9.4 s) and block21 fused `05:28:19.094–…` (1.1 s); block24 two_pass `05:31:51.795–05:32:33.889` overlaps block24 fused run1 `05:32:24.837–05:32:24.928` and block25 fused `05:32:24.956–…` (8.9 s).
- **Unlogged concurrent work:** the block20 two_pass artifact was written at 05:32:13.51, inside block24 two_pass's window ⇒ ≥2 GPU processes at that instant, one of them unlogged.
- **Interleaving corruption in the log itself:** lines appear out of pairing order (e.g. `:166 START block21 fused` sits between `:165 END block20 two_pass` and `:167 END block20 fused`), and `:235`/`:236` are byte-identical duplicate END lines.
- **Clean boundaries:** blocks 0–19 (04:23:12 → 05:27:27) show strictly serial, non-overlapping intervals; L128 ends 05:42:31 and L512 starts 05:43:27 ⇒ no cross-config overlap.
- **Counter-evidence (disclosed):** paired runs have near-identical durations and **only one artifact write per arm** (mtime precedes *both* ENDs), so an alternative explanation is duplicated log emission by two logger instances rather than two live GPU processes. Differing PIDs argue against simple line duplication; either way the log **cannot demonstrate** one-process-per-arm for 05:27:59→05:42:31. Flagged as FAIL.

## Finding 6 — File mtimes inside the T4 execution window (2026-12-01) — **PASS**

- 60/60 mtimes on **2026-12-01**; **none** before or after that date.
- Range: `04:50:57.188` → `05:43:06.024`.
- T4 window from log: first `START t4 L128…` `04:23:12.386`, last L128 `END` `05:42:31.729`; all 60 mtimes lie inside (the latest three are the 05:43:06 manual edits, 35 s after the last END and 21 s before the first L512 START).
- Note: artifacts for blocks 0/1/2 from the first pass (04:23–04:34) were **overwritten** by the 04:49–04:55 re-run; the surviving mtimes are the re-runs'. The three 05:43:06 mtimes are post-run manual edits (Finding 3d), not run-time writes.

---

## Verdict summary

| # | Item | Verdict |
|---|---|---|
| 1 | 60 result files exist, valid, `finite=true`, `state_count=24`, uniform schema | **PASS** |
| 2 | Exit codes directly captured; START vs END balance | **FAIL** (89 START vs 87 END; 2 STARTs with no END; block20 two_pass has no `exit=0` END; its artifact was written by an unlogged run at 05:32:13) |
| 3 | Known incident: retries were full re-runs, not patched | **FAIL** (block20 two_pass: no logged retry at all; block24 fused: order inverted, last exit is `1`; incident undocumented in repo; 3-file manual `'}'` strip confirmed by mtime 05:43:06 with no before-image) |
| 4 | `TRITON_DEFAULT_FP_FUSION=0` for T4 | **PASS (conditional)** — runtime evidence in all 60 JSONs + hard assert in script; **no log echo exists — disclosed as condition** |
| 5 | No GPU contention / one process per arm | **FAIL** — 17 same-arm + 18 cross-arm overlapping intervals with distinct PIDs (05:27:59→05:42:31), plus one unlogged concurrent run |
| 6 | All 60 mtimes within 2026-12-01 T4 window | **PASS** |

EA_VERDICT: FAIL (START/END mismatch 89≠87 with 2 unclosed STARTs; block20 two_pass artifact has no directly-captured exit=0 — backfill risk; stated retry incidents contradicted by the log and 3 result files were manually edited post-hoc without record; overlapping concurrent arm executions 05:27:59–05:42:31 violate one-process-per-arm)
