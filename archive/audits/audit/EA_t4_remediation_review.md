# EA Remediation Review — T4_REMEDIATION_PLAN + t4_paired_blocks.py (--plan / O_EXCL / --suffix)

- Auditor role: EA (Evidence Auditor), follow-up pass responding to `audit/T4_L128_EA_review.md`.
- Date: 2026-12-01. Read-only review; no code or artifact modified.
- Evidence read: `T4_REMEDIATION_PLAN.md`, `T4_INCIDENT_LOG.md`, `triadic-gdn-inference/scripts/t4_paired_blocks.py` (256 lines), prior EA report, repo grep for log writers.

---

## Finding 1 — Exit-code capture in `--plan` — **CONDITION**

**What is closed:**
- `subprocess.run(...).returncode` captured at run time (L214-215) and written to END immediately (L217-218) => no backfill path exists for a normal run. Prior FAIL "exit not directly captured" is closed by design.
- Retry is now logged: each attempt gets its own `START ... attempt=N` / `END ... exit=N` pair (L210-219) => the block20 "unlogged retry" failure mode is closed; both attempts appear in the log.
- Structured cross-check: every arm also lands in `opt_t4_plan_<cfg><suffix>_log.json` with `attempts[]` and `exit` (L223-240), independent of the flat log.
- Hard serial + O_EXCL claim + `dst.exists()` refuse-overwrite => the unlogged-concurrent-process failure mode (block20 05:32:13) has no remaining entry vector inside plan mode.

**(a) START without matching END — still possible; reconciliation NOT specified:**
- If the parent is killed mid-child (SIGKILL / machine crash), END is never written: there is no `try/finally` around the `subprocess.run` block (L210-219), and even a `finally` cannot run after SIGKILL. The log then carries a dangling START — exactly prior FAIL lines 136/145, reproducible.
- Detectability: YES, but only indirectly — (i) a dangling START is grep-detectable, (ii) the plan summary file is written only at plan end (L240), so a hard-killed plan leaves no summary, a detectable absence. No in-log marker (e.g. `PLAN_ABORT` / `RECONCILE` / `NOTE`) is ever written for a killed run.
- The plan specifies only the acceptance check "START/END counts equal" (A2) — no reconciliation *procedure*: no rule for how an unmatched START is closed (RECONCILE line? disclosure?), no scoping of the count to a plan run, no requirement that the plan summary must exist before analysis.
- Consequence: one crash permanently imbalances the file; the acceptance criterion as written becomes unsatisfiable (see Finding 4).

**(b) literal `pid=?` in START lines (L213) — BLOCKING:**
- Current code writes `pid=?` in START and NO pid in END at all. Plan A4 promises the fix ("parent writes child pid; switch subprocess.run -> Popen to get proc.pid; listed as CA diff must-review item") but **the code does not implement it yet**.
- Live child PIDs were one of the strongest anti-backfill evidences in r1 (prior report 2f). Shipping r2 with `pid=?` and pid-less ENDs would discard that evidence class.

**Required fixes:**
- **BLOCKING (before A2):** switch to `subprocess.Popen` (or `run` + pid plumbing) so START and END both carry the real child pid; CA diff must verify this line-level change landed.
- **BLOCKING (before A2):** specify a reconciliation step — after every plan run (and before analysis), pair START/END per `attempt=`; any unmatched START gets an appended `RECONCILE ...`/`NOTE` line + disclosure, and the plan summary file's existence/completeness is a hard precondition for analysis.
- Non-blocking: write an `PLAN_BEGIN/PLAN_END pid=<orchestrator> config/suffix/seed-base/commit` header to the log at plan start for scoping.

## Finding 2 — A4 incident log (`T4_INCIDENT_LOG.md`) — **CONDITION**

The file already exists with entries I-01..I-08. Coverage vs my prior report's mandated list:

| Required item (prior report) | Present? |
|---|---|
| block0-2 delete + rerun with git recovery path | YES — I-01 (commit `ad714b8` recovery path stated) |
| block20 unlogged process (artifact 05:32:13, no START) | YES — I-03 |
| block24 exit order inverted (exit=0 before exit=1) | YES — I-04 |
| 2 dangling STARTs at log lines 136/145 (89 vs 87) | YES — I-05 |
| 3-file brace strip with "no pre-edit image exists" disclosure | YES — I-06 (explicitly: pre-edit mirror gone, "only 1 `}` removed" not independently verifiable) |
| concurrency window 05:19-05:42, 17 same-arm + 18 cross-arm, duplicate END L235/236 | YES — I-02 (bonus: beyond the mandated 5) |

**Missing vs my report:**
1. **Full `exit=1` census**: 6 exit=1 lines total, incident narratives cover only 5 — `:167` (block20 fused, second attempt, exit=1) is not enumerated anywhere (Finding 3b).
2. **Single-source-of-evidence disclosure (Finding 2a)**: blocks 3-29 have **no raw stdout/stderr logs**; `phase1_profile_rm.log` is the sole START/END/exit source (single point of failure). Not stated in the incident log.
3. (Minor) Finding 4 condition is only in the "未违反项" tail (line 62), not as a formal disclosure entry — acceptable as-is.

**Required fixes:**
- **Non-blocking (required before EA re-audit):** add the `:167` line to the exit=1 census and add the Finding 2a single-source/no-raw-logs disclosure paragraph.

## Finding 3 — Claim-file evidence trail — **FAIL**

- Claim contents = pid only (`os.write(fd, str(os.getpid()))`, L155), removed in `finally` (L165). During a run it is auditable; after clean exit it leaves **no** trail.
- On conflict (L153-154) the child raises `SystemExit("claim exists ...")` to stderr. In plan mode `capture_output=True` (L214) **captures stdout/stderr and then discards them** — `proc.stdout`/`proc.stderr` are never logged or saved anywhere. The plan summary row records only `attempts=[1]`, `exit=1`, `action=failed` — **the reason (claim conflict vs TRITON assert vs refuse-overwrite vs crash) is indistinguishable**.
- A claim-conflict event is therefore logged **nowhere**. The A2 acceptance criterion "zero claim conflicts" is currently unverifiable from evidence — you can only infer it from absence of failures with unknown causes.
- Stale claim after child SIGKILL persists on disk (blocks retry with an opaque exit=1) — also unlogged.

**Required fixes:**
- **BLOCKING (before A2):** on any nonzero child exit, append the child's stderr tail (last ~20 lines) to the run log with the END line or a following `DETAIL` line, and record a `reason` field in the plan summary row. Yes — **claim conflicts (and refuse-overwrite / assert failures) must be appended to the run log**; the leftover `.claim` file (pid inside) must be detected and logged before any manual cleanup.

## Finding 4 — Log integrity / interleaving — **FAIL**

- Default `--log` is `phase1_profile_rm.log` (L137) — the same file as r1 and the only file carrying r1 START/END. Other planned writers reuse it too (`OPT3_LAUNCH_GAP_PLAN.md` L37, `OPT4_GEMV_MICROBENCH_PLAN.md` L38).
- Interleaving risk: (i) plan §3 step 1 says the L512 background matrix (48/60) finishes before A2, but the r1 launcher historically appended to this file and r1 lines are already interleaved/duplicated (L235/236) — any residual or future writer races with plan-mode appends; (ii) `_log` opens/appends per line without interprocess locking (L249-252), so two appenders can interleave.
- Fatal for acceptance: A2 requires "START/END counts equal" — in the shared file legacy r1 already sits at 89 vs 87, so a raw whole-file count **can never be equal**, and r2 counts cannot be cleanly scoped.

**Required fixes:**
- **BLOCKING (before A2):** r2 must use a **separate append-only log file**, e.g. `results/end_to_end/phase1_profile_rm_r2.log`, passed via `--log` (recommend making it the plan-mode default), opened append-only with a plan header line; acceptance START/END counts scoped to that file only. The original `phase1_profile_rm.log` stays byte-preserved as r1 evidence.

## Finding 5 — r2 outputs / suffix namespace — **PASS**

Verified in code:
- Filename: `opt_t4_{cfg}_block{i}_{arm}{suffix}.json` — both single-arm mode (L148) and plan mode (L198-199) include the suffix; claim path derives from it via `with_suffix(".json.claim")` (L149) => also namespaced.
- run_id: `t4_{cfg}_block{block}_{arm}{suffix}` (L103) carries the suffix; passed through `--suffix` to children in plan mode (L207).
- Plan summary: `opt_t4_plan_{cfg}{suffix}_log.json` (L236-237) => r2 yields `opt_t4_plan_L128r2_log.json`, distinct from `opt_t4_plan_L128_log.json`; refuse-overwrite guard present (L238-239).
- Guards: `dst.exists()` refuse-overwrite (L158-159) and plan `skip_exists` (L200-203) are both suffix-aware; original 60 r1 files cannot be touched by a `--suffix r2` run.
- Non-blocking notes: (a) suffix value is unvalidated (path separators possible — user-controlled, cosmetic); (b) summary existence should be checked *before* running blocks, not after (L238 raises only post-hoc); (c) summary name glues suffix to config without separator (`L128r2`) — collision-free but worth a `_r2` style separator.

---

## Verdict summary

| # | Item | Verdict |
|---|---|---|
| 1 | Exit-code direct capture in plan mode | **CONDITION** — design closes backfill/retry gaps; parent-kill dangling START has no reconciliation step; `pid=?`/END-no-pid promised in A4 but unimplemented |
| 2 | A4 incident log completeness | **CONDITION** — all 5 mandated items present (+concurrency); missing `:167` exit=1 census and Finding 2a single-source disclosure |
| 3 | Claim-file auditable trail | **FAIL** — claim-conflict / child stderr discarded, zero logged evidence; "zero claim conflicts" unverifiable |
| 4 | Log integrity for r2 | **FAIL** — shares `phase1_profile_rm.log` with r1/future writers; acceptance count equality unsatisfiable on shared file |
| 5 | r2 suffix namespace (files, run_ids, plan summary) | **PASS** |

Blocking fixes (all before A2 r2 execution): Popen pid capture in START+END; separate `phase1_profile_rm_r2.log` with scoped acceptance counts; log child stderr tail / claim-conflict reason to run log and plan summary; documented START/END reconciliation procedure gated on plan-summary existence. Non-blocking: incident-log additions (`:167` census, single-source disclosure), plan header line, suffix validation, up-front summary existence check.

EA_VERDICT: FAIL (claim-conflict events leave no auditable trail in any log; r2 shares phase1_profile_rm.log with r1/future writers making the START/END count acceptance unsatisfiable; pid=? and pid-less END promised by A4 are not yet implemented, and no reconciliation step exists for parent-kill dangling STARTs)
