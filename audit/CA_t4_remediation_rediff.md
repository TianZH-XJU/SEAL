# CA Re-diff — B1–B8 closure verification (T4 remediation, round-3 CA)

- Auditor: CA (Critical Auditor), 2026-12-01. Read-only review + isolated synthetic tests; temp check file created and deleted; no experiment artifact touched.
- Objects (current on disk): `triadic-gdn-inference/scripts/t4_paired_blocks.py` (**413 lines**), `T4_REMEDIATION_PLAN.md` (**113 lines**), `T4_EXECUTION_PLAN.md` (ERRATUM L31), `T4_INCIDENT_LOG.md` (I-01…I-09).
- Method: full re-read; independent synthetic regression of `_reconcile`/`_json_ok`/claim branch/naming/adjudication logic; `ast.parse`; pytest.

## Executed verifications

| Check | Result |
|---|---|
| `python -c "ast.parse(...)"` on the script | **AST OK** |
| `TRITON_DEFAULT_FP_FUSION=0 python -m pytest tests/test_profile_tool.py -q` | **33 passed in 75.27s** |
| Synthetic: dangling attempt-2 START (attempt-1 START/END + attempt-2 START only) | `unmatched=1 start=2 end=2→1 counts_equal=False` — **old masking bug gone** |
| Synthetic: balanced retry (attempt-1 exit=1 + attempt-2 exit=0) | `2/2 counts_equal=True, unmatched=[]` — retries no longer count as imbalance |
| Synthetic: orphan END alone | `orphan=1 counts_equal=False` → would force plan exit=1 |
| Synthetic `_json_ok` | good=True, truncated=False, `finite:false`=False, `state_count:12`=False |
| Synthetic claim branch: unreadable content | pid=None → STALE branch selected, **no auto-delete in any branch** |
| Synthetic claim branch: own live pid | `alive=True` → LIVE branch ("concurrent duplicate blocked") |
| Naming templates (`--suffix r2` / `_r2` / none) | both normalize to identical `_r2` outputs: `opt_t4_L128_block0_fused_r2.json`, `phase1_profile_rm_r2.log`, `run_id t4_L128_block0_fused_r2` |
| Incident-log glob `opt_t4_plan_*_log.json` vs new timestamped name | still matches (True) |
| Adjudication cases (a)/(b) | (a) exit≠0 no output → retry runs → `ran` with `attempts=[1,0]`; (b) exit≠0 + valid output → no retry → `failed_output_present_valid`, abort |

## B-item verdicts

### B1 — recon attempt-keying — **PASS**
- `_reconcile` key = `(parts[2], parts[3], parts[4], _field(parts, 'attempt='))` (L355) with position-independent `_field` prefix scan (L343-347) — matches START (`attempt` at token 6) and END (token 7) without index assumptions. Verified: dangling attempt-2 START reported (`unmatched=1`), cannot be masked by attempt-1's END.
- `orphan_end` detection added (L361); `counts_equal = len==len and not unmatched` (L370) also catches END-without-START by length.
- Exit gate now `aborted or recon["unmatched_start"] or not recon["counts_equal"]` (L315).
- RECONCILE closure procedure documented in the docstring (L362-367: adjudicate dangling pid → I-xx incident row → quarantine orphan output OR verified-stale-claim delete → `--plan` resume via skip_exists) and mirrored in plan A1-B1 bullet (L30). Docstring points at "T4_REMEDIATION_PLAN §A4" while the outline actually lives at A1 L30 — **non-blocking pointer nit (NN-2)**; substance present in both places.

### B2 — skip validation + atomic publish — **PASS**
- Child publishes atomically: writes `opt_t4_….json.partial` then `os.replace(tmp, dst)` (L174-178; `tmp = dst.with_suffix(dst.suffix + '.partial')` L176). Partial bytes can never appear under the final name; a dead child leaves only `.partial`, so `dst.exists()` stays False and retry is genuinely possible.
- Plan skip path validates before accepting: `_json_ok` = JSON parses + `finite is True` + `state_count == 24` (L373-380); invalid → row `skip_exists_INVALID_ABORT` + `aborted=True` (L227-237) → summary written → exit 1. Verified all four validation cases synthetically.
- Post-run adjudication also re-validates (`valid = _json_ok(dst) if exists`, L276) — a nonzero-exit row with present output is never auto-accepted.
- Residue: aborted attempts may leave `*.partial` files (self-healing on rerun — `write_text` truncates, `os.replace` overwrites; ignored by skip/analyze globs) — **non-blocking housekeeping note (NN-1)**.

### B3 — unique plan summary — **PASS**
- Name `opt_t4_plan_{cfg}{suffix}_{UTCstamp}_log.json`, stamp = `%Y%m%dT%H%M%SZ` (L210-212), collision check still up-front (L213-214). A3 extension runs (`--blocks 50`, same suffix) and abort-reruns each get their own summary → A2→A3 flow unblocked; second-resolution collision is theoretically possible only for same-second double-launch (fail-closed refuse) — negligible (NN-4).
- Grep repo: no live code/doc references the old fixed name — only `opt_t4_plan_*_log.json` glob in `T4_INCIDENT_LOG.md:38` (still matches, verified) and the dated audit reports `CA_t4_remediation_review.md` / `EA_t4_remediation_review.md` (immutable historical records; this rediff supersedes the CA one) — **non-blocking (NN-5)**.

### B4 — suffix pinning — **PASS**
- Normalization occurs **before** plan dispatch: `if args.suffix and not args.suffix.startswith("_"): args.suffix = "_" + args.suffix` (L141-143), and applies to single-arm mode too.
- Verified: `--suffix r2` (as written in plan A2 L35/L96 and docstring L15) yields `opt_t4_L128_block0_fused_r2.json`, `phase1_profile_rm_r2.log` (L206-207), run_id `t4_L128_block0_fused_r2` (L103), claim `…_r2.json.claim` (L153) — all match plan A1 L29/A2 acceptance L45 word-for-word. `--suffix _r2` is idempotent; empty suffix preserves the r1 namespace.

### B5 — stale-claim recovery — **PASS (one non-blocking edge, NN-3)**
- Branch trace (L157-166): `FileExistsError` → `_read_claim_pid` (L383-387) → if `holder is not None and _pid_alive(holder)` → "claim held by LIVE pid … concurrent duplicate blocked" (exit≠0, captured in ERTAIL by plan child); otherwise → STALE message with **manual-only** recovery (`Get-Process -Id <pid>` verify → manual delete → I-xx incident row), explicitly "No auto-delete: pid-reuse races must be adjudicated by a human/auditor".
- `_pid_alive` (L390-403): `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)` + `CloseHandle`, no signal delivered; verified live own-pid → True, likely-dead pid → False.
- **Answered edge (unreadable content)**: `_read_claim_pid` returns None → the `holder is not None` test fails → **STALE branch, pid printed as `None`**. Safe against data loss (neither branch auto-deletes; deletion always requires a human following Get-Process verification), but two polish items → **NN-3 (non-blocking, fix before A2 if cheap)**: (i) `_pid_alive` returns `None` on exception meaning "unknown → possibly alive (conservative)" yet the caller's falsy test treats None as dead — contradicts its own docstring; (ii) pid=None message asserts "not alive"/`Get-Process -Id None` when the truth is *unknown* (reachable only in the os.open→os.write microsecond window or on a corrupted claim) — should say "UNKNOWN content — do not delete until no t4_paired_blocks process is running".
- Plan A1 B5 bullet (L25) pins the same procedure textually. Claim conflict countable: acceptance L46 keys on `claim held by LIVE pid` ERTAIL lines, STALE path → I-xx.

### B6 — seed erratum — **PASS**
- `T4_EXECUTION_PLAN.md:31`: append-only `ERRATUM 2026-12-01` (original L28 line untouched), states actual seed = `2026112600 + block` (all smoke + r1 blocks), and r2 pins `--seed-base 2026112600`.
- Matches code: `seed = args.seed_base + block` (L221), default `--seed-base 2026112600` (L136), and round-1 CA evidence that 60/60 r1 files carry `seed = 2026112600+block`. Plan A1-B6 bullet (L31) mirrors it.

### B7 — acceptance wording + retry control flow — **PASS**
- Plan A2 exit-criteria (L44): `attempts[]` semantics, normal = `attempts=[0]`, allowed retry **only** for "输出未写入" transient failure, `[非0,0]` rows must be disclosed per-row, `failed_output_present_*` / `skip_exists_INVALID_ABORT` → plan exit=1 + CA adjudication, "绝不静默通过、绝不自动重跑". Matches code.
- Control flow traced & synthetically confirmed:
  - (a) attempt-1 exit≠0, **no output**: loop top `if attempt > 0 and dst.exists()` (L247) False → attempt-2 runs; success → break; adjudication `ran` with `attempts=[≠0,0]` ✓.
  - (b) attempt-1 exit≠0, **valid output present**: attempt-2 hits the L247 guard → `break` **without spawning** (never collides with refuse-overwrite — atomic publish makes "output present ⇒ completed"); `exit_code` stays attempt-1's nonzero; adjudication → `failed_output_present_valid`, `ok=False` → abort → exit 1 ✓ (L273-293).
  - Invalid-output-present → `failed_output_present_INVALID`, abort; no output after both attempts → `failed`, abort ✓.

### B8 — A10 sampling granularity — **PASS**
- Code: `clock_start = _clock_sample()` once **before** the block loop (L217), `clock_samples = {"start": …, "end": _clock_sample()}` once **after** (L299) = exactly 2 samples per plan invocation, into the summary (L306).
- Plan A10 (L71) pins the same: 2 samples per invocation (start/end), explicitly non-per-arm (overhead rationale), and a >10% start/end SM-clock drift → final-report disclosure rule. Note (NN-6, non-blocking): the >10% drift computation is a manual report obligation — nothing computes it in code; carry it into A5's analysis checklist.

## Re-verified PASS-by-default items (regression check)
- **C2 pid**: START `pid={proc.pid}` (L256-257), END `pid={proc.pid}` (L265-266) — still real, both ends. ✓
- **C3 AB/BA**: `random.Random(seed).shuffle(order)` (L221-223); skip rows now carry `order` (L231); summary carries `seed_base` (L303) — both prior non-blocking asks landed. ✓
- **C6 exit semantics**: every `exit`/`attempts` value = `proc.returncode` post-wait (L259) or explicit null for skips (L234); no fabrication path; `aborted`/recon failures always end in `SystemExit(1)` (L315-316) after the summary is written (L307); summary-collision refuse also exits 1 (L213-214). `aborted=true` + process exit 0 remains impossible. ✓
- Boundaries unchanged: suffix namespace, frozen artifacts, TRITON injection+assert (L215-216/L65-66), §4 permanent edges intact.

## NEW issues introduced by the B-fix edits
| # | Issue | Severity |
|---|---|---|
| NN-1 | `.partial` residue after aborted attempt is neither reported in rows nor in acceptance checklist (self-healing, ignored by globs) | non-blocking |
| NN-2 | `_reconcile` docstring points closure procedure to plan "§A4"; actual outline is plan A1 L30 | non-blocking (pointer) |
| NN-3 | `_pid_alive` None-on-exception contradicts caller's dead/alive test; pid-None STALE message asserts "not alive" for unknown content (no auto-delete, so no data risk) | non-blocking (fix cheap, recommended before A2) |
| NN-4 | second-resolution summary stamp: same-second double-launch refuses (fail-closed) | non-blocking |
| NN-5 | dated audit reports still cite the old fixed summary name (immutable history; this report supersedes) | non-blocking |
| NN-6 | >10% clock-drift disclosure rule not computed in code (manual report step) | non-blocking |
| NN-7 | run_plan docstring L198 still says `subprocess.run().returncode` while code uses Popen (plan A1 L26 already notes the equivalence) | non-blocking (wording) |
| NN-8 | zero-child plan run with absent log → `counts_equal=False` → exit 1 (conservative; unreachable in planned A2/A3 flows) | non-blocking |

**No blocking issues found.** pytest 33/33 passed; AST OK; independent synthetic regressions of B1/B2/B4/B5/B7 logic all passed.

**CA_VERDICT: PASS** (B1–B8 all closed with file:line evidence and independent runtime verification; eight non-blocking nits NN-1…NN-8 logged for cleanup — none gates A2 r2 launch)
