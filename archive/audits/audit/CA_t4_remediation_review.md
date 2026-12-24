# CA Remediation Review — T4_REMEDIATION_PLAN.md + t4_paired_blocks.py (round-2 CA, plan + code diff, pre-execution)

- Auditor: CA (Critical Auditor, five-role chain), 2026-12-01. Read-only review; no artifact modified; pytest left running in the other session (static test analysis only).
- Objects reviewed:
  - `D:\experiment-tzh\T4_REMEDIATION_PLAN.md` (92 lines — current)
  - `D:\experiment-tzh\triadic-gdn-inference\scripts\t4_paired_blocks.py` (315 lines — current)
  - Cross-checks: `T4_INCIDENT_LOG.md` (72 lines, I-01…I-09), `audit/T4_L128_{CA,RM,EA,DA}_review.md` (round-1 FAILs), `audit/{EA,RM,DA}_t4_remediation_review.md` (round-2 sibling verdicts), `logs/48h/frozen_before_opt4_full22.txt`, `tests/` (grep), live disk state (claims/r2 namespace).
- **Concurrency caveat**: during this review the code changed 256 → 296 → 315 lines and the plan/incident log were amended in place (EA/RM/DA fixes landing in real time). Verdicts below apply to the 315-line code / 92-line plan as read at review end. If any further edit lands, B1–B8 closure must be re-diffed.

---

## PART 1 — PLAN REVIEW (R1–R6 + boundary compliance)

### P1. R1 (TOCTOU concurrent twins) — **CONDITION**
- A1 O_EXCL `<output>.json.claim` (plan L24; code L149-167): claim taken *before* the `dst.exists()` check → same-arm twins cannot both pass; claim namespace is suffix-aware (also for plan children via `--suffix`, code L211-214). Serial plan loop (L200-251) removes cross-arm/block concurrency *within* plan mode. Root cause addressed.
- **Gap (blocking B5)**: a hard-killed child (OOM/SIGKILL/GPU fault) leaks the claim (`finally` never runs). Recovery (read pid → liveness check → delete + incident entry) is documented **nowhere** — not in plan, incident log, or code (code only says "another process is running or crashed", L154). Not a data-integrity hole (fail-closed: plan aborts), but operationally unrecoverable-by-procedure. **This is live right now**: `opt_t4_L512_block29_two_pass.json.claim` exists on disk (pid 51696, alive, json not yet written — in-flight L512 matrix), so claims are already in production use by the r1 matrix and the recovery procedure is needed for it too.
- Scope note (acceptable): claim only guards *same arm*; cross-arm protection = serial plan + A2 GPU-exclusivity precondition (§3 step 3). State this explicitly in A2 preconditions.

### P2. R2 (AB/BA order) — **PASS**
- Code implements the pre-registered function: `order = ["fused","two_pass"]; random.Random(seed_base+block).shuffle(order)` (L202-203) — verified deterministic and repeatable for the same seed (independent exec check). Order is a pure function of (seed_base, block); recorded in every START line (`order=[...]`, L225) and as `order.index(arm)` in every executed summary row (L243). Changing it post-hoc requires changing `--seed-base`, which is recorded in every child JSON's `seed` (L104) → detectable against pre-registration.
- A4b (append-only erratum lines in `reviews/ca_t4_diff.md:19` / `ea_t4_signoff.md:10`) + I-07 correction + A9 L512-bias pre-declaration close CA 复签前置 #2 and DA 收口 (ii). Neither review file is in the frozen-22 list (verified) → append-only edit is allowed.

### P3. R3 (`--plan` orchestrator) — **PASS** (implementation exists; execution defects in Part 2)
- `--plan/--blocks/--seed-base/--log` (L129-138), strictly serial, in-repo driver, plan summary JSON with structured rows, ERRTAIL, reconciliation, clock samples. The "unversioned external launcher" root cause is closed *provided* A2 is launched exactly as `--plan …` and no external launcher is used.

### P4. R4 (n=30 early INCONCLUSIVE) — **PASS**
- A3 (L41-45): expansion trigger = CI crosses 1.2 (matches `T4_EXECUTION_PLAN.md:19`), cap 50 = stop, precision condition now defined pre-r2 (RM#2), per-config scope with L512 independently judged (L44), honest terminal INCONCLUSIVE with all four power figures (n≈58/117/377 + GATE_12X_SUPPORTED unreachable at point estimate 1.14).
- Boundary check: A3's INCONCLUSIVE is a *T4-set* outcome; A6 (L65-67) explicitly keeps system FAIL/NO-GO and "1.14 must not replace the 1.03× anchor" — no conflict with the frozen verdict.
- Minor ambiguity (non-blocking, but pre-registration text): L44 "L128 必须扩至 50" can be read as unconditional expansion, while L42 makes it CI-triggered. Pin the reading (trigger-gated) in one word.

### P5. R5 (manual brace fix + batch-1 delete/rerun) — **PASS**
- CA's ruling carried forward verbatim (plan L17; I-06 with the "pre-edit mirror gone / not independently verifiable" disclosure). I-01 now includes RM's amendments (04:23–04:34 successful batch-1, 390,098 vs 168,201 µs/step, concrete `git show ad714b8:<path>` recovery command). Original 60 `opt_t4_L128_*.json` protected by suffix namespace + refuse-overwrite + skip_exists (all three suffix-aware).

### P6. R6 (exit-code / pid / incident) — **PASS** on plan level
- Code now writes **real child pid** in both START (L225) and END (L234) via `Popen` — CA 复签前置 #1 ("END 行带 PID") and EA round-2 blocking item are implemented; docstring L12 is now true.
- Incident log complete I-01…I-09 (incl. EA's `:167` exit=1 census and single-source disclosure). Plan L31 mandates ERRTAIL + reconciliation + per-suffix log.
- Residual: reconciliation implementation has a keying bug (C7, blocking) and no RECONCILE-line closure procedure (EA's blocking wording) — code-side, see Part 2.

### P7. Boundary violations — **PASS (none found)**
| Boundary | Check | Verdict |
|---|---|---|
| Frozen 22 + Gate A + E13/E14 read-only | diff touches only `t4_paired_blocks.py` (+ authorized tests/plan docs); frozen list re-read — reviews/ not in it; A4b targets non-frozen sign-off docs, append-only | PASS |
| No overwrite of original 60 | `--suffix` on dst (L148/L206), refuse-overwrite (L158), skip_exists, plan summary namespaced; `glob opt_t4_*_r2*` = empty (pre-execution) | PASS |
| Unique run IDs (suffix r2) | run_id `t4_{cfg}_block{i}_{arm}{suffix}` (L103) | PASS (naming caveat B4) |
| Exit captured directly, no backfill | `proc.returncode` at wait time only; summary `exit` ∈ {OS code, null-for-skip}; no backfill path (C6) | PASS |
| `TRITON_DEFAULT_FP_FUSION=0` | plan-mode env injection (L195-196) + child hard assert (L65-66) + JSON field (L106) | PASS |
| 1.809×/1.03× together, FAIL/NO-GO, Stage7 BLOCKED_BY_ENV, Stage8 CLOSED_NO_GO, E2/E8 frozen, quality non-inferiority unproven, full-text reads=10 | §4 (L93) lists all; A6 pre-writes the ledger entry binding them before r2; A7 requires git commit of plan+incident+audit before r2 launch (anti-redeclaration guard) | PASS |
| Five-role chain, r1+r2 unconditional co-reporting (A2 L33, A7 L72) | present | PASS |

### P8. Completeness vs CA 复签前置 (round-1) — **FAIL (one mandated item missing)**
- ✅ #1 serial rerun (full 30, not just 20–29), in-repo driver, pid, paired START/END.
- ✅ #2 AB/BA implemented + source-file erratum action (A4b).
- ✅ #3 ①②③ → I-06/I-01/I-03 (I-01 amended per RM#5).
- ❌ **#3 ④ seed-formula erratum**: `T4_EXECUTION_PLAN.md:28` still says `seed=20261126+i` while code uses `2026112600+i`; neither plan A-series nor incident log records this correction (repo grep: no I-10, no A-item). Mandated by my round-1 report L116. → **B6**.
- ✅ #4 analysis after closure (A2/A5).

### Round-2 sibling findings reflected in the current plan?
RM: r2-only confirmatory/one-shot QC (L33-35) ✓; precision condition (L43) ✓; A5 asserts + n_blocks_missing + full-set verdict + power four (L53-59) ✓; per-arm dispersion acceptance (L37-38) ✓; A10 clocks (L61-63) ✓ (now in code too); I-01 amended ✓. DA: A6/A7/A8/A9 all present ✓. EA: pid/separate-log/ERRTAIL/recon all in plan L31 ✓. **Plan overall: PASS_WITH_CONDITIONS** (B4–B8 text fixes; no boundary violation; all six root causes addressed).

---

## PART 2 — CODE DIFF REVIEW (adversarial)

### C1. Claim-file lifecycle — **CONDITION**
- Release: `finally` (L163-167) covers SystemExit (refuse-overwrite), RuntimeError (TRITON assert), any exception and KeyboardInterrupt. Only hard kill / power loss leaks the claim; window between `os.open` and `try` (L155-156) is negligible.
- Stale claim = **recoverable but undocumented** (not FAIL-by-design; the mechanism is fail-closed — child exits 1, ERRTAIL now records "claim exists …" L154 + L235-237, so the event is auditable, closing EA#3). But: no documented recovery procedure anywhere, no `--break-claim`-style gated tool, and A2 acceptance "零 claim 冲突（ERRTAIL 无 claim 行）" would count a legitimate stale-crash-clear as a conflict without a rule. → **B5** (blocking doc, especially since the in-flight L512 matrix already produces claims).

### C2. `--plan` pid capture — **PASS**
- Real `proc.pid` in START (L224-225) and END (L233-234). No `pid=?` anywhere in current code. Acceptable as-is; the earlier EA blocking item is closed.
- Nit (non-blocking): START is logged *after* Popen spawns — child may run a few ms before its START stamp; ordering is still unambiguous and pid-bearing.

### C3. AB/BA determinism + skip_exists interaction — **PASS (CONDITION on bookkeeping)**
- Deterministic function of (seed_base, block); recomputed identically on resume (L202-203), so execution order on resume is a subsequence of the pre-registered order — correct.
- Conditions (non-blocking): (i) skip_exists rows (L208-209) omit `order` and `attempts` — add `order` (computable) for a symmetric ledger; (ii) plan summary does not record `seed_base`/command — seeds are recoverable from child JSONs, but put `seed_base` in the summary; (iii) `--seed-base` is CLI-overridable — harmless because it changes recorded seeds (detectable), but do not deviate from 2026112600.

### C4. Retry logic vs partial output — **FAIL (blocking)**
Exact control flow (current code):
1. Attempt 1 child: claim OK → dst absent → run OK → `dst.write_text(...)` (L162, **non-atomic**) partially writes then raises (disk-full/kill) → `finally` frees claim (soft case) or claim leaks (hard-kill case) → child exit ≠ 0 → END logged `exit≠0` (L233-234), `attempts=[≠0]`.
2. Attempt 2 (soft case): child acquires claim → **`dst.exists()` is now True** → `SystemExit("refusing to overwrite")` (L158-159) → exit 1 → `attempts=[≠0,1]`, `ok=False` → `aborted=True` → summary written → `SystemExit(1)`. (Hard-kill case: attempt 2 dies at L153-154 claim conflict instead — also aborted, also ERRTAIL-logged.)
- So: **yes, attempt 2 hits "refusing to overwrite" whenever attempt 1 wrote any bytes**; the "one transient retry" can only ever recover *pre-write* failures (env/assert/model-load/OOM). Plan A1's "瞬态失败重试 1 次" misrepresents the reachable retry window (doc-level part of B7).
- The plan correctly fails closed *for this run*, **but the partial/corrupt dst remains on disk**, and: if the plan is later re-run (requires archiving the existing summary — see C5), `skip_exists` (L207-210) accepts the partial file with **`exit: None` and no `json.load` validation** → corrupt JSON silently enters the r2 set. This is precisely the I-06 (3-brace) failure class that started the remediation. A2's acceptance would only catch it post-hoc, after a full-set QC failure → forces the pre-registered r3 path (60 processes).
- → **B2**: validate (`json.load` + schema/seed/token fields) before `skip_exists`; ideally write to `<dst>.tmp` + `os.replace` (atomic) which also makes the retry window real.

### C5. Plan summary lifecycle — **FAIL (blocking)**
- Exit semantics of the summary itself are sound (C6), but the summary is **single-shot per (config, suffix)**: the up-front refuse (L192-194, correctly placed before GPU work — EA non-blocking item closed) means:
  1. **A2→A3 flow as written in the plan is impossible**: A2 (`--plan --blocks 30 --suffix …`) writes `opt_t4_plan_<cfg><suffix>_log.json`; A3 (`--plan --blocks 50`, same suffix — plan L42) then aborts *before any work*. Blocks 30–49 can never be run through `--plan` under the same dataset namespace without removing/renaming a produced artifact — an action neither plan nor incident log authorizes.
  2. **Abort-rerun is impossible**: A1 mandates "persistent failure → plan exit=1"; the operator's mandated rerun after fixing the cause is refused for the same reason, and the rerun's rows (START/END + runs) would be executed but unledgered if the check were post-hoc — now it is pre-hoc, so instead zero work happens and the dataset is stranded.
- → **B3**: make the summary name invocation-unique (timestamp/attempt/`blocks_planned`) *or* pre-register an archive-and-rename procedure (with incident entry) in the plan before A2.

### C6. Exit semantics — **PASS**
- Every summary/log `exit` is `proc.returncode` captured after `communicate()` (L226-227) at run time, or explicit `null` for skip rows — **no path records an exit code that did not come from a real OS wait; no fabricated 0 exists**.
- `aborted=True` ⇒ summary written (L262) ⇒ `SystemExit(1)` (L268-269), which propagates through `main()` L141-143 uncaught → process exit code 1. `SystemExit(str)` on summary collision and all exceptions are also nonzero. **`aborted` true with a normal (0) return is impossible.** A plan killed before the summary write leaves the detectable absence of `opt_t4_plan_*.json` (and recon runs on the next invocation).

### C7. Reconciliation (EA-mandated gate) — **FAIL (blocking)**
- `_reconcile` (L288-305) keys on `(config, block, arm)` **only — not attempt** (L298). Trace: attempt1 START+END logged, attempt2 START logged, parent killed before attempt2 END → `starts[key]` is *overwritten* by attempt2's START while `ends[key]` holds attempt1's END → key matches → `unmatched_start=[]`, counts 1/1 → **recon reports balanced while the raw file has 3 START vs 2 END** — i.e., the function misses exactly the parent-kill scenario it was mandated to catch. Same flaw makes `start`/`end` counts dict sizes, not line counts: any retried arm reports 1/1 despite 2/2 raw lines, so A2's acceptance wording ("START/END 配平") and recon disagree whenever retries occur.
- Attempt token position also differs: `attempt=N` is `parts[6]` in START lines but `parts[7]` in END lines (END has `exit=N` first) — a naive fix must parse per line type.
- Additionally, EA's blocking wording required an appended `RECONCILE/NOTE` closure line for unmatched STARTs + a documented closure procedure; the code only *reports* them and gates exit 1 (L268) — no closure procedure exists in plan/incident log. Note a consequence: a dangling START from a parent-killed run makes every future successful rerun of that log exit 1 forever until manually adjudicated.
- → **B1**: key by attempt (line-type-aware), count raw lines, and document the RECONCILE-line closure procedure.

### C8. Log separation / suffix naming — **CONDITION (blocking alignment)**
- Per-suffix log rewrite works (L189-191) *only* when `--log` is left at default — fine for the planned invocation, but state it as a precondition.
- **Naming mismatch**: plan A2 command says `--suffix r2` (L29), which produces `phase1_profile_rmr2.log`, `opt_t4_L128_block0_fusedr2.json`, run_id `…_fusedr2` — while plan A1/A2/acceptance name `opt_t4_<cfg>_block<i>_<arm>_r2.json` (L26) and **`phase1_profile_rm_r2.log` literally** (L31/L37/L64). Everything matches only if invoked as **`--suffix _r2`**. As written, the acceptance check greps a file that will not exist. → **B4**: pin `--suffix _r2` in plan A2/A3 (+ docstring/help), or normalize (auto-prefix `_`) in code. Namespace uniqueness (no-overwrite) holds either way — this is an evidence-naming defect, not a data-safety one.

### C9. Regression to the single-arm path (original matrix) — **PASS (CONDITION)**
- `tests/` grep: **no test imports `t4_paired_blocks`** (test_profile_tool.py and siblings cover other modules) → no test regression surface; pytest not re-run by me (running elsewhere). Static check of the single-arm path: args → claim → refuse → run → write → finally → print all preserved; the original launcher's flags are unchanged.
- Only behavioral delta: missing-arg errors now exit 1 (manual `SystemExit`, L145-146) instead of argparse exit 2 — cosmetic; nothing in the log analysis keys on exit 2.
- Operational caution: the modified script is **live for the in-flight L512 matrix** (verified: claim pid 51696 alive right now) — stale-claim recovery (B5) is needed for r1 L512 as well, and mid-flight script edits mean L512's remaining children run the new code; disclose this mixed-version fact for the L512 audit.

### C10. Misc / concurrent additions — **CONDITION**
- A10 clock sampling now in code (`_clock_sample`, plan-start + plan-end into summary, L197/L254-255/L272-285, record-or-disclose fallback ✓ matches plan A10's summary field). **Ambiguity (B8)**: plan A10 text ("每个 plan run 的 START/END 前后各采一次") admits a per-arm reading; 2 samples over a ~1h matrix cannot detect the mid-run clock-regime shifts that RM#6 exists to investigate (cf. batch-1 390k→168k regime change). Pin granularity pre-r2; per-arm sampling is cheap (`_clock_sample()` inside the loop).
- Stale docstrings: run_plan docstring L182 and plan A1 L25 still say `subprocess.run().returncode` while code uses `Popen` (semantics identical — OS wait); cosmetic.
- Line L191 comment glued to code line (formatting only).

---

## REQUIRED FIXES

### BLOCKING (before A2 r2 launch; all cheap except B2/B3 which are ~10 lines)
1. **B1 — `_reconcile` attempt-keying**: include attempt (START `parts[6]`, END `parts[7]` — type-aware) in the key; count raw line pairs; document + implement the `RECONCILE` closure line/procedure for unmatched STARTs. (Without this the EA-mandated gate misses its target scenario and A2 acceptance disagrees with recon whenever a retry occurs.)
2. **B2 — output validation & atomicity**: `json.load` + schema check in `skip_exists` before skipping (refuse + incident on invalid); write dst via tmp + `os.replace` so partial files cannot exist and the retry window becomes real. Add a documented cleanup procedure for leftover partial dsts.
3. **B3 — plan summary lifecycle**: invocation-unique summary name (timestamp/attempt/blocks) or a pre-registered archive-and-rename procedure; must explicitly unblock both A2-abort rerun and the A2→A3 (`--blocks 50`) flow.
4. **B4 — suffix pinning**: change plan A2/A3 command to `--suffix _r2` (and docstring L15), or normalize suffix in code, so `phase1_profile_rm_r2.log` / `opt_t4_…_r2.json` / run_id `…_r2` actually match the acceptance criteria (plan L37) and A1 text (L26).
5. **B5 — stale-claim recovery procedure**: document in plan + incident log (read pid → check liveness → delete only if dead → incident entry → distinguish from twin conflict in acceptance); applies immediately to the in-flight L512 matrix (live claim observed: `opt_t4_L512_block29_two_pass.json.claim`).
6. **B6 — seed-formula erratum** (CA 复签前置 #3④): add incident-log entry (I-10) + A4 bullet correcting `T4_EXECUTION_PLAN.md:28` `20261126+i` → `2026112600+i` (append-only pointer, do not rewrite the pre-registration).
7. **B7 — A2 acceptance clarity**: "START/END 配平且全 exit=0" must be reworded to "final attempt exit=0 per arm; any non-zero END = documented retry (ERRTAIL reason) that must be disclosed" — otherwise a perfectly good retried run fails literal acceptance; also state that the retry only covers pre-write failures (C4) or land B2 to widen it.
8. **B8 — A10 sampling granularity**: pin start/end-only vs per-arm in plan text before r2 (recommend per-arm; otherwise pre-declare the 2-sample limitation disclosure).

### NON-BLOCKING
- N1: record `order` in skip_exists rows; add `seed_base` (and command) to plan summary.
- N2: `PLAN_BEGIN/PLAN_END` header line with orchestrator pid/config/suffix/seed-base/commit (EA non-blocking).
- N3: validate `--suffix` (reject path separators).
- N4: log child stdout tail too (currently stderr only); print last tail on abort for the operator.
- N5: START logged immediately after Popen (ms skew) — acceptable; optionally pre-write attempt marker.
- N6: refresh stale `subprocess.run().returncode` wording (plan L25, docstring L182) → `Popen().returncode`.
- N7: plan L44 "L128 必须扩至 50" — pin trigger-gated vs unconditional reading.
- N8: argparse missing-arg exit 2→1 — note in L512 audit if relevant.
- N9: 2-sample clock coverage limitation (if B8 resolves to start/end-only) must appear in final-report limitations.
- N10: mix of uncommitted workstreams in tree (G3/quality files alongside T4) — commit boundaries per A7 should keep T4's declaration set identifiable.

### Summary table
| # | Item | Verdict |
|---|---|---|
| P1 | R1 TOCTOU / claim | CONDITION (mechanism ✓; recovery undocumented — B5) |
| P2 | R2 AB/BA | PASS |
| P3 | R3 `--plan` orchestrator | PASS |
| P4 | R4 expansion to 50 | PASS |
| P5 | R5 disclosure (braces/batch-1) | PASS |
| P6 | R6 exit/pid/incident | PASS (plan; recon bug → C7) |
| P7 | Boundary compliance (frozen/60/run_id/exit/TRITON/permanent edges) | PASS — no violations |
| P8 | CA 复签前置 completeness | FAIL — seed erratum missing (B6) |
| C1 | Claim lifecycle | CONDITION |
| C2 | pid in START/END | PASS |
| C3 | AB/BA determinism / skip interaction | PASS (bookkeeping conditions) |
| C4 | Retry vs partial output / skip_exists | FAIL |
| C5 | Summary lifecycle (A2→A3, abort-rerun) | FAIL |
| C6 | Exit semantics / no backfill | PASS |
| C7 | Reconciliation correctness | FAIL |
| C8 | Log separation / suffix naming | CONDITION |
| C9 | Single-arm regression / tests | PASS (CONDITION) |
| C10 | Clock sampling (A10) / docstrings | CONDITION |

**CA_VERDICT: FAIL** (blocking B1 recon attempt-keying bug masks the parent-kill scenario it was mandated to catch; B2 skip_exists accepts unvalidated partial/corrupt output — recurrence vector for the I-06 corrupt-JSON class; B3 single-shot plan summary breaks the plan's own A2→A3 and abort-rerun flows; B4 suffix naming makes A2's stated acceptance file nonexistent; plus B5 stale-claim recovery undocumented under a live claim, B6 missing seed-formula erratum (CA 复签前置 #3④), B7/B8 acceptance/granularity ambiguity. No frozen-artifact or permanent-boundary violation was found and all six root causes are substantively addressed — fix B1–B8 (all cheap, zero GPU) and CA will re-diff and can flip to PASS.)
