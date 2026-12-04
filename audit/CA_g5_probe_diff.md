# CA G5 pluggable-probe diff review

- **Date**: 2026-12-01
- **Role**: CA (Critical Auditor), five-role chain
- **Objects**:
  - `triadic-gdn-inference/scripts/pluggable_probe.py` (new)
  - `triadic-gdn-inference/tests/test_profile_tool.py` (three appended tests)
- **Spec**: `G5_PLUGGABLE_PLAN.md` v2 §2 (paired protocol, pre-registered verdict, env rules), §4.1 (run wrapper), §5 (red lines); Plan Auditor remediation (AB/BA ≥10 pairs, bootstrap CI, 10%/5% thresholds, rel_logits ≤5%, P1/P3 ≤1%, P4 as P1 sub-item, fp_fusion + tf32 env recorded).
- **Commands executed**:
  - `TRITON_DEFAULT_FP_FUSION=0 python -m pytest tests/ -q` → **90 passed in 45.82s**
  - `python -c "import ast; ast.parse(open('scripts/pluggable_probe.py',encoding='utf-8').read())"` → **AST_OK**
  - CPU-only synthetic probe files against `analyze()` / `classify_pluggable_outcome()` (no GPU run; results quoted below).

**Bottom line**: the skeleton is directionally right (seeded AB/BA, fresh child per arm, direct exit capture, bootstrap, guardrails, atomic publish), but the diff is **not audit-grade**. Seven blocking findings: P3 analysis crashes deterministically; the shared baseline namespace defeats pairing for later candidates; no claim/TOCTOU protection; the MARGINAL rule contradicts the pre-registered zero-crossing rule; a single guardrail-failing pair is silently dropped; the P2 fallback is timed as a candidate; and the P2 graph capture is semantically unverified.

---

## Findings

### F1 [FAIL][blocking] `--analyze --method tf32` always crashes on mixed env tuples
- `analyze()` aggregates env with `sorted({(fp_fusion, tf32_precision) ...})` at `scripts/pluggable_probe.py:254-256`.
- Baseline rows store `tf32_precision=None` (`:105-108`, `:171`); tf32 candidate rows store `"high"` (`:106-108`). Sorting `("0", None)` and `("0", "high")` raises `TypeError: '<' not supported between instances of 'str' and 'NoneType'`.
- Reproduced with synthetic pair JSONs: `analyze("tf32", 10, root)` crashes at line 254; compile/graph (both `None`) do not. P3 is first in the plan's execution order (§4), so the first candidate cannot produce an analysis JSON.
- **Fix**: store env as a list of dicts and dedupe by JSON, or sort with `key=lambda e: (str(e[0]), str(e[1]))`; add a `method=tf32` analysis test.

### F2 [FAIL][blocking] Shared baseline namespace defeats paired AB/BA for every candidate after the first
- `run_plan` writes `opt_p_baseline_pair{i}.json` for every method (`:285`, `:292`); `analyze` always reads that same path (`:221`).
- After the first candidate plan (P3), the baseline path exists, so under the default root the P1/P2 plan hits `if dst.exists(): ... skip_exists` (`:293-295`) and runs **candidate-only**. The analysis then pairs P1/P2 candidates with baselines collected in the P3 session. This is not "每候选与基线成对交替采集 ≥10 对（AB/BA 随机序）" (plan §2 line 19). (Separate `--root` directories per method would avoid the collision but are neither documented nor enforced; analysis would then need the matching root.)
- The log's `order` is fictional for skipped arms, yet the analysis note still says "deterministic seeded AB/BA order" (`:267-268`).
- **Fix**: method-specific baseline filenames (e.g. `opt_p_baseline_{method}_pair{i}.json`) or a per-method run-id namespace; refuse to reuse baselines across methods.

### F3 [FAIL][blocking] No O_EXCL claim; child overwrite check is TOCTOU; `skip_exists` is unvalidated
- Child: `if dst.exists(): raise` at `:349-350`, then writes the shared `.json.partial` at `:351-352` and `os.replace` at `:353`. Two concurrent children can both pass the check and race on the same partial/dst.
- `run_plan`: an existing dst is appended as `skip_exists` without `_json_ok` validation (`:293-295`). A stale/corrupt/foreign file is accepted; a failed attempt with output present can be auto-accepted on rerun. An all-skipped plan still writes `aborted=False` (`:321-325`), so a stale run can look like a fresh success.
- No claim file at all, unlike the T4 precedent `t4_paired_blocks.py:153-190` (O_EXCL + PID + stale handling) and its CA B2/B5 fixes.
- Within one `run_plan`, execution is serial, so there is no intra-plan race. **Across invocations, duplicate launches are not prevented**; because baseline filenames are shared across methods, a P3 plan and a P1 plan can collide even when started separately. This is the T4 I-02/I-06 class. Not acceptable for a pre-registered confirmatory run.
- **Fix**: claim file around every arm; validate `_json_ok` + schema/method/pair/seed on skip; reject any pre-existing `.partial`; optionally a plan-level lock.

### F4 [FAIL][blocking] MARGINAL rule contradicts "CI 含 0 → NO_EFFECT"
- Code: `if point_gain >= 0.05 and ci_gain_hi > 0: return "MARGINAL"` (`:200`).
- Plan: "点估 5–10% → MARGINAL；CI 含 0 或点估 <5% → NO_EFFECT" (plan line 21).
- `ci_gain_hi > 0` is true when the CI includes zero (or is entirely positive); it does **not** test "CI excludes zero". In the normal point=5–10% case it does not demote; it **promotes** a zero-crossing estimate to MARGINAL, which is the opposite of the plan's guard. Example `(-0.05, +0.09, point=0.06)` → code MARGINAL, plan NO_EFFECT. `tests/test_profile_tool.py:214-215` pins this deviation with a comment that acknowledges the conflict.
- No upper bound either: `(0.01, 0.25, point=0.15)` → MARGINAL although the plan's MARGINAL band is 5–10%.
- A pathological all-negative CI (`hi <= 0`) with a positive point estimate would demote to NO_EFFECT, but that is a bootstrap-bias corner, not the main defect; the zero-crossing promotion is.
- **Recommendation (code change, not erratum)**: `if GAIN_MARGINAL <= point < GAIN_CONFIRM and ci_gain_lo > 0: MARGINAL`; else NO_EFFECT. Update test 215 to NO_EFFECT and add boundary cases. If the team wants high-point/high-variance to remain MARGINAL, at minimum replace `ci_gain_hi > 0` with `ci_gain_lo > 0`; the zero-crossing rule is the non-negotiable part.

### F5 [FAIL][blocking] A single guardrail-failing pair is silently dropped; verdict is still computed
- `valid = [r for r in rows if not r["guardrail_fail"]]` (`:245`), then bootstrap/verdict run on the survivors (`:249-253`). `n_valid` is reported but does not gate the verdict.
- Synthetic reproduction: 10 pairs; pair 0 has `rel_logits=30%` (limit 1% for compile) and an outlier 3x gain; the other 9 pairs have a 12% gain. Result: `n_valid=9`, `verdict=PLUGGABLE_GAIN_CONFIRMED`, `point=0.12`, `CI=[0.12,0.12]`. A candidate that failed the pre-registered correctness guardrail is confirmed.
- Plan line 22: "超阈即该候选 FAIL 护栏并如实落账". Any failing row must force `GUARDRAIL_FAIL` (or abort), not be excluded.
- **Fix**: `if any(r["guardrail_fail"] for r in rows): verdict="GUARDRAIL_FAIL"` and do not compute a gain verdict; keep all rows in the output.

### F6 [FAIL][blocking] Graph capture-infeasible fallback is timed as the candidate and reported as NO_EFFECT
- On capture exception, the code times the eager 16-step loop (`:143-149`) and sets `graph_status="capture_infeasible: ..."`; the row still has `finite=True`/`state_count=24` and enters `analyze` with no special handling (`:228-244`).
- Synthetic reproduction: all 10 rows `capture_infeasible`, candidate time = baseline time → `verdict=NO_EFFECT`. That is not "如实报告 P2 不可行" (plan §2 line 14, §5 line 46); it falsely implies P2 was measured and had no effect.
- **Fix**: when capture is infeasible, abort the P2 plan or emit `INFEASIBLE`/`P2_INFEASIBLE` and exclude the row from gain analysis; never time the eager fallback as the candidate.

### F7 [FAIL][blocking] Graph capture is not semantically validated; `captured_replay_ok` is false confidence
- The replay loop copies `tokens[:, :1]` every iteration (`:136`), i.e. token 0 repeated 16 times, not `tokens[:, t:t+1]`. Baseline runs 16 different tokens (`:154-156`).
- `final_logits = gpt.decode_step(static_token)` after the replay loop (`:140`) performs a **17th** decode step, while baseline's final logits are after the 16th step. There is also an extra pre-capture `gpt.decode_step(static_token)` at `:129` that advances state before the replay window (baseline has no equivalent). Even if replay were token-correct, the correctness comparison is shifted by two steps plus the token trajectory.
- The bridge's `conv_hist` is rebound to a new Python tensor each step (`src/models/triadic_gdn_decode.py:135-137,171`). Under `torch.cuda.graph`, the captured `cat` reads the capture-time conv tensor; Python does not re-execute the rebind on replay, so the conv history is frozen. The graph does not retain a Python reference to that old tensor after the rebind, so the captured read is at best stale and at worst dangling/reused. `S` is updated **in place** by the fused kernel (`src/kernels/triadic_decode_fused.py:69,93`), so S advances, but the conv path does not. The status is set to `captured_replay_ok` merely because capture did not throw (`:141`).
- Therefore capture may "succeed" while the model is not doing the same recurrence as baseline; the final-logits guardrail is the only (unreliable) check. If those logits happen to pass the 5% limit, the replay timing can produce a fake gain. Plan §2 P2 explicitly requires verifying state-update semantics and reporting P2 infeasible if illegal.
- **Fix**: use static in-place conv-history buffers, copy `tokens[:, t:t+1]` in the replay loop, read the captured output of the last replay (not an extra decode), and compare state/logits against an eager 16-step run; otherwise report `P2_INFEASIBLE`. Any fix must stay within the 2-file whitelist (plan §3); if it requires changing the bridge's state semantics, P2 is infeasible by the plan's own rule.

### F8 [CONDITION][non-blocking] token_hash/seed/prompt are not compared in analyze
- `token_hash` is stored (`:172`) but never read in `analyze` (`:218-244`); `seed`, `method`, `pair`, and `schema_version` are also not validated against the filename. A stale or mismatched pair is accepted silently.
- Normal `run_plan` passes the same `SEED_BASE+i` to both arms (`:298`), and `run_window` calls `torch.manual_seed(seed)` before generating prompt/tokens (`:115-117`), so ordinary pairs should match. But with `skip_exists`/baseline reuse, a code or config change between plans can break the pairing undetected.
- **Fix**: in `analyze`, require `b["token_hash"] == c["token_hash"]`, `b["seed"] == c["seed"]`, matching `method`/`pair`, and the expected schema; record a prompt hash as well. Add to `guardrail_fail` or abort.

### F9 [CONDITION][non-blocking] Env recording is incomplete / schema differs from plan
- `tf32_precision` is `None` for baseline/compile/graph rows (`:105-108`, `:171`), even if the process default is not `"highest"`. Plan §2 line 26/§4.1 line 42 want each run's TF32 value recorded; `None` means "not set by the probe", not the effective value.
- `analyze` reads only `pair0` (`:254-256`) and dedupes; per-pair env drift is invisible. (The tf32 sort crash is F1.)
- Plan §4.1 names `env.triton_default_fp_fusion` and `env.tf32_precision`; the JSON uses top-level `fp_fusion`/`tf32_precision` (`:170-171`). Downstream consumers expecting `env.*` will miss them.
- `TRITON_DEFAULT_FP_FUSION` is asserted in the child (`:63-65`) and forced to 0 for children (`:284`); `torch.set_float32_matmul_precision("high")` is exactly the plan's P3 knob (plan line 15). PASS on the knobs themselves.
- **Fix**: record `torch.get_float32_matmul_precision()` (effective) for every row, validate env per pair, and either nest under `env` or add aliases.

### F10 [CONDITION][non-blocking] Abort/summary/run-id gaps
- `run_plan` aborts on nonzero exit or invalid JSON (`:312-319`), but does not abort on guardrail failure (only evaluated later in `analyze`); plan §4.1 says "exit≠0 或护栏失败即 abort".
- The summary has `aborted` and per-row `stderr_tail`, but no `abort_reason` key (`:321-324`); no reconciliation of dangling START lines; no `run_id`/suffix namespace for retries (plan §4.1 "重试换新 run_id 不覆盖").
- Summary filename uses a second-resolution timestamp (`:320-323`) without an overwrite check; two invocations in the same second can overwrite.
- **Fix**: add `abort_reason`, a per-pair guardrail check, a run-id/suffix, and a summary overwrite guard.

### F11 [CONDITION][non-blocking] Seed base differs from the plan text
- Plan line 19: "seed 预注册 = 202611300 + pair_idx". Code: `SEED_BASE=20261130` (`:50`) and `random.Random(SEED_BASE+i)` (`:290`).
- Bootstrap seed is `20261130` (`:51`, plan line 20), so the plan's extra zero is likely a typo. This is a pre-registration discrepancy, not a runtime bug.
- **Fix**: issue a signed plan erratum to `20261130 + pair_idx`, or change the code to `202611300`; do it before any run. Record the chosen value in the analysis.

### F12 [CONDITION][non-blocking] No enforcement of `pairs >= 10`
- CLI default is 10 (`:338`), but `--pairs 3` is accepted; `analyze` (`:218`) will compute a bootstrap/verdict on 3 pairs. Plan line 19 says ≥10.
- **Fix**: `if pairs < 10: raise SystemExit` in both `run_plan` and `analyze`; also require `n_valid == pairs` after guardrails.

### F13 [PASS] Paired-runner mechanics within one plan
- Per-pair seeded shuffle: `order = list(arms); random.Random(SEED_BASE + i).shuffle(order)` (`:289-290`).
- One child process per arm: `Popen(cmd, ...)` (`:296-301`); child reloads the model (`:104-114`) and does reset+prefill (`:93-95`, `:119-123`).
- Direct exit capture: `proc.communicate(); exit_code = proc.returncode` (`:304-305`); pid in START/END (`:302-308`). PASS.
- These mechanics are nullified for later methods by F2 and for concurrent runs by F3.

### F14 [PASS] Baseline definition and measurement length/steps
- Baseline: `set_mode("fused")` (`:95`), `LENGTH=128` (`:49`), `PROFILE_STEPS=16` (`:48`), prefill then K=16 timed decode (`:119-157`). Matches plan §2 P1 baseline (fused L128, K=16).
- Candidate uses the same `LENGTH`/`PROFILE_STEPS` and the same seed path (`:115-117`). PASS.
- Caveat: prompt hash is not recorded; see F8.

### F15 [PASS] CONFIRMED-branch algebra is faithful
- ratio CI = `[exp(lo_log), exp(hi_log)]`; gain CI = `[1-exp(hi_log), 1-exp(lo_log)]` (`:249-253`). `ci_gain_lo >= 0.10` ⇔ `ratio_hi <= 0.90` ⇔ signed reduction `(ratio-1)` upper bound `<= -0.10`. This is the mathematically faithful reading of plan line 21's "CI 上界 ≤ −10%（加速 ≥10%）"; the plan wording is sign-ambiguous, but the parenthetical resolves it. No code change needed.
- Recommend a plan erratum: "reduction CI (ratio−1) upper bound ≤ −10%, equivalently gain CI lower bound ≥ 10%" to avoid future misreading.
- Note: exact 10% in `analyze` can compute as `0.09999999999999987` and be demoted to MARGINAL due to floating point. Add a 1e-9 tolerance or round gains to 6 decimals before `classify`; add a boundary test. Non-blocking (measure-zero), but should be fixed.

### F16 [PASS] Guardrail thresholds and state checks match the plan
- `REL_LOGITS_LIMIT = {"compile":1.0, "tf32":1.0, "baseline":5.0, "graph":5.0}` (`:55`), matching plan line 22 (P1/P3 ≤1%, all candidates ≤5%).
- `finite` and `state_count == 24` checked (`:228-231`; `state_count` from `get_state_snapshot()` `:159-161`). Config has `n_layer=24` (`checkpoints/original/config.json`). PASS.
- Caveat: if logits are missing, `rel` is `None` and no guardrail is added (`:232-237`); with a valid-looking stale file, that row could pass. Add a presence check (F8).

### F17 [PASS] Environment knobs and assert-only wrapper
- `_assert_env()` raises unless `TRITON_DEFAULT_FP_FUSION == "0"` (`:63-65`); plan §2 env line 25 requires assert-style.
- `run_plan` forces `TRITON_DEFAULT_FP_FUSION=0` in the child env (`:284`), same as the T4 runner (`t4_paired_blocks.py:224-225`); the child still asserts, so measurement runs are explicit.
- `torch.set_float32_matmul_precision("high")` for method `tf32` (`:106-108`) is exactly the plan's P3 knob (plan line 15); `fp_fusion` recorded from env (`:170`). PASS; schema/effective-value caveats in F9.

### F18 [PASS] Red lines / scope
- No frozen artifacts are written by the G5 diff: the script writes only new `opt_p_*` files under `results/end_to_end`; `--run` refuses an existing dst (`:349-350`), `--analyze` refuses an existing analysis (`:367-368`), and publish is tmp+`os.replace` (`:351-353`).
- Note says "NOT a speedup claim" and "A/step reduction only" (`:267-268`). PASS.
- P4 is not implemented; plan §4 says P4 is a P1 attribution sub-item only after P1 CONFIRMED, and §3's whitelist has only compile/graph/tf32/baseline. Acceptable at this stage. PASS.
- No kernel math / state semantics / model weights are modified. PASS (the graph measurement is invalid for other reasons, F7).
- Working-tree note: `git status` shows pre-existing unrelated T4 changes (deleted `.claim`, modified `phase1_profile_rm_r2.log`) outside this diff; the probe does not touch them. Flag for the integrator, not a G5 finding.

### F19 [PASS] Build/test gates
- `TRITON_DEFAULT_FP_FUSION=0 python -m pytest tests/ -q` → **90 passed in 45.82s**.
- `python -c "import ast; ast.parse(...)"` → **AST_OK**.
- The suite passes, but it does not catch F1/F5/F6/F7 because none of the new tests exercise `analyze`, `run_plan`, or graph state semantics.

### F20 [FAIL][non-blocking] New tests pin a non-plan MARGINAL case and miss the analysis paths
- `tests/test_profile_tool.py:206-215`: four assertions; the last one (`(-0.05, 0.09, 0.06) → MARGINAL`) contradicts plan line 21's "CI 含 0 → NO_EFFECT" and locks F4 into the test suite.
- No boundary tests at exactly 10%/5% (F15 FP issue), no test for point >10 with CI crossing 10%, no test that CI containing 0 → NO_EFFECT under the corrected rule.
- No tests for `analyze`: guardrail row-drop (F5), graph infeasible (F6), token-hash mismatch (F8), env extraction (F1). These are pure-CPU and easy to test with tmp pair JSONs; their absence is why F1/F5/F6 passed CI.
- Plan §3 asks for a method-enum test; none is present (CLI `choices` only).
- **Fix**: update test 215 to `NO_EFFECT`; add the above cases; add a tf32 env analysis test (this would have caught F1). This is part of the F4 blocking fix; the remaining coverage gaps are non-blocking follow-ups.

---

## Minimal blocking fix order
1. **F1**: fix env aggregation; add a tf32 analysis test.
2. **F4/F20**: fix the MARGINAL rule and test; issue the confirmed-branch wording erratum.
3. **F2/F3**: method-specific baselines + O_EXCL claim + validated skip; add `--run-id`/suffix.
4. **F5**: any guardrail failure → `GUARDRAIL_FAIL` (no row-drop verdict).
5. **F6/F7**: P2 either implement static-buffer capture with token/state validation, or report `P2_INFEASIBLE` and never time the eager fallback as the candidate.
6. **F8–F12**: token/seed/env checks, `abort_reason`, seed constant, `pairs >= 10`.

---

## Summary (≤30 lines)
- **F1 FAIL blocking**: P3 `--analyze` crashes at `pluggable_probe.py:254` (`None` vs `"high"` sort).
- **F2 FAIL blocking**: shared `opt_p_baseline_pair*.json` + `skip_exists` → only the first candidate is truly paired; P1/P2 reuse P3 baselines.
- **F3 FAIL blocking**: no claim/O_EXCL; child check→publish TOCTOU; `skip_exists` accepts unvalidated files; T4 I-02/I-06 class.
- **F4 FAIL blocking**: `ci_gain_hi > 0` lets MARGINAL when CI contains 0; plan says NO_EFFECT; test 215 pins it; no 10% upper bound.
- **F5 FAIL blocking**: one bad pair is dropped and the verdict is still computed; plan says candidate FAIL on threshold.
- **F6 FAIL blocking**: graph capture-infeasible fallback is timed as the candidate and yields NO_EFFECT, not P2_INFEASIBLE.
- **F7 FAIL blocking**: graph replays token 0 16×, final logits after a 17th step plus an extra pre-capture warmup, `conv_hist` frozen by Python rebind; `captured_replay_ok` unverified.
- **F8 CONDITION**: `token_hash` stored but never compared; seed/method/pair/schema unchecked.
- **F9 CONDITION**: baseline `tf32=None` not the effective default; env only pair0; top-level vs `env.*` schema.
- **F10 CONDITION**: no `abort_reason`, no guardrail-time abort, no run_id/retry, summary overwrite guard.
- **F11 CONDITION**: plan seed `202611300+pair` vs code `20261130+pair`; likely plan typo — erratum before run.
- **F12 CONDITION**: no `pairs >= 10` enforcement.
- **F13 PASS**: seeded AB/BA, one child/arm, direct `returncode` + pid (within one plan).
- **F14 PASS**: baseline fused L128, K=16, same length/steps.
- **F15 PASS**: confirmed-branch algebra correct; clarify plan wording; add FP tolerance at 10%.
- **F16 PASS**: rel_logits 1%/1%/5%/5%, finite, `state_count=24`.
- **F17 PASS**: fp_fusion assert + env, TF32 setter matches plan.
- **F18 PASS**: no frozen artifact writes, refuse overwrite + atomic publish, no speedup claim, P4 deferred acceptable.
- **F19 PASS**: 90 tests pass; AST_OK; suite misses analyze/graph paths.
- **F20 FAIL non-blocking**: tests pin the wrong MARGINAL case; no analyze/boundary/method-enum tests.
- **Overall**: right skeleton, but the paired protocol, P3 analysis, P2 semantics, and guardrail verdict are not yet audit-grade.

CA_VERDICT: FAIL (P3 analyze crash; shared-baseline pairing defeat; no claim/TOCTOU; MARGINAL contradicts CI-contains-0 rule; guardrail row-drop; P2 fallback/capture semantics invalid)
