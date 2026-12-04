# RM Review — T4_REMEDIATION_PLAN (statistical/measurement design)

Date: 2026-12-01 · Auditor: RM subagent (5-role chain, round 2)
Reviewed: `T4_REMEDIATION_PLAN.md` (2026-12-01) against prior findings in
`audit/T4_L128_RM_review.md`, against pre-registration in `T4_EXECUTION_PLAN.md`
(+ `T4_PAIRED_TPOT_PROTOCOL_DRAFT.md`, `NEXT_PHASE_EXECUTION_TREE.md:239`),
analysis code `triadic-gdn-inference/scripts/analyze_t4.py`, and disclosure
doc `T4_INCIDENT_LOG.md`.

---

## Finding 1 — A2 full-matrix r2 re-run (not just blocks 20–29) · CONDITION

**Statistically defensible: yes.** Re-running all 30 L128 pairs as one
internally consistent r2 set is *better* than either keeping r1 or mixing r1+r2:
(a) r1 has a fixed fused-first order for all 30 blocks while r2 implements
seeded AB/BA — pooling would confound arm with protocol version; (b) r1 blocks
14/16/20–29 have provenance defects, so any per-block pooling invites a
per-block inclusion decision = cherry-picking surface; (c) whole-set re-run
gives one protocol, one execution window, one provenance chain — the plan's
stated rationale (line 30: "整段重跑让 r2 数据集内部协议一致、可独立成集") is correct.

**Re-run-until-good risk: real but manageable.** r1's results are already known
(geo 1.14, INCONCLUSIVE), so r2 is a second look by construction. The plan
mitigates this *implicitly* (A2 analyzes r2 only; A3 caps expansion at 50;
I-02/I-03 of `T4_INCIDENT_LOG.md` already designate r1 "exploratory" and the
r1 files read-only). It does **not** state the anti-selection rules explicitly
enough in the remediation plan itself.

**Required amendments (pre-r2, before any GPU launch):**
1. A2 must state verbatim-level: **"r2 is THE confirmatory dataset; r1 is
   archived read-only as exploratory; r1 and r2 are never pooled or
   block-wise mixed; the three-branch verdict is computed on r2 (or r2+blocks
   30–49 per A3) exclusively; r1's numbers are reported alongside for
   transparency regardless of r2's outcome."** (Partially present in
   `T4_INCIDENT_LOG.md` I-02/I-03; must be repeated as a pre-registration
   statement in the plan, which is the document CA/EA/PS will re-sign.)
2. State the **one-shot QC rule**: if r2 fails its acceptance criteria
   (Finding-1 list in A2 line 32: non-finite, state_count≠24, claim conflict,
   START/END mismatch), the failure is logged to `T4_INCIDENT_LOG.md` and a
   remediation of the harness requires a *newly pre-registered* r3 with the
   same disclosure discipline — **no silent re-runs, no re-running r2 because
   its CI or dispersion is unfavorable**. A3's extension to 50 is the *only*
   pre-authorized sample addition.
3. r2 acceptance must be executed as a pass/fail checklist **in writing before
   launch**, not evaluated after seeing the speedups.

## Finding 2 — A3 expansion rule vs T4_EXECUTION_PLAN pre-registration · CONDITION

**Faithful core, verified.** Pre-registered rule, quoted:

- `T4_EXECUTION_PLAN.md:13`: "每 config **30 个独立 blocks**；CI 跨 1.2× 且达精度条件最多扩至 50。"
- `T4_EXECUTION_PLAN.md:19`: "跨越 1.2× → 扩至 50 对；仍跨 → `INCONCLUSIVE`"
- `T4_PAIRED_TPOT_PROTOCOL_DRAFT.md:17`: "95% CI 跨越 1.2× 且满足预注册精度条件时，最多扩至 50 对；到上限停止"
- `NEXT_PHASE_EXECUTION_TREE.md:239`: same, plus "达到上限停止".

Remediation A3 renders this correctly: cross 1.2 → append blocks 30–49
(`--blocks 50`), still crossing at 50 → honest `INCONCLUSIVE`, stop. **Cap 50
is present in both the original pre-registration and the remediation plan; "到
上限停止" = "上限 50 即停" ✓.** The expansion trigger (CI crossing 1.2) matches
line 19 exactly.

**Gaps:**
1. **Undefined "精度条件" (precision condition)**: all three original
   documents gate expansion on "满足预注册精度条件", but no document defines it
   numerically (grep across repo: no definition). A3 silently drops the
   qualifier, making expansion unconditional. Two acceptable resolutions,
   chosen *before* r2: (i) declare the condition undefined and follow line 19
   literally (unconditional expansion on CI crossing — the more conservative,
   forced-action reading); or (ii) define it now (e.g., CI half-width) and
   register it. Do not evaluate it after seeing r2.
2. **Per-config scope / L512 not stated**: the original rule is per config
   ("每 config 30"; verdicts computed per config by `analyze_config`). A3
   speaks only of "r2 集" (L128). §3 item 1 says L512 (48/60 in flight) "同样
   接受五角色审计" but **never says A3's expansion applies to L512**. Amend A3:
   "expansion applies per config; if L512's CI crosses 1.2 → L512 blocks 30–49
   under the same cap-50 rule". Also restate that L512 results are an
   independent verdict and add **zero** to L128's n (RM prior Finding 6 —
   currently not restated, must not be described as added power).

## Finding 3 — A5 analysis hardening vs prior demands · CONDITION

Verified in `analyze_t4.py`: suffix support absent today (`load_pairs` builds
`opt_t4_{cfg}_block{i}_{arm}.json` with no suffix, lines 31–32) → A5's
`--suffix` is necessary ✓ planned; missing blocks **are** silently dropped
(`if not (fp.exists() and tp.exists()): continue`, lines 33–34 — they count
as neither valid nor invalid, `n_blocks_invalid` reports 0) → my prior reading
confirmed, A5's "打警告而非静默丢弃" addresses it but only partially;
seed/token_hash assertions absent in code (only manual in my audit) → A5 adds
them ✓; geo mean + trimmed (0.5<sp<2.0) + median side-by-side → A5 mandates ✓.

**Required amendments:**
1. A warning alone is insufficient: analysis output must carry an explicit
   **`n_blocks_missing` field** (prior demand (d)) in `t4_paired_analysis.json`,
   and `n_blocks_planned − valid − invalid − missing == 0` must be asserted.
2. In-code assertions must cover **`state_count == 24` and `fp_fusion == "0"`
   in both arms** in addition to seed/token_hash — A5 lists only seed/token_hash;
   `state_count=24` appears only as an A2 acceptance checkbox, not as a code
   guard, and `fp_fusion` isn't mentioned in A5 at all.
3. Pre-register that the **three-branch verdict is always computed on the full
   valid set**; the trimmed (0.5<sp<2.0) subset and median are *mandatory
   disclosures/sensitivity analyses only*, never a substitute headline. (Otherwise
   the trimmed subset becomes a post-hoc estimator choice.)
4. **Power figures**: A3 mentions only n≈377 and "披露 RM 功效分析". The final
   T4 writeup must explicitly report all of: **n≈58** (95% CI excludes 1.0 at
   the observed effect), **n≈117** (80% power vs 1.0), **n≈377**
   (GATE_12X_NOT_SUPPORTED at r1 variance), plus **GATE_12X_SUPPORTED is
   unreachable at any n given point estimate 1.14 < 1.2**, and the caveat that
   these assume the outlier-generating process persists (core-subset sd would
   put NOT_SUPPORTED within reach at small n once isolation is fixed). Specify
   this as a writeup requirement now, not after results.

## Finding 4 — Wall-clock spread gate (max/min < 3×) · CONDITION

- **Not in the original pre-registration**: `T4_EXECUTION_PLAN.md` contains no
  dispersion gate. The 3× threshold is newly invented in A2 line 32. Newly
  registered is acceptable *only if adopted before r2 runs* (CA/EA re-sign) —
  the plan does place it in the A2 acceptance list, so timing is OK.
- **3× alone is weak and arbitrary**: (a) max/min is an extreme-value statistic
  dominated by a single block — it can pass while several pairs sit in mixed
  clock regimes; (b) r1's observed spread was 10×, and a set at 2.9× would still
  contain regime-mismatched pairs that directly bias per-pair ratios; (c) the
  global spread is partly *protected against* by pairing (common drift cancels),
  so a whole-set gate is the wrong statistic — **within-pair and per-arm**
  dispersion is what threatens the ratio.

**Recommended concrete, defensible check (all pre-registered, evaluated before
any verdict):**
1. Keep 3× as a coarse screen: per **each arm separately**, max/min < 3×
   (the plan currently pools arms — pooled max/min can hide one tight arm and
   one scattered arm).
2. Report per arm: median, **MAD, and robust CV (1.4826·MAD/median) of
   `wall_us`** across blocks; disclose raw CV too.
3. **Per-arm outlier disclosure**: list every block where either arm's
   `wall_us` lies outside [0.5×, 2×] of that arm's median, with block id.
4. **Outlier-pair disclosure**: list every pair with sp outside [0.5, 2.0]
   (independent of whether the trimmed sensitivity passes).
5. Failure action must be disclosure, **not a re-run license**: if any gate
   fails → disclose + report median/trimmed sensitivity (as A2 already says),
   but the pre-registered verdict remains the full-set bootstrap CI, and a
   gate failure alone never authorizes re-running r2 (anti "re-run-until-good").
Optional but strongly recommended (prior demand (b), see Finding 6): record GPU
clock/temperature per run (E14 r3 precedent: "无 GPU 时钟/温度记录按先例如实登记").

## Finding 5 — Prior findings landed in T4_INCIDENT_LOG.md · CONDITION

Confirmed present with evidence + disposition: concurrent twins ≥17 same-arm
(I-02, incl. the 10× spread and 4-outlier/1.055 trimmed numbers), unlogged
block20 two_pass (I-03), 2 dangling STARTs = missing ENDs block14/block16
(I-05), block24 exit inversion (I-04), 3-file bracket fix incl. the
unverifiability statement (I-06), AB/BA sign-off correction (I-07), n=30 early
INCONCLUSIVE (I-08). Batch-1 deletion has a git recovery pointer (I-01:
`git show ad714b8`). The plan's A4 enumerates all of these ✓.

**Gaps (required amendments):**
1. **I-01 materially mischaracterizes the batch-1 deletion.** It narrates only
   "04:49 fused exit=1 → deleted → 04:50–04:55 re-run". It omits the RM finding
   that blocks 0–2 **both arms ran successfully (exit=0) at 04:23–04:34**
   (stdout preserved in `logs/48h/`), their JSONs were later deleted, and the
   04:49 refuse-overwrite failures *prove the files existed at 04:49*. It also
   omits the material numeric difference: recoverable batch-1 block0 fused =
   **390,098 µs/step vs used 168,201 µs/step (different clock regime)** — the
   undisclosed-selection-risk substance of the finding. Amend I-01 with both.
2. Give a **concrete git recovery command/path** for the deleted batch-1 JSONs
   (e.g., `git show ad714b8:<path>`), not just "可完整恢复".
3. Minor: the log header's "START/END stamps and exit codes NOT captured for
   Gate A" caveat and the "04:49 blocks 0/1/2 refuse-overwrite = 3 parallel
   attempts" detail should be one line each for completeness.

## Finding 6 — RM prior required remediation (b): GPU clock pinning/record · **FAIL**

My prior report's explicit remediation list required: "(b) randomize arm order
within pairs **and pin GPU clocks / record clock state**". A1 implements arm
randomization ✓, but **the remediation plan nowhere addresses GPU clocks** —
grep for 时钟/clock/锁频/频率 in `T4_REMEDIATION_PLAN.md` returns nothing.
This is a silently dropped prior finding, on top of the 10× unexplained spread
that motivated it. Repo precedent (E14 r3, OPT-4: "无 GPU 时钟/温度记录，按
先例如实登记"; prior GOAL: `nvidia-smi -lgc` where supported, otherwise record
real-time clocks) shows the house standard: **lock clocks if the hardware
allows, otherwise record clock/temperature state per run and disclose if not
recorded.**

**Required amendment**: add to A1/A2 — attempt `nvidia-smi -lgc` lock for the
r2 window; if unsupported, capture per-run clock/temp (or at minimum
per-window) into the run JSON or plan log; if captured nowhere, add an explicit
incident-log disclosure line citing the E14 r3 precedent. Without this, the
root cause of the 10× spread (R1's timing pollution) is fixed only for
concurrency, not for the clock regime itself.

---

## Summary table

| # | Check | Verdict |
|---|---|---|
| 1 | A2 full-matrix r2 re-run defensibility / anti-cherry-picking pre-registration | **CONDITION** — correct design; must state r2-only confirmatory, no pooling, one-shot QC rule, r1 reported alongside |
| 2 | A3 expansion rule fidelity vs T4_EXECUTION_PLAN (cap 50, per-config, L512) | **CONDITION** — rule and cap-50 faithful to line 19 ✓; undefined "精度条件" must be resolved pre-r2; per-config + L512 scope not stated |
| 3 | A5 analysis hardening vs prior demands | **CONDITION** — suffix/warnings/trimmed+median planned ✓; missing `n_blocks_missing` field, state_count/fp_fusion in-code asserts, full-set-as-verdict rule, power figures 58/117/377 in final writeup |
| 4 | Wall-clock 3× dispersion gate | **CONDITION** — newly registered is OK pre-r2, but 3× pooled max/min is arbitrary/weak; require per-arm max/min, MAD/robust-CV, per-arm + sp outlier disclosure, failure≠re-run license |
| 5 | Prior findings in T4_INCIDENT_LOG.md w/ git recovery path | **CONDITION** — 6/7 present with evidence; I-01 omits the successful 04:23–04:34 batch-1 deletion and the 390k-vs-168k µs/step discrepancy; needs concrete `git show` path |
| 6 | Prior remediation (b): GPU clock pinning/recording | **FAIL** — entirely absent from the plan |

**Required plan amendments (consolidated):** A1-1..3 (Finding 1), A3-1..2
(Finding 2), A5-1..4 (Finding 3), A2-acceptance rewrite (Finding 4),
T4_INCIDENT_LOG I-01 amendment (Finding 5), new clock-control clause (Finding
6). All must land in `T4_REMEDIATION_PLAN.md` and be re-signed (CA/EA/PS)
**before** the r2 GPU launch; the amendments themselves must not depend on r2
data.

RM_VERDICT: FAIL (Finding 6: prior required remediation (b) — GPU clock
pinning/recording — silently dropped from the plan; plus Conditions on #1
r2-is-the-dataset/anti-re-run-until-good pre-registration not explicit, #2
undefined precision-condition and L512/per-config expansion scope unstated,
#3 n_blocks_missing/state_count-fp_fusion assertions/full-set-verdict/power
figures 58-117-377 not required, #4 3× gate insufficient without per-arm
robust dispersion + outlier disclosure, #5 I-01 omits the successful
batch-1 deletion and its 390k-vs-168k µs/step discrepancy. Core design —
full-matrix independent r2, cap-50 expansion, honest INCONCLUSIVE stop,
suffix/trimmed/median analysis — is statistically sound.)
