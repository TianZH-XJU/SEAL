# PLAN Audit — T4_REMEDIATION_PLAN §3 sequencing & G3 implementation verification (2026-12-01)

> Role: Plan Auditor (five-role chain). Read-only review; sole write = this file.
> Inputs: `T4_REMEDIATION_PLAN.md`, `T4_EXECUTION_PLAN.md`, `G3_QUALITY_EVAL_PLAN.md` §5,
> `scripts/quality_eval.py` (435 L), `scripts/download_quality_data.py` (182 L),
> `tests/test_profile_tool.py`, `results/end_to_end/phase1_profile_rm.log`, git status.

## 0. Current state (verified)

- L512 matrix: **54/60** `opt_t4_L512_block*.json` on disk + 1 in-flight claim
  (`block27_two_pass.json.claim`, START 06:16:19, no END yet) → 60 − 54 = **6 files remain**
  (block27 two_pass/fused, block28 ×2, block29 ×2) ≈ 6–8 min at observed ~45–70 s/process.
  Plan §3.1 says "48/60" — stale but self-updating wording ("进行中"), not a defect.
- GDN 340M: `triadic-gdn-inference/checkpoints/gdn340m/` contains **only `config.json`** —
  weights download at very early stage. G1 must not be scheduled optimistically close.
- G3 data ready: `data/quality/lambada_openai.jsonl` (1.79 MB) + **9** ruler files (3 tasks × 3 lengths) ✓.
- Tests: `python -m pytest tests/test_profile_tool.py` → **33 passed** (incl. position-bucket,
  bootstrap determinism, summarize→classify wiring tests).
- Git: last commit `ad714b8` (04:49); **20+ dirty files** (G3 code, plans, incident log, results)
  uncommitted — sync debt already accruing.

## 1. Ordering / feasibility of §3 — **CONDITION**

- Dependency order itself is **correct**: L512 (in flight) → A1 CA diff (§3.2) → A2 r2 (§3.3)
  → A3 expansion (§3.4) → A5 analysis + A4 incident doc (§3.5) → five-role re-audit (§3.6) →
  only then T4 close. CA diff strictly precedes r2 ✓; analysis strictly follows r2/expansion ✓;
  re-audit strictly precedes close-out ✓. No cyclic or inverted dependency found.
- **CPU work serialized unnecessarily / omitted from §3**: CA diff (subagent, CPU) can and should
  run *during* the L512 tail, not after it; `T4_INCIDENT_LOG.md` (A4, CPU, already drafted — 45
  lines, untracked) does not depend on r2 and is placed in §3.5 behind GPU work; G3 smoke prep /
  stale-artifact ruling, GDN adapter build, and H9–H11 census analysis (`analyze_formal_traces`,
  pure CPU) are **not mentioned in §3 at all**, nor are G1/G5 or the L512 five-role audit's CPU
  phase. None of these are GPU-bound; they should be declared parallel tracks against GPU stages.
- §3.3's parenthetical "G3 全量在此之前排队之后" is ambiguous about whether G3 full sits before or
  after A3 expansion; an explicit single-GPU queue (below) should replace it.

## 2. G3 implementation fixes — item-by-item (code actually read) — **PASS (8/8), 2 run-readiness blockers**

| # | §5 item | Evidence | Verdict |
|---|---|---|---|
| 1 | bootstrap/CI + four-branch wiring | `quality_eval.py:75-107` `bootstrap_ci_diff` (10,000 resamples, seed=20261130, percentile, stratified `strata` keys `LAMBADA`/`RULER:L*`); `summarize_runs:329-333` computes `ci_95` then calls `classify_quality_outcome` → `outcome`. Test `test_summarize_runs_wires_classify:180-203` enforces wiring | PASS |
| 2 | RULER seed namespaces | `main:414-417` `seed = 20261126 + t_idx*100000 + i` per task; mirrored in `download_quality_data.py:143-148`; `seed_namespace` recorded per sample. (Note: 3 tasks differ only by seed — exactly what §2.2 prescribes, but task *content* is same sampler → weak-but-pre-registered) | PASS |
| 3 | position 3-buckets + em_by_bucket | `position_bucket:123-129`, sampling over full `[0, L-10]` (`ruler_needle_sample:145`), `bucket` in records, `em_by_bucket` output `quality_eval.py:278`; tests `:146-160` incl. front-reachable regression | PASS |
| 4 | no hardcoded `prefill_mode_invariant` | computed in `summarize_runs:314-332` from cross-mode `input_ids_sha256` equality; flips to False on sha mismatch (test `:198-203`); no `setdefault`/literal True in current code | PASS |
| 5 | per-sample `input_ids_sha256` | LAMBADA records `:188,233`; RULER `ruler_needle_sample:154` + records `:269` | PASS |
| 6 | >3.5 GB real abort | `MEM_ABORT_MB = 3.5*1024`, `_check_mem_abort:160-163` **raises** → non-zero exit; called every 50 samples + end of each eval (`:234-236,271-273`) | PASS |
| 7 | LAMBADA fail-fast + pinned revision + manifest | `quality_eval.py:400-405` empty data → `exit(3)`, no result file written; `download_quality_data.py:108-116` passes real `revision=` (manifest `revisions.lambada` or pinned fallback const, both used); manifest loaded `:31-34`, tokenizer-revision drift check `:169-173` (`TOKENIZER_REVISION` is *used*, not defined-then-abandoned); download failure → `exit(3)` `:175-177`, partial file deleted `:127` | PASS |
| 8 | assert-only env (no silent setdefault) | `load_model:44-45` and `main:369-370` both **raise** unless `TRITON_DEFAULT_FP_FUSION == 0`; no `os.environ.setdefault` in either script (dict.setdefault only) | PASS |

**Blocking findings for the G3 full run (not among the 8 code items):**
- **B-G3-1 (blocking)**: stale pre-fix artifact `results/end_to_end/opt_q_ruler_fused_L1024.json`
  (04:43, contains hardcoded `"prefill_mode_invariant": true`, 5-sample smoke, no
  `records`/`em_by_bucket`) collides with the output stem the fixed code writes
  (`quality_eval.py:427-430` **refuses to overwrite** → RuntimeError exit 1). The very first full
  ruler/fused/L1024 run will abort. Needs a CA ruling: archive/rename with disclosure (§7 forbids
  overwriting E7/E13–E16 products; this file predates the B1 fixes and is not valid G3 evidence).
- **B-G3-2 (blocking)**: G3 plan §2.2/§6 requires an orchestrator writing `opt_q_summary.json`
  (12 runs, per-run exit codes) with paired START/END exit capture. **No code anywhere references
  `opt_q_summary`** (repo-wide grep: 0 matches) and no wrapper is in the §3 3-file whitelist.
  The 12-run GPU phase cannot meet §6 convention without it.

## 3. r2 GPU cost estimate & queue — **PASS (estimate realistic)**

- Measured END−START per process, clean (post-fix) windows of `phase1_profile_rm.log`:
  L128 r1: block0 82/88 s, block1 83/154 s, block2 136/130 s, later wave 44–85 s;
  L512 later blocks 19–71 s. Planning number **60–90 s/process (L128)** is right; the
  "30–60 s" figure underestimates early-wave L128 (up to 154 s) — use the higher bound.
- r2 30 pairs = 60 procs × 60–90 s ≈ **60–90 min** (+claim/serial overhead → ~1.5 h; far below
  RM's >4 h window / >10 min-per-process red lines). Expansion blocks 30–49 = 40 procs ≈
  **40–60 min**. G3 full 12 runs ≈ **4 h** (LAMBADA 5153 passages × ~3 full-seq forwards × 3 modes
  dominates) — all three fit sequentially in a ~6–7 h GPU day; sequencing is realistic.
- **Recommended concrete single-GPU queue** (CPU tracks in brackets, all parallel with GPU):
  1. L512 finish (≈6 files, ~6–8 min) — *parallel: A1 CA diff subagent; pytest (33 ✓); GDN
     adapter build; H9–H11 census; finalize + commit `T4_INCIDENT_LOG.md`; G3 B-G3-1/2 resolution*
  2. A2 r2 L128 `--plan --suffix r2 --blocks 30` (~1.5 h) — *parallel: L512 five-role audit CPU phase*
  3. `analyze_t4.py --suffix r2` (CPU, minutes) → if CI crosses 1.2×: blocks 30–49 (~1 h); at
     n=50 still crossing → pre-registered `INCONCLUSIVE` (no further sampling)
  4. G3 smoke (5 samples/task, ~10 min) → EA smoke review → G3 full 12 runs (~4 h)
     — gated on B-G3-1 archive ruling + B-G3-2 wrapper
  5. G1 (GDN 340M: only config.json present → not on critical path today) → G5
  6. Five-role re-audit of r2/expansion set + L512 set → T4 close (after commit/Issue sync)

## 4. Re-audit gate & commit/issue sync points — **CONDITION (gate ✓, sync points ✗)**

- Five-role re-audit gate before close-out: **present** — §3.6 "五角色对补救集复审 → 达标才允许
  T4 结账" ✓ (and §3.1 extends audit to the L512 set ✓).
- Commit/issue sync points: **not specified anywhere in T4_REMEDIATION_PLAN.md** (grep for
  commit/落账/同步: only the incident-log mention). Project convention (E14/E15/OPT-3/OPT-4 Plan
  closures: Issue sync → single commit fixes baseline → checkpoint advance **at each GPU stage
  close**) is unaddressed, and the tree already carries 20+ dirty files since `ad714b8`.
  Amendment required: add sync points at (a) L512 completion, (b) r2 (+expansion) close, (c) G3
  full close, (d) T4 close — Issue sync before each stage-closing commit per `plan_opt3/4_closure`
  precedent.

## 5. Consistency vs T4_EXECUTION_PLAN.md — **CONDITION (no cap/verdict conflict)**

- Sample caps: identical (30 → max 50, stop at 50) ✓.
- Verdict branches: execution plan's three branches (SUPPORTED / NOT_SUPPORTED / cross→expand→
  INCONCLUSIVE) are not restated in the remediation; A2 defers to "预注册扩样判定" — acceptable as
  incorporation-by-reference, but A3 should restate that `GATE_12X_NOT_SUPPORTED` (CI upper < 1.2)
  can close at n=30 without expansion. Minor wording drift only.
- Expansion trigger: execution plan §2 says "CI 跨 1.2× **且达精度条件**最多扩至 50"; remediation R4/A3
  drops the "达精度条件" qualifier ("CI 跨 1.2× → 扩至 50"). Direction is *more* aggressive on
  expansion (runs expansion even if precision condition unmet), which cannot inflate the result
  (cap unchanged, INCONCLUSIVE pre-registered), but the paraphrase must be reconciled in CA diff or
  the pre-registration text will read inconsistently. → CONDITION.
- Scope: execution plan's matrix covers L128 **and** L512 × 30; remediation reruns only L128
  (contaminated window) and defers L512 to the in-flight matrix + own audit — consistent with
  §3.1, no conflict. Output naming (`_fused/_two_pass` arm suffix, new `_r2` suffix) is a superset
  of the execution plan's `opt_t4_<config>_block<i>.json` sketch — pre-existing doc drift, benign.

## Summary table

| # | Finding | Verdict |
|---|---|---|
| 1 | §3 ordering dependency-correct; CPU parallelism under-specified, G1/G5/GDN/H9-H11/L512-audit omitted from §3 | CONDITION |
| 2 | G3 §5 eight implementation fixes: all 8 implemented in code + tests pass (33/33) | **PASS** (blockers B-G3-1 stale output collision, B-G3-2 missing `opt_q_summary` wrapper → gate G3 full) |
| 3 | r2 cost ≈ 1.5 h, expansion ≈ 1 h, G3 ≈ 4 h — queue realistic; concrete queue §3 above | PASS |
| 4 | Five-role re-audit gate before T4 close ✓; commit/Issue sync points absent despite 20+ dirty files | CONDITION |
| 5 | No cap/verdict conflict with T4_EXECUTION_PLAN; expansion-trigger wording drift ("且达精度条件" dropped) | CONDITION |

PLAN_VERDICT: PASS
