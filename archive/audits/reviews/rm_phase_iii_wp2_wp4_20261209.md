# RM Red-Line / Topic-Drift Audit — Phase III WP2–WP4 (GDN-340M)

**Role**: RM (red-line / topic monitor)  
**Date**: 2026-12-09  
**Requested snapshot**: `ebbd1af2e6ff26e84be50c0cacbb36ae75aa1b42` (Phase III WP2–WP4)  
**Audit window**: 2026-12-09 ~01:35–02:00 +08  
**Read-only**: I did not modify any source, artifact, manifest, or signed report. Only this report was written. I did not stop, restart, or interact with the GPU process described in §5.

**Verdict**: **WITHHOLD — no RM sign for WP2–WP4 closure at `ebbd1af`.** The 10-seed pilot is admissible only as **exploratory harness/variance evidence** (`CONDITIONAL` on the conditions in §7), never as a WP4/WP5 gate result. The scope red lines themselves pass at the requested commit (no 50-seed confirmatory artifact, no GDN-340M `SYSTEM_GATE_SUPPORTED`, no paper change, no v1.9 artifact modification), and `3.04x` is not composed with E4 `4.774x` or Phase I `1.809x` in any doc/review. The withhold is driven by gate/evidence defects in WP3/WP4, a mislabeled full-state protocol, undisclosed baseline-vs-fused drift, missing pilot-only labeling, and a **50-seed confirmatory run launched during this audit (completed 01:55:47)**, outside the requested commit but inside the same branch/worktree.

---

## 1. Snapshot note (important)

At audit start the branch was at `ebbd1af`. During the audit another session advanced `HEAD` to `972b811` (“Phase III WP0/WP1 closure: four named arms, FLA oracle parity, pytest log, protocol freeze”), then `ea0490d` (“Phase III WP5: freeze GDN-340M 50-seed confirmatory protocol”), launched a 50-seed WP5 run (completed 01:55:47), and produced a gate artifact with `SYSTEM_GATE_SUPPORTED` at 01:57:01. Worktree edits and new post-snapshot artifacts continued after that. None is part of the requested `ebbd1af` snapshot; all are treated separately in §5. The WP2–WP4 artifacts and scripts audited here are unchanged by `972b811`/`ea0490d`:

- `git diff --name-status ebbd1af..972b811` touches only `PHASE_III_GDN340M_PROTOCOL.md`, the WP0/WP1 review, WP0/WP1 manifests/artifacts/scripts; it does **not** touch `gdn340m_arena.py`, `p8_gdn340m_arena_smoke.py`, `p8_gdn340m_full_state.py`, `p8_gdn340m_four_arm.py`, or the three WP2–WP4 JSONs.
- All `file:line` citations below refer to `ebbd1af` blobs unless explicitly marked “post-snapshot” or “live”.
- Post-snapshot worktree edits are **not** audited as evidence: `p8_gdn340m_full_state.py` and `p8_gdn340m_arena_smoke.py` were edited ~01:56 to use 127+1, `p8_gdn340m_four_arm.py` was edited later, and `gdn340m_graph_stress_20261209_015906.json` appeared at 01:59:06. They may address some findings prospectively, but they do not change the `ebbd1af` record.

At `ebbd1af`, `git ls-tree -r --name-only ebbd1af -- triadic-gdn-inference/results/phase_iii` lists exactly five files: WP0 geometry, WP1 canonical prefill, arena smoke, full-state, and the 10-seed pilot. There is **no** `*confirmatory*` artifact at the requested commit.

---

## 2. Evidence pins (independently recomputed)

| Item | Value | Result |
|---|---|---|
| Checkpoint | `checkpoints/gdn340m/model.safetensors`, 1,598,174,184 B, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` | matches WP0/WP1/WP2–WP4 provenance |
| Geometry | WP0 `geometry`: 24 layers, H=4, D=256, E=1, C=3072, conv_size=4, qkv_sizes `[1024,1024,1024]`, `geometry_mismatches={}` | real D=256 checkpoint, not a width probe |
| Arena smoke | `gdn340m_arena_smoke_20261209_013617.json`, 1,359 B, SHA256 `40369c4719e51203c923a2b7fb1750945d2f74beaf4b6ef71c7c9b3533722689` | matches WP2–WP4 manifest |
| Full-state | `gdn340m_full_state_20261209_013804.json`, 262,342 B, SHA256 `fab65af64b165fdb152c77e03c05ba6fab0cd866f0a70305860e6bc056fbb05d` | matches manifest |
| Pilot | `gdn340m_pilot_10seed_20261209_014028.json`, 130,436 B, SHA256 `2cd33e5621e8403d3714d3fc9ab442fa358263e3235706766b7728a350436516` | matches manifest |
| Scripts | `gdn340m_arena.py` `1a4e644a…`, `p8_gdn340m_arena_smoke.py` `e36c5005…`, `p8_gdn340m_full_state.py` `8d8fd7c4…`, `p8_gdn340m_four_arm.py` `58838a90…` | match WP2–WP4 manifest/provenance |
| Git preservation | `git diff --diff-filter=M --name-only ba7ef97..ebbd1af` and `--diff-filter=D` are empty; `git diff --name-only ba7ef97..ebbd1af -- paper submission PAPER_DRAFT.md RESEARCH_STATUS.md EXPERIMENT_LOG.md FINAL_STATUS.md` is empty | no paper/v1.9 modification at the requested commit |

Full-state summary (`gdn340m_full_state_20261209_013804.json:9594-9600`): `n_seeds=5`, `n_pass=5`, `all_pass=true`, `max_logits_rel_l2=0.0`, `max_S_rel_l2=0.0`, `max_C_rel_l2=0.0`; every one of the 24 layers at steps 1/2/4/8/16 has `sha_equal=true` for logits, S, and conv_hist. This is a strong **graph-vs-fused-conv** correctness result for the protocol actually run (see H3 for the protocol label problem).

Pilot aggregate (`gdn340m_pilot_10seed_20261209_014028.json:3499`): `graph_fused_conv` geometric mean `3.0437309902420027`, CI `[2.9286351870086653, 3.179926219882053]`, n=10 seeds `20265102–20265111`. This is a pilot point estimate, not a pre-registered WP5 endpoint.

---

## 3. Checklist results

| # | Requested check | Result | Basis |
|---|---|---|---|
| 1 | Stays within Phase III plan: no 50-seed confirmatory, no `SYSTEM_GATE_SUPPORTED` for GDN-340M, no paper change, no v1.9 artifact modification | **PASS at `ebbd1af`; RED-LINE VIOLATION in the live branch** | At `ebbd1af`: only 10 pilot seeds; no GDN gate string; no paper/status diff; all Phase III changes are adds. **But** a 50-seed run completed at 01:55:47, and at 01:57:01 `gdn340m_gate_20261209_015559.json` emitted `verdict: SYSTEM_GATE_SUPPORTED` for GDN-340M (H0). §5. |
| 2 | Pilot `3.04x` labeled pilot only; not a gate result; not composed with E4 `4.774x` or Phase I `1.809x` | **PASS with labeling caveat** | Filename and manifest path say `pilot_10seed`; no doc/review cites `3.04`; no composition found. The JSON itself has no `study_type`/`gate_eligible:false` field, and its CI lower `2.9286` is already `>1.2`, so a context-free reader could mistake it for a gate. |
| 3 | Canonical prefill fairness is a correctness/fairness fix, not a performance claim | **PASS with evidence caveat** | Plan §3.4/§5.2; pilot computes one canonical prefill outside the arm loop (`p8_gdn340m_four_arm.py:169`) and excludes it from TPOT (`:20` metadata). All four arm initial state digests are equal in every pilot seed (summary digest, not full per-layer hashes). WP1 oracle parity is absent at `ebbd1af`; it exists only post-snapshot in `972b811`. |
| 4 | D=256 is a real checkpoint; graph correctness vs fused-conv eager; baseline-vs-fused differences disclosed separately | **PARTIAL** | Real checkpoint and exact graph-vs-fused-conv 5/5 at steps 1/2/4/8/16 pass. Baseline-vs-fused differences are **not** disclosed: first-logit SHA differs on 5/10 (A1) and 7/10 (A2) seeds, and the state chain diverges at step 1 on 10/10 seeds, while token sequences agree 160/160. The full-state artifact also mislabels its protocol (H3). |
| 5 | Any red-line/topic-drift issue, including docs/reviews exceeding pilot status | **PASS for the `ebbd1af` docs/reviews; FAIL at the live artifact/gate level** | No doc/review at `ebbd1af` claims `3.04x`, a GDN system gate, or composition. However, the full-state artifact claims the aligned 127+1 protocol when the code uses 128+generated-token; the pilot artifact is not explicitly marked gate-ineligible; and a post-snapshot gate artifact already contains `SYSTEM_GATE_SUPPORTED` for GDN-340M (H0). A separate untracked `rm_phase_iii_wp5_monitor` review signs only the runtime/process, not the gate. |

---

## 4. Findings

### HIGH

#### H0 — A post-snapshot gate artifact already declares `SYSTEM_GATE_SUPPORTED` for GDN-340M

At **01:57:01 +08**, after the 50-seed run and a post-snapshot 5-seed full-state run, an untracked gate artifact was written:

- `triadic-gdn-inference/results/phase_iii/gdn340m_gate_20261209_015559.json`, 2,137 B, SHA256 `6e9682b9a570822a1bba4028b1d981be6eb3fad14ab68aef0674682dcb5a29d6`; `verdict: "SYSTEM_GATE_SUPPORTED"`, `correctness_gate: true`, `full_state_gate: true`, `decode_tpot` `3.0498886367944062` CI `[2.969223771439734, 3.144126921265569]`.
- Inputs: `gdn340m_confirmatory_50seed_20261209_014959.json` (post-snapshot, §5.2) and `gdn340m_full_state_wp5_20261209_015559.json` (5 new seeds `20265302–20265306`, produced at 01:56:48 after an uncommitted worktree edit to `p8_gdn340m_full_state.py`).
- The gate was produced by the untracked `p8_gdn340m_gate.py`; that script’s rule only checks `ci_lower > 1.2`, `correctness_graph_vs_conv_all`, and `full_state.all_pass` (`p8_gdn340m_gate.py:26-43`). It does **not** check WP3’s 200-step/C0–C5 gate, WP4’s five-seed smoke/monitor records, the timing-harness protocol, pointer/finite evidence, or five-role sign-off.
- The confirmatory protocol itself says “No paper/system-gate claim before five-role review” (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL.md` §7). No WP5 five-role sign-off exists. The prior RM review forbids “Any `SYSTEM_GATE_SUPPORTED` for GDN-340M” until WP5 (`reviews/rm_phase_iii_wp01_20261209.md:166` at `ebbd1af`; `:175` at `972b811`).

This is the exact red-line string the audit was asked to prevent. It is outside `ebbd1af` and outside `972b811`, but it is now in the working tree. **Quarantine this gate artifact (preserve it as evidence, but do not merge, cite, or build a paper/status claim on it).** Even if the numeric run is later re-used as exploratory evidence, the gate verdict is not valid.

#### H1 — A 50-seed confirmatory run was started before WP3/WP4 gate closure and before any RM/CA/EA/DA sign-off, and completed during the audit

**Started 01:49:59 +08 (17:49:59Z); completed 01:55:47 +08.**

- Process: `python triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py --seeds 20265202 … 20265251 --out triadic-gdn-inference/results/phase_iii/gdn340m_confirmatory_50seed_20261209_014959.json` (`conda run -n exp`, parent PID 26840, worker PID 28100).
- Output: `gdn340m_confirmatory_50seed_20261209_014959.json`, 647,468 B, SHA256 `696bf62ada3f90760d4f28f098dacd6460d671b98f6dacd4d8c3c76ff260f87c`; log 22,960 B. Summary: n=50 seeds `20265202–20265251`, `graph_fused_conv` geometric mean `3.0498886367944062`, CI `[2.969223771439734, 3.144126921265569]`, `correctness_graph_vs_conv_all=true`, `peak_memory_mib=1656`, `exit_code=0`. The `exit_code=0` is hardcoded by the harness (`p8_gdn340m_four_arm.py:213,219`) and is not evidence of success (M6).
- The confirmatory protocol freeze is `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL.md.sha256`, `frozen_utc=2026-12-08T17:49:45.3307282Z` — only **14 seconds** before launch.
- The plan/protocol stop rule is explicit: “Do not start 50-seed timing until WP1, WP2, WP3 gates pass” (`PHASE_III_GDN340M_PROTOCOL.md` §5; `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:330`). WP3’s 200-step finite stress and C0–C5 isolation are absent (H2), and WP4’s five-seed four-arm smoke / process-monitor records are absent (H4).
- The prior RM review made this ordering a hard trigger: “Do not start WP4/WP5 timing before this” (WP0/WP1 RM review, C2) and “if WP4/WP5 timing starts before C2, the verdict is **WITHHOLD**” (same review, upgrade rule; `972b811` text at `:186/:192`; `ebbd1af` text at `:177/:183`).
- At `ebbd1af` there is no 50-seed artifact; this is a **post-snapshot artifact**. It is nevertheless a red-line/gate-order violation of the same plan and must not be treated as a valid WP5 confirmatory result. **Quarantine the output; do not build a gate or status claim on it.** The `3.0499 [2.9692, 3.1441]` number must not be cited as a gate result. The gate script was nevertheless run at 01:57:01 and produced `SYSTEM_GATE_SUPPORTED` (H0).

**Additional protocol mismatch in the completed 50-seed run (even if the numbers pass):**

- `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL.md` §4 requires conventional median as sensitivity, absolute latency, p50/p90/p95, and regression count. `p8_gdn340m_four_arm.py:119-123` sorts the samples and reports only `wall[len//2]` (upper median); it reports no conventional median, p90/p95, or regression count.
- Protocol §2 requires “All arms start from the same canonical prefill cache (S/conv_hist hashes equal).” The harness records only a summary `state_digest` (`p8_gdn340m_four_arm.py:54-62`), not full per-layer S/conv_hist hashes per arm.
- Protocol §5 item 3 requires a 5-seed full-state check. At `ebbd1af`, the companion `p8_gdn340m_full_state.py:150-151` uses 128-token prefill + the generated token as first decode input, not the protocol’s 127+1 (H3). A post-snapshot worktree edit at ~01:56 fixes this and produced `gdn340m_full_state_wp5_20261209_015559.json`; that edit is uncommitted and postdates the protocol/run (§5.3).
- Protocol §5 item 4 “no OOM/non-finite/pointer corruption” is not checked by `p8_gdn340m_gate.py` (post-snapshot), which only reads `ci_lower`, `correctness_graph_vs_conv_all`, and `full_state.all_pass`.

#### H2 — WP3 exit gate is not met: no 200-step finite stress, no C0–C5 isolation

Plan WP3 (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:218-225`) requires:

- capture D=256 single-token decode after side-stream warmup;
- 200-step finite-state stress on a fresh arena;
- C0–C5 isolation (eager/eager; original vs patched eager; dict vs arena; Graph one-step; multi-step 1/2/8/32; autoregressive distinct-token replay);
- 5-seed full-state at steps 1/2/4/8/16.

The commit contains only:

- one-step arena/graph smoke (`p8_gdn340m_arena_smoke.py:86-114`; artifact `pass=true`);
- 16-step graph-vs-eager full-state (`p8_gdn340m_full_state.py:36`, `CAPTURE_STEPS=(1,2,4,8,16)`).

`grep` finds no `200`, `stress`, or `C0–C5` implementation in the three WP2–WP4 scripts at `ebbd1af`, and no 200-step artifact is in the commit. A post-snapshot `gdn340m_graph_stress_20261209_015906.json` (`n_steps=200`, `pass=true`) appeared at 01:59:06, after the gate artifact; it is not `ebbd1af` evidence. The full-state 5/5 result is good evidence for multi-step parity, but it is not the pre-registered 200-step gate and does not cover C0–C5. WP3 cannot be marked passed at `ebbd1af`.

#### H3 — Full-state artifact mislabels its protocol: it is 128-token prefill + generated token, not 127+1

- Metadata claims: `gdn340m_full_state_20261209_013804.json:22` — `"protocol": "aligned 127 prefill + 128th prompt token first decode + 16 decode"`.
- At `ebbd1af`, the code actually does:
  - `p8_gdn340m_full_state.py:150`: `logits_pre, cache = canonical_prefill(gpt, prompt, ...)` with the full 128-token prompt;
  - `:151`: `first_token = int(logits_pre[0, -1].argmax().item())` — the first decode input is a **generated** token, not `prompt[:, -1]`.
- The worktree file at report time has been edited to `prompt[:, :-1]` / `prompt[0, -1]`; that edit is post-snapshot and is not the audited `ebbd1af` record (see §1 and §5.3).
- Independent prompt regeneration with the same `torch.manual_seed(seed)` and `torch.randint(0, 32000, (1,128), device='cuda')` gives:

| seed | recorded `first_token` | last prompt token from same seed | equal? |
|---|---|---|---|
| 20265002 | 299 | 26975 | no |
| 20265003 | 28963 | 29819 | no |
| 20265004 | 22828 | 12195 | no |
| 20265005 | 21085 | 20938 | no |
| 20265006 | 288 | 2728 | no |

This is the P6-v4 legacy “prefill 128, feed generated token” protocol, not the Phase III plan’s P6-v5 aligned protocol (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:145-152`). The 5/5 exact graph-vs-eager result remains valid for the legacy protocol, but it **cannot** be cited as WP3/WP5 aligned-protocol full-state evidence. The artifact must be relabeled and a 127+1 run produced with the protocol’s new full-state seeds (`20265302–20265306`).

#### H4 — WP4 exit gate is not met: no five-seed four-arm smoke, no RM process/log/monitor records

Plan WP4 (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:227-234`) requires:

- four arms with aligned prompt semantics;
- per-arm common prefill hashes and actual arm order;
- memory peak, temperature, process RSS, wall/event samples, OS exit code;
- pilot seeds disjoint from confirmation;
- “RM has complete process/log/monitor records.”

The commit has a 10-seed four-arm pilot, but:

- no separate five-seed four-arm end-to-end smoke is in the manifest;
- the pilot JSON records only `metadata`, `results`, `aggregate`, `peak_memory_mib`, and `exit_code` (`p8_gdn340m_four_arm.py:195-213`); there is no temperature, RSS, heartbeat, `argv`, `started_utc`, or process-monitor record;
- no WP4 process/monitor `.log` exists at `ebbd1af`; the post-snapshot 50-seed log and the WP0 pytest log are not WP4 evidence;
- initial-state equality is a summary digest (`p8_gdn340m_four_arm.py:54-62`), not the protocol’s full per-layer S/conv_hist hashes per arm.

The 10-seed pilot may subsume the five-seed smoke scientifically, but the plan’s separate gate evidence and RM monitoring records are absent. WP4 cannot be marked passed as written.

#### H5 — Baseline-vs-fused differences are not disclosed separately

Plan §8 (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:288`) says: “Kernel-choice differences: A0/A1/A2 vs reference/baseline are disclosed separately. Do not gate Graph correctness against two-pass; the recurrent kernels have different BF16 arithmetic order. Report first-step logit drift, top-1 and greedy sequence agreement, including every divergent seed.”

The pilot only computes `correctness_graph_vs_conv` (`p8_gdn340m_four_arm.py:182-186`). It does not report baseline-vs-fused logit drift, top-1, or per-seed divergence. Recomputing from the per-arm arrays in the pilot JSON:

| Pair | First-logit SHA equal | State-chain equal | Token sequences equal | Token agreement |
|---|---|---|---|---|
| A0 baseline vs A1 fused | 5/10 | 0/10 | 10/10 | 160/160 |
| A0 baseline vs A2 fused+conv | 3/10 | 0/10 | 10/10 | 160/160 |
| A3 graph vs A2 fused+conv | 10/10 | 10/10 | 10/10 | 160/160 |

All baseline-vs-fused state chains diverge at the first decode step (step 1 of 16) on every seed. Token agreement is perfect, but the logits/state are not numerically identical. That is exactly the disclosed-separately case the plan requires. Reporting only “graph vs fused-conv = true” hides the baseline-vs-fused drift and can be misread as “all arms numerically equivalent.” This is a correctness-disclosure defect, not a graph correctness failure.

### MEDIUM

#### M1 — Pilot artifact is not explicitly marked pilot-only / gate-ineligible inside the JSON

- Filename `gdn340m_pilot_10seed_20261209_014028.json` and manifest path contain `pilot`, but the JSON schema is the generic `phase_iii_gdn340m_four_arm_v1` (`:2`) and the metadata (`:3-21`) has no `study_type`, `confirmatory`, `gate_eligible`, or `not_for_gate` field.
- The aggregate (`:3499`) reports a bootstrap CI with lower bound `2.9286 > 1.2`. Without the filename context, this looks like a gate-qualified result. The plan says the pilot is “variance/harness only” and “never pooled into confirmatory CI” (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:227-234`); that boundary is not encoded in the artifact.
- Currently no doc/review cites `3.04x`; this is a labeling defect, not an existing prose overclaim.

#### M2 — Pilot timing harness does not implement the plan’s static-token / device-argmax discipline

At `ebbd1af`, plan §5.3 (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:158-160`) requires a preallocated `static_idx`, device argmax, device-to-device `copy_`, and extraction of Python token IDs only after the timed region. The pilot instead:

- starts the wall/event window at `p8_gdn340m_four_arm.py:97-100`;
- updates the graph input with `static.fill_(cur)` inside the window (`:102`);
- creates a fresh CUDA tensor per eager step (`:106`);
- computes `argmax` and calls `int(nxt.item())` (host sync) inside the window (`:107,111`);
- sorts the 16 samples and reports only the upper median (`:119-123`), with no conventional-median sensitivity required by plan §5.5 and the WP5 protocol §4.

This makes `3.04x` a useful pilot signal but **not** a WP5-grade estimate. The graph and eager arms do not consume the same device token tensor, and the timed region includes host synchronization/allocation. Fix before any confirmatory run.

#### M3 — WP2–WP4 provenance omits the canonical-prefill script; hash mode is unlabeled

- `p8_gdn340m_four_arm.py:39` imports `canonical_prefill` from `p8_gdn340m_canonical_prefill.py`, but the WP2–WP4 manifest builder (`build_phase_iii_wp2_wp4_manifest.py:33-38`) and provenance (`phase_iii_gdn340m_wp2_wp4_provenance.json:11-16`) list only `gdn340m_arena.py`, `p8_gdn340m_arena_smoke.py`, `p8_gdn340m_full_state.py`, and `p8_gdn340m_four_arm.py`. The exact prefill code used to build the shared state is not pinned in the WP2–WP4 provenance.
- At `ebbd1af`, the committed canonical-prefill blob is `472ba338…` (8,477 B, LF); the WP1 manifest pins `3db260…` (8,695 B), which is the worktree CRLF hash of the same three-arm version. The manifest has no `hash_mode`/canonical-LF field, so a fresh checkout verifier sees a mismatch (also raised by the untracked DA review, M4).
- WP2–WP4 artifacts/provenance also lack `argv`, `started_utc`, and `code_state`; `build_phase_iii_wp2_wp4_manifest.py:20-24` selects `latest()` by filename sort rather than an explicit run ID.

This is a reproducibility/traceability gap, not a numeric failure.

#### M4 — Post-snapshot gate tooling accepts a full-state artifact without seed/protocol/pointer checks

This is outside `ebbd1af`, but it is live in the worktree and directly threatens check #1:

- `p8_gdn340m_gate.py:43` emits `"verdict": "SYSTEM_GATE_SUPPORTED"` when `ci_lower > 1.2`, `correctness_graph_vs_conv_all` is true, and the supplied full-state `all_pass` is true.
- It does not validate the full-state seeds, the 127+1 protocol, pointer stability, or non-finite/pointer evidence; it accepts any full-state JSON with `all_pass`.
- `build_phase_iii_wp5_manifest.py:28-30` uses `latest("gdn340m_full_state_*.json")`, selecting by filename sort rather than an explicit path or a seed/protocol check. The current gate artifact points at the new `gdn340m_full_state_wp5_20261209_015559.json`, but the builder can bind a future or renamed full-state artifact (including a legacy 128+gen one) without validating seeds or protocol.
- The gate artifact H0 has already materialized the forbidden `SYSTEM_GATE_SUPPORTED` string from the completed 50-seed run plus the post-snapshot full-state run. Do not run or merge this gate tooling until it validates seeds, protocol, full-state hashes, pointer/finite evidence, and five-role sign-off.

#### M5 — Arena smoke’s `pass` does not include arena-vs-dict parity

`p8_gdn340m_arena_smoke.py:135-136` sets `pass` from graph capture, graph logits SHA, graph state match, and pointer stability; the `logits_cmp_vs_dict` and `state_match_vs_dict` fields (`:127-128`) are recorded but not ANDed into `pass`. The actual values are `rel_l2=0.0`, `max_abs=0.0`, `sha_equal=true`, `state_match=true`, so there is no current numeric issue, but the gate is weaker than the claim “arena matches dict eager.” Fix the pass expression.

#### M6 — Four-arm harness is fail-open on exit code, finiteness, and pointer stability

At `ebbd1af`, `p8_gdn340m_four_arm.py:213` writes `"exit_code": 0` unconditionally and `:219` returns 0. `correctness_graph_vs_conv_all` is computed at `:208-209` but never used to change the exit code. `pointer_stable` is recorded per arm at `:129` but is not ANDed into any pass/fail; there is no logits/S/C finiteness check. The completed 50-seed run therefore reports `exit_code=0` and `correctness_graph_vs_conv_all=true` even if a silent NaN or pointer failure occurred. The independent CA review of WP2–WP4 reached the same finding (H1). Fix: compute `all_finite` over logits and all 24 layers’ S/conv_hist at every step; AND correctness, finiteness, and all-arm pointer stability into the exit code; write `exit_code=1` before returning on failure.

### LOW

| ID | Finding | Evidence |
|---|---|---|
| L1 | Pilot `four_arm` default seeds `20265002–20265006` overlap the full-state seeds; actual pilot used `20265102–20265111`, so no overlap in the artifact, but the default is a trap. | `p8_gdn340m_four_arm.py:154`; pilot metadata `:6-17` |
| L2 | Docstring says “WP4/WP5” for the same harness, blurring pilot vs confirmatory use. | `p8_gdn340m_four_arm.py:1` |
| L3 | Pilot/arena artifacts have no `generated_utc`; full-state has no `peak_memory_mib`. | `gdn340m_pilot…json` metadata; `gdn340m_full_state…json` metadata |
| L4 | Graph warmup is on the default stream, not a dedicated side stream as plan WP3 describes. | `p8_gdn340m_arena_smoke.py:95-98`; `p8_gdn340m_full_state.py:86-90` |
| L5 | Full-state `run_eager` creates a new token tensor per step (correctness only; not timing). | `p8_gdn340m_full_state.py:124` |

---

## 5. Live branch / post-snapshot warning (not part of `ebbd1af`)

### 5.1 `972b811` closes WP1 substance, but after the pilot

`972b811` adds:

- a four-arm WP1 rerun `gdn340m_canonical_prefill_20261209_014428.json` with `arm_initial_state_match=true` and four named arms (`baseline_two_pass`, `fused_eager`, `fused_conv_eager`, `graph_fused_conv`);
- `gdn340m_oracle_parity_20261209_014502.json`: max positional logits rel-L2 `1.8317202830075985e-06`, top-1 agree `true`, `pass=true`;
- a pytest log and a protocol freeze sidecar.

That is substantive closure of the WP1 C1/C2 gaps identified in the prior RM review. But it occurred at **01:44–01:46**, after the 10-seed pilot at **01:40:28**. It cannot retroactively satisfy the rule “do not start WP4/WP5 timing before C2,” and it does not modify or re-run the WP2–WP4 artifacts. The pilot remains exploratory.

### 5.2 The completed 50-seed run must be quarantined

The run described in H1 started at **01:49:59**, 14 seconds after the WP5 protocol freeze, and completed at **01:55:47 +08** (elapsed 345.3 s): `gdn340m_confirmatory_50seed_20261209_014959.json`, 647,468 B, n=50, graph `3.0499 [2.9692, 3.1441]`, `correctness_graph_vs_conv_all=true`, peak 1656 MiB, exit 0. It is outside `ebbd1af` and outside `972b811`. Regardless of its numbers:

- WP3’s 200-step/C0–C5 gate is not closed;
- WP4’s five-seed smoke and process/monitor records are not closed;
- the harness does not implement the frozen protocol’s median/p90/p95/regression-count/full-state-hash requirements;
- the `ebbd1af` full-state companion uses the wrong 128+gen protocol (the post-snapshot 127+1 fix came later, §5.3);
- no RM/CA/EA/DA sign-off exists for WP5;
- the run was launched only 14 seconds after the protocol freeze and before any gate review.

Therefore its output cannot be used for `SYSTEM_GATE_SUPPORTED`. The gate script was nevertheless run on it (H0), producing the forbidden string. The parent chain must quarantine this completed artifact and the gate artifact, close the gates, fix the harness, freeze a new protocol, and run a **new** 50-seed set (new seeds, not `20265202–20265251`) after five-role review.

### 5.3 The gate artifact was nevertheless produced

At **01:57:01**, `gdn340m_gate_20261209_015559.json` was written with `verdict: "SYSTEM_GATE_SUPPORTED"` (H0). It used the completed 50-seed artifact and a post-snapshot 5-seed full-state artifact `gdn340m_full_state_wp5_20261209_015559.json` (seeds `20265302–20265306`, 262,306 B, SHA256 `132362752fee83b90a0a24c3f9357146ae47f0e8d8bb8ddb18d19bc88ecd0f91`). The full-state script was edited in the worktree at ~01:56 to use 127+1 (`p8_gdn340m_full_state.py:150-151` in the working tree now uses `prompt[:, :-1]` and `prompt[0,-1]`), so that new full-state run is protocol-aligned; the edit is uncommitted and is not in the WP2–WP4 manifest. The gate still lacks WP3/WP4 closure, five-role sign-off, and harness compliance. Quarantine the gate artifact and the post-snapshot full-state artifact until a proper WP5 review.

A separate untracked `reviews/rm_phase_iii_wp5_monitor_20261209.md` (01:58:18) signs the **runtime/process** of the 50-seed run `PASS`. That is a process-monitor record, not a WP5 gate sign and not evidence that WP3/WP4 are closed. It must not be cited as `SYSTEM_GATE_SUPPORTED` support.

For timing: the `SYSTEM_GATE_SUPPORTED` gate artifact was written at **01:57:01**, while the post-snapshot 200-step stress artifact `gdn340m_graph_stress_20261209_015906.json` (schema `phase_iii_gdn340m_graph_stress_v1`, `n_steps=200`, `pass=true`, pointer stable) was written at **01:59:06** — about two minutes **after** the gate. The gate therefore preceded even the post-snapshot remediation of WP3 H2. The stress artifact is not in `ebbd1af` and cannot retroactively validate the gate.

---

## 6. Forbidden wording until the conditions in §7 close

1. Any sentence presenting **`3.04x`** as a gate, confirmatory, cross-model, or system-level result. Say “10-seed pilot, exploratory only; not a gate result.”
2. Any composition such as “`3.04x` on top of `4.774x`,” “`4.774x` reproduced on GDN-340M,” or multiplying with Phase I `1.809x`/`1.03x`.
3. Any **`SYSTEM_GATE_SUPPORTED`** string for GDN-340M, including `gdn340m_gate_20261209_015559.json` (H0), which must be quarantined and must not be merged or cited.
4. “WP1/WP3/WP4 gate passed” at `ebbd1af`. WP1 is post-snapshot-closed at `972b811`; WP3/WP4 are not.
5. “Aligned 127+1 full-state” for `gdn340m_full_state_20261209_013804.json`; it is 128-token prefill + generated token.
6. “All four arms numerically equivalent” or “baseline and fused are identical.” Token sequences agree 160/160, but first-logit SHA and state chains differ on the seeds listed in H5.
7. “Canonical prefill validated” at `ebbd1af`; oracle parity exists only in `972b811`.
8. “Graph vs two-pass correctness.” Graph correctness is against fused-conv eager; baseline-vs-fused drift is disclosed separately.
9. “`exit_code=0`” or “all green” as evidence that the four-arm run passed; the harness hardcodes 0 and does not gate finiteness/pointer stability (M6).

---

## 7. Conditions for upgrade

**Blocking (WP2–WP4 cannot be signed without these):**

| ID | Condition | Closes |
|---|---|---|
| **C1** | Quarantine the completed 50-seed run (`gdn340m_confirmatory_50seed_20261209_014959.json`), the post-snapshot `gdn340m_full_state_wp5_20261209_015559.json`, and the `gdn340m_gate_20261209_015559.json` (`SYSTEM_GATE_SUPPORTED`); do not cite them or run `p8_gdn340m_gate.py` on them. If a confirmatory run is desired, use a new seed set after C2–C10 and five-role review. | H0, H1, M4 |
| **C2** | Complete WP3 200-step finite-state stress on a fresh arena and C0–C5 isolation; record a new artifact + manifest entry. | H2 |
| **C3** | Fix the full-state path to 127+1 and re-run 5 seeds with a fresh pre-registered set; the already-used `20265302–20265306` belong to the quarantined post-snapshot gate run. Alternatively, relabel the `ebbd1af` artifact as legacy 128+gen and add a separate aligned run. | H3 |
| **C4** | Add baseline-vs-fused disclosure: first-step logit rel-L2/max-abs, top-1, token agreement, and state-chain divergence per seed, including the 5/10, 7/10, 0/10, and 160/160 counts in H5. | H5 |
| **C5** | Fix the timing harness: preallocated static token for all arms, device argmax + D2D `copy_`, no `.item()`/tensor creation inside the timed region; report conventional median, p90/p95, regression count, and unsorted samples. | M2 |
| **C6** | Add explicit pilot metadata: `study_type: pilot`, `gate_eligible: false`, `confirmatory: false`, `not_composable_with: ["P6-v5 4.774x", "Phase I 1.809x"]`; no doc/review may cite `3.04x` as a gate. | M1 |
| **C7** | Add the WP4 five-seed four-arm smoke and RM process/log/monitor records (temperature, RSS, heartbeat, `argv`, OS exit), or amend WP4 in a pre-registered protocol note. | H4 |
| **C8** | Add the canonical-prefill script SHA (canonical LF + worktree CRLF), adapter SHA, `argv`, `started_utc`, and `code_state` to the WP2–WP4 manifest/provenance; replace `latest()` with explicit run paths. | M3 |
| **C9** | Make arena smoke `pass` include `logits_cmp_vs_dict`/`state_match_vs_dict`. | M5 |
| **C10** | Make the four-arm harness fail-closed: exit code must reflect `correctness_graph_vs_conv_all`, `all_finite` (logits and 24 layers), and all-arm `pointer_stable`; no hardcoded 0. | M6 |

**Upgrade rule**: C1–C10 closed, no `3.04x`/GDN `SYSTEM_GATE_SUPPORTED`/composition wording, and the pilot explicitly labeled exploratory → RM can **SIGN WP2–WP4 as a pilot/fairness stage** (not a confirmatory gate). WP5 still requires a new pre-registered 50-seed run with its own five-role chain. If any 50-seed result is cited as confirmatory, or `SYSTEM_GATE_SUPPORTED` appears for GDN-340M before WP5 closure, the verdict remains **WITHHOLD**.

---

## 8. Overall

The requested `ebbd1af` commit is **topic-clean**: it does not run a 50-seed confirmatory experiment, does not claim `SYSTEM_GATE_SUPPORTED` for GDN-340M, does not change the paper/status/ledger, and does not modify any v1.9 artifact. The checkpoint is real (SHA/size/geometry verified), graph-vs-fused-conv full-state is exact 5/5 at steps 1/2/4/8/16, the four pilot arms start from the same canonical summary digest, and `3.04x` is not composed with E4 `4.774x` or Phase I `1.809x` in any doc/review.

Nevertheless, **WP2–WP4 cannot be signed**:

- WP3’s pre-registered 200-step/C0–C5 gate is absent (H2);
- WP4’s five-seed smoke and RM process/log/monitor records are absent (H4);
- the full-state artifact is mislabeled as 127+1 when it is 128+generated-token (H3);
- baseline-vs-fused logit/state drift is undisclosed (H5);
- the pilot is not explicitly gate-ineligible (M1) and its timing harness is not WP5-grade (M2);
- provenance omits the canonical-prefill script (M3);
- the four-arm harness is fail-open on exit code/finiteness/pointer (M6);
- a **50-seed confirmatory run was launched before the gates closed and completed at 01:55:47** (H1), and at 01:57:01 a post-snapshot gate artifact already emitted the forbidden GDN `SYSTEM_GATE_SUPPORTED` (H0, M4).

**RM sign-off: Phase III WP2–WP4 — WITHHOLD.** The 10-seed pilot may be retained only as exploratory harness/variance evidence under C1–C3/C6; it is not a WP4 closure and `3.04x` is not a gate result. The completed 50-seed run (`3.0499 [2.9692, 3.1441]`), the post-snapshot full-state run, and the `SYSTEM_GATE_SUPPORTED` gate artifact must be quarantined and must not be used for any system-gate claim; a new run with new seeds is required after the gates close.
