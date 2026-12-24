# RM Red-Line / Topic-Drift Audit — Phase III WP0/WP1 (GDN-340M)

**Role**: Red-line / Topic-Drift Monitor (RM)
**Date**: 2026-12-09 (local, UTC+08:00)
**Branch**: `phase-iii-gdn340m`; HEAD `cc309e7ee54e0af5fb1f3080b64958b6ac8e7faa`; baseline v1.9 = `ba7ef977240872fb49882d55ab48106b2dae6850`
**Scope**: `PHASE_III_GDN340M_PROTOCOL.md`; `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md`; `PHASE_III_CROSS_MODEL_PLAIN_LANGUAGE.md`; `triadic-gdn-inference/results/phase_iii/gdn340m_wp0_geometry_20261209_012936.json`; `triadic-gdn-inference/results/phase_iii/gdn340m_canonical_prefill_20261209_012830.json`; `triadic-gdn-inference/results/manifests/phase_iii_gdn340m_wp01_manifest.json` + provenance; `scripts/p8_gdn340m_wp0_geometry.py`; `scripts/p8_gdn340m_canonical_prefill.py`; `scripts/build_phase_iii_wp01_manifest.py`; adapter lines `gdn340m_adapter.py:619-695, 698-782, 975-1030`.
**Read-only**: no source, artifact, manifest, or signed report was modified. Snapshot: `git status` showed no tracked changes; untracked WP2/WP3 files appeared during the audit (§3, F8) and are excluded.

**Verdict**: **CONDITIONAL** — the six red-line/topic-drift checks pass, but WP1 is **not closed**. The commit claims “four arm initial states identical” while the artifact’s `arm_initial_state_match: true` is computed over three sessions, and the plan/plain-language WP1 requirement to compare the canonical prefill against the official FLA/reference oracle was dropped from the protocol gate and not performed. No paper or v1.9 artifact was touched, and no performance/cross-model/system-gate claim was made.

**RM sign-off: Phase III WP0/WP1 red-line + topic-drift — CONDITIONAL** (conditions C1–C6; see §6).

---

## 1. Audit object and integrity snapshot

| Item | Value |
|---|---|
| Branch / HEAD | `phase-iii-gdn340m` / `cc309e7` (commit date 2026-12-09 01:30:38 +0800) |
| v1.9 dereference | `ba7ef977240872fb49882d55ab48106b2dae6850` |
| Diff v1.9 → HEAD | **10 paths, all `A` (adds), 0 modified** — 2 plan docs, protocol, 4 phase_iii results/manifests, 3 scripts |
| WP0 artifact | `gdn340m_wp0_geometry_20261209_012936.json`, 227,732 B, SHA256 `468e4ba9f4b959ff51af944a1accbc752d9b00c3d1c6b207d71f88311baed12d` |
| WP1 artifact | `gdn340m_canonical_prefill_20261209_012830.json`, 51,529 B, SHA256 `c6c0dccbdcd555a13ff714e4dfdd4a67d6610fd8f179bee16ad267a97a89b6a0` |
| Protocol | `PHASE_III_GDN340M_PROTOCOL.md`, 3,384 B, SHA256 `fc3fbc0226ca4cbe899bdf07c22990c7e52869fb3c3a708b514ca22843e2396d` |
| Manifest | 6/6 entries verified by independent `Get-FileHash`; all SHA256 and byte counts match |
| Golden artifacts | `results/correctness/golden_manifest.json`: 28/28 entries verified by loading each `.pt` and recomputing the manifest’s `o_sha256`/`S_sha256` on float32 tensor bytes; 0 mismatches |
| Checkpoint | `checkpoints/gdn340m/model.safetensors`, 1,598,174,184 B, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` — independently recomputed and equal to protocol §1 |
| Config / tokenizer | config SHA256 `23021837b63827e9271df78b773232572ea375bbddceb8315e1b494fb5283b77`; tokenizer SHA256 `1d5b9634c23bdd4540f633d327120e1fa4b57a2a723a56d7a92debfc4d15c061` — both independently recomputed and match WP0 |

**Untracked at end of audit** (mtime 01:33–01:40): `src/models/gdn340m_arena.py`; `scripts/p8_gdn340m_arena_smoke.py`, `p8_gdn340m_full_state.py`, `p8_gdn340m_four_arm.py`; `results/phase_iii/gdn340m_arena_smoke_20261209_013617.json`, `gdn340m_full_state_20261209_013804.json`. These are WP2/WP3/WP4 work, are not in `cc309e7`, and are not evidence for this WP0/WP1 verdict.

---

## 2. The six requested checks

| # | Check | Result | Basis |
|---|---|---|---|
| 1 | Stays within Phase III plan: no 50-seed timing, no cross-model claim, no paper change, no v1.9 artifact modification | **PASS** | One 128-token prefill, seed `20265001`; no decode timing; `git diff v1.9^{} HEAD` = 10 adds, 0 modifications; 28/28 golden tensor hashes match; no `paper/` or `submission/` path in diff |
| 2 | Canonical prefill is a fairness fix, not a performance claim; prefill timing excluded from decode TPOT | **PASS with caveat** | Protocol `:29-42`; plan `:102-113, 168`; artifact `canonical_prefill.elapsed_s=9.6338`, no TPOT/decode timing. Caveat: the 9.63 s is an unlabeled stepwise-FP32 prefill wall time in JSON and must never be compared to chunk prefill or used in TPOT |
| 3 | GDN-340M is a real checkpoint; no synthetic width substitution | **PASS** | Independent safetensors header: 459 tensors, 24 layers, `model.embeddings.weight (32000,1024)`, `lm_head.weight (32000,1024)`, `layers.0.attn.q_proj.weight (1024,1024)`, `layers.0.attn.k_conv1d.weight (1024,1,4)`, `layers.0.mlp.gate_proj.weight (2816,1024)`, `layers.23.attn.o_norm.weight (256,)`; `load_gdn340m` hard-fails on missing/unexpected keys (`gdn340m_adapter.py:528-555`) |
| 4 | D=256 SMEM limitation disclosed; stepwise reference prefill is a legitimate first path, not a hidden optimization | **PASS** | Protocol `:29`; plan `:93-100` (Path A recommended); plain doc `:58, 103`; adapter comment `:725-731`; prior measured failure `results/end_to_end/phase1_profile_g1.log:15` (`Required 132612 > 101376`). Canonical path uses official FLA `naive_recurrent_triadic_gdn` in FP32 (`gdn340m_adapter.py:686-690`), not a custom fast path |
| 5 | Claim boundary: no `SYSTEM_GATE_SUPPORTED` for GDN-340M; no composition with E4 4.774× or Phase I 1.809× | **PASS** | Plan `:27, 334-339`; plain doc `:15, 179, 199, 209-214`; no GDN-340M speedup or gate string asserted; no composition |
| 6 | Any red-line or topic-drift issue | **No PAPER_DRAFT red-line violation; two evidence-integrity findings** | F1/F2 below. No paper change, no new performance claim, no checkpoint-count claim |

**Net**: the scientific direction and claim boundary are clean; the problems are in WP1 gate evidence and its representation (F1/F2), plus process evidence (F3/F4).

---

## 3. Findings

### F1 (HIGH) — “Four arm initial states identical” is not supported; the artifact has three sessions

**Claim under audit**

- Commit `cc309e7` body: “**four arm initial states identical**; peak 1690 MiB”.
- Artifact `gdn340m_canonical_prefill_20261209_012830.json:2029` `arm_initial_state_match: true`; `:2034` `pass: true`.
- Pre-registered gate `PHASE_III_GDN340M_PROTOCOL.md:61-64`: “Create four independent sessions/arenas … require all four state hashes equal the canonical hash”; `:71`: “Four arm initial state hashes are identical.”

**What the artifact actually contains**

- `:644-2028` has exactly three keys: `two_pass` (`:645`), `fused` (`:1106`), `reference` (`:1567`). There is no `graph`, `fused_conv`, `A2`, or `A3` entry. Counting the canonical cache itself as a fourth state does not satisfy the protocol: it is the source, not an independent session/arena.
- `scripts/p8_gdn340m_canonical_prefill.py:32` `ARMS = ("two_pass", "fused", "reference")`; the loop at `:157-166` creates one `GDN340MSession` per entry and deep-copies the same cache.
- The `reference` entry is a session with `decode_mode="reference"` (the adapter’s naive recurrence), **not** the official FLA oracle (`FLAReferenceSession`, `gdn340m_adapter.py:975-994`) and **not** arm A3.

**Impact**

- The fairness property is demonstrated for the two decode modes and a reference-mode session, not for the four named arms A0–A3. A2 (fused+conv eager) and A3 (graph) are not initialized at all.
- The JSON’s `pass: true` is computed only from `deterministic and arm_match and all_finite` (`p8_gdn340m_canonical_prefill.py:206`); because `ARMS` omits A2/A3, the self-declared pass is weaker than the protocol gate it is being cited against.
- This is a claim-integrity defect in a permanent commit message, not merely a documentation nit.

**Fix (C1)**

1. Preferred: add the fourth (graph/A3) session/arena initialization check and a new immutable WP1 artifact + manifest entry; re-run is ~22 s.
2. Or amend protocol §3.5/§3.6 to state explicitly that A2/A3 share the fused decode mode and their initialization is deferred to WP2, then add a correction note to the commit/status record. Do not repeat “four arm” until one of these is done.

---

### F2 (HIGH) — Plan-required oracle parity was dropped from the WP1 gate and not performed

**Requirement**

- `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:203`: “Compare final full logits, 24 recurrent states and conv histories against official/reference on 1–3 prompts.”
- `:206`: “logits/state within **pre-registered tolerances**; all finite.”
- `PHASE_III_CROSS_MODEL_PLAIN_LANGUAGE.md:163`: “和 reference 对 logits、24 层 S、conv_hist” (compare logits, 24-layer S, conv_hist against reference).

**What was executed**

- `PHASE_III_GDN340M_PROTOCOL.md:67-73` defines the WP1 exit gate as geometry, two-run determinism, four-arm hash equality, and finiteness. It **omits** oracle comparison and omits any tolerance. The protocol therefore silently weakens the plan gate.
- The artifact’s `canonical_prefill` block (`:167-193`) records only `logits_sha256`, `state_sha256`, per-layer hashes, and a `determinism` block. There is no oracle logits/state comparison and no rel-L2/max-abs/tolerance.
- `determinism` (`:639-642`) is two sequential calls in the **same process** (`p8_gdn340m_canonical_prefill.py:147-155`); no second process/PID is recorded.
- The `arm_initial_states.reference` hash is identical to the canonical hash **by construction** (deep copy at `:160`), so it is not oracle evidence and must not be read as such.

**Impact**

- WP1 establishes that the canonical state is deterministic and copied consistently; it does **not** establish that the state is correct relative to the official model. All arms could share the same wrong state, and the WP3 graph-vs-eager correctness check (same kernels/state) would still pass.
- The plan’s WP1 exit gate is unmet. The artifact is honest about what it measured, but the protocol’s gate is weaker than the plan, and the commit/status language does not flag parity as pending.

**Fix (C2)**

- Run one prompt (plan target: 1–3; X1 uses 3) comparing canonical vs `FLAReferenceSession` / official FLA `fused_recurrent` (`gdn340m_adapter.py:975-994`): full logits `[1,L,32000]`, all 24 S `[1,4,256,256]`, all 24 conv_hist; pre-register rel-L2/max-abs tolerance before the run; record per-layer and aggregate results in a new artifact and manifest entry. The disclosed CPU official shim is acceptable if the GPU official path cannot run at D=256; label it.
- Add a fresh-process determinism check, or relabel the current result “same-process repeat” and add a cross-process check.
- Do not label WP1 “PASS” in status docs until C2 is closed.

---

### F3 (MEDIUM) — WP0 CPU/meta test gate has no execution evidence

- Protocol `:23`: “CPU/meta mapping tests pass; no GPU long run.” Plan `:197`: “CPU/meta tests pass.”
- WP0 JSON has geometry/mapping/environment fields but **no pytest command, log, exit code, or test summary**; `p8_gdn340m_wp0_geometry.py` does not invoke pytest.
- Tests exist and target exactly this gate: `tests/test_gdn340m_adapter.py:113-189` (`test_real_ckpt_mapping_plan_complete`, `test_author_meta_module_shapes_match_table`, 3072/1024/256/2816 assertions at `:169-172`), but there is no record they were run for WP0.
- **Impact**: low scientific risk (the mapping report is derived from the real checkpoint and is internally consistent: 459 source, 435 mapped, 24 DROP, 24 BRIDGE, 72 target-only), but the explicit gate is unevidenced. **Fix (C3)**: run `pytest tests/test_gdn340m_adapter.py -q` (CPU) and record the log path/exit code in the manifest or WP0 sidecar.

---

### F4 (MEDIUM) — No protocol SHA256 freeze sidecar; pre-registration order is only inferable from mtime

- Plan deliverable `:323`: “`PHASE_III_GDN340M_PROTOCOL.md` + SHA256 freeze sidecar.”
- No standalone freeze sidecar was found (only the post-run manifest/provenance). The provenance records protocol SHA `fc3fbc…` but was created 17:30:08Z, **after** the WP1 run (17:28:30–54Z).
- Protocol mtime 01:26:32 vs run start 01:28:30 (~2 min before) is consistent with pre-registration, but protocol, scripts, and results all landed in the same commit `cc309e7` (01:30:38), so git cannot independently prove freeze-before-run.
- **Impact**: the claim “pre-registered before code smoke” (`PHASE_III_GDN340M_PROTOCOL.md:3`) rests on filesystem mtime and the manifest, not a committed pre-run freeze record. For a repo whose P6 gates depend on freeze timestamps, this is a process gap. **Fix (C4)**: add a freeze sidecar (protocol SHA, UTC timestamp, git parent) for future WPs and commit it before the run; for this run, record the mtime + manifest as the evidence trail.

---

### F5 (LOW) — Provenance hygiene

- `run_id` is `20261209_012854` but the filename is `..._012830.json`; `generated_utc` is 17:28:54Z (end of run), with no `started_utc`. The filename encodes script start, the JSON encodes object creation.
- `environment.git_head` / provenance `git_head` is `c35ec74` (parent), not `cc309e7`; the scripts are identified only by manifest SHA. This is expected for a pre-commit run but should be labeled “uncommitted code” rather than a git head alone.
- WP0 JSON was generated 17:29:44Z, **after** WP1 17:28:54Z, although the protocol lists WP0 before WP1. WP1 independently re-derives and asserts geometry (`p8_gdn340m_canonical_prefill.py:127-136`), so this is a documentation inconsistency, not a gate failure.
- Neither artifact records `argv`/exact command; the manifest records paths and hashes but not the invocation.
- `build_phase_iii_wp01_manifest.py:11` hardcodes `ROOT = Path(r"D:\experiment-tzh")`, and `latest()` (`:20-24`) selects by filename sort, not by an explicit run ID; rebuilding after a new run silently changes which artifact the manifest describes. The builder’s own SHA is not in the manifest.
- **Fix (C5)**: add `started_utc`, `argv`, and a `code_state` field (`uncommitted` + script SHAs) to future run artifacts; align run_id and filename; take explicit run paths in the manifest builder and record the builder SHA.

---

### F6 (LOW) — Canonical prefill is duplicated adapter code; JSON omits the SMEM reason; “reference” is overloaded

- `p8_gdn340m_canonical_prefill.py:79-104` duplicates the fallback loop in `GDN340MSession.prefill` (`gdn340m_adapter.py:732-756`) instead of exposing one `prefill(mode="reference")` path. A future adapter edit can silently diverge; no test pins equality.
- `decode_mode_independent: true` is true by construction for this copy, but there is no regression test that a fused/two-pass session cannot alter it.
- The WP1 JSON records `implementation: stepwise_reference_fp32` and `kernel: naive_recurrent_triadic_gdn` but not **why** (SMEM 132,612 B > 101,376 B). A reader of the JSON alone could mistake it for a chosen optimization. The protocol/plan disclose it; add a `chunk_prefill_unavailable_reason`/`smem_required_bytes` field.
- `reference` is used for (a) the adapter decode mode, (b) the artifact arm, and (c) the official oracle in the plan. Disambiguate in future artifacts (`oracle_fla` vs `reference_mode`).
- **Fix (C5)**: factor the canonical loop into the adapter with an explicit mode; add a unit test; add the SMEM reason to the artifact; rename the oracle field.

---

### F7 (LOW) — Plain-language v5 summary omits the signed 49/50 baseline caveat

- `PHASE_III_CROSS_MODEL_PLAIN_LANGUAGE.md:11` says “50/50 correctness”; `:28` correctly scopes graph-vs-own-eager to 50/50. It does not state the signed v5 caveat from `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:46`: baseline-vs-optimized token agreement is **49/50 exact**, one seed **8/16** (min 0.5), first-step logits max rel-L2 **1.01e-2** on 8/50.
- **Impact**: a reader could take “50/50 correctness” as blanket baseline parity. This is a v5 restatement issue in a new planning doc, not a WP0/WP1 evidence defect. **Fix (C6)**: add “graph-vs-own-eager 50/50; baseline token agreement 49/50 (one seed 8/16); first-step logits nonzero on 8/50, max rel-L2 ~1.01e-2” to the v5 summary.

---

### F8 (INFO) — Untracked WP2/WP3/WP4 files appeared during the audit; not WP1 evidence

- During the audit, the worktree gained untracked files absent from `cc309e7`: `src/models/gdn340m_arena.py` (mtime 01:33–01:39), `scripts/p8_gdn340m_arena_smoke.py` (01:35:48), `p8_gdn340m_full_state.py` (01:37:26), `p8_gdn340m_four_arm.py` (01:39:40), and results `gdn340m_arena_smoke_20261209_013617.json` (01:36:39), `gdn340m_full_state_20261209_013804.json` (01:38:52). The arena smoke imports `canonical_prefill`; the four-arm/full-state scripts target later WPs.
- They may eventually close F1 (fourth-arm initialization) or support the WP3 full-state gate, but they are **not** part of the audited WP0/WP1 commit and must not be cited as such without a new immutable run/artifact and review. They do not by themselves satisfy F2 unless they explicitly compare against `FLAReferenceSession`/official FLA with pre-registered tolerances. Conversely, their existence does not retroactively validate the commit message’s “four arm” claim.

---

## 4. What is actually established (exact permitted wording)

**WP0** — The real GDN-340M checkpoint was loaded and frozen: `model.safetensors` 1,598,174,184 B, SHA256 `57845cde…e41551`; config SHA256 `23021837…283b77`; tokenizer SHA256 `1d5b9634…15c061`; geometry derived from the loaded modules is H=4, E=1, D=256, C=3072, conv_size=4, 24 layers, qkv_sizes [1024,1024,1024], qkv_proj_out 3072, with **zero mismatches**; `use_short_conv=true`, `tie_word_embeddings=false`; the mapping report covers **459** source tensors (**435** mapped, **24** DROP, **24** BRIDGE, **72** target-only). CPU/meta pytest evidence is not yet recorded.

**WP1 (fairness smoke, not a validated prefill)** — One arm-independent stepwise FP32 canonical prefill was computed for a fixed 128-token prompt (seed `20265001`; token SHA256 `67101a1e…a53268`): logits `[1,128,32000]` SHA256 `a86bbf38…3faa2`; combined 24-layer state SHA256 `9e40d162…403ee`; all 24 S `[1,4,1,256,256]` FP32 and hist `[1,3,3072]` finite; a second same-process call reproduced both hashes; three initialized sessions (`two_pass`, `fused`, `reference`) report the same state SHA; peak allocated memory **1690 MiB**; prefill wall time **9.63 s** recorded separately. No decode TPOT was measured. The canonical state has **not** been compared to the official FLA oracle, and the fourth (graph/fused+conv) arm initialization is **not** in the artifact; therefore WP1 is **not closed**.

**Scope of this result**: setup/fairness only; single checkpoint, single GPU, FP32 prefill, no timing, no speedup, no cross-model transfer, no system gate.

---

## 5. Forbidden wording until conditions close

1. “**Four arm initial states identical**” — only three session entries exist; use “two decode modes plus reference-mode session share the canonical state; A2/A3 initialization pending.”
2. “**Canonical prefill validated / matches reference**” — no oracle comparison exists; say “deterministic same-process repeat; oracle parity pending.”
3. “**WP1 PASS**” in status/traceability docs — say “WP1 fairness smoke complete; parity + fourth-arm gate pending.”
4. Any GDN-340M **speedup** or composition with E4 4.774×/4.838× or Phase I 1.809×/1.03×.
5. Any `SYSTEM_GATE_SUPPORTED` for GDN-340M (WP5 decides; the current red-line amendment is Phase II/E4-scoped and would need a new amendment for a Phase III claim).
6. Presenting the 9.63 s stepwise-FP32 prefill as a chunk-prefill performance result, or including it in decode TPOT.
7. “Kestrel replication” or “runtime transfers across checkpoints” on the basis of WP0/WP1.

---

## 6. Conditions for SIGN

| ID | Condition | Closes |
|---|---|---|
| **C1** | Add the missing A2 (fused+conv) and A3 (graph) arm initialization checks in a new artifact (at minimum a named graph/A3 entry), **or** amend protocol §3.5/§3.6 with a written rationale that A2/A3 share the fused initial state and are initialized in WP2, plus a correction note to the commit/status record; stop using “four arm” until done. | F1 |
| **C2** | Run oracle parity on 1–3 prompts against `FLAReferenceSession`/official FLA: full logits, 24 S, 24 conv_hist; pre-register rel-L2/max-abs tolerance before the run; new artifact + manifest entry; add fresh-process determinism or relabel. Do not start WP4/WP5 timing before this. | F2 |
| **C3** | Record WP0 CPU/meta pytest execution (command, log path, exit code) in the manifest or a WP0 sidecar. | F3 |
| **C4** | Add a protocol SHA256 freeze sidecar with UTC timestamp and parent commit; commit it before the run for future WPs. For this run, record mtime + manifest as the evidence trail. | F4 |
| **C5** | Provenance/code hygiene: `started_utc` + `argv` + `code_state`; align run_id/filename; factor/deduplicate the canonical prefill and add a unit test; add SMEM reason and disambiguate `reference` vs `oracle`. | F5, F6 |
| **C6** | Add the v5 49/50 baseline caveat to the plain-language summary; update `reviews/PHASE_III_CROSS_MODEL_BLOCKERS.md` (or the existing `P6_CROSS_MODEL_RUNTIME_BLOCKERS_20261208.md`) with WP0/WP1 outcomes. | F7, plan deliverable |

**Upgrade rule**: C1–C4 closed (C2 includes oracle parity), C5/C6 same-pass → **SIGN** for WP0/WP1 as a fairness/setup stage. A narrower sign covering only the fairness fix before parity is possible only if WP1 is explicitly labeled “parity-pending”; it is not a full WP1 closure. If any status/paper text repeats “four arm” or “validated prefill” without C1/C2, or if WP4/WP5 timing starts before C2, the verdict is **WITHHOLD**.

---

## 7. Topic-drift assessment

- **Within plan**: WP0/WP1 are exactly the pre-registered pre-timing work (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:190-206`; protocol §2–§3). No 50-seed timing, no decode timing, no Kestrel work, no paper edit.
- **No performance drift**: the only new timing is the disclosed 9.63 s FP32 prefill; the artifact has no TPOT, no speedup, no gate string. The plan’s non-goal “making the E4 number larger” is respected.
- **No claim drift**: the docs repeatedly forbid composition and premature gate language (`plain:15, 209-214`; `plan:334-339`). The only overstatement is local (“four arm” in the commit; F1), plus the v5 shorthand (F7).
- **Forward boundary**: a future GDN-340M `SYSTEM_GATE_SUPPORTED` would need (a) WP5’s pre-registered CI lower >1.2 + correctness/full-state, and (b) a **new red-line amendment** — the current `PAPER_DRAFT.md:7` amendment is explicitly Phase II/E4-scoped (“No other Phase II system-gate claims”). Do not let the existing paper’s `CROSS_MODEL_REPLICATED` bottleneck-structure claim (adapter/session-level, E30/n=6) be conflated with Phase III runtime transfer.

---

## 8. Overall

The six red-line/topic-drift checks pass: the work is confined to WP0/WP1, uses the real 1.598 GB GDN-340M checkpoint (SHA independently verified; 459 tensors, 24 layers, D=256), discloses the 132,612 B > 101,376 B SM86 limit, uses the official FLA naive recurrence in FP32 as a legitimate first-path canonical prefill, excludes prefill from decode TPOT, makes no performance/cross-model/system-gate claim, and modifies neither the paper nor any v1.9 artifact (28/28 golden tensor hashes match).

I nevertheless sign **CONDITIONALLY** because WP1’s own gate is not met as written: the artifact initializes **three** sessions, not the four named arms, while the commit claims “four arm initial states identical”; and the plan/plain-language requirement to compare the canonical prefill against the official FLA oracle (with pre-registered tolerances) was removed from the protocol gate and never executed. Those are fixable without a new scientific direction: a ~22 s fourth-arm re-run and one oracle-parity prompt (plus a tolerance pre-registration) would close the substantive gaps; the remaining items are provenance/test-log hygiene.

**RM sign-off: Phase III WP0/WP1 red-line + topic-drift — CONDITIONAL.**

---

## 9. RM re-check — closure at `972b811` (2026-12-09, ~01:52 local)

**Closure verdict: CONDITIONAL** — C1 and C3 are closed; C4 is content-closed but its sidecar timestamp is post-run; C2 is closed for logits but still open for the 24 recurrent states and conv histories. No committed system-gate claim or paper/status performance claim is made in HEAD; the only new performance figure is the WP4 10-seed pilot, which is kept exploratory in R6.

### 9.1 Condition-by-condition

| Condition | Status | Exact evidence |
|---|---|---|
| **C1** four named arms | **CLOSED** | `gdn340m_canonical_prefill_20261209_014428.json` has exactly `baseline_two_pass`, `fused_eager`, `fused_conv_eager`, `graph_fused_conv`; all four `combined_state_sha256` = `9e40d162920b38f15ff64c34ac67821998cc1818c3f515875d2ac493c49403ee` = canonical; all four `layer_hashes` equal canonical (verified field-by-field); `arm_initial_state_match: true` (`:2498`), `pass: true` (`:2503`), `all_finite: true`, peak 1713 MiB, exit 0. The script now builds each arm through `GDN340MArenaSession` (`p8_gdn340m_canonical_prefill.py`, diff cc309e7→972b811). |
| **C2** oracle parity | **PARTIAL — logits closed; S/conv open** | `gdn340m_oracle_parity_20261209_014502.json`: 32-token prompt, tolerance `max_positional_rel_l2=1e-2`, `top1_agree=true`; measured max positional rel-L2 **1.8317202830075985e-06**, mean 5.3745e-07, top-1 true, `pass=true`, exit 0. However `ours` contains only `logits_sha256` + shape; `fla` contains `n_states:24` and `state_shapes` but **no state values or hashes**; there is no 24-layer S or conv_hist comparison. |
| **C3** WP0 pytest | **CLOSED** | `gdn340m_wp0_pytest.log`: `20 passed in 9.12s`; `tests/test_gdn340m_adapter.py` contains exactly 20 `def test_` functions, including the real-checkpoint mapping and meta-shape tests. Manifest v2 pins the log at SHA256 `6c7fed4c61c0c772bad2c216725dfaa6d6e0cdcda68105ffd86981a722e3cda5`. |
| **C4** protocol freeze | **CONTENT-CLOSED; TIMESTAMP CAVEAT** | `PHASE_III_GDN340M_PROTOCOL.md.sha256`: protocol SHA `3e974a92ad44e14a108b99640420b765fc6d736886903020fa122786647c5a8d` matches the current protocol; `canonical_prefill_sha256=bdec8f5248759e1750d78c8d8b9d66fcff5e87aae9827ed18977aa1820d32078` matches the script; `frozen_utc=2026-12-08T17:45:50Z`. Protocol mtime is 01:44:21, **7 s before** the canonical run start 01:44:28, so the gate content was in place pre-run. But the sidecar timestamp 17:45:50Z is **after** the canonical artifact (`generated_utc=17:44:54Z`) and the oracle run (`run_id=20261209_014522`, 17:45:22Z), so it is a post-run attestation, not a pre-run freeze; it also has no `parent_commit` field. |
| **Manifest v2** | **CLOSED** | 10/10 entries independently re-hashed; all SHA256 and byte counts match. |
| **No paper / v1.9 change** | **PASS** | `git diff v1.9^{} 972b811` contains only Phase III additions; no `paper/`, `submission/`, `PAPER_DRAFT.md`, `RESEARCH_STATUS.md`, `EXPERIMENT_LOG.md`, or `FINAL_STATUS.md` path. 28/28 golden tensor hashes still match; checkpoint SHA remains `57845cde…e41551`. |
| **No system-gate claim; pilot is descriptive** | **PASS in HEAD** | No `SYSTEM_GATE_SUPPORTED`, `4.774`, `4.838`, or `1.809` in the committed Phase III JSON/manifests; commit messages for `ebbd1af` and `972b811` make no gate claim. The WP4 pilot’s 3.044x ratio is data (R6), not a gate. |

### 9.2 Residual findings

**R1 (HIGH) — C2 state/conv parity is still missing; the protocol gate was narrowed to logits.**

- Plan `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:203` still requires “Compare final full logits, 24 recurrent states and conv histories against official/reference on 1–3 prompts”; `:206` requires “logits/state within pre-registered tolerances.”
- The amended protocol gate `PHASE_III_GDN340M_PROTOCOL.md:72` requires only “max positional logits rel-L2 <= 1e-2 and top-1 agreement 100%.” It does not require state or conv parity and gives no waiver rationale.
- The oracle artifact records FLA state **shapes** (`n_states:24`, `[1,4,256,256]`) but no `ours` state hashes, no FLA state hashes, no per-layer rel-L2, and no conv_hist at all. `p8_gdn340m_oracle_parity.py:60-71` only extracts `fla_out["states"]` for shape metadata.
- `gdn340m_full_state_20261209_013804.json` shows graph-vs-fused-conv `max_S_rel_l2=0.0`, `max_C_rel_l2=0.0` on 5/5 seeds, but both arms start from the same canonical state; this is arm consistency, not oracle correctness.
- The older `g1b_cross_model_340m_cpu.json` (2026-12-01) reports `prefill_rel_l2_max=2.7594e-6` and `state_verdict=PASS` for the adapter prefill path on CPU, but it is not linked from the WP1 artifact and does not cover conv_hist. It can support an S-parity waiver only if explicitly cited and adjudicated.
- The oracle parity is also on a **32-token** prompt, while the WP1 canonical state is **128 tokens**. It is a valid pre-registered smoke, not a parity check of the exact 128-token state used by the four arms.

**R2 (MEDIUM) — The freeze sidecar is a post-run attestation, not a pre-run freeze.**

- Protocol mtime 01:44:21 is 7 s before the canonical run start 01:44:28, so the gate text was in place before the run; that is the strongest pre-registration evidence.
- `PHASE_III_GDN340M_PROTOCOL.md.sha256` says `frozen_utc=2026-12-08T17:45:50Z`, which is after the canonical artifact (`17:44:54Z`) and the oracle run (`17:45:22Z`). It cannot independently prove the protocol was not edited after seeing results; it is an attestation written before the manifest/commit.
- For WP5, write the freeze sidecar **before** launching the 50-seed run, and include `parent_commit`.

**R3 (LOW) — Oracle artifact provenance.** It has no `generated_utc` (only `run_id`), no `argv`, and no command/log path; manifest v2 pins its SHA. Add `generated_utc`, `argv`, and the FLA mode/device (`cpu`, `attn_mode="chunk"`) as explicit fields.

**R4 (LOW) — Pytest log lacks command/node IDs.** The 20-test count matches `tests/test_gdn340m_adapter.py` exactly, and the manifest pins the log, but the log itself only contains dots and `20 passed`; add the exact `pytest` command and test file to the log/provenance.

**R5 (INFO/WATCH) — Untracked WP5 work appeared during the re-audit.** At snapshot: `scripts/p8_gdn340m_gate.py` (WP5 gate derivation, 2,539 B, 01:50:14), `scripts/build_phase_iii_wp5_manifest.py`, and a **0-byte** `results/phase_iii/gdn340m_confirmatory_50seed_20261209_014959.log` (01:49:59). These are not in `972b811` and are not evidence for this closure. The gate script can emit `SYSTEM_GATE_SUPPORTED`; no gate artifact exists. If a 50-seed run has started before C2 state/conv closure, it conflicts with the stop rule `PHASE_III_GDN340M_PROTOCOL.md:88` (“Do not start 50-seed timing until WP1, WP2, WP3 gates pass”). Hold WP5 until C2a is closed and a WP5 pre-registration/freeze exists.

**R6 (INFO) — WP4 pilot is 10-seed exploratory data, not a gate.** `gdn340m_pilot_10seed_20261209_014028.json` reports `graph_fused_conv` 3.0437309902420027x, CI [2.9286351870086653, 3.179926219882053], seeds 20265102–20265111, `n_seeds=10`, `correctness_graph_vs_conv_all=true`. It has no `SYSTEM_GATE_SUPPORTED`/gate field. It is allowed WP4 pilot reporting, but must remain labeled exploratory and must not be composed with E4 4.774x/4.838x or Phase I 1.809x.

### 9.3 Updated exact permitted wording

> WP0 remains as previously signed: real GDN-340M checkpoint (`57845cde…e41551`, 1,598,174,184 B), geometry H=4/E=1/D=256/C=3072/24 layers/conv_size=4 with zero mismatches, mapping 459 source tensors (435 mapped, 24 DROP, 24 BRIDGE, 72 target-only). WP1’s fairness gate is now satisfied for all four named arms: `baseline_two_pass`, `fused_eager`, `fused_conv_eager`, and `graph_fused_conv` all report combined state SHA `9e40d162…403ee` and identical per-layer S/hist hashes to the canonical cache; 24 layers are finite; peak 1713 MiB. On a 32-token prompt, the canonical prefill’s logits match the official FLA reference with max positional rel-L2 **1.83e-6** (tolerance 1e-2) and **100%** top-1 agreement; the 28/28 v1.9 golden tensor hashes, checkpoint SHA, and paper/submission files are unchanged. This is a fairness and logits-parity smoke: the 24-layer recurrent state and conv-history parity against the oracle is **not yet evidenced**, the protocol freeze sidecar is post-run, and no decode timing, 50-seed confirmation, speedup, cross-model, or `SYSTEM_GATE_SUPPORTED` claim is made.

### 9.4 Conditions for final SIGN

| ID | Condition |
|---|---|
| **C2a (blocking)** | Compare all 24 S `[1,4,256,256]` and all 24 conv_hist against `FLAReferenceSession`/official FLA with a pre-registered tolerance, or add a written waiver that explicitly links `g1b_cross_model_340m_cpu.json` for S and addresses conv_hist. Record the comparison in a new immutable artifact + manifest entry. |
| **C2b (blocking WP5)** | Do not start or claim the 50-seed confirmatory run until C2a is closed and a WP5 protocol/seed-list/freeze exists. The 10-seed pilot is not a substitute. |
| **C4b (process)** | For WP5 and later, write the freeze sidecar before launch, with `frozen_utc` preceding the run start and a `parent_commit`; keep the current post-run attestation as historical evidence only. |
| **R3/R4 (same-pass)** | Add `generated_utc`/`argv`/FLA mode to the oracle artifact and the exact pytest command/test path to the WP0 log/provenance. |

**Closure sign-off: CONDITIONAL.** C1 and C3 are closed; C4’s content is in place but its sidecar is post-run; C2 is logits-closed and state/conv-open. Upgrade to **SIGN** when C2a is closed or formally waived, with C4b applied to WP5. If a `SYSTEM_GATE_SUPPORTED` claim, paper text, or WP5 confirmation is issued on the basis of the 10-seed pilot or before C2a, the correct verdict is **WITHHOLD**.

**RM closure sign-off: Phase III WP0/WP1 — CONDITIONAL (C1/C3 closed; C2 logits closed, S/conv open; C4 post-run sidecar).**
