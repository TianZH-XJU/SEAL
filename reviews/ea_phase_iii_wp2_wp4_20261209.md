# EA Experiment Audit — Phase III WP2–WP4 (GDN-340M)

**Role**: Experiment Auditor (EA)
**Date**: 2026-12-09 (local, UTC+08:00)
**Audit snapshot**: HEAD `ebbd1af2e6ff26e84be50c0cacbb36ae75aa1b42` ("Phase III WP2-WP4: GDN-340M arena, graph smoke, 5-seed full-state, 10-seed pilot"); baseline v1.9 `ba7ef977240872fb49882d55ab48106b2dae6850`. Audited objects are the `ebbd1af` blobs.
**Snapshot note**: during the audit HEAD moved to `972b811` ("Phase III WP0/WP1 closure") and the worktree gained untracked post-HEAD files, including a 50-seed WP5 run and edits to the three WP2–WP4 scripts. Those are excluded from this verdict and recorded in F11. **All script line citations below are from the `ebbd1af` blobs**, whose line numbers may differ from the later working-tree edits. Read-only audit: I made no change to source, artifacts, manifests, or existing reports; this file is the only write. No GPU run was launched.
**Verdict**: **CONDITIONAL**.

**Path abbreviations**: `p8_gdn340m_*.py` = `triadic-gdn-inference/scripts/…`; `gdn340m_arena.py` and `static_state_arena.py` = `triadic-gdn-inference/src/models/…`; `gdn340m_*.json` = `triadic-gdn-inference/results/phase_iii/…`; `phase_iii_gdn340m_*.json` = `triadic-gdn-inference/results/manifests/…`; `plan` = `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md`; `protocol` = `PHASE_III_GDN340M_PROTOCOL.md` at `ebbd1af`.

The measurements are genuine and reproduce: the real 1.598 GB GDN-340M checkpoint, the D=256 arena geometry, one arm-independent canonical prefill per seed, exact graph-vs-fused-conv full-state parity on 5 seeds, and a correctly-scoped 10-seed pilot. No p-hacking, no paper change, and no 1.2x gate claim were found.

The commit cannot be signed as WP2–WP4 closure because (i) the full-state artifact declares an aligned 127+1 protocol it did not execute, (ii) the arena code hash recorded in the manifest postdates two of the three artifacts, (iii) WP3's pre-registered 200-step/C0–C5 gates were not run, and (iv) the WP4 harness is fail-open and lacks the monitor evidence the plan requires. These are evidence/process defects, not a demonstrated numerical error; the post-HEAD `972b811` parity run lowers the scientific risk but is not evidence in this commit.

---

## 0. Verdict summary

| # | Requested check | Verdict | Basis |
|---|---|---|---|
| 1 | Canonical prefill fairness: WP1 cache into every arm; no arm-specific prefill; aligned 127+1+16 | **CONDITIONAL** | Pilot and arena smoke share one cache and all four initial digests are equal (10/10); but the full-state artifact runs 128-token prefill + argmax feedback (`p8_gdn340m_full_state.py:150-151`) while labeling it aligned (`gdn340m_full_state_20261209_013804.json:22`) — F1. |
| 2 | D=256 arena geometry (K=V=256/C=3072/conv4), real checkpoint `57845cde…`, no synthetic substitution | **PASS** | Checkpoint SHA recomputed = `57845cde…e41551`, 1,598,174,184 B; safetensors header has 459 tensors, 24 layers, q/k/v `[1024,1024]`, conv `[1024,1,4]`, `o_norm [256]`; config SHA `23021837…`; arena derives H=4/E=1/D=256/C=3072/W=4 (`gdn340m_arena.py:31-41`). |
| 3 | Graph smoke and 5-seed full-state are correctness gates, not performance claims | **PASS** (with scope caveat) | Smoke: exact logits/state SHA, 0.0 rel-L2 (`arena_smoke…:13-34`). Full-state: 25/25 step-records, 600/600 layer rows, all SHA equal/rel-L2 0.0 (`full_state…:9595-9596`). No TPOT/speedup in either artifact. WP3's 200-step/C0–C5 gates are missing (F3). |
| 4 | 10-seed pilot is pilot only: seeds 20265102–11 disjoint; no 1.2x gate claim; no paper change | **PASS** | `pilot…:6-16` seeds 20265102–11; disjoint from WP1 `20265001`, full-state `20265002–06`, WP5 `20265202–51`, `20265302–06`; no gate string; `git diff v1.9..ebbd1af` has no `paper/`, `submission/`, or status path. |
| 5 | Memory 1656 MiB < 3.5 GiB; no OOM/non-finite; arm order randomized | **PASS with caveat** | `pilot…:3509` 1656 MiB; smoke 1681, WP1 1690; all < 3584 MiB. No OOM/non-finite strings; full-state 5/5 pass. Order is shuffled and persisted (`four_arm.py:171-172`, per-seed `arm_order`). Caveat: 1656 is `max_memory_allocated`, not process RSS; pilot has no explicit finite check or fail-closed exit (F4). |
| 6 | Protocol drift, p-hacking, missing disclosure | **CONDITIONAL** | No p-hacking or paper change. Confirmed drift: full-state protocol mislabel (F1), code/artifact hash gap (F2), incomplete WP3/WP4 gates (F3/F4), arm-asymmetric harness (F5), inherited WP1 parity gap (F6), first-logit disclosure missing (F7). |

**Not PASS** because F1/F2 are evidence-integrity defects in permanent artifacts, and F3–F5 are unmet pre-registered gates.
**Not FAIL** because the checkpoint, prefill fairness, exact parity, pilot statistics, seed disjointness, and claim boundary all check out; no fabricated, synthetic, or selectively reported result was found.

---

## 1. Integrity and provenance

### 1.1 Hash verification (independently recomputed)

| Object | Value |
|---|---|
| Checkpoint | `triadic-gdn-inference/checkpoints/gdn340m/model.safetensors`, **1,598,174,184 B**, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` — matches `arena_smoke…:5`, `full_state…` metadata, `pilot…` metadata, WP0 `checkpoint.sha256`, and protocol §1 |
| Config | `config.json`, SHA256 `23021837b63827e9271df78b773232572ea375bbddceb8315e1b494fb5283b77`; hidden=1024, heads=4, head_dim=256, layers=24, conv_size=4, `use_short_conv=true`, `tie_word_embeddings=false`, vocab=32000 |
| Safetensors header | 459 tensors, 24 layers (0–23); `model.embeddings.weight [32000,1024]`, `lm_head.weight [32000,1024]`, `layers.0.attn.q_proj.weight [1024,1024]`, `k_conv1d [1024,1,4]`, `o_norm [256]`, `mlp.gate_proj [2816,1024]`; all F32; metadata `format=pt` |
| WP2–WP4 manifest | 8/8 entries verified by `Get-FileHash`; all SHA256 and byte counts match (`phase_iii_gdn340m_wp2_wp4_manifest.json:4-61`) |
| Artifacts | `arena_smoke` 1,359 B `40369c47…`; `full_state` 262,342 B `fab65af6…`; `pilot` 130,436 B `2cd33e56…` — all match manifest entries at lines 6–26 |
| WP1 cross-check | `arena_smoke…:8` canonical state `9e40d162920b38f15ff64c34ac67821998cc1818c3f515875d2ac493c49403ee` equals `gdn340m_canonical_prefill_20261209_012830.json` `canonical_prefill.state_sha256`; the arena loaded the same 128-token WP1 prompt state (the artifact does not record its `--seed`, but the state SHA match is exact) |
| WP0 geometry | `gdn340m_wp0_geometry_20261209_012936.json` geometry `{n_layers:24,H:4,E:1,D:256,C:3072,conv_size:4,qkv_sizes:[1024,1024,1024],qkv_proj_out:3072}`, zero mismatches, `pass:true` |

### 1.2 Freeze / ordering

| Event | Time (local) | Evidence |
|---|---|---|
| Protocol (WP0/WP1) written | 01:26:32 | `PHASE_III_GDN340M_PROTOCOL.md` mtime; unchanged between `cc309e7` and `ebbd1af` |
| WP1 canonical prefill | 01:28:56 | file mtime |
| WP0 geometry artifact | 01:29:47 | file mtime (WP0 written after WP1; RM F5, documentation only) |
| Arena smoke | 01:36:39 | artifact mtime |
| Full-state | 01:38:52 | artifact mtime |
| Pilot | 01:41:48 | artifact mtime |
| WP2–WP4 manifest | 01:42:22 | `created_utc` 17:42:22Z |
| Commit `ebbd1af` | 01:42:23 | commit timestamp |
| Post-HEAD `972b811` | after 01:43 | not evidence for this commit |

The Phase III protocol governing this work was pre-registered (01:26) before the WP2–WP4 runs (01:36–01:41). The **oracle-parity tolerance** now in the working-tree protocol was added at 01:44:21 (post-run) and is not part of `ebbd1af` — see F6.

### 1.3 Statistics and exactness recomputation

I recomputed the pilot aggregate from the raw per-seed ratios with the recorded method (`geometric mean`, 10,000-resample percentile bootstrap, RNG seed 20261205, `four_arm.py:137-148`). Every value matches the artifact to the last printed digit:

| Arm | Recomputed geo mean | Recomputed CI | Artifact line |
|---|---|---|---|
| `baseline_two_pass` | 1.0 | [1.0, 1.0] | `pilot…:3478-3483` |
| `fused_eager` | 1.070472090197 | [1.011742094531, 1.136225395339] | `pilot…:3485-3490` |
| `fused_conv_eager` | 1.169294231385 | [1.104528687886, 1.238533190917] | `pilot…:3492-3497` |
| `graph_fused_conv` | 3.043730990242 | [2.928635187009, 3.179926219882] | `pilot…:3499-3504` |

Full-state exactness: 5 seeds × 5 steps = **25 step-records**, **600 layer rows** (24 layers × 25), all `sha_equal=true`, all `rel_l2=0.0`, all `max_abs=0.0`, 5/5 token matches, 16 generated tokens per seed (`full_state…:9595-9596`; per-seed `steps`).

Pilot correctness: A3 vs A2 tokens 10/10, state-chain 10/10, first-logit SHA 10/10; all four `state_chain[0]` digests equal 10/10. A0 vs A2 tokens 10/10, but first-logit SHA equal only 3/10 (F7).

---

## 2. The six requested checks, in detail

### 2.1 Canonical prefill fairness — CONDITIONAL

**What is correct.**

- One canonical prefill implementation is imported and used by all three WP2–WP4 scripts: `p8_gdn340m_four_arm.py:39` and `:169` (`canonical_prefill(gpt, prompt[:, :-1], …)`), `p8_gdn340m_full_state.py:34,150`, `p8_gdn340m_arena_smoke.py:28,64`.
- The canonical function is arm-independent: it forces `decode_mode="reference"` and `kernel_dtype=torch.float32` (`p8_gdn340m_canonical_prefill.py:97-100`), so no arm's `fused`/`two_pass` mode can change the prefill math.
- The pilot creates one cache per seed and every arm loads it: `p8_gdn340m_four_arm.py:169-175`, `run_arm` at `:80-89` (`sess.load_cache(cache)`). No arm calls `prefill`.
- The graph arm's only extra pre-decode work is 3 warmup decode steps + capture (`:86`, `:65-77`); it reloads the same cache before timing (`:89`), so the initial state is still the canonical one. That is arm-specific *warmup*, not arm-specific *prefill* (also see F5).
- All four arms' `state_chain[0]` digests are equal in 10/10 pilot seeds (recomputed). The arena smoke's canonical state SHA equals the WP1 artifact's state SHA, which directly demonstrates the WP1 cache being loaded by the arena.

**What fails.**

- The 5-seed full-state run does **not** use the aligned 127+1 protocol. `p8_gdn340m_full_state.py:150` calls `canonical_prefill(gpt, prompt, …)` with the full 128-token prompt, and `:151` sets `first_token = int(logits_pre[0, -1].argmax().item())` — the model's own argmax, not `prompt[0, -1]`. The artifact nevertheless declares `"protocol": "aligned 127 prefill + 128th prompt token first decode + 16 decode"` (`gdn340m_full_state_20261209_013804.json:22`). P6 v5's own convention is explicit: `p6_full_state_correctness.py:70` `prefill_ids = input_ids[:, :-1]`, `:73` `idx = input_ids[:, -1:].clone()`, and `p6_end_to_end_system.py:10-11` names the two variants "legacy" and "aligned".
- The pilot itself is aligned correctly: `p8_gdn340m_four_arm.py:169` prefill 127, `:170` first token `prompt[0,-1]`, `:96` 16 steps.

**Consequence.** The full-state comparison remains a valid graph-vs-eager parity test under the legacy protocol (both arms use the same cache and the same first token), but it is not the aligned WP4 protocol and the artifact's own metadata is false. The commit subject "5-seed full-state" is true; the artifact's "aligned" label is not.

### 2.2 D=256 arena geometry and real checkpoint — PASS

- The arena derives geometry from the loaded modules, not hardcoded constants: `gdn340m_arena.py:31-41` (`H=attn.n_head`, `E=attn.E`, `D=qkv_sizes[0]//H`, `C=qkv_proj.out_features`, `W=qkv_conv1d.weight.shape[-1]`, `K=V=D`, `conv_size=W-1`). With the real config this is H=4, E=1, D=256, C=3072, W=4, history=3, K=V=256.
- I independently confirmed the checkpoint SHA and the safetensors shapes (459 tensors, 24 layers, q/k/v `[1024,1024]`, conv `[1024,1,4]`, `o_norm [256]`, all F32). `load_gdn340m` hard-fails on missing/unexpected keys except the zero-init `gate_out` (`gdn340m_adapter.py:528-555`); there is no synthetic/random-init fallback.
- All three artifacts record `ckpt_sha256 = 57845cde…e41551` and the same path. No synthetic width probe, no 128-wide E4 geometry, no CPU reference model used as the timed model.

**Minor terminology issue (F8).** The arena passes `conv_size=W-1=3` (history length) to `StaticStateArena` (`gdn340m_arena.py:39`), while the WP2 spec (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:210`) says `conv_size=4` (kernel width). The resulting `hist` is `[1,3,3072]`, which is correct (`protocol:55`; `fused_conv_update.py` expects `CONV-1` rows). The geometry is right; the parameter name is not the kernel width.

### 2.3 Graph smoke and 5-seed full-state are correctness gates — PASS (scope caveat)

- `arena_smoke`: dict eager vs arena eager vs one graph replay, exact logits SHA `a89147f0…`, exact state SHA `e6dbb891…`, rel-L2 0.0, top-1 agree, pointers stable before/after (`arena_smoke…:9-36`). No decode TPOT or speedup field; `elapsed_s` is the whole script (18.49 s), not a performance metric.
- `full_state`: graph vs fused-conv eager, full logits + 24-layer S/conv_hist at steps 1/2/4/8/16, 5 seeds, 25/25 exact, 0.0 rel-L2 (`full_state…:9595-9596`). The comparison is against the same kernels (A3 vs A2), as the plan requires (`plan:223, 278`), not against two-pass — subject to F2: the recorded arena code postdates this artifact, so the "fused_conv" side is not independently proven for this run.
- Neither artifact makes a performance claim. The commit subject does not claim a speedup.

**Scope caveat.** WP3's pre-registered gate also requires a 200-step finite-state stress test and C0–C5 isolation (`plan:221-222, 225`); only the 5-seed 16-step sub-gate was executed. See F3. Also, at `ebbd1af` the exactness is *self-consistency* — graph and eager share the canonical state, but the canonical state had not been compared to official FLA in this commit (F6). The post-HEAD `972b811` parity (max positional rel-L2 1.83e-6, top-1 agree) lowers that risk but is not evidence here.

### 2.4 10-seed pilot is pilot only — PASS

- Seeds: `pilot…:6-16` = `20265102–20265111`, ten consecutive, no duplicates. They are disjoint from WP1 seed `20265001`, full-state seeds `20265002–20265006`, the WP5 confirmatory list `20265202–20265251`, and the WP5 full-state list `20265302–20265306` (untracked `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL.md:37-39`).
- The artifact is labeled `gdn340m_pilot_10seed_*`, has `n_seeds: 10` (`pilot…:3507`), and contains no `SYSTEM_GATE`/`1.2x`/`GATE_12X` string (grep over all `results/phase_iii/*.json` returned none).
- No paper or submission path changed between v1.9 and `ebbd1af`: `git diff --name-status ba7ef97..ebbd1af` is 21 adds (3 plan/protocol docs, 1 RM report, 4 manifests, 5 artifacts, 7 scripts, 1 arena), 0 modifications, and no `paper/`, `submission/`, `PAPER_DRAFT.md`, `RESEARCH_STATUS.md`, or golden-manifest path.
- The 10-seed CI is reported but is not used for a gate. The untracked WP5 protocol explicitly excludes the pilot seeds from confirmatory statistics.

### 2.5 Memory, OOM/non-finite, arm order — PASS with caveat

- `pilot…:3509` `peak_memory_mib: 1656`; `arena_smoke…:37` 1681; WP1 1690. GPU total 4095 MiB; the 3.5 GiB soft cap is 3584 MiB. All three are well below it. No OOM/out-of-memory string in any artifact.
- Full-state 5/5 pass with 0.0 rel-L2 and finite states; arena smoke pass with exact SHA. Pilot has no explicit `torch.isfinite` assertion, but all 10 seeds produced 16 valid tokens and the A2/A3 state chain matches exactly.
- Arm order is randomized per seed with `random.Random(seed).shuffle(order)` (`four_arm.py:171-172`) and persisted as `arm_order` in each result (`:173`). The observed orders vary across the 10 seeds (e.g., seed 20265102 `baseline, graph, fused, fused_conv`; seed 20265103 `graph, fused_conv, baseline, fused`).

**Caveat.** `peak_memory_mib` is `torch.cuda.max_memory_allocated()` (`four_arm.py:212`), not process RSS or total GPU memory. The plan WP4 asks for "memory peak, temperature, process RSS, … OS exit code" (`plan:231`); only the allocator peak is recorded. See F4.

### 2.6 Drift, p-hacking, disclosure — CONDITIONAL

- **No p-hacking found.** All 10 pilot seeds, all four arms, and all per-step samples are reported; no seed is excluded; the pilot is not pooled into the WP5 confirmatory list; the scripts refuse to overwrite outputs (`four_arm.py:158-159`, `full_state.py:140-141`, `arena_smoke.py:55-56`); only one pilot artifact exists.
- **No performance/gate claim drift.** No doc, commit body, or artifact asserts `SYSTEM_GATE_SUPPORTED`, 1.2x, or composition with E4 4.774x / Phase I 1.809x. The pilot is labeled pilot.
- **Confirmed drift / missing disclosure:** the full-state protocol mislabel (F1), the code/artifact hash gap (F2), the incomplete WP3/WP4 gates (F3/F4), the arm-asymmetric warmup/input path (F5), the inherited WP1 parity gap (F6), and the missing first-logit drift table (F7). These are detailed below.

---

## 3. Findings

### F1 (HIGH — evidence integrity; LOW — numerical risk): the full-state artifact claims an aligned 127+1 protocol it did not run

**Evidence**

- Artifact: `triadic-gdn-inference/results/phase_iii/gdn340m_full_state_20261209_013804.json:22` — `"protocol": "aligned 127 prefill + 128th prompt token first decode + 16 decode"`.
- Code: `triadic-gdn-inference/scripts/p8_gdn340m_full_state.py:150` — `logits_pre, cache = canonical_prefill(gpt, prompt, torch.device(args.device))` (full 128 tokens); `:151` — `first_token = int(logits_pre[0, -1].argmax().item())` (model argmax, not the prompt token).
- Reference convention: `triadic-gdn-inference/scripts/p6_full_state_correctness.py:70` — `prefill_ids = input_ids[:, :-1]`; `:73` — `idx = input_ids[:, -1:].clone()`; `triadic-gdn-inference/scripts/p6_end_to_end_system.py:10-11` names "legacy: prefill 128 then re-feed the 128th" vs "aligned: prefill 127 then feed the 128th prompt token".

**Impact.** The graph-vs-eager comparison is still valid under the legacy protocol because both arms use the same 128-token cache and the same argmax first token. But the artifact's protocol label is false, the WP3 full-state is not the aligned WP4 protocol, and a reader could wrongly cite this as the aligned result. `first_token` values `299, 28963, 22828, 21085, 288` (`full_state…:30, 1943, 3856, 5769, 7682`) are argmax tokens, not the 128th prompt tokens.

**Fix (C1).** Re-run the 5-seed full-state with `prompt[:, :-1]` + `prompt[0,-1]` and a new immutable artifact, **or** relabel it "legacy 128-token prefill + argmax feedback" everywhere and stop using "aligned" for it.

---

### F2 (HIGH — provenance): the recorded arena code postdates two artifacts; imported modules are not pinned

**Evidence**

- `triadic-gdn-inference/src/models/gdn340m_arena.py` LastWriteTime **01:39:11**; `gdn340m_arena_smoke_20261209_013617.json` mtime **01:36:39**; `gdn340m_full_state_20261209_013804.json` mtime **01:38:52**; `gdn340m_pilot_10seed_20261209_014028.json` mtime **01:41:48**. The `__pycache__/gdn340m_arena.cpython-312.pyc` records source mtime `2026-12-09 01:39:11` and was written `01:39:12`.
- The manifest records the post-edit arena SHA `1a4e644a66193f1fbdb860421aadcc7d13aa1fdcdb0ed5a9fd5187ad1b3a565d` for all three artifacts (`phase_iii_gdn340m_wp2_wp4_manifest.json:28-32`; provenance `:12`).
- The provenance `scripts` map lists only `gdn340m_arena.py`, `p8_gdn340m_arena_smoke.py`, `p8_gdn340m_full_state.py`, `p8_gdn340m_four_arm.py` (`provenance.json:11-16`). It omits the imported `p8_gdn340m_canonical_prefill.py`, `static_state_arena.py`, `fused_conv_update.py`, `triadic_decode_fused.py`, `triadic_decode_two_pass.py`, and `gdn340m_adapter.py`.

**Impact.** The code that produced the smoke and full-state artifacts is not the code hashed in the manifest; the pre-edit file is unrecoverable. This matters because `GDN340MArenaSession` defaults `use_fused_conv=True` (`gdn340m_arena.py:23`), and the full-state artifact's comparison label says "graph_fused_conv vs fused_conv_eager" (`full_state…` metadata). If the pre-edit default was `False`, the run would have compared torch-conv graph vs torch-conv eager, and the "fused_conv" label would be wrong. The current source cannot settle this. The pilot (01:41:48) did run after the 01:39:11 edit, so the pilot is consistent with the recorded arena; the smoke and full-state are not.

**Fix (C2).** Re-run the smoke and full-state under the frozen arena SHA (or prove the edit non-semantic with a diff), and record per-artifact `code_state` including every imported module and kernel.

---

### F3 (MEDIUM): WP3's pre-registered 200-step and C0–C5 gates were not executed

**Evidence**

- Plan: `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:221` "200-step finite-state stress test on a fresh arena"; `:222` "Run C0–C5 isolation"; `:225` exit gate "200 steps finite; token/state/logit parity; full-state snapshots … 5 seeds".
- WP2 gate: `plan:214` "Record `data_ptr()` before capture and after 1/2/8/32/200 replays".
- Executed: `p8_gdn340m_full_state.py:36` `CAPTURE_STEPS = (1, 2, 4, 8, 16)`; `:137` default `n_tokens=16`; `p8_gdn340m_arena_smoke.py:93-114` one capture + one replay, `pointer_stable_before/after` only. No 32/200 replay record and no 200-step stress in either script or artifact.

**Impact.** The 5-seed full-state sub-gate passes, but WP3 as pre-registered is not closed. The commit subject "WP2-WP4" implies more than the artifacts deliver. The protocol stop rule (`protocol:88`) requires WP3 gates before 50-seed timing, so this must close before WP5.

**Fix (C3).** Add a 200-step fresh-arena stress with finite/pointer checks at 1/2/8/32/200, and either run C0–C5 or amend the plan/protocol with an EA/Plan-approved scope reduction.

---

### F4 (MEDIUM): the WP4 harness is fail-open and lacks the required monitor evidence

**Evidence**

- `p8_gdn340m_four_arm.py:213` hardcodes `"exit_code": 0`; `:219` `return 0` unconditionally. `correctness_graph_vs_conv_all` is computed at `:208-209` but never gates the exit code. A correctness failure would still yield `exit_code: 0`.
- No `torch.isfinite` assertion on logits/S/conv_hist in `run_arm` (`:95-118`); the "state evidence" is a summary digest (`:54-62`), not a full-state SHA.
- Artifact: `pilot…:3509-3510` has only `peak_memory_mib` and self-reported `exit_code`; no temperature, process RSS, heartbeat, log path, or OS-level exit code. `pilot…:6-21` has seeds/protocol/metric/elapsed but no `run_id`, `started_utc`, `argv`, prompt token hash, or canonical state SHA.
- `p8_gdn340m_four_arm.py:119` sorts `wall`/`gpu` in place, losing per-step order; `:122-123` stores the 9th of 16 (upper median) without naming the estimator, contrary to `plan:171-172`.

**Impact.** The pilot number is measured, but the WP4 gate (`plan:231, 234`) is not evidenced, and a failed correctness run would not be distinguishable from a pass by exit code. This is harness hygiene, not a numerical defect in this run.

**Fix (C4).** Exit non-zero on any correctness/finite failure; add temperature/RSS/OS exit/log path; add `run_id`/`started_utc`/`argv`/prompt hash/canonical state SHA; keep unsorted samples and label the estimator.

---

### F5 (MEDIUM): arm-asymmetric warmup and token-input path favor A3

**Evidence**

- `p8_gdn340m_four_arm.py:86` calls `capture()` for A3, which does 3 warmup decode steps + capture (`:67-75`). A0–A2 go straight into the timing loop (`:89-96`). P6 v5 warmed every arm (2–3 steps: `p6_end_to_end_system.py:191-198`).
- A3 uses a preallocated `static` + `fill_` (`:102-103`); A0–A2 allocate `torch.tensor([[cur]], dtype=torch.long, device=sess.device)` inside every timed step (`:106`). Plan `:160` requires "Eager and graph arms consume the same device tensor"; WP2 `:213` requires a preallocated static `[1,1]` input.

**Impact.** A3 gets a warm GPU/clock and no per-step allocation; A0–A2 get neither. The bias is in the direction of the graph arm. The effect is probably small relative to 29 ms (A0) vs 10 ms (A3), but it is a protocol deviation and the pilot cannot separate graph-replay gain from input-path gain. It must be equalized for WP5.

**Fix (C5).** Warm every arm identically (3 decode steps + `load_cache`), feed every arm from the same preallocated device tensor, and extract token IDs after the timed region; re-run the pilot to confirm the ratio is not a harness artifact.

---

### F6 (MEDIUM): WP1 was not closed at `ebbd1af`; parity and four-arm hash closure are post-HEAD

**Evidence**

- RM report committed in this commit: `reviews/rm_phase_iii_wp01_20261209.md:9` — CONDITIONAL; F1 (`:51-73`) — three sessions, not four; F2 (`:78-99`) — no oracle parity/tolerance; C1/C2 (`:176-177`). At `ebbd1af`, protocol §3.6 (`:67-73`) still has the weaker gate (no oracle parity, no tolerance); the plan WP1 gate (`:203-206`) requires "logits/state within pre-registered tolerances".
- The pilot imports the WP1 function (`p8_gdn340m_four_arm.py:39,169`) and all four arms load the same cache (`:82-89`); chain[0] equal 10/10. So **fairness** holds, but at `ebbd1af` there is no evidence that the canonical state is correct relative to official FLA. Graph-vs-eager exactness is self-consistency: a common wrong state would still pass.
- Post-HEAD `972b811` adds `p8_gdn340m_oracle_parity.py` and `gdn340m_oracle_parity_20261209_014502.json` (max positional rel-L2 `1.83e-6`, mean `5.37e-7`, top-1 agree), and `gdn340m_canonical_prefill_20261209_014428.json` (all four named arms `9e40d162…`). These close RM C1 and the logits part of C2, but are **not** in `ebbd1af`. The parity script compares logits only; it records `n_states: 24` and shapes but does not compare the 24 S/conv_hist values (`p8_gdn340m_oracle_parity.py:60-74`).

**Impact.** The WP2–WP4 runs were produced before WP1 parity, contrary to the plan's WP1→WP2/WP3 order. The scientific risk is low because the post-HEAD parity passes with the same `canonical_prefill` function body (the diff `ebbd1af→972b811` touches only the arm-init block), but the commit's evidence chain is incomplete.

**Fix (C6).** Commit the parity artifact in the WP1 manifest and reference it from the WP2–WP4 manifest; add the S/conv_hist comparison or explicitly scope parity to logits; do not call WP2–WP4 "closed" until the WP1 manifest validates.

---

### F7 (LOW): first-logit drift disclosure is missing

**Evidence**

- Recomputed from `pilot…:results`: A0 vs A2 first-logit SHA equal on **3/10** seeds (7/10 differ); token sequences equal **10/10**. A2 vs A3 SHA equal 10/10 (expected, same kernels).
- `p8_gdn340m_four_arm.py:182-186` records only booleans for A3 vs A2; there is no A0-vs-A2 rel-L2/max-abs. Plan `:288` requires "Report first-step logit drift, top-1 and greedy sequence agreement, including every divergent seed."

**Impact.** Low for the pilot (no claim), but WP5's gate requires 50/50 A3-vs-A2 and the kernel-choice disclosure must be pre-registered. Add rel-L2/max-abs per seed and the 7/10 divergence table.

---

### F8 (LOW): geometry/dtype are correct but named inconsistently and not recorded in artifacts

**Evidence**

- `gdn340m_arena.py:31-41` derives H=4, E=1, D=256, C=3072, W=4; `:39` passes `conv_size=W-1=3` (history length) to `StaticStateArena`, while `plan:210` says `conv_size=4` (kernel width). The resulting `hist` is `[1,3,3072]`, which is correct (`protocol:55`; `fused_conv_update.py` expects `CONV-1` rows).
- No artifact records the derived arena geometry or the dtype contract: the arena defaults `kernel_dtype=torch.bfloat16` for fused/two_pass (`gdn340m_arena.py:23`), while canonical prefill is FP32 (`p8_gdn340m_canonical_prefill.py:99`). Plan `:164` requires pinning the dtype contract.

**Impact.** No numerical error found; a reader cannot verify K/V/C/history/dtype from the artifacts alone. Record them in the manifest/artifact.

---

### F9 (LOW): manifest builder hygiene

**Evidence**

- `build_phase_iii_wp2_wp4_manifest.py:11` hardcodes `ROOT = Path(r"D:\experiment-tzh")`; `:20-24` `latest()` selects by filename sort, not an explicit run ID; `:56-57` and `:64-65` overwrite the provenance/manifest without a refusal guard; the builder's own SHA is not recorded. Same pattern the RM flagged for WP01 (`rm_phase_iii_wp01_20261209.md:180`, C5).

**Impact.** Re-running the builder after adding a new artifact silently changes the manifest's referent. Use explicit paths, `code_state`, and a refusal guard.

---

### F10 (LOW): run metadata incomplete

**Evidence**

- `arena_smoke…:1-41` has `run_id` but no `seed`, prompt hash, geometry, or `argv`; `full_state…` and `pilot…` have no top-level `run_id` (`:1-4`), only `metadata.elapsed_s`. The pilot's only ID is the filename. `results/AGENTS.md` requires a unique `run_id` per JSON.

**Impact.** Reproducibility/traceability. Add `run_id`, `started_utc`, `argv`, prompt token hash, and `code_state`.

---

### F11 (INFO): concurrent post-HEAD work excluded

- During the audit HEAD moved to `972b811` (WP0/WP1 closure), which modifies the protocol and `p8_gdn340m_canonical_prefill.py`, adds `p8_gdn340m_oracle_parity.py`, `gdn340m_wp0_pytest.log`, manifest/provenance v2, and the parity/four-arm artifacts. The worktree also gained untracked `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL.md`, `reviews/ca_phase_iii_wp01_20261209.md`, and `reviews/da_phase_iii_wp01_20261209.md`.
- These are **not** evidence for `ebbd1af`; they are noted as remediation. Because `972b811` changes two files listed in the WP1 manifest v1, that manifest now validates 4/6 entries against the working tree (protocol and canonical_prefill differ). The WP2–WP4 manifest now validates **5/8** entries because the working tree also modifies `p8_gdn340m_arena_smoke.py`, `p8_gdn340m_full_state.py`, and `p8_gdn340m_four_arm.py` at 01:58:16–01:58:33 (the first two change the prefill to 127+1, fixing F1; the third adds `logits_finite`/`pass`/`exit_code`, partly fixing F4). This is a reason to freeze per-artifact code hashes, not a defect of `ebbd1af` at its own commit.
- A 50-seed confirmatory run (`gdn340m_confirmatory_50seed_20261209_014959.json`, seeds 20265202–51, 50/50 A3-vs-A2 correctness, graph 3.0499x [2.9692, 3.1441]) and WP5 full-state/gate artifacts appeared at 01:49–01:57, after `972b811` (01:46:30). They are untracked and **not audited here**. Two observations for the RM/Plan: (a) the WP5 full-state artifact (`gdn340m_full_state_wp5_20261209_015559.json`) was written at 01:56:48, before the 01:58:16 script fix, so it was produced by the `ebbd1af` legacy 128+argmax path while still carrying the "aligned 127" metadata — the same F1 mislabel propagated to WP5; its `first_token` values (28705, 28713, 28727, 263, 28705) are argmax-like, unlike the uniform prompt-token values in the aligned pilot (10082, 29014, 4558, …), which corroborates this; (b) the 50-seed run started ~01:49:59, after parity (01:46:30) but before the WP3 200-step/C0–C5 gates (F3), so the protocol stop rule (`protocol:88`) was not met. The 50-seed run also predates the 01:58:33 fail-closed edit, so its `exit_code: 0` is not a gate.

---

## 4. What is actually established (permitted wording)

1. **Checkpoint/geometry.** The real GDN-340M checkpoint was used: `model.safetensors`, 1,598,174,184 B, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551`; config SHA256 `23021837…283b77`; 459 tensors, 24 layers, F32; derived geometry H=4, E=1, D=256, K=V=256, C=3072, conv width 4 (history 3), 24 layers. No synthetic substitution.
2. **Canonical prefill.** One arm-independent stepwise FP32 reference prefill was computed per seed; the pilot loads it into four independent arenas, and all four `state_chain[0]` digests are equal in 10/10 seeds. The arena smoke's canonical state SHA equals the WP1 state SHA `9e40d162…49403ee` for the same 128-token prompt (the artifact does not record `--seed`, but the state hash is exact).
3. **Full-state.** Graph vs fused-conv eager (as labeled) is bit-exact on 5 seeds at steps 1/2/4/8/16: 25/25 step-records, 600/600 layer rows, logits/S/conv_hist rel-L2 0.0, max-abs 0.0, SHA equal, 5/5 token matches. This is a same-kernel self-consistency gate; at `ebbd1af` it is not oracle-validated, and the F2 code-hash gap means the fused-conv side is not independently proven for this artifact.
4. **Pilot.** 10 seeds `20265102–20265111`, 16 greedy steps, aligned 127+1, four arms, randomized/recorded order. Decode-TPOT ratios vs two-pass: A1 1.070x [1.012, 1.136], A2 1.169x [1.105, 1.239], A3 3.044x [2.929, 3.180]. Pilot only; not a gate; not pooled into WP5.
5. **Memory/order.** Allocator peak 1656 MiB (pilot), 1681 MiB (smoke), 1690 MiB (WP1), under the 3.5 GiB soft cap; no OOM; arm order randomized per seed and persisted.
6. **Scope.** No paper, submission, v1.9 artifact, or golden tensor was changed; no `SYSTEM_GATE_SUPPORTED`, 1.2x, or cross-model composition claim was made.

## 5. Forbidden wording until conditions close

1. "**Aligned 127+1 full-state**" for `gdn340m_full_state_20261209_013804.json` — it is 128-token prefill + argmax feedback (F1).
2. "**WP2–WP4 closed**", "**WP3 passed**", or "**200-step stress passed**" — the 200-step/C0–C5 gates were not run (F3).
3. "**Canonical prefill validated against official FLA**" at `ebbd1af` — no parity artifact in this commit; the post-HEAD parity is logits-only (F6).
4. "**Four-arm initial states equal the canonical hash**" for the pilot — only summary digests are recorded; the post-HEAD four-arm artifact has the full SHA, not this one.
5. Any use of the **3.044x** pilot number in a paper, gate, or confirmatory CI; any composition with E4 4.774x / 4.838x or Phase I 1.809x / 1.03x.
6. "**No OOM/non-finite**" as a fully evidenced WP4 gate — the pilot has no explicit finite check and the harness exits 0 regardless of correctness (F4).
7. "**1656 MiB process memory**" — it is `torch.cuda.max_memory_allocated`, not RSS or total GPU memory (F4/F5).

## 6. Conditions for SIGN

| ID | Condition | Closes |
|---|---|---|
| **C1** | Re-run the 5-seed full-state with the aligned 127+1 protocol (new immutable artifact), **or** relabel it "legacy 128-token prefill + argmax feedback" and remove "aligned" from its metadata. | F1 |
| **C2** | Restore code-to-artifact binding: re-run smoke/full-state under the frozen arena SHA, or prove the 01:39 edit non-semantic; add per-artifact `code_state` and all imported modules/kernels to the manifest. | F2 |
| **C3** | Add the WP3 200-step fresh-arena stress and `data_ptr` records at 1/2/8/32/200, and run C0–C5 **or** obtain an EA/Plan-approved scope reduction. | F3 |
| **C4** | Make the WP4 harness fail-closed (non-zero exit on correctness/finite failure); record temperature, process RSS, OS exit code, logs; add `run_id`/`started_utc`/`argv`/prompt hash/canonical state SHA; label the estimator and keep unsorted samples. | F4 |
| **C5** | Equalize warmup and token-input path across A0–A3 (3 warmup steps + `load_cache`; same preallocated device tensor); re-run the pilot to confirm the ratio is not a harness artifact. | F5 |
| **C6** | Commit the WP1 oracle parity into the WP1 manifest and reference it from WP2–WP4; add S/conv_hist parity or scope parity to logits; add the A0-vs-A2 first-logit rel-L2/max-abs disclosure. | F6, F7 |
| **C7** | Add geometry/dtype fields (`K/V/C/kernel_width/history_len/kernel_dtype/state_dtype`), explicit manifest paths/refusal guard, and the missing run metadata. | F8–F10 |

**Upgrade rule.** C1–C6 closed, C7 same-pass → **SIGN (EA)** for WP2–WP4 as a correctness/pilot stage. This does **not** sign WP5; WP5 still needs a frozen 50-seed protocol and the C3/C5/C6 fixes.

## 7. Overall

The work is scientifically plausible and the numbers are honest: the real GDN-340M checkpoint is used, the D=256 arena geometry is derived correctly, one canonical prefill is shared by every arm, the 5-seed graph-vs-fused-conv full-state is exactly zero-drift, and the 10-seed pilot is correctly labeled, seed-disjoint, and free of any gate or paper claim. I found no fabricated data, no synthetic substitution, no seed shopping, no p-hacking, and no paper change.

I nevertheless sign **CONDITIONAL** because the permanent evidence does not match the claims in two places (the full-state "aligned" label and the arena code hash), and because the pre-registered WP3/WP4 gates are only partly executed (no 200-step/C0–C5, no monitor records, fail-open exit code, arm-asymmetric warmup/input). These are fixable without changing the scientific direction; the post-HEAD `972b811` parity and four-arm hash artifacts already close much of the WP1 gap, but they are not part of `ebbd1af` and must be committed/frozen in a new manifest before WP5.

**EA sign-off: Phase III WP2–WP4 — CONDITIONAL** (C1–C7; C1–C6 required before WP5).
