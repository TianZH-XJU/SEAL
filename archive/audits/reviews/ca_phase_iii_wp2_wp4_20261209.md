# CA Code Audit — Phase III WP2/WP3/WP4 (GDN-340M arena, graph, four-arm pilot)

**Role**: CA (code/artifact auditor)
**Date**: 2026-12-09
**Branch / snapshot**: `phase-iii-gdn340m`, task pin HEAD `ebbd1af`. During the audit HEAD advanced to `972b811` (WP0/WP1 closure) and then `ea0490d` (WP5 protocol freeze). I re-checked blob identity: the four audited files are **byte-identical** at `ebbd1af`, `972b811`, `ea0490d` and in the worktree (`git rev-parse <rev>:<path>` == `git hash-object <path>` == `a5098f0e6e / 0ff32ccfb4 / 9999a9f588 / c2a7d22dbc`). Findings therefore apply unchanged to current HEAD. All `file:line` below refer to those blobs.
**Read-only**: no source, artifact, manifest or signed report was modified. Only this report was written. Worktree changes made concurrently by other roles (`reviews/*_phase_iii_wp01_*`, `p8_gdn340m_gate.py`, `build_phase_iii_wp5_manifest.py`, the in-flight 50-seed log) are not mine and are only cited as evidence.

**Verdict**: **CONDITIONAL — code is numerically sound; no CA sign for WP2/WP3/WP4 gate closure.** I found **no numerical, architectural, race or OOM defect**. The arena, the fused-conv branch, graph capture and the four-arm harness are correct as implemented, and the artifacts substantiate them (bitwise graph==eager, 10/10 four-arm token parity, 5/5 full-state exact). Sign-off is blocked by five evidence/gate-integrity defects: two pre-registered WP2/WP3 gate items were never executed, the WP3 artifact records a decode protocol the code does not implement, the WP4 harness is fail-open on its own exit code, the WP5 gate accepts a full-state artifact with no seed/protocol check, and a 50-seed confirmatory run was launched before WP2/WP3 closure.

---

## 0. Independent pins (recomputed in this audit)

| Item | Value | Result |
|---|---|---|
| Checkpoint | `checkpoints/gdn340m/model.safetensors`, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` | matches all three artifacts + provenance + protocol §1 |
| `src/models/gdn340m_arena.py` | 6,485 B, SHA256 `1a4e644a66193f1fbdb860421aadcc7d13aa1fdcdb0ed5a9fd5187ad1b3a565d` | matches manifest + provenance |
| `scripts/p8_gdn340m_arena_smoke.py` | 6,559 B, SHA256 `e36c5005c67627c669f1f4c489538d834dc30da156616b6bf4ed3e7437b37790` | matches manifest + provenance |
| `scripts/p8_gdn340m_full_state.py` | 9,225 B, SHA256 `8d8fd7c433f3cc2d7e9d6330fdc66388179921d6fa6089846def9d09ff8ee43a` | matches manifest + provenance |
| `scripts/p8_gdn340m_four_arm.py` | 8,365 B, SHA256 `58838a90066a6e7f4cc924db4be6c5a696bbd09e3356b637f0c593eac8a90eb5` | matches manifest + provenance |
| Smoke artifact | `results/phase_iii/gdn340m_arena_smoke_20261209_013617.json`, 1,359 B, SHA256 `40369c4719e51203c923a2b7fb1750945d2f74beaf4b6ef71c7c9b3533722689` | match |
| Full-state artifact | `results/phase_iii/gdn340m_full_state_20261209_013804.json`, 262,342 B, SHA256 `fab65af64b165fdb152c77e03c05ba6fab0cd866f0a70305860e6bc056fbb05d` | match |
| Pilot artifact | `results/phase_iii/gdn340m_pilot_10seed_20261209_014028.json`, 130,436 B, SHA256 `2cd33e5621e8403d3714d3fc9ab442fa358263e3235706766b7728a350436516` | match |
| Provenance | `results/manifests/phase_iii_gdn340m_wp2_wp4_provenance.json`, 1,889 B, SHA256 `4f34959e04f7a1d2a97614868151073a8cc1df9d6e65108ef357c10cda9d485a` | match |
| Manifest | 8/8 entries: SHA256 **and** byte count verified against the working tree | **8/8 pass** |
| GPU / env (provenance) | RTX 3050 Ti Laptop, 4,095 MiB; torch 2.14.1+cu130; triton 3.9.0 | consistent with scripts' env asserts |

---

## 1. Verification matrix for the six requested checks

| # | Check | Result | Basis |
|---|---|---|---|
| 1 | Arena K=V=256, C=3072, `conv_size=W-1`, FP32 S/conv; `load_cache` shapes; in-place S/hist; no dict rebinding | **PASS** | `gdn340m_arena.py:32-41` derives H/E/D/C/W from the loaded module (D=256, C=3072, W=4, `conv_size=W-1=3`), `dtype=conv_dtype=torch.float32`; `:46-58` validates layer count + exact S/hist shape then `copy_` into fixed buffers; `:83-91` reads `buf` per layer, never rebinds; `LayerBuffer` is a frozen dataclass (`static_state_arena.py:16-20`); `pointer_stable()` checks `id()` **and** `data_ptr()` (`:75-88`). Smoke: `pointer_stable_before/after=true`, arena state SHA == dict state SHA (`…013617.json`). Full-state: `pointer_stable=true` 5/5. |
| 2 | `_attn_decode_arena` conv branch correct (fused vs torch chain); `act_channels=3*H*D`; hist shift; no silent allocation/rebinding | **PASS (with one scope caveat)** | Fused: `gdn340m_arena.py:101-105`; torch chain: `:107-110`; `act_channels=3*H*D` (`:104`) equals C=3072 and matches the author `CausalConv(..., act_channels=3*H*D)` (`third_party/TriadicLinearAttention/model.py:151`) and the dict path (`gdn340m_adapter.py:665`). Kernel: per-product round-to-DT then FP32 accumulate (`fused_conv_update.py:43-49`), round then SiLU on `c<ACT` (`:51-55`), in-place shift low→high + append (`:57-61`); c-blocks are disjoint so no cross-block hazard. Evidence: smoke `arena_eager.logits_cmp_vs_dict = {rel_l2: 0.0, max_abs: 0.0, sha_equal: true}` and `state_match_vs_dict=true` — fused conv + fused recurrent is **bitwise** equal to the dict path (torch conv) on that step. Caveat: this is one step; the pilot shows the fused conv is *not* universally bit-identical to the torch chain (first-logit SHA differs between A1 and A2 in 3/10 seeds, §2 L8). Allocations in the captured path do exist (`empty_like` ×2, `ones`, `.to(kernel_dtype)` casts) but are graph-pool allocations and replay-stable; no state allocation or rebinding. |
| 3 | Graph capture: warmup, reset+prefill/cache reload, static token buffer, replay, pointer stability, output lifetime | **PASS** | 3-step warmup + `torch.cuda.synchronize()` then canonical-cache reload: `arena_smoke.py:96-99`, `four_arm.py:68-71`, `full_state.py:87-90`; capture `:100-102 / :72-74 / :91-93`; reload then replay `:104-107 / :76,103 / :95,107`. Static `[1,1]` device token: `four_arm.py:66,102` and `full_state.py:85,106` (`fill_` before every replay) — proven *actually* parameterised by the 16-step autoregressive equality (a frozen token would diverge at step 2). `gout` is graph-pool memory consumed after `synchronize()` and before the next replay (`smoke:103-107`, `four_arm:104-111`, `full_state:107-109`); never used after the graph is dropped. Pointer stability re-checked after replay (`smoke:114`, `four_arm:129`, `full_state:178`). Caveat: pre-registered `data_ptr()` sweep and 200-replay/200-step stress are absent (H2). |
| 4 | Four-arm fairness: same canonical cache, same first token, same 16 steps, randomized order; A3 vs A2 correctness; no composition | **PASS** | One `canonical_prefill` per seed (`four_arm.py:169`); each arm copies it via `load_cache` (`:83,89`), which only reads the cache. `state_chain[0]` is recorded **before** any decode (`:94`) and is identical across all four arms for **10/10 seeds** (I checked the artifact directly). `first_token` computed once (`:170`) and used by every arm (`:90,175`). `n_tokens=16` for all (`:155,175`). Order shuffled per seed from `random.Random(seed)` (`:171-172`) and persisted (`:173`); artifact confirms 10 distinct permutations. A3-vs-A2: `generated`, `state_chain`, `first_logit_sha256` all True 10/10 (`:182-186`, `aggregate.correctness_graph_vs_conv_all=true`). Arms differ by exactly one factor each (A0→A1 recurrent kernel, A1→A2 conv, A2→A3 runtime) and every ratio is vs A0, so no multiplicative composition is claimed. |
| 5 | Full-state: full logits + 24-layer S/hist at steps 1/2/4/8/16, full-tensor compare, strict pass | **PASS on numbers, FAIL on protocol label** | `CAPTURE_STEPS=(1,2,4,8,16)` (`full_state.py:36`); `snapshot()` reads all 24 layers, full S and conv_hist, SHA per tensor (`:55-63`); `compare_snapshots()` compares logits and every layer's S and C (`:66-81`); pass = tokens match ∧ all SHA equal ∧ all `rel_l2 == 0.0` ∧ pointer stable (`:180-183`). Artifact: 5/5 seeds pass, 5 steps × 24 layers each, `max_{logits,S,C}_rel_l2 = 0.0`. **But** `:149-151` prefills **128** tokens and uses `argmax(logits_pre[0,-1])` as the first decode token, while `:199` records "aligned 127 prefill + 128th prompt token first decode" (H3). |
| 6 | Memory 1656 MiB; OOM/race/UB; manifest 8/8 | **PASS (memory/OOM/race), PASS (manifest bytes), CONDITIONAL (manifest integrity)** | Pilot `peak_memory_mib=1656` (`four_arm.py:212`, read after all 10 seeds × 4 arms), GPU total 4,095 MiB (`provenance.gpu_total_mib`); smoke 1,681; no OOM, no non-finite values anywhere in the artifacts. No race found: every reader is preceded by `torch.cuda.synchronize()`; capture is preceded by a sync and `load_cache`; captured region contains no CPU sync or `.item()`. Manifest: 8/8 SHA + bytes verified. Manifest *builder* is fail-open and its `git_head` predates the files (M2). |

---

## 2. Findings

### HIGH

#### H1 — The WP4 harness is fail-open: exit code is hardcoded 0 and finiteness/pointer are never gated

- `p8_gdn340m_four_arm.py:213` writes `"exit_code": 0` unconditionally; `:219` `return 0`. The correctness result is computed at `:182-186` and stored in `aggregate.correctness_graph_vs_conv_all` (`:208-209`) but is **never** used to change the exit code, unlike `arena_smoke.py:139-141` and `full_state.py:214-215`.
- No finiteness check exists in the harness. `state_digest` (`:54-62`) reduces with `norm/mean/max/min`; a uniformly-NaN A2 and A3 would produce the same digest → `state_chain` equal, tokens equal (argmax of NaN is deterministic), `first_logit_sha` equal, `correctness_graph_vs_conv_all=true`, exit 0. `pointer_stable` is recorded per arm (`:129`) but never ANDed into any result.
- Mitigation in the (untracked, post-snapshot) gate script: `p8_gdn340m_gate.py:28` reads `aggregate.correctness_graph_vs_conv_all` directly, so the WP5 *gate* is not fooled by the exit code. The defect remains that (a) the protocol requires the OS exit code to be recorded (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:231`) and it is meaningless here, and (b) nothing evaluates protocol gate §4 "no … non-finite/… pointer corruption" (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL.md:56`).
- **Impact**: the confirmatory 50-seed evidence is produced by this script; a silent NaN/pointer failure would be reported as an all-green run.
- **Fix (C1)**: compute `all_finite` over logits and all 24 layers' S/hist at every step; AND `correctness_graph_vs_conv_all`, `all_finite`, and all-arm `pointer_stable` into the exit code; write the artifact with `exit_code=1` before returning.

#### H2 — Two pre-registered WP2/WP3 exit-gate items were never executed

- Plan WP2: "Record `data_ptr()` before capture and after 1/2/8/32/200 replays" and exit gate "addresses stable; no capture-time allocation" (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:214,216`). No artifact records a `data_ptr()` value or any 1/2/8/32/200 replay sweep. Only booleans exist (`arena_smoke.py:84,114`; `four_arm.py:129`; `full_state.py:178`), i.e. the substance is verified for **one** replay (smoke) and **16** steps (full-state/four-arm), not for the registered ladder.
- Plan WP3: "200-step finite-state stress test on a fresh arena" and exit gate "200 steps finite" (`:221,225`). The longest real run is 16 steps (`four_arm.py:155`, `full_state.py:137`). The only 200-step coverage is a synthetic CPU test on a 2-layer H=4/E=4/K=128 arena (`tests/test_static_state_arena.py:41-81`), not the D=256 24-layer graph.
- Also WP3 C0–C5 isolation (`:222`) is only partially covered: dict-vs-arena and graph-1-step (smoke), 16-step autoregressive-distinct-token (full-state); "eager/eager" and "original vs patched eager" are absent.
- **Impact**: the commit message ("Phase III WP2-WP4") and any status line that treats WP2/WP3 as closed overstate the evidence against the pre-registered gates. The stop rule "do not start 50-seed timing until WP1, WP2, WP3 gates pass" (`PHASE_III_GDN340M_PROTOCOL.md:90`; plan `:225`) is therefore not satisfied.
- **Fix (C2)**: add a 200-step replay run on the real model recording state finiteness every step and `data_ptr()` at 1/2/8/32/200, as a new artifact; or formally amend the WP2/WP3 gate text (five-role re-sign) — do not silently drop it.

#### H3 — `p8_gdn340m_full_state.py` records a decode protocol different from the one it runs

- Code: `:149` builds a 128-token prompt, `:150` prefills **all 128** tokens, `:151` sets `first_token = argmax(logits_pre[0,-1])`.
- Artifact metadata: `full_state.py:199` writes `"protocol": "aligned 127 prefill + 128th prompt token first decode + 16 decode"`, and the comparison label at `:200` says `graph_fused_conv vs fused_conv_eager`.
- The pre-registered WP5 protocol is "Canonical prefill 127 tokens; 128th prompt token as the first decode input exactly once" (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL.md:19-21`), which is what `four_arm.py:169-170` implements and what the pilot artifact correctly declares.
- **Impact**: the graph-vs-eager equality is unaffected (both sessions use the same 128-token prefill and the same first token), so the 5/5 exact result stands *for the protocol actually run*. But the frozen artifact misdescribes its own input protocol, and if this script is reused unchanged for the pre-registered WP5 full-state seeds 20265302–20265306 (`protocol:38,55`) the gate evidence would be on a protocol different from the pre-registration.
- **Fix (C3)**: change `:150` to `canonical_prefill(gpt, prompt[:, :-1], …)` and `:151` to `int(prompt[0, -1].item())`, or correct `:199` to state the real protocol; then re-run and issue a new artifact ID. If the 128-token prefill is intentional, amend the protocol instead — but the two must agree.

#### H4 — The WP5 gate accepts a full-state artifact with no seed-set or protocol check

- `p8_gdn340m_gate.py:29` sets `full = bool(f.get("summary", {}).get("all_pass"))` and `:43,45` treat that as the full-state gate. There is no check of `metadata.seeds` against the pre-registered 20265302–20265306, no check of `metadata.capture_steps`, no check of `n_seeds == 5`, and no check of the protocol string.
- The existing `gdn340m_full_state_20261209_013804.json` (seeds **20265002–20265006**, 128-prefill/argmax) has `summary.all_pass = true`, so the gate script would accept it as WP5 gate evidence.
- **Impact**: a procedurally invalid or mislabelled full-state artifact satisfies gate condition 3 (`protocol:55`) without detection. Combined with H3 this is a live mis-wiring path, not a hypothetical.
- **Fix (C4)**: require `set(metadata.seeds) == {20265302..20265306}`, `metadata.capture_steps == [1,2,4,8,16]`, `summary.n_seeds == 5`, and a protocol string matching the confirmatory protocol; fail closed otherwise.

#### H5 — The 50-seed confirmatory run appears to have been launched before WP2/WP3 closure and before any WP2-WP4 sign-off

- Evidence: `triadic-gdn-inference/results/phase_iii/gdn340m_confirmatory_50seed_20261209_014959.log` (untracked, 0 bytes at audit time; created 01:49:59, i.e. ~9.5 min after the pilot artifact at 01:40:28) plus two live `python` processes started 01:49:59 and 01:50:00 (one already at 243 s CPU), plus `p8_gdn340m_gate.py` (01:50:14) and `build_phase_iii_wp5_manifest.py` (01:50:55) appearing mid-audit. The JSON artifact for that run appeared while this report was being finalized.
- No `reviews/*wp2*`, `*wp3*` or `*wp4*` report from any role exists at audit time (only WP0/WP1 CA/DA/RM reports).
- This contradicts the stop rule at `PHASE_III_GDN340M_PROTOCOL.md:90` (plan `:225`) and protocol §7 "No paper/system-gate claim before five-role review" (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL.md:72`).
- **Impact**: the confirmatory seeds are being consumed on evidence that has not passed the pre-registered WP2/WP3 gates; if the run must be repeated, protocol §7 "No threshold or seed changes after inspecting confirmatory results" removes the option of quietly re-running the same seeds.
- **Fix (C5)**: confirm what the live process is; if it is the 50-seed run, record the launch fact in the WP5 manifest and either (a) let it complete but declare H2/H3 remediation as post-hoc *harness* fixes that cannot affect the measured per-seed latency (defensible: they change no kernel, only evidence collection), or (b) abort, close WP2/WP3, and use a fresh seed block with a new pre-registered ID. Do not silently proceed.

### MEDIUM

#### M1 — The smoke's `pass` omits the arena-vs-dict parity, the only direct fused-conv check
`arena_smoke.py:135-136` gates only `graph_ok ∧ graph_cmp.sha_equal ∧ graph_state_match ∧ pointer_*`. `dict_cmp`/`dict_state_match` (`:82-83,126-128`) are recorded but not gated, so a future regression that breaks the fused conv would still produce `pass: true` as long as graph replay matches the (equally wrong) eager arena path. **Fix (C6)**: AND `dict_cmp["sha_equal"]` and `dict_state_match` into `pass`.

#### M2 — WP2-WP4 manifest is fail-open and its `git_head` predates every audited file
`build_phase_iii_wp2_wp4_manifest.py:20-24` picks artifacts by filename sort; `:28-32` never reads `pass`/`exit_code`; nothing cross-checks the artifacts' `ckpt_sha256`; `:67` always returns 0. The provenance records `git_head = cc309e7…`, but `git cat-file -e cc309e7:triadic-gdn-inference/src/models/gdn340m_arena.py` fails — none of the four files exist in that commit (they were added in `ebbd1af`). Only the script SHAs are meaningful. **Fix (C7)**: require `pass is True`/`exit_code == 0`, cross-check ckpt SHA across the three artifacts + provenance, and record the HEAD that *contains* the scripts (or the tree hash / dirty status).

#### M3 — The captured decode path does allocate; the WP2 gate text says it must not
List: `fused_conv_update.py:105` (`empty_like`), `triadic_decode_fused.py:85` (`empty_like`), `gdn340m_adapter.py:596` (`ones`), `gdn340m_arena.py:121-122,130-131` (three `to(kernel_dtype)` casts per layer, fused and two-pass branches), gate/`g_*` activations. All are routed to the CUDA-Graph private pool during capture and are replay-stable, so there is no correctness or replay defect. But the gate phrase "no capture-time allocation" (plan `:216`) and the arena docstring "no new tensor allocations during decode (except scratch)" (`static_state_arena.py:29`) are not literally true. **Fix (C8)**: reword the gate to "no *state* allocation or rebinding; all scratch allocations are captured into the graph pool", and record the captured allocation count/bytes if the claim is to be made in the paper.

#### M4 — Memory evidence is thin
`peak_memory_mib` is `max_memory_allocated` only (`four_arm.py:212`), with no `max_memory_reserved`; per-arm peaks are not recorded; `full_state.py` records no memory at all (no `reset_peak_memory_stats`, no field in `out`). On a 4,095 MiB device the 1,656 MiB allocated figure leaves ~2.4 GiB headroom, so OOM risk is genuinely low, but the artifact cannot show the reserved/fragmentation peak that actually drives OOM on WDDM. **Fix (C9)**: record `max_memory_allocated` **and** `max_memory_reserved` per arm; add the same block to `full_state.py`.

#### M5 — WP4 gate item "temperature, process RSS" is not recorded
Plan `:231` requires memory peak, temperature, process RSS, wall/event samples, OS exit code; `:234` makes the RM's process/log/monitor record part of the exit gate. The artifact has peak, wall/event samples, and an (unreliable, H1) exit code; temperature and RSS are absent. **Fix (C10)**: add `nvidia-smi` temperature and `psutil.Process().memory_info().rss` sampling (start/end/per-seed).

#### M6 — `GDN340MArenaSession` bypasses the environment assert used by every other session class
`gdn340m_adapter.py:705-706` and `:981-982` call `_assert_triton_env()` for non-CPU devices; `gdn340m_arena.py:22-30` does not. The three scripts guard at import (`arena_smoke.py:14-15`, `full_state.py:20-21`, `four_arm.py:25-26`), so no current run is affected, but any new caller of the arena class loses the FP-fusion guard. **Fix (C11)**: call `_assert_triton_env()` from `GDN340MArenaSession.__init__` when `device != "cpu"`.

#### M7 — Graph-capture failure in WP4/WP5 produces no artifact
`four_arm.py:86` calls `capture()` with no `try/except`; a capture failure aborts the process with no record. The smoke does the right thing (`arena_smoke.py:92-116`), so the pattern exists in-repo. **Fix (C12)**: wrap the graph arm, record `capture_ok/error`, exit non-zero with an artifact.

### LOW

| # | Finding | Evidence | Fix |
|---|---|---|---|
| L1 | Smoke `run_id` (01:36:38) ≠ filename stamp (01:36:17); `run_id` is taken at the end of the run | `arena_smoke.py:120` vs artifact path | make `run_id` the start stamp or rename on write |
| L2 | Four-arm state chain is a summary-stat digest (norms/mean/max/min), not a full-tensor SHA; the bitwise evidence is only in WP3 | `four_arm.py:54-62` | hash full S/hist (as `full_state.py:55-63` does) |
| L3 | Prompt length hardcoded 128 and prompt token IDs/SHA not recorded; `pre_logits` unused; `seed` parameter unused in `run_arm` | `four_arm.py:80,168-169` | add `--prompt-len`, record token SHA, drop dead vars |
| L4 | Median is `wall[len//2]` = 9th of 16 (upper median) | `four_arm.py:122` | pre-registered as "P6-compatible", but protocol §4 also requires the conventional median as sensitivity (`CONFIRMATORY_PROTOCOL:44`) — report both |
| L5 | `load_cache` does not validate dtype or finiteness; a bf16 cache would be silently upcast | `gdn340m_arena.py:55-56` | assert `st["S"].dtype == buf.S.dtype` and `isfinite` |
| L6 | `StaticStateArena.memory_bytes()` is dead code | `static_state_arena.py:96-102` | use it or remove it |
| L7 | No unit test covers `gdn340m_arena.py` / `_attn_decode_arena`; the arena tests are synthetic (2 layers, H=4, E=4, K=128) | `tests/test_static_state_arena.py:43-48` | add a CPU test of `_attn_decode_arena` two-step parity vs `_attn_decode` |
| L8 | Fused conv is not universally bit-identical to the torch chain: A1 vs A2 first-logit SHA differs in 3/10 seeds (20265104/05/08), while all 16-token chains still agree | pilot artifact, arms `fused_eager` vs `fused_conv_eager` | do not generalise the single smoke `sha_equal` into a "bit-exact conv" claim |
| L9 | Timing window includes a pageable H2D tensor creation for eager arms and a device `fill_` for A3 | `four_arm.py:102,106` | ~µs against ms, but disclose in the paper's protocol paragraph |
| L10 | Plan writes `conv_size=4`; the arena's `conv_size` parameter is the *history row count* `W-1=3` | plan `:210` vs `gdn340m_arena.py:39` + `fused_conv_update.py:92` | rename to `hist_len` or amend the plan text |

---

## 3. What is correct (so CONDITIONAL is not read as a numerical rejection)

- **Geometry is derived, not hardcoded**: `gdn340m_arena.py:32-38` reads H, E, D, C, W off the loaded module; the WP0/WP1 artifacts pin H=4, D=256, E=1, C=3072, 24 layers, W=4 and the prefill script asserts them (`p8_gdn340m_canonical_prefill.py:134-142`).
- **The arena is a faithful port, not a second implementation**: `_attn_decode_arena` reproduces `_attn_decode` operation-for-operation (`gdn340m_arena.py:99-145` vs `gdn340m_adapter.py:662-695`), including kernel config (`block_v=16, num_warps=8`) and the T3 gate path. The smoke's `rel_l2 = 0.0 / max_abs = 0.0 / sha_equal = true` proves bitwise agreement for the one-step case.
- **Graph replay is genuinely exact**: 5 seeds × 5 checkpoints (steps 1/2/4/8/16) × 24 layers × (logits, S, conv_hist) all `rel_l2 = 0.0`, `sha_equal = true`, `pointer_stable = true` (`gdn340m_full_state_20261209_013804.json`). The 16-step autoregressive loop with a *changing* token proves the static input buffer is actually consumed and the graph is not frozen at the capture token.
- **Four-arm fairness is real**: identical per-seed start digest across all four arms (10/10), one shared canonical cache that is only read, one first token, one step count, 10 distinct randomized orders, and all four arms produce the **same 16-token greedy chain** on every seed — I verified this directly, which is stronger than the artifact's A3-vs-A2-only field.
- **The measured numbers are physically coherent**: A3 is flat at 9.86–9.90 ms/token across seeds (graph replay has no launch jitter), while A0 varies 27.5–35.1 ms (CPU-launch bound). 1.6 GB of FP32 weights read per token at 9.87 ms ≈ 162 GB/s ≈ 84% of the ~192 GB/s figure for this laptop SKU — i.e. the graph arm sits near the memory roofline, which independently supports the 3.04× point estimate rather than contradicting it. The incremental decomposition is A0→A1 1.070×, A1→A2 1.092×, A2→A3 2.603× (product = 3.044×). Note the graph gain is *launch-overhead* removal, not faster arithmetic; the paper must say so.
- **No race, no UB, no OOM**: all state mutation is in-place and stream-ordered; every sampler is preceded by `torch.cuda.synchronize()` (`four_arm.py:109`, `full_state.py:108`); capture is always preceded by a sync + `load_cache` (`smoke:98-99`, `four_arm:70-71`, `full_state:89-90`); the captured region contains no `.item()`, no CPU tensor creation and no allocator interaction outside the graph pool. Peak 1,656 MiB on a 4,095 MiB card, flat across 10 seeds, so no slow leak.
- **Manifest is byte-accurate today**: 8/8 SHA256 and byte counts match. The problem is that it cannot *fail* (M2), not that it is wrong.

---

## 4. Conditions for CA sign-off

1. **C1** (H1): exit code and `pass` must reflect `correctness_graph_vs_conv_all ∧ all_finite ∧ all pointer_stable`.
2. **C2** (H2): produce the 200-step real-model finite/`data_ptr` evidence, or formally amend the WP2/WP3 gate text with five-role re-sign.
3. **C3** (H3): make `full_state.py` run the 127-prefill/128th-token protocol and re-issue the artifact under a new ID (or correct the metadata and re-issue — but then it is not WP3 gate evidence).
4. **C4** (H4): gate script must validate the full-state seed set, capture steps, `n_seeds` and protocol string.
5. **C5** (H5): record the out-of-order 50-seed launch in the WP5 manifest, or abort and re-pre-register.
6. **C6-C12 + L5**: the medium/low fixes above, at the author's discretion, before paper use.

Until C1–C5 are closed, the correct status string is **"WP2/WP3/WP4 implemented and numerically validated; gates not closed"** — not "WP2-WP4 complete". The 3.04× pilot must remain a pilot: n=10, not the pre-registered n=50, and not a system-gate claim (`CONFIRMATORY_PROTOCOL:37-39,53`).

---

## 5. Overall

**CONDITIONAL.** The code under audit does what it claims: fixed-address FP32 state, in-place decode, a fused short-conv that matches the torch chain (bitwise on the audit step), legal CUDA-Graph capture with a genuinely parameterised static token buffer, and a fair four-arm ladder whose graph arm is bit-identical to its fused-conv eager path over 16 steps on 5 seeds. Nothing in the numerics is wrong and nothing needs rescaling.

What is not yet true is the *gate paperwork*: two pre-registered WP2/WP3 checks were never run, one frozen artifact declares a protocol its code does not implement, the harness that will produce the confirmatory evidence cannot fail, the gate script will accept a mislabelled full-state artifact, and the confirmatory run appears to have started anyway. Those are all cheap to fix and none of them changes a measured number — but until they are fixed, WP2/WP3/WP4 are not closed and the 3.04× result must not leave pilot status.
