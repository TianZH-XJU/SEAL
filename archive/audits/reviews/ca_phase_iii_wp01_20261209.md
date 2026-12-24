# CA Code Audit — Phase III WP0/WP1 (GDN-340M)

**Role**: CA (code/artifact auditor)  
**Date**: 2026-12-09  
**Branch / snapshot**: `phase-iii-gdn340m`, HEAD `cc309e7ee54e0af5fb1f3080b64958b6ac8e7faa`. The audit pins below are the `cc309e7` blobs, which match the manifest. The run was generated at base `c35ec74` and committed as `cc309e7`; `git diff ba7ef97 HEAD` is 10 adds and 0 modifications. Untracked WP2/WP3/WP4 files (`p8_gdn340m_arena_smoke.py`, `p8_gdn340m_four_arm.py`, `p8_gdn340m_full_state.py`, `gdn340m_arena.py`, and their JSONs) appeared during the audit and are **not** part of this WP0/WP1 audit.  
**Post-snapshot changes (excluded)**: after the audit snapshot, another session modified `PHASE_III_GDN340M_PROTOCOL.md` and `p8_gdn340m_canonical_prefill.py` in the worktree and added untracked `gdn340m_arena.py`, `p8_gdn340m_oracle_parity.py`, `gdn340m_canonical_prefill_20261209_014428.json`, `gdn340m_oracle_parity_20261209_014502.json`, and `gdn340m_wp0_pytest.log`. Those uncommitted changes appear aimed at C1/C4/C10 but are **not audited here**; this verdict applies to `cc309e7` and the pinned artifacts. All `file:line` citations below refer to the `cc309e7` blobs, not the dirty worktree. A re-audit is required after the changes are committed and a new WP1 artifact is produced.  
**Read-only**: I did not modify any source, artifact, manifest, or signed report. The post-snapshot modifications are another session's. Only this report was written; a `py_compile` syntax check may have refreshed ignored `__pycache__` entries.  
**Verdict**: **CONDITIONAL — no CA sign for WP1 exit-gate closure.** The canonical state is internally consistent, but four HIGH evidence defects prevent WP1 from being treated as closed or used as WP2/WP3/WP4 evidence.

---

## 0. Independent pins (all recomputed in this audit)

| Item | Value | Result |
|---|---|---|
| Checkpoint | `checkpoints/gdn340m/model.safetensors`, 1,598,174,184 B, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` | matches WP0/WP1/provenance and protocol §1 |
| Config | SHA256 `23021837b63827e9271df78b773232572ea375bbddceb8315e1b494fb5283b77` | matches WP0 `checkpoint.config_sha256` |
| Tokenizer | SHA256 `1d5b9634c23bdd4540f633d327120e1fa4b57a2a723a56d7a92debfc4d15c061` | matches WP0 `checkpoint.tokenizer_sha256` |
| WP0 artifact | `results/phase_iii/gdn340m_wp0_geometry_20261209_012936.json`, 227,732 B, SHA256 `468e4ba9f4b959ff51af944a1accbc752d9b00c3d1c6b207d71f88311baed12d` | matches manifest/provenance |
| WP1 artifact | `results/phase_iii/gdn340m_canonical_prefill_20261209_012830.json`, 51,529 B, SHA256 `c6c0dccbdcd555a13ff714e4dfdd4a67d6610fd8f179bee16ad267a97a89b6a0` | matches manifest/provenance |
| Protocol | `PHASE_III_GDN340M_PROTOCOL.md`, 3,384 B, SHA256 `fc3fbc0226ca4cbe899bdf07c22990c7e52869fb3c3a708b514ca22843e2396d` | matches manifest/provenance |
| WP0 script | `p8_gdn340m_wp0_geometry.py`, 4,010 B, SHA256 `beb16d3f8f50060ba0c48c61f310c9909e91ca32c0d5659ecb8578a8d143110d` | matches manifest/provenance |
| WP1 script | `p8_gdn340m_canonical_prefill.py`, 8,695 B, SHA256 `3db2601c8063eaeb5e51713b04765ba54df1bd477e780195e81244082305b014` | matches manifest/provenance |
| Provenance | 1,562 B, SHA256 `745fcd38a366cf2b74b5e9e18c7f7d3135c3c0c3e08e778ce3463628c64d23d8` | matches manifest entry |
| Prompt SHA | `67101a1e48dba2912b1e097a972802cd9ba6fd0e91a0ea99c77d9431f1a53268` | recomputed from the stored 128 token IDs → match |
| State SHA | `9e40d162920b38f15ff64c34ac67821998cc1818c3f515875d2ac493c49403ee` | equals run 2 and all three arm entries |
| Logits SHA | `a86bbf38ea561c252c6ae6e6e541d54665b53bceb00fdee43e8b8e5d9dd3faa2` | equals run 2 |
| Git preservation | `git diff --name-status ba7ef97 HEAD` | all `A`, 0 modified; no v1.9/golden artifact touched |

All six manifest entries verify byte-for-byte; the three WP scripts compile (`py_compile` exit 0).

---

## 1. Verification matrix for the six requested checks

| # | Check | Result | Basis |
|---|---|---|---|
| 1 | Geometry derived from loaded modules: H4 / D256 / E1 / C3072 / 24 layers / conv4; mapping report; checkpoint SHA | **PASS with a caveat** | `p8_gdn340m_wp0_geometry.py:41-58`; artifact `geometry` and `expected_geometry` agree, `geometry_mismatches={}`; mapping report present with 531 entries and counts `n_source=459, n_mapped=435, n_drop=24, n_bridge=24, n_target_only=72, n_targets=339, n_layers=24`; checkpoint SHA verified independently. Caveat: the `use_short_conv`/`tie_word_embeddings` checks are vacuous (H3), and geometry is sampled from layer 0 only (M7). |
| 2 | Canonical prefill is arm-independent (`decode_mode="reference"`, `kernel_dtype=float32`), `no_grad`, deterministic across two runs, all finite | **PARTIAL** | Arm-independent and `no_grad` are structurally true (`p8_gdn340m_canonical_prefill.py:78-104`; reference passed at `:97-100`). Same-process repeat is bit-identical (`:147-155`; artifact `determinism.pass=true`). But this is not two independent process-level runs (M1), and **logits finiteness is never checked** (H2). |
| 3 | Four arm initial states are deep copies of the same final cache and hashes match; no accidental sharing/rebinding | **FAIL as stated** | Only **three** arms exist (`p8_gdn340m_canonical_prefill.py:32`, artifact keys `two_pass`/`fused`/`reference`). `copy.deepcopy` is coded correctly (`:159-160`) and hashes match, but no `data_ptr`/post-decode check proves independent storage or that the session consumes the copy (H1, M2). |
| 4 | `GDN340MSession` construction with shared `gpt` and `deepcopy` is correct; state hashes include full S and hist | **PASS with a caveat** | `GDN340MSession.__init__` (`gdn340m_adapter.py:701-709`) shares the module; `sess._cache` is the exact attribute used by `decode_one` (`:709, 771-778`); `combined_state_sha` hashes full S and hist per layer (`p8_gdn340m_canonical_prefill.py:55-60`); 24/24 per-layer hashes are unique and finite. Caveat: dtype is not recorded/asserted (M5). |
| 5 | Artifact fields, manifest/provenance hashes, exit codes; no v1.9 artifact modified | **PARTIAL** | Hashes, `exit_code=0`, `pass=true`, and v1.9 preservation verify. The manifest is fail-open: it does not validate `pass`/`exit_code`, does not cross-check checkpoint SHA, and does not hash the adapter/FLA or itself (M3, M4). |
| 6 | Any bug, memory risk, or misleading claim | **Findings H1-H4, M1-M9, L1-L10** | See §2. The most serious misleading claim is the commit message “**four arm initial states identical**” against a three-arm artifact (H1). |

---

## 2. Findings

### HIGH

#### H1 — At the audited commit, only three arm states are initialized, while the protocol, plan, and commit claim four

**Evidence (audited `cc309e7` blobs)**

- `triadic-gdn-inference/scripts/p8_gdn340m_canonical_prefill.py:32`: `ARMS = ("two_pass", "fused", "reference")`; the loop at `:157-166` creates one `GDN340MSession` per entry. (The post-snapshot worktree rewrites `ARMS` to a four-name dict and uses the untracked `GDN340MArenaSession`; see the snapshot note. That change is not audited and has no committed artifact.)
- Artifact `gdn340m_canonical_prefill_20261209_012830.json:644-1567`: exactly three keys, `two_pass` (`:645`), `fused` (`:1106`), `reference` (`:1567`); no `fused_conv`/`graph`/A2/A3 entry.
- Pre-registered gate: `PHASE_III_GDN340M_PROTOCOL.md:61-65` requires “four independent sessions/arenas” and “require all four state hashes equal”; `:71` repeats “Four arm initial state hashes are identical.” Plan `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:204` says “clone into four arm arenas.”
- Commit `cc309e7` message: “four arm initial states identical; peak 1690 MiB.”
- `out["pass"]` is only `deterministic and arm_match and all_finite` (`p8_gdn340m_canonical_prefill.py:206`), so `pass: true` is weaker than the four-arm gate it is cited against.

**Impact**: A2 (fused+conv eager) and A3 (graph+fused+conv) are not initialized. The artifact cannot support the claim that all four timing arms start from the canonical state. The `reference` entry is an adapter decode mode, not an official-oracle arm.

**Fix (C1)**: Add explicit A2/A3 initialization (arena/session) and a fresh WP1 artifact + manifest entry, or amend protocol §3.5/§3.6 to say A2/A3 share the fused decode mode and are deferred to WP2, then correct the commit/status wording. Do not repeat “four arm” until one is done.

#### H2 — Logits finiteness is not checked; WP1 `pass` can be true with NaN/Inf logits

**Evidence**

- `p8_gdn340m_canonical_prefill.py:40-52` records only `S_finite`/`hist_finite`.
- `:201` sets `all_finite` from `hashes1` (S/hist only); `:206` sets `pass` without any logits check.
- `sha_tensor` (`:35-37`) hashes bytes without a finite check; `determinism` (`:151-155`) can therefore be true on NaN logits.
- Protocol `PHASE_III_GDN340M_PROTOCOL.md:72` explicitly requires “Full logits and all 24 layer states are finite.”

**Impact**: A run with finite recurrent state but non-finite logits would be recorded as `pass: true` and cited as WP1-closed. This violates the pre-registered exit gate.

**Fix (C2)**: Compute `torch.isfinite(logits1).all()` and `torch.isfinite(logits2).all()`, record `logits_finite` (and per-position if useful), and AND it into `out["pass"]` at `:206`.

#### H3 — `use_short_conv` / `tie_word_embeddings` checks are vacuous defaults, not config verification

**Evidence**

- `p8_gdn340m_wp0_geometry.py:74-75`: `getattr(cfg, "use_short_conv", True)` and `getattr(cfg, "tie_word_embeddings", False)`; `:87` uses the same defaults in `pass`.
- `p8_gdn340m_canonical_prefill.py:133-136`: same `getattr` checks; `:179` hardcodes both booleans in the artifact `config` block.
- The returned `cfg` is the author `GPTConfig` (`gdn340m_adapter.py:172-182`, returned at `:555`), whose definition has no such fields (`third_party/TriadicLinearAttention/model.py:26-38`). The `getattr` calls therefore always return the defaults.
- The checkpoint config does contain the correct values (`checkpoints/gdn340m/config.json`: `use_short_conv: true`, `tie_word_embeddings: false`), and the mapping report independently shows both `lm_head.weight` and `model.embeddings.weight` (untied), but the scripts never read that config.

**Impact**: The WP0/WP1 gate cannot fail on these fields. A future tied checkpoint (or a config edit disabling short conv) would still produce `use_short_conv: true` / `tie_word_embeddings: false` and `pass: true`. Current values are factually correct but the evidence is not derived.

**Fix (C3)**: Read `config.json` (or expose `hf_cfg` from `_resolve_ckpt`) and assert `hf_cfg["use_short_conv"] is True`, `hf_cfg["tie_word_embeddings"] is False`; infer untiedness from the safetensors keys as a second check; record `config_source` in both artifacts.

#### H4 — Plan-required oracle parity is absent and the protocol gate silently drops it

**Evidence**

- Plan `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:203`: “Compare final full logits, 24 recurrent states and conv histories against official/reference on 1–3 prompts”; `:206`: “logits/state within pre-registered tolerances; all finite.”
- Protocol `PHASE_III_GDN340M_PROTOCOL.md:67-73` defines the WP1 gate as geometry, two-run determinism, four-arm hashes, and finiteness only; it omits oracle comparison and any tolerance.
- The artifact records only self-hashes and a self-repeat (`gdn340m_canonical_prefill_20261209_012830.json:167-193, 639-642`). There is no `FLAReferenceSession`/official comparison (class at `gdn340m_adapter.py:975-994`), no rel-L2, max-abs, or tolerance.
- The canonical path uses FLA `naive_recurrent_triadic_gdn` (`gdn340m_adapter.py:686-690`), so it is a reference recurrence, but it is still the adapter's path, not an independent official-model comparison.
- A post-snapshot worktree edit adds an oracle-parity gate to the protocol and an untracked `gdn340m_oracle_parity_20261209_014502.json`; neither is part of `cc309e7`, the committed protocol, or the pinned manifest, so this finding stands for the audited snapshot. Re-audit the committed oracle artifact separately.

**Impact**: WP1 proves the canonical state is repeatable and copied consistently; it does **not** prove the state/logits are correct relative to the official model. All arms could share the same wrong state, and a same-kernel WP3 graph-vs-eager check would still pass.

**Fix (C4)**: Run one to three prompts against `FLAReferenceSession`/official FLA, compare full logits `[1,L,32000]`, all 24 S `[1,4,256,256]`, and all 24 conv histories; pre-register rel-L2/max-abs tolerances before the run; emit a new artifact/manifest entry. Do not label WP1 “validated” before this.

### MEDIUM

#### M1 — “Deterministic across two independent runs” is only a same-process repeat

`PHASE_III_GDN340M_PROTOCOL.md:70` requires two independent runs. `p8_gdn340m_canonical_prefill.py:147-155` calls `canonical_prefill` twice in one process with the same CUDA context; the artifact records only the second hashes (`:639-642`). This is a valid arithmetic repeatability check, but it does not test process-level nondeterminism (allocator, Triton autotune, environment). **Fix (C5)**: run the script twice to separate artifacts (or separate subprocesses) and compare logits/state SHAs; record both run IDs and `started_utc`.

#### M2 — Hash equality cannot detect accidental sharing/rebinding

`p8_gdn340m_canonical_prefill.py:159-160` deep-copies the cache, and `:163-165` hashes the assigned `sess._cache`. If the assignment were wrong or `deepcopy` returned an alias, the hashes would still match because they are computed from the same object. There is no `data_ptr()` distinctness check and no post-decode check. The session does use `_cache` (`gdn340m_adapter.py:709, 771-778`), but the artifact does not prove it. **Fix (C6)**: assert `sess._cache is not cache1` and `sess._cache[i]["S"].data_ptr() != cache1[i]["S"].data_ptr()` for every layer and arm; run one decode step in one arm and verify the other arms' hashes are unchanged.

#### M3 — Manifest is fail-open: it does not validate `pass`/`exit_code` or cross-check the checkpoint SHA

`build_phase_iii_wp01_manifest.py:20-24` selects the latest artifact by filename only; `:31-40` hashes arbitrary entries; `:44-46` computes git HEAD and checkpoint SHA but never compares them to the WP0/WP1 artifacts; `:65` always returns 0. `latest()` can therefore pin a newer failing WP0/WP1 artifact with `"status": "current"` and still exit 0. **Fix (C7)**: require `pass is True` and `exit_code == 0` for both artifacts; assert WP0 `checkpoint.sha256 == WP1 ckpt_sha256 == provenance ckpt_sha256`; fail nonzero otherwise; record each artifact's `pass`/`exit_code` in the manifest.

#### M4 — Provenance does not hash the adapter/FLA or the manifest builder, and does not record dirty/untracked code state

`build_phase_iii_wp01_manifest.py:31-34` hashes only the two WP scripts; `:41-53` omits `src/models/gdn340m_adapter.py`, the FLA `triadic_gdn` implementation, and `build_phase_iii_wp01_manifest.py` itself. The canonical state semantics live in `gdn340m_adapter.py:651-695` (`_attn_decode`) and `:698-709` (session), so the state SHA is not reproducible from the manifest alone. `git_head` is `c35ec74` while the scripts were untracked at generation; no `git_dirty`/`code_state` flag records that. **Fix (C8)**: hash the adapter, the FLA files, and the builder; record `code_state: uncommitted` plus a `git status --porcelain` digest or manifest self-hash.

#### M5 — FP32 S/hist contract is not recorded or asserted

Protocol `PHASE_III_GDN340M_PROTOCOL.md:50-57` requires S and hist in FP32. The script creates `S` as FP32 (`p8_gdn340m_canonical_prefill.py:89`) but `hist` as `x_seq.dtype` (`:90`); `state_hashes` records only shapes (`:44-51`), and `sha_tensor` casts to float before hashing (`:35-37`), so the artifact cannot prove dtype. The current model is FP32 (`gdn340m_adapter.py:528-532`), and `naive_recurrent_triadic_gdn` internally casts to float (`third_party/flash-linear-attention/fla/ops/triadic_gdn/naive.py:57-67`), so the values are FP32 in this run; the evidence is still silent. **Fix (C9)**: assert `S.dtype == torch.float32 and hist.dtype == torch.float32`, record `S_dtype`/`hist_dtype`, and include dtype in the state hash or a sidecar.

#### M6 — WP0 is described as CPU/static but requires CUDA, and has no CPU/meta test evidence

`p8_gdn340m_wp0_geometry.py:83` calls `torch.cuda.get_device_name(0)` unconditionally; `build_phase_iii_wp01_manifest.py:47-48` does the same. The plan calls WP0 “CPU/static” (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:190`) and `PHASE_III_GDN340M_PROTOCOL.md:23` requires “CPU/meta mapping tests pass”; the WP0 artifact contains no pytest command/log/exit code. The relevant tests exist (`tests/test_gdn340m_adapter.py:115, 177`) but were not recorded. A post-snapshot untracked `gdn340m_wp0_pytest.log` exists, but it is not in `cc309e7` or the manifest and is not audited here. **Fix (C10)**: guard CUDA with `torch.cuda.is_available()` and record `null` on CPU; run `pytest tests/test_gdn340m_adapter.py -q` and record the command, log path, and exit code in the WP0 artifact/manifest, then pin the log by SHA.

#### M7 — Geometry is sampled from layer 0 only

`p8_gdn340m_wp0_geometry.py:42-52` reads `gpt.transformer.h[0].attn`; `p8_gdn340m_canonical_prefill.py:63-75` does the same. The other 23 layers are never asserted to share H/E/D/C/conv_size. The per-layer state hashes record shapes, but no gate compares them to the expected geometry. **Fix (C11)**: loop over all 24 blocks, assert uniform geometry, and record a `per_layer_geometry` count/hash.

#### M8 — `--ckpt` can hash a file different from the loaded checkpoint

`p8_gdn340m_canonical_prefill.py:109` accepts `--ckpt`; `:125` loads `args.ckpt.parent`, and `_resolve_ckpt` (`gdn340m_adapter.py:395-414`) may choose a different `.safetensors` in that directory; `:174-175` records the SHA of `args.ckpt` rather than the resolved file. With the default (`model.safetensors`) this is consistent, but the invariant is not enforced. **Fix (C12)**: resolve the exact checkpoint path first and assert it equals `args.ckpt`, or pass the file directly to `load_gdn340m` (the adapter accepts a file path at `:407-409`).

#### M9 — `peak_memory_mib` includes model load, not the prefill

`p8_gdn340m_canonical_prefill.py:123` resets peak stats **before** `load_gdn340m` (`:125`) and `gpt.to(device)` (`:126`); `:168` reads the peak. The 1690 MiB value is dominated by the 1.6 GB FP32 weights, not by the canonical prefill. **Fix (C13)**: reset after model load and record both `peak_total_mib` and `peak_prefill_mib` (and label them).

### LOW

| ID | Finding | Evidence | Fix |
|---|---|---|---|
| L1 | Full-file `read_bytes()` hashes a 1.6 GB checkpoint in RAM (three scripts) | `p8_gdn340m_wp0_geometry.py:30,56,65`; `p8_gdn340m_canonical_prefill.py:175`; `build_phase_iii_wp01_manifest.py:17,46` | Chunked SHA256 streaming helper |
| L2 | `run_id` (`20261209_012854`) differs from the filename timestamp (`..._012830.json`); no `started_utc` | `p8_gdn340m_canonical_prefill.py:171`; artifact `run_id` and filename | Emit `started_utc` and use one timestamp for both |
| L3 | Branch is hardcoded; manifest builder hardcodes `D:\experiment-tzh` | `p8_gdn340m_wp0_geometry.py:62`; `p8_gdn340m_canonical_prefill.py:173`; `build_phase_iii_wp01_manifest.py:11` | Derive branch from `git rev-parse --abbrev-ref HEAD`; root from `__file__` |
| L4 | WP1 early failures write no artifact/exit-code record; WP0 does | `p8_gdn340m_canonical_prefill.py:115-118,130-136`; contrast `p8_gdn340m_wp0_geometry.py:90-91` | Write a failure artifact with `exit_code=1` before exiting |
| L5 | New WP0/WP1 artifacts are not added to `DATA_TABLE_INDEX.json` | `triadic-gdn-inference/results/AGENTS.md:55`; no `phase_iii` match in the index | Add entries or document the Phase III index |
| L6 | WP0 ran after WP1 (17:29:44Z vs 17:28:54Z), although the protocol orders WP0 first | artifact `generated_utc`; `PHASE_III_GDN340M_PROTOCOL.md:15-23,67-75` | Record/reorder the gate sequence; WP1 re-asserts geometry, so no numeric impact |
| L7 | Canonical prefill duplicates the adapter fallback loop; future adapter edits can drift | `p8_gdn340m_canonical_prefill.py:78-104` vs `gdn340m_adapter.py:731-756` | Factor into the adapter with an explicit mode and add an equality test |
| L8 | WP1 artifact lacks config/tokenizer SHA and `git_head` (WP0/manifest cover them) | `p8_gdn340m_canonical_prefill.py:169-205` | Add the pin fields or point to the WP0/provenance entry |
| L9 | `D` is derived with `//` without a divisibility check; K/V are implicit in `qkv_sizes` | `p8_gdn340m_wp0_geometry.py:47`; `p8_gdn340m_canonical_prefill.py:67` | Assert `qkv_sizes[0] % H == 0`; record explicit K/V |
| L10 | Manifest/provenance writes are non-atomic and overwrite the existing provenance | `build_phase_iii_wp01_manifest.py:54-63` | Write temp + replace; keep a run-IDed provenance history |

---

## 3. What is correct (important, so the condition is not read as a numerical rejection)

- The checkpoint, config, and tokenizer SHAs are correct; the checkpoint is 1,598,174,184 B, matching protocol §1 and both artifacts.
- WP0 geometry is derived from loaded modules (`p8_gdn340m_wp0_geometry.py:41-52`), and the artifact has zero geometry mismatches; the mapping report is complete and internally consistent (459 source / 435 mapped / 24 DROP / 24 BRIDGE / 72 target-only), backed by hard coverage/missing-key errors in `gdn340m_adapter.py:484-491, 539-547`.
- The canonical prefill is genuinely arm-independent by construction: it has no arm parameter, passes literal `"reference"` and `kernel_dtype=torch.float32` (`p8_gdn340m_canonical_prefill.py:97-100`), and is `@torch.no_grad()` (`:78`). No autograd graph is retained; `sha_tensor`/`state_hashes` detach.
- The state layout is compatible with the fused kernel: `naive_recurrent_triadic_gdn` returns `[B,H,E,K,V]` (`third_party/flash-linear-attention/fla/ops/triadic_gdn/naive.py:53-79`), and `triadic_decode_fused` validates the same `[B,H,E,K,V]` shape (`src/kernels/triadic_decode_fused.py:76, 82`).
- The state hash covers full S and hist per layer (`p8_gdn340m_canonical_prefill.py:55-60`); all 24 per-layer S and hist hashes are unique, and all finite flags are true.
- The prompt SHA is reproducible from the stored 128 token IDs; run 2 matches run 1 for both logits and state; all three arm entries match the canonical state SHA.
- `copy.deepcopy` is the right operation, and `sess._cache` is the attribute `decode_one` reads (`gdn340m_adapter.py:709, 771-778`), so the mechanism is correct even though the evidence does not prove independence.
- All six manifest/provenance pins and byte counts match; WP0/WP1 `exit_code=0`; commit `cc309e7` contains only additions (`A`), and no v1.9/golden artifact was modified.

---

## 4. Conditions

| ID | Condition | Closes |
|---|---|---|
| **C1** | Add A2/A3 (fused+conv and graph) initialization and a fresh WP1 artifact, **or** amend protocol §3.5/§3.6 and correct the commit/status wording; stop saying “four arm” until done. | H1 |
| **C2** | Check and record `logits_finite`; AND it into `out["pass"]`. | H2 |
| **C3** | Read the actual `config.json`/`hf_cfg` for `use_short_conv` and `tie_word_embeddings`; record the source. | H3 |
| **C4** | Run oracle parity on 1–3 prompts vs `FLAReferenceSession`/official FLA; pre-register rel-L2/max-abs; new artifact + manifest entry. | H4 |
| **C5** | Replace the same-process repeat with two process-level runs (or explicitly relabel it and add a cross-process check). | M1 |
| **C6** | Add `data_ptr` distinctness and one-step decode-invariance checks for all arms. | M2 |
| **C7** | Make the manifest fail closed on `pass`/`exit_code` and cross-check checkpoint SHA across WP0/WP1/provenance. | M3 |
| **C8** | Hash the adapter, FLA files, and manifest builder; record `code_state`/dirty status. | M4 |
| **C9** | Assert and record S/hist dtype = FP32. | M5 |
| **C10** | Guard CUDA logging for CPU-only WP0; record CPU/meta pytest command/log/exit code. | M6 |
| **C11** | Assert uniform geometry across all 24 layers. | M7 |
| **C12** | Resolve and verify the exact `--ckpt` file before hashing/loading. | M8 |
| **C13** | Separate `peak_total_mib` from `peak_prefill_mib`. | M9 |
| **C14** | Address L1-L10 in the same cleanup pass (chunked hashing, timestamps/argv, path/branch hygiene, failure artifacts, index update, deduplication). | L1-L10 |

**Minimum to lift to SIGN**: C1-C4 and C7, with a new immutable WP1 artifact and manifest entry; C5, C6, and C9 are strongly recommended before any WP2/WP3 decode timing. The current artifact may be cited only as a fairness smoke, not as a closed WP1 gate.

---

## 5. Sign-off and permitted wording

**CA verdict: CONDITIONAL — not signed for WP1 exit-gate closure.** The canonical state itself is internally consistent and the pinned hashes verify, but the pre-registered gate is not met as written: three arms rather than four (H1), no logits-finiteness gate (H2), vacuous config booleans (H3), and no oracle parity (H4). These are fixable without a new scientific direction; they are evidence/gate defects, not a numerical contradiction.

**Permitted wording now**

- “WP0 geometry/mapping/checkpoint freeze is pinned: H=4, D=256, E=1, C=3072, conv=4, 24 layers; checkpoint SHA `57845cde…e41551`; mapping report complete.”
- “WP1 produced one arm-independent stepwise FP32 canonical prefill; a same-process repeat reproduced the logits and 24-layer state hashes; three initialized sessions share the canonical state; states are finite.”
- “Peak allocated memory 1690 MiB includes model residency; prefill wall time 9.63 s is separate from decode TPOT.”

**Forbidden wording until C1-C4/C7 close**

- “Four arm initial states identical” (only three entries exist; A2/A3 are not initialized).
- “Canonical prefill validated / matches reference” (no oracle comparison).
- “WP1 PASS” in status/traceability text; WP1 is a fairness smoke with an open gate.
- Any GDN-340M speedup, `SYSTEM_GATE_SUPPORTED`, cross-model-transfer, or composition with E4/Phase I numbers.
- Any claim that the untracked WP2/WP3/WP4 files (including the 10-seed pilot) are WP1 evidence; they are outside `cc309e7` and this audit.

*CA audit read-only; only this report written at HEAD `cc309e7`. Re-audit required after C1-C4/C7 produce a new WP1 artifact.*

---

## 6. Closure re-audit at HEAD `972b811` (2026-12-09)

**Snapshot**: the requested closure snapshot is `972b8115e6a370e789bd076f22765f9771d7304e`. During this re-audit the branch advanced to `ea0490d`; `git diff --name-status 972b811 ea0490d` contains only `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL.md` and its sidecar (WP5), so every WP0/WP1 pin below is unchanged. Untracked WP5/DA files (`p8_gdn340m_gate.py`, `build_phase_iii_wp5_manifest.py`, `gdn340m_confirmatory_50seed_20261209_014959.log`, `da_phase_iii_wp01_20261209.md`) are outside this WP0/WP1 closure and are not audited. Read-only: only this section was appended. No GPU rerun: artifact fields, hashes, cross-run equality, and code paths were verified statically; the oracle’s `1.83e-6` is the recorded value, not an independent replay.  
**Verdict**: **CONDITIONAL** — **H1 and the protocol-level H4 logits gate are closed**; **H2 (logits finite) and H3 (config booleans) remain open**, the plan-level H4 requirement to compare the 24 states and conv histories against FLA is still not measured, and the manifest’s “10/10” pins are worktree-only (N6). No numerical contradiction was found.

### 6.1 Closure evidence independently verified

| Item | Evidence | Result |
|---|---|---|
| Four named arm states | `gdn340m_canonical_prefill_20261209_014428.json:644-2034` (worktree SHA256 `3803464507f566d826095aa855e6c211ed0b44eefd35c63d448426af89025b8f`, 64,032 B; Git blob `fd0e43fa…`, N6): keys `baseline_two_pass` (`:645`), `fused_eager` (`:1108`), `fused_conv_eager` (`:1571`), `graph_fused_conv` (`:2034`); each has 24 `layer_hashes`; all four combined hashes `9e40d162…` equal the canonical state (`:179`); `arm_initial_state_match=true`, `all_finite=true` (`:2499`), `pass=true` (`:2503`), `exit_code=0`; `p8_gdn340m_canonical_prefill.py:33-38,163-177` | **PASS (H1 closed)** |
| Cross-process determinism | Old WP1 `gdn340m_canonical_prefill_20261209_012830.json` and new `…014428.json` have identical prompt SHA `67101a1e…`, state SHA `9e40d162…`, and logits SHA `a86bbf38…`; generated at 17:28:54Z and 17:44:54Z in separate runs (distinct artifacts) | **PASS (M1 closed)** |
| Oracle logits parity | `gdn340m_oracle_parity_20261209_014502.json` (worktree SHA256 `3fb4e83b9dc57eba2184c93e0c458f68ce10d5779a33187b4d23d4d7afae79d9`, 2,760 B; Git blob `1b6d6e78…`, N6): 32-token prompt, `max_positional_rel_l2=1.8317202830075985e-06 <= 1e-2`, `mean=5.3745e-07`, `top1_agree=true`, `pass=true`, `exit_code=0`; `p8_gdn340m_oracle_parity.py:52-75` | **PASS (H4 logits closed)** |
| Oracle state/hist parity | The oracle artifact records `fla.n_states=24` and `state_shapes` only (`p8_gdn340m_oracle_parity.py:60-71`); it never compares S or conv_hist values to the canonical cache | **OPEN (H4 state/hist)** |
| WP0 pytest | `gdn340m_wp0_pytest.log:1-2` = `20 passed in 9.12s`, byte-identical to manifest v2 entry `6c7fed4c…` | **PARTIAL (M6)** |
| Protocol freeze sidecar | `PHASE_III_GDN340M_PROTOCOL.md.sha256:1-3`: `protocol_sha256=3e974a92…`, `canonical_prefill_sha256=bdec8f52…`, `frozen_utc=2026-12-08T17:45:50.7216801Z`; the values match the current **worktree** files, not the `972b811` Git blobs (N6) | **present, but post-run (N1)** |
| Manifest v2 | `phase_iii_gdn340m_wp01_manifest_v2.json` 10/10 entries match the current **worktree** bytes; only 3/10 also match the `972b811` **Git blobs** (pytest log, WP0 script, oracle script). Seven entries are CRLF-worktree pins that a fresh checkout normalizes to LF (`*.md`/`*.py` are `eol=lf`; JSON is autocrlf-normalized). See N6. | **PASS (worktree 10/10); Git-blob 3/10** |
| No v1.9 change | `git diff --name-status ba7ef97 972b811` is all additions; old WP1 `c6c0dccb…` and WP0 `468e4ba9…` are unchanged on the worktree (Git blobs differ by CRLF; N6) | **PASS** |

### 6.2 Status of the prior findings

| Prior ID | Status | Note |
|---|---|---|
| H1 three arms vs four | **CLOSED** | Four named entries, 24/24 layer hashes equal, each a separate `GDN340MArenaSession` arena (`gdn340m_arena.py:37-58`). Caveat: `graph_fused_conv` is not graph-captured; it is the same `fused`/`use_fused_conv=True` configuration as `fused_conv_eager` (`p8_gdn340m_canonical_prefill.py:33-38`). This artifact is initial-state evidence, not WP3 graph evidence. |
| H2 logits finite | **OPEN** | `p8_gdn340m_canonical_prefill.py:46-58` records only S/hist finite; `:212` `all_finite` and `:217` `pass` still ignore logits. The new artifact has no `logits_finite` field. Protocol `PHASE_III_GDN340M_PROTOCOL.md:73` still requires “Full logits … finite.” |
| H3 vacuous config booleans | **OPEN** | New WP1 script still uses `getattr(cfg, "use_short_conv", True)` / `getattr(cfg, "tie_word_embeddings", False)` at `:139-142` and hardcodes both in the artifact `config` at `:187-191`; WP0 script is byte-identical to the audited version (`:74-75,87`); the author `GPTConfig` has neither field (`third_party/TriadicLinearAttention/model.py:26-38`). The new manifest v2 does not add a config check. |
| H4 oracle parity | **PARTIAL** | Logits parity is closed (1.83e-6, top1). The plan `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:203` also requires 24 recurrent states and conv histories; the oracle records only their shapes (`p8_gdn340m_oracle_parity.py:60-71`). |
| M1 same-process determinism | **CLOSED** | Old/new artifacts are separate runs with identical prompt/state/logits SHAs (§6.1). The new artifact’s `determinism` block is still same-process, but the cross-artifact pair is stronger. Add the pair (or a `cross_run` field) to manifest v2 for self-contained evidence. |
| M2 sharing/rebinding evidence | **PARTIAL** | Each arm now owns a `StaticStateArena` and `load_cache` `copy_`s into it (`gdn340m_arena.py:37-58`), so sharing is much less likely than with dict deepcopy; the script still records no `data_ptr` distinctness or post-decode invariance. |
| M3 manifest fail-open | **OPEN** | `build_phase_iii_wp01_manifest_v2.py:20-24,28-30,47-59,65-71` still selects by filename and never validates `pass`/`exit_code` or cross-checks the artifact checkpoint SHA. The 10/10 worktree hashes are correct, but a newer failing artifact would still be pinned and exit 0. |
| M4 provenance coverage | **PARTIAL** | Manifest v2 pins three scripts, protocol, sidecar, artifacts, provenance; it does not hash `gdn340m_arena.py`, `static_state_arena.py`, `fused_conv_update.py`, `gdn340m_adapter.py`, or `build_phase_iii_wp01_manifest_v2.py`. `git_head=ebbd1af` covers the tracked dependencies, but no dirty-state flag exists, and the pins are worktree-CRLF rather than Git-blob bytes (N6). |
| M5 FP32 dtype contract | **OPEN** | The arena forces `dtype=torch.float32, conv_dtype=torch.float32` (`gdn340m_arena.py:37-41`), but the WP1 artifact still records only shapes, not dtypes. |
| M6 CPU/meta test evidence | **PARTIAL** | The log proves 20 tests passed, but it has no command, test selection, or exit code; WP0 still calls `torch.cuda.get_device_name(0)` unconditionally (`p8_gdn340m_wp0_geometry.py:83`). |
| M7 per-layer geometry | **OPEN** | Still layer-0 only (`p8_gdn340m_wp0_geometry.py:42-52`; `p8_gdn340m_canonical_prefill.py:69-81`). |
| M8 `--ckpt` identity | **OPEN** | Still hashes `args.ckpt` while loading `args.ckpt.parent` (`p8_gdn340m_canonical_prefill.py:115,131,186`). |
| M9 peak memory | **OPEN** | Still resets before model load (`:129,131-132,179`), so 1,713 MiB includes weights. |
| L1-L10 | **OPEN (low)** | Chunked hashing, timestamp/argv, hardcoded branch/root, failure artifacts, index, deduplication, etc. are unchanged. |

### 6.3 New closure-specific findings

- **N1 (MEDIUM) — the freeze sidecar is post hoc.** `PHASE_III_GDN340M_PROTOCOL.md.sha256:3` says `frozen_utc=2026-12-08T17:45:50.7216801Z`, after the new WP1 run (`gdn340m_canonical_prefill_20261209_014428.json`, `generated_utc=17:44:54Z`) and the oracle run (`...014502.json`, `generated_utc=17:45:22Z`). File mtimes (protocol 17:44:21, prefill script 17:43:23, oracle script 17:43:39) are before the runs, so the amended protocol was probably written before the run, but the sidecar itself does not establish pre-registration. It also omits a git parent/commit field.
- **N2 (MEDIUM) — the oracle prompt is not reconstructible from the artifact.** `p8_gdn340m_oracle_parity.py:66-67` records only `seed`, `len`, `token_sha256`; no `token_ids`. The prompt is generated on CUDA (`:47`) with `torch.manual_seed` only (no `torch.cuda.manual_seed_all`), so the exact 32 token IDs cannot be recovered from the artifact alone. The canonical WP1 artifact does store `token_ids`.
- **N3 (MEDIUM) — the oracle mode is not pinned in the artifact.** `p8_gdn340m_oracle_parity.py:52` calls `load_fla_reference(..., attn_mode="chunk")`, but the adapter’s acceptance note says the pre-registered official path is `attn_mode="fused_recurrent"` (`gdn340m_adapter.py:1037-1039`). The artifact records no `attn_mode`/`fuse_norm`, so a reviewer cannot tell which official path produced the tolerance. Record the mode and either use `fused_recurrent` or justify `chunk` in the protocol.
- **N4 (LOW/MEDIUM) — the pytest log has no invocation or exit code.** `gdn340m_wp0_pytest.log:1-2` is only the progress dots and `20 passed in 9.12s`; it does not identify `tests/test_gdn340m_adapter.py` or prove the CPU/meta tests ran. Record the command, test selection, and exit code in the log/sidecar.
- **N5 (LOW) — `graph_fused_conv` is not graph-captured.** `ARMS` maps it to `("fused", True)` (`p8_gdn340m_canonical_prefill.py:37`), identical to `fused_conv_eager`; no `CUDAGraph` is created. This is acceptable for initial-state equality but must not be cited as graph validation.
- **N6 (HIGH, packaging) — manifest v2 pins worktree CRLF bytes, not the committed Git blobs.** `build_phase_iii_wp01_manifest_v2.py:16-17` hashes `p.read_bytes()` with no LF canonicalization; the entries at `:39-46` and provenance at `:58` therefore pin the Windows worktree bytes (and `bytes` sizes). Recomputed against `972b811` Git blobs, 7/10 entries differ: WP0 artifact `468e4ba9…` vs Git `7a354a1c…`; new WP1 artifact `38034645…` vs Git `fd0e43fa…`; oracle artifact `3fb4e83b…` vs Git `1b6d6e78…`; protocol `3e974a92…` vs Git `5af98c29…`; sidecar `7fd093ba…` vs Git `d837a6f6…`; prefill script `bdec8f52…` vs Git `d2ffbc14…`; provenance v2 `26237bc8…` vs Git `0c888ca5…`. Only the pytest log, WP0 script, and oracle script match both. `.gitattributes:3-4` forces `*.md`/`*.py` to `eol=lf`, so a fresh checkout cannot reproduce the `.md`/`.py` pins even on this Windows host; JSON pins are also platform-dependent. The original v1 manifest has the same defect. **Fix**: adopt the P6 v2 pattern—hash canonical LF bytes and record both `worktree_sha256` and `git_sha256` (or only the Git blob hash) in manifest v3 and the sidecar.

### 6.4 Exact remaining conditions

| ID | Remaining condition | Closes |
|---|---|---|
| **R1** | Add `torch.isfinite(logits1).all()` and `torch.isfinite(logits2).all()`, record `logits_finite`, and AND it into `out["pass"]` at `p8_gdn340m_canonical_prefill.py:212,217`; produce a new WP1 artifact. | H2 |
| **R2** | Replace the `getattr` defaults at `p8_gdn340m_canonical_prefill.py:139-142` and the hardcoded `config` block at `:187-191` (and WP0 `:74-75,87`) with actual `config.json`/`hf_cfg` reads; record `config_source`; rerun WP0/WP1 and pin in a manifest v3. | H3 |
| **R3** | Compare all 24 canonical S and conv_hist values against the FLA reference, with pre-registered rel-L2/max-abs, not just logits; extend `p8_gdn340m_oracle_parity.py:60-74`. | H4 state/hist |
| **R4** | Make the freeze record pre-run (commit-before-run) or explicitly label it post-run; add a git parent/commit. | N1 |
| **R5** | Record oracle `token_ids`, `attn_mode`, `fuse_norm`, and CUDA RNG seed; use `fused_recurrent` or document `chunk`. | N2, N3 |
| **R6** | Record the pytest command, test selection, log path, and exit code; guard the WP0 CUDA logging call or state the host requirement. | M6, N4 |
| **R7** | Make manifest v2/v3 fail closed on `pass`/`exit_code` and checkpoint-SHA equality; add arena/static/fused/adapter/builder hashes and a dirty-state flag. | M3, M4 |
| **R8** | Add `data_ptr`/post-decode invariance (M2), dtype records (M5), per-layer geometry (M7), exact `--ckpt` binding (M8), and split peak memory (M9). | M2, M5, M7-M9 |
| **R9** | Address the L1-L10 hygiene items in the same cleanup pass. | L1-L10 |
| **R10** | Canonicalize all manifest/sidecar text hashes to LF or record both worktree and Git-blob SHA; do not claim “10/10” until the pins reproduce from `git cat-file`. | N6 |

### 6.5 Closure sign-off

**CA verdict: CONDITIONAL.** H1 (four named arm initial states) and the protocol-level H4 logits parity are verified and closed; the old/new artifact pair also closes M1. The remaining **gate** HIGH items are **R1 (logits finiteness, H2)** and **R2 (config booleans, H3)**; the plan-level oracle state/hist parity (R3) remains open, and N6 is a separate HIGH packaging defect (manifest pins are worktree-only; R10). The four-arm artifact may be cited as initial-state evidence; it may **not** be cited as graph validation (N5) or as a full WP1 sign-off until R1-R3 are closed.

**Permitted wording now**

- “Four named arm initial states are equal: `baseline_two_pass`, `fused_eager`, `fused_conv_eager`, `graph_fused_conv`; all 24 layer hashes equal the canonical state SHA `9e40d162…`.”
- “Official FLA logits parity on the 32-token prompt: max positional rel-L2 `1.83e-6` (tolerance `1e-2`), top-1 agreement 100%.”
- “WP0: 20 pytest tests passed; manifest v2 matches 10/10 selected **worktree** files (Git-blob pins are 3/10 until canonicalized; N6).”

**Still forbidden**

- “WP1 PASS” or “full WP1 closed” — H2/H3 remain and state/hist oracle parity is unmeasured.
- “Full oracle parity” — only logits were compared.
- “Logits are finite” — no artifact field/check exists.
- “Manifest v2 10/10” without specifying **worktree** bytes — 7/10 pins do not match the `972b811` Git blobs (N6).
- “Protocol freeze preceded the run” based on the sidecar timestamp — it postdates both runs.
- “Graph arm validated” — `graph_fused_conv` is not captured; it is a fused-conv arena with a graph label.
- Any GDN-340M speedup, `SYSTEM_GATE_SUPPORTED`, cross-model-transfer, or composition with E4/Phase I numbers.

*Closure section appended read-only at requested snapshot `972b811`; current HEAD `ea0490d` adds only the WP5 confirmatory protocol/sidecar. Re-audit after R1-R3 produce a new WP1 artifact.*
