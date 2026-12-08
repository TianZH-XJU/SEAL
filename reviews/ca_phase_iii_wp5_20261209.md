# CA Code Audit — Phase III GDN-340M Final (WP5 v2 / WP6 tree)

**Role**: CA (code/artifact auditor)
**Date**: 2026-12-09
**Branch / snapshot**: `phase-iii-gdn340m`, task pin **HEAD `0ef0d6e46047f54b8cc71d5530772c702a599cbd`**. The audited `p8_gdn340m_*.py` scripts and `phase_iii_gdn340m_manifest_v2.json` are **byte-identical to `e1a00eb`**; `45f4f4c` adds WP6 amortization, `ef27d7e` adds `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`, and `0ef0d6e` adds `EXPERIMENT_LOG.md`. None of those commits changes the audited code. `paper/`, `submission/paper/` and `PAPER_DRAFT.md` are untouched since `ccbac4e` (`git diff --name-status ccbac4e..HEAD -- paper/ submission/paper/ PAPER_DRAFT.md` is empty).
**Read-only**: no source, artifact, manifest or signed report was modified. Only this report was written. No GPU replay was performed; hashes, artifact fields and code paths were verified statically, and the 50-seed bootstrap interval was independently recomputed from the stored per-seed medians with the same code and seed.
**Concurrent work (not audited)**: during the audit an untracked `triadic-gdn-inference/results/phase_iii/gdn340m_confirmatory_v3_50seed_20261209_023057.log` appeared (new seeds `202656xx`), plus `da/ea/np/rm_phase_iii_wp5_20261209.md` from other roles. The v3 run is not in manifest v2 and is outside this verdict; all `file:line` below apply to the frozen v2 evidence at `0ef0d6e`.
**Verdict**: **CONDITIONAL — no CA SIGN.** The measured numbers are sound and reproduce; the blockers are evidence/gate integrity (B1/B2), a stale WP0/WP1 manifest entry (B3), and a default-seed reproducibility defect (B4). There is no numerical contradiction.

---

## 0. Independent pins (recomputed)

| Item | Value | Result |
|---|---|---|
| Checkpoint | `checkpoints/gdn340m/model.safetensors`, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551`, 1,598,174,184 B | matches every artifact + provenance + protocol §1 |
| Confirmatory v2 | `gdn340m_confirmatory_v2_50seed_20261209_020250.json`, 653,172 B, canonical LF `916d28de…a7f8bf`, worktree `1130928c…204b0a00` | matches manifest/provenance; `pass=true`, `exit_code=0` |
| Full-state v2 | `gdn340m_full_state_v2_20261209_020847.json`, 262,344 B, canonical LF `9dc5823d…604c1fa`, worktree `6ec09bba…03285a6` | matches; `summary 5/5`, `pass=true`, `exit_code=0` |
| Gate v2 | `gdn340m_gate_v2_20261209_020847.json`, 2,144 B, canonical LF `e8aaf575…25401731`, worktree `7798b6ce…cfabe0` | matches; `SYSTEM_GATE_SUPPORTED` |
| Oracle state | `gdn340m_oracle_parity_state_20261209_021055.json`, 15,574 B, canonical LF `8dae0157…569e2e0b`, worktree `5e19640f…a29514ba` | matches; `pass=true`, 24 layers |
| Aligned smoke | `gdn340m_arena_smoke_aligned_20261209_015941.json`, 1,357 B | matches; `pass=true` |
| 200-step stress | `gdn340m_graph_stress_20261209_015906.json`, 4,929 B | matches; `pass=true` |
| Isolation | `gdn340m_isolation_20261209_020949.json`, 9,620 B | matches; C0/C2 pass |
| WP0/WP1 | `gdn340m_wp0_geometry_20261209_012936.json` (227,732 B) and `gdn340m_canonical_prefill_20261209_014428.json` (64,032 B) | hashes match, **but see B3: both predate the current scripts' logits/config fixes** |
| WP0 pytest | `gdn340m_wp0_pytest.log`, 204 B, SHA256 `6c7fed4c…e3cda5` | UTF-16LE (BOM `ff fe`), see M2 |
| Audited scripts | `four_arm` `1fa9b1dc…6cda3c8`, `full_state` `68b2337b…84f15ebc`, `arena_smoke` `01341649…e76fb5b1`, `gate` `6003acb9…25af9359`, `oracle_parity` `5e74547f…d62e4382`, `graph_stress` `3b2d02b2…fe0e98ea`, `isolation` `6f462547…431fc068`, `canonical_prefill` `3bd82992…c206c05e`, `wp0_geometry` `30b1b71c…d0b2efe`, `gdn340m_arena.py` `fc488a96…52dbb1d` | all match manifest/provenance |
| Manifest | 25 entries, `n_entries=25`, 5 quarantined entries | 25/25 reproduce with the builder's byte-level `_canon`; 24/25 are literally text-LF (M2) |

---

## 1. Verification matrix for the requested final checks

| # | Check | Result | Basis |
|---|---|---|---|
| 1 | `p8_gdn340m_four_arm.py`: aligned 127 prefill + 128th token, 3 warmups all arms, fail-closed pass/exit, finite/pointer | **PARTIAL** | Alignment is correct: 128-token prompt, `canonical_prefill(prompt[:, :-1])` = 127, first decode = `prompt[0,-1]` (`:176-178`). Outer warmup is 3 (`:86-89`), but the graph arm also gets 3 capture warmups (`:67-69`) = 6 total; metadata records 3 (`:211`). Exit/pass are fail-closed on correctness + pointer + **first-logit** finite (`:224-228`), but `state_digest` (`:54-62`) and `logits_finite` (`:137`) do not check later steps / all 24 S/conv. **B1**; warmup **M4**. |
| 2 | `p8_gdn340m_full_state.py`: aligned 127+1, 5 seeds 20265502–06, steps 1/2/4/8/16, full logits/S/conv | **PASS on artifact; default-seed defect** | Alignment `:149-151`; `CAPTURE_STEPS=(1,2,4,8,16)` `:36`; artifact seeds `20265502–20265506`, 5/5 pass, 24 layers, all S/C SHA equal, max rel-L2 `0.0`; tokens match (`gdn340m_full_state_v2…json`). Script default is `20265002–20265006` (`:136`), not the protocol block. **B4.** |
| 3 | `p8_gdn340m_arena_smoke.py`: aligned smoke | **PASS numerically; pass criteria incomplete** | `:64-65` uses 127 prefill + 128th prompt token; artifact graph vs arena logits/state exact, pointers stable, `dict_cmp` `rel_l2=0`/`sha_equal=true`, `dict_state_match=true`. `pass` at `:135-136` omits the dict parity fields computed at `:82-83`. **M1.** |
| 4 | `p8_gdn340m_graph_stress.py`: 200 steps/pointers | **PASS** | `STEPS=(1,2,8,32,200)` `:29`; 200-step artifact `logits_finite=true`, `pointer_stable_after=true`, `pointers_unchanged=true`, snapshot state finite/pointer-stable at all ladder points (`:76-93`, `:110-111`). |
| 5 | `p8_gdn340m_isolation.py`: C0/C2 | **PASS** | C0 two independent arenas: logits + all 24 S/C SHA equal (`:71-78`); C2 dict vs arena logits SHA equal (`:80-86`); `pass` true (`:98`). C2 state is intentionally not gated (note at `:86`). |
| 6 | `p8_gdn340m_gate.py`: expected seed sets, CI/correctness/full-state AND | **PARTIAL** | Seed equality + lengths are checked (`:28-35`); CI lower > 1.2 (`:36-37`), `correctness_graph_vs_conv_all` (`:38`), `summary.all_pass` (`:39`), AND at `:52-53`. **But the gate does not read `c["pass"]`/`c["exit_code"]`, `f["exit_code"]`, `summary.n_seeds/n_pass`, `metadata.capture_steps`, the protocol string, or the checkpoint SHA** — protocol condition 4 (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md:29`) is not enforced. **B2.** |
| 7 | `p8_gdn340m_oracle_parity.py`: FLA fused_recurrent logits + 24 S/conv parity | **PASS numerically; label caveat** | 32-token prompt; max positional rel-L2 `1.8317202830e-6`, mean `5.3745117e-7`, top-1 `true`; 24 layers max S `9.4630809e-7`, conv `5.8480346e-7`; `pass=true`, `exit_code=0`. The script calls `load_fla_reference(..., device="cpu", attn_mode="fused_recurrent")` (`:58`), which under `_fla_cpu_context` patches `fused_recurrent_gated_delta_rule` to `_cpu_recurrent` (`gdn340m_adapter.py:952,971-972`); the official Triton fused_recurrent kernel did not run. **M3.** |
| 8 | Consolidated manifest v2: 25/25 canonical LF, 5 quarantined | **25/25 byte-rule; 24/25 strict text** | All 25 `sha256`/`bytes` reproduce with the builder's `_canon` (`build_phase_iii_gdn340m_manifest_v2.py:16-20`). 24/25 are literally UTF-8 LF text; `gdn340m_wp0_pytest.log` is UTF-16LE and is raw-hashed (`6c7fed4c…`), so the manifest's "canonical LF-normalized text bytes" (`phase_iii_gdn340m_manifest_v2.json:3`) is inaccurate for that entry. 5 quarantine entries exist (`:204-229`). **M2.** |
| 9 | v1.9/paper untouched | **PASS** | No diff in `paper/`, `submission/paper/`, `PAPER_DRAFT.md` from `ccbac4e` to `HEAD`; last paper commit is `ccbac4e`. E32 is a submission artifact doc, not a paper edit. |

**Independent numeric checks that pass**

- Confirmatory: 50 unique seeds `20265402–20265451`; every seed has 4 arms × 17-entry state chains and 16-token generations; all four arms' **initial** `state_chain[0]` are equal on all 50 seeds; A3 vs A2 `state_chain` and `first_logit_sha256` equal **50/50**; all four arms' generated tokens equal on **50/50** (A0/A1 state chains differ numerically from A2/A3, as expected for different recurrent kernels).
- Ratios: recomputed from stored `decode_wall_ms_per_token`; all match the artifact exactly. Bootstrap with `random.Random(20261205)` and `n_boot=10000` reproduces the published intervals exactly: graph `2.9289904980461086 [2.8750780371453946, 2.9890871127088467]`, fused_conv `1.1370468476 [1.1065250734, 1.1682004252]`, fused `1.0629111610 [1.0380340345, 1.0874324963]`.
- Full-state: 5 seeds `20265502–20265506`, 5 steps, 24 layers; every S/conv `sha_equal=true`; `max_{logits,S,C}_rel_l2 = 0.0`; 5/5 pass, pointer stable.
- Oracle: 24 layers; all 24 S/conv rows present; tolerances `1e-2` met by >3 orders of magnitude.
- Stress/isolation/smoke: all `pass=true`, `exit_code=0`; no OOM; the stress artifact records `logits_finite=true` and finite state snapshots, and the smoke records exact dict/arena comparisons.

---

## 2. Blocking findings

### B1 — Four-arm finite evidence is only the first decode step; a shared NaN at step ≥2 still passes (HIGH)

- `p8_gdn340m_four_arm.py:137` sets `"logits_finite"` from `first_logits` only.
- `p8_gdn340m_four_arm.py:54-62` `state_digest` reduces each layer's S/conv to `norm/mean/max/min` and hashes them; it never calls `torch.isfinite` on S/conv or on later logits.
- `p8_gdn340m_four_arm.py:224-228` `out["pass"]` ANDs `correctness_graph_vs_conv_all` with `r[a]["pointer_stable"] and r[a]["logits_finite"]` only.
- Protocol condition 4 is explicit: "no OOM/non-finite/pointer instability" (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md:29`).

**Failure mode**: if A2 and A3 both produce NaN at step 3 (same kernels, same state), `S.norm()/mean/max/min` are all NaN and the digests match; the generated tokens are whatever `argmax` returns for the identical NaN tensors (not semantically meaningful, but deterministic); the first-step logits were finite; `pointer_stable` is true. `correctness_graph_vs_conv_all=true`, `logits_finite=true`, `pass=true`, `exit_code=0`. The 50-seed artifact records no per-step finite field and no full S/conv values, so this cannot be checked post hoc. The 5-seed full-state v2 (seeds `20265502–06`) and the 200-step stress (seed `20265001`) are **different seeds** from the confirmatory block; they do not close condition 4 for the gate-bearing 50 seeds.

**Fix (C1)**: add `torch.isfinite` checks on every step's logits and all 24 layers' S/conv (or at least a per-step `S_finite`/`C_finite` AND), record `all_finite`/`finite_steps`, AND into `pass`/`exit_code`, and rerun the 50 seeds under a new run ID. A cheaper alternative is a separate per-seed full-state finite scan on `20265402–51`; the artifact must carry the field, not just a digest.

### B2 — The gate does not enforce protocol condition 4 and ignores the artifacts' `pass`/`exit_code` (HIGH)

- `p8_gdn340m_gate.py:36` reads only the graph CI; `:37` numeric; `:38` correctness; `:39` full-state `summary.all_pass`; `:52-53` verdict is `numeric AND correctness AND full`.
- The protocol gate has four conditions, including "no OOM/non-finite/pointer instability" (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md:29`).
- The gate never reads `c["pass"]`, `c["exit_code"]`, `f["exit_code"]`, `f["summary"]["n_seeds"]`, `f["summary"]["n_pass"]`, `f["metadata"]["capture_steps"]`, `f["metadata"]["protocol"]`, or the checkpoint SHA.

**Failure mode**: a confirmatory artifact with `pass=false`/`exit_code=1` because of pointer instability or a non-finite state, but with `correctness_graph_vs_conv_all=true`, still yields `SYSTEM_GATE_SUPPORTED`. The same applies to a full-state artifact with `exit_code=1` but `summary.all_pass=true`, or a full-state artifact with the right seed list but wrong `capture_steps`/protocol. The current gate artifact is correct on these fields, so the published verdict happens to be right; the script is nevertheless fail-open on the pre-registered gate.

**Fix (C2)**: require `c.get("pass") is True and c.get("exit_code") == 0`, `f.get("exit_code") == 0`, `f["summary"]["n_seeds"] == 5 and f["summary"]["n_pass"] == 5`, `f["metadata"]["capture_steps"] == [1,2,4,8,16]`, the aligned protocol string, and `c["metadata"]["ckpt_sha256"] == f["metadata"]["ckpt_sha256"]`; re-emit the gate artifact under a new ID.

### B3 — The pinned WP0/WP1 artifacts predate the current scripts' logits-finite and config fixes (HIGH, manifest-level)

- The pinned WP1 artifact `gdn340m_canonical_prefill_20261209_014428.json:2499` records `all_finite: true` but has **no `logits_finite` field** and no full-logits check. At commit `972b811`, `p8_gdn340m_canonical_prefill.py:212` computed `all_finite` from S/hist only; the current script added `logits_finite` (`:207`) and included logits in `all_finite` (`:218-219`) only at `96d6981`, after the artifact was generated at 01:44.
- The consolidated manifest pins the old artifact as `status: current` (`phase_iii_gdn340m_manifest_v2.json:15-21`) alongside the new script hash. Protocol §3.6 requires "Full logits and all 24 layer states are finite" (`PHASE_III_GDN340M_PROTOCOL.md:72-73`); the pinned artifact does not evidence the logits half.
- The pinned WP0 artifact `gdn340m_wp0_geometry_20261209_012936.json:42-43` has `use_short_conv`/`tie_word_embeddings` values but **no `config_source`**; it was generated at 01:29 by the `getattr`-default script. The current script reads `config.json` and records `config_source` (`p8_gdn340m_wp0_geometry.py:75-77`), but no new WP0 artifact was produced. This is the prior CA's R2 condition.

**Impact**: the WP5 2.929 gate does not depend on the WP1 logits check, but the consolidated 25-entry manifest claims the WP0/WP1 entries are "current" while their gate fields are incomplete. A reviewer cannot reproduce the protocol's full-logits-finite gate from the frozen WP1 artifact. **Fix (C3)**: rerun the canonical prefill (cheap) and WP0 with the current scripts, new run IDs, record `logits_finite`/`all_finite`/`config_source`, and update the manifest. If the WP1 logits gate is intentionally out of scope, amend the protocol/manifest and do not call the WP1 entry "current".

### B4 — `p8_gdn340m_full_state.py` default seeds are the wrong block (MEDIUM, reproducibility)

- `p8_gdn340m_full_state.py:136`: `default=list(range(20265002, 20265007))`.
- The protocol and the frozen artifact use `20265502–20265506` (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md:19`; `gdn340m_full_state_v2…json` metadata).
- `p8_gdn340m_four_arm.py:162` has the same `20265002–20265007` default; the 50-seed confirmatory run used `20265402–202651` via explicit CLI, but the exact argv is not recorded in the artifact metadata.

**Impact**: a clean default invocation produces a non-protocol artifact. The gate's expected-seed check would reject it if invoked with the protocol seeds, but the scripts do not encode the final protocol and the final run command is not reconstructible from the artifact alone. **Fix (C4)**: default to `20265502–06` (full-state) and `20265402–51` (confirmatory), or require explicit `--seeds` and record `argv`/`run_command` in metadata.

---

## 3. Non-blocking findings that must be disclosed/fixed before paper use

### M1 — Smoke `pass` omits the only direct dict-vs-arena parity (`p8_gdn340m_arena_smoke.py:135-136`)

`dict_cmp["sha_equal"]` and `dict_state_match` are computed at `:82-83` and recorded at `:126-128`, but `pass` gates only `graph_ok ∧ graph_cmp.sha_equal ∧ graph_state_match ∧ pointer_*`. The current artifact has `dict_cmp.sha_equal=true` and `dict_state_match=true`, but a future fused-conv regression that breaks the dict path while keeping graph==arena would still yield `pass=true`. This is the prior CA's M1, still open. Fix: AND both dict fields into `pass`.

### M2 — "25/25 canonical LF" is 24/25 strict text; the WP0 pytest log is UTF-16LE (`build_phase_iii_gdn340m_manifest_v2.py:16-20`)

`_canon` replaces `b"\r\n"` with `b"\n"` only at the byte level. The `gdn340m_wp0_pytest.log` is UTF-16LE with BOM `ff fe` (204 B); its bytes contain `0d 00 0a 00`, so no `\r\n` replacement occurs and the manifest's `sha256` `6c7fed4c…` equals the **raw** file, not an LF-normalized UTF-8 text. The hash is reproducible and the entry has no `worktree_sha256` because raw==canonical, but the manifest's `hash_mode` at `phase_iii_gdn340m_manifest_v2.json:3` is inaccurate for this entry. Fix: decode `.log` as UTF-16 when a BOM is present (or hash it raw and label it binary), then regenerate the manifest and the E32 "canonical LF" sentence (`E32_GDN340M_RUNTIME_EVIDENCE.md:80`).

The manifest builder is also fail-open: `build_phase_iii_gdn340m_manifest_v2.py:60-68` pins entries without checking `pass`/`exit_code`; `:107` always returns 0; there is no checkpoint-SHA cross-check across artifacts. The current entries are hashes-correct, but a failing artifact would still be pinned as "current". This is the prior CA's M3/R7. Fix: assert `pass is True`/`exit_code == 0` for the gate-bearing artifacts, cross-check `ckpt_sha256`, and return nonzero on mismatch.

### M3 — The oracle's "official FLA fused_recurrent" label is not literally what ran (`p8_gdn340m_oracle_parity.py:58`, `gdn340m_adapter.py:952,971-972`)

The script calls `load_fla_reference(..., device="cpu", attn_mode="fused_recurrent")`. On CPU, `_fla_cpu_context` replaces `fused_recurrent_gated_delta_rule` with `_cpu_recurrent`, a pure-torch re-derivation of the fused-recurrent algebra that then calls FLA's `naive_recurrent_triadic_gdn`. The artifact records `"attn_mode": "fused_recurrent"` (`:89`), and E32/EXPERIMENT_LOG say "Official FLA `fused_recurrent`" (`E32…md:25`; `EXPERIMENT_LOG.md` E33). The official Triton fused_recurrent kernel did **not** run. The 24-layer S/conv parity is still a valid comparison against the official FLA model code/weights, but the paper wording must say "official FLA model, CPU fused-recurrent shim" or the run must be repeated on CUDA with the official kernel. If the paper claims the official kernel, this is blocking.

### M4 — Warmup is not equal across arms: graph gets 6 decode warmups, others 3 (`p8_gdn340m_four_arm.py:67-69,86-89`)

`capture()` performs 3 warmup decode steps; `run_arm` adds 3 outer warmup steps before capture. The graph arm therefore executes 6 warmup decodes, while A0/A1/A2 execute 3. The timed sequence always starts from a reloaded canonical cache, and 2.929 is far above the 1.2 threshold, so the gate conclusion is robust, but the artifact metadata `"warmup_steps_per_arm": 3` (`:211`) and the protocol wording "Each arm receives 3 warmup decode steps" (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md:13`) are not literally true for A3. Fix: count the capture warmup inside the 3, or record `capture_warmup_steps=3` / `total_warmup_steps=6` and disclose the asymmetry.

### M5 — Gate provenance/output hygiene (`p8_gdn340m_gate.py:10-11,44,65`)

- `:44` stores the confirmatory seed list under `"run_id"`; a `run_id` should be a scalar and the seed list should have its own key.
- The gate JSON has no `exit_code` field, although the script returns 0/1 (`:65`); `results/AGENTS.md` requires every JSON to carry `exit_code`.
- `sha()` hashes raw worktree bytes (`:10-11`), so the gate records `1130928c…`/`6ec09bba…` for the confirmatory/full-state artifacts while the manifest's primary hashes are the canonical LF `916d28de…`/`9dc5823d…`. Both are recoverable via the manifest's `worktree_sha256`, but the gate should record the canonical hash (or both).
- `full` trusts `summary.all_pass`; it does not verify `summary.n_seeds/n_pass` or `metadata.capture_steps` (covered in B2).

### M6 — The consolidated manifest does not pin the adapter/kernels/builder; new WP6/E32 are outside the 25 entries

The provenance hashes the 9 p8 scripts + `gdn340m_arena.py`, but not `gdn340m_adapter.py`, `static_state_arena.py`, `fused_conv_update.py`, `triadic_decode_fused.py`, `triadic_decode_two_pass.py`, or `build_phase_iii_gdn340m_manifest_v2.py`. The code paths that produce the state/logits are therefore not reproducible from the manifest alone; `git_head=96d6981` covers them only if the worktree is clean and the reader knows to check out that tree. The new WP6 amortization artifact (`gdn340m_amortization_20261209_021844.json`) and E32 doc are not in manifest v2; they must not be cited as CA-signed evidence.

---

## 4. What is correct (so CONDITIONAL is not read as a numerical rejection)

- **Aligned protocol is real in the new artifacts**: smoke, full-state, four-arm, stress and isolation all prefill 127 tokens and use the 128th prompt token as the first decode (`four_arm:176-178`, `full_state:149-151`, `arena_smoke:64-65`, `graph_stress:54-56`, `isolation:67-69`). The prior H3 mislabel is closed in code and in the v2 artifacts' metadata.
- **The 50-seed measurement is internally coherent and reproducible**: 50 unique new seeds; 4 arms × 17-entry state chains; initial digests equal across all arms; A3 vs A2 state chain and first-logit SHA exact 50/50; all four arms generate identical 16-token chains on 50/50; the 2.929 point estimate and its [2.875, 2.989] interval reproduce exactly from the stored per-seed medians.
- **Full-state is exact**: 5 seeds × steps 1/2/4/8/16 × 24 layers; full logits, S and conv_hist all SHA-equal, `max_rel_l2=0.0`, tokens match 5/5, pointers stable.
- **Stress/isolation/smoke are real**: 200-step graph replay is finite and pointer-stable; C0 two independent arenas are exact on all 24 S/C; C2 arena-vs-dict logits are exact; the smoke's graph-vs-arena and dict-vs-arena comparisons are exact on its seed.
- **Oracle parity is strong**: 32-token logits max positional rel-L2 `1.83e-6` (tolerance `1e-2`), top-1 100%, 24 recurrent states `9.46e-7`, 24 conv histories `5.85e-7` — a real official-FLA-model comparison, subject to the M3 backend label.
- **Manifest pins are byte-accurate**: all 25 entries reproduce under the builder's `_canon`; 5 pre-fix artifacts are quarantined with reasons; the consolidated manifest is a genuine improvement over the v1 worktree-only pins.
- **Paper is untouched**: `paper/`, `submission/paper/` and `PAPER_DRAFT.md` have no diff from `ccbac4e`; the 2.929 result has not been written into the paper.

---

## 5. Conditions for CA SIGN

| ID | Condition | Closes |
|---|---|---|
| **C1** | Add per-step `torch.isfinite` checks for logits and all 24 S/conv to `four_arm` (or a separate full-state finite scan on seeds `20265402–51`), AND into `pass`/`exit_code`, and produce a new 50-seed artifact. | B1; protocol condition 4 |
| **C2** | Make `p8_gdn340m_gate.py` enforce all four protocol conditions: `c.pass is True`, `c.exit_code == 0`, `f.exit_code == 0`, `n_seeds/n_pass == 5`, `capture_steps == [1,2,4,8,16]`, aligned protocol, ckpt-SHA equality; re-emit the gate. | B2; prior C4 |
| **C3** | Regenerate the WP1 canonical prefill artifact with `logits_finite`/`all_finite` covering logits, and the WP0 artifact with `config_source`; new run IDs; update manifest v2 (or explicitly narrow the WP0/WP1 gate and status). | B3; prior R1/R2 |
| **C4** | Fix `full_state.py:136` (and `four_arm.py:162`) defaults to the protocol seed blocks, or require explicit `--seeds` and record `argv`/`run_command` in metadata. | B4 |
| **C5** | Non-blocking cleanup before paper use: AND dict parity into smoke `pass` (M1); fix manifest UTF-16/`_canon` wording and make the builder fail closed (M2); relabel or rerun the oracle on the official fused_recurrent kernel (M3); record/disclose graph capture warmup (M4); fix gate `run_id`/`exit_code`/canonical hashes (M5); pin adapter/kernels/builder and exclude WP6/E32 from the signed 25 (M6). | M1-M6 |
| **C6** | No paper claim until the five-role chain signs; keep 2.929 as GDN-340M-only and do not compose it with E4 4.774× or Phase I 1.809×. | protocol boundary |

**Minimum to lift to SIGN**: C1 + C2 + C3, with new immutable artifacts and a regenerated manifest. C4 is required for a clean reproduction but does not change the current artifact's content. C5 is paper-hygiene.

---

## 6. Overall

**CA verdict: CONDITIONAL — no CA SIGN.** The confirmatory numbers are not in doubt: the 2.929× [2.875, 2.989] interval reproduces exactly, A3 vs A2 is exact 50/50, full-state is 5/5 with zero rel-L2, and the 200-step/C0/C2 evidence is real. The blockers are that the four-arm harness only proves first-step logits finite, the gate script does not enforce the pre-registered fourth condition (and ignores the artifacts' own `pass`/`exit_code`), the pinned WP0/WP1 artifacts predate the logits-finite/config fixes and therefore do not evidence the WP1 full-logits gate, and the full-state script's default seed block is not the protocol block. These are cheap, non-numerical fixes; until they are closed, the correct status is **"WP5 v2 numbers supported; gate and manifest not CA-signed."**

*CA audit read-only; only this report written at HEAD `0ef0d6e`. The audited p8 scripts are byte-identical to `e1a00eb`; `45f4f4c` (WP6), `ef27d7e` (E32) and `0ef0d6e` (EXPERIMENT_LOG) are outside this CA scope and outside the 25-entry manifest v2.*

---

## 7. v4 recheck (task pin `7fc3be6`; current HEAD `8a2bc4d`)

**Snapshot**: the requested pin `7fc3be6` moved during the audit. Current committed HEAD is **`8a2bc4d`** ("defaults match protocol seeds; manifest refresh"), and the worktree has further uncommitted edits from other roles (`p8_gdn340m_four_arm.py` 10,529 B, `p8_gdn340m_full_state.py` 9,220 B, `p8_gdn340m_gate.py` 5,479 B; sidecar/E32/review files). The committed `8a2bc4d` scripts are 9,542/8,997/4,996 B and are the basis of this recheck; the uncommitted worktree scripts are **not** audited. The worktree also contains an untracked `reviews/ca_phase_iii_wp5_v4_20261209.md` from another role; not mine.

**Verdict**: **CONDITIONAL — no SIGN.** The v4 numerical evidence is sound and the prior B1/B3 are closed; the defaults are fixed at `8a2bc4d`. Three blockers remain: the committed V4 protocol sidecar no longer matches manifest v3 (one of 27 entries fails at HEAD), the gate still trusts the full-state `summary.all_pass` without checking `n_seeds/n_pass`, and the graph arm still receives 6 warmup decodes while the protocol/metadata say 3. The worktree appears to contain further hardening, but it is uncommitted and unpinned.

### 7.1 Closed in v4

- **B1 (per-step finite)** — closed. `state_digest` checks `isfinite` on every layer's S and conv_hist and returns a flag (`p8_gdn340m_four_arm.py:54-64`); logits are checked every step (`:121`), state every step (`:129-131`), accumulated in `all_steps_finite` (`:144`), and required with `pointer_stable`/`logits_finite` for all four arms (`:231-235`), with non-zero exit on failure (`:236-242`). The v4 confirmatory artifact has `all_steps_finite=true`, `logits_finite=true`, `pointer_stable=true` for all 50×4 arm-rows; `pass=true`, `exit_code=0`.
- **B3 (WP0/WP1 stale)** — closed. `gdn340m_wp0_geometry_v2_20261209_023628.json` has `config_source` (the model `config.json`), `pass=true`, `exit_code=0`; `gdn340m_canonical_prefill_v3_20261209_023642.json` has `canonical_prefill.logits_finite=true`, `all_finite=true`, `pass=true`, `exit_code=0`. Manifest v3 pins both v2/v3 artifacts.
- **B4 (defaults)** — closed at committed `8a2bc4d`: `p8_gdn340m_four_arm.py:169` is `range(20265802, 20265852)` and `p8_gdn340m_full_state.py:136` is `range(20265902, 20265907)`. At the requested `7fc3be6` they were still the v3 blocks (`20265602-51` / `20265702-06`); commit `8a2bc4d` fixes them. The v4 run used explicit `--seeds`, so the artifacts were already correct.
- **B2 (gate health)** — the current gate does read `c.pass`, `c.exit_code`, `f.exit_code`, `n_seeds` (from `n_seeds_completed` or result count), `n_tokens=16`, `warmup=3`, aligned protocol, `capture_steps=[1,2,4,8,16]`, and ckpt-SHA equality (`p8_gdn340m_gate.py:36-52`); `gate_v4b_20261209_024432.json` has `health_gate=true`, `n_seeds=50`, `verdict=SYSTEM_GATE_SUPPORTED`. The non-b `gate_v4` is correctly quarantined in manifest v3.

### 7.2 Remaining blockers

**B1′ — Manifest v3 no longer verifies 27/27 at HEAD (HIGH, packaging/provenance).**
The committed V4 sidecar and the manifest disagree:

- `triadic-gdn-inference/results/manifests/phase_iii_gdn340m_manifest_v3.json` entry for `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V4.md.sha256` records `sha256=44e725778886b69706e851763e9bcad6f4825f9a3da402b126447ed8b0154b82`, `bytes=610` (the split-hash sidecar with `gate_sha256_at_freeze` + `gate_sha256_v4b` + note).
- The committed `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V4.md.sha256` at `8a2bc4d` is **434 B**, canonical `2ff7f203…5f97d2`, and still records only `gate_sha256=8f3c22…` (the **pre-fix** gate). The worktree file is 441 B / canonical `2ff7f203…` (also the single pre-fix hash).
- Consequence: 26/27 manifest entries verify at HEAD; the V4 sidecar entry fails. The split-hash note that documents the post-freeze gate hardening is not committed, and the committed sidecar pins the pre-fix gate while the passing `gate_v4b` was produced by the post-fix gate.
- The gate evidence is visible: `gdn340m_gate_v4_20261209_024432.json` (pre-fix) has `health_gate=false`, `n_seeds=null`, `INCONCLUSIVE`; `gdn340m_gate_v4b_…json` (post-fix) has `health_gate=true`, `n_seeds=50`, `SYSTEM_GATE_SUPPORTED`; manifest v3 quarantines `gate_v4` with reason "v4 health check pre-fix false; superseded by v4b". The missing sidecar note makes the freeze chain inconsistent at HEAD.
- **Fix (C1)** — commit the split-hash V4 sidecar exactly as the manifest expects (`gate_sha256_at_freeze=8f3c22…`, `gate_sha256_v4b=ccbaf3…`, `gate_hash_note=…`) and refresh the manifest v3 entry; or issue a v5 protocol that pins the executed gate script. Do not leave the manifest pinning a 610-B file that is not in the tree.

**B2′ — Gate still trusts `full_state.summary.all_pass` only (MEDIUM, code fail-open).**
`p8_gdn340m_gate.py:56` sets `full = bool(f.get("summary", {}).get("all_pass"))`; `health` (`:47-52`) checks the confirmatory `n_seeds` but not `f["summary"]["n_seeds"] == 5`, `f["summary"]["n_pass"] == 5`, or the full-state protocol string. The v4b summary is 5/5, so the current verdict is right; a malformed full-state artifact with `all_pass=true` but `n_seeds=1`/empty results would still pass the full-state gate. **Fix (C2)**: AND `n_seeds == 5`, `n_pass == 5`, and the aligned full-state protocol into `full`/`health`; the artifact already carries them.

**B3′ — Graph warmup is 6, not 3 (MEDIUM, protocol/fairness).**
`p8_gdn340m_four_arm.py:70-72` performs 3 capture warmups and `:88-91` performs 3 outer warmups; the graph arm therefore executes 6 warmup decodes while A0/A1/A2 execute 3. The v4 protocol says "3 warmup steps per arm" (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V4.md:19`) and the artifact metadata records `warmup_steps_per_arm=3` (`:218`). The graph speedup is 2.8485× [2.8011, 2.9012], far above 1.2, so this is not a gate-killer, but the "3 warmups all arms" claim is not literally true for A3. **Fix (C3)**: skip the outer 3 for the graph arm or record `capture_warmup_steps=3` / `total_warmup_steps=6` and disclose.

**B4′ — Worktree scripts are uncommitted and no longer match the manifest (MEDIUM, packaging).**
At the current worktree, `four_arm.py` is 10,529 B (canonical `1eaa46ab…`), `full_state.py` 9,220 B (`39103bc4…`), and `gate.py` 5,479 B (`b17769cf…`). Manifest v3 at HEAD pins 9,542 B (`808c230c…`), 8,997 B (`1874453d…`), and 4,996 B (`91956864…`). A worktree manifest check is 23/27, not 27/27. The worktree edits may be the intended hardening, but they are not committed or pinned. **Fix (C4)**: commit the intended script edits, regenerate manifest v3/provenance, and re-run the hash check; do not sign a mixed worktree.

### 7.3 Non-blocking disclosures (paper/packaging)

- **Manifest v3 `_canon` and UTF-16 log**: `build_phase_iii_gdn340m_manifest_v3.py:16-20` still byte-normalizes CRLF; `gdn340m_wp0_pytest.log` is UTF-16LE (BOM `ff fe`) and is raw-hashed. The 27/27 (or 26/27) canonical hashes are reproducible under the builder's rule, but the `hash_mode` wording "canonical LF-normalized text bytes" is inaccurate for that entry. The builder still returns 0 unconditionally (`:116`) and does not assert `pass`/`exit_code`; a failing artifact would still be pinned.
- **Manifest provenance**: `phase_iii_gdn340m_manifest_v3_provenance.json` records `git_head=0697119` (the manifest was generated before `8a2bc4d`). The `8a2bc4d` commit refreshed the manifest but not the `git_head`; low.
- **E32**: `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md` still cites `gdn340m_canonical_prefill_20261209_014428.json` (line 79) although manifest v3 uses `gdn340m_canonical_prefill_v3_20261209_023642.json`; the committed headings still say "Full-state v2"/"WP5 v2" with v4 seeds (the worktree fixes the headings/peak 1,658 but not the old WP1 line). It also still says "Official FLA `fused_recurrent`" (line 26; E33 line 499) while the oracle runs the CPU shim (`p8_gdn340m_oracle_parity.py:58`; `gdn340m_adapter.py:952,971-972`). Correct the citations/label before paper use.
- **Four-arm observations**: v4 has two baseline `two_pass` token mismatches vs graph (seeds 20265807, 20265840); A3 vs A2 is exact 50/50, which is what the gate requires. The initial `state_digest` finite flag is discarded (`four_arm.py:103`), so a non-finite initial cache is not directly flagged (step 1 would normally catch it). Gate output still stores the seed list under `run_id` and has no `exit_code`/canonical hash (`gate.py:60-61,88`).

### 7.4 What is verified / numbers

- **v4 confirmatory**: 50 unique seeds `20265802–20265851`; `pass=true`, `exit_code=0`; all 50×4 arm rows have `all_steps_finite=true`, `logits_finite=true`, `pointer_stable=true`; initial state digests equal across all four arms; A3 vs A2 `state_chain` and first-logit SHA exact 50/50; graph `2.848507290086187` [2.801066521301442, 2.9012468150167217], reproduced exactly from stored per-seed medians and the same bootstrap; fused_conv `1.1324957` [1.1103205, 1.1562261]; fused `1.0426089` [1.0249324, 1.0622591].
- **v4 full-state**: 5 seeds `20265902–20265906`; steps 1/2/4/8/16; 24 layers; all S/C `sha_equal=true`; `max_{logits,S,C}_rel_l2=0.0`; `n_pass=5/5`; `exit_code=0`.
- **Gate v4b**: `health_gate=true`, `n_seeds=50`, `ckpt_sha_match=true`, `full_state_gate=true`, `correctness_gate=true`, verdict `SYSTEM_GATE_SUPPORTED`.
- **Manifest v3**: 27 entries, 11 quarantine, at the committed `8a2bc4d` 26/27 verify (only the V4 sidecar entry fails); at the worktree 23/27 because the scripts/sidecar are dirty. The 11 quarantine entries include v1/v2/v3/pilot/non-b gate.
- **WP0 v2 / WP1 v3**: config source and logits-finite/all-finite present; pass/exit 0.
- **Paper**: `paper/`, `submission/paper/`, `PAPER_DRAFT.md` have no diff from `ccbac4e`.

### 7.5 Conditions to lift to SIGN

| ID | Condition | Closes |
|---|---|---|
| **C1** | Commit the split-hash V4 sidecar (at_freeze 8f3c22 + v4b ccbaf3 + note) and refresh manifest v3; or issue v5 with the executed gate hash. The manifest must be 27/27 at the signed HEAD. | B1′ |
| **C2** | Add `summary.n_seeds == 5`, `summary.n_pass == 5`, and full-state aligned-protocol checks to `gate.py:56`/health. | B2′ |
| **C3** | Make graph warmup equal to 3, or record total 6 and disclose; update protocol/metadata wording. | B3′ |
| **C4** | Commit the intended worktree script edits and regenerate manifest v3/provenance, or revert to the 8a2bc4d scripts; no mixed worktree sign. | B4′ |
| **C5** | Packaging/paper cleanup: manifest UTF-16/fail-closed builder; E32 WP1-v3 citation and official-FLA label; gate `run_id`/`exit_code`; initial-state finite flag. | 7.3 |

**CA verdict: CONDITIONAL — no SIGN.** The v4 measurements are numerically sound and the prior B1/B3 plus the default-seed blocker are closed at `8a2bc4d`. The remaining gate on SIGN is packaging/provenance: the committed V4 sidecar and manifest v3 disagree on one entry, the passing gate used a post-freeze gate script whose hash is only in the uncommitted split note, and the worktree scripts are dirty. C2/C3 are small code/protocol hardening items. Once C1/C4 are committed and C2/C3 are closed, the v4 gate can be signed.

*Recheck read-only at current HEAD `8a2bc4d` (task pin `7fc3be6`); only this section appended. The uncommitted worktree edits and the other roles' v4 reports are outside this verdict.*
