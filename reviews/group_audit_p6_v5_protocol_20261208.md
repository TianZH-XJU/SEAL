# Group Audit — P6 v5 Aligned-Prompt Protocol

**Audit anchor**: `b348180` (`P6 v5 provenance: record run-time base and freeze commit`)
**Current HEAD at report time**: `847d657` (P3 C5 + status-note commits only; every P6 v5 blob is byte-identical to `b348180`, verified with `git rev-parse <rev>:<path>`)
**Date**: 2026-12-08
**Verdict**: **PASS**
**Mode**: read-only; no code, protocol, manifest, or artifact was modified. This report is the only file written.

---

## 1. Scope

- `triadic-gdn-inference/scripts/p6_end_to_end_system.py` — v5 diff `ee17855..464ea26` (`run_arm`, `prefill_ids`, `--prompt-protocol`, `prefill_tokens`, metadata).
- `triadic-gdn-inference/scripts/p6_full_state_correctness.py` (new in v5).
- `PHASE_II_P6_V5_PROTOCOL.md` + `PHASE_II_P6_V5_PROTOCOL.md.sha256`.
- `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_full_v5_20261208_224416.json`
- `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_full_state_v5_20261208_224939.json`
- `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_gate_derivation_v5_20261208_224416.json`
- `triadic-gdn-inference/results/manifests/p6_v5_manifest.json`
- `triadic-gdn-inference/results/manifests/p6_v5_provenance.json`
- `submission/artifacts/E31_P6_V5_ALIGNED.md`
- Regression checks: v4 artifact `p6_full_v4_20261208_081043.json` and the `legacy` code path.

Method: static diff review, hash/provenance verification, cross-artifact consistency checks, and independent replay of the P6 scripts in the `exp` environment on the same RTX 3050 Ti (no artifact writes; temporary outputs went outside the repo).

---

## 2. Verification matrix

| # | Requirement | Result | Evidence |
|---|---|---|---|
| 1 | Aligned protocol prefills **127** tokens; the **128th** prompt token is the **first decode input, exactly once**; **16** timed decode steps; **16** generated tokens; no re-feed | **PASS** | `p6_end_to_end_system.py:147` (`input_ids[:, :-1]`), `:169` (`idx = input_ids[:, -1:]`), `:213` 16-step loop. Run JSON: `metadata.prefill_tokens=127`, `n_tokens=16`, 50 seeds, every arm has 16 `wall_ms_all` and 16 `generated`. Independent replay of seed `20264302` (all four arms) reproduced the artifact's generated tokens, state chains, and step-0 logit SHA exactly. |
| 2 | Graph capture/restore and eager arms use the same prefill/input sequence; `static_idx` handling is correct; gate compares `graph_fused_conv` vs `fused_conv_eager` | **PASS** | `:147` computes one `prefill_ids` per `run_arm`; `:175-189` graph capture uses `static_idx = idx.clone()` (token 128), then `prefill()` resets state; `:191-199` eager warmup does the same, then `prefill()`; `:219` `static_idx.copy_(idx)`. Gate at `:368-382` compares graph vs `fused_conv_eager` (state chain, generated tokens, first-logit SHA). 50/50 match in the artifact; independent replay of all four arms matched. |
| 3 | v4 legacy behavior available (`--prompt-protocol legacy` default); v4 artifact untouched | **PASS** | Default at `:405`; legacy branch at `:147` is the exact previous path. `p6_full_v4_20261208_081043.json` hash is still `E583FA56...962B86`, git blob unchanged `9c8888ed...` since `ee17855`. Independent replay of v4 seed `20263702` with `prompt_protocol="legacy"` reproduced the v4 artifact exactly for all four arms (generated, state chain, first-logit SHA). |
| 4 | Metadata records `prompt_protocol`, `prefill_tokens=127`, `first_decode_input`; no stale “128+16” claim contradicting execution | **PASS with a LOW doc finding** | Run JSON: `prompt_protocol="aligned"`, `prefill_tokens=127`, `first_decode_input="128th prompt token (aligned)"`. The only stale “128+16” text in the v5 code/docs is the module docstring at `p6_end_to_end_system.py:17` (see F1); no v5 artifact or v5 claim repeats it. |
| 5 | Protocol frozen before run (hash sidecar); seeds `20264302–20264351` new/disjoint; no claim beyond E4/3050 Ti/batch=1/16-token | **PASS with LOW process findings** | Protocol SHA256 `ecf6b2ad...` and script SHA256 `2367a06a...` match `PHASE_II_P6_V5_PROTOCOL.md.sha256` and the run metadata `code_sha256`. Freeze timestamp `14:41:37Z` precedes the run-ID timestamp `14:44:16Z` (file mtimes confirm: sidecar `14:41:37Z`, run JSON `14:49:19Z`). Seeds `20264302–51` appear only in v5 artifacts; v4 used `20263702–51`. E31 scope at `submission/artifacts/E31_P6_V5_ALIGNED.md:5,84-87`; protocol scope at `PHASE_II_P6_V5_PROTOCOL.md:69-70`. |
| 6 | No code bug, off-by-one, or misleading doc | **PASS with LOW findings** | No off-by-one in the aligned token sequence. Findings F1–F8 (plus INFO F9) are documentation, metadata-robustness, freeze-scope, and latent failure-path issues; none affects the audited passing run. |

---

## 3. Independent reproduction (strongest evidence)

All replays used the checked-in scripts and `TRITON_DEFAULT_FP_FUSION=0`; outputs went to temporary files outside the repository.

1. **Main run, seed `20264302`, all four arms** (`prompt_protocol="aligned"`, `state_evidence=True`): generated tokens, 17-element state chain, and `first_logit_sha256` matched `p6_full_v5_20261208_224416.json` exactly for `fused_conv_eager`, `fused_eager`, `graph_fused_conv`, and `baseline_two_pass`. This proves the artifact was produced by the aligned path, not merely labelled so.
2. **Aligned vs legacy discriminability, seed `20264402`** (`fused_conv_eager`): aligned produced `[301, 28728, 504, ...]` (16 tokens), exactly matching the full-state artifact; legacy produced a different sequence `[28717, 869, 340, ...]`. The two protocols are therefore distinguishable, and the full-state artifact is aligned.
3. **Full-state checker replay, seed `20264402`** (`p6_full_state_correctness.py --seeds 20264402`): reproduced the committed artifact's generated tokens and all five step comparisons at steps 1/2/4/8/16 (logits/S/conv SHAs equal, rel-L2 0.0).
4. **v4 regression, seed `20263702`, all four arms** (`prompt_protocol="legacy"`): generated tokens, state chain, and step-0 logit SHA matched `p6_full_v4_20261208_081043.json` exactly. The v5 code therefore preserves v4 behavior.

---

## 4. Findings

### F1 — LOW — stale “128+16” docstring (misleading comment, not an artifact claim)

`triadic-gdn-inference/scripts/p6_end_to_end_system.py:17` still says the script reports “the total 128+16 loop”. In aligned mode the executed loop is **127 prefill + 16 decode = 143 token-forwards** (the 128-token prompt is completed by the first decode input; 16 generated tokens follow). `total_loop_ms` is computed from the actual 127-token `prefill_ms` plus the 16 decode steps, so the code is correct and only the comment is stale. Line `:19` also describes correctness as “vs baseline” but omits the actual gate (graph vs `fused_conv_eager`, `:368-382`).

- Impact: none on artifacts/claims; could mislead a future reader or reviewer.
- Recommendation: branch the docstring on `prompt_protocol` and state the graph-vs-`fused_conv_eager` gate explicitly.

### F2 — LOW — metadata hardcodes prefill length and drops per-arm protocol evidence

`triadic-gdn-inference/scripts/p6_end_to_end_system.py:351-353` writes `prefill_tokens` as `128 if legacy else 127` and a prose `first_decode_input`, instead of deriving from the actual tensor. `run_arm` already returns the correct `prompt_protocol`/`prefill_tokens` at `:249-250`, but `main`'s `stats` copy at `:429-440` omits them, so the per-seed/per-arm records do not independently attest the prefill length. `input_ids` is fixed at `(1, 128)` (`:419`), so the audited run is correct; a longer/shorter prompt would make the metadata silently wrong.

- Impact: traceability/robustness only; current JSON is correct (verified against the code and replay).
- Recommendation: copy `prompt_protocol` and `prefill_tokens` into `stats[arm]`, and derive the top-level values from `results[0][arm]` (or assert `input_ids.shape[1] == 128`).

### F3 — LOW — correctness gate can pass trivially without `--state-evidence`

`p6_end_to_end_system.py:205-206` sets `state_chain = []` and `first_logit_sha = None` when `state_evidence` is false. The gate at `:368-382` then compares `[] == []` and `None == None`, so a run without state evidence can still report `correctness_gate_graph_vs_eager=True` (and `gate_supported=True` if the CI passes). The audited run **did** provide evidence (17-element chains for every arm, non-null SHAs), and the full-state artifact adds bitwise checks, so this does not affect the v5 claim.

- Impact: latent gate-integrity weakness for future runs.
- Recommendation: require non-empty chains/non-null SHAs (or `--state-evidence` plus a metadata flag) before setting the gate.

### F4 — LOW (latent) — failure-path `exit_code` fields are not the process exit code

`p6_full_state_correctness.py:225` writes `"exit_code": 0` unconditionally, while `main` returns 1 on failure (`:230`). The same pattern is pre-existing in `p6_end_to_end_system.py:390` (`"exit_code": 0 if status == "complete" else None`) versus the process return at `:465` (`1` when the gate is unsupported). The audited runs passed, so both JSONs and process exits agree at 0. A future failing run would emit a JSON claiming exit 0, which conflicts with `results/AGENTS.md` (“capture OS exit code directly”) and weakens honest-negative records.

- Impact: none on the audited PASS; latent audit-trail risk.
- Recommendation: set `exit_code` after computing the verdict, or capture the actual process exit code.

### F5 — LOW — freeze sidecar does not cover the full-state checker or its exact seeds

`PHASE_II_P6_V5_PROTOCOL.md.sha256:2` pins only `p6_end_to_end_system.py`. `p6_full_state_correctness.py` has mtime `14:43:12Z`, **after** the sidecar's `frozen_utc=14:41:37Z`; its hash (`ba8c89f3...`) appears only in the post-run manifest. The protocol pre-registers the full-state criteria, steps `1/2/4/8/16`, and count (5 seeds), but not the checker implementation or the exact seed values `20264402–20264406` (those are in `p6_full_state_correctness.py:159`). The check is exact-match and passed 5/5, and a replay with the checked-in checker reproduced the artifact, so there is no numeric risk.

- Impact: procedural pre-registration gap, not a result risk.
- Recommendation: include the full-state checker hash and exact seed list in the freeze sidecar for future versions.

### F6 — LOW — provenance `generated_utc` predates the freeze-commit fields

`p6_v5_provenance.json:4` says `generated_utc=2026-12-08T14:50:29Z`, but the file was amended in `b348180` (14:52:01Z) to add `git_head_at_freeze=464ea26` (committed 14:51:38Z) at `:29-30`. The individual fields are honest and the `git_head_note` explains the uncommitted-script situation, but the top-level timestamp is now stale relative to the file content.

- Impact: minor provenance-readability inconsistency.
- Recommendation: add an `amended_utc`/note (do not rewrite the frozen file in place) or regenerate provenance in a new sidecar.

### F7 — LOW — full-state artifact metadata is weaker than the main run artifact

`p6_full_state_correctness.py:204-215` writes only ckpt/device/seeds/n_tokens/capture_steps/protocol/comparison/elapsed. It does not embed `code_sha256`, `git_head`, GPU name, torch/triton versions, `run_id`, or `status`. The manifest pins the checker hash and the provenance records the environment, so traceability exists, but the artifact alone cannot be tied to the code bytes.

- Impact: traceability only; the manifest/provenance cover it.
- Recommendation: add the same metadata block used by the main run script.

### F8 — INFO — manifest omits the freeze-timestamp sidecar and the manifest builder

`p6_v5_manifest.json:5-55` lists the run, full-state, gate, protocol, two scripts, and provenance. It does not list `PHASE_II_P6_V5_PROTOCOL.md.sha256` (the only pre-run freeze-timestamp evidence) or `build_p6_v5_manifest.py` (the code that derives the gate JSON). The gate JSON itself is hashed, so its bytes are pinned.

- Impact: small completeness gap in the evidence graph.
- Recommendation: add the sidecar and builder entries.

### F9 — INFO — status/ledger lag

As of the `b348180` anchor, `EXPERIMENT_LOG.md` and `RESEARCH_STATUS.md` have no P6 v5 entry; `FINAL_STATUS.md:51` and `submission/README.md:5` gained v5 notes only in post-anchor commit `847d657`, both marked “audit pending”. This is consistent with the audit-pending status and is not an implementation defect; add the chronological ledger entry after sign-off.

---

## 5. Claim and scope review

- **Gate numbers match.** E31 reports graph `4.774× [4.603, 4.940]`, fused-conv `1.101× [1.084, 1.118]`, fused `1.041× [1.025, 1.056]`; the JSON aggregate is `4.774115 [4.602606, 4.939554]`, `1.101052 [1.083747, 1.118112]`, `1.040531 [1.024565, 1.056304]` (correct rounding).
- **Cross-arm numbers match.** Inverting the stored time ratios gives graph vs fused-conv `4.336× [4.163, 4.501]`, graph vs fused `4.588× [4.429, 4.739]`, conv `1.058× [1.042, 1.075]`, exactly as E31 states.
- **Gate derivation is computed, not hand-written.** `build_p6_v5_manifest.py:41-45` derives the gate from the run aggregate, correctness flag, and full-state `all_pass`; `p6_gate_derivation_v5_20261208_224416.json` records `CI lower 4.6026 > 1.2`, `correctness=true`, `full_state=true`, `verdict=SYSTEM_GATE_SUPPORTED`.
- **Full-state evidence is exact.** 5 seeds (`20264402–20264406`) × steps 1/2/4/8/16 × 24 layers; logits/S/conv SHA equal, rel-L2 and max-abs 0.0, generated tokens match. Independent replay of one seed reproduced the same pass flags and tokens.
- **v4 is untouched.** `p6_full_v4_20261208_081043.json` SHA256 `E583FA56767A3EAD3C1172B8D8F6023CA733E5E718298A6220F90BF590962B86`; git blob `9c8888ed...` unchanged from `ee17855` to current HEAD. No v4 file appears in the v5 diff.
- **Scope is respected.** E31 `:5` and `:84-87`, protocol `:69-70`: E4 383M, RTX 3050 Ti 4GB, batch=1, BF16, 16-token decode; no cross-model, cold-start, or composition with Phase I `1.809×` / E7 `1.026–1.033×`. The paper (`submission/paper/main.tex:186`) still reports the v4 `4.838×` result and its `128+16` v4 loop; that is accurate for v4 but must not be relabelled as v5 without changing the prefill description and numbers. No v5 paper claim exists yet, consistent with “audit pending”.

---

## 6. Recommendations (non-blocking)

1. Update the module docstring (`p6_end_to_end_system.py:17-19`) so it no longer states “128+16” for the aligned path and names the graph-vs-`fused_conv_eager` gate.
2. Add per-arm `prompt_protocol`/`prefill_tokens` to the stored stats and derive the top-level metadata from the actual tensor (F2).
3. Require state/logit evidence before the correctness gate can pass, and record `state_evidence` in metadata (F3).
4. Set `exit_code` from the computed verdict in both scripts (F4).
5. For the next freeze, include the full-state checker hash and exact seed list in the sidecar; add the sidecar and builder to the manifest (F5, F8).
6. Add the standard metadata block to the full-state artifact (F7), and note the provenance amendment timestamp (F6).
7. After audit sign-off, add the P6 v5 entry to `EXPERIMENT_LOG.md`/`RESEARCH_STATUS.md` (F9).

---

## 7. Overall

**PASS.** The v5 aligned protocol is implemented correctly and the artifacts are internally consistent: 127-token prefill, the 128th prompt token as the first decode input exactly once in the measured stream, 16 timed decode steps, 16 generated tokens, and no re-feed. Graph and eager arms use the same prefill/input sequence; the correctness gate compares `graph_fused_conv` vs `fused_conv_eager` and passes 50/50, with full-state bitwise evidence 5/5. Legacy behavior is the default and reproduces the frozen v4 artifact exactly; the v4 artifact is byte-unchanged. The freeze hash, script hash, seed disjointness, and scope boundaries all check out.

All findings are LOW/INFO and concern documentation, metadata robustness, freeze completeness, and latent failure-path accounting; none invalidates the audited v5 claim.
