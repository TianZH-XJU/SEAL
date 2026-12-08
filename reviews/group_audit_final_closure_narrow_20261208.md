# Final Closure Audit — E30 / Direction C (narrow six-point verification)

**Date**: 2026-12-08  
**Snapshot**: `41b0d6a`; read-only static inspection plus JSON/SHA256 recomputation (no GPU). HEAD advanced to `af24151` while drafting; `git diff 41b0d6a..HEAD` is empty for scripts, manifests, `submission/paper`, and `paper` (only docs/audit reports changed).  
**Verdict**: **PASS** — all six points verify; no blockers.

## 1. Six-point verification

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | NLL fail-closed | **PASS** | `p7_int8_nll.py:108-112` computes `bf_norm`/`q_norm` and `isfinite`; invalid logits -> `drift=inf`; `:127-129` sets `direction_c_stop=true`, `logit_drift_gate_1e-3=false`, `exit_code=1`; `:114-115,132-133` schema `p7_int8_nll_v5` with `logits_valid`/`invalid_reason`. |
| 2 | Model schema/alignment | **PASS** | `p7_int8_model.py:243` schema `p7_int8_model_v3`; `:148-187` prefill scores `decode[0]`, then feed `decode[i]` and score `decode[i+1]`; static count for `n_decode=16`: 16 CE terms / 16 timed steps (`:158-180,187`). `:249-256` records alignment and labels `prefill_logits_rel_l2` vs `first_decode_logits_rel_l2` separately; no `first_step_logits_rel_l2`; `:201-226` uses the E4 `checkpoints/tokenizer` (SHA `8eea70c4...`). |
| 3 | Graph scope | **PASS** | `p7_int8_graph.py:91-94` records `n_state_steps=6`, `prompt_kind`, `comparison` (sixth executed repeat), `claim_scope`; `:102-107` exit-code gate. E30 `:85` states only `_152953` is valid (manifest `invalid`/`invalid`/`exploratory_valid`); E30 `:82` discloses uniform-random prompt + 6th executed repeat; E30 `:100` forbids composing 1.45x with P6. |
| 4 | E30 §2.2-§2.4 | **PASS** | E30 `:67` NLL **+0.00068** [-0.00293,+0.00420] (`nll_v4` `:9-15`); `:70,76` drift **0.00556 > 1e-3**, full-model T=1 **0.005714** with re-fed-token wording; `:69` scopes 7.3375 vs 10.786 (test chunk vs validation floor, not comparable); `:80` mentions 0.91x only as not used; `:76` Direction C **STOPPED**; `:114` no paper claim. |
| 5 | Manifests/provenance | **PASS** | `e30_run_manifest.json`: **24/24** worktree SHA256/bytes, **22/22** LF-blob SHA256/bytes. `e30_provenance.json:2-3,24-25` v6 generation `5342990` / freeze `e5e832b` / base `88c1746`; `:67-75` `scripts_at_generation` 7 hashes; `:57-60` sidecar pointer `cccb311a...`/14,374 B current. `e30_artifact_status_20261208.json` has **22 annotations**; model `152734` and nll64 `153031` have `nll_valid=false`; only graph `_152953` has `valid=true`. |
| 6 | Addenda/paper | **PASS** | Post-sign addenda present in all five roles: CA `:632`, EA `:591`, DA `:266`, RM `:170`, NP `:303`. `submission/paper/main.tex` contains no E30 number (no 1.45/1.75/0.00068/0.00556/7.3375/10.786; the 4.84x at `:38,221` is the independent P6 result, not composed with E30; INT8 appears only as a related-work citation at `:65`). |

## 2. Independent hash checks

- Manifest: 24/24 worktree entries, 22/22 canonical-LF blob entries, 0 mismatches; the two no-blob entries are the UTF-16 v1 analysis and the analysis script.
- Provenance: 7/7 `scripts` worktree hashes and 7/7 `scripts_blob` hashes match current files; `annotation_sidecar` and `paired_analysis_v3` (`a48ad571...`/2,694 B) match on disk.
- `scripts_at_generation`: 7 hashes present; p4/p6/model/graph equal the `5342990` blobs, GEMV `88ab0eff...` is the documented pre-cleanup v4 script, NLL `561044a4...` the v4 generator, analyze `904c360d...` the v3 generator.

## 3. Notes (non-blocking)

- The corrected model schema v3 has no new artifact; the frozen v1 model JSON remains `timing_valid_nll_invalid` with 16 CE / 17 timed steps, correctly scoped by the sidecar and not cited for NLL.
- The E30 header at `41b0d6a` still says "post-sign documentation-only edits"; a later docs-only commit (`0f9cdad`) replaces it with the five-agent group-audit PASS wording. No numeric or claim change.

*Read-only audit; only this report was written.*
