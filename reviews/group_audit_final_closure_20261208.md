# Final Closure Audit — E30 / Direction C (SEAL)

**Date**: 2026-12-08  
**Auditor**: independent final-closure audit (read-only)  
**Snapshot**: artifact/manifest verification completed at `41b0d6a`; HEAD advanced through `0f9cdad` to `2f58119` while this report was drafted (each is docs/audit-only after `41b0d6a`; final docs name content freeze `ea51e00`). The brief's `6bb6822` / `84731e3` / `912f1f0` were intermediate snapshots in a tree that advanced concurrently during the audit.  
**Verdict**: **PASS** — all nine requested closure checks and the seven process MEDIUMs are closed. Residual items are LOW/documentation-only and change no number, status flag, or five-role SIGN.

---

## 1. Nine requested closure checks

| # | Check | Result | Independent evidence |
|---|---|---|---|
| 1 | `triadic_gdn_decode.py` per-instance head-dim; adapter comment | **PASS** | `_head_dim(attn)` at `:38-40` is `qkv_sizes[0] // n_head`; no `_AUTHOR_MOD`; call sites `:131,140,155,183`; `install()` `:261` writes no global. `tests/test_head_dim.py:15-20` pins E4=128 / 340M=256. `gdn340m_adapter.py:33-35` now says per-layer derivation and E4-only arena/SMEM scope. |
| 2 | Kernel/script contracts, schemas, exit codes | **PASS** | Shape/stride asserts: `fused_conv_update.py:83-104`; `int8_gemv.py:55-68`. GEMV v5 metadata/quality gate: `p7_int8_gemv.py:65-72,99-108`. Graph prompt/state/scope/exit gate: `p7_int8_graph.py:91-94,102-107`. Model NLL alignment/tokenizer/16-16 steps: `p7_int8_model.py:148-183,197-245`. `p7_int8_nll.py:122` emits `direction_c_stop`. |
| 3 | Analysis v3 fail-closed + exact numbers | **PASS** | `analyze_cross_model_session.py:41-52,92-96` rejects empty input, length/seed mismatch, non-12-token and non-positive medians; refuses overwrite; emits t-CI/input SHA/metadata at `:103-116`. Rerun reproduces the artifact exactly except `generated_utc`: 340M **1.0794696018225247** [1.0275686604, 1.1299248739], t-CI [1.0062702767, 1.1579936805]; Kestrel **1.038549303301564** [0.9899679141, 1.0771133532], t-CI [0.9775951276, 1.1033040416]. Inputs `f06823f9...`/7448 B and `a094e843...`/7303 B match. Artifact SHA `a48ad571...`/2694 B. |
| 4 | 24-entry manifest, all hashes/status | **PASS** | `e30_run_manifest.json:4` 24/24 entries; **24/24 worktree SHA256/bytes** and **22/22 `blob_sha256`/`blob_bytes`** verified via `git show HEAD:path`. The two no-blob entries (UTF-16 v1 analysis, analysis script) have worktree bytes equal to their HEAD blobs. `_152829`/`_152921` invalid, `_152953` `exploratory_valid`; model `timing_valid_nll_invalid`; nll64 `invalid_off_by_one`; paired v2 `superseded_by_v3`, v3 `current`; sidecar and v3 present. |
| 5 | Provenance v6 | **PASS** | `e30_provenance.json:3,24-25` generation **5342990**, freeze **e5e832b**, base **88c1746** (all exist; ancestry verified). 7/7 `scripts`, 7/7 `scripts_blob`; `scripts_at_generation` resolves to the producing worktree snapshots (p4/p6/model/graph at 5342990; GEMV CRLF(9dab064) pre-cleanup; NLL CRLF(9dab064); analyze current). `annotation_sidecar` **cccb311a.../14,374 B** and `paired_analysis_v3` **a48ad571.../2,694 B** match; GPU `RTX 3050 Ti Laptop`, torch `2.14.1+cu130`, triton `3.9.0`; GEMV generation note present. |
| 6 | Status sidecar | **PASS** | `e30_artifact_status_20261208.json` has **22 annotations**. Model `152734`: `nll_valid=false`, reason (duplicate token/one-step shift/wrong tokenizer), `n_eval=16`, `timed_steps=17`. nll64 `153031`: `nll_valid=false`, `invalid_off_by_one`, 64/65. Graph: only `_152953` valid; `_152829`/`_152921` invalid. All 22 entries carry `exit_code` (21 numeric 0; provenance entry is an explicitly scoped `metadata_snapshot` with `null`). |
| 7 | Documentation claims | **PASS** | E30: all width probes synthetic/no checkpoint `:14,20,92`; session no warmup/fixed order/t-CI/Bonferroni `:33`; GEMV real-weight/launch-bound `:58`; NLL 7.3375 vs 10.786 scope `:69`; STOP `:70,76`; 0.91x explicitly not used `:80`; graph uniform-random/6th executed repeat `:82`. `EXPERIMENT_LOG` / `FINAL_STATUS` / `README` / `TRACEABILITY` / `DECLARATION` agree; no live E30 22/22 or pending claim. `submission/paper/main.tex` contains no E30/1.45x/1.079x/1.75x/0.00556/7.3375 number (INT8 only as related work). |
| 8 | Frozen results untouched | **PASS** | `git diff --name-status d4d5ba6..HEAD -- triadic-gdn-inference/results` is only `A` v3 analysis, `A` status sidecar, `M` provenance, `M` manifest. No existing result JSON was modified or deleted. |
| 9 | Direction C stop + paper boundary | **PASS** | `p7_int8_nll_v4_20261208_162910.json`: first-call drift **0.005562360543792075** > `1e-3`; `logit_drift_gate_1e-3=false`. Docs record **STOPPED**; no E30 paper claim; no composition with P6 4.838x. |

---

## 2. Seven process MEDIUMs

| ID | Item | Status | Evidence |
|---|---|---|---|
| M1 | `git_head_at_generation` mislabel | **CLOSED** | generation `5342990`, freeze `e5e832b`, base `88c1746`, generation note `:18`; ancestry verified. |
| M2 | Script hash CRLF/canonicalisation | **CLOSED** | `hash_representation` + 7/7 `scripts_blob` LF hashes; manifest 22/22 blob checks pass. |
| M3 | Post-sign `a4a972c` coverage | **CLOSED** | Five role addenda present: CA `reviews/ca_direction_c_20261208.md:632`, DA `:266`, EA `:593` (+ closure), RM `:170`, NP `:303`; all state SIGN remains valid, no numeric/claim change. **Not absent.** |
| M4 | FINAL_STATUS/P6 checklist + pointers | **CLOSED** | P6/E30 checklist all `[x]`; docs name content freeze `ea51e00` with audit addenda after (`FINAL_STATUS.md:4`, `README.md:4`, `TRACEABILITY_REPORT.md:4`, `ARTIFACT_DECLARATION.md:4`). |
| M5 | `exit_code`/validity gating | **CLOSED** | Status sidecar annotates all run/analysis artifacts; scripts now gate on quality/validity (`p7_int8_gemv.py:99-108`, `p7_int8_graph.py:102-107`, `p7_int8_model.py:255-258`, `p6_cross_session.py:134-144`). |
| M6 | Analysis overwrite guard | **CLOSED** | `analyze_cross_model_session.py:92-93`, `main()`/`__main__` `:85,123-124`. |
| M7 | Invalid NLL not self-describing | **CLOSED** | Sidecar model/nll64 `nll_valid=false` + reasons + `n_eval`/`timed_steps`; E30 `:106` points to the sidecar. |

**Group conditions**: conv **PASS** (MEDIUM-1/2, LOW-1/2/5, LOW-6/7 closed; `tests/test_head_dim.py` added); session **PASS** (M1-M5, table, v3 closed); GEMV **PASS** (F1a/F1b, F3, F5, F7/F8 closed or deferred); NLL/graph **PASS** (C1-C4 closed; exactly one valid graph artifact; random-prompt/6-repeat and NLL scope disclosed); process **PASS** (M1-M7 above).

---

## 3. Residual non-blocking notes

1. **Sidecar provenance snapshot.** `e30_artifact_status_20261208.json:306-312` records `e30_provenance.json` as `c268d0ce...`/5,519 B; current provenance is `5f433503...`/5,519 B. It is explicitly `status: metadata_snapshot` with `exit_code: null` and the note says the authoritative hash is in the manifest; the other 21 sidecar live hashes match. No action required unless a fully current snapshot is desired.
2. **Superseded v1 analysis encoding.** `p6x_paired_analysis_20261208_161655.json` remains UTF-16LE and is not encoding-annotated (`e30_run_manifest.json:135-139`, `e30_artifact_status_20261208.json:222-229`). It is `superseded_by_v2`, uncited; strict UTF-8 consumers still fail on it.
3. **BOMs.** `p6_cross_session.py:1`, `p7_int8_gemv.py:1`, and `E30_DIRECTION_C_EVIDENCE.md:1` still start with UTF-8 BOM (`ef bb bf`). Python/JSON consumers tolerate them; cosmetic only.
4. **Docstring nit.** `p4_cross_model_conv.py:5` says "all channels SiLU", but the E4 row is `ACT=3072 < C=3136`; the code and E30 correct split are unaffected.
5. **Minor robustness.** `analyze_cross_model_session.py:43` still accepts a missing/null `n_tokens`; `p7_int8_gemv.py:50-52` does not validate `--reps >= 2` / `--iters >= 1` (defaults 3/100 are safe). Both are fail-safe for the cited runs.

---

**Five role post-sign addenda are present** (CA, DA, EA, RM, NP) and explicitly preserve SIGN at `ba82337`/`469d1f0`/`912f1f0`; the later commits are audit/docs/hash-refresh only, with no numeric or claim change. The final docs now state “five-agent group audit remediation PASS (conv, session, GEMV, NLL/graph, process)” and Direction C **STOPPED**.

*Read-only audit. Only this report was written; no source, result, manifest, or existing report was modified.*
