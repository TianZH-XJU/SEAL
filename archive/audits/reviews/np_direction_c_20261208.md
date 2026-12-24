# NP / Planning Audit — E30 Exploratory Record (Cross-Model Checks + Direction C)

**Role**: Planning Auditor (NP)
**Date**: 2026-12-08 (local, UTC+08:00)
**Audit snapshot**: `HEAD = a1ab07c` ("E30 status: CA/EA SIGN recorded (DA/RM/NP E30 reviews in flight)"), working tree clean.
**Scope**: `EXPERIMENT_LOG.md` E30, `FINAL_STATUS.md` §E30, `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md`, `triadic-gdn-inference/results/manifests/e30_run_manifest.json`, `triadic-gdn-inference/results/manifests/e30_provenance.json`; cross-checked against the cited `results/phase_ii/{p4_fused_conv,p6_cross_model,p7_int8}` artifacts, the CA/EA Direction C reports, `PHASE_II_PLAN.md` §Direction C, and the repository status/roadmap documents.

**Verdict**: **CONDITIONAL (NP)** — the E30 record is factually consistent, hash-verified, and honestly scoped as exploratory/stopped. It is **not yet clean for an unconditional freeze** because the run manifest is not a complete inventory of the E30 commit (one E30-committed JSON is missing), its `created_utc` predates its final content, and the signed EA report still blesses the removed `0.91x` claim in its "permitted wording" section. These are documentation/provenance fixes; no re-run is required.

Read-only audit. The only file written is this report.

---

## 0. Verdict summary

| Check | Result | Basis |
|---|---|---|
| 1. Status accuracy: EXPLORATORY + Direction C STOPPED | **PASS with one stale header** | `EXPERIMENT_LOG.md:494`, `FINAL_STATUS.md:67,70`, `E30_DIRECTION_C_EVIDENCE.md:4,70` all say EXPLORATORY / STOPPED. The evidence header still says "CA/EA audits received" instead of "CA/EA SIGN"; no document says Direction C is active. |
| 2. Manifest: 21 entries, status flags, hashes | **PASS for the 21 listed; CONDITIONAL for completeness** | 21/21 SHA256 and byte counts match; statuses are meaningful (8 current, 8 superseded, 3 invalid, 1 exploratory-valid, 1 timing-valid/NLL-invalid). But `p6_regression_headdim_20261208_152002.json`, committed in the E30 commit `f031504`, is absent. |
| 2b. Provenance sidecar current | **PASS with accepted nuance** | `e30_provenance_v4`; 7/7 script hashes match the tree; checkpoint SHA, GPU, torch, triton match prior artifacts. The v4 GEMV generation-hash note is transparent and accepted by CA/EA. |
| 3. Docs sync: stale v1/v2/v3, 1.64x/0.64x | **PASS for live docs; one stale numeric in a signed report** | No `1.64x` anywhere; no `0.64x` in live E30 docs (only historical CA/EA sections, superseded in place). v1/v2/v3 references are explicitly marked superseded. The EA report's §8.4/"permitted claim" still says `0.91–0.98x`, contradicting its own §9.3. |
| 4. Roadmap / next steps | **CONDITIONAL** | Direction C is stopped; the only "re-open only with new evidence" rule is in `CURRENT_RESEARCH_STATUS.md:111`, which is explicitly superseded. The cross-model arena port is recorded only as a diagnosis, not as a scheduled/authorized work item. No disposition section exists in the E30 record. |
| 5. Ready to freeze as exploratory evidence | **CONDITIONAL** | Content is traceable and honest; freeze should wait for the exact fixes in §5 and for DA/RM signatures (NP is this report). |

---

## 1. Status accuracy

**Consistent statements (verified):**

- `EXPERIMENT_LOG.md:494`: "**Status**: EXPLORATORY; Direction C STOPPED at the pre-registered logit-drift gate (`PHASE_II_PLAN.md:76`)."
- `FINAL_STATUS.md:67`: "## E30 / Direction C (exploratory; CA/EA SIGN, DA/RM/NP pending)".
- `FINAL_STATUS.md:70`: "first-call logit drift 0.00556 > 1e-3 -> Direction C STOPPED per PHASE_II_PLAN:76; graph+INT8 1.45x is exploratory only."
- `E30_DIRECTION_C_EVIDENCE.md:4`: "**Status**: exploratory; ... Direction C **STOPPED at the pre-registered logit-drift gate**."
- `E30_DIRECTION_C_EVIDENCE.md:70`: "**Direction C is therefore STOPPED** as a pre-registered honest negative".
- `E30_DIRECTION_C_EVIDENCE.md:91-94` forbids model-level INT8, quality-preserving, cross-model graph, and 1.45x×4.84x composition claims.

**No document** in the audited set says Direction C is active, resumed, or go. `PHASE_II_PLAN.md:72,76` remains the pre-registered plan/stop condition, which is correct to leave frozen; the post-stop disposition belongs in the E30 record (see §4).

**Stale status token:**

- `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md:4` says "CA/EA audits received", but both CA and EA have since signed:
  - CA: `reviews/ca_direction_c_20261208.md:585-612` — **SIGN (CA)** at `fae79f9`.
  - EA: `reviews/ea_direction_c_20261208.md:541-571` — **SIGN (EA)** at `6fb6b23`.
- `FINAL_STATUS.md:67` already records "CA/EA SIGN", so the evidence header is the only live status line that undersells the chain.

---

## 2. Manifest and provenance

### 2.1 Manifest integrity (21/21 verified)

Independent recomputation of every entry against the working tree:

- `n_entries` field: **21**; actual entries: **21**.
- SHA256 matches: **21/21**; byte counts match: **21/21**; missing files: **0**.
- Status distribution:

| Status | Count | Entries |
|---|---:|---|
| `current` | 8 | p4 conv, 340M n6, Kestrel n6, provenance, analysis script, GEMV v4, NLL v4, paired-analysis v2 |
| `superseded_*` | 8 | n=2 sessions (2), GEMV v1/v2 (2), NLL v2 (1), GEMV/NLL v3 (2), paired-analysis v1 (1) |
| `invalid` | 3 | graph `_152829`, graph `_152921`, NLL64 `_153031` |
| `exploratory_valid` | 1 | graph `_152953` |
| `timing_valid_nll_invalid` | 1 | model `_152734` |

This is a clear improvement over the earlier ambiguous manifest: invalid graph/NLL artifacts are explicitly quarantined, and the partially valid model artifact has a scoped status.

### 2.2 Provenance sidecar (current for code/checkpoint/environment)

`e30_provenance.json` (schema `e30_provenance_v4`) records:

- `git_head_at_generation`: `e5e832b2b4e0ffecf7b9bd9633226f351cfa426d`.
- `ckpt_sha256`: `295ecd6605855b3bed9a6be6291064003b6a74bf97c8fca1b64bdc1cb9bdf9d5` (corroborated by E28/E29/P5 artifacts).
- GPU `NVIDIA GeForce RTX 3050 Ti Laptop GPU`, 4095 MiB; torch `2.14.1+cu130`; triton `3.9.0`.
- 7 script SHA256 values: all **7/7 match** the current tree (`p7_int8_gemv.py`, `p7_int8_nll.py`, `p7_int8_model.py`, `p7_int8_graph.py`, `p6_cross_session.py`, `p4_cross_model_conv.py`, `analyze_cross_model_session.py`).
- `generation_note` records the accepted nuance: the v4 GEMV artifact was produced by the pre-cleanup script `88ab0eff...`; the committed script is `fec12fd2...`; the only difference is the idempotent duplicate `deq_err` assignment; numbers unaffected.

The sidecar is **current for code/checkpoint/environment**. It is not a substitute for per-artifact `exit_code`/env metadata (acknowledged in `E30_DIRECTION_C_EVIDENCE.md:99`), but that gap is disclosed and was accepted by CA/EA for an exploratory record.

### 2.3 Manifest completeness gap (freeze blocker)

`triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_regression_headdim_20261208_152002.json`:

- Added in the E30 exploratory commit `f031504` (shown by `git show --stat f031504`).
- SHA256 `3739ee13809bf8187a909814f912ac0f72be9d28bf53510e14d823f5c5a89ddd`, 8,068 bytes.
- Cited in the CA Direction C audit (`reviews/ca_direction_c_20261208.md:134,320,372`) as the E4 D=128 `_head_dim` regression / four-arm control.
- **Not** one of the 21 entries in `e30_run_manifest.json`, and **not** mentioned in `E30_DIRECTION_C_EVIDENCE.md`.

The manifest is internally consistent for what it lists, but it is not a complete inventory of the E30 commit. The evidence doc's sentence "E30 individual JSONs ... manifest records status flags and hashes (21/21 verified)" (`E30_DIRECTION_C_EVIDENCE.md:99`) can therefore be read as claiming completeness that the manifest does not have. The artifact also carries a P6-style metadata block and `exit_code`, so it does not fit the doc's blanket statement that "E30 individual JSONs predate the P6-style metadata block".

**Why it matters**: a frozen exploratory record should let a reader enumerate every artifact produced under the E30 commit and know its disposition. Leaving one control artifact out creates an orphan between the E28 and E30 manifests.

### 2.4 Manifest timestamp staleness

`e30_run_manifest.json:3` records `created_utc = 2026-12-08T08:32:26.0011873Z` (16:32:26 local). The manifest contains the **current** provenance hash `81aab83c...`, but that provenance includes the `generation_note` added at `fae79f9` (16:41:12 local); the manifest file's last-write time is also 16:41:12. The v4 artifacts themselves were written at 16:29:04/16:29:10 and paired v2 at 16:31:40, so the original creation time is plausible — but the manifest was re-hashed after the provenance note without updating `created_utc`.

This is a metadata accuracy issue, not a hash failure. E28's manifest has a `previous_created_utc` refresh chain; E30's has none.

---

## 3. Docs sync: v1/v2/v3 and the removed 1.64x/0.64x numbers

### 3.1 No `1.64x` anywhere

A repository-wide search found **no** `1.64x` / `1.64×` reference. The only `1.64`-like matches are unrelated numeric fields (timings, `1.633` E27 rel-L2 values, `1.63 ms` in an E28 evidence table). The removed number is gone.

### 3.2 `0.64x` only in historical audit sections

The only live occurrences of `0.64x` in the E30 context are in the early sections of the CA/EA Direction C reports:

- `reviews/ca_direction_c_20261208.md` (early sections; later explicitly says the v1 gate was `0.64x` and the v2 `1.62x` gate is a baseline outlier, then the v3/v4 tables supersede it).
- `reviews/ea_direction_c_20261208.md:17,30,36,99,110,117,309,332` (pre-v4 sections; §8/§9 supersede them).

Both reports are signed, immutable audit records; the correct treatment is **not to edit them**, but to make clear that these are v1/v2 history. The current E30 evidence table uses the v4 gate `0.75x` (`E30_DIRECTION_C_EVIDENCE.md:50`), and the current permitted claim uses `0.75-1.22x` (`:87`). `FINAL_STATUS.md:70` and `EXPERIMENT_LOG.md:502` also use the v4 set. So no live claim doc is stale on `0.64x`.

### 3.3 v1/v2/v3 references are correctly marked superseded

- `E30_DIRECTION_C_EVIDENCE.md:52`: "v1-v3 block_n=8 or single-run numbers are superseded."
- `E30_DIRECTION_C_EVIDENCE.md:56`: "earlier versions are superseded; v4 carries the corrected schema..."
- Manifest statuses: GEMV v1/v2 → `superseded_by_v3`; GEMV/NLL v3 → `superseded_by_v4`; paired v1 → `superseded_by_v2`; NLL v2 → `superseded_or_invalid`.

No current doc cites v2/v3 as the current GEMV/NLL result. The v4 table and claim boundary match `p7_int8_gemv_v4_20261208_162904.json` and `p7_int8_nll_v4_20261208_162910.json` (verified: lm_head 1.7467 [1.7129,1.8806], gate_up 1.1667, down 1.2157, qkv 0.9259, o_proj 0.7959, gate 0.7451; NLL delta 0.0006756, CI [−0.0029278,+0.0042025], 1,024 per-token deltas, drift 0.005562, gate false).

### 3.4 The one live stale numeric: EA §8.4 still says `0.91–0.98x`

`reviews/ea_direction_c_20261208.md:531` (§8.4, the "exact permitted final claim") includes:

> "Eager model-level is 0.91–0.98x; graph replay is 1.45x ..."

`reviews/ea_direction_c_20261208.md:567` (§9.3) then says:

> "The exact v4 claim in **§8.4** remains the permitted wording. Do not use ... the invalid 0.91x/0.0065 figures."

This is self-contradictory. The current authoritative docs are correct: `E30_DIRECTION_C_EVIDENCE.md:74` cites only `0.98x` and explicitly says the `0.91x` from the invalid 64-token NLL is not cited; `EXPERIMENT_LOG.md:505` says the same; `FINAL_STATUS.md:70` does not cite `0.91x`. But the EA report's permitted-claim section still authorizes the removed value. Since audit reports are immutable, this needs a follow-up addendum, not an edit.

### 3.5 Manifest status ambiguity (low)

`p7_int8_nll_v2_20261208_160009.json` is marked `superseded_or_invalid`. The artifact's numbers are identical to v4 (same means, delta, CI, drift); it is schema-incomplete (no per-token deltas/tokenizer SHA), not numerically invalid. `superseded_by_v4` would be more precise. Low priority; does not affect any claim.

---

## 4. Roadmap: Direction C and cross-model runtime (arena port)

### 4.1 Direction C

- `PHASE_II_PLAN.md:76` is the binding stop condition; E30 triggered it. The direction is **STOPPED**, not paused.
- No next step is recorded in the E30 evidence, log, or FINAL_STATUS beyond "stopped." The only forward-looking rule is `CURRENT_RESEARCH_STATUS.md:111`: "only re-evaluate Direction C if new evidence supports GEMV/weight quantization." But `CURRENT_RESEARCH_STATUS.md` is explicitly **SUPERSEDED** (`:1-5`) and is not a current status source.
- Therefore, as of HEAD, a reader of the current docs cannot tell whether Direction C is permanently closed or merely waiting. The stop condition implies closed, but the record does not say it.

**Concrete next steps (as they should be recorded):** none under E30. Direction C is closed as a pre-registered honest negative. Any future work requires a new pre-registered authorization with new evidence; it must not reuse E30 as a speedup claim and must not compose with P6's 4.84x.

### 4.2 Cross-model runtime / arena port

- `E30_DIRECTION_C_EVIDENCE.md:33`: "The capture fails because the adapter builds the per-step token tensor with an unpinned CPU→CUDA copy (`gdn340m_adapter.py:772`). This is **fixable with a static input buffer** ... the adapter's state rebinding (`st.update`, `hist.clone()`) would require an arena port for correct replay. The full four-arm cross-model runtime was **not implemented**, not shown infeasible."
- `FINAL_STATUS.md:69`: "graph capture not implemented (unpinned token tensor; state rebind needs arena port)."
- No owner, milestone, authorization, or "deferred/not scheduled" marker exists in `FINAL_STATUS.md`, `PHASE_II_PLAN.md`, or `RESEARCH_STATUS.md` §16 for this port.

**Concrete next steps (as they should be recorded):**

1. Static input buffer for the per-step token tensor (remove the unpinned H2D copy at `gdn340m_adapter.py:772`).
2. Arena port for adapter state rebinding (`st.update`, `hist.clone()`) so graph replay uses fixed addresses.
3. Then, and only then, a four-arm cross-model runtime with a pre-registered correctness gate; no such work is authorized by E30.

These are technical prerequisites, not a roadmap. If the project intends to pursue the cross-model runtime, it needs a separate authorization/owner; if not, the record should say "deferred, not scheduled."

### 4.3 Roadmap recording status

- Direction C closure: **not recorded in a current doc** (only the superseded status file has the "new evidence" rule). Add a disposition line.
- Cross-model arena port: **recorded only as a diagnosis**, not as a work item. Add a "deferred/not authorized" line.
- No paper claim depends on either; this is a planning/governance gap, not a numerical one.

---

## 5. Exact fixes before freezing

### P0 — freeze-blocking documentation/provenance fixes

1. **Manifest completeness — add or explicitly scope the E30 regression JSON.**
   - File: `triadic-gdn-inference/results/manifests/e30_run_manifest.json`.
   - Add `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_regression_headdim_20261208_152002.json` (SHA256 `3739ee13...a89ddd`, 8,068 bytes) as entry 22 with a scoped status such as `exploratory_control_n1_not_cited`, plus a note that its `gate_supported: true` is a degenerate n=1 bootstrap and it is **not** used for any E30 claim.
   - Update `E30_DIRECTION_C_EVIDENCE.md:99` from "21/21 verified" to "22/22 verified" and qualify the "E30 individual JSONs predate the P6-style metadata block" sentence (this control does carry metadata/exit_code).
   - Acceptable alternative: leave the entry out but add an explicit scope sentence to E30 §4: "The E4 `_head_dim` regression `p6_regression_headdim_20261208_152002.json` is a 1-seed P6 control outside this manifest and is not cited by E30." Do not leave it unmentioned.

2. **Manifest timestamp — record the final hash pass.**
   - File: `triadic-gdn-inference/results/manifests/e30_run_manifest.json:3`.
   - Add `refreshed_utc` (e.g., `2026-12-08T08:41:12Z`) or update `created_utc` and add `previous_created_utc` (E28 pattern). The current `created_utc` 08:32:26Z cannot cover the provenance hash added at 08:41:12Z.
   - Re-run the 21/21 (or 22/22) SHA256/byte verification after the edit.

3. **EA permitted-claim addendum — remove the invalid `0.91x`.**
   - File: `reviews/ea_direction_c_20261208.md` is immutable; write a follow-up addendum (e.g., `reviews/ea_direction_c_addendum_20261208.md`, or a new §10 appended in the existing pattern).
   - Exact correction: in §8.4, replace "Eager model-level is 0.91–0.98x" with "Eager model-level is **0.98x**; the 0.91x value comes from the invalid 64-token NLL (`p7_int8_nll64_20261208_153031.json`) and is not citable."
   - Clarify §9.3: the permitted claim is §8.4 **with this substitution**; do not let the old sentence stand as authority for `0.91x`.
   - The E30 evidence §2.4/§3, `EXPERIMENT_LOG.md:505`, and `FINAL_STATUS.md:70` are already correct; this aligns the EA record with them.

### P1 — status/disposition fixes

4. **Evidence header audit status.**
   - File: `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md:4`.
   - Change "exploratory; CA/EA audits received; Direction C **STOPPED...**" to "exploratory; CA/EA **SIGN**; DA/RM/NP pending; Direction C **STOPPED...**" to match `FINAL_STATUS.md:67`.

5. **Add a disposition/roadmap section to the E30 record.**
   - File: `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md` (new `## 5. Disposition`), or a bullet in `FINAL_STATUS.md` §E30.
   - Content:
     - Direction C: **STOPPED/closed**; no re-run; re-open only under a new pre-registered authorization with new evidence; E30 is not a speedup or quality-preserving result.
     - Cross-model graph runtime: **not implemented/deferred**; prerequisites are a static input buffer for the token H2D copy (`gdn340m_adapter.py:772`) and an arena port for state rebinding; no GPU work is authorized by E30.
     - The 1.45x graph timing is exploratory (constant-token repeat) and is not a basis for follow-up or composition with P6's 4.84x.

### P2 — cleanup (not freeze blockers once P0/P1 are fixed)

6. **`p7_int8_nll_v2` status.** Change `superseded_or_invalid` → `superseded_by_v4` in `e30_run_manifest.json`; note "numbers identical to v4; schema-incomplete metadata" if desired.

7. **Historical `0.64x`/`1.62x` pointer.** Add one sentence to E30 §4: "The `0.64x`/`1.62x` gate values in the early sections of `reviews/{ca,ea}_direction_c_20261208.md` are v1/v2 history, superseded by the v4 `0.75x` gate; do not cite them." Do not edit the signed reports.

8. **`FINAL_STATUS.md` header (pre-existing, not E30-specific).** Line 4 still says `Commit: pending-e28` and line 5 says P6 five-role pending, while line 50 says P6 signatures are complete and the paper claim is activated. At freeze, update the header to the actual freeze commit and include E30 exploratory/stopped. This is a cross-document staleness issue, not introduced by E30.

9. **`RESEARCH_STATUS.md` E30 row (optional).** §16 is the current P2-P6 status table but has no E30 row. If that file is meant to be the current state of all experiments (root `AGENTS.md`), add: "E30 exploratory — Direction C STOPPED at the 1e-3 logit-drift gate; CA/EA SIGN; DA/RM pending; evidence `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md`; manifest `e30_run_manifest.json`." Do not add any E30 number to the paper.

---

## 6. What is already clean

- **Numbers match artifacts.** The E30 evidence table matches the v4 GEMV/NLL artifacts; the conv 3.13x/2.91x/2.91x matches `p4_cross_model_conv_20261208_152306.json`; the paired 1.079x/1.039x matches `p6x_paired_analysis_v2_20261208_163140.json`; the graph 1.45x/5.9% matches `p7_int8_graph_20261208_152953.json`.
- **Stop decision is robust.** First-call lm_head-only drift 0.005562 > 1e-3; independent full-model first-step drift 0.005714 from the `timing_valid_nll_invalid` model artifact; both fail. Direction C is correctly stopped despite the neutral 1,024-token NLL.
- **Claim boundary is conservative.** No model-level INT8 speedup, no quality-preserving claim, no cross-model graph claim, no 1.45x×4.84x composition. The `0.98x` eager, `1.45x` graph, and `1.75x` lm_head operator results are correctly scoped.
- **Audit chain is partly complete.** CA and EA both SIGN for the exploratory record; DA/RM are pending; NP is this report. The final freeze should record the completed chain.
- **Repository state is clean.** All E30 files are tracked; `HEAD a1ab07c`; no uncommitted changes.

---

## 7. Sign-off

**CONDITIONAL (NP).** The E30 record is honest, internally consistent on EXPLORATORY/STOPPED, and fully hash-verified for its 21 listed entries. The v4 numbers are correctly propagated; the removed `1.64x`/`0.64x` values survive only in immutable historical audit sections and are superseded in place. The record is **acceptable as exploratory evidence after** the P0 fixes (manifest completeness/timestamp, EA `0.91x` addendum) and P1 fixes (header audit status, disposition/roadmap), followed by a final hash pass.

It should **not** be marked frozen yet because:

1. The manifest is not a complete inventory of the E30 commit (missing `p6_regression_headdim_20261208_152002.json`).
2. The EA "permitted claim" still contains the removed `0.91x`.
3. DA and RM have not signed; NP is this report.
4. The record has no explicit disposition/roadmap line for Direction C or the cross-model arena port.

Once the exact fixes in §5 are applied and the final 21/21 (or 22/22) hash pass is recorded, freeze at the commit containing this report; new E30 artifacts must get new run IDs, and the frozen manifest/evidence must not be overwritten.

*Read-only audit; the only file written is this report. No source, artifact, or signed review was modified.*

---

## 8. FINAL NP VERDICT — post-`1435f3d` (2026-12-08)

**Verification snapshot**: At verification start, `HEAD = 1435f3d` and the tracked tree was clean. Concurrent user edits appeared during verification (DA §9 SIGN, RM wording, `FINAL_STATUS.md`/E30 copyedits); NP did not modify them. Manifest/artifact hashes were verified against `1435f3d`; the concurrent edits do not touch any manifest-hashed file. This is an append-only final verdict; §§0–7 remain the audit record.

### 8.1 The five NP items

| NP item | Status | Verification |
|---|---|---|
| 1. Manifest entry 22 (`p6_regression_headdim`) | **CLOSED** | `e30_run_manifest.json` has `n_entries=22`; entry 22 is `p6_end_to_end/p6_regression_headdim_20261208_152002.json`, SHA256 `3739ee13...a89ddd`, 8,068 bytes, status `exploratory_control_n1_not_cited`. Independent re-hash: **22/22 SHA256 and byte counts match**, 0 missing. |
| 2. `refreshed_utc` | **CLOSED** | Added: `2026-12-08T08:52:35.4338202Z`; `created_utc` remains the original creation time (correct). |
| 3. EA §10 addendum | **CLOSED** | `reviews/ea_direction_c_20261208.md:577-589`: §8.4's `0.91–0.98x` is superseded by **0.98x only**; the `0.91x` from `p7_int8_nll64_...` is explicitly excluded. |
| 4. E30 header | **PARTIAL — stale RM/NP status** | `E30_DIRECTION_C_EVIDENCE.md:4` says "CA SIGN, EA SIGN; DA/RM/NP E30 reviews pending"; RM has now signed and this report is the NP sign. `FINAL_STATUS.md:67` still says "CA/EA SIGN, DA/RM/NP pending." |
| 5. Disposition section | **CLOSED** | `E30_DIRECTION_C_EVIDENCE.md:101-105`: Direction C closed; arena port deferred/not authorized; no paper claim. |

### 8.2 The DA fixes

The three DA edits are present in the evidence doc:

- **t-CI disclosure**: `E30_DIRECTION_C_EVIDENCE.md:29` now states the n=6 percentile interval is anti-conservative, gives the 340M t-CI lower bound **1.0063**, and labels the 340M result borderline. **CLOSED in §1.2.**
- **22/22 provenance**: `E30_DIRECTION_C_EVIDENCE.md:99` now says 22/22 and qualifies the metadata sentence for entry 22. **CLOSED.**
- **Median/run-range wording**: `E30_DIRECTION_C_EVIDENCE.md:87` now says "median speedups of 0.75-1.22x (observed run range 0.67-1.62)." **CLOSED in §3.**

However, two of these did **not** propagate to the summary/claim-boundary lines that the DA review named:

1. **DA MEDIUM-1 remains open in the permitted claim and summary docs.** `E30_DIRECTION_C_EVIDENCE.md:86` (the "Permitted" session bullet) still says only "1.08x [1.03, 1.13], n=6" without the t-CI/borderline caveat. `EXPERIMENT_LOG.md:498` and `FINAL_STATUS.md:69` also quote `1.079x [1.028,1.130]` without it. A reader using any of these three lines gets the bootstrap lower bound (2.8% minimum gain) instead of the t-CI lower bound (0.6%, borderline). This is exactly the claim-strength issue DA flagged.
2. **DA LOW-1 remains open in `FINAL_STATUS.md:70`.** It still says "other shapes 0.75-1.22x (unstable)" without "median" or the observed run range. The E30 §3 bullet is fixed; the status summary is not.

DA's §9 **SIGN (DA)**, present in the working tree at verification, explicitly classifies these two items as "summary hygiene, not numeric defects" and signs the exploratory record. NP accepts that classification: they are freeze-time copyedits (§8.5), not evidence blockers.

### 8.3 Audit-chain note (manifest count)

The current manifest has 22 entries, but CA's final sign (`reviews/ca_direction_c_20261208.md:585-612`) and RM's review (`reviews/rm_direction_c_20261208.md:43`) record the 21-entry manifest. Entry 22 is an uncited P6 regression control and does not change any signed claim, but the frozen record should acknowledge the post-sign addition: either add one sentence to `E30_DIRECTION_C_EVIDENCE.md:99` ("Entry 22 was added after the CA/EA/RM signs as an uncited control; their 21-entry signed claims are unchanged") or obtain a one-line CA/RM addendum confirming 22/22. This is a provenance/audit-chain note, not a numeric defect.

### 8.4 Verdict

**SIGN (NP)** — for the exploratory, stopped-direction E30 record only. The five NP items are closed: entry 22 is in the manifest and 22/22 hashes/bytes verify; `refreshed_utc` is present; EA §10 corrects the `0.91x` citation; the disposition section is present; the header is the only stale status token. DA's §9 **SIGN (DA)** is present in the working tree at verification (uncommitted; commit it with the freeze) and treats the remaining §3/log/status wording as non-blocking summary hygiene. RM is **SIGN (RM)**; CA and EA signed earlier. The E30 evidence, manifest, provenance, and Direction C stop are internally consistent and traceable.

This sign does not authorize any paper-level E30 claim, model-level INT8 speedup, quality-preserving claim, cross-model graph claim, or composition of the 1.45x with P6's 4.84x.

### 8.5 Non-blocking freeze-time copyedits (apply before external citation and the freeze commit)

1. **`submission/artifacts/E30_DIRECTION_C_EVIDENCE.md:86`** — add the t-CI caveat to the permitted session bullet, e.g.:
   > "On GDN-340M, fused-vs-two-pass session decode is 1.08x (percentile bootstrap [1.03,1.13]; t-CI [1.006,1.158], borderline), n=6; Kestrel 1.04x [0.99,1.08], not significant under both intervals; graph capture on this adapter path was not implemented."
2. **`EXPERIMENT_LOG.md:498`** — same parenthetical: "GDN-340M 1.079x [1.028,1.130] (percentile bootstrap; t-CI lower 1.006, borderline); Kestrel ... not significant."
3. **`FINAL_STATUS.md:69`** — same parenthetical, or label the 340M session result "preliminary/borderline."
4. **`FINAL_STATUS.md:70`** — change "other shapes 0.75-1.22x (unstable)" to "other shapes median 0.75-1.22x; observed run range 0.67-1.62x (unstable)."
5. **`E30_DIRECTION_C_EVIDENCE.md:4` and `FINAL_STATUS.md:67`** — update the audit-chain status to "CA/EA/RM/DA/NP SIGN" (this report is the NP sign; DA §9 is present but must be committed). Do not leave "RM/NP pending" in the frozen record.
6. **`E30_DIRECTION_C_EVIDENCE.md:99`** (or a CA/RM addendum) — record that entry 22 was added after the CA/EA/RM signs as an uncited control, so the 21-entry signed claims are unchanged and the current manifest is 22/22.

These are summary/status copyedits, not evidence or numeric defects. No artifact number, hash, run ID, or claim boundary changes. After the copyedits and the DA §9 commit, the E30 record is ready to freeze as exploratory evidence.

*Final NP verdict appended; no source, artifact, manifest, or signed review was modified. The DA §9 draft observed in the working tree is concurrent user work and was not edited.*

---

## 9. Post-sign remediation addendum (post-`ba82337`, 2026-12-08)

**Verification snapshot.** At the requested `HEAD = ba82337`: manifest `n_entries=24`; **24/24** worktree SHA256/byte checks pass; **22/22** `blob_sha256`/`blob_bytes` checks pass. The two entries without blob fields (`p6x_paired_analysis_20261208_161655.json` and `analyze_cross_model_session.py`) have worktree bytes equal to their canonical Git blobs. `e30_provenance.json` is schema **v6** with `git_head_at_generation=5342990`, `git_head_at_freeze=e5e832b`, `git_base=88c1746`; 7/7 worktree, canonical-LF blob, and `scripts_at_generation` hashes verify; `gemv_generation_note` and cross-model checkpoint SHAs are present. The FINAL_STATUS checklist is all `[x]` with evidence; E30/EXPERIMENT_LOG/README/TRACEABILITY/DECLARATION are synchronized on exploratory status, Direction C **STOPPED**, five-role SIGN, and no paper claim. The v3 paired analysis is current and v2 is `superseded_by_v3`. During verification the repo advanced from `ba82337` to `26a4f4c` (concurrent provenance correction); the content checks were re-run and remain numerically identical. Concurrent working-tree edits (role addenda, `EXPERIMENT_LOG.md`, adapter/test files) are user work and were not modified or verified here.

**NP SIGN remains valid at `ba82337`.** No numeric result, claim boundary, or Direction C disposition changed. The E30 exploratory record is ready to freeze on content.

**Exact remaining annotation/pointer items** (no numeric/claim change):

1. `e30_artifact_status_20261208.json`'s `e30_provenance.json` entry is a generation-time snapshot (`437718cc...` / 1,746 B) and does not match the current provenance (`f98248f0...` / 5,269 B at `ba82337`; after the later `26a4f4c` correction, `58c28461...` / 5,484 B). Refresh that sidecar entry and cascade the sidecar hash into the manifest/provenance, or explicitly scope the sidecar to the run JSONs and mark the provenance entry historical.
2. At the later `26a4f4c` provenance correction, the manifest's `blob_sha256`/`blob_bytes` for `e30_provenance.json` are stale (worktree SHA/bytes match). If freezing at `26a4f4c` or later, refresh that blob entry in the same final hash pass. At `ba82337` the manifest blob checks pass.
3. `FINAL_STATUS.md:4`, `submission/README.md:4`, `submission/artifacts/TRACEABILITY_REPORT.md:4`, and `submission/artifacts/ARTIFACT_DECLARATION.md:4` still say `aeb9b7e`; update them to the freeze commit. `ARTIFACT_DECLARATION.md:3` is v1.7 while README is v1.8; bump if the version headers are meant to match.

After the annotation/pointer refresh and the five-role post-sign addenda are committed, freeze at that commit. NP SIGN remains valid.

*Post-sign addendum appended; no source, artifact, manifest, or signed review was modified.*

NP SIGN remains valid at 469d1f0; post-addendum changes are provenance/docs/test-hygiene only.
