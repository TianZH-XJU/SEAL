# Group Audit — Process & Provenance (E30 / Direction C)

**Date**: 2026-12-08  
**Auditor role**: independent process/provenance subagent (read-only)  
**Range**: `f031504^..d4d5ba6` (24 commits; base `88c1746`, first E30 commit `f031504`, HEAD `d4d5ba6`, tag `v1.7`)  
**Objects**: all new/modified scripts and artifacts in the range, `results/manifests/e30_run_manifest.json`, `results/manifests/e30_provenance.json`, the E30 evidence/log/status docs, the five E30 role reports, and `submission/paper/main.tex`.

**Read-only statement**: no source, result, manifest, review, or doc was modified. This report is the only write. All hashes below were recomputed locally; checkpoint SHA256 values were recomputed from the on-disk safetensors.

---

## Verdict

**CONDITIONAL** — the numeric/claim core is sound and independently reproducible, the Direction C stop is correct, and the frozen-artifact policy was respected. The package is not PASS-clean because several provenance/hash/self-description and audit-chain fixes remain. There is **no CRITICAL or HIGH** finding: none of the issues below changes a number, the stop verdict, or a paper claim.

The seven MEDIUM items are: the `git_head_at_generation` mislabel, the script-hash CRLF/canonicalisation mismatch for two scripts, the uncovered post-sign `a4a972c` edit, the stale `FINAL_STATUS` P6 checklist / HEAD pointer, the missing per-artifact `exit_code`/validity gating, the missing overwrite guard in `analyze_cross_model_session.py`, and the non-self-describing invalid NLL artifacts.

---

## 1. Checks that passed

### 1.1 Frozen-artifact policy — PASS

`git diff --name-status f031504^..d4d5ba6` contains **no `M` or `D` under `triadic-gdn-inference/results/`**. All result files are additions (`A`): 20 result JSONs + 2 manifests. The only modified source file is `triadic-gdn-inference/src/models/triadic_gdn_decode.py` (`M`), which is the reviewed `_head_dim()` port, not a frozen kernel or golden tensor. No pre-existing result/checkpoint/manifest was overwritten. All new result filenames carry unique `20261208_*` run IDs.

### 1.2 Manifest integrity — PASS on its own terms

- `e30_run_manifest.json:4` `n_entries=22`; actual entries: 22. `created_utc` 08:32:26Z is the pre-v4 manifest creation; `refreshed_utc` 09:09:32Z (17:09 local) is after entry 22 (16:52) and is the current timestamp.
- Independent SHA256 + byte recount: **22/22 match, 0 missing**. `e30_provenance.json` itself is entry 14 and its current hash/bytes match.
- Status counts: 8 `current`, 8 `superseded*`, 3 `invalid`, 1 `exploratory_valid`, 1 `timing_valid_nll_invalid`, 1 `exploratory_control_n1_not_cited` = 22.
- Invalid graph scoping is correct: `_152829` (398 B, no norm/SHA, vacuous rel-L2 0.0) and `_152921` (norm 0.0, identical SHA) are `invalid`; `_152953` (norm 376.6/384.25, rel-L2 5.9%) is `exploratory_valid` (timing-only). `p7_int8_graph.py:89-98` writes the norm/SHA fields; the two invalid runs lack usable logits.
- `p7_int8_nll64` is correctly `invalid_off_by_one`: `p7_int8_nll64_20261208_153031.json:2,8,20,22` (`schema p7_int8_model_v1`, 64/64, drift 0.006531, 0.9106x, NLL delta −0.005228). The doc/log cite 0.91x only as invalid/not cited (`submission/artifacts/E30_DIRECTION_C_EVIDENCE.md:74`, `EXPERIMENT_LOG.md:505`).
- `p7_int8_model_152734` is coherent with `timing_valid_nll_invalid`: `p7_int8_model_20261208_152734.json:8,20,22` shows drift 0.005714, 0.9813x, NLL delta −0.006866; the timing/drift are used, the NLL is not. It is not self-describing (MEDIUM-7).

### 1.3 Provenance v5 — PASS on checkpoint/env/scripts/GEMV note

- E4 checkpoint `295ecd6605855b3bed9a6be6291064003b6a74bf97c8fca1b64bdc1cb9bdf9d5` — recomputed, matches `e30_provenance.json:4`.
- GDN-340M `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` — matches `:20`.
- Kestrel `9a4ef95877a3c2bfbc67e8deedb85cc8d519b4ac24d3f2d756afab6b28c65f52` — matches `:21`.
- GPU `NVIDIA GeForce RTX 3050 Ti Laptop GPU` / 4095 MiB (`nvidia-smi` 4096 MiB), torch `2.14.1+cu130`, triton `3.9.0` — all match `e30_provenance.json:5-8` and `environment_manifest.json`.
- 7/7 script SHA256 values match the **current worktree** files (`e30_provenance.json:10-16`).
- The GEMV generation-hash note is **honest**: `88ab0eff04f9778b66dfa123069749ad68fec01986be1a84b8b62fe550bbed87` is exactly the CRLF working-tree form of the pre-cleanup script content at `9dab064`; `fec12fd2...` is the current LF blob; `git diff 9dab064 e5e832b -- p7_int8_gemv.py` is exactly one removed duplicate `deq_err = cmp(...)` line. `e30_provenance.json:18` records both hashes. This part is accepted.
- Caveat: two of the seven recorded hashes are not the committed blob hashes (MEDIUM-2), and `git_head_at_generation` is not the artifact-generation HEAD (MEDIUM-1).

### 1.4 Numeric reproduction — PASS

Recomputed from the committed arrays:

| Quantity | Recomputed | Stored |
|---|---|---|
| GEMV lm_head median/range | 1.7466727362 / [1.7128814, 1.8806280] | exact |
| GEMV gate_up / down / qkv / o_proj / gate medians | 1.1666666 / 1.2156863 / 0.9259259 / 0.7959184 / 0.7450980 | exact |
| NLL mean delta (1024 deltas) | +0.0006756041204880603 | exact |
| NLL 10k bootstrap 95% CI | [−0.002927790677858866, +0.004202484513143645] | exact |
| 340M paired geomean / CI | 1.0794696018 / [1.0275686604, 1.1299248739] | exact |
| Kestrel paired geomean / CI | 1.0385493033 / [0.9899679141, 1.0771133532] | exact |
| Conv speedups | 3.1346155 / 2.9127604 / 2.9109546 | exact |
| First-call logit drift | 0.0055623605 | exact |

Cross-mode generated tokens in both n=6 session files agree 6/6 (two_pass = fused = reference), consistent with the docs.

### 1.5 Stop condition and protocol — PASS

- `PHASE_II_PLAN.md:76` is unchanged in the range; it says abort on “logit drift >1e-3, or greedy mismatch”.
- Measured first-call drift 0.005562 > 1e-3 (`p7_int8_nll_v4...:18,1051`); the full-model first T=1 drift 0.005714 is a second failure (`p7_int8_model...:8`). **Direction C is correctly STOPPED.**
- The NLL is disclosed as supporting only (`E30_DIRECTION_C_EVIDENCE.md:70`, `:64`; `RESEARCH_STATUS.md:350`). `quality_pass=true` is explicitly scoped to the NLL margin, not the drift gate (`E30:62`).
- NLL chronology: model drift 15:27:59; invalid nll64 15:30:59; valid nll_v2 16:01:49; stop commit `c158feb` 16:03:39; nll_v3 16:16:28; nll_v4 16:30:47. Thus nll_v2 was run ~2 minutes **before** the stop commit but **after** the drift failure was measured; v3/v4 are post-stop. This is consistent with “supporting only” and does not change the binding verdict.
- **No post-hoc change to the binding 1e-3 drift gate.** The +0.05-nat NLL margin was introduced with the corrected NLL protocol in `c158feb` after the initial invalid NLL; `p7_int8_nll.py:125` and the artifact admit “no separate dated freeze”. It is a supporting margin, not the stop gate. This is a disclosed LOW, not a gate flip.
- Step order: actual artifact mtimes are conv 15:23 → session/GEMV 15:23-15:25 → model 15:27 → graph 15:28-15:30 → nll64 15:30 → n6 session 15:32-15:36 → nll_v2 16:01 → paired 16:16/16:31. The brief’s “conv → session → GEMV → NLL → model → graph” is not the execution order; no live doc asserts that exact order, so this is informational (LOW-8), not a protocol violation.

### 1.6 Paper and stale-claim scan — PASS

- `submission/paper/main.tex` contains **no E30, 1.45x, 1.079x, 1.75x, 0.00556, or Direction C claim**. Its only INT8 mentions are related-work citations at `:65`. The P6 claim is present as `SYSTEM_GATE_SUPPORTED` at `:186`, consistent with the five P6 signatures (`PHASE_II_P6_AUTHORIZATION.md:102-110`; `reviews/p6_correctness_gate_adjudication_20261208.md:62-66`).
- E30 is explicitly “not in the paper” in `submission/artifacts/ARTIFACT_DECLARATION.md:73`, `TRACEABILITY_REPORT.md:179`, and `E30_DIRECTION_C_EVIDENCE.md:105`.
- Stale-token scan:
  - `1.73x` / `0.60-1.04x`: only historical CA/EA audit sections and unrelated files; live E30 docs use v4 1.75x and 0.75-1.22x, and `E30:52` marks v3 superseded. **PASS.**
  - `0.91x`: `E30:74` and `EXPERIMENT_LOG.md:505` explicitly say it came from the invalid 64-token NLL and is not cited. **PASS.**
  - `0.0065`, `1.64x`, `p7_int8_nll_v2` citations: absent from live E30 docs; v4 is cited; manifest marks v2 superseded. **PASS.**
  - `21/21`: no live E30 use; remaining occurrences are unrelated E17/E18 historical text. **PASS.**
  - `0.64x`: absent from live E30 docs; only historical EA prose and unrelated E7 NLL text. **PASS.**
  - `DA/RM/NP pending`: only historical review text; `E30:4`, `FINAL_STATUS.md:67`, and `RESEARCH_STATUS.md:342` say all five SIGN. **PASS for E30.**
  - `pending`: `FINAL_STATUS.md:60-64` still contains the stale P6 checklist (MEDIUM-4); E30 itself has no pending status. **PARTIAL.**

### 1.7 Five-role chain — all five end in SIGN, but coverage is incomplete

| Role | Final verdict | Signed snapshot | Later addendum? |
|---|---|---|---|
| CA | SIGN (`ca_direction_c:612`) | `fae79f9` | addendum at `628264f` (`:618-628`) |
| EA | SIGN (`ea_direction_c:571`) | `6fb6b23` | §10 at `0af48e9` (`:577-589`) |
| DA | SIGN (`da_direction_c:248,262`) | `1435f3d` | none |
| RM | SIGN (`rm_direction_c:13,138`) | `628264f` | closure at `4df796c` (`:166`) |
| NP | SIGN (`np_direction_c:283`) | `1435f3d` | none |

All five reports literally end in/retain SIGN. The coverage gap is MEDIUM-3: `a4a972c` (17:14:40) added the single-run/torch_chain disclosure at `E30:20` **after** DA/NP signed (16:59), after the CA addendum (`628264f`), after the EA §10 addendum (`0af48e9`), and after RM’s `4df796c` closure (17:13:43). No role report references `a4a972c`. The actual ancestry is `628264f → … → 155ae6c → 4df796c → a4a972c → 80a3fec → b541fd4 → 0ff6aeb → d4d5ba6`; the brief’s `628264f → 4df796c → 155ae6c` reverses `155ae6c` and `4df796c`. The RM report itself orders them correctly (`rm_direction_c:166`).

---

## 2. Findings

### CRITICAL

None.

### HIGH

None. The core numbers, stop verdict, paper boundary, and frozen-artifact policy all pass. The issues below are provenance/documentation/process fixes, not numeric or claim defects.

### MEDIUM

**MEDIUM-1 — `git_head_at_generation` is not the artifact-generation HEAD and is not the E30 base.**

- `e30_provenance.json:3` records `e5e832b2b4e0ffecf7b9bd9633226f351cfa426d`. `e5e832b` was committed at **16:37:49**; the cited v4 artifacts predate it: `p7_int8_gemv_v4...` 16:29:10, `p7_int8_nll_v4...` 16:30:47, `p6x_paired_analysis_v2...` 16:31:42.
- At v3 (`git show 9dab064:...e30_provenance.json`) the same field was `5342990a7e8aa0ed02871fa526828586463050fe`, which is the actual HEAD during the v4 runs (16:23:45-16:32:34). `git show 6fb6b23 -- e30_provenance.json` shows it was changed `5342990 → e5e832b` together with the GEMV hash refresh.
- The GEMV `generation_note` (`e30_provenance.json:18`) honestly covers the script-hash difference, but it does not correct the HEAD field; an external auditor checking out `e5e832b` does not get the code that generated the v4 GEMV artifact. The E30 doc calls this “git base” (`E30:99`), but the actual E30 base is `88c1746` (`f031504^`).
- **Impact**: provenance accuracy only; script hashes still pin the code and the note explains the one-line difference. **Fix**: record `git_head_at_generation: 5342990…` and a separate `git_head_at_freeze: e5e832b…` (and/or `git_base: 88c1746…`), or rename the field to `git_head_at_provenance_write`; add “v4 artifacts generated at 5342990; e5e832b is the post-cleanup freeze” to `generation_note`; recompute the provenance hash and its manifest entry (`e30_run_manifest.json:85-88`).

**MEDIUM-2 — Two of the seven recorded script hashes/bytes are CRLF worktree representations, not committed blobs.**

- `e30_run_manifest.json:109-112` records `analyze_cross_model_session.py` as `c6e4c609…` / **1356 B**. The committed blob at HEAD is `34e7c28a183f142f81614da32ede93571121cbeeac1ff686a1312e714bbfa7b2` / **1322 B** (LF). The worktree is a mixed/CRLF form; `git hash-object` normalizes it to the committed blob.
- `e30_provenance.json:11` records `p7_int8_nll.py` as `561044a4…` / 6053 B worktree; the committed blob is `c9ab845da9480245f7dc2bf09dc4fa66be54c0b01f05b386f735f25641348762` / 5917 B.
- This is the same phenomenon the GEMV note documents for GEMV (`88ab0eff` CRLF vs `fec12fd2` LF), but the note covers only GEMV. `.gitattributes` declares `*.py text eol=lf`; a clean checkout produces LF, so these two hashes are not reproducible from the repository even on Windows.
- **Impact**: an external verifier using a clean checkout fails the manifest/provenance for 2/7 scripts; content is identical after line-ending normalization, no numeric or claim impact. **Fix**: record canonical LF blob hashes/bytes (NLL `c9ab845d…`/5917; analyze `34e7c28a…`/1322), update `e30_run_manifest.json:109-112` and `e30_provenance.json:11,16`, recompute the provenance hash/manifest entry; or add a `hash_representation: crlf-worktree` note and document `core.autocrlf`.

**MEDIUM-3 — The final E30 content edit `a4a972c` is not covered by any role addendum; the five-role SIGN is not valid at HEAD.**

- `a4a972c` (17:14:40) changed `E30_DIRECTION_C_EVIDENCE.md:20` to add “Timing is a single run per width; ‘exact’ means rel-L2 0 vs the script’s `torch_chain` reference, not an independent numerical oracle.” This is a DA LOW-2/3 fix.
- It postdates DA’s SIGN (`da_direction_c:248`, 16:59), NP’s SIGN (`np_direction_c:283`, 16:59), CA’s `628264f` addendum, EA’s `0af48e9` addendum, and RM’s `4df796c` closure (17:13:43). `rg` finds no reference to `a4a972c` in any role report. The final RM commit `d4d5ba6` says “SIGN valid at 4df796c”, which is before this edit.
- The edit is disclosure-only and strengthens honesty; it does not change a number or the stop verdict. But the frozen record’s “five-role SIGN” is a roll-up of signatures at different snapshots, not a signature of the final text.
- **Fix**: append a DA post-sign addendum (and ideally one-line CA/EA/NP/RM acknowledgments) at `a4a972c`/`d4d5ba6`: “LOW-2/3 disclosure applied; no numeric/claim change; SIGN remains valid at HEAD.” Update `E30:4`/`FINAL_STATUS:67` to name the signed snapshot (or state “SIGN valid at d4d5ba6 after post-sign addenda”). Also correct the brief’s chain order: `155ae6c` precedes `4df796c`.

**MEDIUM-4 — `FINAL_STATUS.md` still lists completed P6 items as “Remaining to close”, and the HEAD pointer is stale.**

- `FINAL_STATUS.md:5` says “P6-v4 … five-role SIGN, paper claim activated … Final PDF: 6 pages, 156,842 B, SHA256 A8B7160B…”. `FINAL_STATUS.md:60-64` still has unchecked:
  - `[ ] P6 five-role sign-off (CA/EA/DA/RM red-line/NP)`;
  - `[ ] Paper: activate the P6 claim only after sign-off; add P6 section and re-scope main.tex:197`;
  - `[ ] Final PDF compile + page count + SHA256`;
  - `[ ] Commit + push E28/P6`.
- The P6 authorization table is all SIGN (`PHASE_II_P6_AUTHORIZATION.md:102-110`), the adjudication table is all SIGN (`reviews/p6_correctness_gate_adjudication_20261208.md:62-66`), `submission/paper/main.tex:186` contains the P6 section/claim, and the PDF is 156,842 B with SHA256 `A8B7160B…`. The checklist is stale.
- `FINAL_STATUS.md:4` and `submission/README.md:4` say Commit `80a3fec`; `TRACEABILITY_REPORT.md:4` says “Current HEAD: 80a3fec”; actual HEAD is `d4d5ba6` (tag v1.7). `80a3fec` is the content-freeze pointer (b541fd4), but `TRACEABILITY_REPORT`’s literal “Current HEAD” is false.
- **Fix**: mark `:60,:62,:63,:64` `[x]` with evidence; change `:4` to `d4d5ba6` or “content freeze 80a3fec; HEAD d4d5ba6 (RM-only edits)”; change `TRACEABILITY_REPORT.md:4` to `d4d5ba6` or the same freeze note; clarify the README/ARTIFACT declaration pointers.

**MEDIUM-5 — The 19 new E30 run JSONs have no `exit_code`/`run_id`, and the new scripts return 0 unconditionally; invalid runs were written with exit 0.**

- `results/AGENTS.md` requires every JSON to carry the OS exit code. The E30 JSONs do not. The only exception is entry 22 (`p6_regression_headdim...:269` `exit_code: 0`, `:22` `n_seeds_completed: 1`).
- `p7_int8_gemv.py:78` uses `all_finite = all(c["out_rel_l2"] == c["out_rel_l2"] ...)`, a NaN-only check; `:81` returns 0. `p7_int8_model.py:248`, `p7_int8_graph.py:102`, and `p6_cross_session.py:104` return 0 unconditionally (writes at `p7_int8_model.py:245`, `p7_int8_graph.py:100`, `p6_cross_session.py:101`). `p7_int8_graph.py` wrote both invalid graph runs (`_152829` missing norm/SHA; `_152921` zero norm) with exit 0; only the later manifest status flags them invalid. `p7_int8_nll.py:85` guards overwrite but does not gate `quality_pass`/drift on exit.
- `E30:99` acknowledges “no exit_code/env” but says the E30 JSONs “predate the P6-style metadata block” and that the gap “applies only to the pre-P6 artifacts.” That is chronologically wrong: E30 ran after P6 and is a new post-P6 experiment. Entry 22 is the only P6-style artifact.
- **Impact**: exit status cannot distinguish valid from invalid runs; the manifest statuses are post-hoc. The manifest/doc quarantine works, but the process is not self-checking. **Fix**: add `exit_code`/`run_id` via a new sidecar or new run IDs (do not overwrite frozen JSON), gate the scripts on finite/nonzero-norm/top1/accuracy and return 1 on failure, and rewrite `E30:99` as “the 19 E30 run JSONs lack exit_code/env; entry 22 is the P6-style control and carries them.”

**MEDIUM-6 — `analyze_cross_model_session.py` can overwrite a manifest-hashed artifact.**

- `analyze_cross_model_session.py:39` writes `args.out.write_text(...)` with no `if args.out.exists(): raise SystemExit(...)` guard. Every other new writer has the guard: `p4_cross_model_conv.py:56-57`, `p6_cross_session.py:82-83`, `p7_int8_gemv.py:46-47`, `p7_int8_nll.py:85-86`, `p7_int8_model.py:195-196`, `p7_int8_graph.py:70-71`.
- Pointed at `p6x_paired_analysis_v2_20261208_163140.json`, it would silently overwrite a manifest-hashed artifact, violating the frozen-artifact/output policy. It also lacks a `main()`/`if __name__ == "__main__"` guard.
- **Fix**: add the existence refusal and a `main()` wrapper; no numeric change.

**MEDIUM-7 — The invalid NLL artifacts are not self-describing; the manifest is the only “invalid” marker.**

- `p7_int8_model_20261208_152734.json:2,8,20,22` has `schema: p7_int8_model_v1`, a plausible `nll_delta: -0.0068657`, and `speedup_wall: 0.9813`; it does not say the NLL is off-by-one/invalid. `p7_int8_nll64_20261208_153031.json` is the same shape with `-0.005228`/0.9106.
- The manifest statuses (`e30_run_manifest.json:61-70`) and `E30:64,74` tell an auditor not to use the NLL, but a reader of the JSON alone sees valid-looking NLL fields. The status is coherent with the docs, but not embedded.
- **Fix**: do not overwrite the frozen JSON; add a small `e30_invalid_scope.json` sidecar (or new run-ID wrapper) with `nll_valid: false`, `nll_invalid_reason: "off-by-one target alignment"`, and cite it from `E30:64,74`/`EXPERIMENT_LOG:505`. Include `exit_code` there.

### LOW

**LOW-1 — Manifest status chains point to intermediate runs and one status is vague.** `e30_run_manifest.json` marks GEMV v1/v2 `superseded_by_v3`, but v3 is itself `superseded_by_v4`; NLL v2 is `superseded_or_invalid` although its 1024-token numbers are valid and only its metadata is superseded. Use `superseded_by_v4` (with a note) and `superseded_by_v4` respectively; no hash change.

**LOW-2 — Entry 22’s `exploratory_control_n1_not_cited` is overbroad.** `e30_run_manifest.json:133-136` lists `p6_regression_headdim_20261208_152002.json`; the artifact is `n_seeds_completed: 1`, `gate_supported: true` (`:22,255`), and its timing is cited by the CA report (`reviews/ca_direction_c:120,134`), even though it is not cited in the E30 claim docs. The label should be `exploratory_control_n1_not_in_E30_claims` (or add “CA cites timing only; gate_supported is degenerate n=1”). The `gate_supported: true` with a 1-sample bootstrap is a false-positive risk; the status mitigates it but should say so.

**LOW-3 — Encoding.** 19 of the 20 result JSONs are UTF-8; the superseded `p6x_paired_analysis_20261208_161655.json` is UTF-16LE, and `e30_run_manifest.json` has a UTF-8 BOM (needs `utf-8-sig`). This is disclosed in the CA/EA reports and does not affect the cited v2/v4 files. For portability, write the manifest without BOM and note the UTF-16 historical file.

**LOW-4 — Commands/args and environment docs are incomplete.** The E30 evidence doc lists artifact paths but not exact invocations; `ARTIFACT_DECLARATION.md` adds E28/E29 scripts but not the E30 scripts. The environment fingerprint at `ARTIFACT_DECLARATION.md:84-89` still says `pytorch 2.x`, `triton 2.x`, `cuda 12.x`, while the actual/provenance values are `2.14.1+cu130` and `3.9.0`. Add a short E30 reproduction block (commands/args for `p4_cross_model_conv.py`, `p6_cross_session.py --seeds 20264002..20264007 --n-tokens 12`, `p7_int8_* --out ...`, `analyze_cross_model_session.py --out ...`) and sync the fingerprint. Also `p6_cross_session.py:3` says 16-token while the cited artifacts are 12 (`:79` default 16; artifact `:12` 12), and `p4_cross_model_conv.py:3-4` names only C=3072 while `:54` tests 3136/3072/6144.

**LOW-5 — Residual INT8 code hygiene.** `src/kernels/int8_gemv.py:52-58` has no `K == w_int8.shape[1]` check; `Int8Linear` (`p7_int8_model.py:41-64`) has no `bias is None` guard and does not register `q`/`s` as buffers; there are no `tests/test_int8_gemv.py` cases. CA records these as residual, acceptable only because Direction C is stopped and the E30 callers pass safe shapes (`reviews/ca_direction_c:249-266,373`). If the kernel stays in the tree, add the K assert/bias guard/tests or mark it “stopped/not for production.”

**LOW-6 — Commit/freeze bookkeeping.** The actual chain is `628264f → 2e67dcc → 4feef6e → 155ae6c → 4df796c → a4a972c → 80a3fec → b541fd4 → 0ff6aeb → d4d5ba6`; the brief’s `628264f → 4df796c → 155ae6c` is not git order. `FINAL_STATUS:4`, `submission/README:4`, `ARTIFACT_DECLARATION:4`, and `TRACEABILITY:4` point to `80a3fec`, while HEAD is `d4d5ba6`; `b541fd4` deliberately froze references to `80a3fec`. Clarify “content freeze 80a3fec / HEAD d4d5ba6” in one place rather than presenting 80a3fec as current HEAD.

**LOW-7 — Working `PAPER_DRAFT.md` still says P6 pending.** `PAPER_DRAFT.md:5-6` says “P6 gate pending sign-off” and “P6 … pending”, while `submission/paper/main.tex:186` already carries `SYSTEM_GATE_SUPPORTED` and the P6 authorization/adjudication are all SIGN. The submission paper is correct; the working draft is stale. Update it when the working copy is next synced.

**LOW-8 — NLL margin/step order disclosures.** The +0.05-nat margin is script-level, not independently dated (`p7_int8_nll.py:125`; `E30:62`); nll_v2 was generated at 16:01:49 before the stop commit at 16:03:39 but after the drift failure at 15:27:59/15:30:59. The docs correctly say “supporting only”, but a one-line chronology in E30 §2.3 would make the “NLL did not drive the stop” point explicit. No gate change.

**LOW-9 — Claim-scope wording gaps.** E30 §1.2 does not say the session inputs are random token IDs (`p6_cross_session.py:32`); §2.1 does not say the GEMV weights/activations are synthetic Gaussian (`p7_int8_gemv.py:55-56`); §2.4 does not say the graph prompt is uniform-random and the compared logits are post-6-repeat (five warmup executions + one replay; capture records) (`p7_int8_graph.py:73-76,41-50`); §1.1’s C=3136 “E4” row is synthetic tensors (`p4_cross_model_conv.py:64`). The docs are exploratory and the claims are scoped, but these disclosures would make the operator evidence harder to over-read.

---

## 3. Exact remaining fix checklist

Ordered by priority. All are documentation/provenance edits; no re-run is required for any of them.

- [ ] **Provenance HEAD (MEDIUM-1).** `e30_provenance.json:3`: set `git_head_at_generation` to `5342990a7e8aa0ed02871fa526828586463050fe`; add `git_head_at_freeze: e5e832b2b4e0ffecf7b9bd9633226f351cfa426d` (and optionally `git_base: 88c17469888530b187a473112049d0f050faf4f8`); extend `generation_note` to say all v4 artifacts were generated at 5342990 and e5e832b is the post-cleanup freeze; recompute provenance SHA256/bytes and update `e30_run_manifest.json:85-88`.
- [ ] **Script hash canonicalisation (MEDIUM-2).** Either record LF blob hashes/bytes — `p7_int8_nll.py c9ab845d…/5917`, `analyze_cross_model_session.py 34e7c28a…/1322` — in `e30_provenance.json:11,16` and `e30_run_manifest.json:109-112` and re-hash the provenance, or add `hash_representation: crlf-worktree` plus a `core.autocrlf` note. Do not leave the 1356-B analyze entry as the only manifest hash without a representation note.
- [ ] **Post-sign addendum (MEDIUM-3).** Append to `reviews/da_direction_c_20261208.md` (after `:262`) a `a4a972c`/`d4d5ba6` addendum: “LOW-2/3 single-run/torch_chain disclosure applied; no numeric/claim change; DA SIGN remains valid at HEAD.” Add one-line acknowledgments to CA/EA/RM/NP (or a joint `reviews/` addendum) for `155ae6c`, `4df796c`, `a4a972c`, `b541fd4`, `0ff6aeb`, `d4d5ba6`. Update `E30:4`/`FINAL_STATUS:67` to name the signed snapshot/HEAD.
- [ ] **FINAL_STATUS/P6 checklist (MEDIUM-4).** `FINAL_STATUS.md:60,62,63,64` → `[x]` with evidence (`PHASE_II_P6_AUTHORIZATION.md:102-110`; `main.tex:186`; PDF 156,842 B / `A8B7160B…`; commit/push). `FINAL_STATUS.md:4` and `TRACEABILITY_REPORT.md:4` → `d4d5ba6` or “content freeze 80a3fec; HEAD d4d5ba6 (RM-only edits)”; align `submission/README.md:4` / `ARTIFACT_DECLARATION.md:4`.
- [ ] **exit_code/validity (MEDIUM-5/7).** Add a new sidecar (do not overwrite frozen JSON) recording `exit_code`, `run_id`, and for `p7_int8_model_152734`/`p7_int8_nll64` `nll_valid: false` + reason; gate `p7_int8_gemv.py`, `p7_int8_model.py`, `p7_int8_graph.py`, `p6_cross_session.py` on real finite/nonzero-norm/top1/accuracy checks and return 1 on failure. Rewrite `E30:99` to “the 19 E30 run JSONs lack exit_code/env; entry 22 is the P6-style control and carries them” and remove “pre-P6”.
- [ ] **Overwrite guard (MEDIUM-6).** `analyze_cross_model_session.py:39`: add `if args.out.exists(): raise SystemExit(f"refusing to overwrite {args.out}")` and a `main()`/`__main__` wrapper.
- [ ] **Manifest status labels (LOW-1/LOW-2).** Change GEMV v1/v2 to `superseded_by_v4` (or note the v3→v4 chain), NLL v2 to `superseded_by_v4`; change entry 22 to `exploratory_control_n1_not_in_E30_claims` (or add “CA cites timing only; `gate_supported` is a degenerate n=1 bootstrap”).
- [ ] **Encoding (LOW-3).** Write `e30_run_manifest.json` without BOM or document `utf-8-sig`; note the UTF-16 `p6x_paired_analysis_20261208_161655.json` is superseded/historical.
- [ ] **Reproduction docs (LOW-4).** Add E30 commands/args to `ARTIFACT_DECLARATION.md`; sync the environment fingerprint to `torch 2.14.1+cu130` / `triton 3.9.0`; fix `p6_cross_session.py:3` “16-token” → “12-token (cited runs)” and `p4_cross_model_conv.py:3-4` to name all three geometries.
- [ ] **Claim-scope disclosures (LOW-9).** Add one sentence each: session inputs are random token IDs; GEMV weights/activations are synthetic Gaussian (0.008 is a best-case quantization estimate); graph prompt is uniform-random and logits are compared after five warmup executions + one replay (six executed repeats; capture records); C=3136 is the E4-width synthetic tensor probe; conv “exact” means vs the script’s `torch_chain`.
- [ ] **Working draft (LOW-7).** `PAPER_DRAFT.md:5-6` P6 pending → signed/activated or mark the file as historical.

---

## 4. Audit limits

- This was a read-only desk audit: no GPU re-run of the E30 scripts. Numerical reproduction is from the committed arrays and artifacts; code correctness beyond static inspection is CA/EA’s signed scope.
- Checkpoint hashes were recomputed from the on-disk safetensors; the 1.3B checkpoint was not re-hashed because E30 does not instantiate it.
- The manifest hashes were recomputed against the worktree; the CRLF/blob distinction in MEDIUM-2 is an additional clean-checkout check, not a contradiction of the 22/22 worktree result.
- Historical audit reports (`reviews/*_direction_c_20261208.md`) contain superseded v2/v3 numbers in their narrative sections; their signed final sections supersede those passages, and the reports were not edited (immutable audit records). No live E30 claim doc carries those stale numbers.

*End of report. No source, result, manifest, review, or doc was modified; only this report was written.*

---

## Post-remediation recheck — HEAD `84731e3` (2026-12-08)

**Snapshot**: remediation frozen at `84731e30852491e3d7af06496a90681083714ae5`. The repository advanced during the recheck (`945d487 → aeb9b7e → … → 84731e3`); commits after `aeb9b7e` were provenance/docs/BOM/addenda and did not change an E30 result artifact or numeric claim. The requested `aeb9b7e` baseline and the frozen `84731e3` both verify; exact citations below are at `84731e3`.

**MEDIUM-1..7: all PASS.**

| Item | Status | Evidence |
|---|---|---|
| MEDIUM-1 provenance HEAD | **PASS** | `e30_provenance.json:2-3,24-26` records generation `5342990`, freeze `e5e832b`, base `88c1746`; `scripts_at_generation:67-97` now pins the actual producing worktree hashes (GEMV `88ab0eff…` pre-cleanup, NLL `561044a4…`, p4/p6/model/graph `5342990` blobs, analyze v3 `904c360d…`; v2 `c6e4c609…` separately). `gemv_generation_note` correctly says 5342990 is only the nearest base. |
| MEDIUM-2 manifest hashes | **PASS** | `e30_run_manifest.json:4` `n_entries=24`; independent check: **24/24 worktree SHA/bytes**, **22/22 `blob_sha256`/`blob_bytes`**, 0 errors; `hash_policy` present at `:5-6`. |
| MEDIUM-3 post-sign addenda | **PASS** | All five role reports contain one post-sign remediation addendum: `reviews/{ca,ea,da,rm,np}_direction_c_20261208.md`; they cover `155ae6c`/`4df796c`/`a4a972c` and the group-audit remediation. All five retain SIGN. |
| MEDIUM-4 FINAL_STATUS/HEAD | **PASS** | `FINAL_STATUS.md:59-64` checklist is 5/5 `[x]` with evidence (`PHASE_II_P6_AUTHORIZATION.md:102-110`, `main.tex:186`, PDF 156,842 B/`A8B7160B…`); P6 section/claim present. |
| MEDIUM-5 exit_code/validity | **PASS** | `e30_artifact_status_20261208.json:6-312` annotates 22 artifacts with `exit_code`, `run_id`, `status`, `nll_valid`/reason, `n_eval`, `timed_steps`, graph validity/scope, and `metadata_snapshot` provenance. No frozen result JSON was modified. |
| MEDIUM-6 fail-closed analysis | **PASS** | `analyze_cross_model_session.py:41-52,92-96,124` refuses empty/mismatched input and existing `--out`; tested: success exit 0, repeat exit 1 (`refusing to overwrite`), empty base exit 1; v3 output reproduces 1.0794696/1.0385493 with t-CI and input SHA256s. |
| MEDIUM-7 invalid NLL self-description | **PASS** | Sidecar `p7_int8_model_152734` and `p7_int8_nll64` entries have `nll_valid:false`, explicit reasons, `n_eval`/`timed_steps`, `timing_valid`; graph invalid entries have `valid:false` + reason. Frozen JSONs untouched. |

**Other checks.** Provenance `annotation_sidecar` `cccb311a…`/14,374 B and `paired_analysis_v3` `a48ad571…`/2,694 B match the on-disk files; the manifest sidecar entry is current. `scripts`/`scripts_blob` verify 7/7 against worktree and committed blobs. The v3 paired analysis carries input SHA256s (`f06823f9…`, `a094e843…`) and t-CI. The status sidecar has 22 annotations, including the `metadata_snapshot` provenance entry. `FINAL_STATUS`, README, declaration, traceability, and E30 doc now consistently say exploratory, Direction C **STOPPED**, no paper claim.

**Remaining items (LOW, non-blocking; no numeric/claim change).**

1. **EA addendum residual text.** `reviews/ea_direction_c_20261208.md:606` still says to refresh `gemv_generation_note` and the `annotation_sidecar` hash; both are now fixed (`e30_provenance.json` sidecar `cccb311a…`/14,374 B; note corrected). Append a one-line EA closure at `84731e3`.
2. **RM addendum residual text.** `reviews/rm_direction_c_20261208.md:185` still describes the old sidecar pointer (`98d4152f…`/14,207 vs `cf42198c…`/14,332); the current sidecar is `cccb311a…`/14,374 and matches provenance. Append a one-line RM closure.
3. **LOW-4 reproducibility block.** `submission/artifacts/ARTIFACT_DECLARATION.md:225` uses placeholder `--seeds 1 2 3 4 5 6` instead of the cited `20264002–20264007`, and the Step 8 block omits `p7_int8_model.py`/`p7_int8_graph.py` commands and uses v5 output names. The env fingerprint and p4/p6 docstrings are fixed.
4. **Freeze pointer label.** `submission/artifacts/TRACEABILITY_REPORT.md:4` says “Current HEAD: `1c7ba11`” and `FINAL_STATUS.md:4`/README/declaration cite `1c7ba11`; current HEAD is `84731e3`. They are content-freeze pointers; change “Current HEAD” to “content freeze `1c7ba11`; HEAD `84731e3`” or refresh to `84731e3`.
5. **Sidecar snapshot.** `e30_artifact_status_20261208.json:306-312` `metadata_snapshot` records provenance `c268d0ce…`/5,519; current provenance is `5f433503…`/5,519. It is explicitly a historical snapshot (authoritative hash in the manifest), so no action is required unless the snapshot should be current.

**Remediation verdict: PASS** for MEDIUM-1..7 and the claimed provenance/manifest/analysis/status fixes. The only remaining items are LOW documentation/pointer nits; no result artifact, numeric claim, status flag, or five-role SIGN changed during this recheck.

---

## Final freeze recheck — requested `ea51e00`; observed `49a84b5` (2026-12-08)

**Snapshot**: the requested `ea51e00` is present; the repository advanced to observed HEAD `49a84b5` during this check. Commits after `ea51e00` are the GEMV table-label correction, reproducibility commands/seed labels, and pointer labels; **no result JSON, numeric claim, status flag, or five-role SIGN changed**. Verification below is at observed HEAD `49a84b5`.

**MEDIUM-1..7: all PASS.**

- **M1 provenance**: `e30_provenance.json` v6 `git_head_at_generation=5342990`, `git_head_at_freeze=e5e832b`, `git_base=88c1746`; `scripts_at_generation` now records the actual producing code: p4 `ca01fc64…`, p6 `bcce7efa…`, GEMV `88ab0eff…` (pre-cleanup), NLL `561044a4…`, model `446d4e1b…`, graph `2f2d12fb…`, analyze v3 `904c360d…`; `analysis_scripts_at_generation` keeps v2 `c6e4c609…`. `gemv_generation_note` is correct. **PASS.**
- **M2 manifest**: `e30_run_manifest.json:4` `n_entries=24`; independent check **24/24 worktree SHA/bytes**, **22/22 `blob_sha256`/`blob_bytes`**, 0 errors; `hash_policy` present. **PASS.**
- **M3 addenda**: all five role reports contain one post-sign remediation addendum (`reviews/{ca,ea,da,rm,np}_direction_c_20261208.md`); all retain SIGN. **PASS.**
- **M4 FINAL_STATUS**: `FINAL_STATUS.md:59-64` is 5/5 `[x]`, 0 `[ ]`, with evidence; P6 claim/paper activation and PDF SHA present. **PASS.**
- **M5 validity/exit_code**: `e30_artifact_status_20261208.json` has 22 annotations with `exit_code`, `run_id`, `status`, `nll_valid`/reason, `n_eval`, `timed_steps`, graph validity/scope, plus `metadata_snapshot`; no result JSON modified. **PASS.**
- **M6 fail-closed analysis**: `analyze_cross_model_session.py:41-52,92-96,124` refuses empty/mismatched input and existing `--out`; temp tests: success 0, repeat 1 (`refusing to overwrite`), empty base 1; v3 reproduces `1.0794696/1.0385493` with t-CI and input SHA256s. **PASS.**
- **M7 invalid artifacts**: sidecar entries for `p7_int8_model_152734` and `p7_int8_nll64` have `nll_valid:false`, explicit reasons, `n_eval`/`timed_steps`; graph invalid entries have `valid:false` + reason. **PASS.**

**Explicit remaining items (LOW only, no numeric/claim change).**

1. **EA addendum residual text.** `reviews/ea_direction_c_20261208.md:606` still says to refresh `gemv_generation_note` and the `annotation_sidecar` hash; both are now correct (`gemv_generation_note` updated; sidecar `cccb311a…`/14,374 B matches provenance). Append a one-line EA closure at `49a84b5`.
2. **RM addendum residual text.** `reviews/rm_direction_c_20261208.md:185` still cites the old sidecar pointer (`98d4152f…`/14,207 vs `cf42198c…`/14,332); the current sidecar is `cccb311a…`/14,374 and matches provenance. Append a one-line RM closure.
3. **Sidecar snapshot.** `e30_artifact_status_20261208.json:306-312` `metadata_snapshot` records provenance `c268d0ce…`/5,519; current provenance is `5f433503…`/5,519. It is labeled a historical snapshot (authoritative hash in the manifest), so no action is required unless the snapshot is meant to be current.

**Final remediation verdict: PASS.** MEDIUM-1..7 are closed at the observed freeze; only the three LOW documentation/audit-trail closures above remain, and none changes a result artifact, numeric claim, status flag, or the five-role SIGN.
