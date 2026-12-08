# RM Red-Line / Topic-Drift Audit - E30 Direction C (SEAL)

**Date**: 2026-12-08
**Role**: RM (red-line / topic monitor)
**HEAD**: `1435f3d` ("E30 DA fixes: t-CI disclosure (340M borderline), median/run-range wording, manifest 22/22 provenance"); audit snapshot began at `a1ab07c`, and the line numbers below were re-checked against `1435f3d`.
**Scope**: `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md`; `EXPERIMENT_LOG.md` E30 (492-509); `FINAL_STATUS.md` E30 (67-71); `PHASE_II_PLAN.md:68-76`; the E30 artifacts under `triadic-gdn-inference/results/phase_ii/{p4_fused_conv,p6_cross_model,p7_int8}`; `results/manifests/e30_run_manifest.json` and `e30_provenance.json`; the red lines in `PAPER_DRAFT.md:6-7`; and `submission/paper/main.tex`.
**Read-only**: no source, artifact, manifest, or signed report was modified.

---

## Verdict

**SIGN (RM)** - the exploratory E30 record is accepted as a correctly stopped Direction C at the pre-registered logit-drift gate. The Direction C disposition is an honest negative, not a new speedup contribution; the cross-model checks are operator/session-level exploratory results and are not a paper claim.

This sign is for the **exploratory record only**. It does **not** authorize any paper-level E30 claim, any model-level or quality-preserving INT8 claim, any cross-model graph claim, or any composition of the 1.45x graph timing with P6's 4.84x. The low-severity items in Section 4 are documentation/provenance edits; none changes the stop verdict or the numeric evidence.

---

## 1. Checklist

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Direction C stopped at the pre-registered logit-drift gate (0.00556 > 1e-3); no quality-preserving or model-level INT8 claim | **PASS** | `p7_int8_nll_v4_20261208_162910.json:18` (`first_call_logit_rel_l2=0.005562360543792075`); `:1051` (`logit_drift_gate_1e-3=false`); `PHASE_II_PLAN.md:76`; `E30_DIRECTION_C_EVIDENCE.md:66-70`; `EXPERIMENT_LOG.md:504`; `FINAL_STATUS.md:70`. The forbidden list is explicit at `E30:91` ("INT8 gives a model-level speedup" or any quality-preserving claim) and `E30:105` ("No paper claim, no model-level INT8 speedup, no quality-preserving or cross-model graph claim"). |
| 2 | NLL is supporting evidence only; 1.45x graph+INT8 is exploratory and not composed with P6's 4.84x | **PASS** | `E30:54-64` (NLL), `:70` ("The NLL result is disclosed as supporting evidence ... but the protocol's guardrail is the binding verdict"); `:72-78` (exploratory timing); `:88` ("exploratory and not quality-preserving under the protocol"); `:93` ("Composing the 1.45x with P6's 4.84x" is forbidden). `EXPERIMENT_LOG.md:503-505` and `FINAL_STATUS.md:70` repeat the same boundary. No E30 document multiplies or adds 1.45x and 4.84x; 4.84x occurs only in the forbidden sentence at `E30:93`. |
| 3 | Cross-model claims: conv kernel operator-level only; session 1.079x/1.039x n=6 preliminary; graph "not implemented", not "infeasible" | **PASS** (LOW-1/LOW-2 open; LOW-3 closed at `1435f3d`) | Conv: `E30:10-20` is a width-probe table (`| Width probe |` header), `:17` now says "synthetic GDN-340M/Kestrel width", `:85` says "kernel ... at D=256"; `p4_cross_model_conv_20261208_152306.json:5-57` is a shape probe; `p4_cross_model_conv.py:3,54` uses synthetic geometries; CA records "no checkpoint instantiated" at `reviews/ca_direction_c_20261208.md:395`. Session: `E30:22-29` gives the adapter/FP32/stepwise-prefill regime, n=6, 12 tokens/seed, the percentile CI and the t-CI borderline caveat; `p6x_paired_analysis_v2_20261208_163140.json:5-39` gives 1.07947 [1.02757,1.12992] and 1.03855 [0.98997,1.07711], 1/6 regressions each. Graph: `E30:31-33` says "not implemented ... not shown infeasible"; `:92` forbids "graph is infeasible"; `EXPERIMENT_LOG.md:499` ("Do not call it infeasible"); `FINAL_STATUS.md:69` says "not implemented on the adapter path". The word "infeasible" appears only as a negation at `E30:33` ("not shown infeasible") and in the forbidden list at `E30:92`; it is never asserted. |
| 4 | No red-line #1 violation; no new gate-flip/speedup claim; Phase I pairing unchanged | **PASS** (LOW-6 closed at `1435f3d`) | Red line #1 (`PAPER_DRAFT.md:7`) is unchanged: the Phase I operator path still makes no speedup/gate-flip claim. E30 makes no Phase II system-gate claim: the 1.45x is a "within-graph timing observation" (`E30:76`), not end-to-end TPOT; the session 1.079x is a session-level adapter measurement below the 1.2x gate (`E30:22-29`). `submission/paper/main.tex` has no E30, 1.45x, or 1.079x claim; its only INT8 mentions are related-work citations at `main.tex:65` (Minima/DAMP/LinQuant). The paper's Phase I pairing is unchanged at `PAPER_DRAFT.md:6-7` and `main.tex:38,46,121,221`; `E30:29` now carries the 1.809x operator number alongside the 1.032653x/1.026383x model numbers. |
| 5 | Topic drift: E30 stays framed as a protocol honest negative rather than a new speedup contribution | **PASS** | `E30:101-105`: "Direction C is closed as a pre-registered honest negative ... No paper claim ... is made from E30." `EXPERIMENT_LOG.md:494` ("EXPLORATORY; Direction C STOPPED"), `:504` ("aborted as a pre-registered honest negative"); `FINAL_STATUS.md:67` ("exploratory") and `:70` ("Direction C STOPPED"). The positive cross-model results are operator/session-level and do not enter the paper; the paper's abstract/intro/T9 do not cite E30. |

---

## 2. Verified numbers

| Quantity | Artifact | Value |
|---|---|---|
| First-call logit drift | `p7_int8_nll_v4_20261208_162910.json:18` | 0.005562 (0.556%); gate `1e-3` (0.1%) -> FAIL; `:1051` gate false |
| NLL delta (BF16 -> INT8) | `p7_int8_nll_v4...json:9-15` | +0.0006756 nats; 95% CI [-0.0029278, +0.0042025]; 1024 tokens; `quality_pass=true` (`:17`) is the NLL margin, not the Direction C gate |
| Full-model first-step drift (independent second failure) | `p7_int8_model_20261208_152734.json:8` | 0.0057138 > 1e-3 |
| Eager INT8 | `p7_int8_model_20261208_152734.json:20-21` | 0.9813x wall / 0.9813x GPU ("neutral-to-slower") |
| Graph+INT8 | `p7_int8_graph_20261208_152953.json:8-12` | 6.342656 ms BF16 vs 4.374528 ms INT8 = 1.4499x; rel-L2 0.059153; top-1 agree |
| GEMV lm_head | `p7_int8_gemv_v4_20261208_162904.json:3-33` | 1.7467x [1.7129, 1.8806]; other shapes median 0.7451-1.2157x (observed run range 0.67-1.62) |
| Conv width probes | `p4_cross_model_conv_20261208_152306.json:5-57` | 3.1346x (C=3136/D=128), 2.9128x (C=3072/D=256), 2.9110x (C=6144/D=512); rel-L2 0.0 in all three |
| Session paired geomeans | `p6x_paired_analysis_v2_20261208_163140.json:5-39` | GDN-340M 1.07947 [1.02757,1.12992], 1/6 regressions; Kestrel 1.03855 [0.98997,1.07711], 1/6; n=6, 12 tokens/seed |
| Manifest status | `e30_run_manifest.json:4,55-58,61-70,115-136` | 22 entries; `_152953` is `exploratory_valid`; `_152829`/`_152921` are `invalid`; `p7_int8_nll64` is `invalid_off_by_one`; v4 GEMV/NLL and paired v2 are `current`; entry 22 is `exploratory_control_n1_not_cited` |

---

## 3. Red-line matrix

| Red line | Status | Evidence |
|---|---|---|
| #1 - no speedup/gate-flip claim for the Phase I operator path; Phase II system gate only under the E28 amendment | **PASS** | E30 makes no Phase I operator claim and no Phase II system-gate claim. The 1.45x is a within-graph timing observation (`E30:76`); the session 1.079x is below the 1.2x gate (`E30:22-29`). `PAPER_DRAFT.md:6-7` is unchanged; `main.tex` has no E30 claim. |
| #2 - operator 1.809x and model 1.032653x/1.026383x always together | **PASS with LOW-6** | The paper pairing is unchanged. `E30:29` cites "~1.03x from the recurrent kernel alone" without the 1.809x operator number; this is a lone Phase I model reference, not a new Phase I claim. Add the pairing or drop the parenthetical. |
| #3 - 12 profile acquisitions are non-independent | N/A | No new profile acquisition or bootstrap claim in E30. |
| #4 - census is not TPOT | N/A | E30 uses session wall latency and graph replay time, not census. |
| #5 - CUPTI inflation | N/A | No CUPTI-derived share claim in E30. |
| #6 - no invention claim | N/A | No priority/invention claim. |
| #7 - three of four checkpoints on one consumer GPU; quality floor disclosed | **PASS** | E30 is exploratory and does not generalize quality; `E30:63` discloses the token-level CI over one contiguous WikiText-2 chunk. |
| #8 - no new paper numbers except E28/E29 | **PASS** | `main.tex` has no E30 numbers; `E30:105` says "No paper claim". Any future paper use of E30 would require a red-line #8 amendment and the five-role chain. |

---

## 4. Findings

At the audit snapshot `a1ab07c`, the record had several low-severity summary gaps. The subsequent `1435f3d` and `628264f` commits closed all of them except LOW-7; the other LOW items are recorded here as closed for audit continuity. All are LOW and non-blocking for the exploratory sign; none changes the stop verdict or the numeric evidence.

### LOW-1 (closed at `628264f`) - 340M session t-CI/borderline caveat

`E30:29` discloses the t-interval sensitivity: 340M lower bound 1.0063 (minimum gain 0.6%, not 2.8%), so the result is borderline; Kestrel is non-significant under both intervals. `E30:86` now adds "percentile CI; t-CI lower 1.006, borderline - see 1.2"; `FINAL_STATUS.md:69` adds "340M; percentile CI, t-CI lower 1.006, borderline"; and `EXPERIMENT_LOG.md:498` adds "340M t-CI lower 1.006, borderline". The summary lines no longer overstate the 340M minimum gain. No action.

### LOW-2 (closed at `628264f`) - Synthetic C=3072 label

`E30:17` says "synthetic GDN-340M/Kestrel width"; `FINAL_STATUS.md:69` says "all width probes synthetic, no checkpoint instantiated"; and `EXPERIMENT_LOG.md:497` now says "synthetic width probes C=3072/D=256 ... C=6144/D=512; no checkpoint is instantiated." The 2.91x is consistently presented as an operator-level width probe, not a Kestrel checkpoint measurement. No action.

### LOW-3 (closed at `1435f3d`) - Graph scope in `FINAL_STATUS`

`FINAL_STATUS.md:69` now says "graph capture not implemented on the adapter path"; `E30:31` and `EXPERIMENT_LOG.md:499` are also scoped. The word "infeasible" is never asserted; it appears only as a negation at `E30:33` and in the forbidden list at `E30:92`. No action.

### LOW-4 (closed at `1435f3d`) - "Model-level timing" heading

`E30:72` now heads the subsection "Within-graph timing on the P6 runtime (exploratory only)", and `E30:88` says the 1.45x is "a within-graph BF16->INT8 delta, not an end-to-end graph-vs-eager gain". This removes the "model-level" wording that the forbidden list bans. No action.

### LOW-5 (closed at `1435f3d`) - P6-runtime rationale

`E30:88` now states that the graph replay is "on the P6 runtime" and that the 1.45x is a within-graph BF16->INT8 delta, not an end-to-end graph-vs-eager gain. `p7_int8_graph.py:27,32-37` confirms the P6 runtime use. The no-composition rule at `E30:93` now has its rationale. No action.

### LOW-6 (closed at `1435f3d`) - Phase I pairing

`E30:29` now says "E4 Phase I model result (1.032653x/1.026383x, reported together with the 1.809x operator number; the recurrent kernel alone is ~1.03x)." This satisfies red line #2 in the E30 note. No action.

### LOW-7 - "v1-v3 block_n=8 or single-run" mischaracterizes v3

`E30:52` says "v1-v3 block_n=8 or single-run numbers are superseded." v3 was `block_n=16` with 3 reps (`reviews/ca_direction_c_20261208.md:440`; `p7_int8_gemv_v3_20261208_161430.json`), not `block_n=8` or single-run; v3 is superseded by v4, but for the v3/v4 result difference, not for `block_n=8`.

**Recommended edit**: "v1-v2 block_n=8/single-run numbers are superseded; v3 is block_n=16 but superseded by v4."

### LOW-8 - Cross-model session checkpoints lack SHA256 in the provenance sidecar

`E30:99` says `e30_provenance.json` supplies "checkpoint SHA256 `295ecd66...`". That is the E4 `original` checkpoint used by the INT8/Direction C artifacts. The cross-model session uses `checkpoints/gdn340m` and `checkpoints/gdn340m_kestrel`; their SHAs are not in the sidecar or the session JSONs. EA verified them independently (GDN-340M `57845cde...`, Kestrel `9A4EF958...`) but records that "None of these is recorded in the artifacts" (`reviews/ea_direction_c_20261208.md:78`).

**Why it matters**: the 1.079x/1.039x session numbers are a cross-model claim; without the two checkpoint SHAs, the claim is path-pinned but not byte-pinned.

**Recommended edit**: add the GDN-340M and Kestrel SHA256 values to `e30_provenance.json` (or scope the existing `ckpt_sha256` field to E4 and add a `cross_model_ckpts` block).

### LOW-9 (closed at `1435f3d`) - `quality_pass=true` wording

`E30:62` now says "This `quality_pass=true` refers only to the NLL margin; the Direction C logit-drift gate still fails." `E30:70` says the guardrail is the binding verdict. The sample-scoped "does not measurably degrade this 1024-token sample" is immediately followed by that qualification. No action; keep the qualifier.

### LOW-10 (open, status hygiene; not an RM finding) - DA/RM/NP pending label

At `1435f3d`, the DA report is `CONDITIONAL (DA)` (`reviews/da_direction_c_20261208.md:15`), this RM report is SIGN, and NP is pending. `E30:4` and `FINAL_STATUS.md:67` still say "DA/RM/NP pending". The Plan role should update the status line to "DA CONDITIONAL, RM SIGN, NP pending" after the DA conditions are closed.

---

## 5. Topic-drift assessment

**The record stays an honest negative.** The binding disposition is stated three times in the evidence doc (`E30:4`, `:66-70`, `:101-105`), in the log (`EXPERIMENT_LOG.md:494`, `:504`), and in the status file (`FINAL_STATUS.md:67`, `:70`). `E30:101` says "Direction C is closed as a pre-registered honest negative at the 1e-3 logit-drift gate"; `E30:105` says "No paper claim, no model-level INT8 speedup, no quality-preserving or cross-model graph claim is made from E30." The NLL is explicitly demoted to supporting evidence (`E30:70`), and the 1.45x is explicitly exploratory and not quality-preserving (`E30:76`, `:88`).

**The positive cross-model results are not a new paper contribution.** They are operator-level (conv width probes, `E30:10-20`) and session-level (adapter FP32, n=6, `E30:22-29`). They do not appear in `submission/paper/main.tex`; the paper's only INT8 mentions are related-work citations (`main.tex:65`). The paper's abstract/intro/T9 do not cite E30. The E28 amendment (`PAPER_DRAFT.md:6`) permits only the P6 runtime system-gate claim and says "No other Phase II system-gate claims are permitted"; E30 makes none.

**Residual drift vectors to watch**:
1. The cross-model numbers remain operator/session-level exploratory results; do not let them become a paper contribution (`E30:105`).
2. The only open RM wording item is LOW-7: `E30:52` still says "v1-v3 block_n=8 or single-run numbers are superseded", while v3 was block_n=16/3-rep. It is a non-numeric provenance description and does not affect the sign.

None of these is a current red-line violation. They are claim-boundary hygiene for an exploratory record.

---

## 6. What this sign does not authorize

This RM sign is for the exploratory E30 record only. It does not authorize:

- any paper-level E30 claim (red line #8 still bars new paper numbers except E28/E29; `PAPER_DRAFT.md:7`);
- any model-level INT8 speedup or quality-preserving claim (`E30:91`, `:105`);
- any cross-model graph claim, or the statement that graph replay is "infeasible" on D=256 (`E30:92`);
- composing the 1.45x graph timing with P6's 4.84x (`E30:93`);
- using the invalid 16/64-token NLL or the vacuous graph JSONs (`E30:94`; manifest statuses at `e30_run_manifest.json:46,52,70`).

The correct verdict becomes **WITHHOLD** if any of the following happens: an E30 number enters `main.tex` without a red-line #8 amendment and the five-role chain; the 1.45x is composed with P6's 4.84x; "not implemented" is restated as "infeasible"; or the logit-drift stop is softened or the NLL is used as a quality-preserving claim.

---

## 7. Final statement

**SIGN (RM).** The E30 record correctly stops Direction C at the pre-registered logit-drift gate: `first_call_logit_rel_l2=0.005562` is 5.56x the 1e-3 threshold (`p7_int8_nll_v4...json:18,1051`; `PHASE_II_PLAN.md:76`), and the full-model first-step drift 0.005714 is an independent second failure (`p7_int8_model...json:8`). The NLL is disclosed as supporting evidence only (`+0.00068` nats, CI [-0.00293, +0.00420]; `E30:54-70`). The 1.45x graph+INT8 timing is explicitly exploratory and is not composed with P6's 4.84x (`E30:72-78,88,93`). The cross-model conv result is operator-level width probing, the session result is n=6 adapter/FP32 preliminary, and the graph negative is "not implemented", not "infeasible" (`E30:10-33`). The paper is unchanged and contains no E30 claim.

The open RM wording item is LOW-7 (the v3 `block_n` characterization); the session t-CI/borderline caveat, synthetic C=3072 label, graph scope, P6-runtime rationale, Phase I pairing, cross-model checkpoint SHAs, `quality_pass` wording, and five-role status line are now closed in the `628264f` tree. None changes the stop verdict or the numeric evidence.

*RM sign-off: E30 / Direction C (SEAL) - SIGN (exploratory record only).*

---

## 8. Addendum (post-sign verification, `628264f`)

**Manifest entry 22 acknowledged.** `p6_regression_headdim_20261208_152002.json` (`status: exploratory_control_n1_not_cited`) was added to `e30_run_manifest.json` after the RM SIGN as an uncited control. `e30_provenance.json` v5 `manifest_notes` (`:23`) records that it is not used in any E30 claim. I recomputed all 22 manifest SHA256 values at `628264f`: **22/22 match**.

**Post-sign copyedits verified (no numeric changes).**

- **Session regime + t-CI:** `E30:86` and `FINAL_STATUS.md:69` now carry adapter/FP32/stepwise/12-token/n=6/preliminary and the 340M t-CI lower 1.006/borderline caveat; `EXPERIMENT_LOG.md:498` also carries the t-CI caveat. PASS.
- **C=3072 synthetic label:** `E30:17` says "synthetic GDN-340M/Kestrel width"; `FINAL_STATUS.md:69` says "all width probes synthetic, no checkpoint instantiated"; `EXPERIMENT_LOG.md:497` says "synthetic width probes C=3072/D=256 ... C=6144/D=512; no checkpoint is instantiated." PASS.
- **"on the adapter path" in `FINAL_STATUS`:** `FINAL_STATUS.md:69` now says it. PASS.
- **§2.4 heading:** `E30:72` now reads "Within-graph timing on the P6 runtime (exploratory only)". PASS.
- **P6-runtime rationale:** `E30:88` now says "on the P6 runtime ... within-graph BF16->INT8 delta, not an end-to-end graph-vs-eager gain". PASS.
- **Phase I pairing:** `E30:29` now pairs 1.032653x/1.026383x with the 1.809x operator number. PASS.
- **v3 characterization:** **not found in the current tree.** `E30:52` still says "v1-v3 block_n=8 or single-run numbers are superseded", while v3 was block_n=16/3-rep (`reviews/ca_direction_c_20261208.md:440`). This is the one remaining LOW-7 wording item; it is non-numeric and does not affect the sign.
- **Cross-model checkpoint SHAs:** `e30_provenance.json:19-22` records `gdn340m 57845cde...` and `gdn340m_kestrel 9a4ef958...`. All 7 script hashes in the same file match the current scripts. PASS.
- **`quality_pass` wording:** `E30:62` now says `quality_pass=true` refers only to the NLL margin and the Direction C drift gate still fails. PASS.

**RM SIGN remains valid at `628264f`.** The post-sign changes are documentation/provenance edits plus one uncited control entry; no E30 numeric result, stop verdict, or claim boundary changed. The red-line/topic-drift checks in Sections 1-3 still pass. Entry 22 is acknowledged as an uncited post-sign control and does not enter any E30 claim. The only open RM note is LOW-7 (v3 `block_n` wording), which is non-numeric and does not affect the sign.

*RM sign-off remains: E30 / Direction C (SEAL) - SIGN (exploratory record only), valid at `628264f`.*

**Closure (post-addendum, `4df796c`):** LOW-7 is fixed at `155ae6c` (`E30:52` now reads "v1/v2 (block_n=8, single-run) and v3 (block_n=16, 3 reps) are superseded by v4; only v4 is cited"); the synthetic D=256/C=6144 labels (`E30:85`, `EXPERIMENT_LOG.md:497`) and the provenance v5 cross-model checkpoint SHAs (`e30_provenance.json:19-21`) are verified; manifest 22/22 and all 7 script hashes match; no remaining RM notes; SIGN remains valid at `4df796c`.
