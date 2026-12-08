# RM Red-Line / Topic-Drift Audit - E30 Direction C (SEAL)

**Date**: 2026-12-08
**Role**: RM (red-line / topic monitor)
**HEAD**: `a1ab07c` ("E30 status: CA/EA SIGN recorded (DA/RM/NP E30 reviews in flight)")
**Scope**: `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md`; `EXPERIMENT_LOG.md` E30 (492-509); `FINAL_STATUS.md` E30 (67-71); `PHASE_II_PLAN.md:68-76`; the E30 artifacts under `triadic-gdn-inference/results/phase_ii/{p4_fused_conv,p6_cross_model,p7_int8}`; `results/manifests/e30_run_manifest.json` and `e30_provenance.json`; the red lines in `PAPER_DRAFT.md:6-7`; and `submission/paper/main.tex`.
**Read-only**: no source, artifact, manifest, or signed report was modified.

---

## Verdict

**SIGN (RM)** - the exploratory E30 record is accepted as a correctly stopped Direction C at the pre-registered logit-drift gate. The Direction C disposition is an honest negative, not a new speedup contribution; the cross-model checks are operator/session-level exploratory results and are not a paper claim.

This sign is for the **exploratory record only**. It does **not** authorize any paper-level E30 claim, any model-level or quality-preserving INT8 claim, any cross-model graph claim, or any composition of the 1.45x graph timing with P6's 4.84x. The low-severity items in Section 4 are copyedits; none changes the stop verdict or the numeric evidence.

---

## 1. Checklist

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Direction C stopped at the pre-registered logit-drift gate (0.00556 > 1e-3); no quality-preserving or model-level INT8 claim | **PASS** | `p7_int8_nll_v4_20261208_162910.json:18` (`first_call_logit_rel_l2=0.005562360543792075`); `:1051` (`logit_drift_gate_1e-3=false`); `PHASE_II_PLAN.md:76`; `E30_DIRECTION_C_EVIDENCE.md:66-70`; `EXPERIMENT_LOG.md:504`; `FINAL_STATUS.md:70`. The forbidden list is explicit at `E30:91` ("INT8 gives a model-level speedup" or any quality-preserving claim) and `E30:105` ("No paper claim, no model-level INT8 speedup, no quality-preserving or cross-model graph claim"). |
| 2 | NLL is supporting evidence only; 1.45x graph+INT8 is exploratory and not composed with P6's 4.84x | **PASS** | `E30:54-64` (NLL), `:70` ("The NLL result is disclosed as supporting evidence ... but the protocol's guardrail is the binding verdict"); `:72-78` (exploratory timing); `:88` ("exploratory and not quality-preserving under the protocol"); `:93` ("Composing the 1.45x with P6's 4.84x" is forbidden). `EXPERIMENT_LOG.md:503-505` and `FINAL_STATUS.md:70` repeat the same boundary. No E30 document multiplies or adds 1.45x and 4.84x; 4.84x occurs only in the forbidden sentence at `E30:93`. |
| 3 | Cross-model claims: conv kernel operator-level only; session 1.079x/1.039x n=6 preliminary; graph "not implemented", not "infeasible" | **PASS** (with LOW-1/LOW-2/LOW-3 copyedits) | Conv: `E30:10-20` is a width-probe table (`| Width probe |` header), `:85` says "kernel ... at D=256"; `p4_cross_model_conv_20261208_152306.json:5-57` is a shape probe; `p4_cross_model_conv.py:3,54` uses synthetic geometries; CA records "no checkpoint instantiated" at `reviews/ca_direction_c_20261208.md:395`. Session: `E30:22-29` gives the adapter/FP32/stepwise-prefill regime, n=6, 12 tokens/seed, paired geomean and CI; `p6x_paired_analysis_v2_20261208_163140.json:5-39` gives 1.07947 [1.02757,1.12992] and 1.03855 [0.98997,1.07711], 1/6 regressions each. Graph: `E30:31-33` says "not implemented ... not shown infeasible"; `:92` forbids "graph is infeasible"; `EXPERIMENT_LOG.md:499` ("Do not call it infeasible"); `FINAL_STATUS.md:69` says "not implemented". The only occurrence of "infeasible" is in the forbidden list. |
| 4 | No red-line #1 violation; no new gate-flip/speedup claim; Phase I pairing unchanged | **PASS** (with LOW-6 note) | Red line #1 (`PAPER_DRAFT.md:7`) is unchanged: the Phase I operator path still makes no speedup/gate-flip claim. E30 makes no Phase II system-gate claim: the 1.45x is a "within-graph timing observation" (`E30:76`), not end-to-end TPOT; the session 1.079x is a session-level adapter measurement below the 1.2x gate (`E30:22-29`). `submission/paper/main.tex` has no E30, 1.45x, or 1.079x claim; its only INT8 mentions are related-work citations at `main.tex:65` (Minima/DAMP/LinQuant). The paper's Phase I pairing is unchanged at `PAPER_DRAFT.md:6-7` and `main.tex:38,46,121,221`. |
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
| GEMV lm_head | `p7_int8_gemv_v4_20261208_162904.json:3-33` | 1.7467x [1.7129, 1.8806]; other shapes 0.7451-1.2157x |
| Conv width probes | `p4_cross_model_conv_20261208_152306.json:5-57` | 3.1346x (C=3136/D=128), 2.9128x (C=3072/D=256), 2.9110x (C=6144/D=512); rel-L2 0.0 in all three |
| Session paired geomeans | `p6x_paired_analysis_v2_20261208_163140.json:5-39` | GDN-340M 1.07947 [1.02757,1.12992], 1/6 regressions; Kestrel 1.03855 [0.98997,1.07711], 1/6; n=6, 12 tokens/seed |
| Manifest status | `e30_run_manifest.json:4,55-58,61-70,115-130` | 21 entries; `_152953` is `exploratory_valid`; `_152829`/`_152921` are `invalid`; `p7_int8_nll64` is `invalid_off_by_one`; v4 GEMV/NLL and paired v2 are `current` |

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

## 4. Findings (all LOW; non-blocking for the exploratory sign, recommended before external citation)

### LOW-1 - Session regime caveat is missing from the permitted bullet and `FINAL_STATUS`

`E30:86` authorizes: "On GDN-340M, fused-vs-two-pass session decode is 1.08x [1.03, 1.13], n=6; Kestrel 1.04x [0.99, 1.08], not significant; graph capture on this adapter path was not implemented." `FINAL_STATUS.md:69` repeats the 1.079x/1.039x without the regime. The caveat is one section above at `E30:22-29`: adapter session, FP32, stepwise prefill fallback at D=256, 12 tokens/seed, not the BF16 arena runtime. The EA's signed v4 claim correctly says "FP32, stepwise prefill, n=6, 12 tokens/seed ... preliminary" (`reviews/ea_direction_c_20261208.md:531`; sign at `:571`), and the EA's preliminary-language note is at `:249`.

**Why it matters**: the 1.079x is the most quotable positive number in E30. Without the regime, a reader can turn a session-level adapter result into a model-level or end-to-end speedup claim. This is a topic-drift risk, not a current violation, because `E30:105` says no paper claim.

**Recommended edit**: add "adapter, FP32/stepwise prefill, 12 tokens/seed, n=6, preliminary" to `E30:86` and `FINAL_STATUS.md:69`.

### LOW-2 - Conv width probes are synthetic, but only C=6144 is labeled synthetic

`E30:14-20` labels the C=6144/D=512 row "synthetic wide probe" and says "the C=6144 case is a synthetic width probe, not a checkpoint measurement." The C=3072/D=256 row is also a synthetic shape probe: `p4_cross_model_conv.py:3` says it tests "at the GDN-340M/Kestrel conv width" and `:54` uses a fixed geometry list with no checkpoint load. CA records "no checkpoint instantiated" at `reviews/ca_direction_c_20261208.md:395`. The table header `| Width probe |` mitigates the risk, and `E30:85` says "kernel ... at D=256", not "on Kestrel".

**Why it matters**: the row label "GDN-340M / Kestrel" plus the "Cross-model checks" heading can be read as a checkpoint measurement. The 2.91x is an operator-level width probe, not a cross-model checkpoint result.

**Recommended edit**: label all three rows as synthetic shape probes (no checkpoint instantiated) in `E30:14-20`, `EXPERIMENT_LOG.md:497`, and `FINAL_STATUS.md:69`.

### LOW-3 - `FINAL_STATUS` graph phrase lacks "on the adapter path"

`FINAL_STATUS.md:69` says "graph capture not implemented (unpinned token tensor; state rebind needs arena port)" in the same section whose next bullet reports "graph+INT8 1.45x" (`:70`). The E30 evidence is precise: `E30:31` says "Graph capture on the adapter path: not implemented"; `E30:33` says the full four-arm cross-model runtime was "not implemented, not shown infeasible." `EXPERIMENT_LOG.md:499` also says "on the adapter path."

**Why it matters**: without the qualifier, a reader can conclude that graph capture is globally unimplemented, contradicting the E4 P7 graph result, or can drift to "graph is infeasible" - the exact wording the record forbids.

**Recommended edit**: `FINAL_STATUS.md:69` -> "graph capture on the adapter path not implemented".

### LOW-4 - "Model-level timing" heading uses the phrase the forbidden list bans

`E30:72` heads the subsection "Model-level timing (exploratory only)", while `E30:76` says the 1.45x "is not a model-level or quality-preserving claim", and `E30:91` forbids "INT8 gives a model-level speedup." The heading describes the measurement level, not a claim, but a skimmer can quote "model-level ... 1.45x."

**Recommended edit**: rename to "Full-model timing (exploratory only)" and state that the 1.45x is a within-graph BF16 -> INT8 delta, not an independent end-to-end gain.

### LOW-5 - The 1.45x graph runs on the P6 runtime; say so to reinforce the no-composition rule

`p7_int8_graph.py:27` imports `p6_end_to_end_system as p6`; `:32-37` calls `p6.set_mode("fused")`, `p6.set_fused_conv(True)`, `p6.reset_states()`, and `p6._capture_safe_patch`. The 1.45x is therefore a within-graph BF16 -> INT8 delta on the P6 runtime, not a separate graph stack and not an end-to-end graph-vs-eager gain. `E30:76` says "within-graph timing observation" and `E30:93` forbids composition with P6's 4.84x, but the rationale is implicit.

**Why it matters**: because the graph is the P6 runtime, the composition 4.84x x 1.45x is especially tempting; it would double-count the graph and mix a within-graph weight-format delta with an end-to-end runtime ratio.

**Recommended edit**: add one sentence to `E30:76`: "The graph is the P6 runtime with INT8 linears; 1.45x is the BF16 -> INT8 delta inside that graph, not an additional end-to-end gain, so it cannot be multiplied by 4.84x."

### LOW-6 - Lone "~1.03x" Phase I reference in the session note

`E30:29` says "Consistent with the E4 Phase I result (~1.03x from the recurrent kernel alone)." Red line #2 (`PAPER_DRAFT.md:7`) requires the operator 1.809x and the model 1.032653x/1.026383x to be reported together. This is a consistency note, not a new Phase I claim, and the paper pairing is unchanged.

**Recommended edit**: either add "(operator 1.809x; model 1.032653x/1.026383x)" or drop the parenthetical.

### LOW-7 - "v1-v3 block_n=8 or single-run" mischaracterizes v3

`E30:52` says "v1-v3 block_n=8 or single-run numbers are superseded." v3 was `block_n=16` with 3 reps (`reviews/ca_direction_c_20261208.md:440`; `p7_int8_gemv_v3_20261208_161430.json`), not `block_n=8` or single-run; v3 is superseded by v4, but for the v3/v4 result difference, not for `block_n=8`.

**Recommended edit**: "v1-v2 block_n=8/single-run numbers are superseded; v3 is block_n=16 but superseded by v4."

### LOW-8 - Cross-model session checkpoints lack SHA256 in the provenance sidecar

`E30:99` says `e30_provenance.json` supplies "checkpoint SHA256 `295ecd66...`". That is the E4 `original` checkpoint used by the INT8/Direction C artifacts. The cross-model session uses `checkpoints/gdn340m` and `checkpoints/gdn340m_kestrel`; their SHAs are not in the sidecar or the session JSONs. EA verified them independently (GDN-340M `57845cde...`, Kestrel `9A4EF958...`) but records that "None of these is recorded in the artifacts" (`reviews/ea_direction_c_20261208.md:78`).

**Why it matters**: the 1.079x/1.039x session numbers are a cross-model claim; without the two checkpoint SHAs, the claim is path-pinned but not byte-pinned.

**Recommended edit**: add the GDN-340M and Kestrel SHA256 values to `e30_provenance.json` (or scope the existing `ckpt_sha256` field to E4 and add a `cross_model_ckpts` block).

### LOW-9 - `quality_pass=true` in the NLL artifact can be read as the Direction C gate passing

`p7_int8_nll_v4...json:17` has `quality_pass=true`, and `E30:62` says "Quality margin ... PASS." Both refer to the +0.05-nat NLL margin, not the Direction C quality gate. The same artifact records `logit_drift_gate_1e-3=false` (`:1051`), and `E30:70` says "the protocol's guardrail is the binding verdict." The wording is already qualified as "Quality margin", but a JSON-only consumer can quote `quality_pass=true` out of context.

**Recommended edit**: in the E30 text, say "NLL margin check PASS (supporting only; the drift gate is the binding verdict)" and consider a future artifact field such as `direction_c_verdict: "STOPPED (logit drift)"`. No re-run is needed for the exploratory record.

---

## 5. Topic-drift assessment

**The record stays an honest negative.** The binding disposition is stated three times in the evidence doc (`E30:4`, `:66-70`, `:101-105`), in the log (`EXPERIMENT_LOG.md:494`, `:504`), and in the status file (`FINAL_STATUS.md:67`, `:70`). `E30:101` says "Direction C is closed as a pre-registered honest negative at the 1e-3 logit-drift gate"; `E30:105` says "No paper claim, no model-level INT8 speedup, no quality-preserving or cross-model graph claim is made from E30." The NLL is explicitly demoted to supporting evidence (`E30:70`), and the 1.45x is explicitly exploratory and not quality-preserving (`E30:76`, `:88`).

**The positive cross-model results are not a new paper contribution.** They are operator-level (conv width probes, `E30:10-20`) and session-level (adapter FP32, n=6, `E30:22-29`). They do not appear in `submission/paper/main.tex`; the paper's only INT8 mentions are related-work citations (`main.tex:65`). The paper's abstract/intro/T9 do not cite E30. The E28 amendment (`PAPER_DRAFT.md:6`) permits only the P6 runtime system-gate claim and says "No other Phase II system-gate claims are permitted"; E30 makes none.

**Residual drift vectors to watch**:
1. The session 1.079x is the most quotable positive number; keep "adapter, FP32/stepwise prefill, 12 tokens/seed, n=6, preliminary" in the same sentence (LOW-1).
2. The conv 2.91x is a synthetic width probe, not a Kestrel checkpoint measurement; label it as such (LOW-2).
3. The 1.45x is a within-graph BF16 -> INT8 delta on the P6 runtime, not a multiplier on 4.84x; state the rationale (LOW-5).
4. `FINAL_STATUS.md:69` should keep "on the adapter path" so "not implemented" is not read as "infeasible" or as a global graph negative (LOW-3).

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

The LOW-severity items in Section 4 are same-pass copyedits: the session regime caveat in the permitted bullet/status line, the synthetic-probe label for the C=3072 row, the "on the adapter path" qualifier in `FINAL_STATUS`, the "Model-level timing" heading, the P6-runtime rationale for the 1.45x, the lone `~1.03x` Phase I reference, the v3 `block_n` characterization, the cross-model checkpoint SHAs, and the `quality_pass` wording. None changes the stop verdict or the numeric evidence.

*RM sign-off: E30 / Direction C (SEAL) - SIGN (exploratory record only).*
