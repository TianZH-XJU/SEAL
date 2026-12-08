# Group Audit: INT8 NLL, Model-Level Timing, and Graph+INT8 (E30 / Direction C)

**Date**: 2026-12-08
**Auditor**: protocol/quality audit (read-only subagent, group audit wave 2)
**Commit range**: `f031504`..`d4d5ba6` (HEAD `d4d5ba6`, tag `v1.7`)
**Verdict**: **CONDITIONAL** — the numeric core, the NLL alignment, the gate arithmetic and the
STOP verdict are independently verified and supported. Two MEDIUM and five LOW items remain;
all are artifact-self-description / disclosure wording, **none requires a re-run**.

**Bottom line.** The corrected 1024-token NLL is correctly aligned (`prefill -> target[0]`, then
`feed target[i] -> score target[i+1]`, 1024/1024 tokens) and reproduces exactly
(+0.0006756 nats, CI [-0.0029278, +0.0042025]); the +0.05-nat margin is applied as written and
passes, but it is a loose script-level non-inferiority check, not a precision result. The
0.005562 drift is lm_head-only prefill drift (5.56x the 1e-3 gate); the full-model T=1 drift
0.005714 independently fails; the STOP is correctly applied and is robust to how the drift
statistic is instantiated. The 1.45x graph number is a within-graph BF16->INT8 delta on a
uniform-random prompt replayed with a constant token, correctly scoped as exploratory; only
`_152953` is a valid graph run. No composition of 1.45x with P6's 4.838x exists anywhere.

---

## 0. Answers to the audit questions

| # | Question | Answer |
|---|---|---|
| 1 | NLL alignment correct / any off-by-one? | **Correct, no off-by-one.** `p7_int8_nll.py:55-62` scores `target[0]` from the prefill last-position logits; `:65-71` feeds `target[i]` and scores `target[i+1]` for i=0..1022. Scored positions map 1:1 onto `targets[0..1023]`. `tokens_scored=1024` matches `len(per_token_deltas)=1024`. |
| 2 | E4 Llama-2 tokenizer and SHA `8eea70c4...`? | **Yes.** `checkpoints/tokenizer/tokenizer.json` hashes to `8eea70c4866c4f1320ba096fc986ac82038a8374dbe135212ba7628835b4a6f1` (verified on disk), is a `LlamaTokenizer` (Llama-2 chat template, `model_max_length=2048`), pinned by `prepare_datasets.py:55-56` (`hf-internal-testing/llama-tokenizer`), and matches E4's `vocab_size=32000`. |
| 3 | Text source / contamination disclosed? | **Source: yes. Contamination: no.** Artifact records the parquet path, split and "first contiguous chunk" (`nll_v4:21`); E30:58 repeats it. There is no statement on WikiText-2 presence in E4's pretraining corpus, and the checkpoint has no training-corpus provenance in the repo. See LOW-4. |
| 4 | Recompute mean delta and CI? | **Exact.** See Section 2: mean 0.0006756041204880603, CI [-0.002927790677858866, +0.004202484513143645], bit-for-bit from `random.Random(20261208)`, 10k resamples. |
| 5 | +0.05-nat margin? | **Applied as `mean<=0.05 and ci_upper<0.05`; PASS** (`nll_v4:16-17`, `p7_int8_nll.py:119-120`). Point estimate 74.0x below the margin, CI upper 12.0x below. Script-level prospective choice, no dated freeze (disclosed). |
| 6 | How is 0.005562 computed / is it the 1e-3 gate? | **lm_head-only prefill drift.** Prefill at T=128 makes every `Int8Linear` (including `qkv_proj`/MLP) fall back to BF16 (`p7_int8_model.py:60-64`); only `lm_head` sees a `[1,1,1024]` slice and runs INT8 (`third_party/TriadicLinearAttention/model.py:287`). The drift is `||q-bf||/||bf||` over that first logits vector (`p7_int8_nll.py:108-109`). It is measured against the 1e-3 gate of `PHASE_II_PLAN.md:76`; `logit_drift_gate_1e-3=false` (`nll_v4:1051`). |
| 7 | STOP correctly applied, not softened by neutral NLL? | **Yes.** E30:66-70, `EXPERIMENT_LOG.md:504`, `FINAL_STATUS.md:70` all record STOPPED; `quality_pass=true` is explicitly scoped to the NLL margin only (E30:62). The NLL is demoted to supporting evidence. |
| 8 | Why is the model artifact `timing_valid_nll_invalid`? | **NLL is wrong three ways; timing and paired logits are not.** (a) last prompt token re-fed (`:153,156`); (b) CE target is one step ahead (`:174-175`); (c) WikiText is tokenized with the **GDN-340M** tokenizer (`:200`), not E4's Llama-2 one (only 270 of 24,184 shared token strings share an ID). Latency and the INT8-vs-BF16 first-logit comparison are unaffected by all three. |
| 9 | 0.98x and 0.005714 valid to cite? | **0.98x: yes, as one single-run config-specific estimate** (honest range across the two configs is 0.91-0.98x). **0.005714: yes, as a paired full-model T=1 drift**, but the state is not a clean first decode step (last prompt token re-fed), so "first-step" needs a qualifier. Invalid NLL is excluded from every doc (verified: only `reviews/ca_direction_c_20261208.md:310` tabulates it, with a caveat). |
| 10 | Graph run: constant-token repeat / 1.45x meaning? | **Yes / within-graph.** `static = idx.clone()` is the last prompt token and is replayed 5 warmups + 1 replay (capture does not execute); 1.45x = 6.343/4.375 is INT8-graph vs BF16-graph on the *same* P6 runtime, not graph-vs-eager. |
| 11 | Is `_152953` the only valid graph artifact? | **Yes.** `_152829` (398 B) lacks `*_norm`/`*_sha`; `_152921` has `bf16_norm=int8_norm=0.0` and identical SHAs -> the 0.0 rel-L2 is 0/1e-12, vacuous. Only `_152953` has non-zero norms (376.61/384.25) and distinct SHAs. |
| 12 | 5.9% drift correctly disclosed? | **Mostly.** Constant-token repeat is disclosed (E30:76). Two gaps: the prompt is 128 **uniform-random** token ids (`p7_int8_graph.py:74-75`), and the compared logits are from the 6th executed repeat, not "five warmups and the capture" as worded. See MEDIUM-2. |
| 13 | Implicit composition with P6 4.838x? | **None.** E30:93 forbids it; `RESEARCH_STATUS.md:355` and `TRACEABILITY_REPORT.md:179` repeat the ban; `main.tex` has no E30 number. No document multiplies/adds 1.45 and 4.84. |
| 14 | E30 §2.2-2.4 and STOP supported? | **Yes**, clause by clause (Section 4), subject to the wording conditions in Section 6. |

---

## 1. Scope and method

| Item | Path | SHA256 | Bytes |
|---|---|---|---|
| NLL script | `triadic-gdn-inference/scripts/p7_int8_nll.py` | `561044a4...8d310` | 6,053 |
| Model script | `triadic-gdn-inference/scripts/p7_int8_model.py` | `446d4e1b...12e7c` | 10,540 |
| Graph script | `triadic-gdn-inference/scripts/p7_int8_graph.py` | `2f2d12fb...b68b22` | 4,063 |
| NLL v4 | `results/phase_ii/p7_int8/p7_int8_nll_v4_20261208_162910.json` | `195f67be...4cb7` | 28,732 |
| Model | `results/phase_ii/p7_int8/p7_int8_model_20261208_152734.json` | `a6af3eb9...6dd8f` | 677 |
| Graph valid | `results/phase_ii/p7_int8/p7_int8_graph_20261208_152953.json` | `f8c332fb...b86d2` | 666 |
| Graph invalid | `..._152829.json` | `06cc0b6a...fd9ad` | 398 |
| Graph invalid | `..._152921.json` | `24f60557...bd384` | 620 |
| NLL 64 invalid | `p7_int8_nll64_20261208_153031.json` | `f895a032...e8e98` | 672 |

All script hashes match `results/manifests/e30_provenance.json:11-13`; all artifact hashes and
byte counts match `e30_run_manifest.json` (I re-hashed **22/22 entries: 0 mismatches**).
Kernel `src/kernels/int8_gemv.py` is unchanged in the range (covered by the sibling GEMV
audit, `reviews/group_audit_int8_gemv_20261208.md`). The range also touches
`src/models/triadic_gdn_decode.py` (+13/-4, runtime `_head_dim()`); for E4 it still returns 128,
so these numbers are unaffected (INFO-3).

What I ran (nothing wrote into tracked files):

1. `conda run -n exp python -m py_compile` on all three scripts -> **exit 0**.
2. Full reproduction of the stored statistics from `per_token_deltas` (Python 3.12.16, torch
   2.14.1+cu130) — Section 2.
3. Arithmetic re-derivation of every ratio in the three artifacts.
4. Tokenizer SHA + vocab overlap, checkpoint SHA, WikiText chunk decode (CPU only).
5. `py_compile` bytecode landed in the gitignored `scripts/__pycache__/`.

No GPU benchmark was run.

---

## 2. Independent numeric reproduction

| Quantity | Artifact | Recorded | Recomputed |
|---|---|---|---|
| Tokens scored | `nll_v4:8` | 1024 | `len(per_token_deltas)=1024` |
| Mean delta (nats) | `nll_v4:11` | 0.0006756041204880603 | `0.6918186194/1024 = 0.0006756041204880603` |
| 95% CI | `nll_v4:12-15` | [-0.002927790677858866, +0.004202484513143645] | identical (seed 20261208, 10k, idx 250/9750) |
| `quality_pass` | `nll_v4:17` | true | true (`0.000676<=0.05 and 0.004202<0.05`) |
| Prefill drift | `nll_v4:18` | 0.005562360543792075 | 5.562x the 1e-3 gate -> false (`:1051`) |
| Tokenizer SHA | `nll_v4:20` | `8eea70c4...` | on-disk file identical |
| Model speedup (wall/GPU) | `model:20-21` | 0.9813382 / 0.9813057 | 33.3813/34.0161 and 33.3432/33.9784 |
| Model `nll_delta` | `model:22` | -0.0068656653 | 7.8344796-7.8413453 |
| 64-token speedup | `nll64:20-21` | 0.9106021 / 0.9105667 | 31.0386/34.0858 |
| Graph speedup | `graph:8-10` | 1.4499064 | 6.3426561/4.3745279 |
| Graph drift | `graph:11` | 0.0591535 | 5.92% (vs E30's 5.9%) |

Distribution: 511 negative / 513 positive / 0 zero deltas; sd 0.057403, SE 0.001794,
t = 0.377 from zero (p ~ 0.71). Robustness: normal-approx CI [-0.002840, +0.004192];
numpy-style percentile [-0.002928, +0.004199]. The stored CI is **not method-sensitive** at
n=1024 (unlike the n=6 paired CI), so the "neutral" reading is solid.

v3 vs v4: `p7_int8_nll_v3_...json` and v4 are identical in every numeric field (all 1024
deltas, mean, CI, drift); they differ only in `schema` and added metadata. File-name timestamp
to file-mtime spans 97-100 s for v2, v3 and v4 alike, consistent with a genuine deterministic
re-execution rather than a hand copy. The correction from the invalid 64-token run happened at
v2, not v4 (INFO-1).

---

## 3. Findings

### MEDIUM-1 — The `timing_valid_nll_invalid` artifact is not self-describing; its NLL fields are unusable but look valid

**Evidence**

* `p7_int8_model_20261208_152734.json:13,18,22` — `bf16.nll=7.8413`, `int8.nll=7.8345`,
  `nll_delta=-0.0068657`. Taken at face value this reads as "INT8 is 0.0069 nats *better*".
* Three independent defects produce it:
  1. **Duplicate token**: prefill consumes `prompt_ids` (`:153`), then `idx = prompt_ids[:, -1:]`
     (`:156`) feeds the last prompt token a second time.
  2. **Off-by-one target**: at loop step `i` the input predicts `decode_ids[i]`, but the CE target
     is `decode_ids[i+1]` (`:174-175`). Every target is one step ahead.
  3. **Wrong tokenizer**: WikiText is encoded with `checkpoints/gdn340m/tokenizer.json`
     (`:200`, docstring `:6`), but E4 is the Llama-2-tokenizer model (`run_quality_eval.py:32-34`).
     I measured the two 32k BPE vocabularies: 24,184 shared token strings, only **270** with the
     same ID.
* The artifact also records `decode_tokens: 16` (`:7`) while `decode_ids` has `n_decode+1 = 17`
  entries (`:219`), so the loop runs **17 timed steps / 16 CE terms**; `n_eval` and the timed-step
  count are not recorded. (For `nll64`: 65 timed steps / 64 CE terms, not 63 as stated in
  `reviews/ca_direction_c_20261208.md:311`.)
* Invalidity lives only outside the JSON: `e30_run_manifest.json:61-64`
  (`timing_valid_nll_invalid`) and `:66-70` (`invalid_off_by_one`). No doc cites the NLL
  (verified; only CA's table quotes it with a caveat).

**Impact**: a programmatic consumer of `results/` (the stated unit of citation) can lift
`nll_delta` and publish a false quality result. Mitigated by the manifest and E30:74, but not
by the artifact itself.

**Condition**: add `status`/`nll_invalid_reason` (or a sidecar) to the model and nll64 JSONs and
rename the fields to make them unambiguously uncitable; record `n_eval` and `timed_steps`.

### MEDIUM-2 — E30 §2.4 does not disclose that the graph prompt is uniform-random, and the compared logits are post-6-repeat

**Evidence**

* `p7_int8_graph.py:73-76` — the 128-token prompt is `torch.randint(0, 32000, (1,128))`; there is
  no natural-text prompt in this experiment.
* `:41-42` five warmups, `:44-46` capture, `:48` one replay, `:50` clone. Capture does not
  execute, so the compared logits come from the **sixth executed repeat**, not "five warmups and
  the capture".
* `:94` names the field `first_logits_rel_l2`; it is a post-6-repeat value.
* E30:75-76 discloses the constant-token repeat but not the random prompt and not the missing
  replay in the step accounting.

**Impact**: 5.9% is a random-token, repeated-token drift; it cannot be read as natural-text or
autoregressive drift. No E30 claim depends on it (the STOP uses 0.005562/0.005714), but the
number is the only correctness-adjacent graph figure and the JSON field name invites misuse.

**Condition**: add "uniform-random prompt, six executed repeats" to §2.4 and either rename the
JSON field or add `n_state_steps: 6`.

### LOW-1 — `quality_pass: true` sits next to a failed gate and is ambiguous

`nll_v4:16-18` puts `quality_pass=true` adjacent to `first_call_logit_rel_l2=0.00556`;
`logit_drift_gate_1e-3=false` only appears at `:1051`. E30:62 disambiguates it correctly, but
the field name does not. Rename to `nll_margin_pass` and add `direction_c_stop: true`.

### LOW-2 — "full-model first-step drift" overstates the state

E30:64 calls 0.005714 the "full-model first-step drift". It is a full-model T=1 comparison
(all 97 linears INT8), but it is taken after the duplicated last-prompt token
(`p7_int8_model.py:153,156,171-172`). Cite it as "single T=1 step after a re-fed last prompt
token (paired INT8 vs BF16)". The stop is unaffected (it still exceeds 1e-3 by 5.7x).

### LOW-3 — Eager 0.98x vs 0.91x: the exclusion rationale applies to NLL, not timing

* Cited run: `model:20-21` 0.98134x (32/16 prompt/decode).
* Excluded run: `nll64:20-21` 0.91060x (64/64). Neither is the script default (64/32,
  `p7_int8_model.py:191-192`), so the two are equally "non-default" configurations.
* The manifest marks the second `invalid_off_by_one`; that invalidates its NLL, not its latency.
* Measurement hygiene: one run per arm, sequential build+run, no interleaving; the BF16 GPU
  median itself moves 30.996 -> 33.343 ms (**7.6%**) between the two configs, the same order as
  the INT8 penalty. The 0.98x is therefore not distinguishable from drift, and "launch-gap
  dominated" (E30:74) is an inference supported by the graph result, not an isolated measurement.

"Neutral-to-slower" is the defensible claim; the honest number is **0.91-0.98x across two
configs, one run each**. Recommend one clause in §2.4.

### LOW-4 — Text scope: no contamination statement, and the absolute NLL is not comparable to the repo's other WikiText-2 number

* Source and sample are disclosed (`nll_v4:21`, E30:58). I confirmed the chunk is the first 1152
  tokens of the joined test split (BOS + article header + opening prose) and that the
  prompt/target boundary is mid-sentence ("...as 'Craig' in the episode" -> "Teddy's Story..."),
  so the continuation is genuine. It is a **non-random first chunk**, not a sampled document set.
* Not disclosed: whether WikiText-2 is in E4's pretraining data (unknown; no training-corpus
  provenance for `checkpoints/original`).
* Comparability: the same checkpoint (`295ecd66...`) has WikiText-2 NLL **10.786** in
  `results/quality/quality_full.json:24-25` and **7.3375** here — a 3.45-nat gap explained by
  split (validation vs test), context (32-token lines vs a 1152-token chunk) and scoring path
  (`run_quality_eval.py:102-106` vs `p7_int8_nll.py:55-71`). The paper draft uses the 10.79 to
  declare E4 "at floor" (`PAPER_DRAFT.md:103`). E30 §2.2 should add one sentence stating that
  7.3375 is a long-context single-chunk number and does not revisit or reinstate the floor
  status. This does not affect the paired delta or the stop.

### LOW-5 — The +0.05 margin is script-level self-attestation

`nll_v4:24` and `p7_int8_nll.py:10,119-120` disclose "no separate dated freeze";
`PHASE_II_PLAN.md:76` names an "NLL floor gate" but never freezes +0.05. The artifact itself
proves the margin was in the running code at 16:00:09 (it records `quality_margin_nats=0.05`),
before the v4 run, which is better than a pure claim; what is missing is an external dated
freeze. Also note the test has little power to speak to the margin (mean 74x, CI upper 12x below
it), so "PASS" = "loose non-inferiority", exactly as E30:62 scopes it.

### INFO findings

* **INFO-1** — v3 and v4 are bit-identical numerically; v4 is a metadata re-run. E30:56's list of
  what "v4 carries" also applies to v3. Not material.
* **INFO-2** — `p7_int8_graph.py` omits the post-capture `prefill()` that
  `p6_end_to_end_system.py:186` performs; this is the mechanical cause of the post-repeat
  comparison (MEDIUM-2). It is the one place the graph script diverges from the audited P6
  capture protocol.
* **INFO-3** — `src/models/triadic_gdn_decode.py` in this range replaces hard-coded 128 with
  `_head_dim()` (default 128, set by `install()`). E4 stays at 128, so the three audited results
  are computed on unchanged geometry; the change is what enables D=256 cross-model paths.
* **INFO-4** — none of the three JSONs carries `exit_code` although `results/AGENTS.md` requires
  it; E30:99 discloses the blanket pre-P6 exemption. Cosmetic: `p7_int8_nll.py` acquired a UTF-8
  BOM at HEAD and has an unused `math` import; `p7_int8_graph.py` has an unused `time` import.

---

## 4. Clause-by-clause support for E30 §2.2-2.4

| Clause | Status | Note |
|---|---|---|
| §2.2 tokenizer path + SHA `8eea70c4...` (:58) | **Supported** | SHA verified on disk |
| §2.2 alignment + 1024 tokens (:59) | **Supported** | Correct next-token convention; no off-by-one |
| §2.2 BF16 7.3375 / INT8 7.3382 (:60) | **Supported** | Means differ by exactly the stored delta |
| §2.2 +0.00068, CI [-0.00293,+0.00420] (:61) | **Supported** | Bit-exact reproduction |
| §2.2 margin PASS, scoped to NLL only (:62) | **Supported** | Script-level prospectivity disclosed |
| §2.2 token-level single-chunk CI caveat (:63) | **Supported** | Correct; delta is 0.38 SE from zero |
| §2.2 0.00556 lm_head-only FAIL + 0.0057 second failure (:64) | **Supported with wording condition** | LOW-2 ("first-step") |
| §2.3 quote of `PHASE_II_PLAN.md:76` (:68) | **Supported** | Verbatim |
| §2.3 0.56% vs 0.1% -> STOP (:70) | **Supported** | 5.56x the gate; NLL not used to soften |
| §2.4 eager 0.98x (:74) | **Supported with scope** | LOW-3 range/exclusion rationale |
| §2.4 graph 6.343/4.375/1.45x, top-1, 5.9% (:75) | **Supported** | Arithmetic exact; post-state comparison |
| §2.4 constant-token caveat (:76) | **Partially supported** | Missing random prompt + executed-step count (MEDIUM-2) |
| §2.4 only `_152953` valid (:78) | **Supported** | `_152829` missing fields; `_152921` zero-logits |
| §2.4 no composition / no model-level claim (:76,:88,:93) | **Supported** | No composition anywhere (verified) |

---

## 5. Is the STOP verdict supported?

**Yes, and it is robust to the one ambiguity in the protocol.** `PHASE_II_PLAN.md:76` does not
define the drift statistic (which step, which layers). The record measures the *mildest*
reasonable instantiation and it still fails:

1. Prefill, lm_head-only: **0.005562 = 5.56x the gate**. Because the T=128 body falls back to
   BF16, this omits the body's quantization error and is therefore a conservative proxy for the
   full-model drift at that state.
2. Full model at T=1: **0.005714 = 5.71x the gate**, independently.
3. Graph, multi-step: **5.9%**, far outside.

Any stricter instantiation (`max` over positions/steps, per `PHASE_II_PLAN.md:54`) can only be
larger. The neutral NLL (+0.00068) is correctly *not* allowed to override the guardrail; the
`quality_pass` flag is explicitly scoped to the NLL margin (E30:62) and the artifact keeps
`logit_drift_gate_1e-3=false` (`nll_v4:1051`). The stop is also consistent with
`PAPER_DRAFT.md` claims: `main.tex` contains no E30/INT8 number, so the stop costs nothing and
inflates nothing.

Residual observation (not a defect): the plan's three criteria are NLL-floor gate, drift, and
greedy mismatch. The record evidences the NLL margin (pass) and the drift (fail); it does not
run an autoregressive greedy match (the graph top-1 agreement is at a drifted state). Because
the criteria are disjunctive and the drift fails, the verdict is unaffected.

---

## 6. Conditions for unconditional PASS

All are documentation-only; no re-run and no numeric change is required.

1. **C1 (MEDIUM-1)** — Mark the model/nll64 artifacts' NLL fields uncitable *inside* the JSON
   (status + reason: duplicate prompt token, one-step target shift, GDN-340M tokenizer) and record
   `n_eval`/`timed_steps`.
2. **C2 (MEDIUM-2)** — Add "uniform-random 128-token prompt, six executed repeats" to E30 §2.4;
   rename `first_logits_rel_l2` or add `n_state_steps`.
3. **C3 (LOW-2)** — Replace "first-step" for 0.005714 with "single T=1 step after a re-fed last
   prompt token".
4. **C4 (LOW-3/4)** — State the eager range (0.91-0.98x, one run per config) and one sentence
   scoping the 7.3375 NLL against the 10.79 floor number.

With C1-C4, this audit would sign **PASS** for the exploratory, stopped-direction E30 record.
This audit does **not** authorize any paper-level E30 claim, any model-level or
quality-preserving INT8 claim, any cross-model graph claim, or any composition of the
exploratory 1.45x with P6's 4.838x.

---

## 7. Integrity statement

Read-only audit. No source, result, manifest, or existing document was modified. Only this
report was written. `py_compile` output went to the gitignored `scripts/__pycache__/`. At audit
time the only untracked files were sibling group-audit reports (this one plus the GEMV,
cross-model-conv and session-stats reports); HEAD is `d4d5ba6` (tag `v1.7`) and
`e30_run_manifest.json` verifies 22/22 hashes.

---

## 8. Post-remediation recheck (assessed revision `945d487`)

**Scope.** Recheck of the fixes landed for this report's MEDIUM-1/2 and LOW-1..5. Assessed
revision: **`945d487`** as requested (`git show 945d487:<path>` for every citation below). The
repository moved during the recheck; see 8.1. No GPU run. `py_compile` on the three scripts at
`945d487`: **exit 0**.

### 8.1 Revision pin and moving HEAD

- At the start of the recheck the tree was clean at `945d487`. During the recheck a concurrent
  remediation advanced HEAD through `873f6eb` -> `469d1f0` -> ... -> `232158d`, and the worktree
  now carries uncommitted manifest/review edits by that process. I therefore read the assessed
  content from the `945d487` blobs, not from the moving worktree. Post-`945d487` fixes are
  marked explicitly and are **not** part of the verdict.
- `git diff --name-only d4d5ba6 945d487 -- results/phase_ii/` = exactly one new file
  (`p6x_paired_analysis_v3_20261208_212057.json`). **Every frozen INT8 artifact is
  byte-identical to the pre-remediation revision**: NLL v4 `195f67be...` (28,732 B), model
  `a6af3eb9...` (677 B), graph `f8c332fb...` (666 B). The remediation is additive, as claimed.
- `e30_run_manifest.json` at `945d487`: 24 entries (was 22). 23 entries verify against the
  worktree bytes; the one `scripts/` entry matches the canonical LF blob at `945d487`
  (`analyze_cross_model_session.py` = `baef2518...`/4,710 B) under the provenance's documented
  hash representation -> **24/24 consistent**.
- `e30_artifact_status_20261208.json`: 22 entries (24 manifest entries minus the analysis
  script and the sidecar itself). **21 of 22 hashes match the worktree**; the
  `e30_provenance.json` entry is stale (R-3).
- The sidecar is hash-certified by the provenance (`annotation_sidecar.sha256 =
  98d4152f...`/14,207 B, matches), and `git_head_at_generation` `5342990` exists and is the v4
  artifact-generation commit. `scripts_blob` at `945d487` verifies 7/7 against `git cat-file`.

### 8.2 What the fixes actually say (verified)

| Fix | Evidence at `945d487` | Verified |
|---|---|---|
| Model NLL invalidity annotated | `e30_artifact_status_20261208.json:151-152` (`nll_valid:false`; "duplicate re-fed prompt token; one-step target shift; GDN-340M tokenizer used for E4"), `:153-154` (`n_eval:16`, `timed_steps:17`), `:161-163` (`not_cited_for:["NLL delta"]`) | Yes; matches the v1 loop (17 steps, 16 CE terms) |
| nll64 annotated | sidecar `:173-176` (`nll_valid:false`, `n_eval:64`, `timed_steps:65`), `:180-183` (`not_cited_for` includes "eager timing 0.91x") | Yes; matches the 65-step/64-CE loop |
| Graph protocol annotated | sidecar `:137-141` (`valid:true`, `n_state_steps:6`, `prompt_kind:"uniform-random 128 token ids"`, sixth-repeat comparison, `claim_scope`) | Yes |
| Invalid graph reasons | sidecar `:105-110`, `:121-126` (`valid:false`, same `n_state_steps`/`prompt_kind`, `invalid_reason`) | Yes; `_152953` is the only `valid:true` |
| NLL v4 status | sidecar `:262-266` (`nll_valid:true`, `tokens_scored:1024`, `nll_margin_pass:true`, `direction_c_stop:true`, gate false) | Yes; matches the frozen artifact |
| E30 §2.2 scope | `E30_DIRECTION_C_EVIDENCE.md:69` (test-split 1152-token chunk; contamination unknown; 10.786 validation/32-token not comparable; does not revisit floor) | Yes; matches `quality_full.json:24-25` and `run_quality_eval.py:151-158` |
| E30 §2.2 drift wording | `:70` ("full-model single T=1 step after a re-fed last prompt token gives 0.005714") | Yes |
| E30 §2.3 greedy note | `:76` ("autoregressive greedy-match check was not separately run; the criteria are disjunctive and the drift already fails") | Yes |
| E30 §2.4 eager/graph | `:80` (0.91x second run disclosed, one run, 7.6% baseline drift, 0.91x "not used"); `:82` (uniform-random prompt, sixth executed repeat, capture does not execute, `n_state_steps=6`/`prompt_kind` in the sidecar) | Yes |
| Model v2 alignment/tokenizer | `p7_int8_model.py:148-182` (prefill scores `decode_ids[0]`; loop feeds `decode_ids[i]`, scores `[i+1]`; no re-feed), `:196-218` (E4 `checkpoints/tokenizer` + SHA), `:240-246` (`n_eval`/`timed_steps`/`nll_valid`) | Yes (alignment correct; see R-1 for the drift field) |
| Graph v2 fail-closed | `p7_int8_graph.py:91-94` (`prompt_kind`/`n_state_steps`/`comparison`/`claim_scope`), `:98` (`compared_logits_rel_l2`), `:104-107` (zero-norm/NaN/negative-timing -> `exit_code:1` + reason), `:111` returns it | Yes |
| NLL v2 fields | `p7_int8_nll.py:119` (`nll_margin_pass`), `:121` (`quality_pass_meaning`), `:122` (`direction_c_stop`), `:123` (`exit_code`) | Yes (see R-2 for the computation) |
| Only `_152953` valid / no P6 composition | Manifest graph statuses `invalid`/`invalid`/`exploratory_valid`; sidecar `:105,121,137`; E30 forbidden list `:100` unchanged; no paper change (`git diff --name-only d4d5ba6 945d487 -- submission/paper paper` = empty) | Yes |

Note on `exit_code`: all 22 sidecar entries carry `exit_code: 0`, but as an explicit
attestation ("historical run wrapper returned 0; validity is recorded by status above, not by
exit status"). The frozen JSONs still lack the field; this is the best possible without a
re-run and is disclosed.

### 8.3 Closure of the original findings

| Original finding | Status at `945d487` | Evidence |
|---|---|---|
| **MEDIUM-1** artifact not self-describing / uncitable NLL | **CLOSED** | sidecar `:151-154` + `:161-163` (model) and `:173-183` (nll64): `nll_valid:false`, all three reasons, exact `n_eval`/`timed_steps`, explicit `not_cited_for`; 22/22 `exit_code`. The frozen JSON is left untouched by design and the manifest status + sidecar carry the invalidity. |
| **MEDIUM-2** graph random prompt / post-6-repeat | **CLOSED** | E30:82 + sidecar `:137-141`; future schema records `prompt_kind`, `n_state_steps`, `comparison`, `claim_scope` (`p7_int8_graph.py:91-94`) and adds `compared_logits_rel_l2` (`:98`). The frozen `first_logits_rel_l2` name survives but is explicitly decoded in E30:82. |
| **LOW-1** `quality_pass` ambiguity | **CLOSED** | `p7_int8_nll.py:119-123`; sidecar `:264-266`; E30:68 names `nll_margin_pass`/`direction_c_stop`. |
| **LOW-2** "first-step" wording | **CLOSED** | E30:70 now says "single T=1 step after a re-fed last prompt token". |
| **LOW-3** eager 0.91/0.98 | **CLOSED** | E30:80 discloses the second 64/64 run (0.91x), one run per config, 7.6% baseline drift, and that 0.91x is not used. The CA constraint (do not cite 0.91x) is honored. |
| **LOW-4** text scope / contamination / 10.786 | **CLOSED** | E30:69 states test split, first 1152 tokens, contamination unknown, and non-comparability with the 10.786 validation/32-token floor number. |
| **LOW-5** +0.05 margin provenance | **CLOSED (as disclosed)** | E30:68 still says "prospectively specified in the script, no separate dated freeze"; sidecar `:264` records `nll_margin_pass:true`. No dated freeze exists, as accepted originally. |

### 8.4 Residuals (none affects the frozen record or the STOP)

**R-1 (LOW) — the future model schema no longer measures a first decode step, but still labels
the number `first_step_logits_rel_l2`.**
`p7_int8_model.py:153-156` takes `first_logits` from the **prefill** (`out_pre = gpt(prompt_ids)`);
the decode loop `:162-176` never captures a step logit. During prefill the body is BF16 in both
arms, so the v2 drift is **lm_head-only** (~0.00556), not the full-model 0.005714 that E30:70
cites. The stop direction is unchanged (both exceed 1e-3), but a v2 artifact would mislabel the
quantity. Fix: capture the logits of the first decode step, or rename to
`prefill_logits_rel_l2`. Present at the current HEAD too (field now at `:248`).

**R-2 (MEDIUM, future-schema) — the NLL gate still fails open on zero/degenerate logits.**
`p7_int8_nll.py:108` computes `drift = ||d|| / max(||bf||, 1e-12)`; if both arms emit zeros,
`drift = 0`. Then `:122` writes `direction_c_stop: false`, `:130` writes
`logit_drift_gate_1e-3: true`, and `:123` exits 0 — a false pass on the only binding guardrail,
with `nll_margin_pass` also true (CE of uniform logits is 10.37 in both arms). There is no
norm/finite check on `bf_logits` anywhere in the file. The graph v2 script now guards exactly
this failure mode (`p7_int8_graph.py:104`), so the omission is an inconsistency in the
remediation's own fail-closed policy. The frozen v4 is unaffected (its BF16 NLL 7.3375 and 1024
non-degenerate per-token deltas rule out a zero-logits run). Fix: require
`norm(bf_logits) > 0` and `isfinite` on both logits before computing the gate; otherwise write
`exit_code:1` + `invalid_reason`.

**R-3 (LOW at `945d487`; already fixed after) — stale provenance hash in the new sidecar.**
Sidecar `:204-211` records `e30_provenance.json` as `437718cc...`/1,746 B (v5), while at
`945d487` the provenance is v6 (blob `7a088f60...`/3,632 B; the manifest records the worktree
`ec006926...`/3,698 B). At current HEAD it is 5,484 B/`58c28461...`. Two sibling manifests thus
carry different hashes for the same path. Fixed after `945d487` (sidecar refreshed with
`status: current_at_generation` and an explicit note); at the assessed revision it remains.

**R-4 (INFO; already fixed after) — "19 E30 run JSONs" count.**
E30:106 says "The 19 E30 run JSONs lack per-artifact `exit_code`". At `945d487` the manifest
lists 21 `phase_ii` JSONs, 20 of which lack it (only the P6 regression control carries
`exit_code:0`); 19 matches the pre-remediation set before `paired_analysis_v3` was added.
Reworded at `873f6eb` ("The E30 run JSONs ...").

**R-5 (INFO) — "lower bound" wording.**
E30:70 calls the lm_head-only drift a "lower bound". Body quantization error could in principle
cancel, so "conservative proxy (omits the body's quantization error)" is exact; the STOP does
not depend on the bound (the full-model 0.005714 is a separate measurement).

**R-6 (INFO) — sidecar wording.**
Sidecar `:177` sets `timing_valid:false` for the 64/64 run, which is stronger than the actual
policy ("timing not cited"; the latency path is the same as the cited run). `not_cited_for`
already expresses the intent. Sidecar `:159` uses the shorthand "first-step logits 0.005714"
against E30:70's qualified wording.

**R-7 (INFO) — NLL schema string not bumped.**
`p7_int8_nll.py:110` still writes `"schema": "p7_int8_nll_v4"` despite the new fields, so a v4
artifact may or may not carry `nll_margin_pass`/`direction_c_stop`. The model and graph scripts
bumped to v2. Bump the NLL schema (or add `schema_revision`).

### 8.5 E30 §2.2-2.4 and the STOP after remediation

Still supported, with no numeric drift: sidecar `:262-266` records `nll_valid:true`,
`tokens_scored:1024`, `nll_margin_pass:true`, `direction_c_stop:true`,
`logit_drift_gate_1e-3:false`; E30:70/76 keep 0.005562/0.005714 as the two failures and the
graph 5.9% as a third; E30:100 still forbids composing 1.45x with P6's 4.84x, and no paper file
changed. The new scope paragraph (E30:69) is directionally correct: it prevents the 7.3375
long-context number from being read as revisiting the E4 floor status, which is exactly what the
original LOW-4 asked for.

### 8.6 Verdict

All six requested items (**MEDIUM-1, MEDIUM-2, LOW-1, LOW-2, LOW-3, LOW-4, LOW-5**) are
**CLOSED at `945d487`** with the evidence above; nothing was left silently deferred. The frozen
evidence and the STOP verdict are unchanged and correct.

The remediation is nevertheless **CONDITIONAL**, not unconditional, because its own new code
still contains the fail-open gate described in **R-2** (the NLL script can emit a false
"drift gate pass / stop false" on zero logits — the exact failure class the graph v2 script now
guards against) and the mislabeled drift in **R-1**. Both are future-schema-only and affect no
cited number. R-3/R-4 were already fixed after `945d487`; R-5/R-6/R-7 are wording nits.

Conditions for PASS: (1) add the zero/finite assertion to `p7_int8_nll.py` (R-2); (2) either
capture a true first T=1 step in `p7_int8_model.py` or rename the field (R-1). If the team
explicitly defers both to the next schema revision and does not run the scripts for this
submission, the record-level remediation is **PASS**.

*Integrity: read-only recheck; the only file written is this append. Citations are to the
`945d487` blobs; the concurrently moving worktree (`232158d` at the time of writing) was not
used as evidence for the assessed revision.*

**Remediation verdict: CONDITIONAL**

---

## 9. Closure at freeze HEAD `ea51e00`

Verified at `ea51e00` (HEAD now `7453500`, one doc-only commit later; scripts and manifests
identical):

- **R-2 / R-7 CLOSED** — `p7_int8_nll.py:108-112` computes `bf_norm`/`q_norm` and `isfinite`, sets
  `drift=inf` when invalid; `:127-129` makes `direction_c_stop=true`, `logit_drift_gate=false`
  and `exit_code=1` on invalid logits; `:114-115,131-133` bump the schema to `p7_int8_nll_v5`
  and record `logits_valid`/`invalid_reason`/norms.
- **R-1 CLOSED** — `p7_int8_model.py:157,171-172,185` capture `first_decode_logits` at the first
  T=1 step (after feeding `decode[0]`); `:236-239,243-256` emit `prefill_logits_rel_l2`
  (lm_head-only) and `first_decode_logits_rel_l2` (full-model) with `comparison_scope`, schema
  `p7_int8_model_v3`, 16 CE/16 timed steps.
- **No numeric or cited-artifact change** — the frozen NLL v4 / model / graph blobs still hash to
  `195f67be...` / `a6af3eb9...` / `f8c332fb...` (worktree representation); manifest 24/24,
  sidecar 22/22 (provenance entry is an explicit `metadata_snapshot`), `scripts_blob` 7/7,
  `py_compile` exit 0.
- Only non-blocking wording remains: E30:70 "lower bound" (R-5) and the nll64
  `timing_valid:false`/`first-step` shorthand in the sidecar (R-6); neither affects a number.

**Final remediation verdict: PASS.**
