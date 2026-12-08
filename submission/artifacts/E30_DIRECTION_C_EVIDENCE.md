# E30 Evidence: Cross-Model Checks and Direction C (INT8 Weight-Only)

**Date**: 2026-12-08  
**Status**: exploratory; CA/EA/DA/RM/NP all SIGN; five-agent group audit remediation PASS (conv, session, GEMV, NLL/graph, process); Direction C **STOPPED** at the pre-registered logit-drift gate.

---

## 1. Cross-model checks

### 1.1 Fused short-conv kernel across widths

Artifact: `triadic-gdn-inference/results/phase_ii/p4_fused_conv/p4_cross_model_conv_*.json`

| Probe (all synthetic; no checkpoint) | C | head_dim | conv rel-L2 | torch ms | fused ms | speedup |
|---|---|---|---|---|---|---|
| E4 geometry | 3136 | 128 | 0.0 | 0.1669 | 0.0532 | **3.13x** |
| GDN-340M/Kestrel width | 3072 | 256 | 0.0 | 0.1432 | 0.0492 | **2.91x** |
| wide probe | 6144 | 512 | 0.0 | 0.1454 | 0.0500 | **2.91x** |

All three cases use `torch.randn` bf16 tensors with no checkpoint instantiated. `exact` means rel-L2 0 against the script's own `torch_chain` reference, not an independent numerical oracle. Timing is 30 warmups + 100 event-timed iterations, upper median, one run per width, reference arm always benched first; two significant digits only.

Note: the 1.3B checkpoint has `use_short_conv=false`, q/k/v projections `[1024, 2048]` with `head_dim=256`, so its qkv width is **C=3072**; the adapter also installs a synthetic T8 identity conv (`[0,0,0,1]`), so this is a width match, not a 1.3B trained-conv measurement. The runtime `_head_dim()` port derives D per layer from `qkv_sizes[0] // n_head`; the arena drivers still allocate K=V=128 and the FLA chunk prefill is SMEM-limited at D=256, so this does **not** enable a 340M model-level runtime. The model-level fused-conv evidence (P4/P5/P6/E30 regression) uses the arena path; the dict-state fused branch has no separate artifact (same kernel call, different buffer source).

### 1.2 Session-level decode (adapter, D=256, E=1; n=6 paired)

| Checkpoint | two_pass geomean ms | fused geomean ms | paired geomean | 95% CI | regressions |
|---|---|---|---|---|---|
| GDN-340M | 30.10 ms | 27.88 ms | **1.079x** | [1.028, 1.130] | 1/6 |
| Kestrel | 28.22 ms | 27.17 ms | **1.039x** | [0.990, 1.077] | 1/6 |

12 tokens/seed, 128-token prefill excluded, n=6. The paired geomean/CI is the inferential statistic; per-mode ms are geometric means and reproduce the paired ratios using unrounded values. The raw JSON's `median_ms_geomean_proxy` is the upper median (not the geomean), and its `speedup_fused_over_two_pass` is the **unpaired** ratio (1.1269/1.0505), which is not cited.

Protocol caveats: **no warmup** and a fixed `two_pass -> fused -> reference` order. First-seed-of-block medians are 11-22% high; leave-one-out geomeans span 1.0625-1.0993 (340M). A t-interval on the same six log ratios gives 340M lower bound **1.0063** (minimum gain 0.6%, not 2.8%), so the 340M result is **borderline**; a two-checkpoint multiplicity correction (340M t p≈0.038; Bonferroni x2≈0.076) makes it non-significant. Kestrel is non-significant under both intervals. The adapter runs FP32 weights/activations with a stepwise prefill fallback at D=256; decode kernels cast q/k/v to bf16 at the boundary. `prefill_impl` was not recorded in the raw JSON (annotation sidecar records the protocol). Paired analysis artifact: `results/phase_ii/p6_cross_model/p6x_paired_analysis_v3_*.json` (script `analyze_cross_model_session.py`, bootstrap seed 20261208, 10k resamples, t-CI emitted, input SHA256s). Consistent with the E4 Phase I model result (1.032653x/1.026383x, reported together with the 1.809x operator number).

### 1.3 Graph capture on the adapter path: not implemented

The capture fails because the adapter builds the per-step token tensor with an unpinned CPU→CUDA copy (`gdn340m_adapter.py:772`). This is **fixable with a static input buffer**; it is not evidence that graph replay is impossible on D=256. Separately, the adapter's state rebinding (`st.update`, `hist.clone()`) would require an arena port for correct replay. The full four-arm cross-model runtime was **not implemented**, not shown infeasible.

---

## 2. Direction C: INT8 weight-only GEMV

### 2.1 Kernel microbench (E4 shapes, 3 repetitions, model block_n=16)

Artifact: `results/phase_ii/p7_int8/p7_int8_gemv_v4_*.json`

| Layer | Shape | output rel-L2 | top-1 | speedup median | range (3 in-process reps) |
|---|---|---|---|---|---|
| lm_head | 32000x1024 | 0.0083 | agree | **1.75x** | [1.71, 1.88] |
| mlp_gate_up | 5632x1024 | 0.0083 | agree | 1.17x | [1.14, 1.18] |
| mlp_down | 1024x2816 | 0.0091 | agree | 1.22x | [1.20, 1.62] |
| qkv | 3136x1024 | 0.0082 | agree | 0.93x | [0.93, 0.93] |
| o_proj | 1024x1024 | 0.0084 | agree | 0.80x | [0.67, 0.88] |
| gate (below model threshold) | 168x1024 | 0.0083 | agree | 0.75x | [0.71, 0.76] |

Per-output-channel symmetric INT8; FP32 accumulation; on-the-fly dequant. **lm_head is the largest gain and the only shape that reproduces at ~1.75x across v3 and v4 (all reps >1.70x); the other medians are 0.745-1.216x and run-sensitive** (observed run range 0.667-1.615x). v1/v2 (block_n=8, single-run) and v3 (block_n=16, 3 reps) are superseded by v4; only v4 is cited.

Timing protocol: 3 in-process repetitions, each the median of 20 warmups + 100 event-timed iterations, 32 ns CUDA-event resolution; call-level timing includes launch. Small shapes (qkv/o_proj/gate) are launch-floor-bound (~45-50 us fixed call overhead), not bandwidth ratios; qkv reps 0/1 are byte-identical due to timer quantization. Weights are synthetic N(0,1): real-checkpoint lm_head rel-L2 is ~0.0119 (+48% vs ~0.0081 synthetic). The six shapes all have K a multiple of 256, so the K-tail is not exercised by this artifact (out-of-band tests pass). `all_finite` is a NaN-only check; the future schema uses `no_nan_outputs`/`quality_ok`, and the wrapper now asserts shape/stride contracts. `Int8Linear` retains the BF16 weight, so no model-memory saving is claimed.

### 2.2 Corrected quality check (1024 tokens, E4 tokenizer, correct alignment)

Artifact: `results/phase_ii/p7_int8/p7_int8_nll_v4_*.json` (v4 carries the corrected schema, tokenizer SHA, per-token deltas, and bootstrap metadata)

- Tokenizer: `checkpoints/tokenizer` (Llama-2), SHA256 `8eea70c4...`; artifact records path, SHA, text source, bootstrap seed 20261208 and method, and all 1024 per-token deltas.
- Targets: prefill scores target[0]; then feed target[i] and score target[i+1]; **1024 tokens scored**.
- BF16 mean NLL 7.3375; INT8 mean NLL 7.3382.
- Mean delta **+0.00068 nats**, paired bootstrap 95% CI **[−0.00293, +0.00420]**.
- Quality margin (+0.05 nats; **prospectively specified in the script**, no separate dated freeze): **PASS**. This `quality_pass=true` refers only to the NLL margin (`nll_margin_pass`); the Direction C logit-drift guardrail still fails (`direction_c_stop=true`).
- Scope: the CI is token-level over one contiguous WikiText-2 **test-split** chunk (first 1152 tokens), not document-clustered; cross-document variance is not represented, and contamination of E4 pretraining is unknown. The absolute 7.3375 is a long-context single-chunk number and is **not** comparable to the 10.786 validation/32-token floor number; it does not revisit or reinstate the E4 floor status.
- **First-call logit drift 0.00556 > 1e-3: FAIL.** This is lm_head-only prefill drift (the T=128 body falls back to BF16, so it is a lower bound); the full-model single T=1 step after a re-fed last prompt token gives 0.005714 (timing_valid_nll_invalid model artifact), an independent second failure.

### 2.3 Pre-registered stop condition

`PHASE_II_PLAN.md:76`: "If quality cannot be maintained (NLL floor gate, **logit drift >1e-3**, or greedy mismatch), abort Direction C."

The logit-drift gate fails (0.56% vs 0.1%). **Direction C is therefore STOPPED** as a pre-registered honest negative, despite the neutral NLL. The NLL result is disclosed as supporting evidence that weight-only INT8 does not measurably degrade this 1024-token sample, but the protocol's guardrail is the binding verdict. The stop is robust: lm_head-only prefill 0.005562, full-model T=1 0.005714, and graph multi-step 5.9% all exceed 1e-3; any stricter `max`-over-positions instantiation can only be larger. An autoregressive greedy-match check was not separately run; the criteria are disjunctive and the drift already fails.

### 2.4 Within-graph timing on the P6 runtime (exploratory only)

- Eager INT8: 0.98x in the timing_valid_nll_invalid model artifact (one run, 32/16 prompt/decode). A second 64/64 run measured 0.91x, but its NLL is invalid and it was not a pre-registered timing run, so 0.91x is **not used** as a claim. The BF16 baseline itself moves 30.996 -> 33.343 ms (7.6%) between configs, so 0.98x is not distinguishable from drift; "neutral-to-slower" is the defensible statement.
- Under CUDA Graph replay: 6.343 ms BF16 vs 4.375 ms INT8 = **1.45x**, top-1 agrees, logits rel-L2 5.9% after multi-step state.
- The graph prompt is 128 **uniform-random** token ids; the compared logits come from the **sixth executed repeat** (5 warmups + 1 replay; capture does not execute), with the same final prompt token repeated. The shipped JSON field `first_logits_rel_l2` is therefore a post-6-repeat value; `n_state_steps=6` and `prompt_kind` are recorded in `e30_artifact_status_20261208.json`.
- The 1.45x is a within-graph BF16->INT8 delta; it does **not** overturn the stop condition and is not a model-level or quality-preserving claim.

Only one of the three graph JSONs is valid (`_152953`); the other two are marked invalid (zero-logits or missing norm/SHA) in the manifest and status sidecar and are not cited.

---

## 3. Claim boundary

Permitted:
- "The fused short-conv kernel is exact and ~2.9x faster at all three synthetic width probes (E4 C=3136, GDN-340M/Kestrel C=3072, wide C=6144; no checkpoint instantiated)."
- "On GDN-340M, fused-vs-two-pass adapter session decode (FP32, stepwise prefill, 12 tokens/seed, n=6, no warmup, preliminary) is 1.08x [1.03, 1.13] (percentile CI; t-CI lower 1.006, borderline - see 1.2); Kestrel 1.04x [0.99, 1.08], not significant; graph capture on this adapter path was not implemented."
- "INT8 weight-only GEMV is 1.75x [1.71,1.88] on lm_head only and reproduces at ~1.75x in v3/v4; the other E4 shapes have median speedups of 0.745-1.216x (observed run range 0.667-1.615); the NLL delta is +0.0007 [-0.0029, +0.0042] nats over 1024 tokens; the first-call logit drift is 0.56%, which triggers the pre-registered stop condition, so Direction C is stopped."
- "Under graph replay on the P6 runtime, INT8 is 1.45x faster on the captured step (a within-graph BF16->INT8 delta on a uniform-random, constant-token prompt, not an end-to-end graph-vs-eager gain), but this is exploratory and not quality-preserving under the protocol."

Forbidden:
- "INT8 gives a model-level speedup" or any quality-preserving claim.
- "Cross-model graph runtime works" or "graph is infeasible on D=256" (it is not implemented).
- Composing the 1.45x with P6's 4.84x.
- Using the invalid 16/64-token NLL or the vacuous graph JSONs.

## 4. Provenance

- Corrected NLL artifact includes tokenizer choice, token count, per-token-delta CI, margins, and the drift gate.
- The E30 run JSONs lack per-artifact `exit_code`/`env`/`git_head`; `results/manifests/e30_artifact_status_20261208.json` records `exit_code`, run ID, status, and validity (`nll_valid`, graph-valid, timing scope) without modifying the frozen JSONs. Entry 22 (the P6-style regression control) carries its own metadata/exit_code.
- `results/manifests/e30_provenance.json` v6 supplies `git_base` 88c1746, `git_head_at_generation` 5342990 (v4 artifact generation), `git_head_at_freeze` e5e832b, E4 checkpoint SHA256 `295ecd66...`, cross-model checkpoint SHA256 (gdn340m `57845cde...`, Kestrel `9a4ef958...`), GPU, torch/triton, and per-script SHA256 with a CRLF/worktree hash-representation note, canonical Git blob hashes where they differ, and `scripts_at_generation` hashes pinning the actual uncommitted v4-producing worktree scripts (5342990 is only the nearest base commit).
- `e30_run_manifest.json` records status flags and hashes. The raw p6x session JSONs were written after the P6 metadata block was established but omit `run_id`/`exit_code`/`git_head`/`prefill_impl`/`arm_order`; this is an omission, not a pre-P6 artifact, and the annotation sidecar records the protocol.

## 5. Disposition

- **Direction C is closed** as a pre-registered honest negative at the 1e-3 logit-drift gate. Re-open only with a new pre-registration and new evidence (e.g., a quantization scheme whose first-call logit drift is within tolerance).
- **Cross-model graph runtime (arena port)** is deferred and not authorized in this round; the D=256 adapter path remains correctness/session-level only.
- No paper claim, no model-level INT8 speedup, no quality-preserving or cross-model graph claim is made from E30.
