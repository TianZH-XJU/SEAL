# E30 Evidence: Cross-Model Checks and Direction C (INT8 Weight-Only)

**Date**: 2026-12-08  
**Status**: exploratory; CA/EA/DA/RM/NP all SIGN; Direction C **STOPPED** at the pre-registered logit-drift gate.

---

## 1. Cross-model checks

### 1.1 Fused short-conv kernel across widths

Artifact: `triadic-gdn-inference/results/phase_ii/p4_fused_conv/p4_cross_model_conv_*.json`

| Width probe | C | head_dim | conv rel-L2 | torch ms | fused ms | speedup |
|---|---|---|---|---|---|---|
| E4 | 3136 | 128 | 0.0 | 0.1669 | 0.0532 | **3.13x** |
| synthetic GDN-340M/Kestrel width | 3072 | 256 | 0.0 | 0.1432 | 0.0492 | **2.91x** |
| synthetic wide probe | 6144 | 512 | 0.0 | 0.1454 | 0.0500 | **2.91x** |

Note: the 1.3B checkpoint has `use_short_conv=false` and q/k/v projections `[1024, 2048]` with `head_dim=256`, so its qkv width is **C=3072**; the C=6144 case is a synthetic width probe, not a checkpoint measurement. Timing is a single run per width; "exact" means rel-L2 0 vs the script's `torch_chain` reference, not an independent numerical oracle.

### 1.2 Session-level decode (adapter, D=256, E=1; n=6 paired)

| Checkpoint | two_pass | fused | paired geomean | 95% CI | regressions |
|---|---|---|---|---|---|
| GDN-340M | 30.27 ms | 26.86 ms | **1.079x** | [1.028, 1.130] | 1/6 |
| Kestrel | 28.17 ms | 26.81 ms | **1.039x** | [0.990, 1.077] | 1/6 |

12 tokens/seed. The table's per-mode ms are upper medians; the paired geomean/CI above is the percentile-bootstrap statistic. **At n=6 the percentile interval is anti-conservative**: a t-interval on the same six log ratios gives 340M lower bound 1.0063 (minimum gain 0.6%, not 2.8%), so the 340M result is borderline; Kestrel remains non-significant under both intervals. The adapter session runs FP32 with a stepwise prefill fallback at D=256; this is not the BF16 arena runtime. Paired analysis artifact: `results/phase_ii/p6_cross_model/p6x_paired_analysis_v2_*.json` (script `analyze_cross_model_session.py`, bootstrap seed 20261208). Consistent with the E4 Phase I model result (1.032653x/1.026383x, reported together with the 1.809x operator number; the recurrent kernel alone is ~1.03x).

### 1.3 Graph capture on the adapter path: not implemented

The capture fails because the adapter builds the per-step token tensor with an unpinned CPU→CUDA copy (`gdn340m_adapter.py:772`). This is **fixable with a static input buffer**; it is not evidence that graph replay is impossible on D=256. Separately, the adapter's state rebinding (`st.update`, `hist.clone()`) would require an arena port for correct replay. The full four-arm cross-model runtime was **not implemented**, not shown infeasible.

---

## 2. Direction C: INT8 weight-only GEMV

### 2.1 Kernel microbench (E4 shapes, 3 repetitions, model block_n=16)

Artifact: `results/phase_ii/p7_int8/p7_int8_gemv_v4_*.json`

| Layer | Shape | output rel-L2 | top-1 | speedup median | range (3 runs) |
|---|---|---|---|---|---|
| lm_head | 32000x1024 | 0.0083 | agree | **1.75x** | [1.71, 1.88] |
| mlp_gate_up | 5632x1024 | 0.0083 | agree | 1.17x | [1.14, 1.18] |
| mlp_down | 1024x2816 | 0.0091 | agree | 1.22x | [1.20, 1.62] |
| qkv | 3136x1024 | 0.0082 | agree | 0.93x | [0.93, 0.93] |
| o_proj | 1024x1024 | 0.0084 | agree | 0.80x | [0.67, 0.88] |
| gate (below model threshold) | 168x1024 | 0.0083 | agree | 0.75x | [0.71, 0.76] |

Per-output-channel symmetric INT8; FP32 accumulation; on-the-fly dequant. **lm_head is the largest and most run-stable gain (~1.75x).** gate_up/down were >1 in v4 (1.17x/1.22x) but 0.90x/1.04x in v3, so the non-lm_head results are run-sensitive; qkv/o_proj/gate are slower (0.75-0.93x). v1/v2 (block_n=8, single-run) and v3 (block_n=16, 3 reps) are superseded by v4; only v4 is cited.

### 2.2 Corrected quality check (1024 tokens, E4 tokenizer, correct alignment)

Artifact: `results/phase_ii/p7_int8/p7_int8_nll_v4_*.json` (earlier versions are superseded; v4 carries the corrected schema, tokenizer SHA, per-token deltas, and bootstrap metadata)

- Tokenizer: `checkpoints/tokenizer` (Llama-2), SHA256 `8eea70c4...`; artifact records path, SHA, text source, bootstrap seed 20261208 and method, and all 1024 per-token deltas.
- Targets: prefill scores target[0]; then feed target[i] and score target[i+1]; **1024 tokens scored**.
- BF16 mean NLL 7.3375; INT8 mean NLL 7.3382.
- Mean delta **+0.00068 nats**, paired bootstrap 95% CI **[−0.00293, +0.00420]**.
- Quality margin (+0.05 nats; **prospectively specified in the script**, no separate dated freeze): **PASS**. This `quality_pass=true` refers only to the NLL margin; the Direction C logit-drift gate still fails.
- Caveat: the CI is token-level over one contiguous WikiText-2 chunk, not document-clustered; cross-document variance is not represented.
- **First-call logit drift 0.00556 > 1e-3: FAIL.** This is lm_head-only prefill drift; the full-model first-step drift 0.0057 (timing_valid_nll_invalid model artifact) is an independent second failure.

### 2.3 Pre-registered stop condition

`PHASE_II_PLAN.md:76`: "If quality cannot be maintained (NLL floor gate, **logit drift >1e-3**, or greedy mismatch), abort Direction C."

The logit-drift gate fails (0.56% vs 0.1%). **Direction C is therefore STOPPED** as a pre-registered honest negative, despite the neutral NLL. The NLL result is disclosed as supporting evidence that weight-only INT8 does not measurably degrade this 1024-token sample, but the protocol's guardrail is the binding verdict.

### 2.4 Within-graph timing on the P6 runtime (exploratory only)

- Eager INT8: 0.98x in the timing_valid_nll_invalid model artifact (launch-gap dominated; "neutral-to-slower"). The 0.91x figure came from the invalid 64-token NLL run and is not cited.
- Under CUDA Graph replay: 6.343 ms BF16 vs 4.375 ms INT8 = **1.45x**, top-1 agrees, logits rel-L2 5.9% after multi-step state.
- The 1.45x is a within-graph timing observation; it does **not** overturn the stop condition and is not a model-level or quality-preserving claim. The valid run repeats the same final prompt token for five warmups and the capture, so its 5.9% drift is constant-token repeat drift, not an autoregressive decode.

Only one of the three graph JSONs is valid (`_152953`); the other two are marked invalid (zero-logits or missing norm/SHA) and are not cited.

---

## 3. Claim boundary

Permitted:
- "The fused short-conv kernel is exact and ~2.9x faster at the synthetic D=256 and C=6144 width probes (no checkpoint instantiated)."
- "On GDN-340M, fused-vs-two-pass adapter session decode (FP32, stepwise prefill, 12 tokens/seed, n=6, preliminary) is 1.08x [1.03, 1.13] (percentile CI; t-CI lower 1.006, borderline - see 1.2); Kestrel 1.04x [0.99, 1.08], not significant; graph capture on this adapter path was not implemented."
- "INT8 weight-only GEMV is a stable 1.75x [1.71,1.88] on lm_head only; the other E4 shapes have median speedups of 0.75-1.22x (observed run range 0.67-1.62); the NLL delta is +0.0007 [-0.0029, +0.0042] nats over 1024 tokens; the first-call logit drift is 0.56%, which triggers the pre-registered stop condition, so Direction C is stopped."
- "Under graph replay on the P6 runtime, INT8 is 1.45x faster on the captured step (a within-graph BF16->INT8 delta, not an end-to-end graph-vs-eager gain), but this is exploratory and not quality-preserving under the protocol."

Forbidden:
- "INT8 gives a model-level speedup" or any quality-preserving claim.
- "Cross-model graph runtime works" or "graph is infeasible on D=256" (it is not implemented).
- Composing the 1.45x with P6's 4.84x.
- Using the invalid 16/64-token NLL or the vacuous graph JSONs.

## 4. Provenance

- Corrected NLL artifact includes tokenizer choice, token count, per-token-delta CI, margins, and the drift gate.
- E30 individual JSONs predate the P6-style metadata block (no exit_code/env in each JSON); `results/manifests/e30_provenance.json` supplies git base, checkpoint SHA256 `295ecd66...`, GPU, torch/triton, and per-script SHA256, and `e30_run_manifest.json` records status flags and hashes (22/22 verified; entry 22 is the P6-style regression control, which carries its own metadata/exit_code, so the blanket 'no exit_code' applies only to the pre-P6 artifacts).

## 5. Disposition

- **Direction C is closed** as a pre-registered honest negative at the 1e-3 logit-drift gate. Re-open only with a new pre-registration and new evidence (e.g., a quantization scheme whose first-call logit drift is within tolerance).
- **Cross-model graph runtime (arena port)** is deferred and not authorized in this round; the D=256 adapter path remains correctness/session-level only.
- No paper claim, no model-level INT8 speedup, no quality-preserving or cross-model graph claim is made from E30.