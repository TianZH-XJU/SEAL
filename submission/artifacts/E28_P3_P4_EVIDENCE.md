# E28 Evidence: Graph Correctness Retraction, P3 Confirmation, P4 Conv Fusion

**Date**: 2026-12-08  
**Scope**: Retract E27's `GRAPH_REPLAY_CORRECTNESS_FAIL`, confirm P3 with exact correctness, document P4 fused short-convolution.

---

## 1. Why E27 v1/v2 FAILs were protocol errors

| Bug | Where | Effect |
|-----|-------|--------|
| Decode-step misalignment v1 | `run_seed()` called `_single_step_logits()` before `_measure_graph()` saved state | compared graph step 2 vs eager step 1 |
| Decode-step misalignment v2 | `_measure_eager()` returned the last timed-iteration logits | compared graph step 1 vs eager step 25 |
| Arena conv_hist dtype | `StaticStateArena` allocated conv_hist FP32; dict-state stores BF16 | arena path computed the short conv in FP32, silently changing semantics |

**Fixes**: first-step logits/state captured before warmup in both branches; graph restores the saved prefill state before its correctness replay; arena uses `conv_dtype=torch.bfloat16`; reductions are FP32.

---

## 2. Isolation suite C0-C4

Artifact: `triadic-gdn-inference/results/phase_ii/p3_isolation/isolation_v2_20261208_053945_seed20261202.json`

| Test | Comparison | Result |
|------|------------|--------|
| C0 | eager vs eager (two instances) | rel_l2 0.0 |
| C1 | original vs capture-safe patched eager | rel_l2 0.0 |
| C2 | dict-state vs arena-state eager | rel_l2 0.0 (after BF16 fix) |
| C3 | graph first replay vs eager first decode | rel_l2 0.0, state 0.0 |
| C4 | graph vs eager multi-step 1/2/8/32 | all rel_l2 0.0, state 0.0 |

`all_pass=true`, elapsed 89.4 s.

---

## 3. P3 confirmation (new run ID)

Artifact: `triadic-gdn-inference/results/phase_ii/p3_tpot/p3_tpot_20261207_222007.json`  
SHA256: `b07e3c0fb20c3732994457280ad98040a8b974126f21fe3281b9b4fce388b891`  
- Artifact change note: the first E28 P3 run (p3_tpot_20261207_214207, 5.638x) overlapped P4 co-tenant work (+1.1 GiB); the idle rerun (p3_tpot_20261207_222007, 5.395x) is authoritative. Both pass every gate and use the same script hash; only contention differs. Distinct run IDs; E27 artifacts untouched.
RM log: `p3_tpot_20261207_222007_rm.json`

- 50/50 seeds PASS, seeds 20261202-20261251, AB/BA 22/28
- GPU geo **5.395x**, 95% CI **[5.313, 5.482]**
- CPU geo 93.56x, CI [89.29, 97.92]
- max logit_rel_l2 = **0**; state_match 50/50; top1 50/50
- stability_steps = 200, all finite
- exit_code = 0

Old artifacts (`p3_tpot_20261204_231656.json`, `p3_graph_vs_eager_*`, `p3_fixed_alignment_*`) are preserved unchanged.

---

## 4. P4 fused short-convolution

New kernel: `triadic-gdn-inference/src/kernels/fused_conv_update.py`  
Integration: `triadic-gdn-inference/src/models/triadic_gdn_decode.py` (`set_fused_conv`)  
Experiment: `triadic-gdn-inference/scripts/p4_fused_conv_experiment.py`

**Kernel correctness** (latest artifact under `results/phase_ii/p4_fused_conv/`):
- 18/18 cases PASS (B in 1/2/4, C in 512/1280/2048, BF16 and FP32)
- worst rel_l2 = 2.58e-08
- history buffer matches exactly

**Microbench** (C=3136, CONV=4, BF16):
- torch chain median 0.141 ms
- fused median 0.048 ms
- **2.93x median** (mean 3.15x)

**Model-level smoke** (`p4_model_smoke_*.json`):
- same recurrent kernel, conv path varies
- **1.088x**, logit rel_l2 = 0, top1 agree

---

## 5. P5 three-way validation

Script: `triadic-gdn-inference/scripts/p5_three_way_validation.py`  
Arms: `two_pass` / `fused` / `fused_conv`  
Design: one model, three independent `StaticStateArena` instances, interleaved single-step timing (round-robin per iteration) to cancel GPU clock drift. Disjoint seeds 20263102-20263151. Incremental JSON after every seed.

**Metric boundary (important)**: P5 measures *pure single-step decode GPU time* (CUDA events, per-step sync), excluding prefill. E7's per-token TPOT (~154 ms) amortizes a 128-token prefill over 16 decode steps and is therefore not numerically comparable. The decode-step delta (~4-5 ms) is consistent across both protocols.

**Superseded interim smoke** (2 seeds; final n=50 below): combined ~1.10x, conv-only ~1.036x. The final run gives fused 1.035x and conv-only 1.076x; use the final numbers.

A separate `p5_census.py` profiles kernel counts/durations per arm to explain the in-model deltas: fused-vs-two_pass is 1.63 ms, fused_conv-vs-fused is 3.94 ms (v5), both larger than the E6 operator microbench delta (~1.1 ms for 24 layers).

**Confirmatory result v5 (n=50, rotated arm order, disjoint seeds 20263202-20263251)**:
- Artifact: `results/phase_ii/p5_three_way/p5_full_v5_20261208_070742.json` (SHA256 computed by DA)
- `fused` vs `two_pass`: **1.0442x**, CI [1.0335, 1.0553]
- `fused_conv` vs `two_pass`: **1.1150x**, CI [1.1041, 1.1259]
- conv-only (`fused`/`fused_conv`): **1.0678x**, CI [1.0578, 1.0776]
- All CIs exclude 1.0; cross-kernel top-1 50/50; conv-fusion isolation exact (`rel_l2 = 0`, per-layer state 0)
- Metadata: ckpt SHA `295ecd66...b9df9d5`, RTX 3050 Ti, torch 2.14.1+cu130, triton 3.9.0, exit_code 0

**Replicate v4 (n=50, fixed order, seeds 20263102-20263151)**: fused 1.0352x, fused_conv 1.1136x, conv-only 1.0757x; within ~1 pp of v5.

**Census (v5, fixed classifier)**:
| Arm | kernels/step | kernel ms/step | recurrent ms/step | recurrent share |
|-----|--------------|----------------|-------------------|-----------------|
| two_pass | 1454 | 6.88 | 0.617 | 9.0% |
| fused | 1430 | 6.72 | 0.457 | 6.8% |
| fused_conv | 1286 | 7.17 | 0.469 | 6.5% |

Conv fusion removes **144 launches/step** while kernel time does not fall (6.72 -> 7.17 ms). The ~1.07x wall gain is launch-gap elimination at roughly 16-20 us/launch, confirming the launch-bound thesis.

**Robustness**: `fused` alone loses to `two_pass` on 7/50 v5 seeds (8/50 v4); anchor the runtime claim on `fused_conv`, which wins 50/50 in both runs. Cross-kernel `rel_l2` vs two_pass up to 1.1e-2 (BF16 reduction order) with top-1 100%; reserve "bit-identical" for the conv-fusion isolation.

**Status**: COMPLETE.

**Limitations (documented, non-blocking)**:
- v5 uses Latin-square rotation (seed-shifted) across all 50 timed rounds; per-round order is code-verifiable (p5_three_way_validation.py _round_order) but not persisted per round in the artifact.
- v4 artifact schema string was `p5_three_way_v3_interleaved`; v5 uses `p5_three_way_v5_rotated` with a metadata block (ckpt SHA, GPU, versions, run_id, exit_code).
- The first P5 attempt (`p5_full_20261208_060901`) OOM-crashed and produced no artifact; it is superseded and preserved only in logs.

---

## 6. External context

- CUDA Graph replay is bit-stable run-to-run on fixed hardware; it re-executes recorded kernels with fixed pointers.
- `torch.compile` may reorder FP operations vs eager but is run-to-run consistent; our graph and eager branches share the same compiled attention path, so exact agreement is expected once the protocol is fixed.
- Small-kernel fusion of elementwise chains is established (Liger-Kernel, fused RMSNorm paths): 2-8x kernel-level and ~15% decode TPOT reductions, consistent with the P4 magnitudes.
