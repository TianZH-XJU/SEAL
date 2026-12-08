# E29 / P6 Evidence: End-to-End System Integration and System-Gate Re-evaluation

**Date**: 2026-12-08  
**Status**: CONFIRMATORY v4 complete (pre-registered seeds, frozen authorization). Five-role sign-off in progress (DA SIGN; CA CONDITIONAL on errata now applied).

---

## 1. Purpose

`PHASE_II_PLAN.md:171-178` requires an independent system validation and a
re-evaluation of the 1.2x system gate after the runtime redesign. This document
reports the four-arm end-to-end test. The arm definition and analysis plan were
frozen in `PHASE_II_P6_AUTHORIZATION.md` at 2026-12-08T00:10:33Z, before the
confirmatory v4 run. v1/v2/v3 are exploratory replication.

## 2. Arms

| Arm | Recurrent | Short conv | Runtime |
|-----|-----------|-----------|---------|
| `baseline_two_pass` | two-pass Triton | torch chain | eager |
| `fused_eager` | fused Triton | torch chain | eager |
| `fused_conv_eager` | fused Triton | P4 fused Triton | eager |
| `graph_fused_conv` | fused Triton | P4 fused Triton | CUDA Graph |

**New runtime** = `graph_fused_conv`.

## 3. Protocol

- Confirmatory: 50 independent seeds **20263702-20263751**, disjoint from all prior runs.
- 16-token greedy autoregressive loop (argmax fed back), forcing a sync per step.
- Primary metric: **decode TPOT** = median per-token wall latency, prefill excluded, includes host dispatch + CPU wall + GPU execution + argmax + sync.
- Secondary: total 128-token-prefill + 16-token decode loop (descriptive/approximate).
- Correctness gate: graph step-identical to `fused_conv_eager` (17-entry state chain, tokens, step-0 logit SHA). Baseline-vs-fused differences disclosed, not gated.

## 4. Confirmatory timing result (n=50, 10k bootstrap)

Artifact: `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_full_v4_20261208_081043.json`  
SHA256: `E583FA56767A3EAD3C1172B8D8F6023CA733E5E718298A6220F90BF590962B86`

| Comparison | Speedup | 95% CI |
|------------|---------|--------|
| graph vs baseline (decode TPOT) | **4.838x** | [4.647, 5.024] |
| graph vs fused+conv eager (runtime layer) | **4.511x** | [4.343, 4.675] |
| graph vs fused eager | 4.699x | [4.520, 4.877] |
| fused+conv vs fused eager (conv layer) | 1.042x | [1.007, 1.076] |
| fused vs baseline (recurrent kernel alone) | 1.030x | [0.999, 1.059] — INCONCLUSIVE |
| total 128+16 loop (descriptive) | 3.843x | [3.721, 3.975] |

**Gate**: numeric CI lower **4.647 > 1.2**; correctness gate graph==fused_conv **50/50** (state chain, tokens, step-0 logit SHA); derived verdict **SYSTEM_GATE_SUPPORTED** (`p6_gate_derivation_v4b_20261208_082040.json`, SHA256 `1d6605d1...c4f1`).

Replication (exploratory): v1 4.766x [4.602, 4.931]; v2 5.104x [4.889, 5.334]; v3 5.035x [4.813, 5.252]; v4 4.838x [4.647, 5.024]. All CIs overlap; graph absolute time stable 7.97-8.45 ms, ratio baseline-dominated.

## 5. Correctness evidence

- v4: first-step top-1 vs baseline **50/50**; generated tokens **2,400/2,400 = 100%**; 9/50 first-logit differences (max rel-L2 0.0131) without a top-1 flip.
- Graph == fused_conv on state chain, tokens, and first-logit SHA **50/50**.
- Step-0 state digest shared by all four arms 50/50; baseline diverges at step 1 (BF16 kernel-choice arithmetic).
- Exploratory v3: 49/50 first-step top-1, 46/50 token-exact, seed 20263643 (rel-L2 0.00988, 0/16 tokens). Cross-run disclosure: 199/200 top-1, 96.1% token agreement, 13/200 divergent seeds.
- The state chain is a per-layer summary digest (norm/mean/max/min), not a full-tensor SHA; P3 covers the 200-step finiteness check. This scope is documented.

## 6. Claim boundary

Permitted (pending all five signatures):

> On the frozen pre-registered seeds 20263702-20263751, the graph runtime meets the 1.2x system gate: median decode TPOT is 4.84x (95% CI [4.65, 5.02]) versus the two-pass baseline (CI lower 4.65 > 1.2), with the graph layer alone contributing 4.51x [4.34, 4.67] over the fused+conv eager path; graph replay is step-identical to fused_conv_eager on 50/50 seeds (17-entry state chains, generated tokens, and first-logit SHA), while the baseline-vs-fused kernel-choice difference is disclosed (50/50 first-step top-1 and 100% token agreement in v4; the exploratory v3 case 20263643 remains documented); the operator path remains 1.026-1.033x, and the 1.809x operator and 1.03x model numbers are reported together.

Forbidden: general/system-wide 1.2x gate beyond E4/RTX 3050 Ti/batch=1; "graph alone = 4.84x" (graph alone over fused+conv is 4.51x); "identical generation" without the cross-run disclosure; step-200 validation of P6; composing the P6 ratio with 1.809x or 1.03x.

## 7. Provenance

- code SHA256 `0d5bd627...` matches the current script
- checkpoint SHA256 `295ecd66...b9df9d5`
- GPU RTX 3050 Ti Laptop 4095 MiB; torch 2.14.1+cu130; triton 3.9.0
- git HEAD `3c93b6ca...`; run_id `p6_full_v4_20261208_081043`; exit_code 0
- Registered in `results/manifests/e28_run_manifest.json`