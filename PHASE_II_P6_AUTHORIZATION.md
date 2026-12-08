# P6 Authorization / Pre-Registration — End-to-End System Validation

**Date**: 2026-12-08 (UTC+8)  
**Status**: FROZEN at 2026-12-08T00:10:33Z (UTC), before the P6-v4 confirmatory run. P6-v1/v2/v3 are exploratory; v4 is the pre-registered confirmatory run.  
**Supersedes**: the undefined "new runtime" in the original P5 line item

---

## 1. Why this document exists

`PHASE_II_PLAN.md:171-178` requires an "independent system validation" with a
three-arm comparison and a system-gate re-evaluation, but it does not define
what "new runtime" means. The EA audit (`reviews/ea_e28_graph_p4_20261208.md`,
P6 section) correctly flags that without this definition the 1.2x gate
evaluation is ambiguous: the P5 v5 `fused_conv` arm is only 1.068x, while the
graph arm is several-fold faster. This document fixes the definition and the
analysis plan **before** the confirmatory P6-v4 run is analyzed.

## 2. Arm definitions

| Arm | Recurrent kernel | Short conv | Runtime |
|-----|------------------|-----------|---------|
| `baseline_two_pass` | two-pass Triton | torch cat/mul/sum/silu chain | eager |
| `fused_eager` | single-read fused Triton | torch chain | eager |
| `fused_conv_eager` | single-read fused Triton | P4 fused Triton kernel | eager |
| `graph_fused_conv` | single-read fused Triton | P4 fused Triton kernel | CUDA Graph replay |

**New runtime := `graph_fused_conv`** (fused recurrent kernel + fused short-conv
+ CUDA Graph replay). `fused_conv_eager` is the runtime ablation that isolates
the graph contribution; `fused_eager` isolates the conv contribution.

## 3. Pre-registered hypotheses

- **H-P6.1 (primary)**: `graph_fused_conv` reduces decode TPOT versus
  `baseline_two_pass` with a bootstrap 95% CI lower bound > 1.2x.
- **H-P6.2 (isolation)**: the graph layer alone (`graph_fused_conv` vs
  `fused_conv_eager`) reduces decode TPOT with CI lower bound > 1.2x.
- **H-P6.3 (conv)**: `fused_conv_eager` vs `fused_eager` shows a positive
  decode-TPOT ratio; reported with CI, no gate.
- **H-P6.4 (recurrent kernel alone)**: `fused_eager` vs `baseline_two_pass`
  is expected to be INCONCLUSIVE at 1.0, consistent with Phase I.

## 4. Metric

- **Primary: decode TPOT** = median per-token wall latency over a 16-token
  greedy autoregressive loop (argmax fed back), measured with `perf_counter`
  around each step including host dispatch, CPU wall, GPU execution, argmax,
  and the per-step synchronization. Prefill excluded.
- **Secondary (descriptive only): total 128+16 loop ratio**, includes a
  common prefill; reported as approximate because the prefill timer is
  CPU-side unsynchronized.
- **Correctness**: first-step top-1 agreement; per-step state digest chain
  (norm/mean/max/min of S and conv_hist per layer, SHA256); generated-token
  agreement distribution. Graph replay must be step-identical to
  `fused_conv_eager`.

## 5. Sampling and statistics

- n = 50 independent seeds, fixed before the run: **20263702-20263751** (errata 2026-12-08: this line previously said 20263602-51 by copy error; the freeze statement and the v4 artifact use 20263702-51, which is authoritative)
  (disjoint from P3 20261202-51, P5 20263102-51/20263202-51, P6-v1
  20263302-51, P6-v2 20263502-51, E27, T4, E7).
- Paired per-seed ratios; bootstrap 10,000 resamples, percentile 95% CI,
  RNG seed 20261205 (same estimator as P3/P5).
- Arm order shuffled per seed; recorded.

## 6. Pre-registered verdict rule

- **Correctness gate (clarified 2026-12-08 before sign-off)**: `graph_fused_conv`
  must be step-identical to `fused_conv_eager` (the same kernels under eager
  execution) on every seed: identical per-step state digest chain and identical
  generated tokens. Baseline-vs-fused differences are recurrent-kernel
  arithmetic differences and are reported separately (first-step top-1,
  generated-token agreement); they do not invalidate the graph runtime.
- `SYSTEM_GATE_SUPPORTED` iff H-P6.1 CI lower > 1.2x and the correctness gate passes.
- `SYSTEM_GATE_SUPPORTED_RUNTIME_ONLY` iff H-P6.1 fails but H-P6.2 passes.
- `GATE_12X_NOT_SUPPORTED` otherwise.
- Any result is reported with the Phase I operator (1.809x) and model
  (1.026-1.033x) numbers alongside; the P6 ratio is never composed with them.

## 7. Required artifact contents

Raw per-step wall and GPU timings; per-step state digest chain; step-0 logit
SHA256; checkpoint SHA256; GPU name; torch/triton versions; git HEAD; script
SHA256; run_id; exit_code. Missing any component invalidates the run under
`PHASE_II_PLAN.md:250` unless a written five-role waiver is filed. **Sidecar status (2026-12-08, corrected math)**: step-0 full-vocabulary logits ARE supplied: `p6_step0_logits_v1_20261208_082657.npz` has shape (50, 4, 32000) FP32 (10.9 MB compressed), and its per-row SHA256 matches the v4 artifact's `first_logit_sha256` on 200/200 arm-seeds. All-16-step full logits would be ~410 MB (50 x 4 x 16 x 32000 x 4 B) and are not stored; per-step state is covered by the 17-entry summary digest chain. A 200-step full-vocab logit sidecar would be ~5.1 GB and is inapplicable to a 16-token test; the 200-step finiteness check is covered by P3. The five roles are asked to acknowledge this scope explicitly.


## 9. Post-freeze erratum

**Erratum 1 (2026-12-08, five-role acknowledgment required)**: the file was
edited after the v4 run to correct §5's seed range from 20263602-20263651
(a copy error) to 20263702-20263751. The freeze statement at 00:10:33Z already
named 20263702-20263751 and the v4 artifact uses 20263702-20263751, so the
substantive rule did not change; only the inconsistent §5 line was corrected.
The SHA256 of the committed blob and of the worktree file are recorded in
`PHASE_II_P6_AUTHORIZATION.md.sha256`. Roles are asked to acknowledge this erratum in section 8.

## 8. Sign-off

| Role | Verdict | Report |
|------|---------|--------|
| CA | CONDITIONAL SIGN (HIGH-1/2 closed; §5 errata acknowledged) | `reviews/ca_e28_graph_p4_20261208.md` |
| EA | SIGN (technical PASS; residuals closed) | `reviews/ea_e28_graph_p4_20261208.md` |
| DA | SIGN | `reviews/da_e28_graph_p4_20261208.md` |
| RM | CONDITIONAL (C1-C6 applied; re-check in flight) | `reviews/rm_e28_redline_p6_20261208.md` |
| NP | CONDITIONAL (manifest/docs synced; commit + erratum pending) | `reviews/np_e28_plan_20261208.md` |

**Freeze statement**: the metric, arm definition, gate rule, and seed range 20263702-20263751 were fixed in this file at 2026-12-08T00:10:33Z, before the P6-v4 run was launched. P6-v1/v2/v3 (seeds 20263302-51, 20263502-51, 20263602-51) were exploratory and are reported as replication only.

This document is inert until section 8 is fully signed.