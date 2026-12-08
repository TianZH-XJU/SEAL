# P6 Correctness-Gate Adjudication

**Date**: 2026-12-08  
**Status**: proposed; requires five-role signature (CA/EA/DA/RM/NP). Timing note: this file was written ~10 s after the v4 launch, but the operative rule is identical to `PHASE_II_P6_AUTHORIZATION.md` §6, which was frozen at 00:10:33Z before the launch; v4 also passes the stricter baseline-reference gate (50/50 top-1, 100% tokens), so the verdict does not depend on this document.  
**Related**: `PHASE_II_P6_AUTHORIZATION.md` §6; `reviews/{ea,da,ca}_e28_graph_p4_20261208.md` P6 sections

---

## 1. The question

P6 has two different correctness questions:

1. **Runtime correctness**: does CUDA Graph replay reproduce the eager execution
   of the *same* kernels? This is what the runtime redesign must preserve.
2. **Kernel-choice difference**: does the fused recurrent kernel produce the
   same greedy tokens as the original two-pass kernel? This is a
   BF16 arithmetic-order difference that predates Phase II and was documented
   in P5 (cross-kernel rel-L2 up to 1.1e-2).

The original authorization §6 said `SYSTEM_GATE_SUPPORTED` requires "all
correctness gates passing" without specifying which question. The 1.2x gate is
about the *runtime redesign*, not about changing the model's kernel choice, so
the gate must be evaluated on question 1.

## 2. Proposed decision

- **Correctness gate for `SYSTEM_GATE_SUPPORTED`** = question 1:
  `graph_fused_conv` must be step-identical to `fused_conv_eager` on every seed
  (17-entry state digest chain, generated tokens, and step-0 logit SHA).
- **Question 2 is reported, not gated**: baseline-vs-fused first-step top-1
  agreement, token agreement distribution, and the divergent seeds are
  disclosed alongside the claim. The 1.2x gate is not withheld because two
  different recurrent kernels disagree numerically; that disagreement is a
  property of the kernel choice, not of the graph runtime.

## 3. Evidence supporting the decision

- P6 v3 (exploratory, 50 seeds): graph == fused_conv state chains and tokens
  50/50; first-step top-1 vs baseline 49/50; 46/50 seeds token-exact; 4
  divergent seeds documented.
- P5 v5 (50 seeds): cross-kernel top-1 agreement 50/50, best-effort rel-L2
  up to 1.1e-2; developmentally the fused kernel has been the deployment
  kernel since Phase I.
- P3 (50 seeds): graph vs capture-safe eager exact (rel-L2 = 0, state exact).

- P6 v4 (confirmatory, 50 seeds, frozen authorization): graph == fused_conv
  50/50 on state chains, tokens, and first-logit SHA; baseline-vs-fused
  first-step top-1 50/50, token agreement 1.0 on all 50 seeds, 9/50 first-logit
  rel-L2 nonzero (max 0.01311); gate numeric CI lower 4.647 > 1.2.

## 4. Consequence

Under this decision, P6 v4 (seeds 20263702-20263751, run after the freeze)
receives `SYSTEM_GATE_SUPPORTED` iff its primary CI lower > 1.2 **and** the
graph-vs-fused_conv runtime correctness gate passes, with the baseline-vs-fused
disclosures printed in the paper.

## 5. Signatures

| Role | Verdict | Date |
|------|---------|------|
| CA | CONDITIONAL SIGN (HIGH-1/2 closed) | 2026-12-08 |
| EA | CONDITIONAL (technical PASS; aggregation fixes closed in derivation v2) | 2026-12-08 |
| DA | SIGN | 2026-12-08 |
| RM | CONDITIONAL (C1-C6 applied) | 2026-12-08 |
| NP | CONDITIONAL (manifest/docs synced) | 2026-12-08 |

This decision is inert until all five roles sign.
