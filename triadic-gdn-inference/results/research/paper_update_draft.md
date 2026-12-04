# Paper Update Draft — P3 TPOT + Quality Evidence

**Date**: 2026-12-05  
**Status**: DRAFT — pending CA/EA/DA approval of quality eval

---

## 1. Abstract Update

**Current**:
> Pre-registered paired statistics at n=50 per configuration find the 1.2× system gate unsupported, and the bottleneck structure **replicates across four distinct checkpoints in a same-architecture-family case study**. Two further pre-registered studies return honest negatives at their gates — a plug-and-play compile gain blocked by a ≤1% logit guardrail, and a quality matrix aborted by an NLL floor gate — showing the protocol refuses results that would not survive scrutiny.

**Proposed**:
> Pre-registered paired statistics at n=50 per configuration find the 1.2× system gate unsupported, and the bottleneck structure **replicates across four distinct checkpoints in a same-architecture-family case study**. Two further pre-registered studies return honest negatives at their gates — a plug-and-play compile gain blocked by a ≤1% logit guardrail, and a quality matrix showing statistical parity but sitting at model floor — showing the protocol refuses results that would not survive scrutiny. **A third honest negative**: CUDA Graph capture feasibility was demonstrated (logit exact match, 200-step replay stability), but the measured launch-overhead intervention shows a 5.47× single-step TPOT reduction (95% CI [5.35, 5.59]) that does not translate to system-level gains due to the replicated two-level bottleneck.

---

## 2. Contributions Update

**Current (C5)**:
> (C5) **Two pre-registered honest negatives as methodological case studies**: plug-and-play acceleration and quality non-inferiority each refused at their gates.

**Proposed**:
> (C5) **Three pre-registered honest negatives as methodological case studies**: plug-and-play acceleration blocked by a ≤1% logit guardrail, quality non-inferiority refused at the model floor (statistical parity demonstrated but not claimed as non-inferiority), and CUDA Graph capture feasibility demonstrated but system-level speedup precluded by the replicated bottleneck structure.

---

## 3. Results Update — P3 TPOT

**Add new subsection**:

### T9. CUDA Graph Capture and Launch-Overhead Reduction

**Finding**: CUDA Graph capture is feasible with the P1 static-state redesign, and graph replay reduces single-step TPOT by **5.47×** (geometric mean, 95% bootstrap CI [5.35, 5.59], n=50 independent seeds, all seeds PASS).

| Metric | Value |
|--------|-------|
| GPU geometric mean speedup | 5.47× |
| 95% bootstrap CI | [5.35×, 5.59×] |
| CI lower bound vs 1.05 threshold | 5.35× >> 1.05× ✅ |
| Speedup range | 4.28× – 6.62× |
| logit_rel_l2 | 0.0 (exact match) |
| state_finite | true (all seeds) |

**Protocol**: Paired measurement (graph vs eager) from identical post-prefill state, AB/BA randomization, 20 timed iterations per condition, CUDA event timing with warmup, subprocess isolation to prevent memory leak.

**Boundaries**: This is a single-step TPOT measurement. It does not constitute an end-to-end speedup claim. The 5.47× reduction is fully consistent with the replicated two-level bottleneck: host launch/dispatch accounts for ≥45–52% of decode wall, and graph replay eliminates this overhead for the recurrent kernel step. However, weight-streaming stages (MLP + QKV + output-norm + gate, 75–78% of GPU execution) remain unchanged, bounding any system-level gain below ~1.06× per Amdahl's law.

---

## 4. Quality Update

**Current (T8)**:
> On E4 (WikiText NLL 10.79 vs random 10.37; short prompts non-coherent), a pre-registered three-mode quality matrix — LAMBADA full n=5153 (fused 0.0448 / two_pass 0.0448 / reference 0.0450, paired bootstrap CI [−0.06, 0.0]pp — `QUALITY_PARITY_WITHIN_CI`) and natural-text short-context NIAH (needle sentence + question template over natural passages; 1K/2K/4K; 0/50 per cell — floor; 4/9 cells contain duplicate prompts and share the haystack source — near-independent, 47–50 unique per cell, disclosed) — shows **no measurable cross-mode difference, but the evaluand sits at floor, so this is explicitly not evidence of quality non-inferiority**.

**Proposed**:
> On E4 (WikiText NLL 10.79 vs random 10.37; short prompts non-coherent), a pre-registered three-mode quality matrix — LAMBADA full n=5153 (fused 0.0448 / two_pass 0.0448 / reference 0.0450, paired bootstrap CI [−0.058, 0.0]pp — `QUALITY_PARITY_WITHIN_CI`) and natural-text short-context NIAH (needle sentence + question template over natural passages; 1K/2K/4K; 0/50 per cell — floor; 4/9 cells contain duplicate prompts and share the haystack source — near-independent, 47–50 unique per cell, disclosed) — shows **no measurable cross-mode difference, but the evaluand sits at floor, so this is explicitly not evidence of quality non-inferiority**. A separate CUDA Graph capture study (P3) demonstrates exact logit match (rel-L2 = 0.0) and stable 200-step replay, confirming the static-state redesign preserves correctness under graph capture.

---

## 5. Limitations Update

**Current**:
> What we still cannot claim: any NLP task/quality gain (both studied checkpoints sit at quality floor — see T8), any new NLP method or architecture, or any production-serving result.

**Proposed**:
> What we still cannot claim: any NLP task/quality gain (both studied checkpoints sit at quality floor — see T8), any new NLP method or architecture, any production-serving result, or any system-level TPOT improvement from graph capture (P3 single-step speedup of 5.47× is fully absorbed by the replicated two-level bottleneck).

---

## 6. Traceability

| Claim | Artifact | SHA256 |
|-------|----------|--------|
| P3 TPOT speedup 5.47× | `results/phase_ii/p3_tpot/p3_tpot_20261204_211812.json` | `84a640563a5a6326e65056568e9a2ca5a66761595fa699f148fecef15045f588` |
| P3 CI [5.35, 5.59] | Same as above | Same |
| Quality parity LAMBADA | `results/end_to_end/opt_q_lambada_fused_vs_ref_summary.json` | — |
| Quality parity RULER | `results/end_to_end/opt_q_ruler_L*_fused_vs_ref_summary.json` | — |
| Model at floor | `results/quality/quality_full.json` | — |
