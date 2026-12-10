# AGENTS.md — triadic-gdn-inference/src/reference/

**Purpose**: Oracle references used solely for semantic correctness verification.

---

## What This Directory Contains

| File | Purpose | Key Notes |
|------|---------|-----------|
| `fla_reference.py` | Official Flash-Linear-Attention reference wrapper | Used exclusively as a semantic and numerical correctness oracle |

---

## Critical Constraints

1. **Oracle only**: `fla_reference.py` is never used as a latency or throughput baseline in performance comparisons.
2. **Tolerance check**: Numerical parity against this reference requires relative L2 error below pre-registered thresholds (e.g. $\le 10^{-2}$).

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
