# AGENTS.md — submission/artifacts/

**Purpose**: Formal evidence documents and traceability records provided to reviewers.

---

## What This Directory Contains

| File | Claim / Artifact Supported | Source Evidence |
|------|----------------------------|-----------------|
| `E6_EVIDENCE.md` | 1.809× operator speedup | `results/microbench/` |
| `E13_RECURRENT_SHARE.md` | Recurrent kernel share and launch share | Census & profiling traces |
| `E28_P3_P4_EVIDENCE.md` | CUDA Graph TPOT and fused short-conv | Phase II P3/P4 logs |
| `E29_P6_END_TO_END.md` | 4.774× E4 end-to-end decode TPOT | Phase II P6 logs |
| `E31_P6_V5_ALIGNED.md` | Aligned P6-v5 confirmatory test | Phase II P6-v5 JSON |
| `E32_GDN340M_RUNTIME_EVIDENCE.md` | 2.621× GDN-340M decode TPOT | `phase_iii/gdn340m_*.json` |
| `E34_KESTREL_RUNTIME_EVIDENCE.md` | 2.782× Kestrel decode TPOT | `phase_iii/kestrel_*.json` |
| `E36_REAL_REQUEST_EVIDENCE.md` | Exploratory full-request timing | `phase_iii/*_real_request_*.json` |
| `TRACEABILITY_REPORT.md` | Master claim-to-artifact mapping | All audited experiments |

---

## Critical Constraints

1. **Immutable evidentiary link**: Every numeric claim in the paper must resolve to a specific file and row documented here.
2. **Do not modify audited numbers**: Changes to numbers require new experimental runs and signed audit reports.

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
