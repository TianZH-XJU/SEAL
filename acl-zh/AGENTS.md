# AGENTS.md — acl-zh/

**Purpose**: Chinese draft, HTML previews, and translations of the ACL paper.

---

## What This Directory Contains

| Path | Purpose | Key Notes |
|------|---------|-----------|
| `paper-zh.html` / `paper-zh-v1.html` | Full Chinese HTML paper render | Built via `build_zh_v4.py` |
| `paper-zh.pdf` | Rendered Chinese PDF | Exported for human review |
| `audit_*.md` | Audit ledgers for Chinese translation quality | 42 rounds tracked in `paper-new/AUDIT_ROUNDS.md` |
| `ref_map.json` | Cross-language reference and citation mapping | Synchronized with `references.bib` |

---

## Critical Constraints

1. **Terminology consistency**: Keep technical terms aligned with English versions (e.g. StateArena, decode TPOT, fixed-address state arena, CUDA Graph replay).
2. **Do not fabricate results**: Chinese text must mirror the audited quantitative results exactly.

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
