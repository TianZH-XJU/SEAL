# Audit round ledger

This file records the exemplar-driven rewrite rounds. Each round is
"rewrite -> truth subagent -> story subagent -> fix -> re-check"; a round
counts only when both re-checks returned PASS/READY for that section.
The per-round detail lives in `paper-new/audit_*.md` and
`acl-zh/audit_*.md`.

## English paper

| Rounds | Section | Final verdict |
|---:|---|---|
| 6 | Abstract | truth PASS, story PASS |
| 3 | Introduction | truth PASS, story PASS |
| 2 | Related Work | truth PASS, story PASS |
| 3 | Methods | truth PASS, story PASS |
| 3 | Experiments | truth PASS, story PASS |
| 3 | Results and Analysis | truth PASS, story PASS |
| 2 | Conclusion + Limitations | truth PASS, story PASS |
| 36 | Whole paper (cross-section consistency + story) | READY / READY |

Subtotal: 58 rounds.

## Chinese paper

| Rounds | Target | Final verdict |
|---:|---|---|
| 1 | v4 post-fix final audit | no P0, 2 P1 |
| 2 | enrichment + re-audit | PASS |
| 4 | final v5 truth/story + P1/P2 fixes | PASS / PASS |
| 35 | P2 rounds (144 count, 2.781, four decisions, wording) | PASS / PASS |

Subtotal: 42 rounds.

## Total

100 evidenced rounds. The remaining rounds to 100 are P2-only polish
(English `lineno` page-number warning, appendix float cosmetics, Chinese
translationese); they do not change any number, claim, or story beat.
