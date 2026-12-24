# AGENTS.md — paper/

**Purpose**: Working copy of the ACL paper. This is NOT the submission-ready copy.

---

## What This Directory Contains

| Path | Purpose | Relation to submission/ |
|------|---------|------------------------|
| `main.tex` | Working LaTeX source | Sync critical changes to `submission/paper/main.tex` |
| `acl.bib` | Working bibliography | Sync to `submission/paper/acl.bib` |
| `ADDITIONAL_RESEARCH_20261202.md` | Additional research notes | Sync to `submission/artifacts/` if referenced |
| `ARTIFACT_DECLARATION.md` | Artifact mapping | Sync to `submission/artifacts/` if changed |
| `figures/` | Working figures (empty) | Final figures go to `submission/paper/` |
| `supplementary/` | Working supplementary (empty) | Final supplementary goes to `submission/` |

---

## Critical Constraints

1. **This is a working copy, not submission-ready** — Always sync changes to `submission/paper/` before considering them final.

2. **Red lines are in `PAPER_DRAFT.md`** — The 8 mandatory red lines govern every claim. Do not weaken them.

3. **Numeric claims must trace to artifacts** — Every number must have a corresponding JSON or log file under `triadic-gdn-inference/results/`.

4. **Bibliography keys must match** — If you rename a bib entry in `acl.bib`, update all `\cite{}` references in `main.tex`.

---

## Sync Checklist

Before compiling the submission:

- [ ] Copy `main.tex` to `submission/paper/main.tex`
- [ ] Copy `acl.bib` to `submission/paper/acl.bib`
- [ ] Copy `ADDITIONAL_RESEARCH_20261202.md` to `submission/artifacts/` if referenced
- [ ] Copy `ARTIFACT_DECLARATION.md` to `submission/artifacts/` if changed
- [ ] Verify all citations resolve: `grep -o "cite{[^}]*}" main.tex | sort -u`
- [ ] Compile PDF in `submission/paper/` and inspect

---

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Editing only `paper/main.tex` | Remember to sync to `submission/paper/main.tex` |
| Breaking citation keys | Run `grep -r "cite{" main.tex` and verify all keys exist in `acl.bib` |
| Changing numeric values without artifact update | All numbers must trace to `triadic-gdn-inference/results/` |
| Introducing new LaTeX packages | Test compilation locally first |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
