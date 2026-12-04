# AGENTS.md — audit/

**Purpose**: Audit working files — checklists, signed-off verdicts, and intermediate audit artifacts.

---

## What This Directory Contains

| File Pattern | Purpose |
|--------------|---------|
| `*_checklist.md` | Pre-/post-experiment checklists |
| `*_verdict.json` | Machine-readable audit verdicts |
| `*_signoff.md` | Signed-off audit closure documents |
| `ca_*`, `ea_*`, `da_*`, `rm_*`, `plan_*` | Role-specific audit working files |

---

## Critical Constraints

1. **Do not edit signed-off files** — Once an audit file is signed off, it is immutable. Create a new versioned file instead.

2. **Working files are not final** — Files in `audit/` are intermediate. Final signed-off reports go to `reviews/`.

3. **Checklists must be complete** — Every experiment must have a pre-run checklist and a post-run checklist.

4. **Verdicts must be machine-readable** — Use JSON format with explicit `verdict`, `conditions`, and `artifacts` fields.

---

## Audit Workflow

```
audit/
├── ca_*           ← Code/Artifact working files
├── ea_*           ← Experiment working files
├── da_*           ← Data Analyst working files
├── rm_*           ← Red-line Monitor working files
├── plan_*         ← Planning working files
└── *_checklist.md ← Pre/post experiment checklists

reviews/
└── *_audit.md     ← Final signed-off reports (immutable)
```

---

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Confusing `audit/` with `reviews/` | `audit/` = working files; `reviews/` = final signed-off reports |
| Editing signed-off files | Create a new versioned file with date/version suffix |
| Incomplete checklists | Use the standard format: pre-run, during-run, post-run |
| Missing artifact references | Every verdict must cite specific artifact files |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
