# AGENTS.md — reviews/

**Purpose**: Five-role audit reports. Each file is a signed-off audit record for a specific experiment or review.

---

## What This Directory Contains

| File Pattern | Role | Purpose |
|--------------|------|---------|
| `*code*` | CA (Code/Artifact Auditor) | Code correctness, artifact integrity, traceability |
| `*experiment*` | EA (Experiment Auditor) | Experimental protocol, exit codes, run IDs |
| `*data*` | DA (Data Analyst) | Numeric claims, statistical methods, CI verification |
| `*topic*` | RM (Red-line / Topic Monitor) | Red-line violations, scope creep, claim strength |
| `*plan*` | Plan (Planning Auditor) | Status accuracy, metadata, roadmap consistency |

---

## Critical Constraints

1. **Do not edit signed-off audit reports** — Once an audit report is written, it is immutable. If corrections are needed, write a new follow-up report.

2. **Audit reports reference artifacts** — Each report must cite specific files under `triadic-gdn-inference/results/`. Verify those files exist and have not changed since the audit.

3. **Five-role chain is mandatory** — Every experiment needs CA → EA → RM → DA → Plan sign-off. Missing any role means the experiment is not audited.

4. **Filenames should be descriptive** — Use patterns like `{experiment}_{role}_audit.md` or `{experiment}_{role}_review.md`.

---

## Creating a New Audit Report

When writing a new audit report, include:

1. **Verdict** — PASS / CONDITIONAL PASS / FAIL
2. **Scope** — What was audited (files, experiments, time range)
3. **Findings** — Numbered list of issues by severity (HIGH/MEDIUM/LOW)
4. **Evidence** — Specific file paths, line numbers, hash values
5. **Recommendations** — Actionable fixes with priority
6. **Overall** — Final verdict with conditions

---

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Editing old audit reports | Write a new follow-up report with date/version |
| Missing artifact references | Every claim must cite a specific file path |
| Weak findings | Be specific: include file paths, line numbers, hash values |
| Skipping roles | All five roles must sign off; no exceptions |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
