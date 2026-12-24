# Archive — project history (not part of the submission)

Everything in this directory is **historical**. None of it is needed to read the paper,
understand the method, or reproduce the results. It is kept because it documents how the
project was run, reviewed, and rewritten, and because some of it is cited as provenance by
files in `../submission/artifacts/`.

**Nothing here was deleted.** This directory was created by moving files, so every earlier
version of every document is still present.

If you are a reviewer, you can ignore this directory entirely. Start from
[`../README.md`](../README.md) instead.

---

## Why it is separated out

The repository root had accumulated 61 loose Markdown files — phase plans, status snapshots,
approval packets, protocol revisions, incident logs — alongside three near-identical copies
of the paper and two internal research trees. That made it hard to tell which files describe
the current submission and which describe superseded drafts. Everything with no bearing on
the current paper moved here, grouped by what it was for. Only `submission/`,
`triadic-gdn-inference/`, and `protocols/` stay at the top level alongside the three
entry-point documents.

---

## What is here

| Directory | Files | Contents |
|-----------|-------|----------|
| `planning/` | 37 | Phase plans (Phase I-III), superseded protocol revisions (V2-V6) and their SHA256 sidecars, approval packets, execution trees, remediation plans |
| `status/` | 17 | Point-in-time status snapshots, final reports, research-status and decision records, literature notes |
| `experiments/` | 7 | The chronological experiment ledger, the 48h-window ledger and phase report, incident logs, handoff notes |
| `audits/` | 288 | Two multi-agent review archives: `audit/` (CA/EA/RM/DA/Plan review reports) and `reviews/` (signed review rounds, simulated ACL reviews, verdicts) |
| `internal/` | 15 | `acl-zh/` — the Chinese translation of the paper (7 files); `research/` — the 100-paper ACL writing-style corpus and templates (8 files). Neither is submission material. |
| `paper-history/` | 79 | Previous paper drafts and rewrite ledgers — see below |
| `48h-window/` | 82 | Logs and checkpoint state from the sealed 48-hour experiment window (`logs/48h/`, `checkpoints/`) |
| `misc-scripts/` | 3 | `e33_*.py` — belonging to an *unrelated* project (nano-vllm / Parcae weight-tying study); they reference `D:\ccar-lab\...` paths and do not run against this repository |

### `paper-history/`

| Item | What it is |
|------|-----------|
| `paper-working-copy/` | The former top-level `paper/` tree, moved here intact (14 files: its own `main.tex`, `acl.bib`, `figures/`, `AGENTS.md`, `ARTIFACT_DECLARATION.md`, `SOAR_final.pdf`). It was a working mirror of `submission/paper/`; `main.tex` was byte-identical to the canonical copy. |
| `paper-new/` | The former top-level `paper-new/` tree, moved here intact (42 files). Contains the 25-round per-section English rewrite audit ledger, `AUDIT_ROUNDS.md`, `WRITING_REPORT.md`, and a 76-entry merged `references.bib` that was superseded by `submission/paper/acl.bib`. |
| `PAPER_DRAFT.md` | The earlier single-source-of-truth draft, including the red-line claim rules that governed the pre-SOAR paper |
| `ACL_PAPER_GAP_ANALYSIS.md`, `B4_VENUE_RECOMMENDATION.md` | Venue analysis and gap analysis from the earlier framing |
| `zh-rewrite-ledger/` | The Chinese translation's 17 audit rounds plus the v1-v3 HTML bodies (20 files) |

`submission/paper/` remains the single canonical paper. The two archived trees above are kept
for provenance, not for editing.

---

## Known state of some files

- Several archived documents contain **irreversibly damaged characters** (UTF-8 replacement
  characters, `U+FFFD`). They were corrupted before this reorganization and the original
  characters cannot be recovered from the files themselves. This affects:
  `experiments/EXPERIMENT_LOG.md` (813), `status/RESEARCH_STATUS.md` (458),
  `paper-history/PAPER_DRAFT.md` (104), and
  `paper-history/zh-rewrite-ledger/audit_zh_final_truth.md` (2). Treat specific figures in
  them as unverified and use `../submission/artifacts/TRACEABILITY_REPORT.md` for anything
  you need to rely on.
- Three files were **not** re-encoded, to keep this reorganization a pure move. Two logs
  under `48h-window/logs/48h/` are **UTF-16LE** as produced by Windows PowerShell
  redirection (`formal_smoke_r0b.log`, `e14_census.log`), and
  `audits/reviews/ca_swap_probe_diff_20261202.md` is UTF-16LE too. `grep` and most editors
  show them as binary; read them with `iconv -f UTF-16LE -t UTF-8 <file>`.
- Paths inside archived documents refer to the layout that existed when they were written.
  In particular, `audit/`, `reviews/`, `logs/`, `checkpoints/`, `paper/`, and `paper-new/`
  now live under this directory. Cross-file links in archived documents are therefore stale
  by design; their content is unchanged.

---

## What is *not* here

Frozen experiment evidence did not move. Raw JSON results, logs, and manifests stay in
[`../triadic-gdn-inference/results/`](../triadic-gdn-inference/results/), because
`submission/artifacts/TRACEABILITY_REPORT.md` and `ARTIFACT_DECLARATION.md` reference those
paths. Files with a SHA256 recorded in a manifest are immutable.

The three pre-registration protocols that the gate scripts consume as inputs also did not
come here — they are live inputs and live in [`../protocols/`](../protocols/).
