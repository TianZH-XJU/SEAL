# NP Final Package Audit — v2.4 (2026-12-09)

**Scope**: `submission/` at HEAD `9609af5`; post-audit recheck at `0cab427`. Read-only; no GPU; no PDF rebuild.
**Verdict**: **SIGN (NP, status) at `0cab427`.** Technical package PASS; the five status-doc defects found at `9609af5` were fixed in `0cab427`. The v2.4 tag is still pending EA/RM co-sign.

## 1. Package checks

| Check | Result |
|---|---|
| Main PDF | **PASS**: 7 pages, 173,502 B, SHA256 `6BEB560D9A77AB8557AE3FF1E43DDBEADEDD4779C6F93D0FD00639493D10DC6E`; References start p.6, `Limitations` on p.6 before References; content ≤6 of the 8-page ACL 2027 limit |
| Supplementary PDF | **PASS**: 2 pages, 83,329 B, SHA256 `4CD908157A9577E3F02DF16E0A6F7C400F7CF0830328F8F9979886C73184D1B9` |
| Style / anonymity | **PASS**: `\usepackage[review]{acl}`, line numbers, anonymous author block, PDF Author/Title empty; local `acl.sty` SHA256 `19DFEDDC2C0E448F3926A0BEF048A9DB3F3611B46265B760CAABD7ADA4F361DE` equals official master |
| Compile / citations | **PASS**: 0 errors or undefined citations/refs; 22 cited keys, 27 bib entries; 8 labels, 1 ref; fonts embedded |
| Audit checklist | **PASS**: §§1–3 and §6 reproduce; §4’s E35-sign row and §5’s tag wording were qualified in `0cab427` |
| External actions | **PASS (user-side)**: audit §6 marks the Responsible NLP checklist, author profiles, service contributor, optional archive as USER ACTION |

`paper/main.tex` and `submission/paper/main.tex` are byte-identical (SHA256 `AD716D68A5ACE21CE5FD81789C9FD61FDE5E2129DF8E9516C6E077E4199BA430`, 23,074 B). E35/WP5 v6/WP7 five-role reports are present; GDN manifest v4 is 29/29 + 16 quarantine + 12 superseded; Kestrel v1 is 21/21 + 1 + 1.

## 2. Status-doc fixes (found at `9609af5`, applied at `0cab427`)

At `9609af5`, three of the four status/version documents were stale:

- `submission/README.md:121` still said 158,418 B / `BAA7712A`; `:5` called the v1.9 PDF the “Final PDF”; `:4` cited `ccbac4e`; `:7`/`:127` lacked the supplementary size/hash.
- `FINAL_STATUS.md:67` still called the v1.9 PDF final; `:3` lacked the supplementary size/hash.
- `ARTIFACT_DECLARATION.md:3-4` was v1.9 / `ccbac4e`, with no package-PDF metadata.

`0cab427` applies all five fixes plus the audit wording. Verified at `README.md:4/:5/:7/:121/:127`, `FINAL_STATUS.md:3/:67-68`, `TRACEABILITY_REPORT.md:4`, `ARTIFACT_DECLARATION.md:3-5`: all cite 7 pages / 173,502 / `6BEB560D` and 2 pages / 83,329 / `4CD90815`. No current-text 158,418 / `BAA7712A` remains (`README.md:128` is the legitimate v2.2 history).

“Not in paper” wording is **PASS**: the only instances are `ARTIFACT_DECLARATION.md:73/:246` and `TRACEABILITY_REPORT.md:182` for E30, which is correctly exploratory and not a paper claim.

## 3. Tag / five-role status

- No `v2.4` tag exists; latest is `v2.3-phase3-final`.
- The v2.4 paper delta (`5ad4e9d`) changes the P6-v5 label from “median 4.774” to “geometric-mean 4.774 (conventional median 4.834)” in the abstract, T9 and conclusion, and adds the Limitations section. This is a semantic correction, not a byte-only reformat.
- E35 final signs at `25a0752`/`65d5d64` predate that delta. CA and DA package reports (untracked at this write) sign at `9609af5`; this NP report signs the doc-only `0cab427` delta; EA/RM are not yet in the record at this write. Do not tag until all five are at a common pin.

## 4. NP sign and next steps

**NP SIGN (planning/status) for v2.4 at `0cab427`.** This signs status/doc consistency only; it does not create the tag. `0cab427` is doc-only: `main.tex`, both PDFs, results, manifests and signed reports are unchanged; PDF hashes re-verified (7 pages / 173,502 / `6BEB560D`; 2 pages / 83,329 / `4CD90815`).

User-side: (1) tag `v2.4` after EA/RM co-sign; (2) upload `submission/paper/main.pdf` and `submission/supplementary/phase_iii_protocol.pdf`; (3) complete the Responsible NLP checklist in OpenReview (draft tracked at `submission/artifacts/RESPONSIBLE_NLP_CHECKLIST.md`); (4) complete all author profiles; (5) register the service contributor within 48 hours.

**Overall**: repository/PDF/artifact checks PASS; status-doc consistency PASS at `0cab427`; v2.4 tag pending EA/RM only. No numeric, artifact, or PDF defect.
