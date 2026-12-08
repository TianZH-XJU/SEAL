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

---

## 5. Re-pin at `5619e29` — DOC FIX (NP sign withheld)

**Pin**: `5619e29be33ff1bf6e580ba3662a870e75dd3908` (HEAD). Rechecked the status/package docs after the precision rebuild.

**Verified PASS** — current PDF metadata is consistent in `submission/README.md:7/:121/:127`, `FINAL_STATUS.md:3/:8/:68`, `submission/artifacts/ARTIFACT_DECLARATION.md:5`, and `submission/artifacts/TRACEABILITY_REPORT.md:4`: main **7 pages / 173,524 B / `22ACA0E4...`**; supplementary **2 pages / 83,328 B / `1CF67CD6...`**. No current old-PDF references (`6BEB560D`, `4CD90815`, `173,502`, `83,329`) remain. The precision delta is limited to the supplement Table 3 GDN L=128 range (`2.49--2.66` -> `2.53--2.66`, supported by `gdn340m_amortization_v2_20261209_033520.json` `summary.128.by_n` 2.661198 / 2.654794 / 2.528097) and the Limitations wording (“both quality-checked checkpoints (E4 and GDN-340M)”); no numeric claim changed.

**Exact doc fix (2 lines) before NP sign**:

1. `submission/README.md:4` — change `**Commit**: 9609af5 (pre-tag v2.4)` to `**Commit**: 5619e29 (pre-tag v2.4)`.
2. `submission/artifacts/ARTIFACT_DECLARATION.md:4` — change `**Commit**: 9609af5` to `**Commit**: 5619e29`.

Reason: `5619e29` changes `submission/paper/main.tex` and `submission/supplementary/phase_iii_protocol.tex` and rebuilds both PDFs; a `9609af5` package-commit header no longer identifies the final package bytes. No numeric/artifact change and no rerun required.

Optional LOW: `reviews/package_audit_v2.4_20261209.md:3` retains the original audit scope `bc81b96`; its §8 addendum records the final `5619e29` pin, so this is historical, not a current metadata contradiction.

**Verdict: DOC FIX — no NP SIGN at `5619e29` until the two commit fields are updated.** Technical package, precision fixes, and PDF metadata otherwise PASS.

---

## 6. Re-pin at `0e45f58` — one remaining audit-record value (NP sign withheld)

**Pin**: `0e45f58d289596a9d047e8cbf755b5720667a1a7` (HEAD). The §5 commit fixes are applied: `submission/README.md:4` and `submission/artifacts/ARTIFACT_DECLARATION.md:4` now say `Commit: 5619e29` (PDF build). The package audit’s full hashes now match the PDFs: `22ACA0E4519F01BB78246EECC1FF83C1EF81F1BBD30A1A3B4C626BD9FCA075D5` and `1CF67CD652E105136973A319828F8FF35D81A34E95FD8EF598444CC987BE5A78`.

Re-verified at this pin: main PDF **7 pages / 173,524 B**; supplementary **2 pages / 83,328 B**; README/FINAL/TRACEABILITY/ARTIFACT_DECLARATION all cite those values; no `173,502`, `6BEB560D`, `83,329`, or `4CD90815` in current non-review text (`README.md:128` is the legitimate v2.2 history); no `v2.4` tag exists (latest `v2.3-phase3-final`); the Responsible NLP checklist draft is present (`submission/artifacts/RESPONSIBLE_NLP_CHECKLIST.md`, 4,870 B) and closes with the OpenReview-transfer action.

**Remaining exact fix** — `reviews/package_audit_v2.4_20261209.md:58`:

- Change `submission/paper/main.tex            23,074 B` to `submission/paper/main.tex            23,100 B` (only the size token changes).

Reason: 23,074 B is the `9609af5` source size; the `5619e29` Limitations edit adds 26 bytes, and both `paper/main.tex` and `submission/paper/main.tex` now measure **23,100 B** (SHA256 `03F14110682F3E0F0BA8509601124D46C7C3C179F3B0CBC4A2A6515D5309784F`, byte-identical). CA `:64`, EA `:45`, and DA `:91` already cite 23,100 B; §5’s other inventory rows reproduce.

**Verdict: NP sign withheld on this one doc-only value.** No PDF rebuild, no result/manifest/checkpoint change; CA/EA/DA/RM are signed at `5619e29`. After `23,074` -> `23,100`, NP can append **SIGN** at the doc-stable pin.

---

## 7. Final sign at `2e35f25` — NP SIGN

**Pin**: `2e35f250c012271f92b0463cd33aa3f804fa635b` (HEAD). Diff vs `0e45f58` is the one-line audit inventory fix (`reviews/package_audit_v2.4_20261209.md:58`: `23,074 B` -> `23,100 B`) plus the append-only DA §9 / NP §6 review sections; package files are unchanged. Working tree clean at audit start.

| Check | Evidence | Result |
|---|---|---|
| Status metadata | `submission/README.md:7/:121/:127`, `FINAL_STATUS.md:3/:8/:68`, `submission/artifacts/TRACEABILITY_REPORT.md:4`, `submission/artifacts/ARTIFACT_DECLARATION.md:5` all cite main **7 pages / 173,524 B / `22ACA0E4...`** and supplementary **2 pages / 83,328 B / `1CF67CD6...`** (TRACE cites size/hash; page counts verified from `pdfinfo`) | PASS |
| No stale values | No `173,502`, `6BEB560D`, `83,329`, or `4CD90815` in current non-review docs; `README.md:128` is the legitimate v2.2 `158,418` / `BAA7712A` history | PASS |
| Commit pins | `submission/README.md:4` and `submission/artifacts/ARTIFACT_DECLARATION.md:4` = `5619e29` (PDF build) | PASS |
| Package audit | `:32/:33` full hashes match the PDFs; `:58` now `23,100 B`; no stale inventory rows | PASS |
| PDFs | `pdfinfo`: 7 pages, 173,524 B, A4; 2 pages, 83,328 B. SHA256 `22ACA0E4519F01BB78246EECC1FF83C1EF81F1BBD30A1A3B4C626BD9FCA075D5` / `1CF67CD652E105136973A319828F8FF35D81A34E95FD8EF598444CC987BE5A78`; `main.log:983` and `phase_iii_protocol.log:532` match | PASS |
| Source sync | `paper/main.tex` ≡ `submission/paper/main.tex`, SHA256 `03F14110682F3E0F0BA8509601124D46C7C3C179F3B0CBC4A2A6515D5309784F`, 23,100 B | PASS |
| Rendered content | PDF p.6 “both quality-checked checkpoints (E4 and GDN-340M)”; supplement p.2 Table 3 L128 `2.53–2.66`; stale `2.49–2.66` absent | PASS |
| Tag | No `v2.4` tag; latest `v2.3-phase3-final` | PENDING (user-side) |
| Responsible NLP checklist | `submission/artifacts/RESPONSIBLE_NLP_CHECKLIST.md` present (4,870 B), A1–E1 draft, closes with the OpenReview-transfer action | PASS |

**Five-role status**: CA/EA/DA/RM are signed at `5619e29`; NP signs the doc-only delta at `2e35f25`. The v2.4 tag is now unblocked on the audit side and remains user-side; create it at `2e35f25` (or the final doc commit). No numeric, artifact, checkpoint, or PDF change.

**Overall**: **NP SIGN (planning/status) for v2.4 at `2e35f25`.** All enumerated checks pass. Remaining actions are external: transfer the Responsible NLP checklist answers into OpenReview, complete all author profiles, and register the service contributor within 48 hours.
