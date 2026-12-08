# ACL 2027 Package Audit — v2.4 (2026-12-09)

**Scope**: `submission/` at PDF-build commit `5619e29`; final package commit `9b9c6a3` (tag `v2.4-acl-package`); paper E35 + ACL 2027 review formatting; supplementary Phase III protocol.
**Auditor**: package checklist (scripted + manual); no GPU rerun.
**Verdict**: **PASS (repository/PDF/artifact) + CONDITIONAL external** — all checks pass; five-role package sign complete (CA/EA/DA/RM at `5619e29`, NP at `2e35f25`); three OpenReview actions remain user-side (Responsible NLP checklist, author profiles, service contributor).

---

## 1. Venue rules (verified against official sources)

| Rule | Source | Result |
|---|---|---|
| Long paper: ≤8 pages of content | ACL 2027 CFP / ARR CFP | **PASS**: PDF 7 pages total; References start on page 6, so content ≤6 pages |
| Unlimited references/appendices | ARR CFP | **PASS** |
| Required `Limitations` section, before references | ARR CFP (“missing a limitations section → desk reject”) | **PASS**: `\section*{Limitations}` present; renders on page 6 before References |
| Official ACL style, no modifications | ARR CFP | **PASS**: local `acl.sty` SHA256 `19DFEDDC...F361DE` equals `acl-org/acl-style-files` master |
| Anonymized review | ARR CFP | **PASS**: `\usepackage[review]{acl}`; line numbers visible; author block anonymous; PDF Author/Title empty; no names/emails found |
| Responsible NLP checklist | ARR CFP | **USER ACTION**: must be completed in OpenReview at submission |

## 2. PDF / LaTeX checks

| Check | Evidence | Result |
|---|---|---|
| Pages / size / format | 7 pages, 173,524 B, A4 595.276×841.89 pt | PASS |
| Compile errors | `main.log`: 0 `!`/Emergency stop | PASS |
| Undefined citations/references | 0 in log | PASS |
| Citations resolve | 22 cited keys, 27 bib entries, 0 missing | PASS |
| Labels/refs | 8 labels, 1 ref, 0 undefined | PASS |
| Fonts embedded | `pdffonts`: all Type 1, `emb=yes` | PASS |
| Abstract length | 224 words (230 if × is read as “times”; ≤250) | PASS |
| Figures | 0 `\includegraphics`; empty `figures/` is intentional | PASS |
| Main PDF SHA256 | `22ACA0E4519F01BB78246EECC1FF83C1EF81F1BBD30A1A3B4C626BD9FCA075D5` | — |
| Supplementary PDF | 2 pages, 83,328 B, SHA256 `1CF67CD652E105136973A319828F8FF35D81A34E95FD8EF598444CC987BE5A78` | PASS |

## 3. Metric-label correction (E4 / P6-v5)

- P6-v5 artifact `p6_full_v5_20261208_224416.json` stores the primary as `aggregate.decode_tpot_ratio_vs_baseline.graph_fused_conv.geometric_mean = 4.774115039...` with CI `[4.602606, 4.939554]`.
- Paper now says **geometric-mean** 4.77× and reports the conventional median **4.834× [4.678, 5.037]** in the T9 P6 bullet.
- Phase III labels already say geometric-mean; no pooled/composed number.
- **PASS**: no remaining “median 4.774/4.77” label.

## 4. Artifact / manifest checks

| Check | Evidence | Result |
|---|---|---|
| GDN-340M manifest v4 | 29/29 canonical hashes; 16 quarantine; 12 superseded | PASS |
| Kestrel manifest v1 | 21/21 canonical hashes; 1 quarantine; 1 superseded | PASS |
| Checkpoint SHA GDN-340M | `57845CDE...F65E41551` matches protocol/E32 | PASS |
| Checkpoint SHA Kestrel | `9A4EF958...28C65F52` matches protocol/E34 | PASS |
| E35 five-role signs | CA/EA/DA/RM/NP reports present; signs at `25a0752`/`65d5d64` (pre-v2.4 formatting) | PASS |
| WP5 v6 / WP7 signs | all five reports present | PASS |
| Supplementary protocol | `submission/supplementary/phase_iii_protocol.pdf` 2 pages | PASS |

## 5. Package inventory

```
submission/paper/main.pdf            173,524 B  SHA256 22ACA0E4...
submission/paper/main.tex            23,100 B
submission/paper/acl.bib              8,503 B
submission/paper/acl.sty             11,615 B
submission/supplementary/phase_iii_protocol.pdf  83,328 B  SHA256 1CF67CD6...
submission/supplementary/phase_iii_protocol.tex
submission/artifacts/ARTIFACT_DECLARATION.md
submission/artifacts/TRACEABILITY_REPORT.md
submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md
submission/artifacts/E34_KESTREL_RUNTIME_EVIDENCE.md
submission/README.md
```

- Placeholder URL removed; artifact availability statement is internal to the package.
- `paper/main.tex` and `submission/paper/main.tex` are byte-identical.
- Git tree clean at audit; tags `v2.0`, `v2.1`, `v2.2`, `v2.3` exist; v2.4 tag pending five-role package sign.

## 6. Remaining user-side actions (not repository defects)

1. Complete the ARR **Responsible NLP checklist** in OpenReview (required; cannot be stored in repo).
2. Ensure every author has a complete OpenReview profile (ORCID, affiliation history, DBLP/Anthology where applicable) — ARR 2026+ policy.
3. Nominate a qualified **service contributor** and complete the 48-hour registration (ARR sustainable-reviewing policy).
4. If submitting code/data as supplementary archives, upload anonymized `.zip`/`.tgz`; the current package includes artifact documentation and the protocol PDF, not a code archive.

## 7. Checklist verdict

**Repository/PDF package: PASS.** The paper meets the ACL 2027 long-paper page limit (content ≤6 of 8 pages), includes the required Limitations section, uses the official review template with line numbers, is anonymous, compiles without errors, resolves all citations/references, and carries signed Phase III evidence with 29/29 + 21/21 manifest verification.

**External submission: CONDITIONAL** only on the three OpenReview actions above.

## 8. Post-audit precision fixes (2026-12-09)

EA/RM package review found two precision issues; both were fixed and the PDFs rebuilt:
- Supplementary Table 3: GDN L=128 decode range corrected from `2.49--2.66` to `2.53--2.66` (the 2.49 value belongs to L=1024).
- Paper Limitations: “both studied checkpoints” clarified to “both quality-checked checkpoints (E4 and GDN-340M)”.

Rebuilt hashes: main PDF 7 pages, 173,524 B, SHA256 `22ACA0E4...`; supplementary 2 pages, 83,328 B, SHA256 `1CF67CD6...`. Five-role re-sign at this final pin is required before tagging v2.4.

## 9. Five-role package sign

| Role | Report | Pin | Verdict |
|---|---|---|---|
| CA | `reviews/ca_acl_package_v2.4_20261209.md` | `5619e29` | SIGN |
| EA | `reviews/ea_acl_package_v2.4_20261209.md` | `5619e29` | SIGN |
| DA | `reviews/da_acl_package_v2.4_20261209.md` | `5619e29` | SIGN |
| RM | `reviews/rm_acl_package_v2.4_20261209.md` | `5619e29` | SIGN |
| NP | `reviews/np_acl_package_v2.4_20261209.md` | `2e35f25` | SIGN |

The tag `v2.4-acl-package` is at `9b9c6a3`. External OpenReview actions are unchanged and listed in §6.
