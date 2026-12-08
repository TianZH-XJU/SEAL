# NP Final Package Audit — v2.4 (2026-12-09)

**Scope**: `submission/` at HEAD `9609af5`; ACL 2027 review PDF, supplementary protocol, package/status docs. Read-only; no GPU; no PDF rebuild.
**Verdict**: **DOC FIX — NP SIGN WITHHELD at `9609af5`.** The technical package is submittable; three of the four status/version documents are not yet consistent with the v2.4 PDF, and v2.4 has no post-formatting five-role sign. Apply the exact edits in §4, then NP can sign.

---

## 1. Independent checks

| Check | Result |
|---|---|
| `submission/paper/main.pdf` | **PASS**: 7 pages, 173,502 B, A4 595.276×841.89 pt, SHA256 `6BEB560D9A77AB8557AE3FF1E43DDBEADEDD4779C6F93D0FD00639493D10DC6E` |
| `submission/supplementary/phase_iii_protocol.pdf` | **PASS**: 2 pages, 83,329 B, SHA256 `4CD908157A9577E3F02DF16E0A6F7C400F7CF0830328F8F9979886C73184D1B9` |
| Page-limit evidence | **PASS**: References start on p. 6; `Limitations` renders on p. 6 before References; content ≤6 of the 8-page ACL 2027 limit |
| Anonymous review | **PASS**: `\usepackage[review]{acl}`; PDF Author/Title empty; author block “Anonymous ACL Submission”; line numbers present; no names/emails in `main.tex` |
| Official style | **PASS**: local `acl.sty` SHA256 `19DFEDDC2C0E448F3926A0BEF048A9DB3F3611B46265B760CAABD7ADA4F361DE` equals `acl-org/acl-style-files` master (`11,615 B`) |
| Compile / citations | **PASS**: 0 errors, 0 undefined citations/refs; 22 cited keys, 27 bib entries; 8 labels, 1 ref; fonts embedded |
| E35/WP5 v6/WP7 signs | **PASS as history**: CA/EA/DA/RM/NP reports present; E35 final signs at `25a0752`/`65d5d64`; GDN manifest v4 29/29 + 16 quarantine + 12 superseded; Kestrel v1 21/21 + 1 + 1 |
| ACL 2027 rules cited | **PASS**: `package_audit_v2.4_20261209.md` §1 cites the 8-page limit, required Limitations, review/anonymity, official `acl.sty` |
| External OpenReview actions | **PASS (user-side)**: audit §6 clearly marks checklist, profiles, service contributor, optional archive as USER ACTION |
| Audit checklist accuracy | **PASS except tag wording**: §§1–3 and §6 reproduce; §4’s E35-sign row and §5’s “pending this audit” need the pre-v2.4 qualification in §3 below |

`paper/main.tex` and `submission/paper/main.tex` are byte-identical (SHA256 `AD716D68A5ACE21CE5FD81789C9FD61FDE5E2129DF8E9516C6E077E4199BA430`, 23,074 B). The package audit’s §§1–4 technical findings reproduce; its §4 “E35 five-role signs” line is true only for the pre-v2.4 paper (§3 below).

## 2. Current-metadata matrix (task condition 2)

| Document | 7 pages / 173,502 / `6BEB560D` | Supp. 83,329 / `4CD90815` | Stale text |
|---|---|---|---|
| `submission/README.md` | Yes at `:7`, `:127` | **No** at `:7`, `:127` | **`:121` 158,418 / `BAA7712A`**; `:5` “Final PDF 6 pages / 157,088” |
| `FINAL_STATUS.md` | Yes at `:3`, `:8` | Yes at `:8`; `:3` says only “2 pages” | **`:67` 6 pages / 157,088 / `14552EA4`** |
| `submission/artifacts/TRACEABILITY_REPORT.md` | Yes at `:4` | Yes at `:4` | None |
| `submission/artifacts/ARTIFACT_DECLARATION.md` | **No** | **No** | **`:3-4` Version v1.9 / Commit `ccbac4e`** |

The only remaining current-text `158,418`/`BAA7712A` is `submission/README.md:121`; `README.md:128` is the legitimate v2.2 version-history entry and may stay.

## 3. v2.4 tag / five-role status (task condition 4)

- No `v2.4` tag exists; existing tags are `v2.0-phase3-gdn340m` … `v2.3-phase3-final`.
- The v2.4 paper delta (`5ad4e9d`, 11+/7- in `main.tex`) changes the P6-v5 label from “median 4.774” to “geometric-mean 4.774 (conventional median 4.834)” in the abstract, T9 and conclusion, and adds the required Limitations section. This is a semantic correction, not a byte-only reformat.
- All E35 final signs predate that delta (`25a0752`/`65d5d64`). No CA/EA/DA/RM report exists for v2.4/`9609af5`; the package audit is a checklist, not a five-role sign.
- Therefore the tag is **pending five-role sign**, not merely “pending this audit” as `reviews/package_audit_v2.4_20261209.md:72` says. Do not tag until CA/EA/DA/RM re-sign the post-formatting paper and NP signs the clean tree.

“Not in paper” wording is **PASS**: the only instances are `ARTIFACT_DECLARATION.md:73/:246` and `TRACEABILITY_REPORT.md:182` for E30, which is correctly exploratory and not a paper claim; no stale Phase III “not in paper” text remains.

## 4. Exact doc fixes (apply before NP sign)

1. **`submission/README.md:121` (HIGH)** — replace the sentence `PDF draft: 7 pages, 158,418 B, SHA256 BAA7712A...` with: PDF: 7 pages, 173,502 B, SHA256 `6BEB560D...`; supplementary 2 pages, 83,329 B, SHA256 `4CD90815...`.
2. **`submission/README.md:5` (MEDIUM)** — change `Final PDF 6 pages, 157,088 B, SHA256 14552EA4...` to `v1.9 submitted PDF: 6 pages, 157,088 B, SHA256 14552EA4...`; change `:4` commit `ccbac4e` to `9609af5` (pre-tag v2.4).
3. **`submission/README.md:7` and `:127` (MEDIUM)** — after “supplementary ... 2 pages” add `, 83,329 B, SHA256 4CD90815...` so both current and version-history entries carry the supplementary hash.
4. **`FINAL_STATUS.md:3` (LOW)** — after “supplementary 2 pages” add `, 83,329 B, SHA256 4CD90815...`. **`:67` (MEDIUM)** — replace the stale `Final PDF ... (6 pages, 157,088 B, 14552EA4...)` with the v2.4 PDF/supplementary pair, or label it `v1.9 submitted PDF` and add the v2.4 line.
5. **`submission/artifacts/ARTIFACT_DECLARATION.md:3-4` (MEDIUM)** — change `Version: v1.9 (2026-12-08)` / `Commit: ccbac4e` to `Version: v2.4 (2026-12-09)` / `Commit: 9609af5`, and add under the header: `Package PDF: 7 pages, 173,502 B, SHA256 6BEB560D...; supplementary 2 pages, 83,329 B, SHA256 4CD90815...`.
6. **`reviews/package_audit_v2.4_20261209.md:72` (LOW, follow-up note only)** — replace “v2.4 tag pending this audit” with “v2.4 tag pending five-role package sign”; qualify §4’s E35 row as signs at `25a0752`/`65d5d64`, pre-v2.4.

No PDF rebuild is required: the edits are Markdown metadata only. After them, re-check `git status` is clean except this report (and decide on the untracked checklist draft).

## 5. Sign condition and next steps

**NP SIGN condition**: fixes 1–5 applied without touching `main.tex`, `main.pdf`, the supplementary PDF, results, manifests, or signed reports; fix 6 recorded as an audit follow-up. NP then signs v2.4 status consistency. The v2.4 tag remains blocked until CA, EA, DA and RM sign the post-formatting paper at the same clean pin.

**User-side submission sequence** (unchanged): (1) tag v2.4 only after the five-role sign; (2) upload `submission/paper/main.pdf` (7 pages, 173,502 B, `6BEB560D...`) and `submission/supplementary/phase_iii_protocol.pdf` (2 pages, 83,329 B, `4CD90815...`); (3) complete the Responsible NLP checklist in OpenReview; (4) complete every author’s OpenReview profile; (5) nominate and register the service contributor within 48 hours. Items 3–5 are user-side OpenReview actions and cannot be completed by a repo edit. An untracked draft `submission/artifacts/RESPONSIBLE_NLP_CHECKLIST.md` is present in the working tree; commit it only if it is intended to ship, and still transfer the answers to the OpenReview form.

**Overall**: repository/PDF/artifact checks PASS; status-doc consistency FAIL on the five exact edits above; v2.4 tag correctly pending five-role sign. This is a doc-fix withhold, not a numeric, artifact, or PDF defect.
