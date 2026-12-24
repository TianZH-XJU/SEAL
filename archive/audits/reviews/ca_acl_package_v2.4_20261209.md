# CA Final Package Audit — ACL 2027 v2.4 (2026-12-09)

**Scope**: `submission/` ACL 2027 package at HEAD `9609af5` (working tree clean). Read-only audit; no GPU; independently re-derived every claim in `reviews/package_audit_v2.4_20261209.md`.
**Verdict**: **SIGN** — no blocking defects found. Repository/PDF package is submission-ready.

## 1. Source sync and required formatting

| Check | Evidence | Result |
|---|---|---|
| `paper/main.tex` ≡ `submission/paper/main.tex` | Both SHA256 `AD716D68A5ACE21CE5FD81789C9FD61FDE5E2129DF8E9516C6E077E4199BA430`, 23,074 B | PASS |
| Review mode | `paper/main.tex:4` `\usepackage[review]{acl}` | PASS |
| Required Limitations, before references | `main.tex:224` `\section*{Limitations}`; `main.tex:233` `\bibliography{acl}`; renders on PDF p.6 before References | PASS |
| Abstract length | 224 words by whitespace count (225 from rendered PDF; 230 only if each `×` is read as “times”); all ≤250 | PASS |
| No stray Markdown | No `**`, `##`, code fences, or table pipes in source | PASS |

## 2. Main PDF

| Check | Evidence | Result |
|---|---|---|
| Pages / size / hash | 7 pages, 173,502 B, SHA256 `6BEB560D9A77AB8557AE3FF1E43DDBEADEDD4779C6F93D0FD00639493D10DC6E` | PASS |
| References start page | “References” heading detected on p.6; content ends p.6, total 7 ≤ 8 | PASS |
| Fonts embedded | `pdffonts`: 8/8 fonts `emb=yes`, Type 1 | PASS |
| Line numbers visible | Margin numbers 001–581 present on all pages | PASS |
| Anonymity | Rendered author block “Anonymous ACL submission”; no author/email block in source | PASS |
| PDF metadata | `pdfinfo`: Title empty, Author empty | PASS |

## 3. Compile log and citations

`submission/paper/main.log` (2026-12-09 04:53:15, same timestamp as `main.pdf`; “Output written on main.pdf (7 pages, 173502 bytes)”):

- 0 lines beginning `!`; 0 undefined citations; 0 undefined references; 0 rerun/label warnings; 0 overfull boxes.
- 22 unique cited keys; 27 `acl.bib` entries; **0 missing**. Five uncited entries (`hochreiter1997long`, `vaswani2017attention`, `dao2022flashattention`, `sun2023retnet`, `gu2023mamba`) are harmless.

## 4. Official ACL style

Local `submission/paper/acl.sty` SHA256 `19DFEDDC2C0E448F3926A0BEF048A9DB3F3611B46265B760CAABD7ADA4F361DE`. Downloaded `acl-org/acl-style-files` master `acl.sty` and hashed it: **exact match**. PASS.

## 5. Supplementary protocol

`submission/supplementary/phase_iii_protocol.pdf`: 2 pages, 83,329 B, SHA256 `4CD908157A9577E3F02DF16E0A6F7C400F7CF0830328F8F9979886C73184D1B9`. Log: 0 errors, 0 undefined references, **0 overfull boxes**. PASS.

## 6. E4 metric label

- `paper/main.tex:185` (P6 bullet): “geometric-mean decode TPOT 4.774× [4.603, 4.940] (conventional median 4.834× [4.678, 5.037])”.
- `paper/main.tex:37` (abstract) and `:221` (conclusion): geometric-mean 4.77× [4.60, 4.94].
- Regex search for `median 4.774` / `median 4.77` across both `main.tex` copies: **0 matches**. PASS.

## Non-blocking notes

1. Audit’s “abstract 230 words” is count-method dependent; reproducible standard count is 224 (225 rendered). Limit compliance is unaffected.
2. Tag `v2.4` does not yet exist (latest is `v2.3-phase3-final`); this is release bookkeeping to do after sign-off, not a package defect.
3. Git diff `bc81b96..9609af5` touches only `reviews/package_audit_v2.4_20261209.md`; the audited package is unchanged from v2.4 audit.

**Signed**: CA (code/artifact auditor), 2026-12-09 — **SIGN**.

---

## Addendum — Final pin `5619e29` (2026-12-09)

**Scope**: re-verification after the two precision fixes only. HEAD `5619e29`; package diff vs `9609af5` is the Limitations sentence and the supplementary L128 cell, plus metadata/docs. Read-only re-audit.

| Check | Evidence | Result |
|---|---|---|
| Source sync | `paper/main.tex` ≡ `submission/paper/main.tex`, SHA256 `03F14110682F3E0F0BA8509601124D46C7C3C179F3B0CBC4A2A6515D5309784F`, 23,100 B | PASS |
| Fix 1 — limitations | `main.tex:226` now reads “both quality-checked checkpoints (E4 and GDN-340M) sit at the quality floor”; rendered fragments confirmed in PDF p.6 | PASS |
| Fix 2 — supplement | GDN-340M L128 decode now `2.53–2.66` (U+2013) in `phase_iii_protocol.tex:73` and rendered PDF; stale `2.49–2.66` absent | PASS |
| Main PDF | 7 pages, 173,524 B, SHA256 `22ACA0E4519F01BB78246EECC1FF83C1EF81F1BBD30A1A3B4C626BD9FCA075D5`; References p.6; fonts 8/8 embedded; line numbers visible; author anonymous; Title/Author empty | PASS |
| Compile log | `main.log` (same 05:08:04 timestamp as PDF): 0 errors, 0 undefined cites/refs, 0 warnings; 22 cited keys / 27 bib keys / 0 missing | PASS |
| ACL style | Local `acl.sty` unchanged, SHA256 `19DFEDDC2C0E448F3926A0BEF048A9DB3F3611B46265B760CAABD7ADA4F361DE` (exact upstream master match verified above) | PASS |
| Supplementary PDF | 2 pages, 83,328 B, SHA256 `1CF67CD652E105136973A319828F8FF35D81A34E95FD8EF598444CC987BE5A78`; log 0 errors, 0 overfull boxes | PASS |
| E4 label | Unchanged: geometric-mean 4.774× [4.603, 4.940] and conventional median 4.834× [4.678, 5.037]; zero `median 4.774/4.77` matches | PASS |

No blockers. Both precision fixes are confined to their intended cells and do not disturb page count, citations, fonts, or anonymity.

**Signed**: CA (code/artifact auditor), 2026-12-09 — **SIGN** (final pin `5619e29`).
