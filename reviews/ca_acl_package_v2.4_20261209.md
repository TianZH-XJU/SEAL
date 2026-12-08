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
