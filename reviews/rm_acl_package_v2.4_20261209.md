# RM Final Package Audit — ACL 2027 v2.4 (HEAD `9609af5`)

**Role**: RM (red-line / claim boundary) · **Date**: 2026-12-09 · **Pin**: `9609af5867e609b6d90756b201cb64cda98ed038`
**Scope**: `submission/paper/main.tex` + `main.pdf` (v2.4 review-mode build), `submission/supplementary/phase_iii_protocol.pdf`, and the E35/P6 paper claims. Read-only; no GPU; only this report written.

**Verdict: SIGN.** All six checks pass at `9609af5`. One LOW wording note below; no red-line issue.

## Six Checks

| # | Check | Evidence | Result |
|---|---|---|---|
| 1 | E35 conditions after review-mode / Limitations / metric-label edits | E35 (i)–(viii) all still present: `main.tex:37` “each five-role signed”; `:186` separately frozen protocols, 50/50, full-state 5/5, scope (`batch=1`, 16-token, aligned 127+1, 6 pre-timed/static, RTX 3050 Ti, FP32), tied Kestrel, two-checkpoint limit, no composition; `:189` no Phase I/E7 composition; `:191` exploratory GDN-340M WP6 prefill caveat. Five-role E35 chain complete: `reviews/{ca,ea,da,rm,np}_phase_iii_e35_20261209.md` (NP SIGN at `65d5d64`); the later v2.4 review-mode/Limitations/label edits do not alter E35 numbers or scope. New `Limitations` (`:224–226`) contains no new result number, experiment, or method; its WP6 and quality-floor statements condense the existing `PAPER_DRAFT.md` T8/E21 and WP6 text. | **PASS** |
| 2 | E4 label correction factual; no number changed | `p6_full_v5_20261208_224416.json` → `aggregate…graph_fused_conv.geometric_mean = 4.774115039357…`, CI `[4.602606, 4.939554]`. Paper now says geometric-mean 4.774 at `:185`; abstract `:37` and conclusion `:221` say geometric-mean 4.77. Conventional median recomputed from the 50 per-seed `decode_wall_ms_per_token` ratios with `random.Random(20261205)`: **4.834215 [4.678286, 5.037137]**, matching the added `4.834 [4.678, 5.037]` at `:185`. 4.774 and its CI are unchanged; no “median 4.774” remains. | **PASS** |
| 3 | Page limit; Limitations before References | `pdfinfo`: **7 pages**, 173,502 B, A4. `pdftotext` p.6: **Limitations** at review line 451; **Acknowledgments** 471; **References** 476. Content ends p.6 before References, so content ≤6 of 8 pages. | **PASS** |
| 4 | Anonymity / review mode / official style | `pdfinfo`: Title and Author empty; no author/affiliation/email identifiers in `pdftotext` (only cited authors); review line numbers visible (001…); `\usepackage[review]{acl}` at `main.tex:4`; `submission/paper/acl.sty` SHA256 `19DFEDDC2C0E448F3926A0BEF048A9DB3F3611B46265B760CAABD7ADA4F361DE` equals `acl-org/acl-style-files` master (11,615 B). Supplementary PDF also 2 pages, metadata empty, anonymous. | **PASS** |
| 5 | No composition; two same-family checkpoints only; Direction C stopped | `main.tex:186` “Results are reported separately and never pooled; no composition with E4 4.774× or Phase I 1.809×”; `:189` P6 ratio never composed with 1.809×/E7. No numeric-product pattern (`a×b`) in the PDF; GDN 2.621× and Kestrel 2.782× are separate clauses. Phase III claim is limited to “two real same-family D=256 checkpoints”; Limitations repeats the family/hardware limit. No Direction C or own-INT8 result claim (INT8 appears only in related work); `FINAL_STATUS.md:8` records Direction C **STOPPED** at the logit-drift gate. | **PASS** |
| 6 | Remaining OpenReview actions external | `reviews/package_audit_v2.4_20261209.md` §6 labels the Responsible NLP checklist, author profiles, and service contributor as **USER ACTION**; `submission/artifacts/RESPONSIBLE_NLP_CHECKLIST.md:45` says “Remaining user action”. `main.tex`/`main.pdf` contain no OpenReview/checklist/profile claim. | **PASS** |

## LOW Note (non-blocking)

- `main.tex:226` “both studied checkpoints sit at the quality floor” is supported by `PAPER_DRAFT.md:105` T8 and E21 for **E4 + GDN-340M**, but the adjacent sentence is about the two D=256 checkpoints, so it can be misread as including Kestrel, for which no quality/NLL measurement exists. Suggest “both quality-checked checkpoints (E4 and GDN-340M)” in camera-ready. This is a wording ambiguity, not a new result or red-line breach; no numeric/artifact change required.

## Package Hashes

- `submission/paper/main.pdf` — `6BEB560D9A77AB8557AE3FF1E43DDBEADEDD4779C6F93D0FD00639493D10DC6E`
- `submission/paper/main.tex` — `AD716D68A5ACE21CE5FD81789C9FD61FDE5E2129DF8E9516C6E077E4199BA430` (byte-identical to `paper/main.tex`)
- `submission/supplementary/phase_iii_protocol.pdf` — `4CD908157A9577E3F02DF16E0A6F7C400F7CF0830328F8F9979886C73184D1B9`

## Sign-Off

**RM SIGN** for the ACL 2027 v2.4 package at `9609af5`. E35 remains active and its (i)–(viii) conditions hold; the E4 metric label is corrected without changing the number; page layout, anonymity, official style, no-composition, two-checkpoint scope, and Direction C closure all verify. The only note is the LOW antecedent wording above; it does not affect any claim, number, or red line.
