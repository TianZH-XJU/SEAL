# EA Final Package Audit — v2.4 (HEAD `9609af5`, 2026-12-09)

**Role**: EA (experiment auditor) · **Mode**: read-only; no GPU; only this report written.
**Scope**: `submission/` at `9609af5` (package content `bc81b96`/`5ad4e9d`), `reviews/package_audit_v2.4_20261209.md`, E31/E32/E34/E35 artifacts, gates, manifests, and supplementary protocol. Post-audit `0cab427` fixes README/artifact-declaration metadata; the Table 3 blocker and PDF hashes are unchanged.

**Verdict: BLOCKED — one exact supplement-only blocker.** The paper PDF and E35 claim pass; the supplementary Table 3 GDN-340M L=128 decode range is not reproducible.

| # | Check | Result |
|---|---|---|
| 1 | ACL 2027 long-paper rule | **PASS** — `pdfinfo`: 7 pages, A4; extracted p.6 has Limitations (l.16) before References (l.52); content ≤6 pages |
| 2 | Every claim traces to signed evidence | **PASS** — P6-v5 `p6_full_v5_20261208_224416.json`: geomean **4.774115** [4.602606, 4.939554]; conventional median recomputed from the 50 per-seed ratios **4.834215** [4.678286, 5.037137]; GDN gate **2.621092** [2.593837, 2.650437]; Kestrel gate **2.781564** [2.748161, 2.817290]; P6 50/50 + 5/5; GDN/Kestrel gates 50/50 + 5/5 |
| 3 | Boundaries | **PASS** — T9 `:186` “reported separately and never pooled; no composition with E4 4.774× or Phase I 1.809×”; two same-family D=256 checkpoints; WP6 prefill caveat at `:191` and Limitations; Kestrel tied embeddings at `:186`/`:112` |
| 4 | Supplementary protocol numbers | **FAIL** — Tables 1–2 confirmatory values and artifact-index hashes match E32/E34/manifests (29/29, 21/21; 16/12, 1/1); Table 3 GDN L=128 range is wrong |
| 5 | Review mode / anonymity / E35 | **PASS** — `\usepackage[review]{acl}`, visible line numbers, anonymous author, empty PDF metadata, no names/emails; E35 CA/EA/DA/RM sign at `25a0752`, NP at `65d5d64`, all **SIGN**; v2.4 delta is review mode + required Limitations + DA-noted geomean relabel, no claim change |

## Exact blocker (supplement only)

`submission/supplementary/phase_iii_protocol.tex:73` (PDF p.2, Table 3), GDN-340M L=128, prints **2.49–2.66**. Source `triadic-gdn-inference/results/phase_iii/gdn340m_amortization_v2_20261209_033520.json` `summary.128.by_n` ratio medians are **2.661198** (N=16), **2.654794** (N=64), **2.528097** (N=128) → **2.53–2.66**. The 2.49 is the L=1024 lower bound (2.491); per-prompt medians would instead give 2.49–2.73, so the printed pair is not a coherent range under either estimator. Table 3’s other GDN/Kestrel rows use the N-median method.

**Fix**: change `2.49--2.66` to `2.53--2.66`, recompile `phase_iii_protocol.pdf`, and update the 83,329 B / `4CD90815...` references. No GPU rerun; no paper or E35 change.

## Non-blocking notes (same pass)

1. `submission/README.md:4-5` at `9609af5` pinned `ccbac4e` and the v1.9 “Final PDF 6 pages, 157,088 B, `14552EA4...`” above the v2.4 7-page metadata; `submission/artifacts/ARTIFACT_DECLARATION.md:4` also pinned `ccbac4e`. **Fixed at `0cab427`.**
2. `submission/artifacts/TRACEABILITY_REPORT.md:97` lists only “4.774x” with no geomean/median label; add the 4.834 row.
3. Limitations `:226` says “both studied checkpoints sit at the quality floor”; with four checkpoints and no Kestrel quality run, name “E4 and GDN-340M” if that is the intended pair.
4. E35 signs pin `25a0752`/`65d5d64`, not `5ad4e9d`; the delta is presentational/corrective, but an administrative re-sign at the upload pin would close the process gap.

**Sign-off**: No EA sign at `9609af5` until Table 3 is corrected and the supplement hash updated. All paper claims, E35 conditions (i)–(viii), and the 7-page ACL 2027 paper pass.

---

## Final re-pin at `5619e29` — Table 3 corrected; EA SIGN

**Pin**: `5619e29be33ff1bf6e580ba3662a870e75dd3908`. Diff vs `9609af5` is the supplementary L128 cell, the Limitations clause, and metadata/docs; `triadic-gdn-inference/` is untouched (no result, manifest, protocol, or script change).

| Re-check | Evidence | Result |
|---|---|---|
| Table 3 fix | `phase_iii_protocol.tex:73` and PDF p.2 now print GDN-340M L128 **2.53–2.66**. Source `gdn340m_amortization_v2_20261209_033520.json` ratios: 2.661198 (N=16), 2.654794 (N=64), 2.528097 (N=128). Stale `2.49–2.66` absent. Other rows re-derived: GDN 512 2.53–2.61, GDN 1024 2.49–2.53, Kestrel 128 2.64–2.71, 512 2.57–2.64, 1024 2.48–2.55 — all match. | **PASS** |
| Supplementary PDF | 2 pages, **83,328 B**, SHA256 `1CF67CD652E105136973A319828F8FF35D81A34E95FD8EF598444CC987BE5A78`; `phase_iii_protocol.log`: 0 errors, `Output written … (2 pages, 83328 bytes)`. | **PASS** |
| Main PDF | 7 pages, **173,524 B**, SHA256 `22ACA0E4519F01BB78246EECC1FF83C1EF81F1BBD30A1A3B4C626BD9FCA075D5`; `main.log`: 0 errors, 0 undefined citations/refs, `Output written … (7 pages, 173524 bytes)`. | **PASS** |
| Limitations / page rule | `main.tex:226` / PDF p.6 line 465 now say “both quality-checked checkpoints (E4 and GDN-340M)”; “both studied” is absent. Limitations (PDF l.451) precedes References (l.476); content ≤6 of 8 pages. | **PASS** |
| Review mode / anonymity / style | `\usepackage[review]{acl}`; visible review line numbers; author anonymous; `pdfinfo` Title/Author empty; no author/affiliation/email identifiers; `acl.sty` SHA256 `19DFEDDC2C0E448F3926A0BEF048A9DB3F3611B46265B760CAABD7ADA4F361DE` = upstream master. | **PASS** |
| Numbers / E35 | Unchanged and re-read: P6-v5 geomean **4.774115** [4.602606, 4.939554], conventional median **4.834215** [4.678286, 5.037137]; GDN **2.621092** [2.593837, 2.650437], median 2.604731; Kestrel **2.781564** [2.748161, 2.817290], median 2.744660; each n=50, 50/50 and 5/5. E35 (i)–(viii) still present at `:186`; no pooling/composition; two D=256 checkpoints only; WP6 caveat at `:191`/Limitations. | **PASS** |
| Source sync | `paper/main.tex` = `submission/paper/main.tex`, SHA256 `03F14110682F3E0F0BA8509601124D46C7C3C179F3B0CBC4A2A6515D5309784F`. | **PASS** |

**LOW (metadata, non-blocking)**: `submission/README.md:4` and `submission/artifacts/ARTIFACT_DECLARATION.md:4` still say `Commit: 9609af5`, while the PDFs are the `5619e29` build. Update to `5619e29` (or label `9609af5` as the package-content base) before upload. No paper, supplement, result, or E35 claim changes.

**EA SIGN** for the v2.4 package at `5619e29`. The Table 3 blocker is closed; the supplement L128 range is reproducible, the two precision fixes are confined to their intended cells, and no paper/E35/numeric defect remains.
