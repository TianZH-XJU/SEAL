# CA Final Audit — Phase III Paper Integration / E35

**Role**: CA (code/artifact auditor)  
**Date**: 2026-12-09  
**Pin**: `1976c44d2a998cb322ba649b0e839637054a8478`  
**Mode**: read-only; no GPU; only this report written. Concurrent untracked `reviews/rm_phase_iii_e35_20261209.md` and `submission/paper/all.txt` are outside this verdict.

**Verdict: WITHHOLD (CA) — exact red-line blocker at `paper/main.tex:187` (and byte-identical `submission/paper/main.tex:187`).**

| # | Check | Result |
|---|---|---|
| 1 | Copies, abstract, sections | **PASS** — both `main.tex` are 22,071 B, SHA256 `b815e565e2799c55…` (byte-identical). Abstract is **230** words by em-dash-separated count (224 whitespace tokens; six `---` breaks make 230). T9 P6 D=256 bullet `:187`; post-T9 paragraphs `:190-192`; Discussion `:194` and limitations `:197`; Conclusion `:219`. LaTeX structure is balanced and compiles. |
| 2 | Numbers vs E32/E34/E31 | **PASS** — GDN-340M `2.621092 [2.593837, 2.650437]`, median `2.604731 [2.564496, 2.641127]`; Kestrel `2.781564 [2.748161, 2.817290]`, median `2.744660 [2.703641, 2.806248]`; E4 `4.774115 [4.602606, 4.939554]`, decomposition `4.336/1.058/1.041`, total-loop `3.824`, all unchanged; `1.809`, `1.032653`, `1.026383` unchanged. Gates: GDN v6, Kestrel WP5, and P6 v5 are all `SYSTEM_GATE_SUPPORTED`. |
| 3 | Scope, no pooling/composition | **FAIL (blocker)** — the Phase III bullet says two same-family D=256 checkpoints, tied embeddings + independent checkpoint, 16-token greedy, 6 pre-timed steps + static input, aligned 127+1, RTX 3050 Ti, “never pooled”, no composition with E4 4.774 or Phase I 1.809, and the prefill caveat is present. But it **omits `batch=1` and `FP32 adapter contract`**, both required by E35 (iv). `batch=1` occurs only in E4 clauses (`:38`, `:186`, `:222`); `FP32`/`float32` occurs nowhere; `:186` explicitly says E4 is BF16, so the dtype of the D=256 claim is ambiguous. |
| 4 | E35 amendment / red line #8 | **PASS pending the row-3 text fix** — `PAPER_DRAFT.md:7` values match the gates and its (i)–(iii), (v)–(viii) match the paper; condition (iv) is not satisfied by the paper text. The amendment is correctly marked inert until CA/EA/DA/RM/NP sign. Red line #8 (`PAPER_DRAFT.md:9`) now admits the E35 Phase III results with their own pre-registration/five-role chain. Low: the same block’s #1 still cites only E28, and `:5` still says “P6 gate pending sign-off” (stale). |
| 5 | PDF and compile logs | **PASS** — `submission/paper/main.pdf` is **7 pages, 158,674 B**, SHA256 `5a860d0cfef95d07898436b15a9bad27878ade58355be4c6cdff9791ebcd9c25` (matches `5A860D0C…`); `main.log:982` says “Output written … (7 pages, 158674 bytes)”; no LaTeX errors (the PowerShell `NativeCommandError` is MiKTeX’s update notice on stderr; `main.blg` has zero warnings). |

**Required fix (text only; no rerun):** add the missing scope to `paper/main.tex:187` and `submission/paper/main.tex:187`, e.g. `…, batch=1, 16-token greedy decode, aligned 127-token prefill + 128th prompt token first decode, RTX 3050 Ti 4GB, FP32 adapter contract.` This satisfies E35 (iv) and removes the BF16 ambiguity created by `:186`.

**Secondary text fix:** `paper/main.tex:171` uses Markdown bold (`**three**`, `**not**`), which renders literally in the PDF (page 3). Use `\textbf{three}` / `\textbf{not}`. This is a presentation defect, not the red-line blocker, but should be fixed before submission.

**Status:** no five-role E35 sign set exists at this pin; E35 remains inert and no CA sign is given for paper integration at `1976c44`.

---

## Re-audit at `4a7f699` — **SIGN (CA)**

**Pin**: `4a7f69978da6cd7998ee4d11905e46b46fe04092` (`main`); working tree clean at audit start (concurrent role re-audits are outside this verdict). **Verdict: SIGN (CA) for E35 paper integration.** The `1976c44` WITHHOLD above is superseded by the E35 (iv) text fix in `6f10cc1`/`dfe3fd0`/`4a7f699`; no numeric, gate, manifest, or artifact change occurred.

| # | Check | Result |
|---|---|---|
| 1 | Copies, abstract, sections | **PASS** — both `main.tex` are 22,136 B, SHA256 `70723d383886d222…` (byte-identical). Abstract remains **230** words (224 whitespace tokens; six `---` breaks). T9 P6 D=256 bullet `:187` now includes `batch=1, FP32 adapter contract`; post-T9 `:192` says “exploratory GDN-340M WP6 measurements”; Discussion `:194`, limitations `:197`, Conclusion `:219` all present; LaTeX structure compiles cleanly. |
| 2 | Numbers vs E32/E34/E31 | **PASS** — GDN-340M `2.621092 [2.593837, 2.650437]`, median `2.604731 [2.564496, 2.641127]`; Kestrel `2.781564 [2.748161, 2.817290]`, median `2.744660 [2.703641, 2.806248]`; E4 `4.774115 [4.602606, 4.939554]`, decomposition `4.336/1.058/1.041`, total-loop `3.824`; `1.809`, `1.032653`, `1.026383` unchanged. GDN v6, Kestrel WP5, and P6 v5 gates remain `SYSTEM_GATE_SUPPORTED`; both full-state summaries are 5/5 with rel-L2 0.0. |
| 3 | E35 (i)–(viii) scope | **PASS** — two same-family D=256 checkpoints, reported separately and never pooled; no composition with E4 4.774 or Phase I 1.809; Kestrel tied embeddings + independent checkpoint disclosed; 50/50 correctness and 5/5 full-state at steps 1/2/4/8/16; batch=1, 16-token greedy, aligned 127+1, 6 pre-timed steps + static input, RTX 3050 Ti, FP32 adapter contract now stated; E4 BF16 remains clearly separate; prefill caveat retained. |
| 4 | E35 amendment / red line #8 | **PASS** — `PAPER_DRAFT.md:7` values match the gates and all eight conditions are now met by the paper text; the amendment remains correctly marked inert until CA/EA/DA/RM/NP sign. Red line #8 (`PAPER_DRAFT.md:9`) admits the E35 Phase III results with their own pre-registration/five-role chain. This is a CA sign only; E35 remains inert until EA/DA/RM/NP also sign at this pin. |
| 5 | PDF, logs, evidence docs | **PASS** — `submission/paper/main.pdf` is **7 pages, 158,712 B**, SHA256 `2018cddd9fdc52700c33b5631b61b6d4fa8a9c185eeb0530eacc4f12c7238655` (matches `2018CDDD…`); `main.log:976` says “Output written … (7 pages, 158712 bytes)”; no LaTeX errors. `E34_KESTREL_RUNTIME_EVIDENCE.md:4` now says five-role SIGN, `E32_GDN340M_RUNTIME_EVIDENCE.md:107` matches, and `TRACEABILITY_REPORT.md:180` no longer says “No Phase III number appears in `main.tex`”. |

**Non-blocking copyedit (unchanged):** `paper/main.tex:171` still contains literal Markdown bold (`**three**`, `**not**`), visible on PDF page 3. It affects presentation only, not any E35 condition or numeric claim; replace with `\textbf{three}` / `\textbf{not}` before camera-ready.

**Sign-off:** CA signs the E35 paper integration at `4a7f699`. No rerun, GPU, or artifact change is required. E35 remains inert until the remaining E35 roles re-audit and sign.

---

## Final camera-ready re-audit at `25a0752` — **SIGN (CA)**

**Pin**: `25a07520923aa75cbc125dbf380aef4396e15e42` (`main`); working tree clean at audit start. **Verdict: SIGN (CA) for the camera-ready E35 paper.** `git diff 4a7f699..25a0752` changes only the Markdown-bold fix in the two `main.tex` copies plus status/PDF metadata and review files; no result, gate, manifest, script, or numeric/evidence content changed.

| # | Check | Result |
|---|---|---|
| 1 | Copies, abstract, sections | **PASS** — both `main.tex` are 22,146 B, SHA256 `4ec78266d37f50bd…` (byte-identical). Abstract remains **230** words (224 whitespace tokens; six `---` breaks). The previous Markdown bold is fixed to `\textbf{three}` / `\textbf{not}`; neither source nor PDF contains `**`. T9 `:187`, post-T9 `:192` (“exploratory GDN-340M WP6 measurements”), Discussion `:194`, limitations `:197`, Conclusion `:219` all present and compile cleanly. |
| 2 | Numbers unchanged | **PASS** — GDN-340M `2.621092 [2.593837, 2.650437]`, median `2.604731 [2.564496, 2.641127]`; Kestrel `2.781564 [2.748161, 2.817290]`, median `2.744660 [2.703641, 2.806248]`; E4 `4.774115 [4.602606, 4.939554]`, decomposition `4.336/1.058/1.041`, total-loop `3.824`; `1.809`, `1.032653`, `1.026383` all unchanged. No new numeric or claim edits since `4a7f699`. |
| 3 | E35 (i)–(viii) scope | **PASS** — T9 now states `batch=1, FP32 adapter contract` and all other scope fields; two same-family D=256 checkpoints, never pooled, no composition with E4 4.774 or Phase I 1.809; tied embeddings + independent checkpoint; 50/50 correctness; full-state 5/5 at 1/2/4/8/16; prefill caveat retained. |
| 4 | E35 amendment / status | **PASS** — `PAPER_DRAFT.md:7` remains internally consistent and inert; red line #8 (`:9`) admits the E35 results. The false “E35 five-role SIGN” label in both artifact declarations is corrected to “five-role review pending”; E35 is not active. |
| 5 | Final PDF / logs | **PASS** — `submission/paper/main.pdf` is **7 pages, 158,418 B**, SHA256 `baa7712afccef703d92cc2abc3204e49b0c01e03d13db003ea0d608001cd5c3d` (matches `BAA7712A…`); `main.log` says “Output written … (7 pages, 158418 bytes)” and contains no LaTeX errors. |

**Non-blocking doc note:** `paper/ARTIFACT_DECLARATION.md:170` still has the old heading “Phase III Runtime Evidence (branch, not yet in paper)” while its body and the submission copy (`submission/artifacts/ARTIFACT_DECLARATION.md:212`) say “paper draft under E35”. Fix for working-copy parity; it does not affect the paper, PDF, or E35 conditions.

**Sign-off:** CA signs the camera-ready E35 paper at `25a0752`. No rerun, GPU, or artifact change is required. E35 remains inert until EA/DA/RM/NP sign at this pin; the committed NP/RM E35 reports predate this pin and contain no final-pin sign, so this is the CA leg only.
