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
