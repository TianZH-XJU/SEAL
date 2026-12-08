# EA Final Sign — Phase III Paper Integration / E35 (HEAD `4a7f699`)

**Role**: EA (experiment auditor) · **Date**: 2026-12-09 · **Pin**: `4a7f69978da6cd7998ee4d11905e46b46fe04092`
**Mode**: read-only; no GPU replay; only this report written.
**History**: At `1976c44` this audit was blocked on E35 (iv): the Phase III T9 scope omitted `batch=1` and `FP32 adapter contract`. `6f10cc1`/`4a7f699` added both and qualified the WP6 caveat as exploratory GDN-340M. Re-pinned and signed below; no numeric or artifact change.

**Verdict: SIGN (EA) at `4a7f699`.**

| # | Check | Result |
|---|---|---|
| 1 | Every paper claim maps to signed evidence | **PASS** — GDN-340M v6 `gdn340m_confirmatory_v6_50seed_20261209_030655.json`: geomean **2.621092** [2.593837, 2.650437], median **2.604731** [2.564496, 2.641127], 50/50 graph-vs-fused-conv, full-state **5/5**; E32 status and v6 reviews five-role SIGN. Kestrel `kestrel_confirmatory_50seed_20261209_034848.json`: **2.781564** [2.748161, 2.817290], median **2.744660** [2.703641, 2.806248], 50/50, full-state **5/5**; E34 status and five WP7 reviews five-role SIGN (CA/EA/DA/RM/NP). Paper values 2.621/2.605 and 2.782/2.745 match; abstract rounds 2.62/2.78. |
| 2 | Claim scope | **PASS** — `paper/main.tex:187` now states decode TPOT, 16-token greedy decode, aligned 127+1, 6 pre-timed decode steps + static input per arm, **batch=1**, **FP32 adapter contract**, RTX 3050 Ti 4GB. `:192` says “exploratory GDN-340M WP6 measurements show … prefills dominate L=512/1024 … no request-level speedup”; abstract/conclusion say prefill-bound/bounded. No BF16 ambiguity remains. |
| 3 | No composition / no overgeneralization | **PASS** — `:187` “Results are reported separately and never pooled”; no pooled number or arithmetic composition; `:190` P6 ratio never composed with Phase I/E7; `:187`/`:199` limit to two same-family D=256 checkpoints; `:171` explicitly does not generalize to other linear-attention families. No “all linear-attention” claim. |
| 4 | Abstract / T9 / conclusion wording | **PASS** — all three say only “transfers to two real D=256 checkpoints” (T9 adds same-family); no “all” or “generalizes.” “Each five-role signed” is now backed by E32/E34/status records and the five review files. |

**Pin verification.** `paper/main.tex` and `submission/paper/main.tex` are byte-identical (SHA `70723D383886D2229A26EE7C51D8B9BF70B02D8C369C0714E474AEE0E5CFC65A`, 22,136 B). `submission/paper/main.pdf` is **7 pages, 158,712 B, SHA `2018CDDD9FDC52700C33B5631B61B6D4FA8A9C185EEB0530EACC4F12C7238655`**. E32:4/107, E34:4, `FINAL_STATUS.md:3`, `submission/README.md:119`, `paper/ARTIFACT_DECLARATION.md:182`, and `submission/artifacts/ARTIFACT_DECLARATION.md:219` now record Kestrel five-role SIGN; `TRACEABILITY_REPORT.md:180` says Phase III numbers appear in the draft and the claim is active only after E35 sign.

**E35 conditions.** (i) separate frozen protocols + five-role signs: PASS; (ii) separate/never pooled: PASS; (iii) 50/50 + full-state 5/5 at 1/2/4/8/16: PASS; (iv) scope including batch=1 and FP32: PASS; (v) Kestrel tied embeddings/independent checkpoint: PASS; (vi) two same-family checkpoints only: PASS; (vii) no composition with E4 4.774× or Phase I 1.809×: PASS; (viii) WP6 prefill caveat: PASS. E35 remains inert until CA/EA/DA/RM/NP sign it at this pin; this is one EA sign.

**Low notes (non-blocking).**
(i) `FINAL_STATUS.md:3` and `submission/README.md:119` still cite the earlier PDF (7 pages, 158,674 B, SHA `5A860D0C...`); update to 158,712 B / `2018CDDD...`.
(ii) `paper/ARTIFACT_DECLARATION.md:182` says “under red-line amendment E35 (five-role SIGN...)” — the parenthetical should be read as Kestrel WP7, not E35; E35 is still pending. Clarify if desired.
(iii) `TRACEABILITY_REPORT.md:180` retains the redundant “Both numbers now appear…” sentence after the corrected first sentence; harmless.
(iv) The no-composition sentence names E4 and Phase I but not GDN-340M/Kestrel individually; “never pooled” covers them. The CA/RM/NP E35 reviews pinned to `1976c44` still cite the old scope and need a recheck at `4a7f699`; that is process, not an EA numeric blocker.

**Sign-off.** **SIGN (EA)** for the E35 paper-integration draft at `4a7f699`. Scope is two same-family D=256 checkpoints, batch=1, 16-token greedy decode, aligned 127+1, 6 pre-timed steps + static input, FP32 adapter contract, RTX 3050 Ti 4GB, decode-only; no composition with E4 4.774×, GDN-340M 2.621×, Kestrel 2.782×, or Phase I 1.809×; no “all linear-attention” claim; no request-level speedup claim. No rerun or artifact change needed.
