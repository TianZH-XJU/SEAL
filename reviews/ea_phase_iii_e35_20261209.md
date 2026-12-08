# EA Final Sign — Phase III Paper Integration / E35 (HEAD `4a7f699` → `25a0752`)

**Role**: EA (experiment auditor) · **Date**: 2026-12-09 · **Pin**: `4a7f69978da6cd7998ee4d11905e46b46fe04092` (content audit) → camera-ready `25a07520923aa75cbc125dbf380aef4396e15e42`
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
(i) *Resolved at `25a0752`.* At `4a7f699`, `FINAL_STATUS.md:3` and `submission/README.md:119` cited the earlier PDF (158,674 B / `5A860D0C...`); they now cite 158,418 B / `BAA7712A...`.
(ii) *Resolved at `25a0752`.* At `4a7f699`, `paper/ARTIFACT_DECLARATION.md:182` said “E35 (five-role SIGN...)”; it now says “E35 (five-role review pending),” correctly separating WP7 from E35.
(iii) `TRACEABILITY_REPORT.md:180` retains the redundant “Both numbers now appear…” sentence after the corrected first sentence; harmless.
(iv) The no-composition sentence names E4 and Phase I but not GDN-340M/Kestrel individually; “never pooled” covers them. The CA/RM/NP E35 reviews pinned to `1976c44` still cite the old scope and need a recheck at `4a7f699`; that is process, not an EA numeric blocker.

**Sign-off.** **SIGN (EA)** for the E35 paper-integration draft at `4a7f699`. Scope is two same-family D=256 checkpoints, batch=1, 16-token greedy decode, aligned 127+1, 6 pre-timed steps + static input, FP32 adapter contract, RTX 3050 Ti 4GB, decode-only; no composition with E4 4.774×, GDN-340M 2.621×, Kestrel 2.782×, or Phase I 1.809×; no “all linear-attention” claim; no request-level speedup claim. No rerun or artifact change needed.

---

## Camera-ready re-pin at `25a0752` — final EA SIGN

**Verdict: SIGN (EA) at `25a07520923aa75cbc125dbf380aef4396e15e42`.**

The delta from `4a7f699` is presentation/metadata only: `paper/main.tex:171` changes Markdown `**three**` / `**not**` to `\textbf{three}` / `\textbf{not}`; there is no numeric, scope, table, figure, or claim change. `paper/main.tex` and `submission/paper/main.tex` are byte-identical (SHA `4EC78266D37F50BDBD9057640502AA07D71801AFA3D69783F8F8A12BB822E364`, 22,146 B). The PDF is **7 pages, 158,418 B, SHA `BAA7712AFCCEF703D92CC2ABC3204E49B0C01E03D13DB003EA0D608001CD5C3D`**.

T9 `:187` still states `batch=1, FP32 adapter contract`; `:192` still says “exploratory GDN-340M WP6 measurements”; the numbers (2.621/2.605 and 2.782/2.745), 50/50 correctness, full-state 5/5, and all E35 conditions (i)–(viii) are unchanged and PASS. `FINAL_STATUS.md:3` and `submission/README.md:119` now cite the camera-ready PDF (158,418 B / `BAA7712A...`), and E32/E34 retain Kestrel five-role SIGN. No exact blocker remains.

E35 itself remains inert until all five roles sign at a common pin; CA's E35 sign is at `4a7f699` (the camera-ready delta is bold/metadata only), DA has signed at `25a0752`, and RM/NP E35 reviews still need their camera-ready recheck. This is the EA leg, not E35 activation. No rerun, GPU, or artifact change is required.
