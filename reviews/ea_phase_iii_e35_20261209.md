# EA Final Audit — Phase III Paper Integration / E35 (HEAD `1976c44`)

**Role**: EA (experiment auditor) · **Date**: 2026-12-09 · **Pin**: `1976c44d2a998cb322ba649b0e839637054a8478`
**Mode**: read-only; no GPU replay; only this report written.

**Verdict: BLOCKED — exact text blocker (EA sign withheld).** The numeric claims all trace exactly and the five-role records exist. E35 condition (iv) is not met: the Phase III T9 scope omits **`batch=1`** and **`FP32 adapter contract`**, and the nearest P6 precision is **BF16**, so a reader can infer the wrong dtype. This is text-only; no rerun or artifact change.

| # | Check | Result |
|---|---|---|
| 1 | Claims map to signed evidence | **PASS (numerics/signs)** — GDN-340M v6 `gdn340m_confirmatory_v6_50seed_20261209_030655.json`: geomean **2.621092** [2.593837, 2.650437], median **2.604731** [2.564496, 2.641127], 50/50 graph-vs-fused-conv, full-state **5/5**; E32 status five-role SIGN. Kestrel `kestrel_confirmatory_50seed_20261209_034848.json`: **2.781564** [2.748161, 2.817290], median **2.744660** [2.703641, 2.806248], 50/50, full-state **5/5**; five WP7 reviews are signed (CA/EA/DA/RM/NP). Paper values 2.621/2.605 and 2.782/2.745 match; abstract rounds 2.62/2.78. *Doc note:* E34:4/89, E32:107 and several status files still say Kestrel “five-role pending” (see below). |
| 2 | Claim scope | **FAIL** — `paper/main.tex:187` states geometric-mean decode TPOT, 16-token greedy decode, aligned 127+1, 6 pre-timed decode steps + static input per arm, RTX 3050 Ti 4GB. It does **not** state **batch=1** or **FP32 adapter contract**; E35 (iv) requires both. `batch=1` appears only in E4 clauses (`:38`, `:186`, `:222`), and the preceding P6 E4 bullet says **BF16** (`:186`). WP6 prefill caveat is present (`:192`: prefill dominates L=512/1024, no request-level speedup; abstract/conclusion say prefill-bound/bounded). |
| 3 | No composition / no overgeneralization | **PASS** — `:187` “Results are reported separately and never pooled”; no pooled number or arithmetic composition; `:190` P6 ratio never composed with Phase I/E7; `:187` and `:199` limit to two same-family D=256 checkpoints; no “all linear-attention” claim. *Low note:* the no-composition clause names E4/Phase I but not GDN/Kestrel; “never pooled” covers them, but “or with each other” would be exact parity. |
| 4 | Abstract / T9 / conclusion wording | **PASS** — abstract, T9 and conclusion say only “transfers to two real D=256 checkpoints” (T9 adds same-family); no “all” or “generalizes.” “Each five-role signed” is supported by the five WP7 review files, though E34/status text contradicts them (doc fix). |

**Exact blocker and fix (text only; no numeric/GPU rerun).**
1. In `paper/main.tex:187` **and** the byte-identical `submission/paper/main.tex:187` (both SHA `B815E565E2799C55B4AA649B22BC0D5A72A14CFEE5AB0877037C5D0B7C811F37`, 22,071 B), add to the Phase III scope: **`batch=1`** and **`FP32 adapter contract`**. At minimum the T9 bullet must state them; if the abstract/conclusion carry scope, add there too. Expanding `aligned 127+1` to “aligned 127-token prefill + 128th prompt token first decode” would match E35 (iv) verbatim.

**Required traceability corrections before activation (no numeric change).**
- E34:4/89, E32:107, `FINAL_STATUS.md:3`, `submission/README.md:119`, `paper/ARTIFACT_DECLARATION.md:182`, `submission/artifacts/ARTIFACT_DECLARATION.md:219`, and `submission/artifacts/TRACEABILITY_REPORT.md:180` still call Kestrel five-role pending. The five WP7 reviews are signed; update to “five-role SIGN (CA/EA/DA/RM/NP)” or cite the review files. Until then, the paper’s “each five-role signed” is not traceable to its cited evidence doc.
- `TRACEABILITY_REPORT.md:180` says “**No Phase III number appears in `main.tex`**” and, in the same paragraph, “Both numbers now appear in the `main.tex` draft.” The first sentence is false at HEAD; replace it with the draft/active E35 wording.
- E35 remains inert until CA/EA/DA/RM/NP sign it. After the scope text and traceability fixes, EA can sign; no experiment, gate, artifact, manifest, or PDF rebuild is required beyond the paper compile.

**Low note.** The WP6 prefill evidence is GDN-340M WP6 v2 (`gdn340m_amortization_v2_20261209_033520.json`: L=128/512/1024, 5 prompts/cell; 4.3/16.3/32.6 s prefill vs 0.2–0.4 s graph saving at N=16). Kestrel WP6 is pending. The paper says “WP6 shows” without a checkpoint qualifier; write “GDN-340M WP6” if the caveat is meant to cover both checkpoints.

**Sign-off.** **No EA sign at `1976c44`.** Exact blocker: E35 (iv) scope omission (`batch=1`, `FP32 adapter contract`). Numbers, 50/50 correctness, full-state 5/5, five-role review files, WP6 caveat, no-composition, and two-checkpoint wording all verify; no rerun is needed.
