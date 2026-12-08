# RM Red-Line Audit — Phase III Paper Integration / E35

**Role**: RM (red-line / topic-drift) · **Date**: 2026-12-09 · **Pin**: `1976c44d2a998cb322ba649b0e839637054a8478`
**Scope**: E35 amendment (`PAPER_DRAFT.md:7`), `paper/main.tex` and `submission/paper/main.tex`, E35 status/indexes, and the GDN-340M v6 / Kestrel WP5 five-role records.
**Read-only**: no paper, source, artifact, manifest, or signed report modified; no GPU run; only this report written.

**Verdict: WITHHOLD (RM) — exact red-line issue.** E35 condition (iv) is not satisfied by the paper text: the Phase III T9 bullet omits **`batch=1`** and **`FP32 adapter contract`**. Conditions (i)–(iii) and (v)–(viii) are present; no numeric or artifact change is needed, only the scope text. E35 remains inert; there is no RM sign at `1976c44`.

## Condition-by-Condition

| E35 condition | Paper evidence | Result |
|---|---|---|
| (i) separate frozen protocols and five-role signs | `PAPER_DRAFT.md:7`; `paper/main.tex:38` “each five-role signed”; `:187` “under separately frozen protocols”; `reviews/{ca,ea,da,rm,np}_phase_iii_wp5_v6_20261209.md` and `..._wp7_20261209.md` | **PASS** |
| (ii) reported separately, never pooled with E4 or each other | `paper/main.tex:187` “Results are reported separately and never pooled”; the two numbers are separate clauses; no pooled number | **PASS** |
| (iii) 50/50 correctness and full-state 5/5 at steps 1/2/4/8/16 | `paper/main.tex:187` “each 50/50 graph-vs-fused-conv correctness, 5/5 full-state at steps 1/2/4/8/16” | **PASS** |
| (iv) scope: batch=1, 16 tokens, aligned 127+1, 6 warmups/static, RTX 3050 Ti, FP32 adapter contract | `paper/main.tex:187` has 16-token, 6 pre-timed/static, aligned 127+1, RTX 3050 Ti; **no `batch=1`; no `FP32`**; `batch=1` appears only in E4 clauses (`:38`, `:186`, `:222`); `:186` says E4 is **BF16**; `rg -i "fp32|float32"` finds zero occurrences | **FAIL** |
| (v) Kestrel tied embeddings and independent provenance | `paper/main.tex:187` “Kestrel (same geometry, tied embeddings, independent checkpoint)”; model list at `:113` | **PASS** |
| (vi) limited to two same-family checkpoints, not all linear-attention models | `paper/main.tex:187` “two real same-family D=256 checkpoints”; `:199` “same-family”; no all-LA claim | **PASS** |
| (vii) no composition with E4 4.774x or Phase I 1.809x | `paper/main.tex:187` “no composition with E4 4.774x or Phase I 1.809x”; `:190` P6 ratio never composed with Phase I or E7 | **PASS** |
| (viii) WP6 request-level caveat | `paper/main.tex:192` “These are decode-only ratios: WP6 shows … stepwise prefill dominates … does not convert into a request-level speedup” | **PASS** |

## Exact Issue and Fix

`PAPER_DRAFT.md:7` (iv) requires the paper to state the scope **`batch=1`** and **`FP32 adapter contract`**. The Phase III bullet at `paper/main.tex:187` states the other scope fields but not these two. This is not a harmless omission: the immediately preceding P6 E4 bullet (`:186`) says **BF16**, so a reader can infer the wrong dtype for GDN-340M/Kestrel. Neither `main.tex` contains `FP32` or `float32`.

**Fix (text only; no rerun):** in `paper/main.tex:187` and the byte-identical `submission/paper/main.tex:187` (both `b815e565…`, 22,071 B), append to the Phase III scope list:

> `..., batch=1, 16-token greedy decode, aligned 127+1, RTX 3050 Ti 4GB, FP32 adapter contract.`

If the abstract/conclusion are intended to carry the scope, add `batch=1` and `FP32 adapter contract` to the transfer clause there as well; at minimum the T9 bullet must state them. Expanding `aligned 127+1` to “aligned 127-token prefill + 128th prompt token first decode” would also match E35 (iv) verbatim.

## What Is Not the Issue

- E35 is correctly marked inert (`PAPER_DRAFT.md:7`); no other E35 review or sign exists and the status/index files say “five-role review pending.” Red line #8 (`PAPER_DRAFT.md:9`) admits the E35 Phase III results only with their own pre-registration/five-role chain; the paper draft is not an active claim.
- `paper/main.tex` and `submission/paper/main.tex` are byte-identical (SHA `b815e565…`); no Phase I/Phase II arithmetic composition or pooled number was found. The abstract/T9/conclusion do not claim “all linear-attention models.”
- The GDN-340M v6 and Kestrel WP5 results each have a separate frozen protocol and five-role record; the numeric values, 50/50 correctness, 5/5 full-state, and no-pooling language match E35 (i)–(iii) and (v)–(viii).

## Sign-Off

**No RM sign at `1976c44`.** E35 remains inert. Exact red-line issue: E35 (iv) scope is not stated in the Phase III paper text. Apply the text fix above and re-audit; if only this scope wording changes, no numeric/artifact re-audit or GPU run is required.
