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

## Recheck at `4a7f699` — scope PASS; E35 sign claim remains the blocker

**Scope fix verified.** `paper/main.tex:187` now states `batch=1, FP32 adapter contract` in the Phase III T9 bullet; the post-T9 paragraph (`:192`) says “exploratory GDN-340M WP6 measurements show …”, satisfying E35 (iv) and (viii). `paper/main.tex` and `submission/paper/main.tex` are byte-identical (`70723d38…`, 22,136 B); the PDF is 7 pages, 158,712 B, SHA256 `2018cddd…` — all match the stated final state. Condition (iv) is therefore **PASS**.

**Remaining exact red-line issue — E35 is claimed signed but is not.** `paper/ARTIFACT_DECLARATION.md:182` and `submission/artifacts/ARTIFACT_DECLARATION.md:221` say “E35 (five-role SIGN (CA/EA/DA/RM/NP))”. At the pinned HEAD the committed E35 reports are CA **WITHHOLD**, EA **BLOCKED**, NP **DOC FIX**, and this RM report **WITHHOLD**; there is no `da_phase_iii_e35` report. Concurrent working-tree re-audits add CA/EA/DA signs at `4a7f699`, but NP is still DOC FIX and this RM report withholds, so no five-role E35 sign exists; NP's re-pin independently flags the same label as HIGH. `submission/README.md:119`, `FINAL_STATUS.md:3`, and `RESEARCH_STATUS.md:1` still say the E35 review is pending. E35 is inert until all five sign (`PAPER_DRAFT.md:7`), so the artifact declarations falsely claim an E35 five-role sign and contradict the status docs.

**Fix:** replace the E35 parenthetical in both artifact declarations with “five-role review pending” (as in `submission/README.md`), and re-audit only after CA/EA/DA/RM/NP E35 signatures exist at a common pin. The scope/text is otherwise ready; no rerun or numeric change.

**No RM sign at `4a7f699`.** The scope blocker is closed; the false E35 five-role-sign claim is the remaining red-line issue. Once corrected, RM can sign the paper text without a rerun.

## Final Recheck at `25a0752` — E35 conditions PASS

At `25a0752` the only paper delta from `4a7f699` is the Markdown bold fix (`**three**`→`\textbf{three}`, `**not**`→`\textbf{not}`) in T7c; the Phase III T9 bullet still states `batch=1, FP32 adapter contract` and the post-T9 paragraph still says “exploratory GDN-340M WP6 measurements show”. `paper/main.tex` and `submission/paper/main.tex` are byte-identical (`4ec78266…`, 22,146 B); the PDF is 7 pages, 158,418 B, SHA256 `baa7712a…` — matches the pin. `paper/ARTIFACT_DECLARATION.md:182` and `submission/artifacts/ARTIFACT_DECLARATION.md:221` now say “E35 (five-role review pending)”; `submission/README.md:119` and `FINAL_STATUS.md:3` carry the new PDF metadata and E35-pending status. The prior false E35 sign label is closed.

E35 conditions (i)–(viii) PASS: separate frozen protocols/five-role results, separate/no-pooled reporting, 50/50 + full-state 5/5, full scope including batch=1/FP32, Kestrel tied/independent, two-checkpoint limit, no E4/Phase I composition, and the exploratory GDN-340M WP6 caveat. CA/EA/DA signed at `4a7f699`; the Markdown bold fix does not touch Phase III and requires no numeric re-audit. NP remains DOC FIX at the earlier pin, but its listed label/metadata fixes are applied at `25a0752`; E35 is still inert pending NP’s sign — a role-chain status, not a red-line defect.

**RM SIGN** for the E35 paper integration at `25a0752`. No remaining red-line issue in the paper text or E35 status/metadata.
