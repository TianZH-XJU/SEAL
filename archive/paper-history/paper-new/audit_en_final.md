# Final review (English) — `paper-new/main.tex`

**Date**: 2026-12-10
**Role**: final reviewer (read-only; this report is the only file written)
**Paper**: `D:\experiment-tzh\paper-new\main.tex`
**Version reviewed**: `main.tex`, 33,301 bytes, SHA256 `8A23FD5ED59B9B8DD83A39EC0030782A2D174A60B7244A1A774506218737D6EF`, mtime 2026-12-10 07:05:36; compiled `main.pdf`, 282,687 bytes, SHA256 `BE023FCA8303C5F4D1184438FAF592088CBDC11424F0A34291CFA80A32995BC2`, mtime 07:05:44.
**Note on the PDF in the brief**: the brief's PDF (282,058 bytes, SHA256 `F38B8A2A…44E7F`) was the file on disk when this review started and I verified that hash then. The paper was recompiled at 07:05:44 during the review, so the brief's SHA no longer matches. The review below is of the current source `8A23FD5E…` (hash unchanged at the end of the review). Re-run this check after any further compile.

---

## Verdict

| Severity | Count | Meaning |
|---|---|---|
| P0 | 0 | no false or contradicted claim |
| P1 | 0 | nothing that must be fixed before submission |
| P2 | 10 | polish only |

**READY** — no P0 or P1 remains. The P2 list below is optional polish; the only item I would act on before submission is the front-matter length (P2-1), which is marginally over the 1.5-column target.

---

## 1. Numeric regression check

I spot-checked every number the brief lists, in the revised paragraphs, against `E32_GDN340M_RUNTIME_EVIDENCE.md`, `E34_KESTREL_RUNTIME_EVIDENCE.md`, `E36_REAL_REQUEST_EVIDENCE.md`, and directly against the two confirmatory JSON aggregates (`gdn340m_confirmatory_v6_50seed_20261209_030655.json`, `kestrel_confirmatory_50seed_20261209_034848.json`). No regression.

| Group | Paper | Source | Status |
|---|---|---|---|
| A1 GDN/Kestrel | 1.056/1.059 | 1.056458/1.059135 | match |
| A2 GDN/Kestrel | 1.126/1.127 | 1.125899/1.126919 | match |
| A3 GDN/Kestrel | 2.621/2.782 [2.594, 2.650 / 2.748, 2.817] | 2.621092/2.781564 [same] | match |
| A3/A2 | 2.328/2.468 [2.306, 2.351 / 2.443, 2.495] | recomputed from per-seed TPOTs 2.328000/2.468290 | match |
| Median sensitivity | 2.605/2.745 [2.564, 2.641 / 2.704, 2.806] | 2.604731/2.744660 [same] | match |
| Graph vs A2, full state, health | 50/50, 5/5, 200/200 | E32 §4–5, E34 §5–6 | match |
| Full-state accounting | 600 S, 600 C, 25 logits | 5 seeds × 24 layers × 5 steps; 5 × 5 logits; rel-L2 0.0 (E32 §3) | match |
| Peak allocation | 1,658 MiB | E32/E34 confirmatory (`peak_memory_mib=1658`) | match |
| FLA oracle GDN / Kestrel | 1.83e-6/9.46e-7/5.85e-7; 6.26e-7/8.11e-7/5.12e-7 | E32 §2, E34 §3 | match |
| Request ratio | 1.007–1.386× (Table 4 cells) | E36 §3 tables | match |
| Prefill time | 4.2–4.3 / 16.9–17.3 / 33.9–34.1 s | E36: 4.24–4.34 / 16.90–17.33 / 33.94–34.12 s | match |
| Prefill share | 91–99% (N=16) and 55–91% (A2, N=128); 76–96% (A3, N=128) | earlier audit recomputation (A2 55.05–91.14%, A3 76.33–96.28%) | match |

The abstract/intro/conclusion repetitions of the same values (2.621/2.782, 2.328/2.468, 50/50, 5/5, 1.06–1.13) are consistent with the table and the JSON.

## 2. Style P0 resolution

- **Results ¶1 (headline)**: resolved. One estimator is presented as the result (paired geometric mean with CI); the ratio-of-medians is explicitly demoted ("differ slightly…"), and the median-of-ratios is labelled a sensitivity with its own CI. The division is gone, and the paragraph keeps the scope sentence and the forward pointer.
- **Results ¶3 (correctness)**: resolved. The order is now claim → 50/50 decisive evidence → A0/A1 divergences → reduction-order explanation → exactness scope → full-state check → digest caveat → health/peak → FLA oracle → boundary. The "nearly every seed" error is fixed to "all 50 seeds".
- **Methods failure modes**: largely resolved. All four now state the property explicitly ("The property is…"), the dictionary-eager smoke test is gone, and FM1's "does not guard every write" is gone. Two P2 residues: FM2 and FM4 still open with the mechanism rather than the failure; FM1 still ends on the pool cost in MiB (Table 1 already reports it).
- **MiB details crowding the design**: partly. One cost sentence remains in FM1 (see P2-5); the SHA smoke test has been removed.

## 3. Front matter length

Count of the segment between `\section{Introduction}` and `\section{Methods}`, LaTeX control sequences stripped, `\label/\ref/\cite` removed, argument text of formatting commands kept, floats excluded: **Introduction 477 + Related Work 354 = 831 words** (865 if citation keys are counted as rendered tokens; 968 if the Figure 1 caption/tikz labels are included).

At an ACL 11 pt two-column capacity of 520–560 words/column: **831/540 ≈ 1.54 columns** (range 1.48 at 560 to 1.60 at 520; 1.60 with citation tokens at 540). **Estimate: ≈1.5 columns.** It is within the ±0.1 estimate error of the target but not demonstrably under it: at the midpoint convention it is ~20–25 words over. **Flagged as at-budget/just over** (P2-1). If strict compliance is wanted, the cheapest text-only cuts are the A1/A2 plug in Related Work ¶2 (~25 words, already in Intro ¶4 and Figure 1) or the last sentence of Intro ¶2 (~20 words, covered in Related Work ¶3).

## 4. Related Work

Four paragraphs, in the right order, each ending with a specific "despite" sentence:

1. architectures → "Despite these architectural advances, to our knowledge no model specifies where $S$ is allocated, who writes it at each token, or when it is rebound." (specific, hedged)
2. kernels → "Despite strong kernel progress, the per-token binding cost is untouched." (specific; unhedged but a narrow claim, and the paragraph earns it with the A1/A2 plug)
3. serving/graph → "Despite these advances, to our knowledge no serving system models the lifetime of $S/C$ as an ownership decision." (specific, hedged)
4. stateful alternatives → "Despite this proximity, to our knowledge none isolates the per-token ownership cost as the quantity to fix and measures it against the kernel ceiling." (strongest; followed by the priority disclaimer)

No paragraph is left as a bare list: ¶2 and ¶3 group works by object optimized and state the consequence for this paper. ¶4's "kernel ceiling" is now inconsistent with the "plateau" wording elsewhere (P2-2).

## 5. Story line and cohesion

The chain abstract → intro → related → methods → experiments → results → conclusion is intact and causal: workload and binding cost (¶1) → why naive replay fails and no adjacent line fixes it (¶2) → ownership hypothesis (¶3) → the turn: fusion plateaus, replay jumps (¶4) → related-work gap per line → four failure modes mapped to four decisions → protocol/gate → decomposition and correctness → conclusion.

Cross-reference check: `Figure~\ref{fig:ladder}` (defined), `Table~\ref{tab:models}`, `tab:speed`, `tab:correct`, `tab:request` (all four tables are referenced in text), `Section~\ref{sec:results}` (resolves to Section 5). All bibliography keys used are present in `references.bib` (36 used, 0 missing). One promised detail is dangling: Experiments promises "its 32-token check appears with the correctness results", but Results ¶3 never says the FLA check is on 32 tokens (P2-3).

Paragraph openings: most open with a claim; exceptions are Methods FM2/FM4 (open on mechanism) and Experiments ¶1 (ends on seed ranges rather than on what the seeds buy) — all P2.

---

## Remaining issues (P2 only)

**P2-1. Front matter ≈1.54 columns, marginally over 1.5** (Introduction 477 + Related Work 354 = 831 words). Not a blocker given the ±0.1 estimate error; trim ~20–25 words if strict compliance is required (suggestions in §3).

**P2-2. "Kernel ceiling" vs "plateau".** Related Work ¶4 says "measures it against the kernel ceiling", while Figure 1, its caption, and Intro ¶4 say "plateau" (and the earlier audit objected to "ceiling"). Use "kernel-only plateau" consistently.

**P2-3. Dangling 32-token detail.** Experiments: "its 32-token check appears with the correctness results." Results ¶3 gives the FLA errors but never the 32-token scope. Add "on a 32-token sample" to the FLA sentence in Results ¶3 (or drop the promise).

**P2-4. Failure-mode openings.** FM2 opens "All four arms use a $1\times1$ int64 device token buffer…" and FM4 opens "Warmup rewrites $S/C$…": both are mechanism-first. FM1 and FM3 effectively state the failure first. One failure clause each would complete the failure → mechanism → property arc, e.g., "Eager decoding creates a new token tensor every step, so a graph would capture a stale address." and "Warmup and capture themselves perturb $S/C$, which would contaminate the timed start state."

**P2-5. Duplicated cost detail in Methods FM1.** "it costs 24 MiB for $S$ plus 0.84 MiB for $C$, about 1.5% of the 1,658 MiB peak" repeats Table 1 (state pool, peak allocation). The property and the 200-step stress evidence are the load-bearing part; the cost can move to the table note.

**P2-6. Table 1 "Peak allocation" is protocol-specific.** 1,658 MiB is the confirmatory decode peak; the aligned smoke run peaks at 1,681 MiB and the request runs at 1,681–1,860 MiB. Label the row "Peak allocation (confirmatory decode)".

**P2-7. Run-selection list still not exhaustive.** "Pilot runs that failed the protocol were discarded before it (prefill misalignment; arm-order or gate bugs; concurrent GPU load from an unrelated audit)". E32 §7 also lists v3 (pre-finite-hardening). Add "finite-check hardening" to the parenthetical (as the earlier facts audit recommended).

**P2-8. Experiments ¶1 ends on seed ranges.** "Seed ranges are GDN 20266802–…" is bookkeeping and is already in Table 1. End on why the seeds matter ("each seed fixes the sequence and initial state and is run by every arm, so per-seed ratios remove input variance") and let the table carry the ranges.

**P2-9. Unhedged absolute in Intro ¶2.** "None of them treats the per-token lifetime of dense recurrent state as the object to fix." The three parallel statements in Related Work now carry "to our knowledge"; add it here too.

**P2-10. Logits listed as a cross-step tensor.** Methods ¶1 says graph-safe requires "cross-step tensors (token, $S$, $C$, logits)" to keep addresses, but FM2 correctly notes that eager arms allocate logits per step and only the graph logits are fixed. Qualify ¶1 (e.g., "token, $S$, $C$, and the graph's logits output") so the two paragraphs agree; also align "correctness and health" / "Health / pointer rows" with "pointer-stability and finiteness checks" (one name).

*Smaller polish, not counted above:* "Warm request time is tokenization + prefill + decode" is informal for ACL register ("is the sum of tokenization, prefill, and decode"); the graph-path TPOT CV (0.13–0.15%) is not defined as across-seed; the abstract is ~193 words with ten numbers (the earlier 165-word target was not met, though the ambiguity about what 1.06–1.13 ranges over is resolved); Table 1 still gives no parameter count for GDN-340M.
