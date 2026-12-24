# Story audit: Section 5 (Results and Analysis)

**File under review:** `D:\experiment-tzh\paper-new\main.tex`, Section 5 only (lines 169--230), with Tables 2--4.
**Build verified:** `main.pdf` = 10 pages, 322,979 bytes, SHA256 `71ED8029C2D78E7650F5A89FCFD1B04A7F4F617A69AD378EDF0A01D2908CAFEF` (matches the requested artifact; `main.log`: "Output written on main.pdf (10 pages, 322979 bytes)").
**Prose volume:** 989 words across seven subsections, plus three tables.

| Subsection | Prose words | Numeric tokens |
|---|---:|---:|
| Decode speedup | 102 | 20 |
| The gain is not kernel arithmetic | 150 | 41 |
| What the decomposition rules out | 99 | 15 |
| Correctness and health | 206 | 59 |
| Two checkpoints | 100 | 4 |
| Capture cost | 80 | 14 |
| The request view | 252 | 46 |
| **Total** | **989** | **195** |

Numeric tokens are a rough regex count of digit strings, used only to compare density across subsections.

One correction to the brief: by word count the request view (252), not correctness (206), is the longest subsection. Correctness is by far the most number-dense (59 numeric tokens in 206 words, 0.29/word vs 0.18 for the request view).

---

## Short verdict

The causal order is right and the section is much closer to the exemplar style than a table walk. The story is intact: the kernel plateau motivates replay, replay is decomposed, exactness is checked, and the request study locates the next bottleneck. The problems are local: two subsections open on numbers, "What the decomposition rules out" is a checklist that pre-empts later evidence and overclaims ("only one left"), and the correctness prose conflates token, logit and digest divergence. There is no P0. Five P1 edits and a trim are enough.

---

## Q1. Does each subsection open with a claim rather than a number?

Five of seven do; two do not.

- **Fails: Decode speedup.** `GDN-340M reaches 2.621$\times$ [2.594, 2.650] and Kestrel 2.782$\times$ [2.748, 2.817] over A0, with 50 paired seeds per checkpoint.` The reader gets two ratios and two CIs before learning what they mean.
- **Fails: The gain is not kernel arithmetic.** `A1/A2 reach only 1.06--1.13$\times$ over A0, while A2$\rightarrow$A3 graph replay contributes 2.328$\times$ [2.306, 2.351] and 2.468$\times$ [2.443, 2.495].` The heading is the claim, but the first sentence is evidence.
- **Passes: What the decomposition rules out.** Opens with a conditional claim (`If the gain were kernel arithmetic, ...`), although the subsection has other problems.
- **Passes: Correctness and health.** Opens with the agreement result.
- **Passes: Two checkpoints.** Opens with the "not a single-weight accident" claim.
- **Passes: Capture cost.** Opens with a fact about cost and exclusion; acceptable, though it is evidence rather than a claim (see P2-6).
- **Passes: The request view.** Opens with `At request level, prefill dilutes the decode gain.` This is exactly the exemplar move.

## Q2. Does each subsection explain what its result rules out?

Partly, and the strongest moves are good.

- **Gain:** the clearest rules-out move in the section: if the total were kernel speed, A1/A2 would approach it; they do not. This is the paper's turn and it reads well.
- **Correctness:** the exemplar move is present: an anomaly (A0/A1 differ) is given a concrete cause (different reduction orders), and the scope is narrowed to graph vs A2. It is weakened by ambiguous "diverges" (see P1-4).
- **Two checkpoints:** performs the QST-style comparison, but only at weight level (same family), and the text says so. It rules out a single-checkpoint accident, not architecture generality.
- **Decode speedup:** rules out only an estimator artifact (`the conclusion does not depend on the estimator`). It could also say the lower bounds sit far above the 1.2 gate, which is the stronger statement.
- **Capture cost:** the rule-out (capture does not negate the gain) is implicit in the arithmetic; it is never stated as a conclusion.
- **What the decomposition rules out:** attempts all of them at once and overclaims (P1-3).
- **Request view:** rules out a request-level system gain (`we do not treat the request result as a significant system gain`) and points to prefill. Good.

## Q3. Is the progression right, or too table-explaining?

The progression is conceptually right and matches the intended chain: size -> not kernels -> alternatives -> correctness -> reproduction -> capture -> request dilution. Two placement problems:

1. **"What the decomposition rules out" comes before the evidence it cites.** It invokes correctness (50/50, 5/5), the second checkpoint, and the tile configuration before those are presented. It reads as a pre-emptive checklist rather than analysis. Either merge its two useful sentences into "The gain is not kernel arithmetic", or move it after "Correctness and health" and rename it "What would change the conclusion".
2. **The first subsection opens as a table paraphrase.** `The seed-level median TPOT falls from 25.92 to 9.93 ... and from 27.28 to 9.94 ... (Table 2)` is Table 2 in prose. It is rescued by the estimator-sensitivity sentence, but that sentence is then repeated in the gain subsection (P1-5).

The rest is not table-explaining: "Two checkpoints" interprets rather than lists, "Capture cost" derives rather than lists, and the request view is interpretive (though overfull).

## Q4. Correctness: decisive fact first, and is the A0/A1 divergence explanation clear?

**Decisive fact first: yes.** The first sentence gives graph-vs-A2 agreement on tokens, state digest and first-logit SHA at 50/50. That is the right lead.

**A0/A1 explanation: the mechanism is right, the presentation is not clear enough.** The quoted passage:

> `A0 diverges from the graph path on 1/50 seeds (GDN-340M: 20266841; Kestrel: 20266448); A1 diverges on 0/50 (GDN-340M) and 1/50 (Kestrel, seed 20266448). These divergences are reduction-order effects, not replay effects: A0/A1 use different reduction orders, so their per-layer S/C digests differ on all 50 seeds, and their first logits differ on 48/50 (GDN) and 40/50 (Kestrel) for A0, and 13/50 and 14/50 for A1, while token sequences still agree on 49--50/50.`

Problems:
- "diverges" is only later revealed to mean **generated tokens**. The same sentence then reports logit divergence at 48/50 and 40/50, so a reader can read `1/50` and `48/50` as a contradiction.
- "pre-graph" is the key fact and is only implicit in "not replay effects". A0/A1 are before replay, so their differences cannot be attributed to replay.
- A0->A1 also changes tiling (the paper says so in the Introduction and Limitations), so "reduction order" summarizes several kernel-path differences, not one controlled cause.

## Q5. Two checkpoints: is the absolute convergence / ratio difference meaningful or an over-read?

The numbers:

- graph path: 9.93 vs 9.94 ms/token -> 0.1% apart, well inside the 0.13--0.15% across-seed CV;
- eager baseline: 25.92 vs 27.28 -> Kestrel is 5.2% slower;
- headline paired geometric means: 2.621 vs 2.782 -> Kestrel is 6.1% larger;
- ratios of the reported medians: 25.92/9.93 = 2.610 vs 27.28/9.94 = 2.745 -> Kestrel is 5.2% larger.

So the sentence `Kestrel's larger ratio comes from its slower eager baseline` is directionally supported **for the median ratios** (5.2 of the 6.1% ratio difference), with the residual attributable to the median-vs-geometric-mean estimator. It is a meaningful descriptive decomposition, but it is currently stated as a demonstrated cause from two points, and it mixes medians with the headline estimator.

It is not a coincidence over-read if hedged: both checkpoints share the architecture, depth, width, kernel path and batch size, so after replay removes launch overhead, similar absolute TPOT is mechanistically plausible. But two points cannot establish convergence. Recommendation: state it on the medians, call it consistent with, and say what it cannot establish (P2-1).

The subsection otherwise does its job: different hashes/seeds/embeddings, reported separately and never pooled, and an explicit scope (`weight-level reproduction, not architecture-level generalization`).

## Q6. The request view: exploratory, claim-first, second paper, next bottleneck?

- **Exploratory: yes, strongly signposted.** `exploratory`, `convenience sample`, `n=1/cell, no confidence interval`, `not a paper claim`, `we do not treat the request result as a significant system gain`.
- **Claim-first: yes.** `At request level, prefill dilutes the decode gain.`
- **Avoids becoming a second paper: borderline.** At 252 words and 46 numeric tokens it is the longest subsection. It carries the tokenizer/H2D adjustment, graph cold start, prefill times at three lengths, decode savings, prefill shares at two N values, and two checkpoint trends. The core claim needs about half of that. The H2D/context and cold-start numbers belong in the table caption or an appendix.
- **Ends on the next bottleneck: yes.** `This exploratory observation points to prefill as the next optimization target, not as a paper claim.` That is the right E36-style move.

## Q7. Does Results hand off to Conclusion or repeat the Introduction?

Results hands off to the next bottleneck (prefill), which is the right ending. The Conclusion does not take that handoff; it re-asks the Introduction's question and repeats the ladder numbers (`1.06/1.13`, `2.328/2.468`, `2.621/2.782`). Repeating headline numbers in a conclusion is conventional and not a defect, but the handoff is left hanging. Limitations covers prefill, so this is P2, not P1: one bridging clause would close the loop.

## Q8. Any subsection that is a table caption in disguise, or a number dump without interpretation?

Three, in descending severity.

1. **Request view, table walk** (the middle of the paragraph):
   > `With one measurement per cell, the ratio is 1.007--1.386$\times$ (Table 4); adding the first host-to-device (H2D) transfer and context-initialization term (tensor_ms, about 0.6--1.3 s) lowers the maximum from 1.386$\times$ to 1.349$\times$ and leaves the minimum at 1.007$\times$; graph cold start (including model load and capture) is 1.006--1.198$\times$.`

   This is Table 4 read aloud, including the slash convention. The interpretation (dilution) is already in the first sentence; the rest is detail that does not change it.
2. **Correctness, fraction run**:
   > `their first logits differ on 48/50 (GDN) and 40/50 (Kestrel) for A0, and 13/50 and 14/50 for A1, while token sequences still agree on 49--50/50.`

   Four fractions in one sentence; the point (reduction order changes bits, tokens mostly survive) is in the previous clause but the reader must reconstruct it.
3. **Decode speedup, table paraphrase**:
   > `The seed-level median TPOT falls from 25.92 to 9.93 ms/token on GDN-340M and from 27.28 to 9.94 ms/token on Kestrel (Table 2).`

   This is the caption in prose. It is rescued by the sensitivity sentence that follows; if that sentence is deleted as redundant (P1-5), this becomes a pure caption and the subsection loses its reason to exist separately from Table 2.

## Q9. Length and redundancy

At 989 words of prose the section is at the upper edge of the 1.5--2-column target in the style guide (Section 6.5), not over it. The redundancy is concentrated:

- **2.605/2.745 appears twice.** Line 173 gives it with CIs; line 176 repeats `The median sensitivity is consistent (2.605$\times$/2.745$\times$).` Delete the second (P1-5). Table 2 does not display it, so the brief's "appears in Table 2" is not accurate; the duplication is prose-to-prose.
- **The kernel plateau is restated.** `1.06--1.13$\times$` at line 176, `they reach 1.13$\times$` at line 179, plus the lower bounds (2.594/2.748) and the CV (0.13--0.15%) already given at line 173 and in the Experiment section (line 167). If the decomposition subsection is merged, this goes away.
- **Table 2 medians are reused in Capture cost** (25.92->9.93 and 27.28->9.94). This repetition is justified: the amortization arithmetic needs the deltas.
- **Request table cells are repeated in prose** (1.386->1.349, 1.007). One example is enough; the table holds the rest.
- **Correctness repeats Table 3's 50/50 and 5/5.** Justified, because prose must state the decisive check; the oracle detail at the end is the trimmable part.

Trimming P2-2 (request), P1-5 (sensitivity), P1-3 (decomposition merge) and the oracle sentence would bring the section to roughly 850 words without losing an argument.

---

## Findings and concrete replacements

### P0 -- story broken

None. The causal chain (kernel plateau -> ownership -> replay -> decomposition -> exactness -> reproduction -> request dilution) survives throughout.

### P1 -- should fix

**P1-1 (line 173). Decode speedup opens on a number.**
Current: `GDN-340M reaches 2.621$\times$ [2.594, 2.650] and Kestrel 2.782$\times$ [2.748, 2.817] over A0, with 50 paired seeds per checkpoint.`
Replacement: `Graph replay roughly halves decode time on both checkpoints, and the estimate is robust to how per-seed ratios are summarized. GDN-340M reaches 2.621$\times$ [2.594, 2.650] and Kestrel 2.782$\times$ [2.748, 2.817] over A0, with 50 paired seeds per checkpoint.`

**P1-2 (line 176). The gain subsection opens on a number.**
Current: `A1/A2 reach only 1.06--1.13$\times$ over A0, while A2$\rightarrow$A3 graph replay contributes 2.328$\times$ [2.306, 2.351] and 2.468$\times$ [2.443, 2.495].`
Replacement: `Kernel fusion cannot account for the total gain. A1/A2 reach only 1.06--1.13$\times$ over A0, while A2$\rightarrow$A3 graph replay contributes 2.328$\times$ [2.306, 2.351] and 2.468$\times$ [2.443, 2.495].`

**P1-3 (lines 178--179). "What the decomposition rules out" pre-empts later evidence and overclaims.**
Current final sentence: `Each alternative has a control, and the graph increment is the only one left.`
Why: Limitations (lines 259--261) says there is no failure control for naive capture and no timing control between dictionary state and the fixed-address pool. "Only one left" contradicts the paper's own scope. The noise sentence also uses a within-run CV to dismiss "one lucky run", which it cannot do.
Preferred fix: delete the subsection heading and merge two sentences into "The gain is not kernel arithmetic". If kept, move it after Correctness and replace the whole subsection with:
> `The lower bounds (2.594/2.748) sit far above the 1.2 gate and the across-seed CV is 0.13--0.15%, so the effect is not marginal; one confirmatory run cannot rule out run-to-run luck, but the paired design removes input variance. Graph and A2 agree on 50/50 seeds and on the 5/5 full-state check, so replay is not skipping computation. Both checkpoints reproduce the direction, so it is not one checkpoint. The A2$\rightarrow$A3 increment cannot be a tile effect because the kernel path is identical. This does not isolate every interaction: there is no naive-capture failure control and no dictionary-vs-arena timing control, so the graph increment is the largest measured factor, not the only one.`

**P1-4 (line 202). Correctness conflates token, logit and digest divergence; "pre-graph" is implicit.**
Current: `A0 diverges from the graph path on 1/50 seeds (GDN-340M: 20266841; Kestrel: 20266448); A1 diverges on 0/50 (GDN-340M) and 1/50 (Kestrel, seed 20266448). These divergences are reduction-order effects, not replay effects: A0/A1 use different reduction orders, so their per-layer S/C digests differ on all 50 seeds, and their first logits differ on 48/50 (GDN) and 40/50 (Kestrel) for A0, and 13/50 and 14/50 for A1, while token sequences still agree on 49--50/50.`
Replacement:
> `A0's generated tokens differ from the graph path on 1/50 seeds (GDN-340M: 20266841; Kestrel: 20266448), and A1's on 0/50 (GDN-340M) and 1/50 (Kestrel: 20266448). These arms are pre-graph and use different kernel paths from A2 (A0 is two-pass; A0$\rightarrow$A1 fuses the recurrent update and changes tiling; A2 adds the fused convolution), so bitwise differences in their reduction orders are expected. Their per-layer S/C digests differ from the graph path on all 50 seeds, and their first logits differ on 48/50 (GDN) and 40/50 (Kestrel) for A0, and 13/50 and 14/50 for A1; token sequences still agree on 49--50/50. We therefore scope exactness to graph versus A2.`

**P1-5 (line 176). The sensitivity estimate is repeated.**
Current: `The median sensitivity is consistent (2.605$\times$/2.745$\times$).`
Replacement: delete. It is already reported with CIs at line 173.

### P2 -- polish

(The duplicate sensitivity item, formerly P2-3, is folded into P1-5.)

**P2-1 (line 224). Two checkpoints over-reads the convergence and mixes estimators.**
Current: `The graph path lands at almost the same absolute TPOT on both (9.93 vs 9.94 ms/token); Kestrel's larger ratio comes from its slower eager baseline (27.28 vs 25.92).`
Replacement:
> `On the seed-level medians the graph path is nearly identical (9.93 vs 9.94 ms/token, within the 0.13--0.15% across-seed CV), so the ratio difference tracks the eager baseline (25.92 vs 27.28): the median ratios are 2.610 and 2.745, and the residual gap to the headline paired geometric means (2.621/2.782) is the estimator. With two checkpoints this is consistent with the shared architecture and kernel path dominating the post-replay cost, but it cannot establish that.`

**P2-2 (line 230). The request view carries too many side numbers.**
Cut the H2D/cold-start clause to the table caption and keep one number per claim:
> `With one measurement per cell, the request ratio is 1.007--1.386$\times$ (Table 4); adding the first H2D transfer and context initialization lowers the maximum to 1.349$\times$ and leaves the minimum at 1.007$\times$. Prefill, a correctness-first stepwise FP32 reference, takes 4.2--4.3 s at L=128 and 33.9--34.1 s at L=1024; 16 generated tokens save only 0.25--0.30 s, so prefill is 91--99% of request time at N=16.`

**P2-4 (line 173).** `the next paragraph asks where it comes from` -> `the next subsection asks where it comes from`.

**P2-5 (line 176).** Move the rounding note to the Table 2 caption: `(at the displayed precision, 1.127$\times$2.468 rounds to 2.781)`. Add to the caption instead: `Ratios use unrounded factors; displayed factors may not multiply exactly.` This keeps the honesty without interrupting the argument.

**P2-6 (line 227). Capture cost opens on a fact and "within two tokens" is loose.**
Current: `Graph capture costs 20--25 ms and is excluded from TPOT.`
Replacement: `Capture does not threaten the decode gain: at 20--25 ms it is repaid after roughly 1.2--1.6 decoded tokens (about two), and it is excluded from TPOT.`

**P2-7 (line 202). One name per arm.**
Current: `the graph and fused-conv paths agree`.
Replacement: `the graph and A2 paths agree` (A2 is the name in Table 3 and the rest of the section).

**P2-8 (line 230 / line 253). Optional bridge to the Conclusion.**
Results ends on prefill; the Conclusion starts from the Introduction question. Add at the end of the request view: `We return to the decode claim in the Conclusion.` Or open the Conclusion with: `The decode result is the paper's claim; the request view shows that prefill is the next bottleneck.` Limitations already covers prefill, so this is optional.

---

## Summary table

| ID | Priority | Location | Issue | Fix |
|---|---|---|---|---|
| P1-1 | P1 | line 173 | Decode opens on numbers | Add one claim sentence before the ratios |
| P1-2 | P1 | line 176 | Gain opens on numbers | `Kernel fusion cannot account for the total gain.` |
| P1-3 | P1 | lines 178--179 | Checklist; `only one left` contradicts Limitations; CV cannot rule out a lucky run | Merge into 5.2 or move after 5.4 and rewrite |
| P1-4 | P1 | line 202 | `diverges` ambiguous; pre-graph implicit; tiling omitted | Name tokens/logits/digests; say pre-graph; mention tiling |
| P1-5 | P1 | line 176 | 2.605/2.745 repeated | Delete |
| P2-1 | P2 | line 224 | Causal over-read; medians vs geomeans | Hedge; report median ratios |
| P2-2 | P2 | line 230 | Longest subsection; table walk | Cut H2D/cold start; one number per claim |
| P2-4 | P2 | line 173 | `next paragraph` | `next subsection` |
| P2-5 | P2 | line 176 | Rounding aside interrupts | Move to Table 2 caption |
| P2-6 | P2 | line 227 | Capture opens on a fact; loose `two tokens` | Lead with the conclusion; 1.2--1.6 tokens |
| P2-7 | P2 | line 202 | `fused-conv` vs `A2` | Use A2 |
| P2-8 | P2 | line 230 | Handoff not taken up | Optional bridge |

---

## Verdict

**PASS.** Section 5's story is sound and the progression is the right one. The P1 items are local edits (two opening sentences, one subsection to merge or move, one ambiguous passage, one deletion), not a section rewrite. The P2 items are optional once the request view is trimmed.

---

## Follow-up check (revised Results)

**Build verified:** `main.pdf` = 10 pages, 325,095 bytes, SHA256 `3DD7B8A95B27ACBADC4B4004086BCFC4279CAB8B31497FA405E7891740A3C859` (matches the submitted revision).

| Item | Status | Note |
|---|---|---|
| P1-1 Decode opening | **Closed** | Opens with `StateArena cuts decode TPOT by 2.6--2.8$\times$ on both checkpoints.` |
| P1-2 Gain opening | **Closed** | Opens with `Kernel fusion is not where the gain comes from.` |
| P1-3 Rules-out overclaim | **Closed** | `only one left` is gone; the final sentence is now scoped to alternatives the authors can control, and the CV argument is replaced by the paired CIs. It still reads as a forward-looking checklist, but it no longer contradicts the Limitations. |
| P1-4 Correctness ambiguity | **Closed** | Token divergence is named (`A0's generated tokens ... A1's ...`), and `pre-graph ... eager launch and different reduction orders` makes the explanation explicit. Tiling is still not mentioned; minor. |
| P1-5 Duplicate sensitivity | **Closed** | The Results sentence is deleted; the Experiment section's definition remains as methodology. |
| P2-1 Two checkpoints | **Partially** | Median framing and the 0.1% difference are added, but `Kestrel's larger ratio comes from its slower eager baseline` is still a causal claim from two points. Non-blocking. |
| P2-6 Capture cost | **Partially** | The claim is added, but `repaid within two decoded tokens` is still looser than the 1.2--1.6-token estimate. Non-blocking. |

**No new P0 or P1.** The new opening claims are consistent with Table 2 (2.621 and 2.782 both lie in 2.6--2.8$\times$), and the revised rules-out sentence no longer contradicts the paper's stated limitations.

**Conclusion: PASS** (P1 set closed; the two P2 residuals are optional polish).
