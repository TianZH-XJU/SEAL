# Abstract storytelling audit

**Scope**: only the `\begin{abstract}` block of `D:\experiment-tzh\paper-new\main.tex` (line 23). No other file was modified.
**Reference material**: `research/EXEMPLARS_ACL_FAMILY.md` (move map from QST, DSD, SWS) and `research/ACL_100_WRITING_STYLE.md` §2.1 (100-paper abstract statistics).

**Summary**: the move sequence is sound and every number in the abstract is delivered by the paper. Two issues are worth fixing before submission: a loaded gap sentence (S3) that restates the two camps, and an unhedged absolute gap claim (S4) that the paper's own Related Work softens. The counter-intuitive turn is in the right place but phrased as a thesis rather than as a finding. A light rewrite is proposed in §10.

---

## 1. Sentence-by-sentence moves

| # | Sentence (abridged) | Move | Verdict |
|---|---|---|---|
| S1 | "Batch-1 decoding of recurrent linear-attention models updates ... $S$ and ... $C$ at every token, so latency comes from a long chain of small launches." | Workload / context | OK. Starts from a real workload, not a field, as the shared template asks. |
| S2 | "Existing work attacks this chain from two sides: faster kernels ..., and graph or serving systems ..." | Existing camps | OK. Names the two ways of attacking the problem. |
| S3 | "Graph replay, however, needs stable addresses, while eager decoding rebinds $S$, $C$, the token tensor, and logits every step; serving systems optimize other objects." | Gap (mechanism) + redundant camp restatement | **Fix.** The first half is the best gap material in the abstract (address stability vs rebinding). The final clause repeats S2 and dilutes it. |
| S4 | "Neither side treats the per-token lifetime of the recurrent state as the object to fix." | Gap (specific) | **Fix.** Specific, but absolute and unhedged; see §3. |
| S5 | "We present StateArena, built on state ownership: where state is allocated, how long it lives, who writes it, and when it is bound." | Announcement + framing | OK. First person, names the system, previews the mechanism as four questions. |
| S6 | "We first fuse the recurrent update and the short convolution; fusion alone gives only 1.06--1.13$\times$, which locates the wall in ownership rather than arithmetic." | Surprising finding / turn (DSD moves 5–6) | **Fix (phrasing).** Right place, but tense and interpretation need work; see §5. |
| S7 | "StateArena keeps all four decisions fixed per session with per-layer arenas, a persistent in-place token buffer, and in-place updates, then captures one decode step." | Mechanism (ordered) | OK. The list maps 1:1 onto S5: arenas→where, session→how long, in-place→who writes, capture→when bound. |
| S8 | "On two pinned D=256 ... checkpoints and 50 paired seeds, it reaches 2.621$\times$ and 2.782$\times$ ... TPOT speedups ...; graph replay alone contributes 2.328$\times$/2.468$\times$." | Result | **Fix (wording).** Numbers are right; "decode time per output token (TPOT) speedups" is ungrammatical and "graph replay alone" is ambiguous (alone relative to A2, not A0). |
| S9 | "Graph and fused-conv agree on 50/50 seeds, and an independent 5/5 full-state check is exact." | Result (correctness) | OK, but "fused-conv" is undefined shorthand for a reader who has not seen the arm names. |
| S10 | "We report decode-only results and do not establish quality non-inferiority." | Scope | OK in function, but ends on two negatives; see §6. |

## 2. Missing or weak moves relative to the shared template

The template is: real workload → two camps → **what both assume** → one specific missing thing → "We present ..." → ordered mechanism tied to failures → headline numbers → scope.

- **What both camps assume** is the one thin move. S3 shows what eager decoding does, but never states the shared assumption. The paper's framing is that both camps leave state as per-step temporaries that may be rebound; the abstract should say that in one clause. QST does this explicitly ("memory comes from weights, optimizer states, activations") before stating the gap.
- **Mechanism tied to failure modes**: S7 lists mechanisms but does not tie each to the failure it removes. At abstract length this is acceptable (the paper's §3 does it), but the mapping to the four decisions is already there and is a strength.
- All other moves (workload, camps, gap, announcement, result, scope) are present.

## 3. Is the gap specific?

Yes: "the per-token lifetime of the recurrent state" names the object (recurrent state), the mechanism (per-token lifetime), and implicitly the problem (rebinding). It is not the generic "performance is still limited".

Two problems, though:

1. It is **unhedged and absolute**. The paper's Related Work says Execution-State Capsules "binds recurrent and convolution state into static buffers with captured plans", and the section says "we do not claim to be the first to place recurrent state in a CUDA Graph". "Neither side treats ... as the object to fix" is stronger than the paper supports. Add "to our knowledge" and narrow to what the paper actually claims: isolating the per-token ownership cost and measuring it against the kernel-fusion plateau.
2. "object to fix" is an odd collocation. "the cost to remove" or "the object to optimize" reads more naturally.

## 4. Announcement and mechanism order

The announcement (S5) comes **after** the gap (S3–S4), which is correct, and in the first person, which matches the 97% "we" norm.

The mechanism order is good and slightly unusual in a productive way: S5 defines ownership as four questions, S6 supplies the empirical motivation (the fusion plateau), S7 implements the four decisions in the same order as S5. This is DSD's "study → finding → design" order rather than QST's "announcement → First/Second/Finally". It works because the plateau is the reason the design exists. The only wrinkle is that S6 is written as a method step ("We first fuse") rather than as an experiment ("We first fused ... and found"), so the discovery reads as a plan rather than a finding.

## 5. The surprising turn

**Placement**: correct. It sits between the announcement and the mechanism, exactly like DSD's two findings ("performance depends heavily on draft-model latency"; "language-modeling capability does not correlate strongly") sit between the study announcement and "Based on these insights we explore a new design space".

**Phrasing**: close, but not as good as DSD's. DSD states the counter-intuitive result as a plain empirical negative, then moves to design. StateArena states a number plus an interpretive claim: "which locates the wall in ownership rather than arithmetic". The number is the evidence; the interpretation is the thesis. Because ownership has not yet been demonstrated at that point, the claim asks the reader to accept the conclusion before the mechanism. The fix is to phrase it as the finding and let the next sentence draw the design consequence:

> "Fusion alone gave only 1.06--1.13$\times$: a plateau at 1.13$\times$, so the wall was not arithmetic. That plateau motivated StateArena ..."

The "only" already does the counter-intuitive work; an explicit "surprisingly" is not needed (DSD uses plain statements too).

## 6. Ending

The last two content sentences are the result (S8–S9), and S10 is scope: the abstract does **not** end on a hedge chain inside the result. But S10 is a double negative ("decode-only" + "do not establish"), and the exemplars end on a positive boundary or generalization (DSD: generalizes to LLaMA 1/2/3.1; SWS: 10–20x lower latency). The quality disclaimer should stay; adding the forward-looking boundary already supported by §5.6 ("prefill is the next bottleneck") would make the ending constructive rather than deflating.

## 7. Length vs ACL-family norms

| Metric | This abstract | ACL-100 mean | Median | 10–90% | Verdict |
|---|---:|---:|---:|---:|---|
| Words | **227** | 164.9 | 166.5 | 122–206 | above the 90th percentile |
| Sentences | **10** | 7.1 | 7 | 4–9 | at/above the 90th percentile |
| Average sentence length | 22.7 | 25.8 | 23.2 | — | within |
| Contains "we" | 3 occurrences | 97% of abstracts | — | — | present |
| Explicit gap sentence | yes | 74% | — | — | present |
| Method sentence | yes | 72% | — | — | present |
| Result sentence | yes | 74% | — | — | present |
| Numbers | ~10 numeric expressions | 54% have any | — | — | much denser than typical (1–2 headline numbers) |

The abstract is long, but it is not padded: only S3 contains clear redundancy. The rest is numeric content. Average sentence length is actually below the mean because the sentences are split, not because they are short. If length must be cut, the cheapest cuts are the redundant clause in S3 and the 2.328/2.468 increment (already in §1 and Table 2); the 50/50 and 5/5 checks are the cheapest to drop entirely.

## 8. Imitation vs copying

The abstract imitates the **moves** and does not copy the wording. I checked distinctive phrases against the three extracted exemplar texts (`research/exemplars/*.txt`): "two sides", "stable addresses", "object to fix", "state ownership", "paired seeds", "long chain" all return zero hits. "We present StateArena" is the generic announcement stem recommended by the exemplar map itself, not a phrase attributable to one paper. No quoted phrase is too close.

## 9. Does it promise what the paper delivers?

| Abstract claim | Where the paper delivers it |
|---|---|
| Batch-1 recurrent decode is launch-bound | §1, §3 (failure mode 3) |
| Two camps: kernels vs graph/serving | §2 Related Work |
| State is rebound per step; graph needs stable addresses | §3 failure modes 1–2 |
| StateArena = ownership over allocation/lifetime/writer/binding | §3, Table 1 |
| Per-layer arenas, token buffer, in-place updates, one capture | §3 failure modes 1–4 |
| Fusion alone 1.06–1.13$\times$ | Table 2: A1 1.056/1.059, A2 1.126/1.127 |
| 2.621$\times$ / 2.782$\times$ | Table 2, Results ¶1: [2.594, 2.650] / [2.748, 2.817] |
| Graph replay contributes 2.328$\times$ / 2.468$\times$ | Table 2, Results ¶2: [2.306, 2.351] / [2.443, 2.495] |
| Baseline shares the state pool | §4 arms; Results ¶2 notes A0 already uses the same pool |
| 50/50 agreement, 5/5 full-state exact | Table 3; Results ¶3 (rel-L2 0) |
| Decode-only, no quality claim | Limitations; Conclusion |

Every claim is delivered. One rounding note: 1.13$\times$ is a rounding of A2's 1.127$\times$ (the paper itself says "plateau at about 1.13$\times$"); a picky reader could ask for 1.12$\times$. The paper's CI upper bound is 1.145$\times$, so 1.13 is not a CI claim.

**Story line "we first did X, found a bottleneck, then did Y"**: yes, but weakly hinged. X = fuse recurrent + convolution (S6), bottleneck = the 1.13 plateau (S6), Y = fix ownership and capture (S7). The hinge is the clause "which locates the wall in ownership rather than arithmetic"; it asserts the conclusion rather than narrating the turn. The rewrite makes the hinge explicit ("That plateau motivated StateArena"). This is the main reason for REWRITE rather than PASS, together with S3/S4.

## 10. Proposed rewrite (keeps every number)

LaTeX-ready; word/sentence count below is for the plain-text rendering. It keeps all numeric claims, so it is only ~6 words shorter; the point is the move fixes, not compression.

```latex
\begin{abstract}
Batch-1 decoding of recurrent linear-attention models updates a fixed-shape state $S$ and a short-convolution history $C$ at every token, leaving a long chain of small launches. Existing work attacks this chain from two sides: faster kernels shorten each step, and graph or serving systems cut launch and memory overhead. Both leave $S$ and $C$ as per-step tensors, yet graph replay needs fixed addresses while eager decoding rebinds them, the token, and logits every step. To our knowledge, neither side treats the per-token lifetime of the recurrent state as the cost to remove. We present StateArena, built on \emph{state ownership}: where state is allocated, how long it lives, who writes it, and when it is bound. We first fused the update and convolution, but fusion alone gave only 1.06--1.13$\times$. That plateau motivated StateArena, which fixes all four decisions per session: per-layer arenas, a persistent token buffer, in-place updates, and one captured decode step. On two same-family D=256 Gated DeltaNet checkpoints and 50 paired seeds, it reaches 2.621$\times$/2.782$\times$ speedups in decode time per output token (TPOT) over a two-pass eager baseline sharing the state pool; graph replay contributes 2.328$\times$/2.468$\times$. Graph and fused-convolution paths agree on 50/50 seeds, and an exact 5/5 full-state check holds. Results are decode-only on one consumer GPU; we do not establish quality non-inferiority, and prefill remains the next bottleneck.
\end{abstract}
```

**Rewrite statistics**: 221 words, 10 sentences, average 22.1 words/sentence. Still above the 164.9/7.1 mean because it retains ten numeric claims; dropping the graph increment or the 5/5 check would bring it to ~200. If the venue enforces a strict abstract cap, cut the 2.328/2.468 clause first (it is in the introduction and Table 2).

**What changed**:
- S3 now states the shared assumption and drops the redundant serving clause.
- S4 is hedged and narrowed to the paper's actual claim.
- S6 is a finding, not a method step; S7 opens with "That plateau motivated StateArena", making the turn explicit.
- "graph replay alone" → "graph replay contributes"; "fused-conv" → "fused-convolution"; TPOT grammar fixed.
- The scope sentence adds the forward-looking prefill boundary.
- "pinned" is dropped for length and can be restored at +1 word; "same-family" is added because the paper's own scope is two checkpoints of one family.

## 11. Issues by priority

**P0 (story broken)**: none. The move sequence is complete and in a defensible order.

**P1 (should fix)**
- **S3 is overloaded and partially redundant.** It does gap work, then restates S2 ("serving systems optimize other objects"). Split the shared assumption from the address argument and drop the restatement.
- **S4 overclaims the gap.** "Neither side treats ... as the object to fix" is not hedged and conflicts with §2's treatment of Execution-State Capsules and with "we do not claim to be the first to place recurrent state in a CUDA Graph". Add "to our knowledge" and narrow to isolating/measuring the per-token ownership cost.

**P2 (polish)**
- S6 tense ("We first fuse") and interpretation ("locates the wall in ownership") read as thesis rather than finding.
- S8 "decode time per output token (TPOT) speedups" is ungrammatical; "graph replay alone" is ambiguous.
- S9 "fused-conv" is undefined shorthand.
- S10 ends on a double negative; add the prefill boundary.
- Length: 227 words / 10 sentences, above the 90th percentile on both; most of the excess is numeric content rather than padding.
- Number density: ~10 numeric expressions vs. the ACL norm of 1–2 headline numbers; consider moving the graph increment or the 5/5 check to the introduction.

REWRITE

---

## Follow-up check (rewritten abstract)

Checked only the abstract in `paper-new/main.tex` line 23 against the two P1 items; the rest of the paper was not re-audited. The PDF metadata reported by the author (9 pages, 306,847 bytes, SHA256 `0FECBFE8...32FB`) was not independently re-verified.

- **P1 #1 (S3 overload/redundancy): resolved.** The old S3 was split; the "serving systems optimize other objects" restatement is gone. The new S2 carries the camps and the address/rebinding mechanism without repeating itself.
- **P1 #2 (S4 absolute gap vs. Capsules): resolved.** "To our knowledge" hedges the claim, and "in steady-state decoding" narrows it to the decode loop, so it no longer conflicts with Capsules' snapshot/restore and first-token target or with the paper's own "we do not claim to be the first" positioning.
- **Turn (finding → design): resolved.** "fusion alone gives only 1.06–1.13×, so the wall is not kernel arithmetic" states a finding, and "We therefore fix all four decisions per session in StateArena" makes the hinge explicit.
- **Length: acceptable.** 202 words, 9 sentences, 22.4 words/sentence. Within the 165–230 exemplar range, and at the top of the ACL 4–9 sentence range.
- **New P0/P1 introduced: none.** Remaining items are P2 only: "We first fuse" tense, "TPOT speedups" grammar, "fused-conv" shorthand, and the "object to fix" collocation.

PASS
