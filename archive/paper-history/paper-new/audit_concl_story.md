# Conclusion and Limitations storytelling audit

Scope: Section 6 Conclusion (lines 250-253) and the Limitations section (lines 255-261) of `D:\experiment-tzh\paper-new\main.tex`. Read-only review; no changes were made to `main.tex`.

Artifact verified: `main.pdf` is 10 pages / 324,996 bytes, SHA256 `18A325A3FF4B3482391B677BF2BD264FC244D7480020D186A9AA290ABAE55625`, matching the stated build. `main.log` reports "Output written on main.pdf (10 pages, 324996 bytes)", and `main.pdf` is 14 s newer than `main.tex`, so the build is current.

References used: `research/EXEMPLARS_ACL_FAMILY.md`; `research/ACL_100_WRITING_STYLE.md` §6.5-6.6 (conclusion answers the introduction's question, restates 2-3 numbers and boundaries, no future-work list; limitations only limitations, no new results or methods).

Method: word counts were taken from `main.tex` after normalizing citations, math, and formatting commands; the conclusion was checked against the introduction's question (line 29), the four decisions (line 35), the contribution list (line 37), the abstract's scope sentence (line 23), and the Results numbers (lines 173-230); copied phrasing was checked as shared 5-grams against the three exemplar full texts.

**Short answer:** The conclusion is well written and ends correctly on scope and quality, and the Limitations are structurally right and cover the reviewer's obvious objections. But the conclusion re-asks a *different* question from the introduction and misstates the four-decision framing (lifetime is missing; the token buffer is substituted for one of the four). Those are two P1 story issues. The numbers are also a full recap rather than the 2-3 headline numbers the style asks for, and the Limitations never say plainly that generation quality was not evaluated. Two P1s: **REWRITE (targeted)**, not a restructure.

---

## 1. Q1: Does the conclusion answer the exact question the introduction asked, in the same terms?

### 1.1 The question

- Introduction (line 29): "We ask how to turn this stateful chain into a stable execution object."
- Conclusion (line 253): "We asked why CUDA Graph replay cannot be used directly for batch-1 GDN decoding."

These are not the same question. The introduction asks a constructive question about the whole stateful chain; the conclusion asks a diagnostic question about one arm (graph replay). The conclusion's question is closer to the abstract's problem framing (line 23, "graph replay needs stable addresses and eager decoding rebinds ...") than to the introduction's question. It also makes the A1/A2 kernel rungs look off-topic, even though the conclusion then reports them.

### 1.2 The four decisions

The introduction maps all four (line 35): "Each layer owns fixed-address buffers (allocation), the pool lives for the session (lifetime), the kernels write in place (writer), and the decode step is captured once (binding)."

The conclusion (line 253) says: "StateArena fixes the four decisions for the session---per-layer fixed-address $S/C$, a persistent token buffer, in-place updates, and one capture".

| Decision | Introduction term | Conclusion term | Status |
|---|---|---|---|
| Allocation | per-layer fixed-address buffers | per-layer fixed-address $S/C$ | present |
| Lifetime | one pool per session | — | **missing** |
| Writer | in-place kernels | in-place updates | present |
| Binding | one capture | one capture | present |
| (not one of the four) | persistent token buffer | persistent token buffer | **substituted** |

The conclusion names "state ownership" but does not answer in the paper's own four-decision terms. A reader who learned the framing from the introduction cannot check it against the conclusion.

---

## 2. Q2: 2-3 headline numbers and their boundaries, or a full recap?

The conclusion contains eight numeric items: 1.06, 1.13, 2.328, 2.468, 2.621 [2.594, 2.650], 2.782 [2.748, 2.817], 50/50, and 5/5. The style reference asks for 2-3 numbers plus boundaries.

The totals are correctly given with confidence intervals, which is the right headline. But the A1/A2 pair, the graph increment, and both correctness counts make this a recap of the abstract and Table 2 rather than a closing restatement. There is also a notation problem: "A1/A2 give 1.06$\times$/1.13$\times$" uses the slash for two *arms*, while "2.328$\times$/2.468$\times$" uses the same slash for two *checkpoints*. The reader has to re-learn the convention inside one sentence.

---

## 3. Q3: Does it end on scope/quality rather than a hedge chain or future-work list?

**Pass.** The last sentence is a scope statement ending in "we make no quality claim", and there is no future-work list. This is the correct ending per §6.6.

One note: the sentence immediately before it ("A0 already uses the same pool, so we do not estimate ownership's additive contribution") is a limitation placed just before the close. It is honest and matches §5.2, but it takes 14 words of a 181-word conclusion. It is not a hedge chain, so this is a note, not a defect.

---

## 4. Q4: Consistent with the abstract's final scope sentence and the introduction's contributions (no new claims)?

| Claim in the conclusion | Backed by | Status |
|---|---|---|
| 1.06$\times$/1.13$\times$ for A1/A2 | Table 2: 1.056/1.126 and 1.059/1.127 | consistent (rounded) |
| 2.328$\times$/2.468$\times$ graph replay on A2 | Table 2, A3 vs A2 | consistent |
| 2.621$\times$ [2.594, 2.650], 2.782$\times$ [2.748, 2.817] | Table 2, A3 vs A0 | consistent |
| Graph and A2 agree 50/50 | Table 3 | consistent |
| 5/5 full-state check | Table 3 (rel-L2 0) | consistent |
| Two D=256 checkpoints reproduce the decomposition | §5.6 | consistent (same family; the paper says weight-level reproduction) |
| A0 uses the same pool; no ownership estimate | §5.2 | consistent |
| Scope: batch-1, 16 tokens, two checkpoints, one 4GB GPU, 127-token prefill | §4.1-4.5 | consistent |

Abstract's final scope sentence: "Results are decode-only; we make no quality claim." The conclusion says the same in more detail and adds no new claim. The introduction's three contributions (state-ownership framing, StateArena runtime, four-arm decomposition) are all represented. **Pass.**

One wording caveat: "The answer is state ownership, not a defective capture primitive" asserts a negative about the capture primitive, but the Limitations say "We do not report a failure control for naive capture" (line 261). The claim is a mechanism argument from the address contract, not an experimental result. It should be phrased as the obstacle, not as a tested property of the primitive (P2-3 below).

---

## 5. Q5: Limitations

Three paragraphs, in the required order: Speed scope, Evidence scope, Correctness scope. Each stays a limitation.

### Coverage of the items a reviewer would immediately ask

| Reviewer question | Where covered | Status |
|---|---|---|
| Naive-capture control | Correctness scope, sentence 1 | yes |
| Dictionary-vs-arena timing control | Correctness scope, sentence 1 | yes |
| One GPU | Evidence scope ("one RTX 3050 Ti Laptop GPU") | yes |
| Two same-family checkpoints | Evidence scope | yes |
| E36 / request study n=1 per cell | Evidence scope ("one measurement per cell", "one English Markdown source", "no prompt-level confidence interval") | yes |
| No quality evaluation | Correctness scope ("not for broad quality non-inferiority") | **partial / implicit** |
| Short decode horizon (16 steps) | Evidence scope; Correctness scope ("longer decode TPOT is untested") | yes |
| Batch-1 only | Evidence scope | yes |
| 127-token prefill | Evidence scope | yes |
| Tile confound in A0$\rightarrow$A1 | Evidence scope | yes |
| Capture cost excluded from TPOT | Correctness scope | yes |
| Random-token inputs, not natural language | Correctness scope | yes |
| Precision | Evidence scope | yes |
| FLA oracle is short-sample only | Correctness scope | yes |

### Smuggled results?

No *new* result or method is introduced. The Speed paragraph quotes 91-99% prefill share and 1.007-1.386$\times$; both already appear in §5.8 and both are used negatively, to bound the claim. The Correctness paragraph's "Exactness is established for graph versus fused-conv and for the limited full-state seeds" restates a positive result, but it is immediately bounded ("not for broad quality non-inferiority"). That is limitation framing, not a smuggled claim.

### Missing

The one genuinely missing item is a plain statement that generation quality was not evaluated. "Not for broad quality non-inferiority against the base model" says a quality claim is not established; it does not say no quality evaluation was run. A reviewer will ask. Add one sentence (P2-4).

---

## 6. Q6: Length

Measured (citations, math, and formatting normalized):

| Part | Words | Target | Verdict |
|---|---|---|---|
| Conclusion | 181 | ~190 | appropriate |
| Limitations | 246 (Speed 39, Evidence 98, Correctness 103) | ~300 | acceptable but ~50 short |
| Abstract (for comparison) | 206 | — | — |

The conclusion is on target. The Limitations are under the ~300 guide but cover every required item, so I would not pad them. Adding the explicit quality sentence (P2-4) brings them to roughly 265; that is the only addition worth making. Length is not a P1.

---

## 7. Q7: Copied phrasing from exemplars

No copied phrasing. A 5-gram comparison of the conclusion and limitations against the full texts of DSD, QST, and SWS returns **0 shared 5-grams** for each. The shared structure (restate the question, answer, give the headline numbers, scope the claim) is the move the references ask us to imitate, not a sentence.

---

## 8. Issues and concrete replacements

### P0 (story broken) - none

### P1 (should fix)

**P1-1. Conclusion: it re-asks a different question from the introduction.**
- Current: "We asked why CUDA Graph replay cannot be used directly for batch-1 GDN decoding."
- Why: the introduction's question is "how to turn this stateful chain into a stable execution object" (line 29). The current question narrows the paper to graph replay and does not set up the kernel-plateau rungs that follow.
- Replace with:
> We asked how to turn the per-token stateful chain of batch-1 GDN decoding into a stable execution object.

Keep the next sentence, but drop "not a defective capture primitive" (see P2-3):
> The answer is state ownership: in an unmodified eager path, $S/C$ and the token tensor are created or rebound every step, so capture records stale addresses and replay cannot follow the current binding.

**P1-2. Conclusion: the four decisions are misstated.**
- Current: "StateArena fixes the four decisions for the session---per-layer fixed-address $S/C$, a persistent token buffer, in-place updates, and one capture---so the per-layer \texttt{data\_ptr} is unchanged across capture while the token input and logits output stay fixed."
- Why: lifetime is missing, and the token buffer is a mechanism, not one of the four decisions (allocation, lifetime, writer, binding).
- Replace with:
> StateArena fixes all four for the session: per-layer arenas fix allocation, one pool per session fixes lifetime, in-place kernels fix the writer, and one capture fixes binding; a persistent token buffer keeps the graph input fixed. The per-layer \texttt{data\_ptr} is therefore unchanged across capture, and the token input and logits output stay fixed.

### P2 (polish)

**P2-1. Conclusion: full numeric recap and an ambiguous slash.**
- Current: "The four-arm ladder separates the effects: A1/A2 give 1.06$\times$/1.13$\times$, graph replay on A2 adds 2.328$\times$/2.468$\times$, and the totals are 2.621$\times$ [2.594, 2.650] and 2.782$\times$ [2.748, 2.817]."
- Why: eight numeric items; the slash means arms here but checkpoints two clauses later. The style asks for 2-3 numbers and boundaries.
- Replace with:
> Kernel fusion alone plateaus at 1.13$\times$; graph replay on the same kernels reaches 2.621$\times$ [2.594, 2.650] and 2.782$\times$ [2.748, 2.817] over A0.

If the graph increment must stay in the conclusion, add it in words, not with a second slash:
> ... over A0 (the graph step alone is 2.328$\times$ on GDN-340M and 2.468$\times$ on Kestrel).

**P2-2. Conclusion: "not a defective capture primitive" claims more than the evidence.**
- Current: "The answer is state ownership, not a defective capture primitive: ..."
- Why: no naive-capture failure control is reported (line 261); the claim comes from the address contract. "Defective" also attributes a fault to the primitive that was never tested.
- Replace with:
> The obstacle is state ownership, not the capture primitive itself: ...

**P2-3. Limitations: no explicit statement that generation quality was not evaluated.**
- Current: "Exactness is established for graph versus fused-conv and for the limited full-state seeds, not for broad quality non-inferiority against the base model; the FLA reference anchors short-sample semantics only."
- Replace with:
> Exactness is established for graph versus fused-conv and for the limited full-state seeds, not for broad quality non-inferiority against the base model. We do not evaluate generation quality on downstream tasks or benchmarks; the FLA reference anchors short-sample semantics only.

**P2-4. Conclusion: the abstract's "decode-only" wording is not echoed exactly.**
- Current: "The scope is batch-1, 16 greedy decode tokens, two same-family checkpoints, one 4GB GPU, and a 127-token prefill; we make no quality claim."
- Replace with:
> The scope is decode-only: batch-1, 16 greedy decode tokens, two same-family checkpoints, one 4GB GPU, and a 127-token prefill; we make no quality claim.

---

## 9. Sentence-level summary

- Copied phrasing: none (0 shared 5-grams with all three exemplars).
- "We": three uses in the conclusion ("We asked", "we do not estimate", "we make no quality claim"). Appropriate for a closing paragraph; no third-person self-reference.
- Tense: consistent - past for the question, present for the answer, the design, and the scope.
- Longest sentences: the answer sentence (~40 words) and the StateArena sentence (~40 words). Both are controlled by a colon or an em-dash list, so they read; splitting them is optional.
- The conclusion duplicates the abstract's numbers almost one for one; trimming to the totals (P2-1) would remove that redundancy.

---

## 10. Verdict

The Limitations are in good shape: three paragraphs, no smuggled claims, and every reviewer objection except an explicit no-quality-evaluation sentence is covered. The conclusion is the part that needs work: it asks a different question from the introduction and lists the four decisions with lifetime missing and the token buffer substituted. Those are two P1 fixes; the number recap and the capture wording are P2.

**REWRITE (targeted).**

Re-check (10 pages, 325,136 bytes, SHA256 `6E5412C45E785F6084C95617607BBF21914CBEA748D8859A01F5AF7CE3E1159E`): P1-1 and P1-2 closed; no new P0/P1. **PASS**
