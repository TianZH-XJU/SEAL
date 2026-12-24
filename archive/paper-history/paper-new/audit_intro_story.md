# Introduction storytelling audit

Scope: Section 1 Introduction, `D:\experiment-tzh\paper-new\main.tex` lines 26-37 (five paragraphs, `\section{Introduction}` to `\begin{figure*}`). Read-only review; no changes were made to `main.tex`.

References used: `research/EXEMPLARS_ACL_FAMILY.md` (QST, DSD, SWS moves), `research/ACL_100_WRITING_STYLE.md` §4, §6.1, §9.3.

Method: paragraph jobs were checked against the five-paragraph blueprint; word counts were taken from `main.tex` with `\cite{...}` removed and each inline math expression counted as one token; the exemplar intros (`research/exemplars/{qst,dsd,sws}.txt`) were checked for verbatim overlap. `paper-new/main.pdf` is stale (its Introduction text differs from `main.tex`), so it was not used for layout measurement.

**Short answer:** the five-paragraph skeleton is present and in the right order, with no P0 defect. The story is weakened by one unmeasured causal claim (¶1), one gap statement broader than the paper's own Related Work concession (¶2), a turn that is stated as fact and then defended (¶3), a design paragraph that never names the method and ends with a duplicated arm list (¶4), and a contributions paragraph with no scope statement and a backward roadmap (¶5). These are targeted fixes, not a restructure.

---

## 1. Paragraph jobs (Q1)

| ¶ | Instructed job | What the paragraph actually does | Verdict |
|---|---|---|---|
| 1 | workload/cost | Opens on batch-1 GDN decoding, gives the per-token dispatch count, states the latency claim, asks the question | One job. Pass. |
| 2 | two camps + flaw | Kernel camp + `However`; graph/serving camp + `However`; shared gap sentence | One job. Pass, but the shared *assumption* is only implied. |
| 3 | first experiment + turn | A1/A2 numbers, explicit turn, eager-rebinding explanation, **and a defense of the missing naive-capture arm** | **Two jobs.** The defense belongs in Limitations. |
| 4 | ownership/design | Four decisions, the shape/capacity insight, mechanisms, **and the A0-A3 arm list** | **Two jobs.** The arm list duplicates Figure 1 and §4.1. |
| 5 | results/contributions | Headline numbers, correctness, three contributions, pointer to Section 2 | One job, but the roadmap points backwards only and the scope statement is missing. |

No paragraph has no job. ¶5 doing results + contributions + roadmap is the intended single job of the fifth paragraph; the issue there is quality, not job count.

---

## 2. Question-by-question findings

### Q2. ¶1: workload and cost

**Pass on the opening.** The first sentence starts on the workload ("In batch-1 decoding of a 24-layer Gated DeltaNet"), not on a field. There is no "LLMs have attracted..." move.

**Half-pass on the cost.** "the reference convolution alone makes about six dispatcher calls per layer, on the order of one hundred per token" is concrete, but it is an implementation count, and the paper itself says so in Methods ("implementation count, not a profiler measurement", line 99). It is weaker than QST's 780GB or SWS's 100-400 ms because it is not a measured latency. The paper does have a measured anchor (A0 at 25.92/27.28 ms per token, Table 2), which could be previewed.

**P1: the binding claim is not delivered.**

> Latency is therefore dominated by launching the chain and by binding the state tensors it reads and writes, not by floating-point arithmetic.

The launch half is consistent with the A1/A2 ceiling. The binding half is never isolated: Results say "State ownership is the premise for replay, but A0 already uses the same pool, so this ablation does not separately estimate its additive contribution" (line 170), and the Conclusion repeats it (line 247). As written, ¶1 promises a cost decomposition the paper explicitly declines to estimate.

### Q3. ¶2: two camps, each with a limitation

**Pass.** Each camp literally gets a `However`:

- Kernel: "However, a faster kernel changes arithmetic and memory access inside a step, not who owns $S/C$ between steps."
- Graph/serving: "However, replay records device pointers and does not re-resolve Python objects, while serving systems optimize requests, KV pages, and calls rather than dense recurrent state."

This is the QST PEFT/QLoRA move (one camp, one limitation, repeated), and it works: the gap accumulates instead of being announced.

**P2: the shared assumption is stated as a consequence, not as an assumption.** "Both lines therefore leave the lifetime of $S/C$ to the framework, which rewrites $S$ in full and shifts $C$ every token" describes the outcome. The assumption behind it is "both treat $S/C$ as per-step temporaries that may be rebound." Stating that directly would make the gap mechanical rather than incidental.

**P1: the gap is absolute, but the paper concedes proximity.** Related Work says Execution-State Capsules "binds recurrent and convolution state into static buffers with captured plans" and "We do not claim to be the first to place recurrent state in a CUDA Graph" (line 75). The intro's "Both lines therefore leave..." has no hedge and reads as "nobody has done this." The abstract already has the correct hedge: "To our knowledge, neither side treats the per-token lifetime of the recurrent state in steady-state decoding as the object to fix."

**P2 citation note:** in ¶2, `Che18e` is attached to the PyGraph clause, but in Related Work it is the TVM/TASO citation. Either drop it here or give it its own clause.

### Q4. ¶3: the pivot

**Pass on the pivot type.** "We began with the obvious experiment" is a what-we-did-first pivot, DSD-style, not a thesis announcement. Good.

**Pass on explicitness of the turn.** "The plateau is the turn of the paper: the remaining cost is not in the arithmetic we removed but in the per-token lifecycle of the state" is unmistakably the counter-intuitive finding.

**P2: the pivot sentence does not match the experiment it reports.** The sentence says to fuse "the two kernels that touch state most often, the recurrent update and the short convolution," but the numbers are for A1 (recurrent only) and then A2 (adds convolution). The ladder should be named as a ladder.

**P1: the turn is stated as fact.** The lifecycle attribution is a hypothesis; no arm isolates it. The earlier draft in the shipped PDF said "Our hypothesis is that the remaining cost lies in..." The current text drops the hedge. The Results and Conclusion keep it, so the intro should too.

**P1: the last sentence is a second job.**

> We do not report a naive-capture arm: the address contract predicts stale state, and the Limitations record the missing failure control.

This is honest, but it stops the turn from flowing into ¶4 and it spends a sentence on what the paper does not do. Limitations already records it (line 255). See the replacement below.

**P2: checkpoint order is never identified.** "1.056$\times$/1.059$\times$ (A1)" does not say which value belongs to GDN-340M and which to Kestrel.

### Q5. ¶4: design follows the finding

**Pass on the derivation.** "Across tokens only values change, not shape or capacity, so all four decisions can be fixed for a session" is the strongest sentence in the section: it turns the observation into the design.

**Partial on the four decisions-to-mechanisms mapping.**

> Each layer owns fixed-address buffers, the next token is written into a persistent device buffer, the recurrent and convolution kernels update state in place, and the four decisions stay fixed while we vary only kernels and replay.

- Allocation: mapped ("fixed-address buffers").
- Writer: mapped ("update state in place").
- Lifetime: only implied ("for a session" in the previous sentence).
- Binding: not mapped; "the four decisions stay fixed while we vary only kernels and replay" describes the experimental control, not the mechanism.
- The persistent token buffer is a fifth item that is not one of the four decisions.

**P1: StateArena is never announced here.** The method is named for the first time in ¶5's contribution list ("(ii) the StateArena runtime"). The shared exemplar template expects a first-person announcement of what the paper presents or studies. ¶4 is where it belongs.

**P1: the arm list is a second job.** Figure 1 and its caption already define A0-A3, and §4.1 defines them again (line 151). The list adds no design information to ¶4.

### Q6. ¶5: contributions and ending

**Partial on concreteness and order.** The three contributions are ordered (framing → runtime → decomposition), but they are noun phrases, not verb + object, and none is tied to a section.

**P2: the ending is a backward roadmap.**

> Section~\ref{sec:related} explains why prior work leaves this gap.

It is not a reverse summary, so it passes the letter of the check, but it sends the reader back to Section 2 instead of forward through the paper. A full roadmap (Section 2 positions, Section 3 derives, Section 4 evaluates) is the exemplar ending.

**P2: no scope statement.** The exemplar template ends on headline numbers, then a scope statement. The abstract and conclusion have "decode-only; no quality claim"; the intro does not. The intro also never names the metric (TPOT) in ¶5.

### Q7. Sentence-level imitation

**No copied phrasing.** I compared the three exemplar introductions against the section. No distinctive string reappears. The closest overlaps are structural, and they are the moves the references explicitly ask us to imitate:

- Two camp sentences each closed by `However, ...` (QST: "However, PEFT methods necessitate..."; "However, QLoRA does not consider..."). StateArena shares only the discourse marker and the pattern, not the wording.
- A what-we-did-first pivot (DSD: "this paper first focuses on understanding the key factors"). StateArena: "We began with the obvious experiment." Different construction, no overlap.

**"We" usage:** six agentive occurrences (We ask, We began, We do not report, We therefore treat, we vary, Our contributions). Good density. The only third-person self-reference is "the turn of the paper", which is meta and should go with the P1 rewrite.

**Tense:** consistent. Present for claims, past for the experiment narrative ("We began"), conditional where the paper has no measurement ("a captured graph would replay stale addresses"). The conditional is appropriate given the missing failure control.

**Sentence length** (citations removed, math collapsed):

| ¶ | sentence lengths | max | avg |
|---|---|---|---|
| 1 | 38, 36, 22, 13 | 38 | 27.2 |
| 2 | 7, 23, 18, 28, 25, 21 | 28 | 20.3 |
| 3 | 29, 13, 26, 30, 21 | 30 | 23.8 |
| 4 | 26, 19, 37, 11, 23 | 37 | 23.2 |
| 5 | 21, 15, 25, 8 | 25 | 17.2 |

The 38-word ¶1 opener and the 37-word ¶4 mechanism sentence should be split.

### Q8. Does the intro promise exactly what the paper delivers?

| Promise in the intro | Delivered? | Evidence |
|---|---|---|
| A1/A2 = 1.056/1.059, 1.126/1.127 | Yes | Table 2 |
| A3 = 2.621/2.782 over A0 | Yes | Table 2 |
| Graph step alone = 2.328/2.468 | Yes | Table 2 (A3 vs A2) |
| Graph and fused-conv agree 50/50 | Yes | Table 3 |
| Five-seed full-state check exact | Yes | Table 3 (5/5, rel-L2 0) |
| Two checkpoints | Yes, same family | §4.1 |
| "Stable execution object" | Yes | §3 ownership contract |
| **"Binding ... dominated"** | **No** | Not isolated; see P1 |
| **"Both lines leave the lifetime..."** | **Overstated** | Related Work concedes Su26d |

**No forbidden claim:** the intro makes no quality claim and no cross-architecture claim. It says "two checkpoints" and never generalizes beyond them. That is correct. The only problem is the reverse direction: the scope statement is absent, so the reader is not told that the evidence is decode-only, same-family, single-GPU.

### Q9. Length

| Part | Words |
|---|---|
| ¶1 | 109 |
| ¶2 | 122 |
| ¶3 | 119 |
| ¶4 | 116 |
| ¶5 | 69 |
| **Introduction** | **535** |
| **Related Work** (lines 69-75) | **342** |
| **Front matter** | **877** |

Target from the references: Introduction 0.9-1.1 columns, Related Work 0.5-0.7 columns, and the §10 checklist caps the two together at 1.5 columns.

At ACL two-column density (roughly 450-550 words per column for dense technical text), 877 words is about **1.6-2.0 columns**. Even at the most generous 550 words/column it is 1.6 columns; at 500 it is 1.75. It is therefore **at or over the ceiling, not comfortably inside it**. The Introduction alone (535) is about 1.0-1.2 columns, at the top of its 0.9-1.1 target.

The P1 fixes are mostly quality fixes and roughly length-neutral. Removing the ¶3 defense (~24 words) and the ¶4 arm list (~26) is offset by the method announcement, the hypothesis hedge, the ¶2 hedge, and the scope clause (~35-40 words). Net savings are only ~15-20 words. To reach 1.5 columns at ~500 words/column (750 words), about 100-120 more words must come out, most cheaply from ¶2's citation clusters and Related Work.

---

## 3. Issues and concrete replacements

### P0 (story broken) - none

### P1 (should fix)

**P1-1. ¶1: the binding claim exceeds the paper's evidence.**
- Current: "Latency is therefore dominated by launching the chain and by binding the state tensors it reads and writes, not by floating-point arithmetic."
- Why: the dispatch count supports launch overhead; binding is not isolated (Results line 170; Conclusion line 247).
- Replace with:
> Latency is therefore dominated by launching the chain rather than by floating-point arithmetic, and the state tensors are rebound every step. We ask how to turn this stateful chain into a stable execution object.
- If the binding attribution is a red line, it must be marked as a hypothesis ("we suspect") or backed by a control; otherwise this is the one sentence that promises more than Section 4 delivers.

**P1-2. ¶2: the gap is stated more broadly than the paper can defend.**
- Current: "Both lines therefore leave the lifetime of $S/C$ to the framework, which rewrites $S$ in full and shifts $C$ every token."
- Why: Related Work concedes Execution-State Capsules binds state with captured plans, and the paper says "We do not claim to be the first to place recurrent state in a CUDA Graph" (line 75).
- Replace with:
> To our knowledge, neither line treats the per-token lifetime of $S/C$ in steady-state decoding as the object to fix: the framework still rewrites $S$ in full and shifts $C$ every token.
- This is the abstract's hedge (line 23) and keeps the gap specific.

**P1-3. ¶3: hypothesis stated as fact, plus meta phrasing.**
- Current: "The plateau is the turn of the paper: the remaining cost is not in the arithmetic we removed but in the per-token lifecycle of the state."
- Why: no arm isolates the lifecycle contribution, and "the turn of the paper" tells the reader that this is the turn instead of letting the numbers make the turn. The shipped PDF's earlier draft had an explicit "Our hypothesis".
- Replace with:
> Kernel fusion alone therefore plateaus at 1.13$\times$: the arithmetic we removed was not the main cost, and we hypothesize that the rest lies in the per-token lifecycle of the state.

**P1-4. ¶3: the last sentence is a second job.**
- Current: "We do not report a naive-capture arm: the address contract predicts stale state, and the Limitations record the missing failure control."
- Why: it delays the transition into the design, and Limitations already records it (line 255).
- Replace with: delete. If a red line requires it in the introduction, make it a footnote:
> \footnote{We do not report a naive-capture arm: the address contract predicts stale state; see the Limitations.}

**P1-5. ¶4: StateArena is never announced, and two of the four decisions have no mechanism.**
- Current (sentence 1): "We therefore treat state ownership as the object to fix: where $S/C$ are allocated, how long they live, who writes them, and when they are bound."
- Replace with:
> We therefore present StateArena, a runtime built on state ownership: where $S/C$ are allocated, how long they live, who writes them, and when they are bound.
- Current (sentence 3): "Each layer owns fixed-address buffers, the next token is written into a persistent device buffer, the recurrent and convolution kernels update state in place, and the four decisions stay fixed while we vary only kernels and replay."
- Replace with:
> Per-layer arenas fix allocation, one pool per session fixes lifetime, in-place recurrent and convolution kernels fix the writer, and one capture fixes binding; the next token is written into a persistent device buffer.
- This gives a one-to-one mapping and drops the 37-word sentence.

**P1-6. ¶4: the arm list duplicates Figure 1.**
- Current: "A0 is the two-pass eager baseline, A1 fuses the recurrent update, A2 adds the fused convolution, and A3 adds only capture/replay to A2."
- Why: Figure 1's caption and §4.1 already define the arms.
- Replace with: delete. Define A3 at first use in ¶5:
> A3, which adds only capture/replay to A2, reaches 2.621$\times$ and 2.782$\times$ decode TPOT over the two-pass eager baseline A0 ...

### P2 (polish)

**P2-1. ¶3: the described experiment does not match the reported ladder.**
- Replace the first sentence with:
> We began with the obvious experiment: how far does kernel fusion alone get? A1 fuses the recurrent update, the kernel that touches state most often, and A2 adds the short convolution.

**P2-2. ¶3 and ¶5: identify which checkpoint each number belongs to.**
- "1.056$\times$/1.059$\times$ (A1; GDN-340M/Kestrel)"
- "2.621$\times$ (GDN-340M) and 2.782$\times$ (Kestrel) decode TPOT"

**P2-3. ¶1: split the 38-word opener and remove the undefined "reference convolution".**
- Replace the first sentence with:
> In batch-1 decoding of a 24-layer Gated DeltaNet, every generated token updates a fixed-shape state $S$ and a short-convolution history $C$ in every layer. Each step also runs embedding, projection, convolution, gating, the delta update, and the MLP \cite{Vas17,Sun23,Gu23,Yan24b,Yan24e}.
- Keep the next sentence, but rename the path: "the baseline convolution path alone makes about six dispatcher calls per layer" instead of "the reference convolution".

**P2-4. ¶2: the stray TVM citation.**
- `Che18e` is attached to the PyGraph clause but is the TVM/TASO citation in Related Work. Drop it from ¶2 (it is already in Related Work) or add "while static-graph compilers rewrite dataflow \cite{Che18e}".

**P2-5. ¶5: contributions, roadmap, scope.**
- Replace the last two sentences with:
> Our contributions are three: (i) state ownership as the object of optimization for recurrent decoding (Section~\ref{sec:methods}); (ii) StateArena, a runtime that fixes allocation, lifetime, writer, and binding (Section~\ref{sec:methods}); and (iii) a four-arm decomposition that separates kernel fusion from graph replay on two checkpoints (Section~\ref{sec:results}). Section~\ref{sec:related} positions this within prior kernel and serving systems; we evaluate decode TPOT only, on two same-family checkpoints, and make no quality claim.
- If length is tight, drop the section references and keep the scope clause; the scope clause is the one that must survive.

**P2-6. ¶2: repeated "attack".**
- "Two lines of work attack this cost" / "attack the other half" / "Both lines". Vary the second one: "Graph and serving systems address the other half".

**P2-7. ¶3: "allocates and rebinds ... every step" is categorical; Methods says "may".**
- Use "may allocate or rebind $S$, $C$, the token tensor, and logits every step" to match line 93.

**P2-8. ¶5: name the metric.** "2.621$\times$ and 2.782$\times$" should say "decode TPOT" once, since that is the only thing the paper claims.

---

## 4. Sentence-level summary

- Copied phrasing: none found. Structural imitation of the two-camp `However` pattern and the what-we-did-first pivot is deliberate and acceptable.
- "We": six agentive uses, good; one meta third-person phrase ("the turn of the paper") to remove.
- Tense: consistent; the conditional "would replay" is honest.
- Longest sentences: ¶1 opener (38), ¶4 mechanism (37), ¶3 turn (30). Split the first two.

---

## 5. Verdict

No paragraph is broken and the five-paragraph skeleton is correct, so this is not a restructure. But six P1 items remain: the unmeasured binding claim (¶1), the unhedged gap (¶2), the unhedged turn and the missing-control defense (¶3), and the missing method announcement plus the duplicated arm list (¶4). Applying the replacements above keeps the story; it does not by itself fix length (net ~20 words saved), so a separate ~100-word trim in ¶2 and Related Work is still needed.

**REWRITE (targeted).**

---

## 6. Re-check after revision

Artifact verified: `main.pdf` is 313,891 bytes with SHA256 `3A54885964DF74D13FC079A15FE53A34D74D48EF43134478B8F503468EA1BB18`, matching the stated hash; `main.log` reports 9 pages / 313,891 bytes, and page 1 contains the revised text ("exposed to launch and binding overhead", "snapshot/restore systems excepted"). The Introduction now measures 468 words (¶1 89, ¶2 108, ¶3 98, ¶4 100, ¶5 73), not ~480.

The message says five P1; my report had six because ¶3 carried two (fact-hedge and second job). All six:

| # | Item | Status |
|---|---|---|
| P1-1 | ¶1 binding dominance | **Closed.** "Exposed to launch and binding overhead, not only floating-point arithmetic" no longer claims a measured decomposition; the magnitude claim is gone. |
| P1-2 | ¶2 unhedged gap | **Closed.** "In steady-state decoding" plus the explicit "snapshot/restore systems excepted [Su26d]" names the nearest neighbor instead of hiding it. That is at least as strong as a generic "to our knowledge" hedge; it matches Related Work's own distinction. (P2: the post-semicolon fragment could read "with snapshot/restore systems as the exception".) |
| P1-3 | ¶3 hypothesis as fact | **Closed.** "Our hypothesis is that the remaining cost lies in the per-token lifecycle" restores the hedge. ("The turn of the paper" remains a P2 meta phrase.) |
| P1-4 | ¶3 naive-capture defense | **Closed.** Removed from ¶3; Limitations (line 255) still records the missing failure control, and Methods (line 105) explains why no ownership ablation is reported. ¶3 now does one job: first experiment + turn. |
| P1-5 | ¶4 announcement + four mappings | **Closed.** "We call the resulting runtime StateArena" plus explicit allocation→fixed-address buffers, lifetime→session pool, writer→in-place kernels, binding→capture once. Four of four. |
| P1-6 | ¶4 arm list duplicates Figure 1 | **Downgraded to P2, not deleted.** The list is now one clause subordinate to "Holding these fixed, we vary only kernels and replay" and points to Figure 1, so it does design work rather than defining the arms a second time. It is still redundant with the caption and §4.1. |

Direct answers:

- **¶3 second job:** no; one job.
- **¶4 four decisions:** yes, all four have mechanisms.
- **¶5:** the section pointer was added, but the contributions are still noun phrases ("the state-ownership framing, ..."), and the §2-only sentence remains. However, the section now ends on the scope statement, which is the more important ending. These were P2 in the original report, and they remain P2, not P1.
- **New P0/P1:** none introduced.

**PASS** (no P1 remains; P2 residuals: the ¶4 arm-list redundancy, the ¶5 noun phrases and §2-only roadmap, "the turn of the paper", and the ¶2 semicolon fragment).
