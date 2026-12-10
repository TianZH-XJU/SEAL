# Related Work story audit (Section 2)

Read-only audit. No paper file was modified.

**Scope:** `D:\experiment-tzh\paper-new\main.tex`, Section 2 Related Work only (lines 66-75, four paragraphs, from `\section{Related Work}` to `\section{Methods}`).

**Artifact verified:**
- `paper-new/main.pdf`: 9 pages, 312,627 bytes.
- SHA256: `096918F7AD8FB3D6A212F12A6305E2B2F717EB445816A88BEB7DE288479BC8FA` - matches the expected value exactly.

**References read:** `research/EXEMPLARS_ACL_FAMILY.md`, `research/ACL_100_WRITING_STYLE.md` (Section 6.2 and Section 10 checklist).

**Word count (whitespace tokens, LaTeX stripped, math as one token):** Related Work 353 words; 345 excluding math. This is ~350, on target.

---

## Verdict at a glance

| Check | Result |
|---|---|
| Four paragraphs, one direction each | PASS - architectures, kernels, serving/graph, closest stateful alternatives |
| Every paragraph ends with a specific gap | PARTIAL - all four end with a gap, but all four use the same "Despite ..." frame |
| Gap specific to state ownership / steady-state decoding | PARTIAL - 2 of 4 name ownership; "steady-state decoding" never appears |
| Argument, not citation list | MOSTLY PASS - every paragraph has an object -> consequence sentence; two openers are lists |
| Honest positioning | PASS - no firstness claim (explicitly disclaimed), no "all linear attention", no quality claim; ESC mechanism acknowledged |
| Length and column budget | Section PASS (0.65 column); front matter OVER (see Q5) |
| Copied phrasing | PASS - no shared 4-gram with the exemplar notes (checked programmatically) |
| Last paragraph -> Methods | PARTIAL - ends on a disclaimer, not a bridge |

**Overall: REWRITE (targeted).** The four-paragraph skeleton, the direction grouping, and every citation can stay. What needs rewriting is the four closing sentences (rhythm + specificity), one opener (P3-3), and the last two sentences of the section.

---

## Paragraph by paragraph

### P1 - "Recurrent linear attention." (architectures)

> Recurrent linear attention replaces the growing attention map with a fixed-size state [...], and DeltaNet, Gated DeltaNet, and Kimi Linear refine how that state is updated [...]. This line is why decoding is stateful at all: $S$ has a shape and an arithmetic contract. What it does not give is a runtime contract---where $S$ is allocated, how long it lives, who writes it, and when it is bound. The framework decides those, rewriting $S$ in full and shifting $C$ every token. Despite this architectural progress, no model specifies the per-token ownership of its own state.

- **Direction:** clear (the architecture line changes the recurrence).
- **Gap:** present, but weak. "no model specifies the per-token ownership of its own state" conflates a *model* with a *runtime*: the previous sentence correctly says the framework decides ownership, and models are not the thing that could specify it. It also never names steady-state decoding.
- **Specificity:** mentions ownership, but reads as a general "architectures don't do runtime" observation rather than a gap our thesis fills.
- **Argument vs list:** argument. "This line is why decoding is stateful at all: $S$ has a shape and an arithmetic contract. What it does not give is a runtime contract" is the best object -> consequence move in the section.
- **Overclaim to fix:** "why decoding is stateful at all" is too broad - a KV-cached Transformer decoder is also stateful. Qualify to the dense recurrent state.
- **Replacement (paragraph tail):**

> This line is why batch-1 decoding carries a dense recurrent state at all: $S$ has a shape and an arithmetic contract. What it does not give is a runtime contract---where $S$ is allocated, how long it lives, who writes it, and when it is bound in steady-state decoding. The framework decides those, rewriting $S$ in full and shifting $C$ every token. Architectural progress has not made the state an owned object: no runtime fixes its per-token allocation, lifetime, writer, or binding.

This removes one "Despite", names steady-state decoding, and makes the gap about the runtime rather than the model.

### P2 - "Kernel efficiency." (kernels)

> Kernel work attacks the inside of a step: FlashAttention and FlashDecoding++ reduce memory traffic, FlashRNN specializes recurrent kernels, and Triton supplies the implementation path [...]. Each makes the arithmetic cheaper or the memory access better; none changes who owns $S/C$ between steps. Our A1/A2 arms probe this boundary: fusing the recurrent update and the short convolution still leaves the speedup at 1.13$\times$. Despite strong kernel progress, the per-token binding cost is untouched.

- **Direction:** clear.
- **Gap:** stated **twice**. "none changes who owns $S/C$ between steps" and then "the per-token binding cost is untouched." The second adds no information and uses the generic "Despite strong kernel progress" frame.
- **Specificity:** "per-token binding cost" is close to our thesis but does not say ownership or steady-state decoding.
- **Argument vs list:** the opener is a citation list (4 works, 7 cites in one sentence), but the A1/A2 sentence recovers the argument by quantifying the boundary. This is exactly what ACL_100_WRITING_STYLE 6.2 asks for the kernel line.
- **Replacement (paragraph tail):**

> Each makes the arithmetic cheaper or the memory access better, but none changes who owns $S/C$ between steps. Faster arithmetic, however, does not touch the per-token rebinding of $S/C$: our A1/A2 arms probe this boundary, and fusing the recurrent update and the short convolution still tops out at 1.13$\times$.

One gap sentence instead of two, one "however" instead of a fourth "Despite", and the measurement stays.

### P3 - "Serving and graph systems." (serving/graph)

> Serving systems optimize requests, KV caches, scheduling, and placement [...]; FlashInfer plans attention calls [...], PyGraph extends graph coverage [...], and TVM/TASO rewrite static dataflow [...]. Their objects are requests, KV pages, calls, and static graphs---not a dense state rewritten in place every token. Despite these advances, to our knowledge no serving system models the lifetime of $S/C$ as an ownership decision.

- **Direction:** clear.
- **Gap:** good and specific - lifetime as an ownership decision. But "Despite these advances" is the third identical frame, and "to our knowledge" appears again in P4.
- **Argument vs list:** the first sentence is **the most list-like sentence in the section**:

> Serving systems optimize requests, KV caches, scheduling, and placement [Kwo23, Yu22, Agr23, Zho24b, Pat23, Zhe23b]; FlashInfer plans attention calls [Ye25b], PyGraph extends graph coverage [Gho25], and TVM/TASO rewrite static dataflow [Che18e, Jia19b].

  Nine citations before any consequence. The next sentence does the argumentative work, so the fix is small: keep the list but let it flow into the consequence, or trim to the strongest three cites.
- **Replacement (paragraph tail, and a small opener fix):**

> Serving systems optimize requests, KV caches, scheduling, and placement [...], while FlashInfer plans attention calls [...], PyGraph extends graph coverage [...], and TVM/TASO rewrite static dataflow [...]. Their objects are requests, KV pages, calls, and static graphs---not a dense state rewritten in place every token. What remains missing is not a better request or graph planner but a runtime that treats the lifetime of $S/C$ as an ownership decision.

### P4 - "Stateful alternatives." (closest work)

> The closest systems solve parts of this problem while optimizing different objects: snapshots, materialized state, or launch overhead. Execution-State Capsules binds recurrent and convolution state into static buffers with captured plans, and its KV-only ablation shows that binding KV alone is insufficient; but it targets snapshot/restore and first-token latency [...]. DeltaLog and ReplaySSM change how state is materialized [...], while MPK, Ada-MK, and FlashFormer target multi-GPU task graphs or Transformer launch overhead [...]. Despite this proximity, to our knowledge none isolates the per-token ownership cost or measures it against the kernel-fusion plateau. We keep the dense representation, write it in place, and replay one captured step; we do not claim to be the first to place recurrent state in a CUDA Graph.

- **Direction:** clear, and this is the strongest paragraph.
- **Closest-work honesty:** PASS. It states ESC's mechanism ("binds recurrent and convolution state into static buffers with captured plans"), credits its KV-only ablation, and then distinguishes the object it optimizes (snapshot/restore, first-token latency). It does not claim ESC does nothing.
- **Gap:** the most specific in the section - "none isolates the per-token ownership cost or measures it against the kernel-fusion plateau." This is exactly our thesis plus our decomposition.
- **Rhythm:** fourth "Despite" in four paragraphs ("Despite this proximity" is also an awkward collocation).
- **Transition (Q7):** PARTIAL. "replay one captured step" leads toward Methods, but the reader's last impression is the defensive "we do not claim to be the first..." disclaimer.
- **Replacement (last two sentences):**

> To our knowledge, none of these systems isolates the per-token ownership cost, and none measures it against the kernel-fusion plateau. We keep the dense representation, write it in place, and replay one captured step. We do not claim to be the first to place recurrent state in a CUDA Graph; Section~\ref{sec:methods} shows what ownership adds to that placement.

Now the paragraph ends on a bridge into Methods, and the no-firstness claim is still explicit.

---

## Section-level checks

### Q3 - Most list-like sentence
Quoted above: P3's opening sentence (nine cites, no consequence until the following sentence). Runner-up: P2's opening sentence. Everything else is argument-shaped; each paragraph contains at least one object -> consequence sentence ("Their objects are ...", "The closest systems solve parts ... while optimizing different objects", "Each makes ... but none changes ...").

### Q5 - Length and column estimate
- Related Work: **353 words = 0.65 column** at 540 words/column. Within the 0.5-0.7 column target for 6.2.
- Introduction: the brief states 468 words. I could not reproduce that on the current source: I measure **577 words** excluding math (518-629 depending on how math and citations are counted). The .tex and .pdf timestamps are 8 seconds apart, so the source is the compiled one.
- Front matter:
  - Using the stated 468: 468 + 353 = **821 words -> 1.52 columns**.
  - Using my measured Introduction: 577 + 353 = **930 words -> 1.72 columns**.
- Either way the Introduction + Related Work total is at or above the 1.5-column guideline. Related Work itself is fine; the trim should come mostly from the Introduction. The P2 rewrite above already saves ~15 words by merging P2's duplicated gap.

### Q6 - Copied phrasing and rhythm
- No copied phrasing: no shared 4-gram or 5-gram between Section 2 and `EXEMPLARS_ACL_FAMILY.md` (checked programmatically).
- Rhythm is the problem: **four consecutive paragraph-final "Despite ..." constructions** (Despite this architectural progress / Despite strong kernel progress / Despite these advances / Despite this proximity). "However" appears zero times in the section. Vary at most one "Despite" and let the others be plain clause-level gap statements (replacements above).

### Q7 - Transition into Methods
See P4. Current ending is a disclaimer; replacement ends with `Section~\ref{sec:methods} shows what ownership adds to that placement.`

### Honesty checks (Q4)
- Firstness: no firstness claim; P4 explicitly disclaims it. PASS.
- "All linear attention": absent. PASS.
- Quality claim: absent. PASS.
- Closest mechanism acknowledged: PASS (P4, ESC).
- One overbroad sentence to qualify: P1 "why decoding is stateful at all" (see P1).

---

## Findings

### P0 - story broken
None.

### P1 - should fix

| ID | Location | Problem | Fix |
|---|---|---|---|
| RW-1 | P1-P4 closing sentences | Four identical "Despite ..." frames; the gap sentences read as a template | Keep at most one "Despite"; use the clause-level replacements above |
| RW-2 | P1 last sentence | "no model specifies the per-token ownership of its own state" conflates model and runtime, contradicts "The framework decides those", and omits steady-state decoding | "Architectural progress has not made the state an owned object: no runtime fixes its per-token allocation, lifetime, writer, or binding." |
| RW-3 | P2 last sentence | Gap stated twice ("none changes who owns S/C" then "per-token binding cost is untouched"); the closer is generic | Merge into: "Faster arithmetic, however, does not touch the per-token rebinding of $S/C$: our A1/A2 arms probe this boundary, and ... still tops out at 1.13$\times$." |

### P2 - polish

| ID | Location | Problem | Fix |
|---|---|---|---|
| RW-4 | P1 | "why decoding is stateful at all" is overbroad (KV-cached Transformers are stateful too) | "why batch-1 decoding carries a dense recurrent state at all" |
| RW-5 | P3 opening | Most list-like sentence: nine citations before a consequence | Keep the list but flow it into the consequence ("..., while FlashInfer ..."), or trim to the strongest three cites |
| RW-6 | P4 ending | Ends on a firstness disclaimer instead of a bridge | Move the disclaimer before a final `Section~\ref{sec:methods} ...` sentence |
| RW-7 | P3/P4 | "to our knowledge" twice in adjacent paragraphs | Keep it in P4 only |
| RW-8 | Front matter | Introduction + Related Work is 1.52-1.72 columns, above the 1-1.5 guideline | Trim mostly the Introduction; the RW rewrites save ~15 words |

---

## Final verdict

**REWRITE** - targeted, paragraph-level. The section already covers the four directions, argues rather than merely lists, and is honest about firstness and the closest work. It needs the four closing sentences rewritten for rhythm and specificity, P1's gap corrected, and P4's ending turned into a bridge to Methods. No structural change and no citation removal is required.

---

## Re-check of P1 items (revised build)

**Artifact:** `paper-new/main.pdf`, 9 pages, 312,944 bytes, SHA256 `0DB27AEE869E12C732D179D55D48CDBC4E33AF99BD38CF490742CE3F8318F42E` - matches the expected value.

| P1 | Status | Evidence |
|---|---|---|
| RW-1 - four identical "Despite" endings | **RESOLVED** | No "Despite" remains in the section. The four closers are now distinct: "What is missing is ...", "The per-token binding cost is what remains.", "No serving system we know of ...", "To our knowledge, none ...". |
| RW-2 - P1 gap conflated model with runtime and omitted steady-state decoding | **RESOLVED** | P1 now ends: "the per-token ownership decision for steady-state decoding: who owns $S/C$ and when the binding changes." |
| RW-3 - P2 stated the same gap twice, second time generically | **RESOLVED** | The duplicate "Despite strong kernel progress" closer is gone; P2 ends with one short sentence. A mild echo remains between "none changes who owns $S/C$ between steps" and "The per-token binding cost is what remains.", but it reads as a compression, not a second competing gap. |

- **Four specific gaps:** yes - ownership for steady-state decoding (P1), per-token binding (P2), state lifetime as an ownership decision (P3), graph replay vs. the kernel-fusion plateau (P4). No template repetition.
- **New P0/P1:** none.
- **Length:** 353 words = **0.65 column** at 540 words/column, still within the 0.5-0.7 target for Related Work.

**PASS** - the three P1 items are resolved and the revision introduced no new P0/P1.
