# Whole-Story Audit: StateArena

**Paper**: `paper-new/main.tex`
**Build reviewed**: `main.pdf`, 10 pages, 325,136 bytes, SHA256 `6E5412C45E785F6084C95617607BBF21914CBEA748D8859A01F5AF7CE3E1159E`
**Scope**: end-to-end story and coherence. Section-level audits (`audit_*_story.md`, `audit_*_truth.md`, `audit_en_final.md`) are assumed done; this review asks whether the sections add up to one argument. Throughout, `L` = line number in `main.tex`.
**Date**: 2026-12-10

---

## Verdict

**FIX REQUIRED** - one P1 (whole-document length against the repo's stated 8-page ACL content rule), no P0, no story-level P1.

The chain itself is complete, ordered, and honest: workload/cost -> two lines and their shared assumption -> the 1.13x plateau -> ownership diagnosis -> four-decision design -> four-arm decomposition -> graph increment -> totals -> correctness -> reproduction -> capture cost -> request dilution -> conclusion that answers the opening question. The abstract promises exactly what the body delivers. The P2 list is polish and de-duplication; the P1 is a page-limit problem, not a broken story. If the 2027 rule is confirmed to allow the current length, the verdict becomes READY.

---

## 1. The chain, in order

| # | Link | Where it is delivered | Verdict |
|---|---|---|---|
| 1 | Workload and cost | §1 ¶1 (L29); §3.1 (L81-90) | Present. Batch-1 GDN decode, per-token S/C update, GPU underutilization, ~6 dispatcher calls/layer ~100/token. Concrete and tied to the workload, not to a field. |
| 2 | Two existing lines and their shared assumption | §1 ¶2 (L31); §2 (L69-75) | Present. Kernel work vs graph/serving systems; shared assumption stated: "Both lines leave the lifetime of S/C in steady-state decoding to the framework, which rewrites S and shifts C every token" (L31). |
| 3 | First experiment and the 1.13x plateau (the turn) | §1 ¶3 (L33); Fig. 1 (L39-64); §5.2 (L176) | Present and explicitly marked as the turn ("The plateau is the turn of the paper", L33). Numbers agree across intro, figure, table: 1.056/1.059 (A1), 1.126/1.127 (A2), 1.13 rounded. |
| 4 | Ownership diagnosis | §1 ¶3-4 (L33-35); §3.2-3.5 (L92-105) | Present. "Our hypothesis is that the remaining cost lies in the per-token lifecycle of the state" (L33) -> four decisions. The paper admits there is no ownership ablation (L105, L176, L261). |
| 5 | Design (four decisions) | §1 ¶4 (L35); §3.2-3.5; Table 1 (L107-122) | Present. Allocation/lifetime/writer/binding map to arena/session/in-place kernels/one capture. Table 1 maps decision -> mechanism -> property -> evidence. |
| 6 | Four-arm decomposition | §1 ¶4 (L35); §4.2 (L151-152); §4.3 (L154-155); §5.2; Table 3 | Present. §4.3 is the strongest part of Experiments: each rung rules out one explanation. |
| 7 | Graph increment 2.33/2.47x | §1 ¶5 (L37); Fig. 1; §5.2 (L176); Table 3; §6 (L253) | Present and consistent: 2.328 [2.306, 2.351] / 2.468 [2.443, 2.495]. |
| 8 | Totals 2.62/2.78x | Abstract (L23); §1 ¶5; §5.1 (L173); Table 3; §6 | Present and consistent: 2.621 [2.594, 2.650] / 2.782 [2.748, 2.817]. |
| 9 | Correctness 50/50 and 5/5 | §1 ¶5; §5.4 (L202); Table 4; §6 | Present. Graph-vs-A2 50/50; full-state 5/5 with max rel-L2 0.0. |
| 10 | Reproduction | §5.5 (L224) | Present and correctly scoped: two weights, same family, "weight-level reproduction, not architecture-level generalization". |
| 11 | Capture cost | §4.5 (L161); §5.6 (L227) | Present. 20-25 ms, excluded from TPOT, amortized in 0.18-0.21 s net over 16 tokens. |
| 12 | Request-level dilution | §5.7 (L230); Table 5; Limitations (L257) | Present and clearly exploratory. Prefill dominates; graph cold start; no significance claim. |
| 13 | Conclusion answers the same question | §6 (L253) | Yes. "We asked how to turn the stateful GDN decode chain into a stable execution object" mirrors §1 ¶1 "We ask how to turn this stateful chain into a stable execution object". |

**Order note (not a defect).** The paper puts the totals in §5.1 before the decomposition and graph increment in §5.2, while the chain lists decomposition before totals. This is a headline-then-decompose order, and §5.2 reconstructs the totals ("giving 2.621 and 2.782 from unrounded factors", L176). It reads fine.

---

## 2. Are the transitions earned?

### Weakest transition: Related Work -> Methods

End of Related (L75):

> "To our knowledge, none of these systems measures graph replay against the kernel-fusion plateau; we do not claim to be the first to place recurrent state in a CUDA Graph."

Start of Methods (L80):

> "A decode step takes one token id and produces logits for the next token."

The Related section ends on a defensive concession, and Methods opens with a textbook definition. Nothing carries the reader from "these systems leave the address contract implicit" to "here is the contract". This is the one seam in the paper where the argument stops and a new document starts.

**Concrete fix**: add one hinge sentence at the start of §3.1 (or the end of §2.4), e.g.:

> "Every system above leaves the address contract implicit: which tensors must keep their identity across a step. We now state that contract, then derive the runtime from it."

### Runner-up: Methods -> Experiments

End of §3.5 (L105):

> "Table 1 summarizes the mapping from decision to evidence."

Start of §4.1 (L128):

> "We use two pinned D=256 Gated DeltaNet (GDN) checkpoints (Table 2)."

The contract table hands off to a checkpoint table, but there is no sentence saying what the experiments must show. §4.3 later supplies the logic. **Fix**: one sentence at L128, e.g. "The contract predicts that kernel fusion alone should plateau; we test that prediction on two pinned checkpoints."

### The other transitions are earned

- **Intro -> Related**: §1 ends with an explicit roadmap ("Section 2 explains why prior work leaves this gap", L37) and Related expands the two camps previewed in ¶2. Adequate, though the intro already does related work in miniature.
- **Experiments -> Results**: §4.7 ends with a roadmap ("Section 5 reports the resulting speedups, the decomposition, and the correctness checks", L167). Earned.
- **Results -> Conclusion**: §5.7 closes the empirical arc with "not as a paper claim" (L230), and §6 returns to the opening question. Earned.
- **Within Results**, §5.1 -> §5.2 is explicitly bridged ("the next paragraph asks where it comes from", L173). §5.2 -> §5.3 is not; see §3 below.

---

## 3. Preemption and repetition

| Motif | Occurrences | Assessment | Fix |
|---|---|---|---|
| **1.13x plateau** | §1 ¶3 (L33); Fig. 1 (L48-50, L62); §2.2 (L71); §5.2 (L176); §5.3 (L179); §6 (L253) | Six mentions. The plateau is the turn, so intro/results/conclusion repetition is intentional. §2.2 is the one that preempts an experiment: "fusing ... still leaves the speedup at 1.13x". | In §2.2, drop the number: "our A1/A2 arms probe this boundary (Section 5)." |
| **Sensitivity 2.605/2.745** | §5.1 only (L173) | Not repeated. Correctly local to the estimator discussion. | Keep. |
| **"A0 already uses the pool"** | §3.5 (L105); §5.2 (L176); §6 (L253); Limitations (L261) | Four times. §5.2 and §6 are nearly verbatim. | Keep §3.5 (design justification) and Limitations; reduce §5.2 to one clause and cut it from §6, or say "see §3.5". |
| **Tiling caveat (A0->A1 changes block_v/num_warps)** | §1 ¶3 (L33); §4.2 (L152); §4.3 (L155); Limitations (L259) | Four times. Honest, but over-repeated. | Keep §4.2 and Limitations; §4.3 refers back ("as noted in §4.2"); intro parenthetical can stay. |
| **Prefill share** | §5.7 (L230); Limitations (L257) | Twice, and the second is a scope restatement. Appropriate. | Keep. |
| **"No quality claim"** | Abstract (L23); §1 (L37); §5.4 (L202); §6 (L253); Limitations (L261) | Five times. A red line, but §6 and Limitations double each other. | Keep abstract/intro/Limitations; one clause in §5.4; drop from §6. |
| **Seed-fixes sentence** | §4.1 (L128) and §4.6 (L164) | Near-verbatim duplicate: "Each seed fixes the token sequence and the initial state, and every arm runs the same seed, so the per-seed ratios remove input variance" vs "Each seed fixes the token sequence and the initial state and is run by every arm, so the per-seed ratio removes input variance". | Delete the §4.6 copy; it is already established in §4.1. |
| **TPOT / paired-ratio / median definitions** | §4.4 (L158) and §4.6 (L164) | Overlapping estimator definitions in two adjacent subsections. | Merge §4.4 into §4.6: §4.4 names the metric families, §4.6 defines the estimators once. |
| **§5.2 vs §5.3** | L176 vs L179 | §5.3 repeats the "not kernel arithmetic" argument and preempts later evidence: "If replay skipped computation, graph and A2 would not agree on 50/50 seeds or on the 5/5 full-state check. If it were one weight, the second checkpoint would not reproduce the direction." Those checks are §5.4 and §5.5. | Fold the controls into §5.2, or move §5.3 after §5.5 as a synthesis paragraph. |
| **Arm list** | §1 ¶4 (L35); Fig. 1; §4.2 (L152) | Intro defines A0-A3, then §4.2 defines them again. | Replace the intro list with "(Figure 1)" and let §4.2 do the defining. |

**Does any section preempt a later one?** Yes, mildly: §2.2 (1.13x), §5.3 (correctness and second checkpoint), §4.3 (the 1.2x gate, later formalized in §4.6), and §1 ¶5 (all headline results). The intro and figure preemptions are conventional; §5.3 is the one worth restructuring.

**Does any section repeat an earlier one?** Yes: §4.1/§4.6 (seed sentence), §4.4/§4.6 (estimators), §5.2/§5.3 (argument), and the caveat cluster above. None of these is a factual inconsistency; they are space and rhythm costs.

---

## 4. Abstract vs. body, sentence by sentence

| # | Abstract sentence (L23) | Delivered by | Verdict |
|---|---|---|---|
| 1 | "Batch-1 decoding ... leaving a long chain of small launches." | §1 ¶1 (L29); §3.1 (L80-90) | Delivered. |
| 2 | "Existing work attacks ... graph replay needs stable addresses and eager decoding rebinds S, C, the token tensor, and logits every step." | §1 ¶2 (L31); §2 (L69-75); §3.2-3.3 (L92-96) | Delivered. §3.3 is precise: eager arms allocate logits per step; the contract covers graph logits. |
| 3 | "To our knowledge, neither side treats the per-token lifetime ... as the object to fix." | §1 ¶2; §2 closers (L69, L71, L73, L75) | Delivered, with the Su26d exception handled in §2.4. |
| 4 | "We present StateArena, built on state ownership: allocation, lifetime, writer, and binding." | §1 ¶4 (L35); §3.5 (L104-105) | Delivered. |
| 5 | "We first fuse ... fusion alone gives only 1.06-1.13x, so the wall is not kernel arithmetic." | §1 ¶3 (L33); Fig. 1; §5.2 (L176) | Delivered. "Fusion alone" compresses A1 (recurrent) and A2 (conv); the body is explicit. |
| 6 | "We therefore fix all four decisions per session in StateArena: per-layer arenas, in-place token and state buffers, and a fused convolution, then capture one decode step." | §3.2-3.4 (L92-99); §3.5 | Delivered in substance, but the list does not map to the four decisions just named. See P2-3. |
| 7 | "On two D=256 ... it reaches 2.621x and 2.782x ... graph replay on A2 contributes 2.328x/2.468x." | §5.1-5.2 (L173, L176); Table 3 | Delivered. |
| 8 | "Graph and fused-conv agree on 50/50 seeds, and an independent 5/5 full-state check is exact." | §5.4 (L202); Table 4 | Delivered. |
| 9 | "Results are decode-only; we make no quality claim." | §5.4 (L202); §6 (L253); Limitations (L257-261) | Delivered. |

**Conclusion**: the abstract promises exactly what the body delivers. The only abstract-specific defects are wording/precision (P2-3).

---

## 5. Introduction contributions vs. conclusion vs. sections

Intro (L37): "Our contributions are the state-ownership framing, the StateArena runtime, and the four-arm decomposition (Sections 3 and 5)."

| Contribution | Intro | Actual section | Conclusion (L253) |
|---|---|---|---|
| State-ownership framing | §1 ¶4 | §3.5 (contract), §3.1 (graph-safe conditions) | "The binding obstacle is state ownership ... StateArena fixes the four decisions" |
| StateArena runtime | §1 ¶4 | §3.2-3.4 | "allocation in per-layer fixed-address buffers, lifetime for the session, the writer in the in-place kernels, and the binding in one capture" |
| Four-arm decomposition | §1 ¶4-5 | §4.2-4.3 and §5.2-5.3 | "The four-arm ladder separates the effects" |

**Verdict**: the list matches the conclusion and the sections in substance. The section pointer is wrong: the four-arm decomposition is designed in §4 and reported in §5, so "(Sections 3 and 5)" should be "(Sections 3-5)". Also, the sentence order is backward: it points to Sections 3 and 5, then back to Section 2 ("Section 2 explains why prior work leaves this gap"). A forward roadmap would read better: "Section 2 positions this against prior work; Sections 3-5 develop the runtime, the arms, and the evidence."

---

## 6. Is the request study subordinate?

**Yes, everywhere.**

- §5.7 (L230): "The exploratory request study ...", "it is a convenience sample, not a benchmark", "we do not treat the request result as a significant system gain", "not as a paper claim".
- Table 5 caption (L235): "one measurement per cell; no prompt-level CI; not a paper claim".
- Limitations (L259): "It is a case study, not a production traffic benchmark."
- It is absent from the abstract, the intro, the conclusion, and the contribution list.
- §4.5 (L161) mentions capture cost "only in the cold-start rows of the request study", which is also subordinate.

One balance note: §5.7 is ~270 words with seven numeric ranges (1.007-1.386, 1.349, 1.006-1.198, prefill times, three share ranges). That is more visual weight than an exploratory note needs, and it contributes to the length problem. **Fix**: cut to 2-3 sentences plus Table 5, keeping only the dilution range and the prefill-dominance point.

---

## 7. Exemplar style: story or component manual?

**Mostly story.** The intro follows the exemplar arc exactly: workload and cost -> two camps -> shared assumption -> what we did first -> finding -> design -> result -> scope. The results subsections argue rather than walk tables. The conclusion answers the question.

**Where it drifts toward a manual:**

- **Methods §3.1 (L80-90)**: one paragraph mixes the model equations, the two-pass baseline, the fused-kernel grid, the full layer pipeline, and the graph-safe definition. The kernel grid belongs with the arms in §4.2; the preliminaries should stop at the state shape and the address contract.
- **Methods §3.2 (L92-93)**: internal API minutiae (`LayerBuffer` frozen dataclass, dictionary of 24 records, `copy_`, `reset`, `record_snapshot`, 200-step pointer sampling). The invariance property is the story; the accessor names are artifact documentation. Move them to an artifact appendix.
- **Experiments §4.1 (L128, Table 2)**: truncated checkpoint/config/tokenizer SHAs, seed ranges, precision rows, and memory rows in the main text read like a config sheet. The exemplars would put this in an artifact manifest and keep role/geometry/scale in the body.

Fixing these three would also buy back ~0.5-1 page (see §8).

---

## 8. Length and balance

Word counts (prose only; tables, figures, equations and captions stripped, LaTeX commands removed):

| Part | Words | Share of body prose (4,753) |
|---|---|---|
| Abstract | 209 | - |
| Introduction | 478 | 10.1% |
| Related Work | 345 | 7.3% |
| Methods | 1,326 | 27.9% |
| Experiments | 1,049 | 22.1% |
| Results and Analysis | 1,111 | 23.4% |
| Conclusion | 190 | 4.0% |
| Limitations | 254 | 5.3% |

**Column estimates** (at ~500 words per ACL column):

- **Introduction + Related Work**: 823 words ~ **1.6-1.7 columns**, marginally over the 1.5-column target. This matches `audit_en_final.md` ("marginally over the 1.5-column target"). Not a story problem, but it is part of the page problem.
- **Methods + Experiments + Results**: 3,486 words ~ **7.0 columns** (~73% of body prose). This is the right dominant share for a systems paper, but it is also where the page budget is going: four full-width tables (1-4), one full-width figure, and one single-column table.
- **Conclusion + Limitations**: 444 words ~ **0.9 column** (~9%). Concise and appropriate.

**Page footprint of the actual build**: content (abstract through Limitations) ends on p.9 with References starting in the right column of p.9; p.10 is references. So ~8.5 pages of content and ~1.5 pages of references on A4.

**P1 length issue**: the repository's ACL 2027 package reviews apply an 8-page content limit (`reviews/package_audit_v2.4_20261209.md`: "Long paper: <=8 pages of content ... PASS: PDF 7 pages total; References start on page 6, so content <=6 pages"), and `paper-new/WRITING_REPORT.md` L37 states the same rule. The current build is ~8.5 content pages, i.e. ~0.5 page over. A4 is taller than the official letterpaper, so this is not a paper-size artifact; on letter it would be worse. See P1-1.

---

## Findings

### P0 - story broken

None. The chain is complete and in order; no section contradicts another; the abstract, intro, results, and conclusion agree on every headline number.

### P1 - must fix before submission

**P1-1. Whole-document length exceeds the 8-page ACL content limit.**
- **Location**: whole document; p.9 (Conclusion at top, Limitations, References begin in the right column); p.10 references.
- **Evidence**: ~8.5 content pages (A4) vs the 8-page content rule used by the repo's v2.4 package reviews and `WRITING_REPORT.md` L37. The stale `README.md` says 9 pages and `WRITING_REPORT.md` says 7 pages; the current build is 10.
- **Fix (trim ~0.5-1 page)**:
  1. Move checkpoint/config/tokenizer SHAs and seed ranges from §4.1 (L128) and Table 2 (L130-149) to the artifact manifest or appendix; keep role, embedding config, geometry, precision, and peak memory in a compact table.
  2. Merge §4.4 into §4.6 (L157-164): name the metric families once, define the estimators once.
  3. Fold §5.3 into §5.2 (L178-179), or move it after §5.5.
  4. Cut the duplicated caveats in P2-2 (seed sentence, A0-pool in §6, tiling in §4.3, 1.13x in §2.2).
  5. Trim §5.7 from ~270 to ~120 words.
  6. Move the `LayerBuffer` API details (L92-93) to an artifact appendix.
- **Condition**: if the ACL 2027 rule is confirmed to allow the current length, downgrade to P2.

### P2 - polish, not blocking

**P2-1. Related -> Methods has no hinge.**
- **Location**: L75 -> L80.
- **Fix**: one bridge sentence (quoted in §2 above): "Every system above leaves the address contract implicit ... We now state that contract, then derive the runtime from it."

**P2-2. Caveat and definition repetition.**
- **Locations/fixes**:
  - Seed sentence duplicated at L128 and L164 -> delete the L164 copy.
  - TPOT/paired-ratio/median definitions at L158 and L164 -> merge.
  - §5.2 vs §5.3 argument at L176/L179 -> merge or reorder.
  - "A0 already uses the pool" at L105, L176, L253, L261 -> keep L105 and L261; trim L176; cut L253.
  - Tiling caveat at L33, L152, L155, L259 -> keep L152 and L259; make L155 refer back.
  - 1.13x at L71 (Related) -> replace with a pointer to §5.
  - Arm list at L35 -> replace with "(Figure 1)".

**P2-3. Abstract's four-decision list does not match the four decisions it names.**
- **Location**: L23, "We therefore fix all four decisions per session in StateArena: per-layer arenas, in-place token and state buffers, and a fused convolution, then capture one decode step."
- **Problem**: allocation, lifetime, writer, binding were just named; the list gives arenas (allocation), in-place buffers (writer), fused convolution (a kernel, not an ownership decision), capture (binding), and omits lifetime.
- **Fix**: mirror the four decisions, e.g. "We therefore fix all four for a session: per-layer arenas (allocation), session lifetime, in-place writers, and one captured decode step (binding), with a fused convolution."
- Also in L23: "2.621x and 2.782x decode time per output token (TPOT) speedups" is grammatically odd; TPOT is a time, so say "2.621x and 2.782x faster decode (lower TPOT)".

**P2-4. Intro roadmap/contribution pointer.**
- **Location**: L37.
- **Problems**: "(Sections 3 and 5)" omits §4, where the four-arm design lives; "Section 2 explains ..." points backward after pointing to 3 and 5.
- **Fix**: "Our contributions are ... (Sections 3-5). Section 2 positions this against prior work; Section 6 states the scope." Or move the Section 2 sentence before the contribution sentence.

**P2-5. Numeric/wording ambiguities in Results.**
- **Location**: L173, "StateArena cuts decode TPOT by 2.6-2.8x."
- **Problem**: a "2.6x cut" in a time metric can be read as a reduction to 1/2.6 or as a reduction of 2.6x the time. The table's speedup column is unambiguous, the sentence is not.
- **Fix**: "StateArena is 2.6-2.8x faster in decode TPOT (i.e., TPOT falls by ~62-64%) on both checkpoints."
- **Location**: L202, "600 S, 600 C, and 25 logits comparisons".
- **Problem**: 600 = 24 layers x 5 steps x 5 seeds, i.e. per checkpoint; with two checkpoints the total is 1,200/1,200/50. The sentence does not say "per checkpoint".
- **Fix**: add "per checkpoint" (or report the totals).
- **Location**: L230 "one English project draft" vs L259 "one English Markdown source".
- **Fix**: use one description in both places.

**P2-6. Methods drifts into implementation documentation.**
- **Location**: §3.1 (L80-90), §3.2 (L92-93).
- **Fix**: move the fused-kernel grid and tile details to §4.2; move `LayerBuffer`/`copy_`/`reset`/`record_snapshot`/200-step stress details to an artifact appendix; keep shape, address contract, and the invariance property in Methods.

**P2-7. Request-study prose is heavier than its status.**
- **Location**: §5.7 (L230), Table 5.
- **Fix**: 2-3 sentences: the range, the tensor-staging sensitivity, the prefill dominance, the "not a claim" clause. Move the rest to the table or an appendix.

**P2-8. Intro + Related is ~1.6-1.7 columns vs the 1.5 target.**
- **Fix**: trim §2.2's restatement of the plateau, §2.3's serving list, and the arm list in §1 ¶4. This also helps P1-1.

---

## Bottom line

The story is sound: the turn is real, the diagnosis follows from it, the design answers the diagnosis, the four-arm decomposition attributes the gain, and the conclusion returns to the opening question. The abstract is honest. The request study is properly subordinate. The remaining problems are length (P1) and a cluster of repetitions and small precision issues (P2), all fixable without restructuring the argument.

**FIX REQUIRED** (P1-1 length; story itself has no P0/P1)

---

**Re-check (2026-12-10; build 10 pp., 325,048 B, SHA256 `B5772F3CBBAA5FE8B19B12D37FA7124F09737198066D563E82D1A7DDDC1361DE`): FIX REQUIRED** - P1-1 not yet closed: the Conclusion heading is on p.8 (not p.7) and the Conclusion spills ~4 lines onto p.9, so body-through-Conclusion is just over 8 pages; trim ~40-50 words. Repetition is reduced (A0-pool caveat 4->3, tiling caveat 4->3, §5.3 merged into §5.2, Table 5 moved to the appendix, request paragraph ~270->~220 words), but the §4.1/§4.6 seed sentence and the §4.4/§4.6 estimator definitions are still duplicated, and the 1.13x plateau is still stated in Related Work (L71). The Related->Methods transition is now bridged ("Section 3 turns this gap into a runtime design", L75), and the abstract/contribution pointer fixes are in. No new P0/P1; new P2: Table 5 floats above its own appendix heading in the right column of p.10.

**Re-check 3 (2026-12-10; build 10 pp., 324,563 B, SHA256 `597C296BB9CDE1CCB174DCE7EC7A8244FAD1CC54184E4361DCE1C766477E8F84`): READY** - both added sentences are clear and non-redundant (minor P2: "whose interval also includes the A0 arm" would read better as "which also depends on the A0 arm"); no new P0/P1; the story line is unchanged; body through Conclusion now ends on p.8 (Limitations starts on p.8, References on p.9), so P1-1 is closed. Remaining P2s are optional (Table 5 still floats above its appendix heading; the §4.1/§4.6 seed sentence and §4.4/§4.6 estimator definitions still overlap).

**Re-check 4 (2026-12-10; build 10 pp., 326,299 B, SHA256 `E2FC9887071C397386FE935F1B023E4C9839C4713567EC375C55E568F6EEF937`): READY** - the appendix now reads in the right order ("A Request-Study Details" heading before the manually captioned Table 5 on p.10), the main-text reference "(Table 5 in Appendix A)" resolves and is unambiguous (minor P2: "Table 5 (Appendix A)" would be tighter), no new P0/P1, body through Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 5 (2026-12-10; build 10 pp., 326,307 B, SHA256 `A4794510394EF7B63666C8AFCDE35BF2EBB13C0965D086B52151EF671376D3F2`): READY** - build matches the reported hash and page count; the text is unchanged from E2FC9887 (the extraction diff shows only review line-number interleaving and one moved hyphenation break in a reference, with the same 6,227 alphabetic words); no new P0/P1; the story line is unchanged.

**Re-check 6 (2026-12-10; build 10 pp., 326,306 B, SHA256 `808F9D0E06892E4B3750E76C3C136CFD87D2C68ED595CC40CB24BBD6D2CF0302`): READY** - build matches; the word diff against A4794510 shows exactly the three intended edits ("pinned"->"fixed" twice; "Table 5 in Appendix A"->"Table 5, Appendix A"); no new P0/P1; the story line is unchanged. Wording: the Table 5 reference is tighter; "fixed D=256 checkpoints" is readable but slightly less precise than "pinned" given the paper's "fixed-address" terminology (P2, optional).

**Re-check 7 (2026-12-10; build 10 pp., 326,336 B, SHA256 `9BF8057673A25E5B797987850AB8DEAF56292752670B68C92B5719E575317369`): READY** - build matches; the diff against 808F9D0E shows exactly the intended edits (GDN-340M and Kestrel named directly at L33 and L128 instead of "fixed"; "reloaded before and after capture" at L161); the wording is clearer, no new P0/P1, body through Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 8 (2026-12-10; build 10 pp., 326,230 B, SHA256 `3181FB91AF12959689AAAD2ED840EA16B4326BFD5CAA2642D9E13A9BD3BF9053`): READY** - build matches; the abstract is 5 words shorter with the two intended compressions ("attacks it with ..." and "in-place kernels (writer)"), the fusion mechanism remains ("We first fuse ... fusion alone gives only 1.06-1.13x"), no new P0/P1, body through Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 9 (2026-12-10; build 10 pp., 326,338 B, SHA256 `BD99D0BD6D8FE75DDA9C61799AC5372E42EBB1098F8C8D5A159DE820581D241F`): READY** - build matches; the only change is "or with graph and serving systems" in the abstract, which restores the parallel "with X or with Y" and reads better; no new P0/P1, body through Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 10 (2026-12-10; build 10 pp., 327,108 B, SHA256 `7CC77DC75EABCAA052BFA35EB34A9D25FC2E5A3A25822C0F04FD8EA352A53E7B`): FIX REQUIRED** - the new bounded-gain paragraph answers "why not higher" well and keeps the graph framed as a bounded lever (host sync per token; replay removes launches, not 24-layer compute; residual 9.93/9.94 ms), with no factual P0/P1 of its own; but it pushes the Conclusion ~5 lines onto p.9, reopening P1-1 (body through Conclusion > 8 pages), so trim ~50-60 words. P2 nits: "bounded at 2.3-2.5x" should say "the graph increment" (the totals are 2.6-2.8x), "24 blocks" would read better as "24 layers", and the paragraph interrupts the decomposition->controls sequence at L176-L180.

**Re-check 11 (2026-12-10; build 10 pp., 326,759 B, SHA256 `29816795510AD1DB9B981A838A3023ED15836C926D661796B09B3510DCFD7CD9`): READY** - the bounded-gain paragraph now follows the controls paragraph and is tighter (~60 words), the 144->24 figure is consistent with §3.4, the graph is still framed as a bounded lever, the Conclusion again ends on p.8 so P1-1 is closed, and no new P0/P1 was introduced. Two optional P2s: the 6x figure is the convolution path's reduction (A1->A2), not the graph increment's, so the question mixes two levers; and the compressed two-checkpoint sentence drops the earlier "descriptive only / eager medians differ" caveat.

**Re-check 12 (2026-12-10; build 10 pp., 326,795 B, SHA256 `F9633531A4A435AA2A3D184E03AF3FCD0CF71C3EFC6E07210F90C6F519CBB944`): READY** - both edits improve clarity and accuracy: the 6x figure is now explicitly the convolution path's (not the graph increment's), and the restored eager medians (25.92 vs 27.28) explain why the near-identical graph medians do not imply near-identical ratios; no new P0/P1, the Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 13 (2026-12-10; build 10 pp., 326,558 B, SHA256 `1E8DD4F03267A5EE1459B90B2D01BAB11C3733DFD353E2B9D9389CCACF16FF84`): READY** - the contribution statement is honest and not self-negating, though "(not an isolated ownership ablation)" is a defensive parenthetical better moved out of the contribution list; it reduces the framing-as-causal risk, but the Conclusion still asserts "the binding obstacle is state ownership", so at §5.2 L176 replace "State ownership is the premise for replay, but A0 already uses the same pool, so this ablation does not separately estimate its additive contribution." with "Ownership is a precondition for replay legality, not an isolated additive factor." (12 words); no new P0/P1, the Conclusion still ends on p.8, and the story is unchanged.

**Re-check 14 (2026-12-10; build 10 pp., 326,075 B, SHA256 `1B7DE566C4D56AF5E341E1E9735670469DA25E4B4181B13493C98167B6CA0605`): READY** - the new closing sentence connects §5.5 to §5.6, no new P0/P1, the Conclusion still ends on p.8, and the story line is unchanged. Minor P2: "at request level, prefill dominates" is immediately restated by §5.6's opening "At request level, prefill dilutes the decode gain", and "here" is less precise than "in the reported decode runs".

**Re-check 15 (2026-12-10; build 10 pp., 326,133 B, SHA256 `72212567F370D3F5E0F462BB5421C784CAFE557F84C96A73EE1AED02698E5F4C`): READY** - the new boundary ("we do not compare against library graph-capture utilities such as torch.compile or make_graphed_callables; the graph increment is against eager launch on the same pool") is honest, correctly scoped, and not self-negating; the compressions keep the necessary qualifiers (decode-only, same-family, convenience sample, case study, no quality claim), no new P0/P1, the Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 16 (2026-12-10; build 10 pp., 326,115 B, SHA256 `7333E4C928FD8743E9408643275FF3A0E633FFE4AD967103B61A531804CB1226`): READY** - §4.4 now reads as the metric-family overview (primary metric, speed/fidelity/health/memory families, pointer to §4.6) while §4.6 keeps the estimator definitions, so the intended division of labor holds and the paragraph is still coherent; no new P0/P1, the Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 17 (2026-12-10; build 10 pp., 325,915 B, SHA256 `DC591AB7901C867B9A176909AB25A46CF7E4E9080B784CAC6E106A3315BC6276`): READY** - the appendix caption is now normal weight, matching the acl.sty caption style (font=10pt, no bold label); the story line is unaffected, no new P0/P1, and the Conclusion still ends on p.8.

**Re-check 18 (2026-12-10; build 10 pp., 325,931 B, SHA256 `EDF7D4A5B86CE7BEB4FB2EC33939FCF7D8CB3657DEF3E7EE2CE0CD9EE56C60C5`): READY** - the figure now reads "1.13× (CI upper 1.141/1.145×)", which matches §4.6's "(1.141/1.145)" and the existing GDN/Kestrel slash convention; no overfull box, no new P0/P1, the Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 19 (2026-12-10; build 10 pp., 325,906 B, SHA256 `9417AD8B23EF15F23D60BA7069F1C4B82E62FE0C2395B2A3912DF4A80530E891`): READY** - "Only GDN at D=256 is tested" is honest and correctly scoped (it adds the architecture restriction beyond the two same-family checkpoints) without undermining the claims; the compressions keep the meaning ("about 1%" CI half-widths, A2's upper bound 1.141/1.145, "not a production benchmark"), no new P0/P1, the Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 20 (2026-12-10; build 10 pp., 325,885 B, SHA256 `FC4341EF5B0A52CF281F77494F87F829835F72567BF8E2915B217812CCEE8379`): READY** - the "per checkpoint" qualifier is more accurate (200 rows = 50 seeds x 4 arms per checkpoint), but it landed in Table 4's caption, not Table 3's ("200 rows per checkpoint are 50 seeds x 4 arms"); Table 3's caption still reads "50 seed-level TPOTs" without the qualifier, so add it there too if that was the intent; no new P0/P1, the Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 21 (2026-12-10; build 10 pp., 325,873 B, SHA256 `17B0AF064BD19C04FEFFD8AD2F43705496D5B37F0A34FB60673D630B8AE7454C`): READY** - "near 1.13×" is more accurate than "at most 1.13×" (A2 is 1.126/1.127, and the CI upper is 1.145, so "at most" was in slight tension with the interval), and it still supports the kernel-plateau story; both locations changed (Fig. 1 caption, Conclusion), no new P0/P1, the Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 22 (2026-12-10; build 10 pp., 325,861 B, SHA256 `B6AEE59AEC3905B29C1568EEF2E18443CA779B54BE5795FFE225216F2C2B0FFE`): READY** - the reworded gap stays forceful and is now consistent with Related Work §2.4: it names snapshot systems (the Su26d exception) and narrows the claim to steady-state per-token lifetime; no new P0/P1, the Conclusion still ends on p.8, and the story line is unchanged. Minor P2: the unhedged "None of these systems" could restore "To our knowledge" to match §2.4's hedge.

**Re-check 23 (2026-12-10; build 10 pp., 325,856 B, SHA256 `4E260614F5BC834C18F3A85B8CA2D81D1DF30F7D602BA4FA588A0021C04BC042`): READY** - the abstract now has the single "with" ("faster kernels or snapshot, KV, and graph systems"), which is tighter and still parses; "To our knowledge, none of these systems targets..." restores the hedge and matches §2.4's "To our knowledge"; no new P0/P1, the Conclusion still ends on p.8, and the story line is unchanged. Optional P2: "targets" is weaker/narrower than "fixes" (or "addresses"), and "snapshot, KV, and graph systems" could read "snapshot, KV-cache, and graph systems".

**Re-check 24 (2026-12-10; build 10 pp., 325,855 B, SHA256 `E4A217339B92FFE9070B9C51BBFE25CE53948B6BDC58F3DE7BC9587D49272381`): READY** - "KV-cache" and "addresses" are both clearer and more natural than "KV" and "targets"; no new P0/P1, the Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 25 (2026-12-10; build 10 pp., 325,845 B, SHA256 `D2964840549398AC02A6B021840C4C435FC15E1E4DC0BE4160E2974A08FA2539`): READY** - the three deletions leave the abstract fluent; "all four" still resolves to allocation/lifetime/writer/binding from the preceding sentence (reinforced by the parentheticals), and the only cost is that the causal "therefore" is now implicit; no new P0/P1, the Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 26 (2026-12-10; build 10 pp., 326,707 B, SHA256 `6EDD040B658B5E8138502E1149EF1502DEF7915413A16683F9AFA3837A556EC7`): READY** - pdfinfo shows Title matching the paper exactly, Author "Anonymous", and only topical Keywords (no identity leak); the body text is unchanged (same 6,125 alphabetic words, diffs are column-interleaving only), no new P0/P1, and the Conclusion still ends on p.8.

**Re-check 27 (2026-12-10; build 10 pp., 326,706 B, SHA256 `BDB7AD943045779408EB66CD1B2F86D60091E6CB3450BFBFD25EF73E77B80F45`): READY** - "4 GB" (with the space) is the more standard typographic form; both occurrences changed (L167 protocol, Conclusion scope), no new P0/P1, and the Conclusion still ends on p.8.

**Re-check 28 (2026-12-10; build 10 pp., 326,728 B, SHA256 `AE29C0C14BF29E8E8A50A1C0CC362CB5938215E9149E42A9F2DB34A3E7B754CB`): READY** - the abstract is still 9 sentences and the new "so each step is a long chain of small launches" makes the causal link explicit; it is at least as clear as before (optional P2: "each step involves a long chain" is slightly more idiomatic than "is a chain"); no new P0/P1, and the Conclusion still ends on p.8.

**Re-check 29 (2026-12-10; build 10 pp., 326,772 B, SHA256 `01D3DEBCF46336AD8C40F51DCB60DE663D75EC927E924F7582FB34DCBFAB4D9C`): READY** - "so each step involves a long chain of small launches" resolves the collocation issue and is the most idiomatic version so far; the abstract is still 9 sentences, no new P0/P1, and the Conclusion still ends on p.8.

**Re-check 30 (2026-12-10; build 10 pp., 326,764 B, SHA256 `51ED364D49EADE494B0D608F40675F99E1D29A0BD053F2DA7735C3630D310D9E`): READY** - the three unifications are in (abstract and intro now "Graph and A2", Results now "the graph (A3) and A2 paths"), which is clearer and consistent with Table 4's "Graph vs A2"; no new P0/P1 and the Conclusion still ends on p.8. Two optional P2s: one "fused-conv" remains in Limitations ("graph versus fused-conv"), and A2 is still undefined in the abstract, so "A2 (fused-conv)" at first use would help.

**Re-check 31 (2026-12-11; build 10 pp., 326,779 B, SHA256 `71D9DCAD080DA1F9AF805270DB91C45DA49D12D6B236AE1389FD1112E4486BC3`): READY** - "Health rows (pointer, finite)" is clearer than "Health / pointer rows" because it names both checks, and it matches the text's "pointer stability and finiteness"; no new P0/P1, the Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 32 (2026-12-11; build 10 pp., 326,777 B, SHA256 `FE369E39A67B6689BFFE64C27AFE9025F88EE050C979F8E2E8D037D6AB3D4EF2`): READY** - "each token involves" is natural and still 9 sentences, though it repeats "token" from the same clause and is marginally less precise than "each step involves"; no new P0/P1, the Conclusion still ends on p.8, and the story line is unchanged.

**Re-check 33 (2026-12-11; build 10 pp., 326,763 B, SHA256 `E9D77ADEDA3A7C83ABB879FAA073A2F8D3941FBCA5ECB41A8D9BC146104EEDBB`): READY** - "each decoding step" removes the "every token ... each token" repetition and stays precise; the abstract is still 9 sentences, no new P0/P1, and the Conclusion still ends on p.8. Minor note: "decoding" now echoes "Batch-1 decoding", so plain "each step" would avoid both repeats, but this is optional.

**Re-check 34 (2026-12-11; build 10 pp., 326,769 B, SHA256 `46EC0EB100BECDC81D218603C664F6D00C91975CC56D6C7CF7C722B767804357`): READY** - "one decode step" is the better term and aligns with Table 1, but the unification is incomplete: "one forward" remains at Methods L108 ("the capture records one forward without executing it") and Experiments L167 ("A3's capture records one forward without executing it"), so the paper now mixes both terms; change those two as well. No new P0/P1 and the Conclusion still ends on p.8.

**Re-check 35 (2026-12-11; final build, 10 pp., 326,779 B, SHA256 `6CB66C41ACA31BE966567829A3AB9707C5512D10E5285473165DD6500010372B`): READY** - terminology is now fully unified ("one forward" 0 occurrences, "one decode step" 4), no undefined references, no new P0/P1, the Conclusion still ends on p.8, and the end-to-end story line (workload -> two lines -> 1.13x plateau -> ownership -> design -> decomposition -> results -> correctness -> boundary) remains complete.
