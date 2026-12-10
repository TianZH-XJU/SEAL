# English style audit — ACL area-chair review

**Paper:** `paper-new/main.tex` (compiled `main.pdf`, 9 pages)
**Reference:** `research/ACL_100_WRITING_STYLE.md`
**Scope:** writing only. I did not re-check any number against the artifacts; every quoted number is reproduced as written in the source. I worked read-only and created only this report.
**Method note:** PDF text extraction was not available in this environment, so column-length estimates come from exact word counts of the LaTeX source (script: count segments between section markers, strip commands) combined with a standard ACL 11 pt column capacity. Treat the estimate as ±0.1 column.

Measured source lengths (words, LaTeX commands excluded):

| Abstract | Intro | Related Work | Methods | Experiment | Results & Analysis | Conclusion |
|---:|---:|---:|---:|---:|---:|---:|
| 185 | 527 | 364 | 900 | 738 | 1036 | 209 |

The weight distribution is broadly right: Methods + Experiment + Results = 2,674 words (about 65% of body text), Intro + Related Work = 891 (about 22%). The problem is not where the words are; it is what they do inside those sections.

---

## 1. Story line

I checked the seven-link chain you specified against the source.

| Link | Where it lives | Status | Comment |
|---|---|---|---|
| (a) batch-1 GDN decode is launch/binding-bound | Abstract; Intro ¶1 ("the cost is dominated by launching the chain and by binding the state tensors") | Asserted | Plausible and consistent with the later dispatcher-call count, but the intro gives no concrete count; the six-calls-per-layer detail appears only in Methods ¶3. |
| (b) the obvious fix is graph replay, but it fails because state is rebound | Intro ¶2; Methods "Failure mode 1–2" | Argued, not shown | No concrete description of what naive capture actually does (error? stale logits? wrong tokens?). Limitations concede there is no failure control. This is the thinnest link. |
| (c) first do kernel fusion; it saturates at 1.06–1.13× (the turn) | Abstract; Intro ¶4; Results ¶2; Figure 1 ("kernel-only ceiling") | Strong | The turn is explicit and dramatized. Only weakness: the Intro puts the design (¶3) before the turn (¶4), so the reader meets the solution before the diagnosis. |
| (d) this diagnoses state ownership | Abstract; Intro ¶3; Methods "ownership contract" | Strong | The four-decision definition (allocation, lifetime, writer, binding) is the best conceptual move in the paper. |
| (e) design the fixed-address runtime | Methods ¶1–4 + contract | Strong but overstuffed | Four failure modes map one-to-one onto four decisions, but only Failure mode 4 states its property explicitly. |
| (f) graph replay gives 2.33–2.47× more; total 2.62–2.78× | Results ¶1–2; Table 2 | Strong | The decomposition is exact and the counterfactual ("if it were only faster kernels…") is stated. Estimator clutter weakens the headline paragraph. |
| (g) correctness and boundaries | Results ¶3–5; Limitations | Thorough | Boundaries are unusually honest. The correctness paragraph is a number dump that hides the result. |

**Does the chain break?** No link is missing, but two are thin:

1. **(b) is a hypothesis, not an observation.** The paper says replay "produc[es] stale state", but never says what was actually observed when capture was attempted. A reader cannot tell whether capture raises an error, silently writes the wrong buffer, or would only fail under a specific update pattern. Even one concrete sentence ("capturing the unmodified eager step raises X" or "replays but the first logits diverge from eager") would make the premise empirical. If no such run exists, say it explicitly and anchor the claim in the address contract, as the Limitations already half do.

2. **(c) is a rounded plateau presented as a ceiling.** 1.13× is the A2 point estimate; the CI upper bounds are 1.141/1.145 and the gate is 1.2. "Ceiling" implies no further kernel work could help, which two fusion steps cannot establish. "Plateau" is defensible; "ceiling" is an over-claim (see P1-10).

**Does it read like a component list or number dump?** In places:

- Methods ¶2–3 (Failure modes 1–2) read like a lab notebook: failure, mechanism, verification, lifetime, memory, smoke test, exactness caveat in one paragraph. The design principle is in there, but a reader must excavate it.
- Results ¶3 (correctness) is the clearest number dump: about twenty counts and statistics, with the decisive fact buried and the interpretation deferred to the last sentence.
- Results ¶5 (request study) is a second dump, though it is explicitly exploratory and well hedged.
- Related Work ¶2–3 are citation lists more than arguments.

---

## 2. Paragraph craft

**What works.** Most paragraphs do open with a claim and close with a pointer. The best examples:

- Intro ¶1 ends on the question ("how to turn this stateful chain into a stable execution object"), which correctly frames the paper.
- Results ¶1 ends "This establishes the size of the gain; the next paragraph asks where it comes from." This is exactly the forward pointer the style guide asks for.
- Results ¶2 ends on the falsifiable conclusion ("Therefore 2.62–2.78× cannot be explained by a faster kernel alone").
- Results ¶3 ends with a boundary ("establish replay fidelity, not quality"), and ¶5 with a next target ("points to prefill as the next optimization target, not as a paper claim").
- Related Work ¶4 ends by refusing a priority claim ("We do not claim to be the first…"), which is good ACL practice.

**Weakest openings** (quoted exactly; proposed replacements below each):

1. > "The evaluation gives a sharp answer."

   *Problem:* "sharp answer" is an evaluation, not a claim; it tells the reader nothing before the numbers arrive.
   *Rewrite:* "The evaluation separates the two explanations." (Or, stronger: "If the cost were arithmetic, kernel fusion should recover most of it. It does not.")

2. > "A second line makes the operators faster: FlashAttention, FlashDecoding++, and FlashRNN reduce memory traffic and latency…"

   *Problem:* "A second line" is a list marker, not a topic sentence. It also flattens heterogeneous work into one clause.
   *Rewrite:* "Kernel work targets the inside of a step: FlashAttention and FlashDecoding++ reduce memory traffic, FlashRNN specializes recurrent kernels, and Triton supplies the implementation path."

3. > "The closest lines each solve part of the problem."

   *Problem:* "lines" is vague and "each solve part" is filler; the paragraph immediately becomes a list of systems.
   *Rewrite:* "The closest systems solve parts of this problem while optimizing different objects: snapshots, materialized state, or launch overhead."

4. > "Batch-1 autoregressive decoding is the latency-critical regime of interactive language models, and in recurrent linear-attention models it is also a long chain of very small operations."

   *Problem:* Two broad clauses before anything concrete. It is not the banned "as LLMs grow" opening, but it still starts from a category rather than a workload.
   *Rewrite:* "In batch-1 decoding of a 24-layer Gated DeltaNet, every generated token updates a fixed-shape state S and a convolution history C in every layer, leaving a long chain of small launches."

**Weakest endings:**

5. > "…A0 is the two-pass Triton eager baseline, A1 fuses the recurrent update, A2 adds the fused short convolution, and A3 adds only capture/replay to A2."

   *Problem:* The paragraph that began with the best observation in the paper ("shape and capacity never change; only values do") ends on a four-item definition list. It is a forward reference to Figure 1/Experiment, not a closure.
   *Rewrite:* End the paragraph on the precondition ("These choices make the decode step address-stable, which is the precondition for replay"), and move the A0–A3 definitions into one sentence at the start of the next paragraph or rely on Figure 1's caption.

6. > "…In a single-token smoke test, arena-eager and dictionary-eager logits have identical SHA; state-level exactness is claimed only for the A2/A3 full-state checks in Section 5…"

   *Problem:* A Methods paragraph ends on a narrow correctness caveat about a strawman ("dictionary-eager") that appears nowhere else.
   *Rewrite:* Move to the artifact note or delete; end the paragraph on the property ("the data_ptrs read and written at replay are the capture-time set").

7. > "…Seed ranges are GDN 20266802--20266851 (full-state 20266902--20266906) and Kestrel 20266402--20266451 (full-state 20266502--20266506)."

   *Problem:* The Experiment paragraph ends on bookkeeping. Nothing tells the reader what the seeds buy.
   *Rewrite:* "Each seed fixes the token sequence and the initial state, and every arm runs the same seed, so the per-seed ratios remove input variance." (Then the ranges can stay in Table 1, which already reports them.)

---

## 3. Related Work

The four paragraphs exist, are in the right order, and each ends with a "despite" sentence. The gap sentences are mostly specific; the paragraphs are unevenly argumentative.

| ¶ | Gap sentence as written | Assessment |
|---|---|---|
| 1 Architectures | "Despite rapid architectural progress, the runtime contract of $S/C$ remains unspecified." | **Weakest.** "Runtime contract" is abstract, and the sentence restates the preceding sentence ("They do not specify where S lives…"). "Despite rapid … progress" is boilerplate. |
| 2 Kernels | "Despite strong kernel progress, the per-token binding cost is untouched." | **Good.** Specific to the thesis; the paragraph's A1/A2 plug is a nice argumentative move (though "quantify exactly this boundary" over-claims: A1/A2 probe fusion, not binding). |
| 3 Serving/graph | "Despite these advances, no serving system models the lifetime of $S/C$ as an ownership decision." | **Good.** The preceding sentence ("Their objects are requests, KV pages, calls, and static graphs, not a dense state…") earns it. |
| 4 Stateful alternatives | "Despite this proximity, none isolates the per-token ownership cost as the quantity to fix and measures it against the kernel ceiling." | **Strongest.** Specific quantity, specific comparison, and the following priority disclaimer is well judged. |

**Rewritten gap sentences.**

¶1 (keep the architecture summary, replace the last two sentences):

> They do not specify where $S$ lives, how long it lives, or when it is bound; those decisions are left to the framework, which rewrites $S$ in full and shifts $C$ every step. Despite these advances, the architecture line changes what $S$ computes, not who owns $S$ between steps.

¶2 (replace "A second line makes…"):

> Kernel work targets the inside of a step: FlashAttention and FlashDecoding++ reduce memory traffic, FlashRNN specializes recurrent kernels, and Triton supplies the implementation path [Dao22,Dao23,Sha24,Hon23,Pop24,Bec25,Til19]. These methods move arithmetic and memory access within a step; none changes who owns $S/C$ between steps. Our A1/A2 arms probe this boundary: even after fusing the recurrent update and the short convolution, the speedup stays at 1.13×. Despite strong kernel progress, the per-token binding cost is untouched.

**Lists versus argument.** ¶2 and ¶3 are the most list-like: ¶2 stacks seven citations in one sentence; ¶3 stacks six systems each with a function. The fix is to group by *object optimized* and add the consequence for this paper, as above. ¶1 and ¶4 already argue.

---

## 4. Introduction + Related Work length

**Estimate: about 1.6–1.7 ACL columns, i.e., over the 1.5-column target.**

Basis: 891 words (527 + 364). An ACL 11 pt two-column page holds roughly 520–560 words of body text per column with citations; 891 / 540 ≈ 1.65 columns. This excludes the two section headings and the full-width Figure 1 band, both of which add page pressure. It is therefore at best at the budget and most likely over by about 0.15 column, roughly 80–100 words.

**What to cut, in order of least loss:**

1. **Move the A0–A3 definitions out of Intro ¶3** (~45 words). They are already in Figure 1's caption and are defined properly in Experiment. End ¶3 on the precondition instead.
2. **Trim the 10-citation cluster in Intro ¶2 to 4 representative cites** (~8 words). The full set is in Related Work.
3. **Collapse the exact kernel numbers in Intro ¶4** ("1.056×/1.059× (A1) and 1.126×/1.127× (A2)") to "a plateau at about 1.13× (A1–A2)" (~4 words).
4. **Related Work ¶1:** merge "These papers define the shape and arithmetic of S…" into the gap sentence (~12 words).
5. **Related Work ¶4:** delete "Each is close in mechanism but different in target." (~9 words) — the next sentence says it better.
6. **Related Work ¶4:** drop the parenthetical "(base state plus log; cached inputs rather than state)" (~8 words) unless it is load-bearing.

Total saving ≈ 85 words → about 805 words ≈ 1.45–1.5 columns. Do **not** cut the four gap sentences, the "not the first" disclaimer, or the contributions.

---

## 5. Methods and Experiment depth

**Are they the most detailed sections?** Yes by volume (Methods 900, Experiment 738, Results 1,036 vs Intro 527 and Related Work 364). But volume is not depth:

- **Methods** has many implementation details (pointer verification, 200-step stress test, MiB accounting, SHA smoke test, warmup lifetime) and comparatively few design rationales. The failure→mechanism→property arc is present but only Failure mode 4 states the property explicitly:
  - FM1: failure ✓, mechanism ✓, property **implicit** (address stability), followed by verification, lifetime, memory, and a smoke test.
  - FM2: failure ✓, mechanism ✓, property **partial** (it states the scope: "the address contract covers cross-step S/C and the input token, not every temporary").
  - FM3: failure ✓, mechanism ✓, property **implicit** (same causal window, fewer launches); no property sentence.
  - FM4: failure ✓, mechanism ✓, property ✓ ("capture neither executes nor mutates S/C").
- **Experiment** describes the protocol well but justifies only the gate and the A2→A3 increment:
  - *Why four arms:* implied one sentence each, but no explicit "A1 rules out X, A2 rules out Y".
  - *Why the gate:* excellent ("above the confidence upper bound of the kernel-only A2 path (1.141/1.145), so passing cannot be explained by kernel fusion alone").
  - *Why paired seeds:* not explained. Add: "Each seed fixes the sequence and initial state and is run by every arm, so the per-seed ratio removes input variance."
  - *Why the upper median (ninth of 16):* not explained. Add: "The upper median summarizes a seed without letting one slow step dominate."
  - *Why 16 decode steps:* not explained. Add if it matters: "16 steps reach steady state after six warmups and keep each seed short enough to run 200 arm rows."
  - *Why A2→A3 is the clean increment:* explicit and correct.

**Where more depth is needed:**

1. **A mapping table**: failure mode → ownership decision → mechanism → property → evidence. This would replace 150–200 words of Methods prose and make the design legible at a glance. It is the single highest-value addition to the paper.
2. **One sentence per arm saying what it rules out** (e.g., "A1 isolates the recurrent kernel; A2 adds convolution; because A2→A3 changes nothing else, the graph increment is causal").
3. **An explicit property sentence at the end of each failure-mode paragraph**, in the same grammatical form.
4. **A concrete failure description for naive capture** (link b), or an explicit sentence that it was not run and why.

**Where less depth:** pointer verification mechanics, the SHA smoke test, the MiB accounting that duplicates Table 1, and the H2D correction arithmetic in the request paragraph. These belong in the artifact note or table notes.

---

## 6. Vocabulary

**Empty adjectives / banned phrasing.** No assertive use of "novel", "powerful", "significant", or "has attracted increasing attention". The only soft adjectives are "clean" (twice), "sharp" (once), and "stable" (once, about tile choices). That is a good result for an ACL submission; the fixes are small.

**Over-claims:**

- "kernel-only ceiling 1.13×" (Figure 1): the CI upper bound is 1.145 and further fusion is not excluded. Use "plateau".
- "Our A1/A2 arms quantify exactly this boundary" (Related Work ¶2): they probe it; they do not isolate binding cost.
- "still launch-bound" (Figure 1): an interpretation, not a measurement. Either support it with the dispatcher-call count or label it as an interpretation.

**Undefined or forward-referenced terms:**

- **TPOT** is used in the abstract and never expanded. Define at first use: "time per output token (TPOT)".
- **GDN** is used as an abbreviation ("GDN-340M", "GDN logits") but never expanded as an abbreviation; "Gated DeltaNet" is spelled out, then GDN appears. Add "Gated DeltaNet (GDN)" once.
- **H2D** appears only in the request paragraph. Expand: "host-to-device (H2D)".
- **"canonical" cache/state** is used in Methods before the 127-token prefill is defined. Define at first use: "the cache produced by the 127-token prefill".
- **"health checks"** (protocol paragraph) is vague; the Results call them "pointer stability and finiteness checks". Use one name throughout.

**Non-native or vague sentences:**

- > "The single graph step is thus more than twice the entire kernel ladder in multiplicative terms."

  Rewrite: "Graph replay alone is thus more than twice the entire kernel ladder."
- > "the timing origin is then the canonical state"

  Rewrite: "timing then starts from the canonical state."
- > "The two-level ratio is closed by construction…"

  Rewrite: "The decomposition is exact by definition…" (or cut; it only explains the table).
- > "These are stable tile choices for each path…"

  Rewrite: "Each path uses a fixed tile configuration…" (and say whether it was chosen before the confirmatory run).
- > "warm request time is tokenization + prefill + decode"

  Understandable but informal; "Warm request time is the sum of tokenization, prefill, and decode" is ACL register.
- > "decode control flow is independent of token content"

  Imprecise: greedy argmax depends on content; the number of steps does not. Rewrite: "the number of decode steps is fixed, and all arms share the same sequence".

**Terminology consistency:**

- "batch-1" (Intro) vs "batch=1" (Conclusion, Limitations). Pick one form.
- "writability" (Conclusion) vs "writer" (the four decisions elsewhere); and the Conclusion lists allocation, writability, lifetime but omits binding. Use the same four nouns everywhere: allocation, lifetime, writer, binding.
- `\section{Experiment}` should be "Experiments" (ACL convention; also matches "Results and Analysis").
- `$D=256$` vs plain `D=256`; minor.

---

## 7. Prioritized fixes

### P0 — must fix before submission

**P0-1. The correctness paragraph is a number dump, not an argument (Results ¶3, L164).**

> "The finer check shows that only A2/A3 are bit-identical on the reported checks: A0/A1 use different reduction orders, so their per-layer S/C digests differ on nearly every seed, and their first logits differ on 48/50 (GDN) and 40/50 (Kestrel) for A0, and 13/50 and 14/50 for A1, while token sequences still agree on 49--50/50."

**Problem.** Eight counts in one sentence. The reader meets divergences before learning that they are pre-existing reduction-order effects, so the paragraph initially reads like evidence that the graph path is numerically unstable. The decisive fact (graph vs A2 agrees 50/50) is split between the first and fifth sentences; the oracle and the boundary come last. The 600/25 counts are uninterpretable without the accounting.

**Action.** Reorder to claim → decisive evidence → explanation of the non-graph differences → full-state check → oracle → boundary. Full rewrite in Top 5 #1. Move the digest-chain caveat to the table note or artifact, and give the accounting for 600/25 (e.g., 5 seeds × 5 steps × 24 layers).

**P0-2. The headline paragraph introduces three estimators for the same quantity and shows division (Results ¶1, L138).**

> "The seed-level median TPOT falls from 25.92 to 9.93 ms/token on GDN-340M and from 27.28 to 9.94 ms/token on Kestrel; 25.92/9.93=2.610 and 27.28/9.94=2.744 are median ratios, while the headline values are geometric means of paired per-seed ratios."

**Problem.** After the headline (2.621/2.782), the reader gets a second and third estimate of the same effect plus an arithmetic identity. It looks as if the headline needs defending, and it obscures which number is the result. The opening sentence ("StateArena improves decode TPOT") also under-sells the size of the effect.

**Action.** Headline → absolute TPOT → one sentence on why Table 2's ratios differ → sensitivity → scope → pointer. Full rewrite in Top 5 #2.

**P0-3. Failure-mode paragraphs 1–2 are implementation notes, not design (Methods, L84 and L87).**

> "The runtime does not guard every write; it records tensor identity and \texttt{data\_ptr} after \texttt{load\_cache} and verifies them at the end of each arm, and a separate 200-step stress test records pointers at steps 1/2/8/32/200."

> "The pool costs about 24 MiB for $S$ plus 0.84 MiB for $C$, roughly 1.5\% of the 1,658 MiB peak allocation, which is \texttt{max\_memory\_allocated} and excludes reserved and driver memory."

**Problem.** Each paragraph carries five or six ideas (failure, mechanism, verification, lifetime, memory, smoke test, exactness caveat). The property that the design establishes is never stated as a property, and the evidence/cost details duplicate Table 1 and the Experiment protocol. A reviewer reads them as a changelog.

**Action.** Enforce four sentences per failure mode: (1) failure, (2) mechanism, (3) property, (4) one evidence sentence. Move verification/cost/SHA details into a short "Address stability and cost" paragraph after the four modes or into the artifact note. Delete the MiB sentence here (Table 1 already reports 24 + 0.84 MiB and 1,658 MiB peak) and the dictionary-eager smoke test. Example property sentence: "The property is address invariance: every cross-step tensor keeps one \texttt{data\_ptr} for the whole session while its values change in place." See Top 5 #3.

### P1 — should fix

**P1-1. The abstract attributes the total to StateArena without saying the baseline already uses the fixed-address pool.**

> "…it reaches 2.621$\times$ and 2.782$\times$ decode TPOT speedups over a two-pass eager baseline; graph replay alone contributes 2.328$\times$/2.468$\times$ over the fused-conv path."

**Problem.** A0 shares the state pool (Experiment: "The fixed-address state pool, static token buffer, and in-place updates are common to all arms"), so the 2.62/2.78 total measures kernels + graph, not ownership. The body says this three times; the abstract does not, so a reviewer may read the abstract as claiming an ownership effect that was never separately estimated.

**Action.** "…over a two-pass eager baseline that already uses the same fixed-address state pool; graph replay alone contributes 2.328$\times$/2.468$\times$ over the fused-conv path." This is both more honest and harder to misread.

**P1-2. Link (b) is argued, not shown.**

> "Eager decoding, however, creates new token tensors and points $S/C$ at new objects as values change, so replay writes the captured buffer while the next eager step reads a different one, producing stale state."

**Problem.** The central premise (naive replay fails) is never described concretely. Did capture error out? Did it replay with stale state and wrong logits? A reader cannot tell. Limitations admit there is no failure control, which is fine, but the paper should still say what the failure is.

**Action.** Add one or two sentences: "Capturing the unmodified eager step fails with [exact error]." Or: "It captures, but replay writes the previous buffer; the first logits diverge from eager by [check]." If it was not run, say: "We did not run this arm; capture rejects the mutable Python-side binding at record time, and the address contract predicts stale state otherwise." Anchor the claim in a specific check either way.

**P1-3. Related Work ¶1's gap sentence is generic and duplicates the previous sentence.**

> "Despite rapid architectural progress, the runtime contract of $S/C$ remains unspecified."

**Problem.** "Runtime contract" is abstract; the sentence restates "They do not specify where S lives, how long it lives, or when it is bound." "Despite rapid … progress" is boilerplate.

**Action.** "Despite these architectural advances, no model specifies where $S$ is allocated, who writes it at each token, or when it is rebound; every decode step therefore rewrites $S$ in full and shifts $C$." (Or: "…the architecture line changes what $S$ computes, not who owns $S$ between steps.")

**P1-4. Related Work ¶2–3 read as citation lists.**

> "A second line makes the operators faster: FlashAttention, FlashDecoding++, and FlashRNN reduce memory traffic and latency, and Triton provides a practical implementation path…"

**Problem.** "A second line" is a list marker, and seven works are flattened into one clause with no distinction between attention kernels, recurrent kernels, and an implementation substrate. ¶3 does the same with six systems.

**Action.** Group by object optimized and state the consequence, as in the ¶2 rewrite in §3. Keep the A1/A2 plug, but change "quantify exactly this boundary" to "probe this boundary".

**P1-5. Intro ¶3 ends on an arms definition dump.**

> "Because the same fixed-address runtime is shared by every arm of our study, kernel fusion and graph replay can be measured separately: A0 is the two-pass Triton eager baseline, A1 fuses the recurrent update, A2 adds the fused short convolution, and A3 adds only capture/replay to A2."

**Problem.** The paragraph already defines ownership, lists three mechanisms, and now defines four arms; the ending is a list, not a pointer, and the opening observation is lost.

**Action.** End ¶3 on "These choices make the decode step address-stable, which is the precondition for replay." Move the arm definitions to one sentence at the start of ¶4 or leave them to Figure 1 and Experiment.

**P1-6. Intro ¶2's citation cluster is too dense.**

> "Adjacent systems optimize requests, KV caches, attention workspaces, or static dataflow [Kwo23,Yu22,Agr23,Zho24b,Pat23,Zhe23b,Ye25b,Gho25,Che18e,Jia19b], and the closest stateful-graph work targets snapshot/restore or first-token latency [Su26d]."

**Problem.** Ten citations in one clause; the reader cannot tell which system does what, and Related Work covers them anyway.

**Action.** Keep 3–4 representative cites (serving, graph, static dataflow) and defer the rest: "…[Kwo23,Ye25b,Gho25,Che18e]…".

**P1-7. Intro + Related Work exceed the 1.5-column budget.**

**Estimate.** 891 words ≈ 1.6–1.7 columns (details in §4). **Problem.** The paper is front-heavy against the ACL norm, and the figure band makes it worse. **Action.** Apply the six cuts in §4 (~85 words → ~1.45–1.5 columns). This also fixes P1-5 and P1-6.

**P1-8. The abstract has nine numbers and one ambiguity.**

> "We first do what a kernel engineer would do: fuse the recurrent update and the short convolution. The gains are only 1.06$\times$ and 1.13$\times$…"

**Problem.** The two numbers are A1 and A2, not the two checkpoints, but the sentence does not say so; a reader will assume checkpoints. Together with 2.621, 2.782, 2.328, 2.468, 50/50, and 5/5, that is nine numbers in 185 words (the ACL mean is 165; the guideline is 1–2 headline numbers).

**Action.** "Fusion alone gives only 1.06–1.13$\times$." Keep 1.13 (ceiling), 2.328/2.468 (increment), 2.621/2.782 (total), 50/50, 5/5. Target 165 words.

**P1-9. The run-selection sentence invites suspicion.**

> "We report only the pre-registered confirmatory run; earlier trials were excluded for prefill misalignment, arm-order/gate defects, or concurrent audit load, as recorded in the manifest."

**Problem.** "Arm-order/gate defects" and "audit load" are opaque, there are no counts, and the manifest is not in the submission. A reviewer may read "earlier trials were excluded" as a forking path even though the stated reasons are protocol defects.

**Action.** "We report the pre-registered confirmatory run. N pilot runs were discarded before it for protocol defects (prefill misalignment; arm-order and gate bugs; concurrent GPU load from an unrelated audit), all logged in the artifact manifest; no run that passed the protocol was excluded." Include the manifest as an artifact or cite its section.

**P1-10. "Kernel-only ceiling" over-claims.**

> Figure 1: "kernel-only ceiling 1.13$\times$; still launch-bound"

**Problem.** 1.13 is a point estimate with CI upper 1.145; two fusion steps do not establish a ceiling. "Still launch-bound" is an interpretation.

**Action.** "kernel-only plateau 1.13$\times$ (CI upper 1.145$\times$); still launch-bound (dispatcher-call count)". If a ceiling claim is intended, argue it: no remaining dispatcher calls are in the recurrent path.

**P1-11. The protocol paragraph describes the design but does not justify it.**

> "Each checkpoint uses 50 unique seeds plus five full-state seeds; arm order is randomized per seed… the ninth value (upper median) is that seed's TPOT…"

**Problem.** Why paired, why upper median, why 16 steps, why 50 are not explained. The style target asks for the experiment as a deliberate argument.

**Action.** Add one clause each: pairing removes input variance because every arm runs the same seed; the upper median is robust to one slow step; 16 steps reach steady state after six warmups; 50 seeds give the reported CI width (if that is the reason). Do not add a rationale you cannot support.

**P1-12. The request-study paragraph is a second number dump.**

> "With one measurement per cell, the ratio is 1.007--1.386$\times$; adding the first H2D/context-initialization term … lowers the maximum from 1.386$\times$ to 1.349$\times$ and leaves the minimum at 1.007$\times$…"

**Problem.** The correction arithmetic belongs in Table 4's note; the paragraph's real finding (prefill dominates and dilutes the decode gain) is buried in the middle.

**Action.** Open with "At request level, prefill dilutes the decode gain." Keep 1.007–1.386, the prefill range, and the next-bottleneck conclusion. Move the corrected ratios to the table note.

### P2 — polish

| Location | Quote | Fix |
|---|---|---|
| Intro ¶4 | "The evaluation gives a sharp answer." | "The evaluation separates the two explanations." |
| Intro ¶4 | "The single graph step is thus more than twice the entire kernel ladder in multiplicative terms." | "Graph replay alone is thus more than twice the entire kernel ladder." |
| Related Work ¶4 | "…we claim a clean decomposition that shows where the time actually is." | "…we claim a decomposition that shows where the time actually is." (Keep "clean graph increment" in Experiment; it is precise there.) |
| Experiment | "These are stable tile choices for each path…" | "Each path uses a fixed tile configuration…" (say if chosen before the confirmatory run). |
| Throughout | "Batch-1" vs "batch=1" | Unify (e.g., "batch size 1" or "batch-1"). |
| Section heading | `\section{Experiment}` | `\section{Experiments}`. |
| Methods ¶4 | "the timing origin is then the canonical state" | "timing then starts from the canonical state." |
| Results ¶2 | "The two-level ratio is closed by construction…" | "The decomposition is exact by definition…" (or cut; it only explains the table). |
| Conclusion | "StateArena moves allocation, writability, and lifetime from per step to per session" | "StateArena fixes allocation, lifetime, writer, and binding for the session." (Match the four-decision vocabulary.) |
| Conclusion | "State ownership is the premise for replay, but A0 already uses the same pool, so we do not estimate its additive contribution." | Cut here (third repetition; it is in Results ¶2 and Limitations). End on scope/quality instead. |
| Methods ¶3 | "dispatcher calls" | "kernel launches" for an ACL audience, or define once. |
| Protocol | "correctness, full-state, and health checks" | "pointer-stability, finiteness, and full-state checks" (match Results). |
| Request ¶ | "first H2D/context-initialization term" | Expand H2D once: "host-to-device (H2D)". |
| Intro ¶1 / Experiment | "GDN-340M" and "GDN logits" | Introduce "Gated DeltaNet (GDN)" once. |
| Abstract | "decode TPOT speedups" | "time per output token (TPOT)" at first use. |
| Table 1 | No parameter count for GDN-340M | If known, state it ("0.34B parameters"); the name otherwise implies a size the table never gives. |
| Experiment | "decode control flow is independent of token content" | "the number of decode steps is fixed, and all arms share the same sequence". |
| Figure 1 | "still launch-bound" | Label as interpretation or support with the dispatcher-call count. |

---

## 8. Top 5 rewrites

### 1. Results ¶3 (correctness) — full replacement

> **Graph replay is numerically faithful to A2, and the remaining arm differences predate the graph.** On both checkpoints, the graph and fused-conv paths agree on generated tokens, the per-layer state digest, and the first-logit SHA for all 50 seeds. A0 diverges from the graph path on 1/50 seeds (GDN-340M: 20266841; Kestrel: 20266448), and A1 on 0/50 (GDN-340M) and 1/50 (Kestrel: 20266448). These divergences are reduction-order effects, not replay effects: A0 and A1 accumulate in a different order, so their per-layer $S/C$ digests differ on nearly every seed, and their first logits differ on 48/50 and 40/50 seeds (A0) and 13/50 and 14/50 (A1), while their token sequences still agree on 49--50/50. We therefore scope exactness to graph versus A2. An independent five-seed check compares full logits, $S$, and $C$ at steps 1/2/4/8/16 against A2: all 600 $S$, 600 $C$, and 25 logits comparisons are SHA-equal with maximum relative L2 error 0.0. (The 50-seed chain is 17 digests of eight per-layer scalars, a weaker check than this full-tensor one.) All 200 arm rows per checkpoint pass pointer-stability and finiteness checks (Table~\ref{tab:correct}), with 1,658 MiB peak allocation. Against the FLA oracle, GDN's logits/state/convolution rel-L2 errors are 1.83e-6/9.46e-7/5.85e-7 and Kestrel's are 6.26e-7/8.11e-7/5.12e-7, with 100% top-1 agreement at a 1e-2 tolerance. Graph replay thus preserves A2's computation; it does not establish output quality.

*Why:* claim first; one paragraph per idea; all counts kept; the reader now knows that graph vs A2 is exact and that A0/A1 differences are pre-graph. Add the 600/25 accounting ("5 seeds × 5 steps × 24 layers") if that is indeed the derivation.

### 2. Results ¶1 (headline) — full replacement

> **StateArena is 2.6–2.8× faster in decode TPOT on both checkpoints.** GDN-340M reaches 2.621× [2.594, 2.650] and Kestrel 2.782× [2.748, 2.817] over A0, with 50 paired seeds per checkpoint. The seed-level median TPOT falls from 25.92 to 9.93 ms/token on GDN-340M and from 27.28 to 9.94 ms/token on Kestrel (Table~\ref{tab:speed}). Table~\ref{tab:speed}'s ratios are computed from these medians and therefore differ slightly from the headline paired geometric means; a median-of-ratios sensitivity gives 2.605× [2.564, 2.641] and 2.745× [2.704, 2.806], so the conclusion does not depend on the estimator. These are decode-only numbers: they exclude prefill, model loading, graph capture, tokenization, and request scheduling. This establishes the size of the gain; the next paragraph asks where it comes from.

*Why:* one estimator is the result; the others are sensitivity. The division disappears. The forward pointer stays.

### 3. Methods "Failure mode 1" — full replacement

> **Failure mode 1: allocation and rebinding.** Eager decode may create new state tensors or point $S/C$ at new objects, while a graph records device pointers; replay then writes the captured buffer while the next eager step reads a different object, producing stale state. StateArena removes the possibility of rebinding: each layer owns one $S$ buffer and one $C$ buffer for the session (48 independent per-layer buffers rather than one contiguous block), and \texttt{LayerBuffer} is a frozen dataclass, so attribute assignment fails immediately rather than silently changing an address. Values change in place, through \texttt{copy\_} from the canonical cache and through the in-place update kernels. The property is address invariance: for every timed step, the identity and \texttt{data\_ptr} of each cross-step tensor equal the capture-time set. We check rather than assume it: the runtime records identity and \texttt{data\_ptr} after \texttt{load\_cache} and re-verifies them at the end of every arm, and a 200-step stress test samples pointers at steps 1, 2, 8, 32, and 200. One pool per session is allocated, initialized from the canonical cache, used for six warmup and 16 timed steps (A3 records one capture), and released; it costs 24 MiB for $S$ and 0.84 MiB for $C$, about 1.5% of the 1,658 MiB peak (\texttt{max\_memory\_allocated}, excluding reserved and driver memory).

*Why:* one arc (failure → mechanism → property → evidence → cost); the defensive "does not guard every write" becomes a positive statement; the SHA smoke test is gone. Consider moving the cost sentence to a shared resource paragraph, since Table 1 repeats it.

### 4. Intro ¶4 opening (the turn)

> "The evaluation gives a sharp answer. Kernel-only fusion yields 1.056×/1.059× (A1) and 1.126×/1.127× (A2) on the two checkpoints. Adding graph replay to A2 yields 2.328×/2.468×… The single graph step is thus more than twice the entire kernel ladder in multiplicative terms."

Replacement:

> "The evaluation separates the two explanations. Kernel-only fusion yields 1.056×/1.059× (A1) and 1.126×/1.127× (A2) on the two checkpoints---a plateau at about 1.13×. Adding graph replay to A2, with no further kernel change, yields 2.328×/2.468×, for totals of 2.621×/2.782× over 50 paired seeds. Graph replay alone is thus more than twice the entire kernel ladder."

*Why:* the opening names what the numbers decide; "plateau" is defensible where "ceiling" is not; "with no further kernel change" makes the causal claim explicit; the awkward "in multiplicative terms" disappears.

### 5. Related Work ¶1 (full paragraph)

> **Recurrent linear attention.** Recurrent linear-attention models keep a fixed-size state instead of a growing attention map [Sun23,Gu23,Sch21,Yan23b], and DeltaNet, Gated DeltaNet, and Kimi Linear refine the update rule [Yan24b,Yan24e,Zha25f]. These papers define the shape and arithmetic of $S$ and are the reason decoding is a stateful chain at all. They do not specify where $S$ lives, how long it lives, or when it is bound; those decisions are left to the framework, which rewrites $S$ in full and shifts $C$ every step. Despite these architectural advances, no model specifies where $S$ is allocated, who writes it at each token, or when it is rebound.

*Why:* the gap sentence now names the missing object rather than "the runtime contract", and it no longer repeats the preceding sentence verbatim.

---

## 9. Verdict

**The causal story is complete and unusually honest, but the paper buries its best argument under bookkeeping: rewrite the correctness and headline paragraphs, turn Methods' failure modes into failure → mechanism → property, and trim Intro + Related Work to 1.5 columns, and it reads like an ACL paper rather than a lab notebook.**
