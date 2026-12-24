# Storytelling audit — Section 3 (Methods)

**Scope:** `D:\experiment-tzh\paper-new\main.tex`, Section 3 only (six subsections, lines 77–122, `\section{Methods}` to `\section{Experiments}`). Read-only review; no source file was modified.
**Build verified:** `main.pdf` is 10 pages, 316,371 bytes, SHA256 `DD348C1E6BB5B0185092C5B54B93E681D8775ECB9D911AE2781D0DA3D1DB9EB8` (matches `main.log`: "Output written on main.pdf (10 pages, 316371 bytes)"). The hash and size match the values given in the task.
**References read:** `research/EXEMPLARS_ACL_FAMILY.md`, `research/ACL_100_WRITING_STYLE.md` (Section 6.3).

**One-line verdict:** the story spine is real and the subsection order is the right one, but 3.5 (capture/replay) is a stub at the story's climax, 3.1 mixes preliminaries with kernel detail, and the symbol contract has collisions. **No P0; six P1 groups; final verdict REWRITE (local revision).**

---

## 1. Is it a progressive story or a component manual?

**Progressive, not a manual.** The subsection order is exactly the requested chain — decode step/address contract → fixed-address state → in-place token/state → fused convolution → capture/replay → ownership contract — and each subsection is motivated by the previous one:

- 3.1 closes with the contract: "We say a decode step is graph-safe when three conditions hold: cross-step tensors (token, $S$, $C$, and the graph logits) keep their addresses across capture and replay; the capture region contains no host synchronization or new state allocation; and replay matches the eager path numerically." Then: "The rest of this section derives the runtime from these conditions." That is a derivation promise, not a component list.
- 3.2 opens on the failure: "Eager decode may create new state tensors or point $S/C$ at new objects, while a graph records device pointers; replay then writes the captured buffer while the next eager step reads a different object, producing stale state."
- 3.3 calls the token "a second source of churn".
- 3.4 opens on the convolution's launch chain and window temporary.
- 3.5 supplies the binding step.
- 3.6 closes the derivation: "By construction, none of the four decisions is sufficient alone."

Two joints are weak:

1. **3.1 is half preliminaries, half kernel manual.** It contains the model shapes, Eq. 1, the two-pass baseline, the fused-kernel grid, the full computation chain, the graph-safe definition, and the canonical-cache definition (319 words). The fused recurrent kernel is a main mechanism, but it is introduced before the state-ownership problem has been derived, and it never gets its own failure→mechanism→property paragraph (its property is buried in 3.3: "The fused recurrent kernel reads each element of $S$ once and writes it once, so no intermediate $S$ is materialized.").
2. **3.5 is the shortest subsection (138 words)** although binding is the step that produces the headline jump. It has no explicit failure mode, and the "capture-safe patch" is named but never specified.

So: no P0. The story is not broken; the middle and the end of the derivation are unevenly developed.

---

## 2. Failure mode → mechanism → property, per subsection

| Subsection | Failure mode | Mechanism | Explicit property sentence | Verdict |
|---|---|---|---|---|
| 3.1 decode step / address contract | n/a (preliminaries) — the three graph-safe conditions are stated at the end | Eq. 1, two-pass baseline, fused grid, full step chain | No "property" sentence. The graph-safe definition is a contract, and the style-guide sentence "state is fixed-shape, values change" is **absent from Methods** (it appears only in the Introduction, line 35) | Weak joint |
| 3.2 fixed-address state | Yes, first sentence (rebinding → stale state) | per-layer arena, frozen dataclass, in-place `copy_`, pointer snapshots | Yes: "The property is address invariance: for every timed step, the identity and \texttt{data\_ptr} of each cross-step tensor equal the capture-time set." | Strong, but overloaded (allocation + lifetime + protocol + API) |
| 3.3 in-place token/state | Yes: "The token tensor is a second source of churn" | persistent $1\times1$ int64 buffer, `fill_`, argmax outside, same-buffer conv/state writes, private scratch pool | Yes: "The property is that the address contract covers every tensor that survives a step---$S$, $C$, the input token, and the graph logits---while step-local scratch may be pooled." | Strong |
| 3.4 fused short convolution | Yes: six dispatcher calls and a window temporary | one kernel, in-place history, 512-channel slices, FP32 accumulation | Yes: "The property is that the convolution keeps the same causal window and in-place history while removing the window temporary and most of the launch chain." | Good, but the in-place safety reason is missing |
| 3.5 capture and replay | **No explicit failure mode.** The reader has to import it from 3.1 | warmups, patch, capture without execution, reload, graph contents | Yes, but capture-only: "The property is that capture neither executes nor mutates $S/C$, and replay starts from the canonical state; the correctness checks are in Section~\ref{sec:results}." Replay equality is not part of the stated property | **Weakest** |
| 3.6 ownership contract | Restates the four decisions/failure modes | mapping + conjunction argument | No sentence; the table carries properties | Synthesis, fine, but the "one-to-one" claim is inaccurate (see P1-5) |

**Same grammatical form?** 3.2–3.5 all start with "The property is", which is good and consistent. But 3.2 uses a noun phrase ("address invariance: ...") while 3.3–3.5 use *that*-clauses. Standardize to "The property is that ..." (P2). 3.5's property is also narrower than the graph-safe condition it is supposed to discharge (it omits "replay matches the eager path numerically", which 3.1 lists as condition three).

---

## 3. Do the new implementation details do argumentative work?

| Detail | Where | Argumentative work? | Assessment |
|---|---|---|---|
| Two-pass structure ("two launches that each read $S$") | 3.1 | **Yes** | It is the failure mode that motivates the fused recurrent kernel (one read, one write). |
| Grid $(B\cdot H,\lceil V/\texttt{block\_v}\rceil)$ | 3.1 | Partly | It argues that one program owns one $(\text{head}, V\text{-block})$ and therefore loads its $S$ tile once. But $B$, $V$, and `block_v` are undefined here; the tile values only appear in §4. |
| Arena API (`LayerBuffer`, `torch.zeros`, `copy_`, `load_cache`, `reset`, `record_snapshot`, `data_ptr`) | 3.2 | Mixed | The frozen dataclass and the identity/`data_ptr` snapshot argue for address invariance. `reset` and `record_snapshot` are inventory: they describe the API surface, not a failure mode. Seven API identifiers in 272 words is the closest the section comes to an API reference. |
| Token dtype/shape check | 3.3 | **Yes, small** | It is the boundary enforcement of the input contract: "so the graph input is checked at the boundary." |
| Grid $(B,\lceil C/\texttt{BLOCK\_C}\rceil)$ and six 512-channel slices | 3.4 | **Could, but does not** | The disjoint-slice structure is exactly what makes the in-place history update safe, but the text never draws that conclusion. As written it is descriptive. |
| Capture patch | 3.5 | **No** | "a capture-safe patch of host-side operations" names no operation, so the reader cannot see what would break without it. |
| Warmup/timed-step counts, "A3 records one capture" | 3.2 | **No** | These are §4 protocol facts repeated in Methods. |
| Memory accounting (24 MiB + 0.84 MiB, ~1.5% of 1,658 MiB) | 3.2 | **Yes** | This is the resource/complexity paragraph the style guide asks for (6.3 item 6), with a clear denominator and an explicit `max_memory_allocated` scope. |

**Most lab-notebook-like passage (3.2, line 93):**

> "One pool per session is allocated, initialized, used for six warmup and 16 timed steps (A3 records one capture), and released; it costs 24 MiB for $S$ plus 0.84 MiB for $C$, about 1.5\% of the 1,658 MiB peak (\texttt{max\_memory\_allocated}, excluding reserved and driver memory)."

Why: one sentence carries a five-verb lifecycle, the experiment protocol (six warmups, 16 timed steps, one capture), and a memory ledger. The memory ledger earns its place; the protocol does not, because §4 already says "Every arm receives six pre-timed steps: three base warmups plus three capture/eager warmups" and "16 greedy decode steps".

**Runner-up (3.4, line 99):** "history shifts from low to high $k$, the last row receives the current projection, SiLU applies to all $3HD=3072$ QKV channels, each product is rounded to the compute dtype, and accumulation is FP32." This is a kernel changelog; the precision clauses matter for the exactness claim, but the history-shift description needs the safety argument to be more than narration.

---

## 4. Does the reader learn *why*, not just *what*?

**Where the why is present and well done:**

- 3.2 explains the frozen dataclass: "so attribute assignment fails immediately rather than silently changing an address."
- 3.2 explains `copy_`: values change in place, addresses do not.
- 3.3 explains the token buffer (graph captures an address), argmax outside (host-side sampling), and the private pool (the arena constrains cross-step state, not all scratch).
- 3.4 explains the convolution fusion (six dispatcher calls, window temporary).
- 3.5 explains warmup (allocator/kernels to steady state) and the cache reload (warmup rewrites $S/C$).
- 3.6 explains why there is no ownership ablation: "A0 already uses the same pool, and a naive-capture arm would fail rather than run, so it would not yield a timing ratio."

**Where the why is missing:**

1. **3.2, buffer layout.** "two buffers per layer (48 in total) rather than one contiguous block" states the choice but not the reason. The reader cannot tell whether this is for shape clarity, per-tensor pointer checks, kernel arguments, or something else. Give the actual reason.
2. **3.4, in-place history safety.** The convolution reads the old history and writes the new history into the same buffer. Why is that race-free? The answer is presumably that each program owns a disjoint channel slice and reads before writing, but the text never says it. Without that sentence, "in place" reads as an assertion.
3. **3.5, the patch.** What host-side operations are patched, and what would each do if left in place (allocate? synchronize? read a Python value)? The section cannot be checked or understood without this.
4. **3.5, the reload after capture.** "Warmup rewrites $S/C$, so the canonical cache is reloaded before and after capture." If capture "does not execute it or write $S/C$", the reload *after* capture needs its own reason. Either state it (e.g., the capture path touches the buffers in a way that must be undone) or drop it.
5. **3.5, one step only.** The text says the graph covers one decode step because sampling stays outside. That is good, but it does not say why capturing a multi-step loop is impossible or undesirable (host-side argmax between steps). One clause would close it.
6. **3.6, "would fail rather than run".** This is reasoned, not measured (§5 Limitations admits there is no naive-capture failure control). Hedge it: "we expect it to fail" rather than "it would fail".
7. **3.1, why this geometry.** $E=1$ and $C_{\mathrm{ch}}=3HD$ are stated as facts; that is fine for a preliminary, but the sentence "The step runs embedding, QKV projection, causal short convolution, ... and the MLP" is a long chain whose only runtime-relevant stages are the convolution, the recurrent update, and the readout. Trim it or mark which stages the runtime touches.

---

## 5. Length

Methods is the longest prose section, which is appropriate:

| Section | Words |
|---|---:|
| Introduction | 608 |
| Related Work | 366 |
| **Methods** | **1,460** |
| Experiments | 1,001 |
| Results and Analysis | 1,395 |
| Conclusion | 453 |

Per Methods subsection:

| Subsection | Words | Comment |
|---|---:|---|
| 3.1 decode step / address contract | 319 | Too much for a preliminary: shapes + equation + two-pass baseline + grid + full chain + graph-safe + canonical cache |
| 3.2 fixed-address state | 272 | Longest mechanism subsection; ~40 words are §4 protocol |
| 3.3 in-place token/state | 268 | Appropriate |
| 3.4 fused convolution | 178 | A little thin for a central mechanism, but adequate |
| 3.5 capture and replay | 138 | **Too thin for the step that produces the main gain** |
| 3.6 ownership contract | 259 (including Table 1) | Appropriate for a synthesis |

Overall it is not an API reference, but 3.2 flirts with one. Rebalance: +40–60 words to 3.5, −30–40 to 3.2 (move protocol to §4), −20 to 3.1 (trim the computation chain). That keeps Methods the most detailed section while making 3.5 carry its weight.

---

## 6. Does it imitate the exemplars' method moves?

**Moves it does imitate:**

- **Mechanism then property** (the SWS "mechanism, property" pattern, e.g. its "lossless acceleration" claim): the repeated "The property is ..." sentences in 3.2–3.5 are exactly this move, in the paper's own words.
- **Ordered moves** (QST's "First ... Second ... Finally ..."): imitated structurally by the subsection order rather than by a sentence-level enumeration.
- **State the delta from the standard recipe** (SWS: "What we changed vs. the standard approach"): imitated in spirit by 3.6 ("none of the four decisions is sufficient alone"), but placed at the *end*. The SWS move works because the delta is announced before the mechanism. Here the reader does not learn that ownership is a conjunction until the last subsection.

**Move it does not imitate (recommendation):** add one delta sentence at the end of 3.1, e.g.:

> Relative to eager decoding, StateArena changes two things: the state is allocated once per session, and the step is bound once; the rest of this section derives each change from a failure mode.

**No copied phrasing detected.** "The property is", "By construction", and "the four-arm design holds it fixed" are generic connective phrases, not lifted sentences.

---

## 7. Transition to Experiments and the ownership-contract table

**Transition:** natural but not pointed. 3.6 ends "Table~\ref{tab:contract} summarizes the mapping from decision to evidence", and §4 opens with "Models and inputs." That is a standard handoff, and 3.6 already supplies the bridge: "the four-arm design holds it fixed across arms so that the measured differences come from kernels and from replay, not from ownership." A forward-pointing final sentence would make it explicit: "With ownership fixed across arms, Section~\ref{sec:experiment} varies only the kernels and the replay."

**Does Table 1 earn its place?** Partly. The Decision→Evidence mapping is new and useful (200/200 arm rows; A3 replays 16 steps; 50/50 graph vs A2 and 5/5 full state; A3/A2 2.328×/2.468×). The Mechanism and Property columns largely repeat 3.2–3.5 verbatim, so they cost space without adding an argument. Two concrete problems:

- The Property column duplicates the property sentences rather than advancing the conjunction argument.
- The Binding row's evidence is a speedup, which shows the payoff, not that "replay cannot re-resolve Python objects". The pointer-stability check is the evidence for that property; the speedup belongs in Results.

**Recommendation:** keep Decision and Evidence; replace Property with **"Failure if absent"** (rebinding / stale state / shifted history / stale pointers) so the table *proves* the conjunction instead of restating it. Or drop the table and fold the evidence into 3.6 prose. As is, it is P2, not P1.

---

## 8. Symbol audit after the restructure

| Symbol / term | Status | Fix |
|---|---|---|
| $\bar S_t$ | Defined in Eq. 1, first line | Fine, but it is used before being named in prose; add "the decayed state" in the lead-in |
| $\delta_t$ | Defined inside Eq. 1 | Fine; name it "the write direction" |
| $\kappa_t$ | Defined *after* Eq. 1: "with $\kappa_t = k_{2,t}\odot k_t$" | Not undefined, but backloaded. Define before the equation or add "(defined below)" |
| $\rho_t$ | Same as $\kappa_t$ | Same |
| `block_v` | **Undefined in Methods.** Appears in the grid expression in 3.1; values (8 for A0, 16 for A1–A3) appear only in §4 | Define in 3.1: "\texttt{block\_v} is the value-dimension tile (8 for A0, 16 for A1--A3; Section~\ref{sec:experiment})" |
| $B$ | **Undefined in Methods** (batch size), used in 3.1 and 3.4 | State $B=1$ with the shapes |
| $V$ | **Undefined.** In the grid it means the value dimension, but §4 uses a 32k vocabulary, so a reader may read $V$ as vocabulary | Rename to $D_v$ or define "$V=D$ is the value dimension" |
| `BLOCK_C` | Value given inline (512), but the grid writes $\lceil C/\texttt{BLOCK\_C}\rceil$ where $C$ is also the convolution history | Use $C_{\mathrm{ch}}$ in the grid |
| $k$ in "low to high $k$" | **Collides with the key $k_t$** from Eq. 1 | "history rows shift from oldest to newest" |
| $q_{2,t}$ | Called "the second keys of the Triadic form" together with $k_{2,t}$ | "$q_{2,t}$ and $k_{2,t}$ for the second query and key" |
| $o_t$ | Appears in Eq. 1 without a prose name | "the output $o_t$" |
| canonical cache | **Defined** at the end of 3.1: "the cache produced by the shared 127-token prefill" | Fine; consider defining it earlier, before 3.2 uses it |

No symbol is truly undefined except `block_v`, $B$, and $V$; the rest are order or collision issues.

---

## Issues

### P0 (story broken)
None. The derivation spine (contract → state → token/writer → convolution → binding → conjunction) is intact and in the right order.

### P1 (should fix)

**P1-1. The symbol contract in 3.1 leaks (`block_v`, $B$, $V$).**
Location: line 90. Replace "In our checkpoints $H=4$, $E=1$, $D=256$, $C_{\mathrm{ch}}=3072$, and $W=4$, so ..." with "In our checkpoints $H=4$, $E=1$, $D=256$, $C_{\mathrm{ch}}=3072$, $W=4$, and the batch size is $B=1$, so ...", and after the grid sentence add "Here $V=D$ is the value dimension and \texttt{block\_v} is the value tile (8 for A0, 16 for A1--A3; Section~\ref{sec:experiment})."

**P1-2. 3.5 has no failure mode and an unspecified mechanism.**
Location: line 102. Add an opening failure sentence and specify the patch, e.g.:

> Capture is legal only if the recorded step neither allocates, synchronizes with the host, nor reads a Python-side value that can change between record and replay. We therefore patch the host-side operations that violate this during capture---[name them: e.g. the token write-back and the argmax read]---record one forward, and remove the patch before timing so the timed path is the unpatched path.

The bracketed content must come from the implementation; the current text does not let a reader fill it. Also split the double reload: "we reload the canonical cache after warmup and again after capture because ..." with a separate reason for each, or drop the second reload.

**P1-3. 3.5's property does not discharge the graph-safe contract.**
Location: line 102. Replace "The property is that capture neither executes nor mutates $S/C$, and replay starts from the canonical state" with "The property is that capture neither executes nor mutates $S/C$, and that replay from the canonical state reproduces the eager path up to reduction order; the numerical checks are in Section~\ref{sec:results}."

**P1-4. Protocol duplication and a confusing synchronization sentence.**
Location: line 93 and line 96. In 3.2 replace "One pool per session is allocated, initialized, used for six warmup and 16 timed steps (A3 records one capture), and released; it costs ..." with "A session allocates one pool, reuses it across all steps, and releases it at the end; it costs 24 MiB for $S$ plus 0.84 MiB for $C$, about 1.5\% of the 1,658 MiB peak (\texttt{max\_memory\_allocated}, excluding reserved and driver memory)." Move the warmup/timed-step counts to §4. Delete line 96's "Each token still has one host synchronization inside the timed region, while the \texttt{.item()} value is read after timing ends." and let §4's protocol paragraph (which already states the timed-region contents) own it; as written, the two sentences describe the same protocol differently.

**P1-5. 3.6's "one-to-one" mapping is inaccurate.**
Location: line 105. 3.2 carries both allocation and lifetime; 3.3 and 3.4 both concern the writer; 3.5 is binding. Replace with: "Each ownership decision is realized by at least one mechanism: allocation and lifetime by the per-layer arena (Section 3.2), the writer by the in-place token, recurrent, and convolution updates (3.3--3.4), and binding by the single capture (3.5)."

**P1-6. The buffer-layout choice has no reason.**
Location: line 93. After "rather than one contiguous block", add the actual reason, e.g. "because $S$ and $C$ have different shapes and are consumed by different kernels; a single block would push offset arithmetic into every kernel and weaken the per-tensor pointer check." If the real reason is different, state that one; the point is that the parenthetical currently asserts a design choice without a failure mode.

**P1-7 (borderline). The in-place convolution is asserted, not justified.**
Location: line 99. Add: "In-place is safe because each program owns a disjoint 512-channel slice and reads its window before writing, so no program reads another's channels." This also makes the grid detail do argumentative work instead of being description.

**P1-8 (borderline). Property-sentence form is inconsistent.**
3.2 uses a noun phrase, 3.3–3.5 use *that*-clauses. Replace 3.2's "The property is address invariance: for every timed step, ..." with "The property is that every cross-step address is invariant: for every timed step, ...".

### P2 (polish)

- **P2-1.** Add a one-sentence lead-in to Section 3: "This section derives the runtime in the order the failure modes appear: state, input token, convolution, capture, then the contract that conjoins them."
- **P2-2.** 3.2 nested parentheses: "(two buffers per layer (48 in total) rather than one contiguous block)" → "(two buffers per layer, 48 in total, rather than one contiguous block)".
- **P2-3.** Split the run-on sentence "We check rather than assume it: after \texttt{load\_cache} the runtime snapshots ... and re-verifies ... and a 200-step stress test ...". The snapshot is described twice (once as construction behavior, once as checking); merge them: "Construction snapshots the identity and \texttt{data\_ptr} of all 48 tensors; \texttt{load\_cache} re-checks them, the end of every arm re-verifies them, and a 200-step stress test samples them at steps 1/2/8/32/200."
- **P2-4.** 3.1 "The step runs embedding, QKV projection, causal short convolution, L2-normalized queries and keys, gate and beta values, the decayed delta update and readout, output gate and normalization, and the MLP" is a 30-word chain. Trim to the stages the runtime touches, or mark them: "The step runs the full block (embedding, QKV projection, convolution, gate/beta, delta update and readout, output gate/normalization, MLP); the runtime touches the convolution, the recurrent update, and the readout."
- **P2-5.** 3.5 repeats "records one forward without executing it" twice (line 102). Keep one.
- **P2-6.** 3.6 "a naive-capture arm would fail rather than run" → "we expect a naive-capture arm to fail rather than run" (it is not measured; §5 says there is no failure control).
- **P2-7.** Table 1: as discussed in §7, the Mechanism and Property columns duplicate the prose; keep Decision/Evidence and repurpose Property as "Failure if absent", or drop the table.
- **P2-8.** 3.2 title "Fixed-address state" is a noun phrase; the style guide prefers a claim. Consider "State that cannot be rebound".
- **P2-9.** "about six dispatcher calls" (3.4) and "on the order of one hundred dispatcher calls per token" (3.4) are consistent (6 × 24 ≈ 144) but the first is per layer and the second per token; say "about six per layer, roughly 144 per token" once, with the existing hedge.
- **P2-10.** $q_{2,t}$ is called a "key" in 3.1 (line 81); it is a query. Fix while defining $\rho_t$.

---

## Final verdict

**REWRITE** (local revision, not a new section).

The story is already the right one: a decode step and its address contract, then state, token, convolution, capture, and the ownership contract, with explicit property sentences in 3.2–3.5. It does not need a new structure. It needs (i) 3.5 rewritten with a failure mode, the actual patch, and a replay-equality property; (ii) 3.1's symbol contract completed and its kernel detail trimmed or moved; (iii) 3.2's protocol and API inventory trimmed while keeping the memory accounting and pointer check; (iv) 3.6's "one-to-one" mapping corrected. After those, the section would pass as a progressive, argument-driven Methods section rather than a component manual.

---

## Re-check after revision (second pass)

**Build:** `main.pdf` is 10 pages, 318,630 bytes, SHA256 `D0C3D8748B66C9662B06ECC7604F2631201F836E23A69E0A4395FA68D72ECBBB` — matches the revised build. Only the six P1 groups were re-checked.

| P1 | Status | Note |
|---|---|---|
| P1-1 symbol contract | **Closed** | 3.1 now defines `B=1`, `V=D`, and `block_v`, deferring the tile values to Section 4. |
| P1-2 3.5 failure mode / mechanism | **Closed at P1 level** | Opening failure mode added, and the patch criterion is now stated ("Where host-side operations cannot be captured"). Residual P2: the patched operations are still unnamed, and "reloaded before and after capture" still gives no separate reason for the after-reload, given that capture does not write $S/C$. |
| P1-3 3.5 property | **Closed** | The property now includes "replay matches the eager path numerically (Section 5)". |
| P1-4 protocol duplication / sync sentence | **Closed** | The warmup/timed-step counts are gone from 3.2; the 3.3 synchronization sentence is now consistent with Section 4's protocol. |
| P1-5 3.6 one-to-one mapping | **Closed in the body** | The mapping is restated correctly (allocation + lifetime → arena/session; writer → in-place kernels; binding → capture). Residual P2: Table 1's caption still says "Each failure mode maps to one ownership decision". |
| P1-6 buffer-layout reason | **Closed** | "so each layer is validated and tracked independently". |

**3.5 structure:** yes — it now has failure (capture as a source of pollution) → mechanism (warmup, patch, capture without execution, reload) → property (capture does not mutate, replay reproduces the eager path numerically).

**New P0/P1:** none. The edits introduced no new story problem. The previously borderline P1-7 (in-place convolution safety) and P1-8 (property-sentence form) remain P2, as before.

**Conclusion: PASS** (all six P1 groups resolved at the P1 level; three P2 residuals remain in 3.5 and Table 1).
