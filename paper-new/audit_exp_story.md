# Section 4 (Experiments) storytelling audit

**Scope**: only `\section{Experiments}` in `D:\experiment-tzh\paper-new\main.tex` (lines 124–167: *Checkpoints and inputs*, *Arms and baselines*, *Why these four arms*, *Metrics*, *Implementation and protocol*, *Statistics and gate*, *Run selection*). Read-only; no other file was modified.

**References**: `research/EXEMPLARS_ACL_FAMILY.md` (ACL-family move map) and `research/ACL_100_WRITING_STYLE.md` §6.4 (Experiment = dataset → baselines → protocol; the dataset paragraph must close by scoping the evaluation as a controlled token sequence, not a language-quality evaluation), with §5 for the causal-chain blueprint.

**Build verified**: `paper-new/main.pdf` is 10 pages, 320,644 bytes, SHA256 `A8D7BADF083851C3C8DDA68BDA0946615FB689380D3781C974C20CCA167FB90C` — all three match the supplied values.

**Summary**: The section has a real argumentative spine: the four-arm ladder, the paired-seed ratio, and the pre-registered gate are presented as a causal design, not as a configuration list. The ladder subsection is the strongest in the paper and is close to the DSD "Setup / Metrics with a reason" move. The weaknesses are narrower: two design constants (50 seeds, 16 steps) have no rationale; the gate sentence reads as if the threshold were derived from the confirmatory A2 interval even though it is pre-registered; *Metrics* and *Statistics and gate* repeat each other's definitions; and the section leaks Results numbers without handing off. No P0. Four P1s. Verdict: **REWRITE** (one targeted revision pass, not a new section).

---

## 1. Does each subsection do one job?

Word counts are approximate (LaTeX commands stripped; table/figure bodies excluded).

| § | Subsection | Words | Declared job | Verdict |
|---|---|---:|---|---|
| 4.1 | Checkpoints and inputs | 152 | what was run | Does it, but also does §4.6's pairing job; the required scope sentence is not last |
| 4.2 | Arms and baselines | 158 | what is compared | Does it; one interpretive sentence duplicates §4.3 |
| 4.3 | Why these four arms | 130 | what each rung rules out | Does it best; but uses the speedup metric and the gate before §4.4/§4.6 define them, and quotes a result |
| 4.4 | Metrics | 122 | what is measured | Partial: defines the estimators that §4.6 defines again; only one sentence says *why* a metric |
| 4.5 | Implementation and protocol | 153 | how | Does it; no rationale for 16 steps; ends with a Results number |
| 4.6 | Statistics and gate | 182 | how the decision is made | Partial: repeats §4.4; the gate rule is incomplete; forward-references Table 3 |
| 4.7 | Run selection | 60 | what was excluded | Does it; "before it" is ambiguous; ends on a citation, not a handoff |

**Diagnosis**: each subsection states its job, but five of seven also do a neighbour's job. The bleed is one-directional and easy to fix:

- **4.1 → 4.6**: "Each seed fixes the token sequence and the initial state, and every arm runs the same seed, so the per-seed ratios remove input variance" (`main.tex:128`) is repeated almost verbatim at `:164` ("Each seed fixes the token sequence and the initial state and is run by every arm, so the per-seed ratio removes input variance"). Keep the pairing argument once, in 4.6; 4.1 only needs "all arms share the sequence".
- **4.2 → 4.3**: "A2$\rightarrow$A3 is a clean graph increment because the recurrent and convolution kernels are identical" (`:152`) is the thesis of 4.3 (`:155`, "A2$\rightarrow$A3 is the clean comparison"). In 4.2 state the fact (same kernels); let 4.3 draw the inference.
- **4.3 → 4.4/4.6/5**: the ladder paragraph uses "1.2$\times$ gate", "A2's upper confidence bound" and "1.056$\times$" before any of them is defined or reported.
- **4.4 ↔ 4.6**: both define the ninth-of-16 upper median, the geometric mean of paired ratios, and the 10,000-resample bootstrap. Roughly a third of the section (304 words across the two subsections) covers the same estimator material twice.
- **4.5 → 5**: "Graph capture costs about 20--25 ms and appears only in the cold-start rows of the request study" (`:161`) is a Results claim (repeated at `:227`).
- **4.6 → 5**: "The ms/token values in Table~\ref{tab:speed} are medians of the 50 seed-level TPOTs..." (`:164`) refers to a table that appears only in Results, whose caption already says the same thing.
- **4.7 → 4.6/5**: the CV (`:167`) is an outcome, repeated at `:179`.

---

## 2. Is the design presented as a deliberate argument or a settings dump?

**Mostly an argument, with two list-like subsections.** The exemplar move ("Setup:", "Metrics:" with a stated reason) is present in prose form:

- 4.3 opens with a claim, not a setting: "The ladder is built so that each rung rules out one explanation of the final number" (`:155`), then gives the counterfactual for each rung ("if the gain were recurrent arithmetic, A1 should capture most of it").
- 4.6 gives reasons for the estimators: "the upper median summarizes a seed without letting one slow step dominate" and the gate "so passing cannot be explained by kernel fusion alone" (`:164`).
- 4.2 and 4.3 disclose the confound instead of hiding it: "A0$\rightarrow$A1 changes both state reads and tile configuration" (`:152`), "we do not read 1.056$\times$ as a pure fusion effect" (`:155`).

What is still a dump:

- **4.4 Metrics** is a definition list with a single rationale sentence at the end ("These metrics separate speed..., causality..., and fidelity... rather than folding them into one score"). It never says why TPOT is the right latency metric, or why a paired ratio rather than a raw mean.
- **4.5 Implementation and protocol** is hardware versions plus protocol constants. One rationale ("`TRITON_DEFAULT_FP_FUSION=0` to avoid implicit fusion changing the comparison"), but no reason for 16 steps, six warmups, or the 127-token prefill.

A concrete fix for 4.4 (LaTeX-ready):

> We report decode time per output token (TPOT), the wall time of one decode step per token, because it is the latency a single batch-1 user observes. Speedup is the paired per-seed ratio A0/Arm, so input difficulty cancels. Correctness is token agreement, a per-layer state digest, the SHA of the first logits, a 32-token FLA-oracle relative-L2 check (FLA is a semantic oracle, not a speed baseline), and, for five seeds, full-tensor relative L2 of logits, $S$, and $C$. Health is pointer stability and finiteness over 200 arm rows per checkpoint (50 seeds $\times$ 4 arms), and memory is \texttt{max\_memory\_allocated}. These separate speed, causality, and fidelity rather than folding them into one score; the estimators are defined under Statistics.

This keeps every metric, adds the reason for the two primary ones, includes the oracle check that Results actually reports, and moves all estimator machinery to 4.6.

---

## 3. Rationale inventory: 50 seeds, upper median, 16 steps, 1.2 gate

| Choice | Rationale in the paper? | Where | What is still missing | Proposed sentence |
|---|---|---|---|---|
| **50 paired seeds** | **No** — only the count | 4.6 (`:164`) | What 50 buys; why pairing | "Each checkpoint uses 50 unique, paired seeds plus five full-state seeds, fixed before measurement: pairing removes input-difficulty variance, and the 95% interval half-width is about 0.03$\times$ on the speedup." |
| **Upper median** | **Partial** — "without letting one slow step dominate" | 4.6 (`:164`) | Why the 9th of 16 rather than the median, mean, or trimmed mean; that it was fixed in advance | "...the ninth of 16 sorted step times is fixed in advance and summarizes a seed without letting one slow step dominate." |
| **16 decode steps** | **No** | 4.5 (`:161`) | Why 16 | "...and 16 greedy decode steps, the pre-registered horizon: sixteen step times give the upper median its sample, and the horizon contains the full-state checkpoints (steps 1/2/4/8/16)." |
| **1.2$\times$ gate** | **Yes, but order-confused** | 4.3 (`:155`), 4.6 (`:164`) | The rule is CI *lower bound* > 1.2 (protocol), not "gate at 1.2"; and a pre-registered threshold cannot be justified by the confirmatory A2 CI unless that bound is from pilot data | "The primary gate was fixed before measurement: it passes when the lower bound of the 95% paired-bootstrap interval exceeds 1.2$\times$. The threshold sits above the fusion-only ceiling---A2's upper bound is 1.141/1.145---so a pass cannot be explained by kernel fusion alone." |

Secondary constants that are also stated without a reason (lower priority): the 127-token prefill (it is the alignment choice, but the reader is not told), the six warmups, and the 10,000 bootstrap resamples.

**The biggest single gap is 16 steps**: it is the horizon on which every TPOT number, the upper median, and the full-state check depend, and the paper currently gives only the number. The 50-seed gap is second; the upper-median rationale exists but does not defend the specific estimator; the gate rationale exists but needs its temporal logic fixed.

---

## 4. Random-token input and the FLA oracle

**Input scoping: content correct, placement wrong.** The sentence is there and is the right one: "all arms share the same sequence, so random tokens isolate the runtime path rather than language quality" (`:128`). But §6.4 asks for that scope as the *last* sentence of the dataset paragraph; the paragraph currently ends on seed bookkeeping ("the seed ranges are in Table~\ref{tab:models}"). The random-token choice could be argued more explicitly: decode control flow and tensor shapes do not depend on token identity, so a uniform random sequence exercises the same runtime path; the paper implies this but does not say it.

Concrete ending for 4.1:

> Confirmatory inputs are 128 tokens sampled uniformly from the vocabulary with a fixed seed per run, split into the 127-token canonical prefill and the first decode input; all arms share the sequence, and seed ranges are in Table~\ref{tab:models}. This is a controlled token sequence, not a natural-language evaluation: random tokens isolate the runtime path, not language quality.

**FLA oracle: role clear, coverage incomplete.** 4.2 says exactly the right thing: "The FLA reference \cite{fla2025} is a semantic oracle, not a speed baseline" (`:152`). Two small gaps: (i) "FLA reference" could be "FLA reference implementation" so a reader knows it is code, not a paper; (ii) the oracle check itself (32 tokens, relative L2 on logits/state/conv, tolerance 1e-2) appears only in Results (`:202`) and is not listed among the correctness metrics in 4.4. Adding it to the Metrics list (as in the rewrite above) closes the loop.

---

## 5. Length relative to Methods and Results

| Section | Words | Share of Methods+Experiments+Results |
|---|---:|---:|
| Methods (§3, six subsections) | 1,385 | 42% |
| **Experiments (§4, seven subsections)** | **957** | **29%** |
| Results and Analysis (§5) | 956 | 29% |

Per subsection: Checkpoints 152, Arms 158, Why four arms 130, Metrics 122, Implementation 153, Statistics 182, Run selection 60.

**Verdict: not too short; at the upper edge, not over it.** Section 4 is exactly as long as Results and 69% of Methods. For a paper whose contribution includes a measurement argument, that is proportionate, and it is far from the "head-heavy" failure mode the ACL-100 analysis warns about. It is, however, above §6.4's 0.8–1 column template for a three-paragraph experiment section, and the excess is concentrated where the overlap is: Metrics + Statistics = 304 words (32% of the section) covering one estimator story. De-duplicating and relocating (P1-4, P2 items) removes roughly 60–90 words without losing any fact; the section lands near 870–900 words, which is still substantial but tighter. No subsection is too short to do its job except Run selection (60 words), which is the one that ends without a handoff.

---

## 6. Subsection order

The order builds progressively and should not be changed:

> what was run (4.1) → what is compared (4.2) → why the comparison is causal (4.3) → what is measured (4.4) → how it was run (4.5) → how the decision is made (4.6) → what was excluded (4.7)

- **Metrics cannot precede Arms**: the speedup is defined as A0/Arm, and A0–A3 do not exist for the reader until 4.2.
- **Metrics before "Why these four arms" would not fix the real problem**: the ladder's forward references are to the *gate* (defined in 4.6) and to a *result* (1.056$\times$), not only to the ratio. Moving Metrics up one slot leaves both unresolved.
- **Recommended fix instead**: in 4.3 write "The pre-registered 1.2$\times$ gate (§4.6) sits above A2's upper confidence bound" and replace "1.056$\times$" with "A1's gain". The ladder keeps its place as the bridge from baselines to measurement.

If the authors strongly prefer one reorder, the least disruptive is to swap 4.3 and 4.4 (Checkpoints → Arms → Metrics → Why four arms → Implementation → Statistics → Run selection). It is defensible but not necessary; the pointer fix is cheaper and preserves the natural "comparison, then its logic" flow.

---

## 7. Does it hand off to Results, or duplicate Results numbers?

**It does not hand off.** The section ends: "Reporting follows paired-comparison practice \cite{Ulm22,Dod19,Deh21,Bid24}" (`:167`) — a methods citation, not a bridge to the findings.

**It duplicates several Results numbers**, none of them headline:

| Number | In §4 | Repeated in |
|---|---|---|
| 1.056$\times$ (A1) | 4.3 (`:155`) | Intro (`:33`), Table 3, Results ¶2 (`:176`) |
| 1.141 / 1.145 (A2 upper CI) | 4.6 (`:164`); implied in 4.3 | Table 3, Results ¶2 |
| 20–25 ms capture cost | 4.5 (`:161`) | Results ¶5 (`:227`), Limitations (`:261`) |
| CV 0.13–0.15% | 4.7 (`:167`) | Results ¶3 (`:179`) |
| 1,658 MiB peak | Table 2 (`:146`) | Table 4 (`:218`), Methods (`:93`) |

The 1.2$\times$ gate itself is fine to mention in §4 (it is a design parameter); the A2 CI is fine to mention once, as the justification of the gate; but the exact A1 number, the capture cost, the CV, and the peak belong to Results. A closing handoff sentence at the end of 4.7:

> With the inputs, arms, estimators, and gate fixed, Section~\ref{sec:results} reports what the confirmatory runs produced.

---

## 8. Tables 1–4

Table numbering in the built paper: 1 = ownership contract (`tab:contract`), 2 = checkpoint/runtime summary (`tab:models`), 3 = decode TPOT by arm (`tab:speed`), 4 = correctness and health (`tab:correct`).

| Table | Referenced? | Where | Is the content explained before the reference? |
|---|---|---|---|
| 1 `tab:contract` | Yes | Methods `:105` | Yes — the four decisions are developed in §3.1–3.5 first |
| 2 `tab:models` | Yes, twice | 4.1 `:128` | Yes — checkpoint and geometry are described first; second reference is redundant |
| 3 `tab:speed` | Yes | 4.6 `:164` | **No** — the table appears in Results; the §4 sentence explains a table the reader has not seen, and its caption already carries the note |
| 4 `tab:correct` | Yes | Results `:202` | Yes — the correctness checks are described in 4.4 and the Results paragraph before the reference |

No table is unreferenced. Table 3 is the only forward reference. Two table-content issues:

- **Table 2 duplicates Table 4 and Methods**: the row "Decode peak allocation & 1,658 MiB & 1,658 MiB" is a measured runtime outcome, not a checkpoint property, and it is already in Table 4 (and in Methods §3.2). Drop it from Table 2, or keep it only in Table 4.
- **Table 2 is referenced twice in one paragraph** (`:128`): "We use two pinned ... checkpoints (Table~\ref{tab:models})" and later "the seed ranges are in Table~\ref{tab:models}". The second reference can be a parenthetical "seed ranges: Table 2" or the two could be merged.

---

## 9. Issues by priority

### P0 (story broken)

**None.** The section's spine (input → arms → ladder logic → metrics → protocol → decision → exclusions) is complete and in a defensible order. Every subsection is recognizably doing its declared job.

### P1 (should fix)

**P1-1. The gate sentence is both incomplete and order-confused.**
Location: 4.6 (`:164`), echoed in 4.3 (`:155`).
Issue: the protocol gate is "CI lower bound > 1.2", but the paper says only "gate ... at 1.2$\times$". Worse, it justifies a threshold "fixed before measurement" with A2's confirmatory upper bound, which reads as post hoc thresholding even if the threshold predates the run.
Replacement:
> The primary gate was fixed before measurement: it passes when the lower bound of the 95% paired-bootstrap interval exceeds 1.2$\times$. The threshold sits above the fusion-only ceiling---A2's upper bound is 1.141/1.145---so a pass cannot be explained by kernel fusion alone. Correctness, full-state, and pointer-stability checks are separate conditions.
Also change 4.3 to "The pre-registered 1.2$\times$ gate (§4.6) sits above A2's upper confidence bound, so a pass cannot be explained by either kernel rung." If the threshold was inherited from an earlier pre-registered phase, say that and present the A2 bound as a consistency check, not a derivation.

**P1-2. No rationale for 16 decode steps.**
Location: 4.5 (`:161`).
Issue: the horizon determines the TPOT sample, the upper median, and the full-state checkpoints; it is asserted.
Replacement:
> ... and 16 greedy decode steps, the pre-registered horizon: sixteen step times give the upper median its sample, and the horizon contains the full-state checkpoints (steps 1/2/4/8/16). The final generated token is not fed back.

**P1-3. No rationale for 50 seeds.**
Location: 4.6 (`:164`).
Issue: the count carries the whole confirmatory claim but the reader is told only that it is 50.
Replacement:
> Each checkpoint uses 50 unique, paired seeds plus five full-state seeds, fixed before measurement: pairing removes input-difficulty variance, and the 95% interval half-width is about 0.03$\times$ on the speedup.

**P1-4. *Metrics* and *Statistics and gate* define the same estimators twice.**
Location: 4.4 (`:158`) and 4.6 (`:164`).
Issue: the ninth-of-16 upper median, the geometric mean of paired ratios, and the 10,000-resample bootstrap are each defined twice. The section's division of labour should be *what is measured and why* (4.4) versus *how the decision is made* (4.6). Currently both do the latter.
Replacement: use the 4.4 rewrite in §2 above; trim 4.6 to the estimator story:
> For each seed and arm, the 16 step wall times are sorted and the ninth value (upper median) is that seed's TPOT; the ninth value keeps one slow step from dominating. The primary statistic is the geometric mean of the 50 paired per-seed ratios A0/Arm with a 10,000-resample paired bootstrap 95% CI. The conventional median of the same ratios is reported as a sensitivity check that the conclusion does not depend on the geometric mean. [then the P1-1 gate sentences]

### P2 (polish)

| ID | Location | Issue | Replacement / action |
|---|---|---|---|
| P2-1 | 4.1 `:128` | Scope sentence is mid-paragraph; §6.4 asks for it last | End 4.1 with: "This is a controlled token sequence, not a natural-language evaluation: random tokens isolate the runtime path, not language quality." Move "128 tokens" explicitly to "127-token prefill + first decode input". |
| P2-2 | 4.6 `:164` | Forward reference to Table 3, which is in Results; caption already says it | Delete the sentence "The ms/token values in Table~\ref{tab:speed} are medians..." from §4; keep it in Results ¶1 if needed. |
| P2-3 | 4.3 `:155` | Quotes a Results number and ignores the tile confound for the headline total | "we do not read A1's gain as a pure fusion effect; A1$\rightarrow$A2 and A2$\rightarrow$A3 are the clean comparisons. The total A3/A0 is a system comparison, and its kernel-to-graph part is A2$\rightarrow$A3." |
| P2-4 | 4.5 `:161` | Ends on a Results number (capture cost) | "Graph capture is excluded from the timed region; its cost and request-level consequences are reported in Section~\ref{sec:results}." |
| P2-5 | 4.7 `:167` | "before it" ambiguous; CV is an outcome; no handoff | "Pilot runs that failed the protocol were discarded before the confirmatory run ... The graph-path across-seed CV is 0.13--0.15%, indicating a stable run. ... With the inputs, arms, estimators, and gate fixed, Section~\ref{sec:results} reports what the confirmatory runs produced." |
| P2-6 | Table 2 `:146` | "Decode peak allocation 1,658 MiB" duplicates Table 4 `:218` and Methods `:93` | Delete the row from Table 2. |
| P2-7 | 4.4 `:158`; Table 4 caption `:207` | "200 arm rows" is per checkpoint but reads as a total | "200 arm rows per checkpoint (50 seeds $\times$ 4 arms)". |
| P2-8 | 4.6 `:164` | Upper-median rationale does not say it was fixed in advance | "the ninth of 16 sorted step times is fixed in advance and summarizes a seed without letting one slow step dominate." |
| P2-9 | 4.2 `:152`; 4.4 `:158` | FLA named but the 32-token oracle check appears only in Results | "The FLA reference implementation \cite{fla2025} is a semantic oracle, not a speed baseline"; add the 32-token oracle check to the 4.4 correctness list. |
| P2-10 | 4.5 `:161` | Six warmups unexplained | "Every arm receives six pre-timed steps (three base plus three capture/eager warmups) to bring the allocator and kernels to steady state before timing." |
| P2-11 | Section title `:124` | The section contains no results, yet is titled "Experiments"; Results is a separate section | `\section{Experimental Setup}`. |
| P2-12 | 4.2 `:152` | "A2$\rightarrow$A3 is a clean graph increment" duplicates 4.3 | Keep the fact ("A3 adds capture/replay to A2 with identical recurrent and convolution kernels"); leave "clean increment" to 4.3. |

---

## 10. Verdict

The section is a genuine experimental argument, not a settings dump, and its ladder subsection is the model the rest should follow. But four P1s remain: the gate rule is stated imprecisely and its justification is ordered backwards, the two constants that define the measurement (50 seeds, 16 steps) have no rationale, and a third of the section covers one estimator story twice. These are fixable with local edits and no new experiments.

REWRITE

---

## Follow-up check (revised Section 4)

Checked only Section 4 against the four P1 items; the rest of the paper was not re-audited. Build verified: `main.pdf` = 10 pages, 323,235 bytes, SHA256 `5F03811522CE09F6269DE3CC745D6EF638CF74E9386A3D8E33C457EC3D0B8AE1` (matches).

| P1 | Status | Note |
|---|---|---|
| P1-1 gate rule | **Closed** | The rule is now exact: the 95% CI lower bound of the paired A3/A0 speedup must exceed 1.2$\times$. Residual P2: the A2 upper bound (1.141/1.145) still reads as the threshold's derivation; label it a consistency check or name the actual derivation. |
| P1-2 16 steps | **Still open** | "The length is fixed across arms and seeds..." explains why the horizon is fixed, not why it is 16; the sentence would hold for 8 or 64. "Rather than part of a generation trajectory" is also inaccurate: the timed steps do generate tokens (a fixed-length greedy trajectory with no EOS stopping). A reason tied to 16 is still needed, e.g. "16 steps give the upper median 16 samples and contain the full-state checkpoints (1/2/4/8/16); longer decodes are untested (Limitations)." |
| P1-3 50 seeds | **Closed** | "Fifty is the pre-registered count; ... CI half-widths of about 1%..." gives provenance and precision; the reported half-widths are ~1.1% and ~1.2%. |
| P1-4 Metrics/Statistics | **Closed** | Metrics now names the metric families and defers estimator definitions to Statistics; no estimator is defined twice. |

**New P0/P1 introduced**: none beyond the unresolved P1-2.

**仍有 P1** (P1-2 only). The other three P1s and the Metrics/Statistics duplication are resolved.

**Follow-up 2**: P1-2 closed; gate P2 closed; no new P0/P1. **PASS**
