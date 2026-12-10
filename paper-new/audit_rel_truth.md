# Related Work truth audit — `paper-new/main.tex`

**Date**: 2026-12-10
**Role**: read-only fact-checker for Section 2 only
**Scope**: `\section{Related Work}` (lines 66–75) through the line before `\section{Methods}` (line 77). Methods, Experiments, Results, Conclusion, and Limitations were read only as cross-checks.
**Build checked**: `paper-new/main.pdf` is 9 pages (9 `/Type /Page` objects), 312,627 bytes, SHA256 `096918F7AD8FB3D6A212F12A6305E2B2F717EB445816A88BEB7DE288479BC8FA` — matches the stated build.
**Evidence**: `paper-new/references.bib`; `paper-new/main.tex`; `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`; `submission/artifacts/E34_KESTREL_RUNTIME_EVIDENCE.md`; for Su26d only, the repo's prior abstract-level summaries (`acl-zh/audit_related.md`, `acl-zh/audit_v4_related.md`), `PHASE_II_EXECUTION_CONTINGENCY_PLAN.md`, and `paper-new/WRITING_REPORT.md`; `research/EXEMPLARS_ACL_FAMILY.md` for context only.

## Summary

| Severity | Count | Meaning |
|---|---|---|
| P0 | 0 | no false or contradicted number/attribution found |
| P1 | 2 | the sentence asserts more than the evidence establishes, or conflicts with the paper's own scoping |
| P2 | 4 | precision, hedging, or citation hygiene |

The only number in the section (1.13×) is supported. The P1 findings concern two absolute ownership claims, not values.

---

## 1. The seven requested checks

### 1.1 Architecture citations

> "Recurrent linear attention replaces the growing attention map with a fixed-size state \cite{Sun23,Gu23,Sch21,Yan23b}, and DeltaNet, Gated DeltaNet, and Kimi Linear refine how that state is updated \cite{Yan24b,Yan24e,Zha25f}."

| Key | `references.bib` title | Work described | Match |
|---|---|---|---|
| `Sun23` | Retentive Network: A Successor to Transformer… | fixed-size recurrent state | yes (RetNet retention state) |
| `Gu23` | Mamba: Linear-Time Sequence Modeling with Selective State Spaces | fixed-size recurrent state | yes (SSM state; see precision note) |
| `Sch21` | Linear Transformers Are Secretly Fast Weight Programmers | fixed-size recurrent state | yes (fast-weight matrix) |
| `Yan23b` | Gated Linear Attention Transformers with Hardware-Efficient Training | fixed-size recurrent state | yes (GLA state) |
| `Yan24b` | Parallelizing Linear Transformers with the Delta Rule over Sequence Length | DeltaNet update | yes (parallel DeltaNet) |
| `Yan24e` | Gated Delta Networks: Improving Mamba2 with Delta Rule | Gated DeltaNet update | yes |
| `Zha25f` | Kimi Linear: An Expressive, Efficient Attention Architecture | Kimi Linear update | yes (KDA) |

**No misattribution.** All seven keys correspond to the works described. Two precision notes, neither an error: `Gu23` is a state-space model rather than "attention", and the delta rule itself originates in `Sch21`, so `Yan24b` is cited appropriately as the parallel DeltaNet form, not as the rule's origin. Optional P2 polish only.

### 1.2 "no model specifies the per-token ownership of its own state"

> "Despite this architectural progress, no model specifies the per-token ownership of its own state." (line 69)

**P1-1. Absolute, and in tension with the paper's own acknowledgment of Execution-State Capsules.**

- The paper's own next section paragraph (line 75) says: "Execution-State Capsules binds recurrent and convolution state into static buffers with captured plans" and cites `Su26d`. Binding S/C into static buffers with captured plans *is* an ownership decision (allocation and binding).
- The Abstract already hedges and scopes the same claim: "To our knowledge, neither side treats the per-token lifetime of the recurrent state in steady-state decoding as the object to fix." The Introduction (line 31) also scopes it: "…in steady-state decoding to the framework…; snapshot/restore systems excepted \cite{Su26d}." The Related Work sentence is the only unhedged absolute.
- Strictly, `Su26d` is a serving system, not a "model", so "no model" is not literally falsified. But the sentence's rhetorical function is "no work specifies ownership", and a reviewer who knows Capsules will read it as contradicted. The adjacent line 73 claim ("no serving system models the lifetime of $S/C$ as an ownership decision") has the same tension, though it keeps "to our knowledge".

**Minimal hedge (fix):**

> "Despite this architectural progress, to our knowledge no model specifies the per-token ownership of its own state."

If the intended scope is all systems rather than models, it must name the exception:

> "…to our knowledge no model specifies the per-token ownership of its own state; the closest system binds it for snapshot/restore \cite{Su26d}."

### 1.3 Kernel attributions

> "Kernel work attacks the inside of a step: FlashAttention and FlashDecoding++ reduce memory traffic, FlashRNN specializes recurrent kernels, and Triton supplies the implementation path \cite{Dao22,Dao23,Sha24,Hon23,Pop24,Bec25,Til19}."

| Key | `references.bib` title | Named method | Match |
|---|---|---|---|
| `Dao22` | FlashAttention | FlashAttention | yes (v1) |
| `Dao23` | FlashAttention-2 | FlashAttention | yes (v2, same family) |
| `Sha24` | FlashAttention-3 | FlashAttention | yes (v3, same family) |
| `Hon23` | FlashDecoding++ | FlashDecoding++ | yes |
| `Pop24` | FlashRNN | FlashRNN | yes |
| `Bec25` | Tiled Flash Linear Attention: More Efficient Linear RNN and xLSTM Kernels | *(none named)* | **no — this is TFLA, not FlashRNN** |
| `Til19` | Triton | Triton | yes |

**P2-1.** `Bec25` is a recurrent/linear-RNN kernel paper, so it is not out of place in substance, but it is attached to the named method "FlashRNN", whose paper is only `Pop24`. A reader following the citation for FlashRNN finds TFLA.

**Fix:** "FlashRNN and TFLA specialize recurrent kernels \cite{Pop24,Bec25}" (or move `Bec25` out of the FlashRNN clause).

### 1.4 Serving citations

> "Serving systems optimize requests, KV caches, scheduling, and placement \cite{Kwo23,Yu22,Agr23,Zho24b,Pat23,Zhe23b}; FlashInfer plans attention calls \cite{Ye25b}, PyGraph extends graph coverage \cite{Gho25}, and TVM/TASO rewrite static dataflow \cite{Che18e,Jia19b}."

| Key | `references.bib` title | Role in the sentence | Match |
|---|---|---|---|
| `Kwo23` | PagedAttention / vLLM | KV caches | yes |
| `Yu22` | Orca (distributed serving) | requests | yes (continuous batching) |
| `Agr23` | SARATHI (chunked prefills) | scheduling | yes |
| `Zho24b` | DistServe (prefill/decode disaggregation) | placement | yes |
| `Pat23` | Splitwise (phase splitting) | placement | yes |
| `Zhe23b` | SGLang (structured programs) | scheduling | yes (frontend / RadixAttention) |
| `Ye25b` | FlashInfer | attention calls | yes (plan/run) |
| `Gho25` | PyGraph | graph coverage | yes |
| `Che18e` | TVM | static dataflow | yes |
| `Jia19b` | TASO | static dataflow | yes |

**No mismatch.** Each key corresponds to the work described; the only looseness is that `Zhe23b` is a structured-programming frontend rather than a scheduler per se, and `Zho24b`/`Pat23` are disaggregation/phase-splitting (placement-adjacent). Both are defensible under the sentence's broad nouns.

### 1.5 Capsules paragraph

> "Execution-State Capsules binds recurrent and convolution state into static buffers with captured plans, and its KV-only ablation shows that binding KV alone is insufficient; but it targets snapshot/restore and first-token latency \cite{Su26d}."

Checked against the project's abstract-level record of Su26d (`acl-zh/audit_related.md:42`, `acl-zh/audit_v4_related.md:45`: named KV/recurrent/convolution/MTP buffers, contiguous static buffers + captured graph plans, KV-only ablation diverges, metrics are restore latency and TTFT) and `PHASE_II_EXECUTION_CONTINGENCY_PLAN.md:109` ("evaluation focuses on snapshot/restore and TTFT, not SM86 decode TPOT"):

| Claim | Supported? |
|---|---|
| "binds recurrent and convolution state into static buffers with captured plans" | yes |
| "KV-only ablation shows that binding KV alone is insufficient" | yes (KV-only ablation diverges, i.e. the recurrent state is load-bearing) |
| "targets snapshot/restore and first-token latency" | yes (checkpoint/restore; restore latency and TTFT are its metrics) |

**No invented details found.** One precision note, not a defect: "targets" summarizes evaluation focus; "is evaluated on snapshot/restore and first-token latency" is more exact. The project's own `WRITING_REPORT.md:65` still lists a full-text Su26d check as a pre-submission to-do, so these remain abstract-level facts.

### 1.6 "none isolates the per-token ownership cost or measures it against the kernel-fusion plateau"

> "Despite this proximity, to our knowledge none isolates the per-token ownership cost or measures it against the kernel-fusion plateau." (line 75)

**P1-2. The sentence implies an ownership isolation the paper explicitly does not perform.**

- Methods (line 105): "we do not report an ownership ablation: A0 already uses the same pool, and a naive-capture arm would fail rather than run, so it would not yield a timing ratio."
- Results (line 170): "State ownership is the premise for replay, but A0 already uses the same pool, so this ablation does not separately estimate its additive contribution."
- Conclusion (line 247) repeats this; Limitations (line 255) says the ownership claims "come from the capture constraints and the address contract, not from two controlled comparisons."

The measured increment is graph replay on A2 (2.328×/2.468×), not ownership. The sentence's "to our knowledge" hedges the prior-work claim, but "none isolates … or measures it" positions ownership isolation as the differentiator, which the paper then disclaims. It is also ambiguous whether "it" refers to the ownership cost or to replay.

**Fix (minimal):**

> "Despite this proximity, to our knowledge none treats the per-token ownership of dense recurrent state as the object to fix."

**Fix (if the measurement clause is wanted):**

> "…none separates per-token ownership from kernel and graph effects, or measures replay against the kernel-fusion plateau."

The second version matches what the paper actually measures (A3/A2 against the A2 plateau) without implying an ownership ablation.

### 1.7 Numbers

The only number in the section is "1.13$\times$" (line 71): "fusing the recurrent update and the short convolution still leaves the speedup at 1.13$\times$." A2/A0 is 1.126 [1.111, 1.141] on GDN-340M and 1.127 [1.110, 1.145] on Kestrel (E32 §4, E34 §5; `tab:speed`), so 1.13× is correctly rounded. "one captured step" is also supported (A3 records one capture; Methods line 102). **No unsupported number.**

---

## 2. Additional checks

**Citation resolution.** All 37 unique `\cite` keys in the document resolve in `references.bib`; the 30 keys used in Related Work all exist. `main.log` has no undefined-citation or multiply-defined warnings.

**DeltaLog / ReplaySSM.**
> "DeltaLog and ReplaySSM change how state is materialized \cite{Lin26d,Lio26}."

`Lin26d` = "DeltaLog: Deferred Materialization of Recurrent States…" and `Lio26` = "ReplaySSM: Cache SSM Inputs, Not State" — both fit "change how state is materialized" (ReplaySSM caches inputs instead of state, which is a change in what is materialized). No issue.

**MPK / Ada-MK / FlashFormer.**
> "…while MPK, Ada-MK, and FlashFormer target multi-GPU task graphs or Transformer launch overhead \cite{Che25d,Don26b,Nru25}."

**P2-2.** The disjunction is vague, and "multi-GPU" is not in the bibliography titles: `Che25d` is "MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs", `Don26b` is "Ada-MK: Adaptive MegaKernel Optimization via Automated DAG-Based Search for LLM Inference", and `Nru25` is "FlashFormer: Whole-Model Kernels for Efficient Low-Batch Inference". The repo's earlier related-work audit (`acl-zh/audit_v4_related.md`) describes MPK as multi-GPU/SM-level, but the bib title does not establish it. **Fix:** "…while MPK and Ada-MK target mega-kernel/launch overhead and FlashFormer targets whole-model Transformer kernels" (keep "multi-GPU" only if re-verified).

**Duplicate bibliography entries with conflicting metadata.**
`references.bib` contains multiple entries for the same works: `Lio26` and `replayssm2026` (both arXiv 2610.13778) disagree on authorship ("Liou, Ze-Wei and others" vs "Dao, Tri and others"); `Lin26d` and `deltalog2026` (both 2608.15533) also differ in author form; `Dao22`/`dao2022flashattention`, `Sun23`/`sun2023retnet`, `Gu23`/`gu2023mamba`, `Yan24e`/`yang2025gated`, and `Zha25f`/`kimi2024linear` duplicate other entries. The keys cited in this section are internally consistent with their titles, but the conflicting ReplaySSM authorship is a real metadata error somewhere in the file. **P2-3.** Reconcile the duplicates against the arXiv pages before submission.

**Line 73, "no serving system models the lifetime of S/C as an ownership decision."**
Same Capsules tension as P1-1, but this one keeps "to our knowledge" and is scoped to serving systems. If P1-1 is fixed by naming the exception, consider making this consistent too. **P2-4 (optional).**

---

## 3. Red-line checklist

- **No priority claim**: "we do not claim to be the first to place recurrent state in a CUDA Graph" (line 75). OK.
- **No "all linear attention" claim**: the section names specific works; no general claim about the class. OK.
- **No quality claim**: runtime only. OK.
- **No composed number**: 1.13× is the A2/A0 plateau, not a product across experiments. OK.

## 4. Issue list

| ID | Sev | Location | One-line |
|---|---|---|---|
| P1-1 | P1 | line 69 | "no model specifies the per-token ownership" is absolute and conflicts with the paper's own Capsules acknowledgment; add "to our knowledge". |
| P1-2 | P1 | line 75 | "none isolates the per-token ownership cost" implies an ownership ablation the paper explicitly does not perform. |
| P2-1 | P2 | line 71 | `Bec25` (TFLA) is attached to the named method FlashRNN (`Pop24`). |
| P2-2 | P2 | line 75 | MPK/Ada-MK/FlashFormer disjunction is vague; "multi-GPU" is not in the bib titles. |
| P2-3 | P2 | references.bib | Duplicate entries for the same works; ReplaySSM authorship conflicts between `Lio26` and `replayssm2026`. |
| P2-4 | P2 | line 73 | "no serving system models the lifetime…" repeats the Capsules tension (hedged). |

## 5. Verdict

REWRITE

## 6. Re-check after revision (2026-12-10)

Build checked: `paper-new/main.pdf` is 9 pages, 312,944 bytes, SHA256 `0DB27AEE869E12C732D179D55D48CDBC4E33AF99BD38CF490742CE3F8318F42E` — matches the stated build.

- **P1-1: resolved.** "What is missing is the per-token ownership decision for steady-state decoding: who owns $S/C$ and when the binding changes." (line 69). The absolute "no model" claim is gone; the sentence is scoped to steady-state decoding and no longer conflicts with the Capsules acknowledgment (snapshot/restore, first-token latency).
- **P1-2: resolved.** "To our knowledge, none of these systems measures graph replay against the kernel-fusion plateau; we do not claim to be the first to place recurrent state in a CUDA Graph." (line 75). It no longer implies an ownership isolation; the measurement it names (graph replay vs. the A2 plateau) is what the paper reports (A3/A2 = 2.328×/2.468×).
- **P2-1: resolved.** FlashRNN now cites only `Pop24`; `Bec25` is out of the clause. Optional polish: the cluster after "Triton supplies the implementation path" still carries the FlashAttention/FlashDecoding++ keys (`Dao22,Dao23,Sha24,Hon23,Til19`), so splitting the cluster would make the attribution positional rather than implicit.
- **P2-2: resolved.** "MPK and Ada-MK compile or search whole-model megakernels and FlashFormer targets low-batch Transformer inference" matches the bib titles; the unsupported "multi-GPU" wording is gone.
- **P2-3: resolved.** `replayssm2026` is deleted from `references.bib` and is cited nowhere; `Lio26` is retained and appears in `main.bbl`. `Bec25` is still cited in the Introduction (line 31), so its entry legitimately remains and appears in `main.bbl` (`Beck et al., 2025`); no undefined reference or orphan entry was produced. All 37 unique cite keys resolve; `main.log` has no undefined-citation or multiply-defined warnings.
- **P2-4: acceptable.** "No serving system we know of models the lifetime of $S/C$ as an ownership decision" keeps the hedge.

No P0 or P1 remains. PASS.
