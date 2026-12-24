# Introduction truth audit — `paper-new/main.tex`

**Date**: 2026-12-10
**Role**: read-only fact-checker for Section 1 only
**Scope**: `\section{Introduction}` through the line before `\begin{figure*}` (`main.tex` lines 26–37). The figure, Related Work, Methods, Experiments, Results, Conclusion, and Limitations were read only as cross-checks.
**Evidence**: `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`, `submission/artifacts/E34_KESTREL_RUNTIME_EVIDENCE.md`, `EXPERIMENT_LOG.md` (E33), and the body of `paper-new/main.tex`.

## Summary

| Severity | Count | Meaning |
|---|---|---|
| P0 | 0 | no false or contradicted number/attribution found |
| P1 | 2 | the sentence asserts more than the evidence establishes, or conflicts with the paper's own scoping |
| P2 | 5 | precision, hedging, or citation hygiene |

All headline numbers in the Introduction match E32/E34 exactly. The P1 findings are about causal and prior-work claims, not about the values.

---

## 1. The seven requested checks

### 1.1 Dispatcher-call count

> "the reference convolution alone makes about six dispatcher calls per layer, on the order of one hundred per token."

**Matches Methods.** `main.tex:99` says: "The reference convolution path makes about six dispatcher calls per layer per step: window concatenation, elementwise multiply, channel sum, SiLU, slice write-back, and history copy", and "Across 24 layers this removes on the order of one hundred dispatcher calls per token (implementation count, not a profiler measurement)." Six calls × 24 layers = 144, so "on the order of one hundred" is a fair order-of-magnitude statement.

**It is an implementation count, not a profiler measurement.** The Methods says so explicitly; no profiler count exists in the E32/E34 evidence.

**Does the Introduction need the hedge?** Not strictly for truth: "about" and "on the order of" already signal approximation. But the Introduction drops the one qualifier that tells a reader where the number comes from, while the Methods keeps it. Recommended, not required. **P2-1.**

**Fix (optional):** "…makes about six dispatcher calls per layer, on the order of one hundred per token (an implementation count, not a profiler measurement)."

### 1.2 A1/A2 kernel-fusion values

> "On two pinned D=256 checkpoints this reaches only 1.056$\times$/1.059$\times$ (A1) and 1.126$\times$/1.127$\times$ (A2)."

**Exact and correctly attributed.** GDN-340M A1 = 1.056 [1.042, 1.071], A2 = 1.126 [1.111, 1.141] (E32 §4); Kestrel A1 = 1.059 [1.046, 1.072], A2 = 1.127 [1.110, 1.145] (E34 §5). Table `tab:speed` (`main.tex:187–188`) reports the same values, with the first number of each slash pair GDN-340M and the second Kestrel. Both checkpoints are pinned by SHA (`main.tex:141–142`).

**Caveat the Introduction omits.** A0→A1 also changes the tile configuration (`block_v` 8→16 and `num_warps` 4→8; `main.tex:152`), and the Experiments say "we do not read 1.056$\times$ as a pure fusion effect" (`main.tex:155`); the Limitations repeat it (`main.tex:253`). "Kernels alone" is defensible as "kernel-side changes only, no graph", but a reader can take 1.056 as the fusion effect. Also, the slash-pair order is not stated in the sentence. **P2-2.**

**Fix:** "On two pinned D=256 checkpoints this reaches only 1.056$\times$/1.059$\times$ (A1) and 1.126$\times$/1.127$\times$ (A2) over A0 (A0→A1 also changes tiling; see Section~\ref{sec:experiment})."

### 1.3 Totals and graph increment

> "On two checkpoints and 50 paired seeds, A3 reaches 2.621$\times$ and 2.782$\times$ over A0, and the graph step alone contributes 2.328$\times$/2.468$\times$."

**Values exact; bases correct.** 2.621 [2.594, 2.650] is A3/A0 on GDN-340M (E32 §4); 2.782 [2.748, 2.817] is A3/A0 on Kestrel (E34 §5). 2.328 [2.306, 2.351] and 2.468 [2.443, 2.495] are A3/A2 ("graph vs fused_conv_eager", cross-arm rows in both evidence docs), i.e. the graph increment over the fused-conv arm, not over A0. The decomposition is consistent: 1.126 × 2.328 ≈ 2.621 and 1.127 × 2.468 ≈ 2.781.

**Issue: the base of the second pair is not named.** The sentence follows the A3/A0 totals, so "contributes 2.328$\times$" can be read as replay-vs-A0. The same ambiguity was flagged P1-2 in `audit_abs_truth.md` for the Abstract; here the arm definitions appear later in the same section (`main.tex:35`), which lowers the risk. **P2-3.** (Rounded factors do not reproduce 2.782 exactly: 1.127 × 2.468 = 2.7814. The body notes totals come from unrounded factors, `main.tex:170`.)

**Fix:** "…and graph replay on A2 (A3/A2) contributes 2.328$\times$/2.468$\times$ (totals from unrounded factors)."

### 1.4 Correctness

> "Graph and fused-conv agree on 50/50 seeds, and a separate five-seed full-state check is exact."

**Correct.** E32 §4 and E34 §5 report graph vs fused-conv agreement on tokens, the state-digest chain, and first-logit SHA on 50/50 seeds; `tab:correct` (`main.tex:207`) reports 50/50 for both checkpoints. The full-state check is 5/5 per checkpoint (E32 §3, E34 §4/§6); `main.tex:196` records 600 S, 600 C, and 25 logits comparisons SHA-equal with maximum relative L2 0.0. "Exact" is justified for graph vs A2 (numerical exactness, not quality). Minor: the 50/50 and 5/5 counts are per checkpoint, and the sentence does not say so; context makes it clear. **No issue (optional P2 wording).**

### 1.5 Eager decode and stale addresses

> "Eager decode allocates and rebinds $S$, $C$, the token tensor, and logits every step, so a captured graph would replay stale addresses, and fusing a kernel does not change that."

**Presented as a prediction, not a measured failure.** The sentence uses "would replay"; the next sentence says "We do not report a naive-capture arm: the address contract predicts stale state, and the Limitations record the missing failure control." The Limitations confirm: "We do not report a failure control for naive capture, or a timing control between a dictionary state and the fixed-address pool" (`main.tex:255`). This is consistent with the Methods' "a naive-capture arm would fail rather than run" (`main.tex:105`) and with the Conclusion's "in an unmodified eager path" (`main.tex:247`).

**Issue: the blanket present tense.** The Methods hedges ("Eager decode **may** create new state tensors or point S/C at new objects", `main.tex:93`), and in this paper's own eager arms the state pool and token buffer are already fixed: "The fixed-address state pool, static token buffer, and in-place updates are common to all arms" (`main.tex:152`); only eager logits are allocated per step (`main.tex:96`). Read as a description of A0–A2, the sentence is false; read as a description of an unmodified eager loop, it is true but unqualified. **P2-4.**

**Fix:** "An unmodified eager decode loop can allocate or rebind $S$, $C$, the token tensor, and logits each step, so a captured graph would replay stale addresses…"

### 1.6 "Both lines therefore leave the lifetime of S/C to the framework"

> "Both lines therefore leave the lifetime of $S/C$ to the framework, which rewrites $S$ in full and shifts $C$ every token."

**Over-general, and it contradicts the paper's own account of the closest prior work.** Related Work (`main.tex:75`) says: "Execution-State Capsules binds recurrent and convolution state into static buffers with captured plans; … its target is snapshot/restore and first-token latency \cite{Su26d}." A system that binds S/C into static buffers does not leave their lifetime to the framework. The Abstract already has the defensible, narrower form: "neither side treats the per-token lifetime of the recurrent state in steady-state decoding as the object to fix." The Introduction states the broader claim flatly, without the "to our knowledge" hedge used in Related Work. **P1-1.**

The second clause ("which rewrites S in full and shifts C every token") describes value updates, not lifetime, so it does not support the first clause either.

**Fix:** "Neither line treats the per-token lifetime of $S/C$ in steady-state decoding as the object to fix; the closest stateful system binds $S/C$ for snapshot/restore and first-token latency \cite{Su26d}."

### 1.7 Citations

Every `\cite` key in the Introduction resolves in `paper-new/references.bib` (checked all 16 unique keys): `Vas17, Sun23, Gu23, Yan24b, Yan24e, Dao22, Dao23, Sha24, Hon23, Pop24, Bec25, Til19, Kwo23, Ye25b, Gho25, Che18e`. The attributions match their use elsewhere: the kernel cluster matches Related Work's "Kernel efficiency" sentence (`main.tex:71`), and PagedAttention/FlashInfer/PyGraph match the serving/graph sentence (`main.tex:73`).

**Two citation-hygiene problems in one sentence:**

> "Graph and serving systems attack the other half: CUDA Graphs remove launch overhead, PagedAttention and FlashInfer manage KV state and plan calls, and PyGraph extends graph coverage \cite{Kwo23,Ye25b,Gho25,Che18e}."

1. **CUDA Graphs is a named system with no citation.** No bibliography entry exists for CUDA Graphs; the only graph-related entries are PyGraph (`Gho25`), Grape (`Zhe23d`), and Execution-State Capsules (`Su26d`).
2. **`Che18e` has no antecedent.** It is TVM, used elsewhere for "TVM/TASO rewrite static dataflow" (`main.tex:73`). Nothing in the Introduction sentence names TVM, so the key is dangling; if it is meant to support CUDA Graphs, that is not its use elsewhere in the paper.

**P2-5.**

**Fix:** "…CUDA Graphs remove launch overhead \cite{nvidia-cuda-graphs}, PagedAttention and FlashInfer manage KV state and plan calls \cite{Kwo23,Ye25b}, and PyGraph extends graph coverage \cite{Gho25}" (add a CUDA Graphs entry), or drop `Che18e` from the Introduction cluster and mention TVM/TASO explicitly if the static-dataflow point is wanted.

---

## 2. Additional Introduction claims checked

**P1-2. "Latency is dominated by … binding" and "the remaining cost is … in the per-token lifecycle" assert an unmeasured cause.**

> "Latency is therefore dominated by launching the chain and by binding the state tensors it reads and writes, not by floating-point arithmetic."

> "The plateau is the turn of the paper: the remaining cost is not in the arithmetic we removed but in the per-token lifecycle of the state."

The launch half is supported: kernel fusion plateaus at 1.13× while graph replay on A2 adds 2.328×/2.468×. The binding/lifecycle half is not separately measured. All arms, including A0, use the same fixed-address pool (`main.tex:152`); the paper explicitly has no ownership ablation (`main.tex:105`) and no timing control between dictionary state and the arena (`main.tex:255`); Results say "State ownership is the premise for replay, but A0 already uses the same pool, so this ablation does not separately estimate its additive contribution" (`main.tex:170`), and the Conclusion repeats it (`main.tex:247`). The measured increment is graph replay (launch removal), not the ownership/lifecycle cost.

**Fix:** "Latency is dominated by the launch chain, not by floating-point arithmetic; binding $S/C$ is what keeps that chain from being collapsed into a graph." And: "the remaining cost is not in the arithmetic we removed but in the launch chain that state ownership makes replayable."

**Other claims that check out:**

| Claim | Evidence | Status |
|---|---|---|
| "24-layer Gated DeltaNet" | Both checkpoints: 24 layers (E32 scope, E34 §2; `tab:models`) | match |
| "every generated token updates … S and … C in every layer, on top of embedding, projection, convolution, gating, the delta update, and the MLP" | Methods `main.tex:90` lists the same step components | match |
| "two pinned D=256 checkpoints" | `tab:models` SHAs `57845cde…`/`9a4ef958…`; D=256 in E32/E34 scope | match |
| "50 paired seeds" | 50 unique seeds per checkpoint, paired per seed (E32 §4, E34 §5; `main.tex:161`) | match |
| "A0 … A1 … A2 … A3" definitions | Experiments `main.tex:152` | match |
| "Graph and fused-conv agree on 50/50 seeds" | E32 §4, E34 §5, `tab:correct` | match |
| "a separate five-seed full-state check is exact" | E32 §3, E34 §4/§6, `main.tex:196` | match |

---

## 3. Red-line checklist

- **No priority claim**: the Introduction says "Our contributions are…", not "first". Related Work explicitly disclaims being first to place recurrent state in a CUDA Graph (`main.tex:75`). OK.
- **No "all linear attention" claim**: scope is "two pinned D=256 checkpoints". OK.
- **No cross-architecture generality**: Kestrel is described elsewhere as a fine-tune of the same base; the Introduction does not claim independence. OK.
- **No quality claim**: the Introduction reports runtime only. OK.
- **No composed number**: 2.621 and 2.782 are separately reported per checkpoint; 2.328/2.468 are the A3/A2 factors. The Introduction does not multiply across experiments. OK.

## 4. Issue list

| ID | Sev | Location | One-line |
|---|---|---|---|
| P1-1 | P1 | line 31 | "Both lines … leave the lifetime of S/C to the framework" contradicts the paper's Capsules description; narrow to steady-state decoding. |
| P1-2 | P1 | lines 29, 33 | Binding/lifecycle is asserted as the measured location of the remaining cost; only launch removal is measured. |
| P2-1 | P2 | line 29 | Dispatcher count lacks the Methods' "implementation count, not a profiler measurement". |
| P2-2 | P2 | line 33 | A1 value presented without the A0→A1 tiling caveat or the A0 base. |
| P2-3 | P2 | line 37 | Graph increment 2.328/2.468 does not name its A3/A2 base. |
| P2-4 | P2 | line 33 | "Eager decode … every step" is stronger than Methods' "may" and is false of the paper's own eager arms. |
| P2-5 | P2 | line 31 | CUDA Graphs uncited; `Che18e` (TVM) dangling. |

## 5. Verdict

REWRITE

## 6. Re-check after rewrite (2026-12-10)

Build checked: `paper-new/main.pdf` is 9 pages (9 `/Type /Page` objects), 313,050 bytes, SHA256 `D54B97CAF565F9EB1FDFE149E5B0A28554B56ECDDB52ECFA56FC081AC9B7BC40` — matches the stated build.

- **P1-1: resolved.** The claim is now scoped to steady-state decoding and the snapshot/restore class is acknowledged. Optional polish: cite `\cite{Su26d}` on that clause, and the semicolon clause carries two propositions — splitting it into its own sentence would read better.
- **P1-2: resolved.** “exposed to launch and binding overhead” no longer asserts that binding dominates latency, and “Our hypothesis is that the remaining cost lies in the per-token lifecycle” explicitly labels the attribution. The A0→A1 tiling caveat is now stated.
- **P2-1: resolved** by “(an implementation count, not a profiler measurement)”.
- **P2-2: resolved** by “A0→A1 also changes tiling; A2→A3 does not.” Optional: the clause is an aside between the stale-address prediction and the naive-capture sentence; it does not break the argument, but tying it to the A1 number or to the A2→A3 increment would flow better.
- **P2-3: resolved** by “the graph step alone (A3 over A2)”.
- **P2-4: resolved** by “In an unmodified eager path …”.
- **P2-5: resolved.** No dangling key; each citation cluster now has an antecedent. Optional: “static-graph compilers” is plural but cites only TVM (`Che18e`); add `Jia19b` or use the singular.
- **New P0/P1: none.** No new P2 beyond the optional polish above.

PASS (optional P2 polish only).

## 7. Re-check after second rewrite (2026-12-10)

Build checked: `paper-new/main.pdf` is 9 pages, 313,891 bytes, SHA256 `3A54885964DF74D13FC079A15FE53A34D74D48EF43134478B8F503468EA1BB18` — matches the stated build.

- **Numbers: no regression.** 1.056/1.059 (A1), 1.126/1.127 (A2), 2.621/2.782 (A3/A0), 2.328/2.468 (A3/A2, now explicitly “(A3 over A2)”), 50/50 (graph vs fused-conv), and 5/5 (five-seed full-state) are unchanged and attributed to the same arms/checkpoints as E32/E34 and `tab:speed`/`tab:correct`.
- **Causal claims: no regression.** The earlier fixes survive: “exposed to launch and binding overhead” (not “dominated by”), “Our hypothesis is…”, and “In an unmodified eager path…”. The Introduction no longer mentions a naive-capture arm; the stale-address sentence stays counterfactual (“would replay”).
- **Citations: no regression.** All 17 unique keys in the Introduction resolve in `references.bib`: `Vas17, Sun23, Gu23, Yan24b, Yan24e, Dao22, Dao23, Sha24, Hon23, Pop24, Bec25, Gho25, Kwo23, Ye25b, Che18e, Jia19b, Su26d`. Clusters match their use elsewhere (`main.tex:71`, `main.tex:73`); `Su26d` is correctly used for snapshot/restore, and `Jia19b` now pairs with `Che18e` for “static-graph compilers”.
- **naive-capture location.** It is not only in Limitations: Methods `main.tex:105` still says “a naive-capture arm would fail rather than run, so it would not yield a timing ratio.” The two are consistent (prediction vs no failure control) and neither conflicts with the Introduction, but the “only Limitations” description is not exact.
- **Optional P2 polish (not regressions).** The tiling parenthetical sits after the A2 number although the caveat is A0→A1; attaching it to A1 (or saying “both A1 and A2 include the A0→A1 tiling change”) would be precise. “through a full transformer block” could be misread as self-attention for a Gated DeltaNet layer (“full decoder block” is safer). “a five-seed full-state check” lost “separate”, which helped scope it against A2.
- **New P0/P1: none.**

PASS (optional P2 polish only).
