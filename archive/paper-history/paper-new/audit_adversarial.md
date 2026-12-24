# Adversarial Review: StateArena

**Paper:** *StateArena: State Ownership for Graph-Replayable Recurrent Decoding*
**Stance:** Skeptical ACL reviewer. I am looking for the strongest substantive reasons to reject, not for wording nits.

**Bottom line.** The measurement hygiene is unusually good, and the paper is honest about most of its limits. But the central causal claim in the title and abstract — that *state ownership* is what produces the gain — is not identified by any reported experiment. The only clean increment measures CUDA Graph replay on top of an eager path that already has the ownership machinery. As an ACL paper, the evaluated scope (340M parameters, one 4GB laptop GPU, batch 1, 16 random-token decode steps, no quality or end-to-end evaluation) is also thin. I would recommend rejection in the current framing; a rescoped version ("CUDA Graph replay for fixed-shape GDN decoding, with an ownership-based runtime") could be a solid efficiency paper.

---

## What survives (for fairness)

- **A2→A3 is a clean increment.** Same kernels, same pool, same token buffer; only capture/replay is added (§4.2, §5.2).
- **Statistics are disciplined.** 50 paired seeds, pre-registered gate, paired bootstrap CIs, a conventional-median sensitivity, separate reporting per checkpoint, and no pooling (§4.6, §5.1).
- **Exactness is checked in the right direction.** Graph vs A2 is SHA-equal on 600 $S$, 600 $C$, and 25 logits tensors (§5.3), which is stronger than token agreement alone.
- **Limitations are honest.** The paper says it has no failure control for naive capture, no ownership ablation, no quality evaluation, and no cross-architecture evidence. That honesty is a strength, but it does not remove the gaps.

---

## 1. Significance

### S1. The only request-level view shows the gain is diluted to ~1.0×.

**Location.** §5.6: *"With n=1/cell and no confidence interval, 1.007× cannot be distinguished from 1.0, so this is not a significant system gain."* Limitations: *"the stepwise FP32 prefill still occupies 91–99% of request latency at N=16 for the eager (A2) request."*

**Why a reviewer would raise it.** The paper's headline is a 2.6–2.8× decode speedup, but its own system-level measurement reports 1.007–1.386× request speedup, and it labels the low end indistinguishable from 1.0. For an ACL efficiency paper, the relevant question is whether a real request gets faster. At L=1024/N=16 it does not. A reviewer will quote this back at the authors: the practical significance of the decode optimization is not established. The paper's answer (prefill is unoptimized) is fair but is also an admission that the system is not yet useful end to end.

**What a reviewer would demand.** End-to-end request latency or throughput on a realistic workload, with prefill included (or explicitly optimized), not a decode-only microbenchmark.

**Severity:** Major (bordering fatal for a practical-impact claim).
**Fix:** Text can scope the claim (it mostly does), but the significance claim needs new evidence: an end-to-end request or serving evaluation. Label as future work.

### S2. 340M parameters, one consumer laptop GPU, batch 1.

**Location.** §4.5: *"All measurements run on one NVIDIA RTX 3050 Ti Laptop GPU with 4GB of memory (SM86)."* Abstract: two D=256 checkpoints.

**Why a reviewer would raise it.** At this scale the recurrent state is 1 MiB per layer and the step is launch-dominated; that is exactly the regime where graph replay looks best. At larger $D$, more layers, or batch > 1, GPU work grows and the relative launch overhead may shrink. The paper does not test whether the 2.3–2.5× graph increment survives scaling. A 340M model is also far from the models ACL readers care about, and the 4GB laptop GPU is not motivated as a deployment target (no energy, no on-device framing).

**What a reviewer would demand.** At least one larger model (1B+ if feasible), a server-class GPU, and batch > 1 / throughput, or a clear argument and measurement showing the result is not a small-model artifact.

**Severity:** Major.
**Fix:** Needs new evidence. Text can only narrow the claim.

### S3. Sixteen decode steps only.

**Location.** §4.5: *"16 greedy decode steps; the final generated token is not fed back ... longer decodes are untested."* Limitations: *"longer decode TPOT is untested."*

**Why a reviewer would raise it.** The capture cost is 20–25 ms, and the amortization argument is *derived*, not measured (§5.5). A 16-step window is short enough that per-step variance and the fixed capture cost matter, and it says little about steady-state behavior over hundreds of tokens. The graph is also replayed only 16 times, so the "session-long" lifetime claim is exercised briefly.

**Severity:** Minor to major.
**Fix:** Text can state the limit (it does); a longer-decode measurement is future work.

### S4. Venue fit: there is no NLP outcome.

**Location.** Abstract: *"Results are decode-only; no quality claim."* Limitations: *"We did not evaluate generation quality."*

**Why a reviewer would raise it.** This is a systems paper evaluated with random tokens, no task, no dataset, and no quality metric. ACL accepts efficiency work, but normally with evidence that an NLP workload benefits and that quality is preserved. The paper has neither an NLP workload nor a quality measurement. A reviewer may say it belongs at a systems venue (MLSys, ASPLOS) rather than ACL.

**Severity:** Major.
**Fix:** Needs new evidence (a real-task evaluation) or a much more explicit "systems contribution for NLP inference" positioning. Text alone is not fully sufficient.

---

## 2. Novelty

### N1. "State ownership" is the standard precondition for CUDA Graph capture, restated.

**Location.** §3.1: *"We say a decode step is graph-safe when three conditions hold: cross-step tensors ... keep their addresses ...; the capture region contains no host synchronization or new state allocation; and replay matches the eager path numerically."* §3.6: *"By construction, none of the four decisions is sufficient alone."*

**Why a reviewer would raise it.** These are the documented requirements for `torch.cuda.graph` / `make_graphed_callables`: static input and output addresses, no allocations or synchronizations inside capture, and side-effect-free replay. The four "decisions" (allocation, lifetime, writer, binding) are a taxonomy of those requirements, not a new mechanism. The paper itself says *"we do not claim to be the first to place recurrent state in a CUDA Graph"* (§2.4). A reviewer will ask what a practitioner learns that they do not already know from the CUDA Graph documentation and standard static-buffer practice. The honest answer, from the evidence, is: a careful engineering recipe plus measurements on one model family.

**Severity:** Major.
**Fix:** Text can sharpen the delta, but the conceptual novelty would need new evidence or a genuinely new mechanism (e.g., automatic state discovery, dynamic-shape ownership, paged state) to become a research contribution.

### N2. Execution-State Capsules already treats state binding as the object.

**Location.** §2.4: *"Execution-State Capsules binds recurrent and convolution state into static buffers with captured plans ... but it targets snapshot/restore and first-token latency."* Abstract: *"To our knowledge, neither side treats the per-token lifetime of the recurrent state in steady-state decoding as the object to fix."*

**Why a reviewer would raise it.** The paper's own description of ESC says it does bind recurrent and convolution state with captured plans. The claimed distinction is the target workload (steady-state decode TPOT vs snapshot/restore and first-token latency), not the mechanism. That is a legitimate scope difference, but it is incremental. The abstract's "neither side" is in direct tension with §2.4 and will be read as an overclaim. A reviewer who knows ESC will ask for a sharper technical delta: what does StateArena do that ESC cannot, beyond not doing checkpoint/restore?

**Severity:** Major.
**Fix:** Text only can fix the overclaim; a real novelty claim needs new evidence (a capability ESC lacks, demonstrated).

### N3. PyGraph and standard graph tooling are discussed but never tested.

**Location.** §1: *"graph runtimes remove launch overhead [Gho25]"*; §2.3: *"PyGraph extends graph coverage."*

**Why a reviewer would raise it.** PyGraph is precisely about making PyTorch models graph-capturable. The paper does not attempt capture with PyGraph, with `torch.cuda.make_graphed_callables`, or with `torch.compile(mode="reduce-overhead")`. If a standard tool captures this decode step and gets a similar 2.3×, the contribution collapses to "we wrote the static-buffer plumbing by hand." If it fails, the paper has a much stronger story. The paper does not know which. That is a major gap for a novelty claim about graph replay.

**Severity:** Major.
**Fix:** Needs new evidence (a comparison or a documented failure of standard tooling). Text can only speculate.

### N4. The "conjunction" claim is untested.

**Location.** §3.6: *"The contract is therefore a conjunction"*; *"we do not report an ownership ablation."*

**Why a reviewer would raise it.** A conjunction claim requires varying the conjuncts. None is varied: A0 already has the pool, the static token buffer, and in-place updates. The paper argues by construction. A reviewer will say the central design claim is asserted, not demonstrated.

**Severity:** Major.
**Fix:** Needs new evidence; text can demote it to a design rationale.

---

## 3. Evidence

### E1. A0 is not a matched baseline: the tile configuration changes with the kernel.

**Location.** §4.2: *"A0 uses block\_v=8, num\_warps=4; A1--A3 use block\_v=16, num\_warps=8. Each path uses a fixed tile configuration, so A0→A1 changes both state reads and tile configuration."* Limitations repeats it.

**Why a reviewer would raise it.** The paper's "kernel-only plateau" is measured across a confounded change. The repository contains fused tile sweeps (bv4/8/16 × w4/8) but no two-pass sweep, and the paper reports neither. If a two-pass kernel at bv16/w8 is materially faster, the plateau is lower and the story is strengthened; if the fused config is over-tuned, the plateau is higher. Either way, "fusion alone gives only 1.06–1.13×" is not established as a fusion effect. The authors are aware and say so, but awareness is not a control.

**Severity:** Major.
**Fix:** Needs new evidence (a matched-tile A0). Label as future work.

### E2. A0 differs algorithmically (two-pass vs one-pass), not just "unfused."

**Location.** §3.1: *"The two-pass baseline evaluates Eq. 1 in two launches that each read $S$"*; fused: *"the program loads its $S$ tile once."*

**Why a reviewer would raise it.** A0→A1 changes memory traffic (two reads + one write vs one read + one write), tiling, and fusion. It is not a kernel-fusion ablation. A one-pass eager kernel at the same tile would isolate fusion. The paper's conclusion may survive, but the experiment does not isolate the factor it names.

**Severity:** Major.
**Fix:** Needs new evidence; text can rename the arm (it calls it "two-pass") and soften the attribution.

### E3. There is no naive-capture failure control, and failure is not obvious.

**Location.** §3.6: *"a naive-capture arm would fail rather than run, so it would not yield a timing ratio."* Limitations: *"We do not report a failure control for naive capture."*

**Why a reviewer would raise it.** The premise that capture without ownership fails is the paper's causal story, and it is untested. A failure control does not need a timing ratio: it can show an exception, a stale-state mismatch, or wrong tokens. Worse, the premise is not self-evident. PyTorch's graph capture serves allocations from a private pool, and capturing a full decode loop with static input/output buffers is standard practice. A naive capture that keeps the state *inside* the graph can be self-consistent; the failure the paper describes requires a particular eager/graph mix or external rebinding. Without a demonstration, a reviewer can reasonably believe the premise is assumed rather than true.

**Severity:** Major.
**Fix:** Needs new evidence (a failure demonstration). Text can only scope.

### E4. The baseline already contains the treatment, so ownership is never estimated.

**Location.** §5.2: *"State ownership is the premise for replay, but A0 already uses the same pool, so this ablation does not separately estimate its additive contribution."* §4.2: *"The fixed-address state pool, static token buffer, and in-place updates are common to all arms."*

**Why a reviewer would raise it.** This is the classic "treatment in the control" problem. If A0 has the arena, the static token buffer, and in-place updates, then the only varied factors are kernels and graph replay. The reported 2.62×/2.78× is the replay increment (times the kernel increment), not an ownership increment. The paper's title and abstract are about ownership. A reviewer will say the experiment measures what CUDA Graph replay does, not what StateArena does. The one sentence in §5.2 concedes this, but the framing does not.

**Severity:** Fatal to the stated contribution as framed (not fatal to a rescoped paper).
**Fix:** Needs new evidence, or a rescope of the title/abstract/claims. Text alone can make the paper honest but not make ownership a measured contribution.

### E5. No standard graph-capture baseline.

**Location.** §4.2: *"'Eager' means no CUDA Graph, not pure PyTorch."*

**Why a reviewer would raise it.** A practitioner would try `torch.compile(mode="reduce-overhead")` or `make_graphed_callables` before building a custom arena. The paper compares to hand-written eager Triton. Without the standard capture path, the speedup over what practitioners already have is unknown. This is the same gap as N3, seen from the measurement side.

**Severity:** Major.
**Fix:** Needs new evidence.

### E6. Statistics are a strength, with caveats.

**Location.** §4.6: *"50 is the pre-registered count ... upper median ... 10,000-resample paired bootstrap."*

**Why a reviewer would raise it.** The paired design, pre-registration, CI reporting, and per-checkpoint separation are good. Caveats: the inputs are random tokens, so the interval covers only that distribution; the upper median is non-standard (the conventional-median sensitivity mitigates); and the 1.2× gate is so far below the observed effect that it is not informative. None of these is disqualifying.

**Severity:** Minor (a strength).
**Fix:** Text only.

### E7. The timing boundary excludes part of the token loop.

**Location.** §3.3: *"the timed region around it still includes one per token [host synchronization], and the .item() value is read after timing ends."*

**Why a reviewer would raise it.** The host-side argmax→token value transfer is outside the timed region; the next iteration's `fill_` is inside. Absolute TPOT is therefore a lower bound on the full loop, though all arms share the boundary, so ratios are probably unaffected. A reviewer might ask for the full loop for the absolute claim.

**Severity:** Minor.
**Fix:** Text only (state the boundary precisely); a full-loop measurement is future work.

### E8. Reproducibility statement is missing.

**Location.** §4.1/Table 1: SHA prefixes (*"full 64-digit values are in the artifact manifest"*). No code or artifact availability statement anywhere in the paper.

**Why a reviewer would raise it.** The checkpoints are identified only by truncated hashes, and no code, data, or artifact is described as released. The paper's central claims depend on custom kernels and a runtime. An ACL reviewer will ask for code/artifact availability, or at least a statement of what will be released. The full hashes in a manifest help only if the manifest is part of the submission.

**Severity:** Major for reproducibility.
**Fix:** Text only (add an availability statement and include the manifest), assuming the artifact exists.

---

## 4. Generality

### G1. One architecture family, one head dimension.

**Location.** §5.4: *"The two weights share a family and architecture, so this is weight-level reproduction, not architecture-level generalization."* Abstract: *"Batch-1 decoding of recurrent linear-attention models with short convolutions..."*

**Why a reviewer would raise it.** The method's premise (fixed state shape across tokens) holds for many linear-attention models (Mamba, GLA, RetNet, RWKV), but only GDN at $D=256$ is tested. The abstract's general opening and the title's general phrasing outrun the evidence. A reviewer will ask for at least one non-GDN model, or a GDN-specific title/abstract.

**Severity:** Major.
**Fix:** Text can scope; a real generality claim needs new evidence.

### G2. The two checkpoints are a base model and its fine-tune.

**Location.** Table 1: *"Kestrel ... fine-tune of the same base."* §5.4: *"two checkpoints (a base and its fine-tune)."*

**Why a reviewer would raise it.** A base and its fine-tune share the vast majority of weights and the architecture. This is not replication across models; it is one model with two heads/embedding configurations. The paper is honest ("weight-level reproduction"), but "two same-family checkpoints" in the abstract reads stronger than the evidence. A reviewer will discount the second checkpoint almost entirely.

**Severity:** Major.
**Fix:** Text can fix the framing; a second independently trained model is new evidence.

### G3. The "not cross-architecture" disclaimer is necessary but not sufficient.

**Location.** §5.4: *"it is not evidence of cross-architecture generality."*

**Why a reviewer would raise it.** A disclaimer limits a claim; it does not make the general title/abstract true. If the paper is about recurrent decoding generally, it needs one more architecture. If it is about GDN, the title and abstract should say GDN.

**Severity:** Minor to major.
**Fix:** Text only.

---

## 5. Correctness

### C1. Graph-vs-A2 exactness is strong but narrow.

**Location.** §5.3: *"Graph and fused-conv agree on 50/50 seeds ... full-state 5/5 ... rel-L2 0."*

**Why a reviewer would raise it.** SHA equality across 600 $S$, 600 $C$, and 25 logits tensors is a strong check that replay does not change computation. But it is the easy direction: replay runs the same kernels on the same addresses. It says nothing about whether A2 is a correct decoder. The paper should be credited for a replay-safety check, not a model-correctness result.

**Severity:** Minor (strength with a scope caveat).
**Fix:** Text only.

### C2. The FLA oracle check is short and loosely toleranced.

**Location.** §5.3: *"Against the FLA oracle on the 32-token check ... tolerance is 1e-2."*

**Why a reviewer would raise it.** 32 tokens is short; the tolerance (1e-2) is four orders of magnitude looser than the observed error (~1e-6); and it is one oracle with one sequence length. A reviewer will ask for a longer sequence, per-step error growth, and a justification of the tolerance. The observed errors are good, but the check is not strong evidence of long-horizon semantic equivalence.

**Severity:** Minor to major.
**Fix:** Needs new evidence (a longer oracle check). Label as future work.

### C3. The 50-seed state digest is weak.

**Location.** §5.3: *"The 50-seed chain is 17 digests of eight per-layer scalars, a weaker check than this full-tensor one."*

**Why a reviewer would raise it.** Eight scalars per layer can collide and hide localized errors. The 5-seed full-tensor check mitigates, but only for five seeds and five steps.

**Severity:** Minor.
**Fix:** Text only (already acknowledged).

### C4. No quality evaluation.

**Location.** Abstract: *"no quality claim."* Limitations: *"We did not evaluate generation quality."*

**Why a reviewer would raise it.** For an ACL paper about language-model decoding, "no quality claim" is a large hole. Graph replay is exact vs A2, so quality relative to A2 is preserved; but A2's fused kernels are only oracle-checked on 32 tokens, and nobody has looked at a generated sample on real text. A reviewer may accept the scoping for a runtime paper, but will note that the paper has no NLP outcome.

**Severity:** Major for ACL; minor for the narrow replay claim.
**Fix:** Needs new evidence (a quality evaluation). Label as future work.

---

## 6. Story and claims

### Q1. "Rules out the arithmetic."

**Location.** §1: *"The plateau is the turn of the paper: it rules out the arithmetic we removed as the main explanation."* Abstract: *"fusion alone gives only 1.06--1.13×, so the wall is not kernel arithmetic."*

**Why a reviewer would raise it.** A1/A2 show that *these* fused kernels, against *this* two-pass, differently tiled baseline, do not give much. They do not rule out kernel arithmetic in general: a better tile, a one-pass eager kernel, a megakernel, or a different convolution could still move the needle. "Rules out" and "the wall is not kernel arithmetic" are too strong.

**Severity:** Major.
**Fix:** Text only.

### Q2. "Neither side treats lifetime."

**Location.** Abstract: *"To our knowledge, neither side treats the per-token lifetime of the recurrent state in steady-state decoding as the object to fix."* Contrast §2.4: ESC *"binds recurrent and convolution state into static buffers with captured plans."*

**Why a reviewer would raise it.** The paper's own related-work paragraph says ESC does bind recurrent and convolution state. The distinction is the workload target, not whether lifetime is treated. A reviewer who knows ESC will call this an overclaim and may distrust the novelty section.

**Severity:** Major.
**Fix:** Text only.

### Q3. "Cannot be explained by a faster kernel alone."

**Location.** §5.2: *"Therefore 2.62--2.78× cannot be explained by a faster kernel alone."*

**Why a reviewer would raise it.** This is close to tautological: graph replay is not a kernel. It also does not establish ownership as the explanation; it only excludes a kernel-only explanation. The valid conclusion is narrower: the graph increment, not kernel fusion, is where the gain is.

**Severity:** Minor to major.
**Fix:** Text only.

### Q4. Attribution in the main result.

**Location.** §5.1: *"StateArena cuts decode TPOT by 2.6--2.8× on both checkpoints."*

**Why a reviewer would raise it.** A0 already uses StateArena's state pool, token buffer, and in-place updates. The measured delta is replay plus kernels. The sentence attributes the whole to StateArena. If StateArena is defined as the full runtime including replay, it is technically true; but then ownership is a prerequisite, not the cause. The paper needs to define the object precisely or stop attributing the number to ownership.

**Severity:** Major.
**Fix:** Text only.

### Q5. General opening of the abstract.

**Location.** Abstract: *"Batch-1 decoding of recurrent linear-attention models with short convolutions updates a fixed-shape state $S$ and a history $C$ every token..."*

**Why a reviewer would raise it.** It is a general statement about a class of models, followed by evidence from one family at one dimension. The later scoping helps, but the first sentence sets an expectation the paper does not meet.

**Severity:** Minor.
**Fix:** Text only.

### Q6. The unexplained residual is asserted to be "consistent with both."

**Location.** §5.2: *"the residual 9.93/9.94 ms/token is consistent with both."*

**Why a reviewer would raise it.** "Consistent with both" is not an analysis. It concedes that the residual graph time is not decomposed. A reviewer may accept it as a limitation, but it weakens the "why is the increment bounded" discussion.

**Severity:** Minor.
**Fix:** Text only (or future work with a profiler decomposition).

---

## Summary table

| ID | Issue | Severity | Fix |
|---|---|---|---|
| S1 | Request-level gain diluted to ~1.0× | Major | New evidence (end-to-end); text scope |
| S2 | 340M, one 4GB GPU, batch 1 | Major | New evidence |
| S3 | 16 decode tokens | Minor | Text + future work |
| S4 | No NLP task or quality metric | Major | New evidence |
| N1 | Ownership = standard capture preconditions | Major | Text / new mechanism |
| N2 | ESC overlap | Major | Text + new evidence |
| N3 | No PyGraph / standard-tool comparison | Major | New evidence |
| N4 | Conjunction untested | Major | New evidence |
| E1 | A0 tile confound | Major | New evidence (matched tile) |
| E2 | A0 two-pass vs one-pass | Major | New evidence |
| E3 | No naive-capture failure control | Major | New evidence |
| E4 | No ownership ablation; A0 already owns state | **Fatal as framed** | New evidence or rescope |
| E5 | No standard graph-capture baseline | Major | New evidence |
| E6 | Statistics | Minor (strength) | Text |
| E7 | Timing boundary excludes `.item()` | Minor | Text |
| E8 | No reproducibility/availability statement | Major | Text (if artifact exists) |
| G1 | One architecture family, one $D$ | Major | Text scope / new evidence |
| G2 | Checkpoints are base + fine-tune | Major | Text / new evidence |
| G3 | Disclaimer vs general framing | Minor | Text |
| C1 | Graph-vs-A2 exactness strong but narrow | Minor | Text |
| C2 | FLA oracle: 32 tokens, 1e-2 tolerance | Minor–major | New evidence |
| C3 | 50-seed digest is weak | Minor | Text |
| C4 | No quality evaluation | Major | New evidence |
| Q1 | "Rules out the arithmetic" | Major | Text |
| Q2 | "Neither side treats lifetime" | Major | Text |
| Q3 | "Cannot be explained by a faster kernel" | Minor | Text |
| Q4 | "StateArena cuts TPOT 2.6–2.8×" attribution | Major | Text |
| Q5 | General abstract opening | Minor | Text |
| Q6 | "Consistent with both" | Minor | Text |

---

## The single most important thing before submission

**Make the ownership claim identifiable, or stop making it.** The paper currently measures CUDA Graph replay against an eager baseline that already contains the entire ownership treatment, so the 2.3–2.5× graph increment cannot be attributed to "state ownership." The strongest pre-submission move is to close that gap with the one control that would settle it: a standard capture of the unowned eager path, showing that it fails (or is materially slower or incorrect), together with a matched-tile A0 so the kernel plateau is not confounded (future work if no new runs are possible before the deadline). If that run cannot be done, the minimum viable submission is to retitle and rewrite the abstract and §5.1 around the measured claim — *CUDA Graph replay on a state-owned GDN decode path gives 2.33–2.47× over eager, 2.62–2.78× in total* — and to present state ownership explicitly as a design argument, not a measured contribution. As written, the paper's own §5.2 sentence ("A0 already uses the same pool") is the sentence a reviewer will use to reject it.
