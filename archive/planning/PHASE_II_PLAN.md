# SEAL Phase II: Graph-Safe and Launch-Efficient Recurrent Decode

> **Status**: approved for planning; no GPU run authorized until P2 sign-off.
> **Owner approval**: project owner approved moving forward on the bottleneck diagnosis (Phase I).
> **Context**: Phase I answers Q1 (three-layer dilution + two-level bottleneck) and Q2 (host launch/dispatch ≥45–52% + weight-streaming 75–78% of GPU execution). The 1.809× operator became a 1.03× model result; the 1.2× system gate was declared `GATE_12X_NOT_SUPPORTED`. External reviewer feedback and project-owner approval authorize Phase II.

---

## 1. Core Question

**Can we turn the bottleneck diagnosis into real decode acceleration?**

Phase I showed *what* bottlenecks decode and *why* the recurrent operator cannot reach the system gate on its own. The two-level bottleneck — host launch/dispatch (≥45–52% of decode wall) and BF16 weight streaming (75–78% of in-situ GPU execution) — bounds any recurrent-kernel-only improvement below ~1.06×. Phase II asks whether execution-runtime redesign, without changing the model, the recurrence, or the kernel math, can remove a substantial fraction of the host-side dispatch overhead and thereby produce a pre-registered, auditable, model-level TPOT reduction.

The diagnostic constraint is strict: Phase II does **not** revisit operator fusion (Phase I's 1.809× fused kernel) and does **not** alter the recurrent math. It targets the execution layer between the bridge and the GPU: tensor lifetime, launch scheduling, and graph replay legality.

---

## 2. Research Hypothesis (Pre-registered)

**Primary hypothesis.** The dominant limitation is not the recurrent operator but the execution runtime that repeatedly submits and schedules many small operations per decode step. By redesigning recurrent-state lifetime (fixed-address arena, in-place updates, graph-safe bridge) and enabling CUDA Graph replay, we hypothesize that a substantial fraction of host launch/dispatch overhead can be removed, yielding a measurable TPOT reduction at the model level on consumer GPUs (SM86, ≤4 GB).

**Mechanistic chain.**
1. Current bridge: state tensor is rebinding each step → pointer instability → CUDA Graph replay illegal.
2. Rebounding forces per-step Python-side allocation + eager kernel launch for recurrent state → adds to host launch/dispatch pool measured at ≥45–52% of TPOT.
3. Fixed-address arena + in-place update + stable I/O buffers → graph capture legal → replay eliminates per-step CPU scheduling for the recurrent path.
4. If step count is large (L128/L512), cumulative dispatch savings become detectable at TPOT level.

**Null hypothesis.** No system-level gain ≥1.2× can be achieved through runtime redesign (state lifetime + graph capture) on the target hardware class, and any observed difference ≤1.1× reflects measurement noise, sample contamination, or mode-dependent artifacts rather than a reproducible runtime improvement.

**Pre-registration scope.** Hypotheses, thresholds, stop conditions, and artifact fingerprints are frozen in this document before any Phase II GPU run. No threshold, denominator, or comparison arm may be altered after the first GPU measurement. Any revision requires a new authorization packet with explicit justification and five-role review.

---

## 3. Three Candidate Directions (Priority Order)

### Direction A (Primary): Graph-Safe Static-State Decode Runtime

**Problem.** The current bridge rebinds state tensors each decode step, making CUDA Graph replay illegal. Every step requires fresh Python-side allocation and kernel launch of the recurrent state, contributing to host launch/dispatch cost measured at ≥45–52% of TPOT in Phase I.

**Approach.**
- **Fixed-address state arena:** allocate recurrent-state tensors once at model initialization; reuse identical addresses across all decode steps. Arena is subdivided per layer to avoid cross-layer aliasing.
- **In-place state updates:** modify the bridge so that the recurrent kernel writes into the pre-allocated arena rather than producing a new tensor each step. Adapter outputs and prefill caches follow the same pattern.
- **Stable input/output buffers:** pin adapter inputs, prefill caches, and logit-output staging buffers so that all graph-captured pointers remain valid across replay. Buffers are allocated once and reused; no Python-side resize or reallocation during generation.
- **Graph capture lifecycle:** capture a single decode step as a CUDA Graph from start to end of the recurrent kernel; replay for the full generation; validate state continuity and logit correctness across ≥200 replay steps.
- **Fallback:** if graph capture fails due to an unresolvable dynamic operation (e.g., adaptive computation, variable branching), the bridge must fall back to eager mode transparently; Phase II does not claim graph speedup unless graph replay is the measured arm.

**Target.** Reduce CPU host dispatch cost without changing model semantics, operator math, or kernel implementations.

**Success criterion.** Pre-registered TPOT gain threshold (see §5). Measured with independent paired blocks; direct exit-code capture; five-role audit. The threshold is set after P2 feasibility is confirmed and before the first P3 measurement.

**Stop condition.** If graph capture remains infeasible after state redesign (e.g., due to unresolvable dynamic control flow, variable-shape intermediates, or adapter-layer constraints that cannot be statically resolved), halt Direction A and escalate to Direction B; do not weaken the graph-validity criterion post-hoc.

**Quality guardrail.** Logit correctness vs eager baseline: max rel-L2 ≤1e-3 across prefill + 200 decode steps; greedy token match 1/1 on a held-out prompt set. State tensors must remain finite and shape-equal at every step.

### Direction B (Secondary): Small-Kernel Chain Fusion

**Problem.** Phase I measured ~1,347 kernels/step; three small-kernel chains alone account for 936/step (conv 336, out-norm 336, gate 264, median 8.7–11.7 µs). Each kernel launch incurs CPU-side dispatch cost on consumer GPUs, contributing to the launch-bound regime.

**Approach.** Fuse adjacent operations *within* each chain, not across stages or as a mega-kernel spanning heterogeneous compute. Target the smallest, most repetitive chains first (e.g., elementwise post-processing around conv and gate projections). Do not fuse large GEMV/GEMM operations that require independent execution or that benefit from separate occupancy and scheduling.

**Target.** Reduce kernel launch count and intermediate tensor materialization without increasing register pressure or occupancy loss in the dominant weight-streaming stages (MLP, QKV, lm_head).

**Constraint.** Fused operations must reproduce reference logits to kernel-accuracy tolerance (rel-L2 ≤1e-3). Fusion scope is limited to operations within a single chain; cross-stage fusion requires a new authorization packet. The fused chain must be benchmarked in isolation (microbench) and in-model (paired TPOT) to separate launch savings from any execution-time regression.

**Stop condition.** If register-pressure or occupancy measurements show degradation in the MLP/GEMV stages, or if logit drift exceeds the guardrail, halt fusion and revert. Direction B does not proceed if P3 already meets the pre-registered threshold without fusion.

### Direction C (Tertiary): Weight-Streaming / GEMV Execution Redesign

**Problem.** GEMV/GEMM-dominated GPU execution path (MLP 42.5–45.2%, QKV 14.7–15.9%, lm_head/output families 16.5–17.8%) consumes 75–78% of in-situ GPU execution time. Improving the recurrent kernel or the launch path does not address this slice.

**Prerequisite.** Complete quality evaluation on 1.3B GPU first (T8 / G1B). Direction C is blocked until quality floor is ruled out or the 1.3B checkpoint is confirmed non-floor with a valid cross-mode comparison. Phase II does not begin Direction C until the 1.3B quality eval returns `NON_FLOOR` with a valid cross-mode comparison.

**Approach.** Weight-only quantization, pre-packing, and batch-1 specialized GEMV kernels targeting the dominant families. Evaluate only after A and B are exhausted or infeasible. Quantization is applied to weight tensors only; recurrent state and adapter weights remain in BF16/FP32 unless a separate quality gate approves mixed precision.

**Stop condition.** If quality cannot be maintained (NLL floor gate, logit drift >1e-3, or greedy mismatch), abort Direction C. Direction C is not a fallback for failed A/B; it is a separate track with its own quality prerequisites.

---

## 4. Execution Roadmap

### P0 — Evidence and Artifact Freeze

| Task | Owner | Outcome | GPU |
|------|-------|---------|-----|
| Complete E6–E23 claim-evidence table | CA | `RESEARCH_STATUS.md` updated | No |
| Backfill E15 run_id fix, E21 NLL artifact, cross-model summary | EA | Artifacts hash-verified | No |
| Generate complete hash manifest | EA | `MANIFEST.json` frozen | No |
| Decide storage for large artifacts (GitHub Release vs external archive) | RM | Decision logged | No |
| Freeze Phase I numeric values; no overwrite of historical records | DA | Sign-off | No |
| Verify all Phase I audit reports are archived and immutable | DA | `audit/` checksum validated | No |

**Deliverable.** `ARTIFACT_PACKAGE.md` Phase I appendix finalized. No GPU required.

**Authorization.** Phase I closure sign-off from DA. No new GPU authorization needed.

---

### P1 — Static-State Runtime Design

| Task | Owner | Outcome | GPU |
|------|-------|---------|-----|
| Design fixed-address state arena (allocation pattern, lifetime, cleanup) | CA | Design doc + memory diagram | No |
| Memory ownership and lifecycle diagram | CA | `docs/state_arena_lifecycle.md` | No |
| Static audit: pointer stability, no Python-side rebinding, no graph invalidation | CA | Audit checklist + sign-off | No |
| CPU logic tests: bridge behavior without GPU runtime | CA | `tests/test_static_state_arena.py` | No |
| Pre-register P2 success and abort criteria | CA+EA+DA | Updated §5 gate table | No |
| Document fallback path for dynamic operations that break graph capture | CA | Fallback spec in design doc | No |

**Deliverable.** Design reviewed and signed off by CA and EA before any GPU authorization. Design must include: arena layout per layer, pointer-stability proof, list of operations that break graph legality, and fallback strategy.

**Authorization.** CA design review → EA sign-off → DA approval. No GPU.

---

### P2 — Graph Capture Feasibility

| Task | Owner | Outcome | GPU |
|------|-------|---------|-----|
| Minimal GPU smoke test (n=2 short sequences, L64) | EA | Exit code, logit deltas, state shape | Yes |
| Verify graph capture/replay succeeds | EA | `P2_CAPTURE_FEASIBLE` or `P2_CAPTURE_INFEASIBLE` | Yes |
| State continuity across ≥200 replay steps | EA | State hash chain + finiteness check | Yes |
| Logit correctness vs eager baseline | EA | rel-L2 max, greedy match 1/1 | Yes |
| Profiler-assisted launch-count measurement (smoke only, not CI) | EA | Descriptive kernels/step vs Phase I baseline | Yes |
| Authorization | RM+PS | New approval packet before run | — |

**Stop condition.** If capture is infeasible after P1 redesign, record `P2_CAPTURE_INFEASIBLE` with evidence (error logs, pointer trace, failing operation list), halt Direction A, and escalate to Direction B with a new authorization. Do not retry with weakened criteria.

**Authorization.** New approval packet required. CA/EA/DA/RM/PS all sign before run.

---

### P3 — Launch-Overhead Intervention

| Task | Owner | Outcome | GPU |
|------|-------|---------|-----|
| Compare eager vs graph replay under identical conditions | EA | Paired TPOT, CPU wall, GPU execution | Yes |
| Measure CPU wall, GPU execution, TPOT separately per arm | EA | Stage-level breakdown (same protocol as E14) | Yes |
| Independent paired blocks (cannot reuse T4 samples or P3 samples) | EA | n=50 per config, AB/BA, direct exit capture | Yes |
| Pre-registered success threshold and abort conditions | CA+DA | Fixed in authorization packet before run | No |
| Five-role audit and sign-off | All | Audit reports in `audit/` | No |
| Profile-assisted launch-count census (descriptive only, not CI) | EA | kernels/step, median duration, top-20 list | Yes |

**Deliverable.** Formal paired-statistics report with pre-registered verdict: `GATE_12X_SUPPORTED`, `GATE_12X_NOT_SUPPORTED`, or `INCONCLUSIVE`.

**Statistical protocol.** Paired `log(speedup)` analysis, geometric mean speedup, bootstrap 95% CI (10,000 resamples). Trimmed analysis (0.5 < speedup < 2.0) reported as secondary disclosure. Outlier analysis: blocks with speedup outside [0.5, 2.0] are flagged but not discarded; sensitivity analysis reports verdict with and without outliers.

**Stop condition.** If P3 meets the pre-registered threshold, P4 is optional and requires independent justification. If P3 does not meet the threshold but the small-kernel bottleneck remains obvious (≥500 kernels/step, median <15 µs), P4 proceeds with new authorization.

**Authorization.** New approval packet required. CA/EA/DA/RM/PS all sign.

---

### P4 — Small-Kernel Fusion (Conditional on P3)

| Task | Owner | Outcome | GPU |
|------|-------|---------|-----|
| Choose ONE chain for minimal fusion (conv or gate, whichever has highest launch-to-exec ratio) | CA | Fusion plan, scope boundary | No |
| Implement fusion within selected chain only | EA | Patched bridge + fused kernels | Yes |
| Logit guardrail: rel-L2 ≤1e-3 vs unfused eager | EA | Guardrail PASS or FAIL | Yes |
| Measure occupancy and register pressure in dominant GEMV stages | EA | No regression criterion | Yes |
| Independent microbench of fused chain | EA | Isolated exec time vs unfused chain | Yes |
| Independent new approval required | RM+PS | New authorization before run | — |

**Stop condition.** If P3 meets the pre-registered threshold, P4 is optional and requires independent justification. If P3 does not meet the threshold but the small-kernel bottleneck remains obvious, P4 proceeds with new authorization. Fusion that causes register-pressure increase or occupancy loss in MLP/GEMV stages is halted immediately.

**Authorization.** New approval packet required. Cannot reuse P3 authorization.

---

### P5 — Independent System Validation

| Task | Owner | Outcome | GPU |
|------|-------|---------|-----|
| Paired blocks: original two-pass, original fused, new runtime | EA | Three-arm comparison, n≥50 | Yes |
| Independent sample (cannot reuse T4 samples or P3 samples) | EA | New token sequences, new seeds | Yes |
| Re-evaluate system gate with new runtime | EA+DA | Pre-registered verdict | Yes |
| Quality floor re-check on new runtime | EA | Logit correctness, state continuity | Yes |
| Census comparison: kernels/step, median duration, top-20 families | EA | Launch reduction quantified | Yes |
| Five-role audit and sign-off | All | Audit reports + closure memo | No |

**Deliverable.** `PHASE_II_CLOSURE.md` with final verdict, numeric values, and audit chain.

**Statistical protocol.** Same as P3: paired `log(speedup)` analysis, geometric mean, bootstrap 95% CI. Three-arm comparison uses paired blocks across all three arms; primary comparison is new runtime vs original fused. Secondary comparisons (new runtime vs original two-pass, original fused vs original two_pass) are reported but not used for the primary gate verdict.

**Authorization.** New approval packet required. CA/EA/DA/RM/PS all sign.

---

## 5. Pre-registered Gates and Stop Conditions

| Stage | Gate | Pass Criterion | Abort Criterion |
|-------|------|----------------|-----------------|
| P0 | Artifact freeze | All backfills complete, hash manifest generated, Phase I immutable | Missing artifact or hash mismatch |
| P1 | Design review | CA + EA sign-off; no red-line violation; pointer stability proven | Red-line violation, pointer instability detected, fallback undefined |
| P2 | Graph feasibility | Exit 0, logit rel-L2 ≤1e-3, state continuity, ≥200 replay steps | Capture infeasible after redesign |
| P3 | Launch intervention | TPOT gain ≥ pre-registered threshold (see below) | No gain, quality regression, or CI excludes 1.2× |
| P4 | Kernel fusion | Chain-specific gain, no regression in large ops, guardrail PASS | Occupancy/register pressure increase, drift >1e-3 |
| P5 | System validation | CI excludes 1.0, upper bound <1.2 (or threshold met), independent statistics | Gate not supported, sample contamination |

**P3 pre-registered threshold.** The exact numeric threshold for "measurable TPOT reduction" will be fixed in the P2→P3 authorization packet, after P2 feasibility is confirmed. It will be expressed as a geometric-mean paired speedup with bootstrap 95% CI, derived from independent paired blocks (n≥50, AB/BA, direct OS exit capture). The threshold must be set before the first P3 measurement run and may not be adjusted after data acquisition begins. Possible formulations (pre-registered options, one selected at authorization):
- Option 1: bootstrap CI lower bound >1.05× (moderate effect, consistent with Phase I Amdahl ceiling).
- Option 2: bootstrap CI upper bound <1.0× (formal no-effect demonstration).
- Option 3: bootstrap CI excludes 1.0 with upper bound <1.2× (the system gate remains unsupported).

Only one option may be selected per authorization; selection is fixed before the first P3 run.

---

## 6. Red Lines and Boundaries (Carry Forward from Phase I)

1. **No speedup/gate-flip claim.** Phase II does not claim a 1.2× system gate is supported unless pre-registered statistics at n≥50 independently demonstrate it. Direction A does not inherit the 1.809× operator figure as a model-level promise.
2. **Operator 1.809× and model 1.03× always reported together.** Any Phase II result must be contextualized against the Phase I finding that the recurrent kernel is 4.0–4.3% of TPOT and that infinite kernel speedup yields only a 1.041–1.060× model bound. Phase II gains are runtime-layer gains on top of that ceiling.
3. **Non-independent profile acquisitions.** No bootstrap or CI may be constructed from repeated non-independent captures; independent samples only. Phase II paired blocks use new token sequences and new seeds.
4. **Census ≠ TPOT.** Stage-span percentages are structural descriptions; kernel-execution shares are the stable metric for bottleneck attribution. All GPU-share numbers are CUPTI-inflated upper bounds; launch shares are lower bounds.
5. **CUPTI inflation bounds.** Raw profiler ratios are upper bounds on GPU share and lower bounds on launch share; never reduce values post-hoc.
6. **No invention claims.** Phase II targets execution-runtime redesign, not a new attention mechanism or kernel algorithm. Concurrent work (MegaKernel, persistent kernel, weight-streaming optimizations) is cited with stack context; no claim of invention of graph-safe decode, static-state arenas, or launch-efficient scheduling.
7. **Four checkpoints, one consumer GPU, quality floor disclosed.** Phase II operates on the same hardware and checkpoint set unless a new authorization expands scope. The 1.3B quality floor status is tracked; Direction C does not begin until floor is resolved.
8. **Frozen artifacts not overwritten.** Phase I artifacts remain immutable; Phase II produces new artifacts with new run identifiers under `results/phase_ii/`. Hash manifest links old and new without overwriting.

**Additional Phase II red lines.**
9. **Graph validity is binary.** Either CUDA Graph replay is legal and measured, or it is not. No hybrid "mostly graph" measurement is accepted as the primary arm.
10. **Fallback transparency.** If Direction A falls back to eager mode for any step, the fallback fraction is disclosed and the paired comparison uses graph-only steps.
11. **Fusion scope is bounded.** Direction B fuses within one chain only; cross-stage fusion is a separate research direction requiring new authorization and new hypothesis pre-registration.

---

## 7. Related Work (Phase II Specific)

- **FlashFormer (2025):** whole-model kernels for low-batch inference. Scope differs (cross-layer fusion vs. single-chain fusion); our constraint is graph-safe execution on SM86 without mega-kernel cross-stage coupling.
- **GPUOS (2026):** persistent kernel and runtime task queue. Relevant to host-launch reduction but targets a different runtime abstraction; we remain within the CUDA/Python bridge and do not claim OS-level scheduling innovation.
- **Event Tensor (2026):** dynamic megakernel compilation. Hopper-focused; our target is consumer-GPU graph capture without hardware-specific compilation or just-in-time kernel generation.
- **"Memory-Bound but Not Bandwidth-Limited" (2026):** batch-1 decode gap. Directly corroborates Phase I's roofline finding (38.5–39.8× gap); informs Direction C's prerequisite structure and confirms that weight-streaming is the dominant GPU-side consumer.
- **ClusterFusion (2025):** operator fusion scope expansion. Hopper-focused; our Direction B limits fusion to within-chain, single-GPU execution to avoid occupancy regression on consumer hardware.
- **Ada-MK / MegaKernel (2025–2026):** documents thousands of kernel launches per decode step; directly motivates our launch-overhead intervention but targets server-class hardware and larger batch sizes.
- **ReplaySSM / DeltaLog (2026):** state-materialization deferral yields 1.86–1.96× speedup; orthogonal to our graph-capture approach but shares the state-lifetime concern. We cite as concurrent validation of the state-traffic bottleneck.

All citations are desk-audited at catalog level; full-text reads are completed only where cited in this plan. No claim of invention or priority is made for any of the above.

---

## 8. Artifact and Reproducibility Plan

- Extend `ARTIFACT_PACKAGE.md` with Phase II artifact section (P0–P5 run records, manifests, audit reports).
- Maintain five-role audit chain for all Phase II experiments: CA → EA → RM → DA → Plan. Each GPU run requires a new authorization packet.
- Pre-register all hypotheses before any GPU run. No hypothesis, threshold, or comparison arm may be introduced after the first Phase II measurement.
- Direct exit-code capture for all runs (OS-level `sys.exit` code + PID). An earlier uncaptured-exit attempt was aborted and logged; Phase II enforces direct capture by default.
- State-arena design documents, graph-capture smoke logs, and paired-statistics raw files are stored under `results/phase_ii/` with SHA-256 manifest entries.
- Large artifacts (CUDA Graph binaries, multi-GB trace files) are routed to external archive or GitHub Release per P0 decision; repository stores hashes and pointers only.
- Every Phase II GPU run produces: raw timing file, exit-code record, logit sidecar (full-vocab logits at step 0 and step 200), state-hash chain, and audit review report. Missing any component invalidates the run.
- Independent replication package: all Phase II artifacts are structured so that an external researcher can rerun P1–P5 without modifying frozen Phase I records.

---

## 9. Timeline and Resource Estimates

| Stage | Duration | GPU Required | Authorization |
|-------|----------|--------------|---------------|
| P0 | 1–2 days | No | Phase I closure sign-off |
| P1 | 1–2 weeks | No | CA/EA design review |
| P2 | 1–2 weeks | Yes (smoke) | New approval packet |
| P3 | 2–4 weeks | Yes (formal) | New approval packet |
| P4 | 2–4 weeks | Yes (conditional) | New approval packet |
| P5 | 2–4 weeks | Yes (validation) | New approval packet |

**Total estimate.** 6–14 weeks depending on P2 feasibility and P3 outcome. Direction C is gated on 1.3B quality evaluation and is not included in the primary timeline; if activated, add 2–4 weeks after quality floor is resolved.

**Resource constraints.**
- One consumer GPU (RTX 3050 Ti Laptop, 4 GB, SM86) for all Phase II runs.
- No server-class hardware, no multi-GPU, no cloud credits.
- CPU-side design and testing (P0–P1) may proceed in parallel with Phase I closure activities.
- EA availability is the critical path for P2–P5; schedule GPU runs in contiguous blocks to minimize context switching.

---

## 11. Measurement Protocol and Environment Constraints

**Hardware.** All Phase II measurements run on the same RTX 3050 Ti Laptop GPU (SM86, 4 GB GDDR6) used in Phase I. No hardware change is permitted without a new authorization and explicit red-line review.

**Software stack.** `torch 2.14.1+cu130`, `triton` (version pinned in `ENVIRONMENT_FINGERPRINT.json`), `TRITON_DEFAULT_FP_FUSION=0` hard-asserted by every runner. Python 3.12.16. Windows 11 host. The same adapter bridge and model-loading code path used in Phase I is preserved; only the bridge's state-tensor behavior and graph-capture lifecycle change between arms.

**Measurement method.**
- **CPU wall:** `time.perf_counter_ns()` around the model's decode loop, excluding prefill. Reported as milliseconds per token (ms/token).
- **GPU execution:** CUDA Events around the kernel launch region, same epoch boundaries as Phase I E14. Reported as GPU busy time per step (ms).
- **TPOT:** end-to-end token-to-token latency including host dispatch, CPU wall, and GPU execution. Primary metric for P3 and P5.
- **Direct exit capture:** every run writes `exit_code`, `pid`, and `hostname` to the raw measurement file. No inference from missing exit codes.
- **Logit sidecar:** full-vocab logits at step 0 (post-prefill) and step 200 (end of generation) stored as `.pt` files with SHA-256 hash in manifest.
- **State hash chain:** per-step state tensor SHA-256 hash; finiteness check (`torch.isfinite`) at every step; any non-finite or shape-mismatch step invalidates the run.

**Sample independence.** P3 and P5 use new token sequences generated from the same checkpoint with new random seeds. AB/BA randomization is applied to paired blocks; order is recorded. No sample from E7 (n=5 correlated) or T4 (n=50 paired) is reused.

**Profiler usage.** Phase II GPU runs are measured without profiler instrumentation unless explicitly stated (P2 smoke uses minimal `record_function` markers for correctness only, not timing). Profiler-observed launch counts are descriptive supplements, never substituted for TPOT.

---

## 12. Falsification and Reporting Policy

**Falsification is the primary deliverable.** A Phase II experiment that aborts at its stop condition with documented evidence is as valuable as one that succeeds. The protocol is designed to refuse weak results before they become claims.

**Reporting rules.**
1. All pre-registered hypotheses are reported, including null results and aborts.
2. Speedup figures are reported only as paired geometric means with bootstrap CIs; no single-run or median-only claims.
3. If CI excludes 1.0 but upper bound <1.2, the system gate is reported as `GATE_12X_NOT_SUPPORTED` — this is a valid, publishable result.
4. If CI includes 1.0, the result is `INCONCLUSIVE` and no claim of gain or loss is made.
5. All red lines are restated in the closure report; any deviation is logged as an incident with root-cause analysis.

**Audit trace.** Every claim in `PHASE_II_CLOSURE.md` must trace to a raw artifact with a SHA-256 hash in `MANIFEST.json`. No claim is made from memory, summary statistics alone, or un-audited review reports.

---

## 10. Success Criteria for Phase II

| Level | Criterion |
|-------|-----------|
| **Minimum** | P2 feasibility demonstrated (graph capture/replay exits 0, logits correct, state continuous) **or** formally infeasible with evidence and audit sign-off |
| **Stretch** | P3 shows measurable TPOT reduction with pre-registered effect size and independent paired statistics (n≥50, bootstrap CI, five-role audit) |
| **Maximum** | P5 validates system-level gain with independent statistics, new token sample, and re-evaluated system gate; all red lines honored |

**Honest-negative acceptance.** Phase II is considered successful even if all directions abort at their stop conditions, provided each abort is documented with evidence, audit sign-off, and a falsified prediction recorded in `RESEARCH_STATUS.md`. The protocol's value lies in refusing weak results before they become claims, as demonstrated in Phase I (three honest negatives: compile gain blocked by ≤1% logit guardrail, quality matrix aborted by NLL floor gate, CUDA Graph declared infeasible in P2-equivalent smoke).

**NLP relevance.** Phase II answers a serving-design question for linear-attention language models on consumer hardware: can runtime redesign recover model-level gains that operator redesign cannot? The answer — whether positive or negative — is actionable for architecture and deployment decisions in the linear-attention family (Triadic GDN, GatedDeltaNet, KDA/Kimi, HLA) at batch-1 short-context decode.

---

---

# **Appendix A: Detailed Research Narrative and Direction Justification**

> This appendix records the owner-approved rationale for selecting Directions A, B, and C, the evidence chain from Phase I, and the detailed technical reasoning behind the Phase II research order. It is frozen as planning documentation; no content here authorizes GPU runs.

---

## **Why These Three Directions?**

I am selecting these three directions not because they sound like three hot GPU optimization techniques, but because they each correspond to a distinct level of problem already exposed by Phase I experiments:

1. **Static-state + CUDA Graph: Reduce CPU-side per-kernel submission and scheduling cost.** This is the direction with the strongest current evidence and the highest priority.
2. **Small-kernel chain fusion: Reduce the launch, intermediate tensor, and local memory-access overhead of a large number of small operators on the GPU.** This is the direction that further changes the execution topology beyond what Graph alone can achieve.
3. **Weight-streaming / GEMV redesign: Improve the efficiency of large-scale weight reads and matrix-vector computations in batch-1 decode.** This is the direction with potentially large upside but currently the weakest evidence, so it should be deferred.

These three directions are not parallel "three optimization tricks." They form a system-optimization architecture that goes from the outside in: first lower runtime scheduling cost, then compress the kernel topology, and finally consider changing the data layout and execution mode of the primary compute kernel.

The most important judgment is: **Phase I has already told us that making the recurrent kernel faster is insufficient to solve the system problem; Phase II must elevate the optimization target from a single operator to the decode execution mechanism.** This does not mean all three directions have already been proven effective. They are research hypotheses derived from existing evidence, and each must be individually verified through independent, falsifiable experiments.

---

## **一、我们现在究竟在赌什么？**

I believe the real research bet in Phase II is not "Can CUDA Graph accelerate LLM inference?" or "Can we write another faster Triton kernel?"

Our bet is:

> **On batch-1, low-end consumer GPUs, the main loss in decode may not be any single compute operator itself, but how operators are organized, submitted, and executed. By redesigning the runtime, kernel topology, and weight-access pattern, can we make the GPU computation that was previously masked by scheduling overhead execute more efficiently, and ultimately improve real TPOT?**

This judgment comes from Phase I results, not from reverse-engineering the literature.

### **1. Phase I Evidence**

Put the most important numbers together first.

| Metric | Value | Source |
|--------|-------|--------|
| Single-operator fused speedup | **1.809×** | E6: fused 56.32 µs / two-pass 101.89 µs |
| Real-model TPOT gain | **≈1.03×** | E7: E4 model, far below 1.2× target |
| Host launch / dispatch share | **45–52%** | Estimated share of TPOT |
| Recurrent kernel share | **4.0–4.3%** | Estimated share of TPOT |
| Kernels per decode step | **≈1,347** | E14 kernel census |
| GEMV/GEMM-dominated GPU execution | **75–78%** | E14: share of GPU kernel execution |

**Sources**: E6, E7, E13, E14, E15. Note: 45–52% is TPOT denominator; 75–78% is GPU kernel execution denominator. These cannot be added together.

These numbers state three facts.

**First, there is a clear断层 between operator optimization and system optimization.**

E6 made the recurrent operator 1.809× faster, but the real model gained only about 1.03×. The reason is not that E6's operator optimization has no value, but that the part it optimized is too small a proportion of total decode time.

**Second, the biggest direct opportunity is currently in host dispatch.**

Host launch/dispatch accounts for 45–52% of TPOT. E15 further supports the launch-bound judgment through 8/8 OPT-3 direct timing measurements. This means we should not continue to focus our main energy on micro-optimizing the recurrent kernel.

**Third, there is still a large compute execution space on the GPU side.**

GEMV/GEMM-dominated kernel execution accounts for 75–78% of GPU kernel execution, but this does not mean we have proven they are completely DRAM-bandwidth-limited. E16's results still have endpoint-crossing and insufficient-sample-size issues.

So Phase II must address two questions simultaneously:

- Is the CPU/runtime spending too much time submitting work while GPU work hasn't started or is in flight?
- After the GPU actually starts executing, is time being wasted because kernels are too fragmented, data layout is unsuitable, and weight reads and computation cannot effectively overlap?

This is the source of the three directions.

### **2. Why Can't We Keep Betting on the Recurrent Kernel?**

This can be explained directly using Amdahl's Law.

Assume the recurrent kernel accounts for proportion `p` of TPOT. Even if it becomes infinitely fast, the maximum speedup of the entire model is only:

```
S_max = 1 / (1 - p)
```

When `p = 4.0%–4.3%`, the maximum speedup is only approximately:

```
S_max ≈ 1.042–1.045
```

The project's previously reported recurrent-only upper bounds range from approximately 1.041–1.060× depending on attribution口径. Either way, this is far below the 1.2× target.

This means:

- The recurrent kernel continuing to get faster can still count as operator-level research output;
- But it should no longer be responsible for the system-level 1.2× target;
- We must pivot to runtime and other GPU kernel families that account for larger shares.

This is the most important directional switch in Phase II.

---

## **二、整体架构：把 decode 优化分成三个层次**

I suggest designing future SEAL Phase II as a three-layer collaborative system, not three independent Triton kernel projects.

### **Layer 1 · Runtime Control Plane** (First Priority)

**Static-state runtime + CUDA Graph replay**

- Fixed-address state arena
- Fixed input/output/scratch buffers
- Capture / replay
- Dynamic control logic kept outside the graph

**Target**: Reduce per-token CPU kernel-submission cost

### **Layer 2 · Kernel Execution Graph** (Second Priority)

**Small-kernel chain fusion**

- Merge short operator chains
- Reduce intermediate tensor materialization
- Reduce kernel nodes
- Control register pressure and occupancy

**Target**: Make the GPU execution topology more compact

### **Layer 3 · Data Movement and Compute** (Deferred Research)

**Weight-streaming / GEMV redesign**

- Weight layout and packing
- GEMV tile / warp mapping
- Fused dequantization
- Load/compute pipeline

**Target**: Improve batch-1 weight-access and computation efficiency

### **Model State and Correctness Contract** (Cross-Cutting Constraint)

- Per-layer recurrent state
- Convolution history
- Tokens / logits
- State continuity and numerical correctness

**Constraint across all three layers**: Performance must not break model semantics.

These three layers have explicit dependencies:

- Layer 1 determines how one decode step is submitted to the GPU.
- Layer 2 determines how many kernels the GPU's received work is split into.
- Layer 3 determines how the primary compute kernel moves weights and organizes computation.

They can be stacked, but experimentally they must be measured separately. Otherwise, if Graph, fusion, and GEMV layout are all changed simultaneously, even if TPOT improves, we cannot know which change produced the gain.

---

## **三、方向 A：Static-state Runtime + CUDA Graph (Detailed Design)**

### **1. Why Choose It?**

Because among the three directions, this is the one that **most directly corresponds to our strongest bottleneck evidence**.

E14/E15 point to host launch/dispatch, accounting for an estimated 45–52% of TPOT. The core value of CUDA Graph is precisely reducing the cost of CPU per-kernel submission to the GPU.

Normal eager decode roughly looks like:

```
CPU:
  launch kernel 1
  launch kernel 2
  launch kernel 3
  ...
  launch kernel N

GPU:
  execute kernel 1
  execute kernel 2
  execute kernel 3
  ...
  execute kernel N
```

Assume one decode step has 1,347 kernels. The CPU/runtime must keep submitting these tasks.

With CUDA Graph, the goal becomes:

```
Initialization:
  capture the decode execution graph

Each decode step:
  update fixed input buffer
  replay the graph
```

The GPU still executes the original graph nodes internally, but the CPU no longer needs to perform an independent submission for every single kernel.

So Graph optimizes **submission overhead**, not automatically reducing the number of GPU kernels executed.

This exactly corresponds to our first-layer bottleneck.

### **2. Detailed Design: Fixed-Address State Arena**

At initialization, pre-allocate state space for all layers:

```
**Static State Arena**

**Layer 0**
  Recurrent state
  Conv history

**Layer 1**
  Recurrent state
  Conv history

**Layer 2 ... Layer N**
  ...

**Input buffer**    Fixed address, updates token content
**Output buffer**   Fixed address, receives logits
```

The most important thing is not the name "arena" but three invariants:

1. The state addresses used during graph capture must remain stable.
2. Each replay performs in-place updates on the same state, not replacing it with a new tensor.
3. The content of each decode's input can change, but the input buffer addresses referenced by the graph do not change.

Actual decode can work as follows:

```
Initialization:
    allocate static state arena
    allocate fixed input/output buffers
    warm up all required kernels
    capture fixed-shape decode graph

For each token:
    copy new token into fixed input buffer
    replay graph
    read logits
    sample next token outside graph
    continue
```

Sampling, EOS judgment, and dynamic shape control are kept outside the graph in the first version. After basic replay correctness stabilizes, we can decide which control operations are worth moving inside the graph.

### **3. Conditional Model for Expected Gain**

A simple conditional model can estimate this.

Assume host dispatch accounts for proportion `h` of TPOT, and Graph can reduce this proportion by `r`. Then:

```
S = 1 / (1 - h*r)
```

If `h = 45%–52%`, to reach 1.2×, we need:

```
h*r ≥ 1 - 1/1.2 = 0.1667
```

So we need to eliminate approximately 32–37% of host-side overhead.

This does not mean Graph can definitely achieve this, but it means:

**If Graph cannot even eliminate about one-third of host dispatch cost, reaching 1.2× through Graph alone will be very difficult.**

This estimate gives us a clear experimental threshold.

### **4. Related Work for Direction A**

| Paper | Relationship | Mechanism Worth Studying |
|-------|-------------|-------------------------|
| [PyGraph (2025)](https://scispace.com/papers/pygraph-robust-compiler-support-for-cuda-graphs-in-pytorch-mssm3kkhlris) | Directly relevant | Automatically handles Graph capture constraints, reduces parameter copies, selects Graph by cost-benefit |
| [Grape (2023)](https://scispace.com/papers/grape-practical-and-efficient-graphed-execution-for-dynamic-3odpumoldf) | Directly relevant | Graphed execution for dynamic DNNs, input aliasing, in-graph control flow |
| [FlashInfer (2025)](https://scispace.com/papers/flashinfer-efficient-and-customizable-attention-engine-for-gfjcqb88r8v1) | Relevant systems practice | How to balance load scheduling and CUDA Graph compatibility under dynamic KV-cache |
| [Memory-Bound but Not Bandwidth-Limited (2026)](https://scispace.com/papers/memory-bound-but-not-bandwidth-limited-the-physical-ai-xl7j740gjgdx) | Very close to our system problem | How memory bottlenecks and launch-side overhead jointly determine actual latency in batch-1 decode |

The last one is especially worth attention. It studies batch-1 decode and reports that CUDA Graph provides approximately 1.259× gain on H100 but only about 1.028× on L4. This shows that Graph's benefit is affected by hardware and the original bottleneck distribution, and cannot simply be transferred from one GPU to another.

This paper is particularly worth reading because it reminds us: **even if Graph can reduce launch overhead, the remaining GPU execution on low-end GPUs may still become the primary constraint.** But its model, GPU, and software environment differ from our RTX 3050 Ti, so it cannot be directly used as our performance prediction.

### **5. Maximum Risk for Direction A**

- Whether CUDA Graph has complete, reliable support under the current Windows/Triton/PyTorch combination needs to be verified first.
- Fixed-address state arenas increase VRAM management complexity.
- Graph capture may require additional static memory; 4GB VRAM is an important constraint.
- Graph will not automatically reduce the execution count of 1,347 GPU kernels.
- If the GPU is already close to its current execution-time lower bound, reducing CPU launch overhead may be insufficient to reach the target.

**My judgment: Do A first. It is the breakthrough most directly corresponding to current evidence and easiest to establish causality for.**

---

## **四、方向 B：Small-Kernel Chain Fusion (Detailed Design)**

### **1. Why Choose It?**

Because CUDA Graph and kernel fusion solve different problems.

CUDA Graph lets the CPU submit the entire graph once, but the GPU still needs to execute every kernel node in the graph.

If a graph has 1,347 kernels, Graph only reduces submission cost; it does not make the GPU automatically do 1,347 fewer units of work.

So Graph solves:

> How does the CPU submit these kernels?

And fusion solves:

> Why must the GPU execute so many independent kernels?

These are two different levels of problems.

E14's kernel census already gives strong clues: approximately 1,347 kernels per step, with a large number of short operator chains.

The three candidate chains previously identified include:

| Kernel chain | Count per step |
|--------------|----------------|
| Short convolution | 336 |
| Output norm / projection | 336 |
| Gate projection | 264 |
| **Total** | **936** |

This means over 900 kernels fall into these chains.

Of course, we cannot simply assume that merging 936 kernels into a few dozen will yield huge gains. Each chain has different mathematical dependencies, data scales, and resource usage.

But it gives us a clear optimization entry point.

### **2. Detailed Design: Selective Fusion**

I do not recommend directly pursuing a complete Transformer block mega-kernel.

I suggest starting with one short chain, selecting operations that satisfy the following conditions:

- Intermediate tensors are used only by the next operator;
- Intermediate results do not need long-term retention;
- Computation scale is small;
- After fusion, global memory writes and re-reads can be eliminated;
- After fusion, no obvious register-pressure or occupancy loss is produced.

For example, consider a simple chain:

```
Input
  │
  ▼
Normalization
  │
  ▼
Activation / Gate
  │
  ▼
Output
```

Traditional execution:

```
Kernel 1:
    read input
    calculate normalization
    write intermediate tensor

Kernel 2:
    read intermediate tensor
    calculate activation/gate
    write output
```

After fusion:

```
Fused Kernel:
    read input
    calculate normalization
    calculate activation/gate
    write output
```

We may obtain three benefits:

1. One fewer kernel launch;
2. No more writing intermediate tensors to global memory and re-reading them;
3. Data can complete subsequent operations in registers or shared memory.

There is an important distinction here:

**We should not blindly stuff large GEMV/GEMM operations into these small operator chains.**

Large GEMV/GEMM have their own parallelization patterns and data reuse modes. Forcing fusion may make the entire kernel too large, causing:

- Explosive register usage;
- Occupancy decline;
- Spill increase;
- Inability of large-matrix computation to fully utilize the GPU;
- Unreasonable execution dependencies between small and large operators.

Therefore, we are researching *selective fusion*, not maximum fusion.

### **3. Why Might It Work?**

Because it can simultaneously reduce:

- Kernel launch count;
- Intermediate tensor global-memory traffic;
- Kernel-to-kernel synchronization and scheduling overhead.

This differs from CUDA Graph.

Assume a chain has 4 kernels:

```
A → B → C → D
```

Graph replay can reduce the CPU cost of submitting these 4 kernels.

Fusion may turn them into:

```
A_fused
```

So the GPU actually executes fewer kernels.

When A and B are combined:

- Graph reduces the submission overhead of remaining kernels;
- Fusion reduces the number of kernels that need to be submitted and executed.

Therefore A and B have a natural synergy.

### **4. Related Work for Direction B**

| Paper | Relationship | Mechanism Worth Studying |
|-------|-------------|-------------------------|
| [FlashFormer (2025)](https://scispace.com/papers/flashformer-whole-model-kernels-for-efficient-low-batch-f2uc3rpa3c3r) | Directly relevant | Whole-model kernel design under low-batch / batch-1 scenarios |
| [FlashFusion (2025)](https://scispace.com/papers/breaking-the-fusion-barrier-an-online-algorithm-for-fused-tfjyrs5bt8ay) | Directly relevant | Re-expressing the dependency relationship between normalization and linear layers to enable fusion |
| [ClusterFusion (2025)](https://scispace.com/papers/clusterfusion-expanding-operator-fusion-scope-for-llm-bafrwuou29v) | Relevant but hardware mismatch | Uses thread-block cluster and distributed shared memory to expand fusion scope |
| [Mirage Persistent Kernel (2025)](https://scispace.com/papers/mirage-persistent-kernel-a-compiler-and-runtime-for-mega-fz46i7qu6695) | Relevant systems direction | Cross-operator scheduling, persistent kernel, and larger-scope execution fusion |

I particularly want to emphasize ClusterFusion here. It uses Hopper's Distributed Shared Memory to combine QKV projection, attention, and output projection stages. The paper reports significant average end-to-end latency improvement.

But our RTX 3050 Ti is SM86 and does not have Hopper's thread-block cluster / DSMEM mechanism. Therefore:

- ClusterFusion's specific hardware implementation cannot be directly transplanted;
- But it proves that expanding fusion scope, keeping intermediate data on-chip, and co-designing communication and computation is a valuable research direction.

This precisely illustrates that we need SM86-suited fusion design, not a copy of H100's implementation.

### **5. Maximum Risk for Direction B**

- Not all small kernels are worth fusing;
- Fusion may reduce launches but increase register and shared-memory usage;
- If the original kernels are already very short, fusion may not yield significant gains;
- The Triton compiler may generate unexpected spills;
- If only kernel latency is optimized without measuring full-model TPOT, we may repeat Phase I's mistake.

**My judgment: B should enter after A's results are out. Start with the most promising chain for small-scale experiments; do not go directly to mega-kernels.**

---

## **五、方向 C：Weight-Streaming / GEMV Redesign (Detailed Design)**

### **1. Why We Still Need to Study It?**

Because even if A and B succeed, the GPU's own execution cost still exists.

E14 shows GEMV/GEMM-dominated kernel execution accounts for 75–78%.

For batch-1 autoregressive decode, a large amount of matrix operations actually manifests as matrix-vector computation:

```
Y = W X
```

where `X` is the vector corresponding to a single token.

This differs from the matrix multiplication in large-batch training.

When the batch is very small, each weight in the matrix may only be activated and reused a small number of times. The computation amount relative to the weight-read amount is very small, so kernel performance may be limited by weight data movement.

However, we cannot directly call this memory-bound.

E16's OPT-4 experiment has only n=2. The two branches respectively yield:

- `r1 = 0.5683`, SUB_ROOFLINE;
- `r2 = 0.6253`, MEMORY_BOUND.

The gate_up family also shows a 1.67× drift, causing it to cross the judgment endpoint. The counterfactual results also do not give a conclusion sufficient to support a strong single label.

So our current expression should be:

> GEMV/GEMM is a major component of GPU execution and worth studying for data-movement efficiency; but there is insufficient evidence to prove the entire system's main bottleneck is DRAM bandwidth.

This is also why I put C last.

### **2. Detailed Design: Four Sub-Questions**

I suggest dividing C into four sub-questions.

#### **C1. Weight Layout / Packing**

The current physical layout of weights may not be suited to batch-1 GEMV.

Possible research:

- The arrangement order of weights in memory;
- Whether weights can be repacked according to warp / tile read patterns;
- Whether non-contiguous access can be reduced;
- Whether address-computation and unpacking overhead can be reduced.

The goal here is not simply to reduce model file size, but to make the GPU actually read weights more efficiently.

#### **C2. Fused Dequantization + GEMV**

If we adopt low-bit weights, we should not design it as:

```
Read compressed weights
       │
       ▼
Dequantize kernel
       │
       ▼
Write FP16 weights
       │
       ▼
GEMV kernel
```

This may cause the additional intermediate tensor write and read to cancel out the quantization gain.

A more ideal direction:

```
Read packed weights
       │
       ▼
Decode / dequantize in registers
       │
       ▼
Accumulate GEMV
       │
       ▼
Write output
```

That is, integrate dequantization into the GEMV kernel.

#### **C3. Load / Compute Pipeline**

Attempt to overlap weight reads with computation:

```
Load tile 0 → Compute tile 0
Load tile 1 → Compute tile 1
Load tile 2 → Compute tile 2
...
```

Rather than:

```
Load all
   │
   ▼
Wait
   │
   ▼
Compute all
```

This involves asynchronous loading, double buffering, tile scheduling, and register management.

#### **C4. Quantization**

If it is confirmed that the weight traffic of the current model is one of the main limitations, we can study:

- INT8;
- INT4;
- Group-wise quantization;
- Lookup-table quantization;
- Packed layouts better suited to SM86.

But I do not recommend starting quantization now.

The reason is that the project has not yet completed a sufficiently reliable fused/two-pass quality comparison on the same quality-usable GPU execution path. E22's 1.3B checkpoint NLL=2.52 only proves it is not NLL floor; because the fused/two-pass relevant quality comparison was completed on CPU reference, it cannot prove the two GPU execution paths have quality non-inferiority.

Therefore, quantization would introduce a new numerical-error variable, making performance conclusions harder to interpret.

### **3. Why Might It Work?**

Because batch-1 GEMV's arithmetic intensity may be very low.

Simplified:

```
Arithmetic Intensity = FLOPs / Bytes Transferred
```

If each computation requires moving a large amount of weights but only performs a small amount of computation, then increasing the compute unit's peak FLOPs cannot directly solve the problem.

More effective means may be:

- Reduce the number of weight bytes each token needs to read;
- Improve the continuity of weight access;
- Reduce dequantization overhead;
- Better overlap load and compute.

However, these gains all depend on the actual hardware and kernel implementation quality.

Especially on low-end GPUs, quantization is not necessarily faster: unpacking, dequantization, and integer arithmetic themselves also consume resources.

### **4. Related Work for Direction C**

| Paper | Relationship | Mechanism Worth Studying |
|-------|-------------|-------------------------|
| [MARLIN (2024)](https://scispace.com/papers/marlin-mixed-precision-auto-regressive-parallel-inference-on-26lzg4emcb7r) | Directly relevant | Ampere INT4/FP16 mixed precision, async loading, load/compute pipeline |
| [FLUTE (2024)](https://scispace.com/papers/fast-matrix-multiplications-for-lookup-table-quantized-llms-jxb5t0ft5d) | Directly relevant | LUT quantization, offline weight repacking, reducing unpacking cost |
| [An Efficient Quantized GEMV Framework (2025)](https://scispace.com/papers/an-efficient-quantized-gemv-framework-with-matrix-core-ht73cm1qlv3s) | Relevant algorithm design | Vectorized loading, double buffering, phased accumulation |
| [Memory-Bound but Not Bandwidth-Limited (2026)](https://scispace.com/papers/memory-bound-but-not-bandwidth-limited-the-physical-ai-xl7j740gjgdx) | Important background | Why batch-1 decode weight traffic and CPU launch overhead must be considered together |

MARLIN is especially valuable to us because it explicitly targets NVIDIA Ampere, studies FP16 activation with INT4 weight mixed-precision execution, and uses async data loading and compute pipelining.

But its important limitation is that its primary optimization and evaluation focus does not equal our RTX 3050 Ti batch-1 scenario. Some strong gains reported in the paper come from batch sizes of 16–32 or larger and cannot be directly taken as expected gains for our single-token decode.

FLUTE is worth studying for its offline weight repacking approach. It shows that quantization kernel speed depends not only on bit-width but also on how compressed weights are laid out and unpacked.

**My judgment: C is not unimportant, but we must first prove what truly limits us, then decide whether to do packing, pipeline, or quantization.**

---

## **六、三个方向之间真正的关系**

I believe there is an important systems-research viewpoint here:

**Graph, Fusion, and GEMV redesign are not mutually alternative techniques; they each optimize different cost items.**

| Direction | Primarily Reduces | Reduces GPU Kernel Count | Main Risk |
|-----------|-------------------|--------------------------|-----------|
| A. CUDA Graph | CPU submission / dispatch overhead | No | Capture constraints, extra VRAM, insufficient gain |
| B. Small-kernel fusion | Kernel count, intermediate tensor access | Yes | Register pressure, occupancy loss |
| C. GEMV redesign | Weight traffic, unpacking cost, compute efficiency | Not necessarily | Quantization overhead, quality change, hardware adaptation |

The combined execution flow of the three directions can be:

**Initialization phase**

1. Allocate static state arena and fixed buffers
2. Load and pack weights as needed
3. Compile and select appropriate fused kernels
4. Warmup and capture fixed decode graph

**Per-token execution phase**

```
A: Update fixed input buffer, replay graph
B: Execute fused short kernel chains
C: Execute optimized GEMV / GEMM kernels
In-place update recurrent state / conv history, output logits
Sample next token outside graph, enter next round
```

This architecture has a key benefit: each layer can be independently ablated.

We can separately measure:

- Eager baseline;
- Graph only;
- Fusion only;
- GEMV redesign only;
- Graph + Fusion;
- Final complete system.

This way we can prove where system gains come from.

---

## **七、研究顺序与成功标准**

Do not start all three directions simultaneously. We need to turn each direction into a falsifiable research hypothesis.

| Stage | Task | Question to Answer |
|-------|------|--------------------|
| P0 | Evidence / Artifact Freeze | Are E6–E23 evidence complete and auditable? |
| P1 | Static-state runtime design | Can we establish stable addresses and correct state lifecycle? |
| P2 | Graph feasibility | Can we capture/replay while maintaining state, logits, and conv-history correctness? |
| P3 | Graph performance | Can we substantially reduce CPU dispatch and real TPOT? |
| P4 | Small-kernel fusion | Which kernel chain is most worth fusing? |
| P5 | GEMV characterization | Is current GEMV limited by bandwidth, memory efficiency, or launch? |
| P6 | GEMV redesign | Which layout / packing / pipeline is truly effective? |
| P7 | Independent system validation | Does the new runtime stably benefit in independent paired experiments? |

### **A's Success Criteria**

Not just capture success, but:

- Graph can stably replay;
- 200-step recurrent state continuity is correct;
- Logits satisfy pre-registered error thresholds against reference;
- Conv history has no cross-step corruption;
- CPU-side dispatch time significantly decreases;
- Final TPOT has independent paired-experiment support.

### **B's Success Criteria**

- Kernel count decreases;
- Intermediate tensor traffic decreases;
- No new spills or severe occupancy loss;
- Fused kernel itself has reproducible gain;
- Final TPOT has actual improvement.

### **C's Success Criteria**

- First obtain reliable GEMV microbenchmark and hardware-counter evidence;
- Prove that the optimization actually improves weight reads or load/compute overlap;
- Cannot claim system gains based solely on kernel microbenchmarks;
- Quantization must pass independent quality non-inferiority verification.

---

## **八、真正有机会形成论文贡献的地方**

These three technical directions are not entirely new:

- CUDA Graph is already widely used in GPU and LLM inference.
- Operator fusion already has a large body of compiler and systems work.
- Weight-only quantization and GEMV optimization already have representative work like MARLIN and FLUTE.

So if the paper simply says:

> We put CUDA Graph, kernel fusion, and INT4 GEMV together and got faster.

The novelty of this story is insufficient.

I believe the real opportunity for a paper contribution lies at the following intersection:

**Batch-1, stateful recurrent/hybrid decode on low-end consumer GPUs: co-design static state management, graph-safe runtime, selective kernel fusion, and weight execution paths, with rigorous end-to-end attribution proving the benefit of each optimization layer.**

Here are several possible innovation points:

1. **Stateful graph-safe execution contract.** The focus is not just on capturing the graph, but on how recurrent state, conv history, input buffer, and output buffer jointly satisfy the address and lifetime constraints of graph replay.
2. **Selective fusion based on real decode topology.** Not pursuing mega-kernels, but choosing short chains worth fusing based on kernel census, launch cost, and resource usage.
3. **Low-batch GEMV co-design for SM86.** Not assuming high-end GPU kernel designs can be directly ported to low-end GPUs, but choosing layout, packing, and pipeline based on actual hardware bottlenecks.
4. **End-to-end causal attribution.** Separately measure CPU launch, GPU kernel execution, memory traffic, and real TPOT, avoiding the mistake of treating single-kernel speedup as system gain.

This shifts the paper from "we wrote a fast kernel" to "we explained the system bottleneck of decode on low-end GPUs and designed a targeted execution architecture."

However, this is only a potential innovation claim. We still need to fully read the relevant papers to confirm whether existing work already covers these design combinations, especially graph-safe state management for stateful recurrent decode.

---

## **九、相关工作阅读优先级**

I suggest reading the following papers first, rather than reading all quantization papers at once.

**Group 1: Deciding whether A is feasible**

1. [PyGraph: Robust Compiler Support for CUDA Graphs in PyTorch](https://scispace.com/papers/pygraph-robust-compiler-support-for-cuda-graphs-in-pytorch-mssm3kkhlris)
2. [Grape: Practical and Efficient Graphed Execution for Dynamic Deep Neural Networks on GPUs](https://scispace.com/papers/grape-practical-and-efficient-graphed-execution-for-dynamic-3odpumoldf)
3. [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](https://scispace.com/papers/flashinfer-efficient-and-customizable-attention-engine-for-gfjcqb88r8v1)
4. [Memory-Bound but Not Bandwidth-Limited](https://scispace.com/papers/memory-bound-but-not-bandwidth-limited-the-physical-ai-xl7j740gjgdx)

**Group 2: Deciding B's fusion boundaries**

1. [FlashFormer: Whole-Model Kernels for Efficient Low-Batch Inference](https://scispace.com/papers/flashformer-whole-model-kernels-for-efficient-low-batch-f2uc3rpa3c3r)
2. [FlashFusion: Breaking the Fusion Barrier](https://scispace.com/papers/breaking-the-fusion-barrier-an-online-algorithm-for-fused-tfjyrs5bt8ay)
3. [ClusterFusion](https://scispace.com/papers/clusterfusion-expanding-operator-fusion-scope-for-llm-bafrwuou29v)

**Group 3: Deciding whether C is worth investing in**

1. [MARLIN](https://scispace.com/papers/marlin-mixed-precision-auto-regressive-parallel-inference-on-26lzg4emcb7r)
2. [FLUTE](https://scispace.com/papers/fast-matrix-multiplications-for-lookup-table-quantized-llms-jxb5t0ft5d)
3. [An Efficient Quantized GEMV Framework](https://scispace.com/papers/an-efficient-quantized-gemv-framework-with-matrix-core-ht73cm1qlv3s)

I have placed these groups of papers into an interactive SciSpace table for review by year, relevance, and paper metadata, with CSV export available.

Additionally, I have initiated a comprehensive literature search in Undermind covering all three directions, aiming to further confirm existing work, hardware conditions, experimental methods, and true novelty gaps. It is still running and can be viewed here upon completion:

[Undermind: Phase II Runtime / Graph / Fusion / GEMV Literature Search](https://app.undermind.ai/projects/c21494e2-979c-4751-a907-f9ada0cf17f6)

**Important literature status note**: The above are representative works retrieved from current searches, including abstracts and structured information. This does not constitute full-text reading and publication-status verification for each paper. Especially for 2025–2026 works, some may currently be arXiv preprints or recently accepted records. Version, conference, and experimental details must be verified before formal paper writing.

---

## **十、最终下注排序**

**A. Static-state + CUDA Graph**

**Highest priority — main line**

Because it directly corresponds to the strongest launch-bound evidence, and E20 has already exposed a specific, fixable, and verifiable state-pointer lifetime problem.

**B. Small-kernel chain fusion**

**Second breakthrough — high priority**

Because it can further reduce the number of kernels the GPU actually executes and intermediate data movement,弥补 what Graph alone cannot reduce in GPU nodes.

**C. Weight-streaming / GEMV redesign**

**Deferred — conditional investment**

Because its potential upside is large but current memory-bound evidence is insufficient; more reliable microbenchmarks and hardware attribution must be completed first.

My core judgment:

**A is about fixing the execution mechanism first; B is about shortening the execution graph; C is about making the remaining primary compute more efficient.**

If A succeeds, it may bring the first round of real TPOT gains; if A is still not enough, B can further reduce kernel count; only when A and B are done and the GPU side is still limited by weight access and GEMV efficiency is it worth investing in C.

This route is also easier to produce a credible paper than pursuing three breakthroughs simultaneously, because each stage has independent hypotheses, independent controls, and clear failure conditions.

**I suggest the next step is to produce a complete technical design document for Direction A: define state arena memory layout, graph capture lifecycle, per-layer state updates, dynamic control boundaries, Windows/Triton compatibility, and correctness contract. Start with design and static audit; do not launch GPU experiments directly.**

---

*End of Appendix A. This appendix is frozen as planning documentation and does not authorize any GPU run.*

---

## Addendum A1 — P5/P6/P7 numbering reconciliation (2026-12-08)

**Status**: dated addendum, documentation only. It does not rewrite §4 or Appendix A and does not authorize any GPU run.

Two numbering schemes coexist in this plan:

1. **§4 execution line**: P1–P5, where **P5 = Independent System Validation** (§4, "P5 — Independent System Validation").
2. **Appendix A stage table**: P0–P7, where **P5 = GEMV characterization**, **P6 = GEMV redesign**, **P7 = Independent system validation**.

Effective 2026-12-08 the end-to-end system validation is executed under the identifier **P6**, per `PHASE_II_P6_AUTHORIZATION.md`. Reconciliation:

| Label in this plan | Meaning | Disposition |
|---|---|---|
| §4 P5 | Independent system validation (original line item; "new runtime" undefined) | Superseded in naming by P6; §4 text remains as history |
| Appendix A P5 | GEMV characterization | Not executed under this ID; GEMV work is tracked separately (OPT-4 / Direction C) |
| Appendix A P6 | GEMV redesign | Not executed under this ID; GEMV work is tracked separately (OPT-4 / Direction C) |
| Appendix A P7 | Independent system validation | Same activity as the effective P6 |
| **P6 (effective)** | Four-arm end-to-end validation; new runtime = `graph_fused_conv` | Governed by `PHASE_II_P6_AUTHORIZATION.md`; five-role sign-off pending |

Rules:

- From this date, artifacts, audit reports, and the paper use **P6** for the end-to-end validation and cite the authorization. "P5" remains the historical label for the §4 line item; when a P5-era artifact is cited, label it "P5 (pre-P6)".
- P6 is not a re-execution of P5 and does not inherit P5's undefined "new runtime". The authorization's arm definitions and hypotheses govern, including the primary comparison (H-P6.1 graph vs baseline; H-P6.2 graph vs fused-conv), which replaces §P5's "new runtime vs original fused" primary.
- This addendum does not relax §8. In particular, plan line 250 still requires a raw timing file, an exit-code record, a full-vocab logit sidecar at step 0 and step 200, a state-hash chain, and an audit report. The authorization's §7 list is narrower (step-0 logit SHA256; 16-token loop, no step 200); any such reduction requires an explicit five-role waiver filed with the P6 audit chain.
- Sign-off status is tracked in `PHASE_II_P6_AUTHORIZATION.md` §8.
- NP plan-consistency sign-off: **CONDITIONAL** (2026-12-08); see `reviews/np_e28_plan_20261208.md`, section "NP sign-off: P6 plan consistency".

*End of Addendum A1.*
