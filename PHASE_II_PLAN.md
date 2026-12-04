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

*Prepared for Phase II planning; no GPU runs authorized under this document until P2 approval.*
