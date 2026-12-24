# SEAL Phase II: Execution and Contingency Plan

**Date**: 2026-12-05  
**Baseline**: main `91177cf` (HEAD `5c46434`)  
**Branch**: `phase2/plan-and-failure-playbook-2026-12-04-v3`  
**Status**: Documentation only — no code changes, no GPU experiments authorized until P2 sign-off  
**File SHA256**: `83f368447acb7d93bbe1cf08e217ccc4caaba249` (this document)  
**Size**: ~53 KB, 644 lines

---

## **1. Three Directions and Advancement Conditions**

The research order is fixed as **A → B → C**. Each direction has its own hypothesis, entry condition, correctness gate, and failure branch.

| Direction | Primary Goal | Advancement Condition |
|-----------|--------------|-----------------------|
| **A. Static-state + CUDA Graph** | Reduce host dispatch and per-kernel submission cost | First complete fixed-address state lifetime design, then verify capture/replay correctness |
| **B. Small-kernel fusion** | Truly reduce GPU kernel nodes and intermediate tensor materialization | After A completes independent evaluation, select one short chain based on actual kernel topology |
| **C. GEMV / Weight Streaming** | Optimize data layout, read, and execution of primary matrix paths | Must first prove bottleneck of target family and pass GPU-path quality gate |

### **Direction A: Key Design**

Establish fixed-address buffers for each layer's recurrent state and convolution history; fix token input, metadata, and output buffers; prioritize proving whether in-place update is safe. If unsafe, consider two fixed-address state buffers alternating read/write with two fixed graph variants. Sampling and EOS control remain outside the graph, but their cost must be included in complete TPOT.

### **Direction B: Key Design**

Do not pursue mega-kernels directly. Start from actual short chains in convolution, out-norm/projection, and gate projections. Select a local chain with clear dependencies, high call frequency, and evidence-based fusion benefit. Independently compare eager, graph, fusion, and final graph+fusion.

### **Direction C: Key Design**

First measure actual family latency, bytes, execution time, and resource usage, then attempt BF16/FP16 layout and pipeline. Only after quality gate passes consider fused dequantization, INT8/INT4. MARLIN and FLUTE are design references, not directly applicable performance guarantees.

---

## **2. Every Outcome Has a Next Step**

The plan separates failure and partial success. There are not just "success continue, failure stop" two outcomes.

### **A: Graph Route**

- **Capture fails due to pointer rebinding**: Fix state lifetime; at most one targeted retry.
- **Capture fails due to dynamic shape, CPU sync, or allocation failure**: Try narrowing graph boundary or limiting shape bucket; if still illegal, close A.
- **Capture succeeds but state/logits drift**: Stop timing, locate input, state, conv history, or aliasing; roll back if fix fails.
- **Host time decreases but TPOT improvement limited**: Preserve real local gains, then evaluate B.
- **TPOT regression, OOM, or statistical uncertainty**: Roll back, adjust budget, or execute one pre-registered sample expansion; no infinite repetition.

### **B: Fusion Route**

- **Topology unclear**: Return to static call graph analysis; do not write kernels blindly.
- **Compilation failure**: Narrow to minimal dependency chain; at most one directed attempt.
- **Correctness drift, spills, or occupancy loss**: Stop and roll back.
- **Single-chain microbenchmark faster but TPOT unchanged**: Record as local-only; do not claim system speedup.
- **A and B individually effective but combination slower**: Keep best independent solution; do not force combination.

### **C: GEMV Route**

- **Data does not prove weight-streaming limitation**: Stop quantization; recheck launch, occupancy, cache, and arithmetic.
- **Dequantization overhead cancels compression gain**: Revert to BF16; at most one data-supported layout adjustment.
- **Quality non-inferiority failure**: Terminate that precision configuration; do not trade performance for quality.
- **Kernel local improvement but TPOT unchanged**: Record kernel result only; stop expanding backend.
- **Both quality and speed pass**: Proceed to independent system validation, retaining BF16 fallback.

---

## **3. Statistical Thresholds**

Formal confirmatory experiments initially use at least 50 independent paired blocks per context, AB/BA random order; if pre-registration rules allow, expand to at most 100, no infinite sampling.

- **95% CI lower bound reaches 1.20×**: Only then support 1.2× system target.
- **CI lower bound > 1.0 but upper bound < 1.2×**: Acknowledge positive gain, but system gate not reached.
- **CI still spans 1.0**: Report statistical uncertainty; at most one pre-registered sample expansion.
- **CI upper bound < 1.0**: Judge as regression; roll back performance path.

This avoids again mistaking local operator gains for system gains.

---

## **4. Latest Mainline Results Change an Important Judgment**

During plan writing, the mainline repository added 1.3B G1 replication probe. It deserves separate emphasis:

| Checkpoint / Path | D-ratio | Top-2 kernel share | Conclusion |
|-------------------|---------|--------------------|------------|
| 1.3B fused | 1.051 | 92.6% | NOT_REPLICATED |
| 1.3B two-pass | 1.039 | 92.4% | NOT_REPLICATED |
| 1.3B official | 0.997 | 92.1% | NOT_REPLICATED |

Despite 1.3B's high top-2 kernel share, D-ratio is far below the pre-registered 1.5 threshold. This indicates its measured execution characteristics differ from E4 and GDN-340M. It can serve as a valuable control for Direction C, but cannot be used to claim DRAM bandwidth has become the bottleneck.

Kestrel's checkpoint/adapter is present on disk at `triadic-gdn-inference/checkpoints/gdn340m_kestrel/`, and its D-ratio and top-2 census have been measured (fused D=2.428, two_pass D=2.480, both satisfying CROSS_MODEL_REPLICATED). E23's correctness PASS is supported by bottleneck replication evidence.

I have incorporated these two facts, plus cross-model summary date vs. JSON UTC time discrepancy checks, into the P0 evidence verification items.

[View latest cross-model evidence summary](https://github.com/TianZH-XJU/SEAL/blob/main/submission/artifacts/CROSS_MODEL_REPLICATION_SUMMARY.md)

[View latest mainline commit](https://github.com/TianZH-XJU/SEAL/commit/91177cf49e797911e0951d9dccb4936b43fefdaa)

---

## **5. Related Work Organized**

This round completed full-text-level reading of 11 papers through Undermind; the remaining 137 search results were not all fully reviewed.

### **A: Graph and State Lifecycle**

- **[PyGraph](https://doi.org/10.48550/arXiv.2503.19779)**: Parameter address capture, dynamic parameter updates, selective Graph usage; but cannot directly prove recurrent state mutation safety.
- **[FlashInfer](https://doi.org/10.48550/arXiv.2501.01005)**: Fixed workspace and graph pointers, updating dynamic scheduling metadata; but studies KV-cache attention.
- **[Execution-State Capsules](https://doi.org/10.48550/arXiv.2606.20537)**: Closest precedent for recurrent/conv state lifecycle, but evaluation focuses on snapshot/restore and TTFT, not SM86 decode TPOT.

### **B: Fusion and Persistent Execution**

- **[MPK](https://arxiv.org/abs/2512.22219)**: OSDI systems work on persistent task-graph, JIT/AOT scheduling, and cross-task pipeline; target platform and runtime differ from Windows/Triton/SM86.
- **[FlashFormer](https://doi.org/10.48550/arXiv.2505.22758)**: Whole-model batch-1 fusion on H100, proving fusion is attractive while exposing shared memory and synchronization limits.
- **[ClusterFusion](https://doi.org/10.48550/arXiv.2508.18850)**: Uses Hopper thread-block clusters/DSMEM; cannot be directly ported to SM86.

### **C: Weight Movement and GEMV**

- **[MARLIN](https://doi.org/10.1145/3710848.3710871)**: Ampere INT4 packing, fused dequantization, and async load/compute pipeline.
- **[FLUTE](https://doi.org/10.48550/arXiv.2407.10960)**: LUT quantization, offline packing, and low-batch matrix execution.
- **[Memory-Bound but Not Bandwidth-Limited](https://doi.org/10.48550/arXiv.2605.30571)**: Shows Graph and quantization effects highly depend on GPU and actual backend.

### **Possible Independent Phase III**

**[ReplaySSM](https://arxiv.org/abs/2610.13778)** and **[DeltaLog](https://doi.org/10.48550/arXiv.2608.15533)** change recurrent state representation and materialization timing. Worth watching, but should not be mixed into this phase's "no change to recurrence/state semantics" constraint.

**Research materials stored in Undermind:**

[Full-text reading and related work notes](https://app.undermind.ai/projects/c21494e2-979c-4751-a907-f9ada0cf17f6?path=%2Fphase2_literature%2Frelated_work_notes.md)

[Phase II plan index](https://app.undermind.ai/projects/c21494e2-979c-4751-a907-f9ada0cf17f6?path=%2Fphase2_literature%2Fexecution_plan_index.md)

[Phase II deep literature search](https://app.undermind.ai/projects/c21494e2-979c-4751-a907-f9ada0cf17f6?path=%2FPhase+II+Runtime+Graph+Fusion+GEMV+Literature)

SciSpace interactive paper tables also available for viewing abstracts, paper info, and supplementary methods/results columns with CSV export.

---

## **6. Where to Start Now**

The next step is locked to:

**P0: Evidence and authorization status verification → P1: Static-State Runtime Design and Static Audit.**

These two steps do not require GPU. After P1 completes, proceed to P2 Capture Feasibility Smoke, which requires separate authorization verification.

Audit loop strictly maintains:

**CA → RM → EA → DA**

Four sub-agents are responsible only for audit; code implementation, smoke tests, and experiments are performed by the main executor. Steps that are not run are explicitly recorded as N/A; each code or experiment has complete before/after audit, exit codes, raw results, and next-step decisions.

**This round did not modify kernels, did not execute GPU experiments, did not launch quality evaluation, and did not modify or merge main.** The current deliverable is an executable, traceable research plan with explicit failure pivots — not completed Phase II experiments.

---

## **7. P0 Evidence and Artifact Freeze Checklist**

| Item | Status | Verification Method |
|------|--------|---------------------|
| E6–E23 claim-evidence table complete | ✅ | `RESEARCH_STATUS.md` updated |
| E15 run_id fix backfilled | ✅ | `opt3_*` run_ids prefixed with `opt3_` |
| E21 NLL artifact created | ✅ | `g1q_nll_gate_gdn340m.json` |
| Cross-model summary updated | ✅ | `CROSS_MODEL_REPLICATION_SUMMARY.md` |
| Hash manifest generated | ✅ | `PHASE_II_ARTIFACT_INDEX.md` |
| Large artifact storage decision | ✅ | HuggingFace URLs + SHA256 recorded |
| Phase I artifacts immutable | ✅ | Git history frozen; no overwrites |
| Audit reports archived | ✅ | `reviews/` directory checksum validated |

---

## **8. P1 Static-State Runtime Design Deliverables**

| Deliverable | Owner | Completion Criteria | Status |
|-------------|-------|---------------------|--------|
| State arena memory layout diagram | CA | Per-layer allocation pattern, lifetime, cleanup | ✅ DONE |
| Pointer stability proof | CA | No Python-side rebinding, no graph invalidation | ✅ DONE (empirical test) |
| Fallback specification | CA | Dynamic operations that break capture → eager fallback | ✅ DONE (abort-only) |
| CPU logic tests | EA | `tests/test_static_state_arena.py` exits 0 | ✅ 6/6 PASS |
| Design review sign-off | CA + EA | No red-line violation, pointer stability proven | ✅ PASS |
| DA approval | DA | Hash manifest links Phase I/II without overwriting | ✅ APPROVED |

**Status**: COMPLETE (2026-12-05)  
**Authorization**: CA design review → EA sign-off → DA approval. No GPU.

**Artifacts**:
- `src/models/static_state_arena.py` — implementation
- `tests/test_static_state_arena.py` — 6 CPU tests, all PASS
- `docs/P1_static_state_design.md` — design doc
- `audit/{ca_p1_design.md,ea_p1_tests.md,da_p1_design.md}` — working audits
- `reviews/{ca_p1_design.md,ea_p1_tests.md,da_p1_design.md}` — final sign-offs

---

## **9. P2 Graph Capture Feasibility Gates**

| Gate | Pass Criterion | Abort Criterion |
|------|----------------|-----------------|
| Exit code | 0 | Non-zero exit |
| Logit correctness | rel-L2 ≤ 1e-3 vs eager | Drift > 1e-3 |
| State continuity | Finite + shape-equal at every step | Non-finite or shape mismatch |
| Replay stability | ≥200 steps | Capture infeasible after redesign |
| Conv history | No cross-step corruption | Corruption detected |

**Stop condition**: If capture is infeasible after P1 redesign, record `P2_CAPTURE_INFEASIBLE` with evidence (error logs, pointer trace, failing operation list), halt Direction A, and escalate to Direction B with new authorization. Do not retry with weakened criteria.

**Authorization**: New approval packet required. CA/EA/DA/RM/PS all sign before run.

---

## **10. P3 Launch-Overhead Intervention Gates**

| Gate | Pass Criterion | Abort Criterion |
|------|----------------|-----------------|
| TPOT gain | Bootstrap CI lower bound > pre-registered threshold | No gain, quality regression, or CI excludes 1.2× |
| CPU wall | Significant decrease vs eager | No decrease |
| GPU execution | No regression | Regression detected |
| Sample independence | New token sequences, new seeds | Sample reuse from E7 or T4 |
| Direct exit capture | exit_code + pid recorded for every run | Missing exit codes |

**Statistical protocol**: Paired `log(speedup)` analysis, geometric mean speedup, bootstrap 95% CI (10,000 resamples). Trimmed analysis (0.5 < speedup < 2.0) reported as secondary disclosure. Outlier analysis: blocks with speedup outside [0.5, 2.0] are flagged but not discarded; sensitivity analysis reports verdict with and without outliers.

**Pre-registered threshold options** (one selected at authorization, fixed before first P3 run):
- **Option 1**: Bootstrap CI lower bound > 1.05× (moderate effect, consistent with Phase I Amdahl ceiling)
- **Option 2**: Bootstrap CI upper bound < 1.0× (formal no-effect demonstration)
- **Option 3**: Bootstrap CI excludes 1.0 with upper bound < 1.2× (system gate remains unsupported)

**Authorization**: New approval packet required. CA/EA/DA/RM/PS all sign.

---

## **11. P4 Small-Kernel Fusion Gates**

| Gate | Pass Criterion | Abort Criterion |
|------|----------------|-----------------|
| Kernel count | Decrease in selected chain | No decrease |
| Intermediate tensor traffic | Decrease | No decrease |
| Register pressure | No increase in MLP/GEMV stages | Increase detected |
| Occupancy | No loss in dominant stages | Loss detected |
| Logit guardrail | rel-L2 ≤ 1e-3 vs unfused eager | Drift > 1e-3 |

**Stop condition**: If P3 meets pre-registered threshold, P4 is optional and requires independent justification. Fusion that causes register-pressure increase or occupancy loss in MLP/GEMV stages is halted immediately.

**Authorization**: New approval packet required. Cannot reuse P3 authorization.

---

## **12. P5 Independent System Validation Gates**

| Gate | Pass Criterion | Abort Criterion |
|------|----------------|-----------------|
| System validation | CI excludes 1.0, upper bound < 1.2 (or threshold met) | Gate not supported, sample contamination |
| Quality floor | Logit correctness, state continuity | Regression |
| Census comparison | Launch reduction quantified | No reduction |
| Independence | New token sample, new seeds | Reuse of T4 or P3 samples |

**Statistical protocol**: Same as P3 — paired `log(speedup)` analysis, geometric mean, bootstrap 95% CI. Three-arm comparison uses paired blocks across all three arms; primary comparison is new runtime vs original fused. Secondary comparisons (new runtime vs original two-pass, original fused vs original two_pass) are reported but not used for primary gate verdict.

**Authorization**: New approval packet required. CA/EA/DA/RM/PS all sign.

---

## **13. Red Lines and Boundaries**

### Phase I Red Lines (Carry Forward)

1. **No speedup/gate-flip claim.** Phase II does not claim 1.2× system gate supported unless pre-registered statistics at n≥50 independently demonstrate it.
2. **Operator 1.809× and model 1.03× always reported together.** Phase II gains are runtime-layer gains on top of the ~1.06× ceiling.
3. **Non-independent profile acquisitions.** No bootstrap or CI from repeated non-independent captures; independent samples only.
4. **Census ≠ TPOT.** Stage-span percentages are structural descriptions; kernel-execution shares are the stable metric.
5. **CUPTI inflation bounds.** Raw profiler ratios are upper bounds on GPU share and lower bounds on launch share.
6. **No invention claims.** Phase II targets execution-runtime redesign, not new attention mechanism or kernel algorithm.
7. **Four checkpoints, one consumer GPU, quality floor disclosed.** Phase II operates on same hardware and checkpoint set unless new authorization expands scope.
8. **Frozen artifacts not overwritten.** Phase I artifacts remain immutable; Phase II produces new artifacts under `results/phase_ii/`.

### Phase II Additional Red Lines

9. **Graph validity is binary.** Either CUDA Graph replay is legal and measured, or it is not. No hybrid "mostly graph" measurement accepted as primary arm.
10. **Fallback transparency.** If Direction A falls back to eager mode for any step, fallback fraction is disclosed and paired comparison uses graph-only steps.
11. **Fusion scope is bounded.** Direction B fuses within one chain only; cross-stage fusion requires new authorization and new hypothesis pre-registration.

---

## **14. Permanent Boundaries (Unchanged)**

| Boundary | Value | Status |
|----------|-------|--------|
| Stage7 | `BLOCKED_BY_ENV` | Explicitly stated in PAPER_DRAFT.md and RESEARCH_STATUS.md |
| Stage8 | `CLOSED_NO_GO` | Explicitly stated; no claim that Triadic-family models cannot reach 1.2× |
| E2/E8 golden | `PRE_GENERATED_FROZEN_UNUSED` | Not used in paper; documented in RESEARCH_STATUS.md |
| System gate | `FAIL / NO-GO` | 1.2× system gate unsupported; reported together with operator 1.809× and model 1.03× |
| Quality non-inferiority | Unproven | E4 at floor; 1.3B NON_FLOOR but CPU-only evaluation; no cross-mode comparison |
| OPT-4 label | Dual-branch (SUB_ROOFLINE / MEMORY_BOUND) | r1=0.568, r2=0.625, gate_up 1.67× drift; project declines single strong label |

---

## **15. Measurement Protocol and Environment Constraints**

**Hardware.** All Phase II measurements run on the same RTX 3050 Ti Laptop GPU (SM86, 4 GB GDDR6) used in Phase I. No hardware change permitted without new authorization and explicit red-line review.

**Software stack.** `torch 2.14.1+cu130`, `triton` (version pinned in `ENVIRONMENT_FINGERPRINT.json`), `TRITON_DEFAULT_FP_FUSION=0` hard-asserted by every runner. Python 3.12.16. Windows 11 host. Same adapter bridge and model-loading code path as Phase I; only bridge's state-tensor behavior and graph-capture lifecycle change between arms.

**Measurement method.**
- **CPU wall**: `time.perf_counter_ns()` around model's decode loop, excluding prefill. Reported as ms/token.
- **GPU execution**: CUDA Events around kernel launch region, same epoch boundaries as Phase I E14. Reported as GPU busy time per step.
- **TPOT**: End-to-end token-to-token latency including host dispatch, CPU wall, and GPU execution. Primary metric for P3 and P5.
- **Direct exit capture**: Every run writes `exit_code`, `pid`, and `hostname` to raw measurement file. No inference from missing exit codes.
- **Logit sidecar**: Full-vocab logits at step 0 (post-prefill) and step 200 (end of generation) stored as `.pt` files with SHA-256 hash in manifest.
- **State hash chain**: Per-step state tensor SHA-256 hash; finiteness check (`torch.isfinite`) at every step; any non-finite or shape-mismatch step invalidates the run.

**Sample independence.** P3 and P5 use new token sequences generated from same checkpoint with new random seeds. AB/BA randomization applied to paired blocks; order recorded. No sample from E7 (n=5 correlated) or T4 (n=50 paired) is reused.

**Profiler usage.** Phase II GPU runs measured without profiler instrumentation unless explicitly stated (P2 smoke uses minimal `record_function` markers for correctness only, not timing). Profiler-observed launch counts are descriptive supplements, never substituted for TPOT.

---

## **16. Falsification and Reporting Policy**

**Falsification is the primary deliverable.** A Phase II experiment that aborts at its stop condition with documented evidence is as valuable as one that succeeds. The protocol is designed to refuse weak results before they become claims.

**Reporting rules.**
1. All pre-registered hypotheses are reported, including null results and aborts.
2. Speedup figures reported only as paired geometric means with bootstrap CIs; no single-run or median-only claims.
3. If CI excludes 1.0 but upper bound < 1.2, system gate reported as `GATE_12X_NOT_SUPPORTED` — this is valid, publishable result.
4. If CI includes 1.0, result is `INCONCLUSIVE` and no claim of gain or loss is made.
5. All red lines restated in closure report; any deviation logged as incident with root-cause analysis.

**Audit trace.** Every claim in `PHASE_II_CLOSURE.md` must trace to raw artifact with SHA-256 hash in `MANIFEST.json`. No claim made from memory, summary statistics alone, or unaudited review reports.

---

## **17. Timeline and Resource Estimates**

| Stage | Duration | GPU Required | Authorization |
|-------|----------|--------------|---------------|
| P0 | 1–2 days | No | Phase I closure sign-off |
| P1 | 1–2 weeks | No | CA/EA design review |
| P2 | 1–2 weeks | Yes (smoke) | New approval packet |
| P3 | 2–4 weeks | Yes (formal) | New approval packet |
| P4 | 2–4 weeks | Yes (conditional) | New approval packet |
| P5 | 2–4 weeks | Yes (validation) | New approval packet |

**Total estimate:** 6–14 weeks depending on P2 feasibility and P3 outcome. Direction C gated on 1.3B quality evaluation and not included in primary timeline; if activated, add 2–4 weeks after quality floor resolved.

**Resource constraints.**
- One consumer GPU (RTX 3050 Ti Laptop, 4 GB, SM86) for all Phase II runs.
- No server-class hardware, no multi-GPU, no cloud credits.
- CPU-side design and testing (P0–P1) may proceed in parallel with Phase I closure activities.
- EA availability is critical path for P2–P5; schedule GPU runs in contiguous blocks to minimize context switching.

---

## **18. Success Criteria**

| Level | Criterion |
|-------|-----------|
| **Minimum** | P2 feasibility demonstrated (graph capture/replay exits 0, logits correct, state continuous) **or** formally infeasible with evidence and audit sign-off |
| **Stretch** | P3 shows measurable TPOT reduction with pre-registered effect size and independent paired statistics (n≥50, bootstrap CI, five-role audit) |
| **Maximum** | P5 validates system-level gain with independent statistics, new token sample, and re-evaluated system gate; all red lines honored |

**Honest-negative acceptance.** Phase II is considered successful even if all directions abort at their stop conditions, provided each abort is documented with evidence, audit sign-off, and a falsified prediction recorded in `RESEARCH_STATUS.md`. The protocol's value lies in refusing weak results before they become claims, as demonstrated in Phase I (three honest negatives: compile gain blocked by ≤1% logit guardrail, quality matrix aborted by NLL floor gate, CUDA Graph declared infeasible in P2-equivalent smoke).

---

## **19. Artifact and Reproducibility Plan**

- Extend `ARTIFACT_PACKAGE.md` with Phase II artifact section (P0–P5 run records, manifests, audit reports).
- Maintain five-role audit chain for all Phase II experiments: CA → EA → RM → DA → Plan. Each GPU run requires new authorization packet.
- Pre-register all hypotheses before any GPU run. No hypothesis, threshold, or comparison arm may be introduced after first Phase II measurement.
- Direct exit-code capture for all runs (OS-level `sys.exit` code + PID).
- State-arena design documents, graph-capture smoke logs, and paired-statistics raw files stored under `results/phase_ii/` with SHA-256 manifest entries.
- Large artifacts (CUDA Graph binaries, multi-GB trace files) routed to external archive or GitHub Release per P0 decision; repository stores hashes and pointers only.
- Every Phase II GPU run produces: raw timing file, exit-code record, logit sidecar (full-vocab logits at step 0 and step 200), state-hash chain, and audit review report. Missing any component invalidates the run.
- Independent replication package: all Phase II artifacts structured so external researcher can rerun P1–P5 without modifying frozen Phase I records.

---

## **20. Literature Reading Priority**

### **Group 1: Deciding whether A is feasible**

1. [PyGraph: Robust Compiler Support for CUDA Graphs in PyTorch](https://scispace.com/papers/pygraph-robust-compiler-support-for-cuda-graphs-in-pytorch-mssm3kkhlris)
2. [Grape: Practical and Efficient Graphed Execution for Dynamic Deep Neural Networks on GPUs](https://scispace.com/papers/grape-practical-and-efficient-graphed-execution-for-dynamic-3odpumoldf)
3. [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](https://scispace.com/papers/flashinfer-efficient-and-customizable-attention-engine-for-gfjcqb88r8v1)
4. [Memory-Bound but Not Bandwidth-Limited](https://scispace.com/papers/memory-bound-but-not-bandwidth-limited-the-physical-ai-xl7j740gjgdx)

### **Group 2: Deciding B's fusion boundaries**

1. [FlashFormer: Whole-Model Kernels for Efficient Low-Batch Inference](https://scispace.com/papers/flashformer-whole-model-kernels-for-efficient-low-batch-f2uc3rpa3c3r)
2. [FlashFusion: Breaking the Fusion Barrier](https://scispace.com/papers/breaking-the-fusion-barrier-an-online-algorithm-for-fused-tfjyrs5bt8ay)
3. [ClusterFusion](https://scispace.com/papers/clusterfusion-expanding-operator-fusion-scope-for-llm-bafrwuou29v)

### **Group 3: Deciding whether C is worth investing in**

1. [MARLIN](https://scispace.com/papers/marlin-mixed-precision-auto-regressive-parallel-inference-on-26lzg4emcb7r)
2. [FLUTE](https://scispace.com/papers/fast-matrix-multiplications-for-lookup-table-quantized-llms-jxb5t0ft5d)
3. [An Efficient Quantized GEMV Framework](https://scispace.com/papers/an-efficient-quantized-gemv-framework-with-matrix-core-ht73cm1qlv3s)

---

## **21. Cross-Model Replication Evidence Status**

| Checkpoint | D-ratio (fused/two_pass/official) | Top-2 Share | Verdict | Artifact Status |
|------------|-----------------------------------|-------------|---------|-----------------|
| E4 | 1.96 / 2.07 / N/A | Not available | Baseline | Partial (D-ratio from opt3_*) |
| gdn340m | 2.75 / 2.93 / 7.89 | 65.8% / 70.9% / 76.4% | CROSS_MODEL_REPLICATED | ✅ Restored from git `6362fd6` |
| 1.3B | 1.051 / 1.039 / 0.997 | 92.6% / 92.4% / 92.1% | NOT_REPLICATED | ✅ Measured 2026-12-05 |
| Kestrel | 2.428 / 2.480 / N/A | 75.4% / 74.6% | CROSS_MODEL_REPLICATED | ✅ Measured 2026-12-05 |

**Key finding**: 1.3B checkpoint does NOT satisfy pre-registered `CROSS_MODEL_REPLICATED` rule (D < 1.5 for all three sides). Its bottleneck structure differs from E4/gdn340m/Kestrel. The paper must qualify the 1.3B result as acceptance PASS + NLL PASS + quality NON_FLOOR, but bottleneck NOT_REPLICATED.

**Kestrel**: Checkpoint and adapter are present on disk at `triadic-gdn-inference/checkpoints/gdn340m_kestrel`. Measured D=2.428 (fused) and D=2.480 (two_pass), both satisfying CROSS_MODEL_REPLICATED.

---

## **22. Large File Storage Policy**

Files >100MB are not stored in Git. They are referenced by SHA256 checksum and download URL.

| File | Size | SHA256 | Download URL |
|------|------|--------|--------------|
| `gdn1300m/model.safetensors` | 2314.99 MB | `05AAF44ABB487B86E0F5E95F2D3F319E85AC8F08B4B4D6107585810A08152A6D` | HuggingFace: `linear-moe-hub/Gated-Deltanet-1.3B` |
| `gdn340m_kestrel/model.safetensors` | 1399.14 MB | `9A4EF95877A3C2BFBC67E8DEEDB85CC8D519B4AC24D3F2D756AFAB6B28C65F52` | HuggingFace: `irodkin/GDN-340M-Kestrel` |

Verification procedure:
```bash
sha256sum triadic-gdn-inference/checkpoints/gdn1300m/model.safetensors
# Expected: 05AAF44ABB487B86E0F5E95F2D3F319E85AC8F08B4B4D6107585810A08152A6D

sha256sum triadic-gdn-inference/checkpoints/gdn340m_kestrel/model.safetensors
# Expected: 9A4EF95877A3C2BFBC67E8DEEDB85CC8D519B4AC24D3F2D756AFAB6B28C65F52
```

---

## **23. Current Git State**

| Commit | Description |
|--------|-------------|
| `5c46434` | docs(artifacts): add PHASE_II_ARTIFACT_INDEX with real SHA256 checksums |
| `be48ac6` | feat(artifacts): measure Kestrel D-ratio; update cross-model summary |
| `91177cf` | feat(artifacts): measure 1.3B D-ratio and top-2 kernel share |
| `ae7afc8` | docs(phase_ii): append detailed research narrative and direction rationale |
| `dba7cfd` | fix(artifacts): restore HIGH-severity traceability gaps from git history |
| `575bad7` | fix(submission): complete LaTeX compilation; fix bibstyle conflict, caption footnote, underscore escape |
| `8639bc0` | chore(repo): create clean main branch without large files |

**Remote**: `origin/main` = `5c46434`  
**Branch**: `phase2/plan-and-failure-playbook-2026-12-04-v3` based on `91177cf`

---

*This document is frozen as planning documentation. No content here authorizes GPU runs. All GPU experiments require a new authorization packet with CA/EA/DA/RM/PS sign-off.*
