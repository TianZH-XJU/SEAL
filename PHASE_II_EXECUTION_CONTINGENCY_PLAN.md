# SEAL Phase II — Execution Plan and Failure-Contingency Playbook

- Date: 2026-12-04
- Status: **planning addendum only; this document authorizes no code change, GPU run, benchmark, or quality evaluation**
- Target: RTX 3050 Ti Laptop GPU, 4 GB, SM86; Windows 11; pinned PyTorch/CUDA/triton-windows environment to be re-verified in P0
- Parent plan: PHASE_II_PLAN.md
- Baseline: main at dba7cfda1a0616f409a23636f819629343e500a6
- Plan branch: phase2/plan-and-failure-playbook-2026-12-04

> This file is an operational supplement to PHASE_II_PLAN.md. It makes the hypotheses, dependencies, decision gates, experiment contracts, recovery actions, and terminal outcomes explicit. It does not silently amend historical data, grant GPU permission, change the recurrence, or authorize merging into main.

---

## 0. Executive decision

### The bet

Phase I did not show that the recurrent kernel was the system bottleneck. It showed that the kernel can be made substantially faster in isolation, but that this local improvement is diluted by the rest of the decode step.

The next phase therefore makes three deliberately different bets, in priority order:

1. **A — Static-state, graph-safe decode runtime (primary).** Keep recurrent and convolution state at stable device addresses, update that state without rebinding tensors, and capture a legal fixed-shape decode-step graph. This targets CPU submission/dispatch overhead.
2. **B — Selective short-chain fusion (secondary).** Fuse one small, dependency-local kernel chain chosen from the measured execution topology. This targets actual GPU kernel count and intermediate materialization, not just CPU submission.
3. **C — Batch-1 GEMV / weight-streaming redesign (conditional).** Optimize the remaining matrix-vector-like paths through layout, packing, pipelining, and only later fused low-bit dequantization. This targets GPU execution cost, but only after the hardware bottleneck and quality prerequisites are demonstrated.

These are not three simultaneous implementation projects. They are separate interventions with different mechanisms and independent verdicts. The order prevents one intervention from hiding the effect or failure of another.

### Why these three—and why this order

The project evidence supports different levels of confidence:

- The recurrent named kernel contributes about 4.0–4.3% of TPOT. Even an infinitely fast recurrent kernel has an estimated model-level bound of only about 1.041–1.060×. More recurrent-kernel tuning is therefore not the Phase II route to a 1.2× system result.
- Host launch/dispatch is estimated at a lower-bound share of about 45–52% of decode wall. E15 directly supported a launch-bound interpretation in its tested configurations. This is the strongest actionable target, so A is first.
- The model executes about 1,347 kernels per step. Three repetitive small-kernel groups account for roughly 936 calls per step (short-convolution family 336, output-norm/projection family 336, gate family 264). This gives B a plausible opportunity to remove GPU nodes, not merely replay them.
- GEMV/GEMM-dominated families represent about 75–78% of in-situ GPU kernel execution. This is a large execution slice, but it does **not** prove that 75–78% of TPOT is DRAM weight streaming. E16 has only two measurements and crosses its classification threshold. C therefore has high potential but lower diagnostic certainty and must remain conditional.

Amdahl-style reasoning gives a useful bound for A. Let h be the measured host-side fraction and r the fraction of that host-side cost removed by graph replay. Under the simplifying assumption that the remaining GPU work and all other costs are unchanged:

    S = 1 / (1 - h*r)

With h in [0.45, 0.52], achieving 1.2× would require removing roughly 32–37% of the host-side cost. This is a **conditional requirement**, not a prediction that CUDA Graphs will deliver it. Graph replay can also lose due to copy/update overhead, capture limitations, or a target GPU whose kernel execution dominates more strongly.

### Non-goals

Phase II does not:
- invent or alter Triadic Linear Attention, Gated DeltaNet, delta-rule mathematics, gating, or the recurrent update equation;
- claim novelty for CUDA Graphs, operator fusion, mega-kernels, INT4 quantization, or GEMV optimization as general techniques;
- assume that CUDA Graphs reduce the number of GPU kernel nodes;
- label the GPU path memory-bound from the 75–78% execution share alone;
- treat an NLL non-floor result as proof of GPU fused/two-pass quality parity;
- use a local kernel or microbenchmark speedup as a system-level TPOT claim;
- weaken a correctness or statistical threshold after seeing results.

---

## 1. Phase I evidence contract and open issues

The following values are the working Phase I record. P0 must verify every value against its immutable raw artifact and current hash manifest before a new experiment is scheduled.

| Evidence | Working result | Permitted interpretation | Not permitted |
|---|---:|---|---|
| E6 isolated recurrent kernel | 56.32 µs fused vs 101.89 µs two-pass; 1.809× | Operator-level result on the tested shape/configuration | Claiming 1.809× end-to-end |
| E7 model TPOT | about 1.03× at L128 and L512 | Historical model-path observation | Treating the historical n=5 same-state trajectory as independent paired samples |
| E13 attribution | recurrent named kernels 4.0–4.3% TPOT; Amdahl cap 1.018–1.026× for the observed fused result; infinite-kernel cap 1.041–1.060× | Strong evidence that recurrent-only optimization cannot meet 1.2× | Claiming the entire model cannot meet 1.2× |
| E14 census | about 1,347 kernels/step; GEMV/GEMM families 75–78% of GPU kernel execution | Large GPU execution family worth measuring | Calling this 75–78% of TPOT or proven DRAM bandwidth time |
| E14 host accounting | host launch/dispatch lower bound about 45–52% TPOT | Strong motivation for A | Treating all host-side time as pure CUDA launch cost |
| E15 OPT-3 | 8/8 direct timings classify as launch-bound jointly | Supports the launch/dispatch intervention in the tested setup | Generalizing the ratio to all checkpoints or GPUs |
| E16 OPT-4 | n=2; r1=0.5683 sub-roofline, r2=0.6253 memory-bound; endpoint crossed under 1.67× gate_up drift | Mixed/unstable diagnostic signal | Strong single memory-bound label |
| E17 T4 | n=50 paired; L128 geo 1.0856 CI [1.0255,1.1577], L512 geo 1.0249 CI [0.9779,1.0823] | 1.2× gate not supported | Saying there was no possible useful improvement at all |
| E18 / E21 | E4 and GDN-340M quality checks affected by floor/near-random conditions | Quality evidence is limited and must be disclosed | Claiming model-quality non-inferiority |
| E22 | 1.3B checkpoint NLL=2.52, non-floor; accuracy n=200 | This checkpoint is not at the stated NLL floor | Claiming GPU fused/two-pass quality parity: that comparison used CPU reference paths |
| E23 | 340M-Kestrel fused/two-mode correctness, rel-L2 max 2.81e-6 | Additional correctness/compatibility evidence | Claiming it reproduces the same measured two-level bottleneck without its own census/OPT-3 evidence |
| Latest G1 1.3B bottleneck probe | D=1.051 fused, 1.039 two_pass, 0.997 official; top-2 share 92.6%, 92.4%, 92.1%; all NOT_REPLICATED | The 1.3B checkpoint has a different measured bottleneck profile under the preregistered D>1.5 rule | Generalizing the E4/GDN-340M launch-gap result to 1.3B |
| Kestrel bottleneck census status | D-ratio and top-2 share CANNOT_MEASURE because checkpoint/adapter are missing from disk | E23 remains correctness/adapter PASS only | Claiming Kestrel bottleneck replication |

### P0 discrepancies to resolve before P1

1. Reconcile PAPER_DRAFT.md, ARTIFACT_PACKAGE.md, RESEARCH_STATUS.md, PROJECT_STATUS.md, EXPERIMENT_LOG.md, and the per-experiment review files against E6–E23.
2. Verify E23's complete raw artifacts and make the artifact package index match the claims in the paper draft.
3. Reconcile the latest CROSS_MODEL_REPLICATION_SUMMARY.md and G1 replication artifacts. E4 and GDN-340M have full bottleneck-replication evidence; the 1.3B probe is NOT_REPLICATED (D=1.051 fused, 1.039 two_pass, 0.997 official despite top-2 shares around 92%); Kestrel is CANNOT_MEASURE because its checkpoint/adapter are missing from disk. Do not say all four checkpoints replicate the two-level bottleneck.
7. Audit timestamp provenance in the latest cross-model summary: its prose labels the update 2026-12-05 while the three 1.3B JSON records carry UTC creation times on 2026-12-04. Resolve the timezone/commit-date convention and retain the original timestamps; do not silently normalize them.
4. Check whether any older plan still describes Gate A, T3, T4, or GPU authorization as pending even though later records supersede it. Mark stale records as historical rather than silently editing their original meaning.
5. Confirm whether the 2026-12-01 broad GPU authorization recorded in PHASE_G_PLAN.md still covers each proposed new run and whether any later instruction has superseded it. This addendum itself expands no authorization.
6. Re-verify the current main SHA, working tree/branch status from the execution machine, GPU identity/VRAM, driver, Python, PyTorch, CUDA, Triton, tokenizer/checkpoint hashes, and all environment variables.

P0 is CPU/documentation work. Missing or inconsistent artifacts block new performance claims but do not require new GPU work.

---

## 2. Target architecture

### 2.1 Runtime structure

The intended runtime separates stable device execution from per-token host control.

    INITIALIZATION
      load model and immutable weights
      allocate stable per-layer recurrent-state buffers
      allocate stable per-layer convolution-history buffers
      allocate stable token/input/metadata/output buffers
      compile and warm up the fixed-shape decode path
      prove pointer and lifetime invariants
      capture the eligible decode-step DAG (if legal)

    EACH DECODE STEP
      host or sampler chooses the next token
      update the contents of the stable token-input buffer
      replay the captured decode-step graph
        embedding / input preparation
        per-layer projections and short convolution
        recurrent update and readout
        normalization / MLP / output path
        write logits/output staging buffer
      read logits needed for sampling
      sample / EOS / stop control outside the captured graph
      repeat

The graph contains a fixed operation topology for the selected shape bucket. Dynamic token values are data, not a reason to change captured kernel pointers. Any input transfer or host-side sampling cost remains part of the end-to-end measurement; it must not be hidden outside the timer.

### 2.2 State arena contract

The arena is a stable allocation plan, not a requirement that every tensor be packed into one giant allocation. A simpler per-layer allocation is acceptable if every graph-referenced address stays valid for the graph's entire lifetime.

Required regions:
- recurrent state for each layer, with explicit shape, dtype, stride, alignment, and owning layer;
- convolution history for each layer, with equivalent metadata;
- input token / position / scalar metadata buffers;
- intermediate adapter buffers whose addresses are graph arguments;
- logits or output staging buffers;
- optional scratch buffers required by reductions or kernels.

Invariants:
1. Each layer owns a non-overlapping state region unless an explicit alias is mathematically proven safe.
2. Buffer objects are allocated before capture and are not resized, replaced, reallocated, or rebound during replay.
3. Host code updates buffer **contents**, not the captured pointer identity.
4. State and convolution history are reset to a defined initial value before each independent measurement block.
5. The graph's lifetime cannot outlive any graph-referenced tensor or allocation.
6. Every buffer has a documented writer, reader, update point, and lifetime.
7. No hidden fallback silently switches to eager execution while a run is labelled “graph”.

### 2.3 In-place update is a hypothesis, not an assumption

A stable address does not automatically make in-place state mutation correct.

The kernel audit must establish whether the current recurrent and convolution kernels can read the complete old state before any write can affect another CTA's read. If blocks/CTAs can observe partially updated state, direct aliasing is unsafe even though the pointer is stable.

Allowed design choices:
- **Single-buffer in-place:** use only if the kernel's ownership and synchronization prove the update safe. Document the proof and test it.
- **Two-buffer ping-pong:** allocate two stable state buffers per layer. Capture graph A with read=S0/write=S1 and graph B with read=S1/write=S0. Alternate graph A/B by a host-side parity bit. The graph addresses remain fixed within each captured variant. Account for extra VRAM and any copy/commit operation.
- **Explicit copy-back:** use only if the copy is captured or scheduled legally and its cost is included. This may erase part of the graph benefit.

No dynamic pointer rebinding is accepted as a workaround unless a separate experiment proves its legality and measures its full cost.

### 2.4 Graph boundary and dynamic control

Capture only operations that can execute with stable arguments, compatible streams, legal memory lifetimes, and fixed launch configuration. Likely graph-external operations include token sampling, EOS/stop decisions, host logging, dynamic allocation, Python object mutation, and any unsupported synchronization.

A host-side update of a preallocated device input buffer may occur between replays. The transfer, event dependencies, and update cost must be measured. A fixed-shape graph does not mean the model can ignore dynamic token values; it means those values are fed through stable buffers.

If the model needs multiple legitimate shapes, define a bounded graph bucket set and account for:
- one graph per bucket or parity variant;
- graph memory and static workspace cost;
- dispatch policy and selection overhead;
- warmup and capture time;
- transition cost between graph variants.

The primary A experiment should start with the narrowest shape where the existing model already has a stable decode contract. Do not increase shape coverage until the minimal graph is correct.

---

## 3. Direction A — Static-state, graph-safe runtime

### Hypothesis A

The bridge's per-step state tensor rebinding can be removed without changing recurrent semantics. Stable state, input, and output buffers will permit a legal captured decode-step DAG and reduce the measured host dispatch path. This may improve TPOT, but it will not automatically reduce the number of GPU kernel nodes or weight bytes.

### Why A is first

- It addresses the largest directly measured actionable time pool: host dispatch / framework submission.
- E20's graph failure has a concrete suspected cause: the existing bridge changes state tensor binding each step. This is a specific lifecycle issue, not proof that CUDA Graphs are unusable.
- Static buffers and explicit ownership improve runtime correctness and reproducibility even if the final speedup is modest.
- It leaves the model math and weight precision unchanged, making causal interpretation cleaner than starting with quantization.

### P1 design deliverables — no GPU

1. Per-layer state inventory: names, shapes, strides, dtype, bytes, writer/readers, reset semantics.
2. Pointer-lifecycle diagram covering initialization, prefill, capture, replay, reset, exception, and teardown.
3. Aliasing decision: safe in-place, two-buffer ping-pong, or explicit copy-back, with a correctness argument.
4. Graph boundary table: captured operations, graph-external operations, stream/event dependencies, dynamic inputs, unsupported operations.
5. Memory budget including model weights, graph pools, state, convolution history, scratch, logits, and peak temporary allocations.
6. CPU tests for arena allocation, buffer ownership, reset, pointer stability, graph-variant parity, and no-resize/no-rebind behavior.
7. A rollback plan that restores the eager bridge without changing frozen kernels or Phase I outputs.

### P2 feasibility smoke — new task-specific run approval required

Minimal feasibility test, not a performance benchmark:
- short fixed-shape decode (for example L64) with a small smoke matrix;
- eager and graph arms receive the same prompt/input and the same initial state;
- direct process exit code and full error trace captured;
- verify capture/replay actually occurred; reject silent eager fallback;
- compare logits and every recurrent/conv state after each step or a documented sampling of steps;
- verify finite values, shape/stride/dtype, state continuity, and no cross-layer alias;
- replay at least 200 steps on a fixed sequence after the initial smoke has passed;
- record graph construction, memory overhead, capture errors, and replay errors separately.

Initial correctness gates:
- max relative logit error ≤ 1e-3 against the agreed eager/reference path;
- greedy token match 100% on the pre-registered smoke prompts;
- all state and convolution-history tensors finite;
- expected state count, shapes, strides, and stable addresses throughout replay;
- no fallback to eager inside the graph arm.

These are engineering gates, not evidence of model-level quality non-inferiority. Any tolerance change requires a new signed protocol before rerunning.

### P3 formal launch intervention

Only after P2 passes and a separate P3 authorization is recorded:
- Compare eager-fused baseline with graph-fused runtime under identical model, checkpoint, prompts, tokenizer, context, decode length, and environment.
- Run L128 and L512 as separate strata.
- Use new independent reset + prefill blocks. Do not reuse E7's same-state trajectory or E17/T4 samples.
- Randomize AB/BA order per pair; log seed, pair ID, prompt hash, prefill hash, mode order, state reset proof, PID, and exit code.
- Initial sample size: n=50 paired blocks per context. A single preregistered extension to n=100 maximum may be used if the n=50 confidence interval is inconclusive and the prewritten sequential rule says extension is worthwhile. No unlimited “run until significant”.
- Report paired log speedup, geometric mean, bootstrap 95% CI, p50 and p95 TPOT, CPU wall, GPU execution, device transfer/update time, sampling time, and memory peak separately.
- A separate descriptive profile may count kernels and identify top families; profiled timing does not replace production TPOT.

### A result classes and next actions

| P2/P3 outcome | Verdict | Immediate next action |
|---|---|---|
| Capture fails due to unstable state pointers | P2_CAPTURE_INFEASIBLE_POINTER | Inspect only pointer lifetimes and bridge rebinding; implement the minimal static-buffer fix in a new reviewed diff; one bounded retry. If still invalid, stop A and route to B design. |
| Capture fails due to allocation / allocator activity | P2_CAPTURE_INFEASIBLE_ALLOC | Move allocation and warmup before capture; reserve graph memory pool; remove runtime allocations from the captured region. One retry after audit. If memory budget fails, stop A. |
| Capture fails due to CPU scalar / host sync / unsupported operation | P2_CAPTURE_INFEASIBLE_HOST_OP | Move the specific control operation outside the graph or represent the scalar as stable device metadata if semantics allow. Re-audit dependencies. If graph boundary would omit essential model work, stop A rather than call partial execution “full graph”. |
| Capture fails due to dynamic shapes / graph breaks | P2_CAPTURE_INFEASIBLE_DYNAMIC | Determine whether a small bounded shape bucket is semantically valid. Capture one graph per necessary bucket only if the memory budget supports it. Otherwise retain eager path and stop A. |
| Capture passes but state or logits drift | P2_CORRECTNESS_FAIL | No performance run. Localize first divergence (input buffer, convolution history, recurrent state, graph replay, sampling boundary). Test ping-pong if aliasing is suspected. One minimal fix/re-audit cycle; otherwise rollback A. |
| Capture passes and correctness passes, but host time does not fall | A_MECHANISM_NOT_REALIZED | Inspect whether host updates, Python dispatch, copies, synchronization, or graph relaunch dominate. Do not tune graph internals blindly. If no removable host path remains, close A and proceed to B or measurement review. |

| TPOT CI lower bound ≥1.20× | A_SYSTEM_GATE_SUPPORTED | Stop adding speculative optimizations. Independently validate with a new checkpoint/context and a three-arm comparison before publication. B/C become optional ablations, not mandatory additions. |
| TPOT CI lower bound >1.0 and upper bound <1.20 | A_POSITIVE_BELOW_SYSTEM_GATE | Retain A if its complexity is justified; report a real positive effect but state that the 1.2× gate is not supported. Proceed to B only if residual small-kernel fan-out remains significant. |
| TPOT CI lower bound >1.0 but upper bound ≥1.20 | A_POSITIVE_TARGET_UNRESOLVED | The improvement is positive, but the 1.2× target is not yet resolved. Apply the single preregistered extension rule up to n=100; if the lower bound still remains below 1.20, report the target as unsupported. |
| TPOT CI includes 1.0 | A_EFFECT_INCONCLUSIVE | Apply the single preregistered extension rule up to n=100. If the CI still includes 1.0, stop and report uncertainty; do not extend indefinitely. Proceed to B only for a separately justified mechanistic question. |
| TPOT CI upper bound <1.0 | A_REGRESSION | Roll back A as a performance path. Preserve diagnostic data; identify whether replay overhead, update copies, graph size, or synchronization caused regression. Do not stack B on a broken A baseline. |
| OOM / device reset / unsafe memory pressure | A_RESOURCE_ABORT | Stop the run, preserve logs and partial artifacts, reset only after recording state. Recompute graph/state memory budget; shrink graph buckets or use ping-pong only if budget allows. If the device limit remains exceeded, close A for this hardware. |

A partial graph, a graph with hidden eager fallback, or a graph that leaves essential model work outside the timer is not a successful A result. If a deliberately selective graph is investigated later, preregister it as a different arm and report the graph coverage fraction.

---

## 4. Direction B — Selective short-chain fusion

### Hypothesis B

After A has reduced host submission where feasible, a small number of repeated, short producer-consumer chains may still impose avoidable GPU kernel nodes and intermediate tensor materializations. Fusing one suitable chain may reduce both GPU execution overhead and remaining host work.

### Candidate selection

The first candidates are based on E14's observed call counts:
- short-convolution-related chain: about 336 kernel calls per step;
- output normalization/projection-related chain: about 336 calls per step;
- gate-related chain: about 264 calls per step.

These are **candidate families**, not an instruction to fuse each entire family. P0/P4 must inspect the real call graph and kernel boundaries. Choose one chain using:
1. actual launch count and median kernel duration;
2. evidence that producer/consumer dependencies are local and deterministic;
3. intermediate bytes eliminated;
4. expected register/shared-memory footprint;
5. whether the fused implementation is feasible in Triton on SM86;
6. how cleanly the fused chain can be compared with its original counterpart.

The selection rule is fixed before timing. Do not choose the chain after seeing which prototype is fastest.

### Scope

Permitted first experiment:
- one chain;
- one local dependency region;
- pointwise/normalization/activation/epilogue work where fusion has a defensible dataflow;
- no recurrence equation change;
- no change to model weights/precision;
- no fusion across heterogeneous large GEMV/GEMM boundaries;
- no whole-model persistent kernel.

Graph and fusion solve different costs:
- A replays a recorded DAG and reduces CPU submission work.
- B removes some nodes from that DAG and may avoid intermediate global-memory traffic.
- Therefore, report eager-unfused, graph-unfused, eager-fused, and—only after both stand alone—graph-fused as distinct arms.

### B gates

Correctness:
- rel-L2 ≤ 1e-3 for the agreed output/logit comparison;
- exact expected tensor shapes/strides and finite outputs;
- no state/conv-history semantic change;
- compare with the original unfused path on identical inputs.

Kernel/resource:
- kernel count for the selected chain falls as intended;
- intermediate materialization/bytes are counted with a clear denominator;
- no local-memory spills newly appear;
- register count, shared-memory usage, occupancy/residency are recorded where tooling supports them;
- pre-register an acceptable regression bound for adjacent GEMV/GEMM families (recommended initial guardrail: no greater than 5% regression in the matched isolated family; adjust only before measurement and justify from noise/measurement precision).

System:
- one independent chain microbenchmark is diagnostic only;
- full-model paired TPOT remains the decisive endpoint;
- use new paired blocks; do not recycle P3 samples for B's confirmatory result.

### B outcome matrix

| Outcome | Verdict | Immediate next action |
|---|---|---|
| Chain boundaries or tensor dependencies are not understood | B_TOPOLOGY_BLOCKED | Return to static call-graph inspection and artifact tracing. Do not implement speculative fusion. |
| Triton compilation or SM86 code generation fails | B_COMPILE_FAIL | Reduce to the smallest legal subchain and test compile-only/CPU-shape contracts. One bounded attempt; otherwise stop B and record portability limit. |
| Correctness drift or state/conv mismatch | B_CORRECTNESS_FAIL | No performance run. Bisect the fused expression and restore original chain. One reviewed fix cycle; otherwise rollback. |
| Fusion reduces node count and local time, but no TPOT change | B_LOCAL_ONLY | Report the result as local-only. Check whether chain execution is masked by GEMV or host work; stop broad fusion and move to C diagnostics if justified. |
| Fusion has no isolated gain and no reduced intermediate traffic | B_NO_MECHANISM | Stop this chain; do not spend time on further tile sweeps. Consider one alternate chain only if E14 topology predicts a materially better candidate. |
| Fusion helps TPOT but CI does not exclude 1.0 | B_INCONCLUSIVE | Apply the prewritten sample extension once, to the maximum sample size. If still uncertain, retain as an exploratory negative/inconclusive result, not a speedup claim. |
| Fusion has reproducible positive TPOT but lower CI <1.2 | B_POSITIVE_BELOW_GATE | Keep only if complexity and maintenance costs are justified; system gate remains unsupported. Combine with A only in a separate factorial validation. |
| Fusion causes spills, occupancy loss, or adjacent GEMV slowdown | B_RESOURCE_REGRESSION | Roll back. Do not expand fusion scope. If resource cost is localized, test a smaller epilogue-only boundary only under a new review. |
| A and B each help alone but A+B is slower | AB_NEGATIVE_INTERACTION | Retain whichever single intervention has the best stable TPOT. Profile overlap/copy/synchronization and graph size once; do not force the combination. |
| A+B exceeds the target with independent CI | AB_SYSTEM_GATE_SUPPORTED | Freeze the combined runtime and conduct independent system validation. C is no longer required for the system claim. |

---

## 5. Direction C — Batch-1 GEMV and weight-streaming redesign

### Hypothesis C

A subset of the remaining model latency may be reducible by making the dominant batch-1 matrix paths more efficient at moving and consuming weights. Plausible mechanisms include better weight layout/packing, a more suitable output/K tile, load/compute pipelining, grouped work scheduling, and eventually on-the-fly dequantization inside the matrix kernel.

C is deliberately last because the current evidence does not establish a single memory-bound diagnosis, and because quantization introduces numerical-quality risk.

The latest 1.3B G1 probe is a useful contrasting case: top-2 kernel share is about 92%, but D is only about 1.0 and the preregistered verdict is NOT_REPLICATED. This points to a different measured execution profile from E4/GDN-340M and makes 1.3B worth considering as a C diagnostic checkpoint. It still does not prove DRAM-bandwidth limitation: top-2 share is a kernel-execution composition, not a byte-traffic or bandwidth-utilization measurement.

### C entry gates

All of the following must be true before a quantization or packed-weight implementation begins:

1. Repeated family-level characterization (recommended n≥30 paired/replicated measurements or the stricter sample count justified by the measured variance) identifies stable, reproducible target families.
2. E16's n=2 ambiguity is resolved or the claim is explicitly kept as mixed/unknown; one family must not be selected because of a single favorable run.
3. The measurement distinguishes bytes, device execution, host/dispatch, cache effects, and arithmetic intensity. Do not infer DRAM traffic only from nominal parameter bytes.
4. A non-floor checkpoint is evaluated through the actual GPU fused and GPU two-pass paths using identical tokens and data. E22's NLL=2.52 is useful evidence that the checkpoint is not at the floor, but the CPU-reference-only mode comparison does not establish GPU-path quality parity.
5. Before low-bit measurements, register the quality metrics, evaluation set, minimum sample size, confidence method, non-inferiority margin, and abort rules. These cannot be chosen after observing quantized results.
6. Ensure the checkpoint and runtime fit the 4-GB device with a documented headroom budget. An OOM path is not a valid speed result.

### C diagnostic sequence

Do not jump straight to INT4. Use this sequence:

**C0 — Family-level baseline**
- identify exact linear layers and shapes from checkpoint/model metadata;
- measure batch-1 latency for each family and matched in-model contribution;
- collect actual weight bytes, scale/bias bytes, activation/output bytes, kernel count, and execution time;
- separately report CUDA Event and CPU wall timing;
- include unprofiled production timings and a separate diagnostic profile;
- check whether the family is limited by host launch, low SM occupancy, cache behavior, arithmetic, or memory movement.

**C1 — FP16/BF16 layout and scheduling**
- test only layout/tiling/prefetch changes that preserve weight values and computation semantics;
- use an offline-packed copy only if repacking cost and storage are counted separately from steady-state decode;
- preserve original weights and allow exact rollback;
- retune tile shape, warp count, and pipeline depth for SM86 rather than copying A10/A100 configurations.

**C2 — Fused weight decode only if C1 evidence supports it**
- if weights are compressed, dequantize in registers/on-chip and consume directly in GEMV/GEMM;
- do not create a full dequantized weight tensor as an intermediate;
- benchmark scale/metadata loads, unpacking instructions, register pressure, occupancy, and end-to-end TPOT;
- test a small bit-width ladder (for example INT8 before INT4) only if the quality gate is met.

**C3 — End-to-end quality and speed**
- compare the original GPU BF16 path with the optimized packed/quantized GPU path;
- evaluate logits/state parity and downstream language metrics;
- separate model-size/memory-fit benefit from speed benefit;
- require independent paired TPOT blocks before making a system claim.

### C outcome matrix

| Outcome | Verdict | Immediate next action |
|---|---|---|
| Repeated measurements do not support bandwidth/weight-streaming as the limiting factor | C_BOUND_NOT_CONFIRMED | Stop quantization. Return to host/dispatch, occupancy, synchronization, and model-stage attribution. Keep 75–78% as an execution-family share only. |
| Matrix family is launch-bound rather than data-movement-bound | C_LAUNCH_BOUND | Do not quantize that family. Evaluate whether A or B can remove its submission/node overhead. |
| Matrix family has low utilization due to too few tiles/SMs | C_PARALLELISM_LIMITED | Test bounded tile partitioning or split-K/grouping with output reduction measured; reject if reduction overhead cancels the gain. |
| FP16/BF16 layout/pipeline improves isolated family but not TPOT | C_LOCAL_ONLY | Preserve as a kernel result only if useful; do not expand quantization. Investigate whether the family dominates the measured unprofiled TPOT. |
| Packed/quantized kernel is slower because unpack/dequant dominates | C_DEQUANT_REGRESSION | Revert to original precision. One alternative layout/group-size trial is allowed only if instruction analysis points to a specific fix; otherwise stop C. |
| Quantized path fails NLL/task-quality non-inferiority | C_QUALITY_FAIL | Abort that precision/configuration; do not trade away quality to claim latency. Move back to BF16 layout/pipeline optimization. |
| Quantization fits memory but has no statistically supported TPOT gain | C_NO_SYSTEM_GAIN | Report memory compression separately, retain BF16 as default runtime, and stop performance work on that format. |
| Optimized path OOMs or exceeds the approved VRAM ceiling | C_RESOURCE_ABORT | Stop, record peak and allocation timeline, reduce scope only if a valid deployment configuration remains; otherwise close C on this device. |
| Kernel and quality gates pass, but CI is inconclusive | C_INCONCLUSIVE | Use only the one pre-registered sample extension. If still inconclusive, do not claim a gain. |
| Kernel, quality, and independent TPOT gates pass | C_SYSTEM_GAIN_CONFIRMED | Integrate as a separate optional precision/backend path, keep BF16 fallback, and validate on a second checkpoint before generalizing. |

### Why MARLIN and FLUTE are precedents, not a solution

MARLIN demonstrates Ampere-oriented INT4 packing, fused register-level dequantization, asynchronous cp.async load/compute pipelining, and batch-1 inference gains on A10/RTX 3090/A6000/A100-class hardware. Its tile shapes, resource assumptions, quality changes, and speedups cannot be carried over as expected RTX 3050 Ti results.

FLUTE demonstrates lookup-table quantized low-batch matrix multiplication with offline repacking, fused on-chip dequantization, and finer-grained work distribution. Its A6000/A100 evidence makes it relevant to Ampere-like hardware, but it is not a drop-in replacement for an arbitrary FP16 GEMV, and its LUT metadata/lookup cost must be measured.

The 2026 batch-1 decode study “Memory-Bound but Not Bandwidth-Limited” is an important warning: the reported graph effect differs substantially between H100 and L4, and nominal low-bit formats have very different latency depending on the runtime/kernel path. It is evidence to measure our target, not a prediction for it.

---

## 6. Cross-direction integration and factorial validation

Never implement A, B, and C together and then attribute the final result to all three.

### Standalone sequence

1. Freeze baseline.
2. Validate A independently.
3. Validate B independently against both eager and graph baselines where possible.
4. Validate C independently only after C's entry gates.
5. Combine only components that passed their own correctness and local-mechanism gates.

### Required arms for A/B interaction

At minimum, when both are viable:

| Arm | Runtime | Chain |
|---|---|---|
| 00 | eager | unfused |
| 10 | graph | unfused |
| 01 | eager | selected chain fused |
| 11 | graph | selected chain fused |

The interaction is informative: if 01 helps but 11 does not, Graph may already have removed much of the host cost and the remaining node reduction may be too small; alternatively, the graph may amplify buffer, synchronization, or kernel-resource costs. Report main effects and the interaction; do not choose only the best cell without showing all arms.

C should be a separate factor/backend comparison after A/B are frozen. Do not combine a new quantized GEMV with a graph or fusion change in the first C experiment.

### Final independent system validation

For any positive candidate:
- new prompts and independent reset/prefill blocks;
- baseline two-pass, baseline fused, and the new runtime/path measured on the same host/GPU/checkpoint;
- paired three-arm blocks, randomized ordering;
- at least n=50 paired blocks per context as the initial confirmatory plan, with one pre-registered maximum extension;
- same output lengths, tokenizer, environment, clock/power policy, and memory condition;
- paired log speedup and bootstrap 95% CI;
- p50/p95 TPOT, CPU wall, GPU execution, graph/update overhead, peak VRAM, and quality guardrails reported;
- no E7 or E17 samples reused.

A 1.2× gate is supported only if the confirmatory lower 95% confidence bound is at least 1.20×. A result can be a real positive optimization and still fail the 1.2× target.

---

## 7. Global experiment contract

Every experiment needs a machine-readable run record with at least:

- schema version, unique run_id, timestamp, branch/commit SHA, dirty status;
- exact checkpoint/tokenizer revisions and SHA256 hashes;
- GPU name, compute capability, VRAM, driver/runtime, OS, Python, PyTorch, Triton versions;
- all precision flags, including TRITON_DEFAULT_FP_FUSION and TF32 setting;
- batch, context, decode steps, prompts/tokens hash, random seed, arm/mode, AB/BA order;
- initial state reset confirmation and state/conv history snapshots outside the timed interval;
- graph identity, graph coverage, fallback count/fraction, capture/replay status;
- start PID, end PID, direct OS exit code, command, stdout/stderr log path;
- correctness outputs: finite flags, output/logit errors, state errors, greedy match, per-layer shapes;
- timing layers: wall TPOT, CPU-side orchestration, device execution, transfers, sampling; do not add unlike timing intervals;
- peak memory and abort reason;
- input, output, log, and manifest hashes.

### Sampling and timing

- Use fixed, documented warmup and synchronization.
- Pair arms on identical prompts and input sequence; each pair has an independent reset/prefill.
- Randomize AB/BA order; ensure thermal/frequency drift is recorded.
- Do not use CUPTI/profiler-instrumented wall time as the primary TPOT.
- Profile only in a separate diagnostic run, and label the profiler's overhead.
- Report p50 and p95; do not select mean or median after seeing which looks favorable.
- Preserve all valid samples and flag outliers; do not silently trim.
- If an arm fails, mark that pair/run invalid with an explicit reason; never replace it without a new run_id.
- A transient retry must be bounded and logged. Two consecutive failures of the same type trigger a stop and investigation, not automatic retry loops.
- A nonzero exit, OOM, device reset, non-finite state, hash drift, or correctness failure aborts that run.

### Frozen artifacts

Phase I data, golden files, model checkpoints, tokenizer revisions, and prior statistical records remain immutable. Phase II outputs use a new directory and unique run identifiers. No in-place overwrite, no reconstructed exit codes, and no post-hoc filling of missing metadata.

---

## 8. Required audit process

The execution owner/main process performs implementation, CPU tests, Smoke tests, and approved experiments. The four named agents are auditors only and must be invoked in this exact order after each task milestone:

1. **CA — Code Auditor:** inspect the proposed diff, state/math invariants, pointer lifetime, scope, tests, and rollback.
2. **RM — Runtime & Experiment Monitor:** review run safety, process/VRAM/time/log state, environment fingerprint, direct exit capture, and stop/abort rules. RM does not implement the optimization.
3. **EA — Experiment Results Auditor:** independently inspect Smoke or formal outputs, correctness, sample contract, raw data, and statistical calculations. EA does not run the experiment.
4. **DA — Mainline Deviation Auditor:** check whether the task, code, claims, or next step deviated from the approved mainline and whether frozen evidence or red lines were violated.

The main process must not describe an audit agent as an executor.

### Mandatory closure for every code or experiment task

Plan and authorization check → CA pre-audit → minimal implementation by executor → Smoke test → RM monitor record → CA diff/post-audit → EA Smoke sign-off → task-specific run approval → formal run with RM monitoring → EA result audit → DA deviation audit → written next-step decision.

If a task has no code change or no GPU run, the relevant stage is explicitly marked N/A with a reason. The four audits still record their status for the task. No stage is silently skipped.

Before each new GPU run, verify the current user authorization and task-specific approval in the current repository records. This document grants no new permission.

---

## 9. Complete contingency tree

### If P0 cannot freeze evidence

- Missing artifact: search local archive and workflow artifact stores; do not re-run the GPU test just to recreate a missing historical file unless separately approved and clearly marked as a reproduction, not the original.
- Hash mismatch: freeze the item, identify all copies and their provenance, and quarantine the mismatched file.
- E23 not fully indexed: add only verified artifact links/hashes and mark unavailable items explicitly.
- Stale documents disagree: write a current status note with source-of-truth precedence; retain historical documents as dated records.
- Cannot resolve authorization scope: stop at documentation/design. Do not infer permission from an old plan.

### If A fails

- Pointer/lifetime issue: static-state fix, one bounded retry.
- Aliasing issue: ping-pong buffers or copy-back; re-budget memory and re-test correctness before performance.
- CPU sync or dynamic branch: graph boundary or bounded shape bucket; if required model work cannot be captured, stop A.
- Graph memory issue: reduce the number of graph variants or scratch footprint; do not exceed approved VRAM ceiling.
- Correctness issue: isolate input/state/conv/sampling mismatch; no timing until corrected.
- No TPOT result: if host time was not actually removed, stop A; if host time fell but GPU dominates, transition to B/C diagnostics.
- Regression: rollback and preserve evidence.
- Positive but below 1.2×: keep only if worth the added runtime complexity, then continue with B as an independent experiment.

### If B fails

- Dependency ambiguity: stop coding and improve the topology map.
- Compiler/codegen failure: shrink to a single local operation boundary once; otherwise stop.
- Correctness drift: rollback, no timing.
- Spills or adjacent GEMV slowdown: reduce fusion scope once or abandon.
- Local gain without TPOT gain: record local result and stop broad fusion.
- A+B interaction negative: keep the best standalone arm; do not force a combined runtime.

### If C fails

- Weight bandwidth not confirmed: no quantization project; re-examine launch, occupancy, cache, arithmetic, or synchronization.
- Packed kernel slower: preserve BF16; one targeted layout alternative only if counters support it.
- Quality regression: abort that precision level; revert to BF16.
- NLL/task floor: the quality experiment is inconclusive, not a pass; find a non-floor valid checkpoint or stop the quality-dependent branch.
- VRAM pressure: stop rather than moving hidden allocations or excluding overhead from the metric.
- Local kernel speedup without TPOT change: report local-only and stop the backend expansion.
- Positive speed and quality: independent system validation before integration or publication.

### If all three are negative or infeasible

This is not a reason to loop indefinitely or to relax the gates.

1. Close A/B/C with the exact mechanism-level negative result and audit evidence.
2. Keep the system-level 1.2× result as unsupported.
3. Write a negative-result/mechanism paper centered on the measured dilution, launch-bound execution, and the limits of low-batch optimization on the tested 4-GB SM86 setup.
4. If there is a scientifically meaningful next question, open a **separate Phase III proposal** on recurrent-state representation changes (for example, checkpoint-plus-update-log approaches such as ReplaySSM or DeltaLog). This changes the state representation/update schedule, unlike Phase II's stable-address runtime; it needs separate mathematical equivalence, numerical stability, quality, and GPU authorization.
5. If the Phase III hypothesis is not strong enough, stop the optimization track and finish reproducibility/artifact release. Do not turn a failed Phase II into an unbounded research queue.

---

## 10. Decision table for project continuation

| Overall state | What can be claimed | Next phase |
|---|---|---|
| A passes correctness and meets 1.2× CI gate | Runtime-level system improvement within tested checkpoint/hardware/context | Independent replication; freeze A; optional B/C |
| A positive below gate | Graph-safe runtime and bounded TPOT benefit, no 1.2× support | B if residual small-kernel chain evidence remains |
| A infeasible, B succeeds | Selective fusion improves the measured chain/system, within the tested scope | Independent replication; optionally investigate graph only if new capture design is justified |
| A/B fail, C meets quality and system gates | Weight execution backend helps within tested precision/model/hardware | Independent replication and quality review |
| A/B/C all local-only | Operator improvements do not propagate to TPOT in the measured setting | Stop optimization; write mechanism/negative-result account |
| Results remain statistically inconclusive at max n | No confirmed positive or negative effect at that resolution | Report uncertainty and close; do not keep sampling |
| Any correctness/quality failure persists after one bounded fix cycle | Optimization not accepted | Roll back and close that candidate |
| All directions fail or are resource-infeasible | No Phase II intervention validated | Phase III proposal or project closure; no silent expansion |

---

## 11. Related work and novelty boundaries

The following full-text reviews were completed for this plan's literature synthesis. They provide mechanisms and constraints, not evidence that the same speedups transfer to RTX 3050 Ti.

### A — Graphs, buffers, and recurrent state

- **PyGraph** [Gho25] shows that CUDA Graph parameters, including addresses, are captured by value; it explores static placeholders, pointer indirection, compiler-side capture-eligibility changes, and selective graph deployment. Its own analysis shows graphs can regress and input mutation remains a capture blocker in the described path. It does not establish graph-safe recurrent state updates on SM86.
- **FlashInfer** [Ye25b] keeps graph-captured addresses and launch grids stable while updating metadata in fixed workspaces. Its CPU planning step remains outside the graph. This is a useful static-workspace precedent, but it solves dynamic KV-cache scheduling, not recurrent-state mutation.
- **Execution-State Capsules** [Su26d] is the closest state-lifecycle precedent found: graph-bound buffers include KV, recurrent, and convolution state. Its main evaluated operation is snapshot/restore/fork/rollback and TTFT/restore latency on RTX 5090, Jetson Thor, and DGX Spark—not recurrent decode TPOT on SM86.
- **Memory-Bound but Not Bandwidth-Limited** [Che26af] shows GPU-dependent CUDA Graph outcomes in batch-1 decode (for one reported cell, 1.259× on H100 versus 1.028× on L4). This supports measuring the target GPU instead of assuming a universal graph gain.

### B — Fusion and persistent execution

- **FlashFormer** [Nru25] is a whole-model, batch-1 kernel precedent with shared-memory pipelines and cross-layer synchronization on H100. Its Hopper-oriented implementation and resource limits argue for smaller local fusion experiments on SM86.
- **MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs** [Che25d] is a strong systems precedent for persistent task-graph execution, event scheduling, and inter-operator pipelining. It targets A100/H100/B200 and a CUDA/Linux compiler/runtime stack; it is not a drop-in Windows/Triton/SM86 backend.
- **ClusterFusion** [Luo25b] fuses QKV projection, attention, and output projection using Hopper thread-block clusters and distributed shared memory. Those specific cross-block primitives do not transfer directly to SM86. Only its general motivation for local fusion/intermediate elimination carries across.

### C — Weight movement and low-batch GEMV

- **MARLIN** [Fra24] provides Ampere-relevant INT4 packing, fused dequantization, and asynchronous load/compute pipelining. It requires target-specific tile/resource retuning and does not guarantee quality-neutral speed on this model.
- **FLUTE** [Guo24b] combines offline packing, lookup-table dequantization, and low-batch matrix kernels. It is relevant to an Ampere GPU but is not a generic FP16 GEMV replacement.
- **Memory-Bound but Not Bandwidth-Limited** [Che26af] shows quantized runtime paths can differ substantially because dequantization and kernel choices matter. Its 7–8B configurations do not establish fit or performance on a 4-GB GPU.

### Separate Phase III novelty risk

- **ReplaySSM** [Lio26] caches recent SSM inputs/updates with a checkpoint and periodic flush; its larger gains occur at high batch sizes, while batch-1 results are near or below parity in the reviewed experiments.
- **DeltaLog** [Lin26d] defers dense recurrent-state materialization using a base plus update log and append/merge graph variants; its reported experiments use RTX 4090/H200 and batch sizes 64–512.

These two works are not Phase II A: they alter state representation/update schedule rather than only stabilizing addresses for dense state. They are important prior art and a possible separate Phase III question, not a hidden fallback inside this plan.

**Literature audit status:** 11 papers above were read at full-text level for this plan. A broader Undermind search contains 137 surfaced records, but the entire result set has not been read in full. Any further paper used for a submission must have its version, metadata, venue, and claims re-verified.

---

## 12. Publication and claim rules

A successful Phase II result should be framed as a systems/runtime co-design result, not as a new attention architecture.

Permitted claim templates:
- “On the evaluated RTX 3050 Ti SM86 setup, stable-state graph replay reduced the measured host submission component by X and TPOT by Y, with paired 95% CI …”
- “Selective fusion of the measured short chain removed N GPU nodes and changed model TPOT by …”
- “The tested packed GEMV backend changed the selected family latency and full-model TPOT by … while satisfying the preregistered quality margin …”
- “The intervention did not meet the 1.2× target, but the experiment bounds its benefit under the evaluated conditions.”

Forbidden claim templates:
- “CUDA Graphs are universally faster.”
- “The entire decode path is DRAM-bound” based only on the E14 family share or E16 n=2.
- “The four checkpoints reproduce the same bottleneck” without matching per-checkpoint census and direct timing.
- “NLL non-floor means fused and two-pass quality parity.”
- “A kernel speedup proves an end-to-end speedup.”
- “No result means the technique is impossible on all hardware.”

---

## 13. Phase II final deliverables

The phase is complete only when these files exist and are hash-indexed:

1. Current evidence/authorization reconciliation and Phase I artifact hash manifest.
2. State arena design, lifecycle diagram, pointer/alias proof, and CPU tests.
3. P2 capture feasibility report, including failure reason if infeasible.
4. P3 graph/eager paired TPOT report and raw data, if authorized/executed.
5. B selected-chain topology, fused/unfused correctness and resource report, if attempted.
6. C family-level GEMV characterization, packed-kernel report, and quality assessment, if its prerequisites are met.
7. A/B factorial and/or C independent system validation report, only for candidates that passed standalone gates.
8. Four-agent audit reports in the required order, with N/A explanations where applicable.
9. Updated claim-evidence table and a closure memo with a clear positive, negative, or inconclusive verdict.
10. A paper draft whose claims match the verified evidence and whose limitations disclose the single-GPU/single-OS/single-hardware-family scope.

---

## 14. Immediate next action

**Next task is P0 evidence and authorization reconciliation, followed by P1 static-state design.** Both are documentation/static-analysis tasks and require no GPU.

Do not start P2 capture, P3 TPOT, B fusion, or C GEMV experiments until the current task-specific authorization is confirmed, the exact change/run proposal is reviewed, the smoke protocol is frozen, and the required audits are recorded.

*End of Phase II execution and contingency playbook.*
