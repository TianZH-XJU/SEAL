# Phase III — Cross-Model Full-Pipeline Runtime Validation

**Status**: GDN-340M WP0–WP5 complete (v6, five-role SIGN), WP6 v2 full matrix complete (exploratory); Kestrel WP7 WP0–WP5 gate candidate 2.782x [2.748, 2.817], five-role review pending, Kestrel WP6 pending.  
**Baseline**: `TianZH-XJU/SEAL` main / `v1.9` at `ba7ef977240872fb49882d55ab48106b2dae6850`  
**Scope**: real-checkpoint D=256 runtime port and four-arm full-pipeline comparison, starting with GDN-340M, then Kestrel.  
**Non-goal**: making the E4 number larger, or claiming cross-model generality before a real checkpoint passes the same protocol.

---

## 1. Decision

The next phase should test whether the P6 v5 runtime design transfers to another real checkpoint:

- fixed-address recurrent state arena;
- fixed device token input;
- fused short-convolution;
- CUDA Graph replay;
- aligned prompt/decode protocol;
- the same four-arm comparison and correctness gates.

Order:

1. **GDN-340M** — real D=256, H=4, E=1, conv_size=4, qkv width 3072.
2. **Kestrel** — same D=256/E=1 geometry, tied embeddings, independent checkpoint provenance.
3. **1.3B is not the first target**: `use_short_conv=false`, different width/convolution configuration, not a clean port of the P4/P6 path.

The decision rule is unchanged: `SYSTEM_GATE_SUPPORTED` requires the pre-registered 95% CI lower bound of the primary speedup to exceed 1.2x **and** Graph-vs-matched-eager correctness to pass. A result below 1.2x is a valid result and must not be tuned post hoc on confirmatory seeds.

---

## 2. What is closed and what is not

### 2.1 Closed: P6 v5 on E4

P6 v5 is accepted in its stated scope:

- E4 383M, RTX 3050 Ti Laptop 4GB, batch=1, BF16;
- aligned protocol: prefill 127 tokens, feed the 128th prompt token as the first decode input exactly once, 16 greedy decode steps;
- 50 disjoint seeds `20264302–20264351`;
- graph+fused-conv vs two-pass: **4.774x [4.603, 4.940]**;
- graph layer: **4.336x [4.163, 4.501]**;
- conv layer: **1.058x [1.042, 1.075]**;
- fused-only: 1.041x [1.025, 1.056], below the 1.2x gate;
- Graph-vs-fused-conv eager: 50/50 tokens, state-digest chains, first-logit SHA;
- full-state: 5/5 seeds at steps 1/2/4/8/16, full logits and 24-layer S/conv_hist, SHA equal and rel-L2/max-abs 0.0;
- baseline-vs-optimized disclosure: first-step top-1 50/50; token agreement 49/50 exact, one seed 8/16 (min 0.5); 8/50 nonzero first-step logit rel-L2, max about 1.01e-2.

This is a single-checkpoint, single-GPU, steady-state decode result. It is not a cross-model, cold-start, long-sequence, or quality-preserving claim.

### 2.2 Not closed

- Graph+fused-conv runtime on a real D=256 checkpoint.
- Fair four-arm comparison on that checkpoint.
- Full-request and cold-start behavior.
- Graph capture amortization / break-even.
- Long-context and long-decode behavior.
- Kestrel replication.
- Residual harness hygiene (fail-closed state evidence, real exit codes, full-state metadata, hash-mode labeling).

---

## 3. Technical baseline

### 3.1 GDN-340M geometry

| Parameter | Value |
|---|---|
| hidden_size | 1024 |
| heads | 4 |
| head_dim | 256 |
| layers | 24 |
| E (second_key_dim) | 1 |
| conv_size | 4 |
| use_short_conv | true |
| qkv width | 3072 |
| K / V | 256 / 256 |
| vocabulary | 32,000 |

This is a real checkpoint geometry, not a synthetic width probe.

### 3.2 State arena

`StaticStateArena` already accepts `H/E/K/V/C/conv_size`, state dtype and conv dtype, and checks both Python object identity and CUDA `data_ptr()` stability. It can be reused.

GDN-340M per-layer recurrent state:

```
S: [1, 4, 1, 256, 256] FP32
```

Approximate arithmetic estimate: 1 MiB per layer, about 24 MiB per arena for 24 layers; four independent arenas about 96 MiB for S, plus small conv-history buffers. This is only an estimate; allocator pools, weights, workspaces and graph-private pools must be measured on the device.

### 3.3 D=256 prefill is a real SM86 constraint

The adapter records a D=256 chunk-prefill shared-memory requirement of about **132,612 bytes**. SM 8.6 allows about **99 KiB / 101,376 bytes** shared memory per block. The current chunk configuration therefore cannot be assumed to run on the RTX 3050 Ti.

Two legitimate paths:

- **Path A (recommended first)**: one canonical stepwise reference prefill for all arms; copy the final state into each arm arena. Slower prefill, but fair and avoids depending on a chunk kernel that exceeds the SM86 block limit.
- **Path B (later optimization)**: expose a controlled `chunk_size` sweep (e.g. 32 then 16), validate output/final state/shared memory, and treat it as a separate prefill optimization with its own diff and audit.

### 3.4 Canonical prefill fairness (P0)

The current adapter's out-of-resource fallback runs stepwise prefill using the session's `decode_mode`. A two-pass session and a fused session can therefore build **different initial states** before decode timing starts. That contaminates the four-arm comparison even if decode timing is stable.

Required rule:

1. Compute one canonical prefill pass per prompt with one implementation and precision.
2. Record hashes of final logits, per-layer S and conv_hist.
3. Clone the same final state into four independent arenas.
4. Verify every arm starts from the same state hash before any timing.

The first implementation should use the disclosed stepwise FP32 reference prefill if D=256 chunk prefill is unavailable. Prefill may be timed separately; it does not affect steady-state decode TPOT fairness.

### 3.5 CUDA Graph requirements

Graph replay needs stable addresses, shapes and control flow. The current adapter creates a fresh CUDA token tensor from a Python integer each `decode_one()` call and rebinds state dictionaries / clones history. Replace those with:

- a preallocated device `[1,1]` token buffer;
- fixed-address S and conv_hist buffers updated in place;
- no `.item()`, host-device synchronization, dynamic allocation or tensor rebinding inside the captured replay path;
- buffers kept alive for the graph lifetime.

---

## 4. Four-arm matrix

Keep the P6 v5 arm definitions so results are directly interpretable across checkpoints.

| Arm | Recurrent | Short conv | Runtime |
|---|---|---|---|
| A0 baseline | two-pass | Torch chain | eager |
| A1 fused | fused | Torch chain | eager |
| A2 fused+conv | fused | fused short-conv | eager |
| A3 graph | fused | fused short-conv | CUDA Graph |

Keep the official FLA/reference implementation as a semantic/numerical oracle. Do not mix it into the four-arm speedup denominator unless dtype, tokenizer, prompt path and state semantics are strictly matched.

---

## 5. Protocol

### 5.1 Prompt and decode alignment

Use the P6 v5 convention:

1. Pin one prompt of length L.
2. Prefill `input_ids[:, :-1]` (L−1 tokens).
3. Feed `input_ids[:, -1:]` as the first decode input exactly once.
4. Run N greedy decode steps and record N generated tokens; do not feed the final generated token again.

Primary confirmation: L=128, N=16. Secondary matrix: L=512 and L=1024 (subject to context limit), N=16 and N=64. N=128 is exploratory after correctness and memory gates pass.

### 5.2 Common prefill state

For each prompt, compute one canonical prefill result (logits, S, conv_hist) with one implementation and precision. Clone it into four independent arenas before decode. Record starting-state hashes and require all arms to match.

### 5.3 Device input and feedback

Replace `decode_one(token_id: int)` with a tensor-based entry point. Allocate `static_idx` `[1,1]` once. Eager and graph arms consume the same device tensor; after each step, compute argmax on device and use device-to-device `copy_` to update the next input. Extract Python token IDs only after the timed region for audit logs.

### 5.4 Dtype contract

Do not silently conflate FP32 adapter execution with BF16 E4 P6 execution. For the first D=256 port, pin the adapter contract in all arms (FP32 model/activations where used, FP32 recurrent state, identical kernel-boundary casts). A BF16 deployment path is a separate matrix with its own correctness gate. State remains FP32 unless a separately approved experiment validates otherwise. Conv-history dtype must match the convolution math.

### 5.5 Statistics and timing

Primary metric: per-seed decode TPOT, prefill excluded, with the same wall-clock boundary in all arms.

- Persist all per-step wall and CUDA-event samples.
- Name the estimator explicitly: P6-compatible **upper median** (9th of 16 sorted decode-step samples) for comparability; also report conventional median (average of 8th/9th) as a sensitivity check. DA's E4 sensitivity was about 4.769x [4.611, 4.920], gate unchanged.
- Paired per-seed log speedups; fixed 10,000-resample paired bootstrap; full CI.
- Randomize/rotate arm order per seed; persist the actual order.
- Report absolute latency, p50/p90/p95, per-seed ratio spread and regression count.

### 5.6 Request latency and graph amortization

Report three separate quantities:

1. **Warm steady-state decode**: graph already captured; decode TPOT only.
2. **Warm request**: prefill + decode, graph pre-captured/reusable; include synchronized prefill wall time.
3. **Cold first request**: model state (resident vs process-started) clearly labeled, plus graph warmup/capture, prefill and decode.

Measure capture/warmup cost once per shape and compute break-even output length. Amortization grid: N=1/4/8/16/32/64/128, subject to memory. Never call steady-state TPOT a cold-start speedup.

---

## 6. Work packages and gates

### WP0 — Freeze and geometry audit (CPU/static)

- New branch from v1.9; do not rewrite v1.9 or v5 artifacts.
- Freeze checkpoint registration, actual checkpoint SHA, config, tokenizer SHA, adapter mapping, source revisions, environment, test commands.
- Derive H/E/K/V/C/conv_size from loaded modules/config; reject mismatches.
- Verify source keys, tied embeddings and expected shapes; add D=256 integration assertions.

**Exit gate**: exact checkpoint/config/mapping provenance; CPU/meta tests pass. No unpinned third-party changes.

### WP1 — Canonical D=256 prefill

- Implement one prefill path independent of decode arm.
- First use shared stepwise reference prefill if chunk path exceeds SM86 shared memory.
- Compare final full logits, 24 recurrent states and conv histories against official/reference on 1–3 prompts.
- Save canonical prefill output/state hash bundle; clone into four arm arenas.

**Exit gate**: no arm-specific prefill math; full initial-state hashes match; logits/state within pre-registered tolerances; all finite.

### WP2 — D=256 arena and fixed input

- `StaticStateArena(n_layers=24, B=1, H=4, E=1, K=256, V=256, C=3072, conv_size=4)`.
- FP32 S; conv_hist dtype exactly matches pinned convolution path.
- In-place S/conv updates; remove dict rebinding and history cloning from captured path.
- Preallocate static `[1,1]` device token input.
- Record `data_ptr()` before capture and after 1/2/8/32/200 replays.

**Exit gate**: addresses stable; no capture-time allocation/CPU tensor creation; one-step outputs/states match eager; peak memory below project soft cap.

### WP3 — Graph smoke and multi-step isolation

- Capture D=256 single-token decode graph after side-stream warmup.
- 200-step finite-state stress test on a fresh arena.
- Run C0–C5 isolation: eager/eager; original vs patched eager; dict vs arena; Graph one-step; multi-step 1/2/8/32; autoregressive distinct-token replay.
- Compare Graph against fused-conv eager (same kernels), not against two-pass.

**Exit gate**: capture succeeds; 200 steps finite; token/state/logit parity; full-state snapshots pass on 5 independent seeds at steps 1/2/4/8/16. Failure returns to WP1/WP2; do not start 50-seed timing.

### WP4 — Five-seed end-to-end smoke and 10-seed pilot

- Four arms with aligned prompt semantics.
- Confirm per-arm common prefill hashes and actual arm order.
- Record memory peak, temperature, process RSS, wall/event samples, OS exit code.
- Pilot seeds disjoint from confirmation; never pooled into confirmatory CI.

**Exit gate**: no OOM/non-finite/token-buffer/state-pointer errors; all results parse; RM has complete process/log/monitor records.

### WP5 — Frozen 50-seed confirmatory comparison (GDN-340M)

- Freeze protocol, source hashes and 50 new seeds before run.
- A0–A3 randomized/rotated paired order; n=50; N=16; L=128.
- Separate 5-seed full-state check at steps 1/2/4/8/16.
- No code/threshold changes after inspecting seed results.

**Interpretation**:

- `SYSTEM_GATE_SUPPORTED`: Graph+fused-conv vs two-pass CI lower >1.2 and Graph-vs-fused-conv correctness + full-state pass.
- `GATE_12X_NOT_SUPPORTED`: valid honest negative if CI upper <1.2.
- `INCONCLUSIVE`: CI overlaps 1.2; no ad hoc sampling. Only a prospectively authorized new confirmation can extend it.

### WP6 — Full request and context/decode-length comparison

Only after WP5 correctness closes. Compare prefill/request costs at L=128/512/1024 and N=16/64/128, and cold/warm graph costs. Separate model-load, graph-capture and reusable-graph request semantics.

### WP7 — Kestrel replication

Repeat WP0–WP6 with Kestrel; separately freeze checkpoint SHA, tied embeddings, weight mapping and tokenizer. Do not reuse GDN-340M state buffers, seeds or aggregates. Only after both real checkpoints pass may the claim say the runtime design transfers across these two same-family D=256 checkpoints.

---

## 7. Experiment matrix

| Experiment | Checkpoint | Geometry | Prefill | Arms | Samples | Purpose |
|---|---|---|---|---|---|---|
| X0 mapping/CPU | GDN-340M | H4/D256/E1 | N/A | N/A | deterministic | Weight/config compatibility |
| X1 prefill parity | GDN-340M | H4/D256/E1 | shared stepwise FP32 | reference only | 3 prompts | Common starting state |
| X2 graph smoke | GDN-340M | H4/D256/E1 | shared prefill | A2 vs A3 | 1 + 5 full-state | Graph safety/correctness |
| X3 pilot | GDN-340M | H4/D256/E1 | aligned L128 | A0–A3 | 10 disjoint | Variance/harness only |
| X4 confirmatory | GDN-340M | H4/D256/E1 | aligned L128 | A0–A3 | 50 new | Primary system gate |
| X5 request amortization | GDN-340M | H4/D256/E1 | L128/512/1024 | A0/A2/A3 | 5–10 prompts/cell | Cold/warm and context scaling |
| X6 replication | Kestrel | H4/D256/E1 | same protocol | A0–A3 | 50 fresh | External validity |

Exact seed lists, input-generation seed, tokenizer revision/hash, arm-order schedule, bootstrap seed/method, CI type, timeout, memory cap and stop rules must be frozen before X4/X6.

---

## 8. Correctness and quality evidence

**Graph runtime correctness**: A3 vs A2 on the same initial state and same kernels. Required:

- first-step full logits;
- token sequence;
- full-tensor S and conv_hist hashes;
- rel-L2/max-abs at steps 1/2/4/8/16;
- pointer stability;
- 200-step finite stress.

Target exact equality for identical kernels/operations. Any tolerance exception must be explained before confirmation.

**Kernel-choice differences**: A0/A1/A2 vs reference/baseline are disclosed separately. Do not gate Graph correctness against two-pass; the recurrent kernels have different BF16 arithmetic order. Report first-step logit drift, top-1 and greedy sequence agreement, including every divergent seed.

**Quality**: separate from timing. Same real tokenizer and a pre-pinned WikiText-2 segment; aligned targets; per-token NLL deltas with paired/document-aware uncertainty. Any non-inferiority margin (e.g. 0.05 nats) must be prospectively registered with EA/DA. Do not infer quality non-inferiority from short greedy-token match.

---

## 9. Resource, safety and evidence rules

- Preserve all v1.9/v5/P3/P4/P5/E30 artifacts. Every new run gets a new immutable run ID, manifest entry and SHA256.
- GPU memory soft cap: 3.5 GiB. OOM, CUDA reset, non-finite state, pointer corruption, abnormal thermal/throttle or system instability stops the affected run; no blind retries.
- Preferred first design: one model instance plus separately allocated state arenas. Do not load four full model copies unless memory evidence requires it.
- RM records wrapper/worker PID, OS exit code, logs, heartbeat/progress, peak GPU memory, temperature, process exit. Empty buffered stdout is not evidence of a stall; use incremental JSON/heartbeat.
- CA reviews every diff before GPU smoke and final implementation after smoke. RM monitors GPU execution. EA recomputes paired statistics/correctness. DA checks frozen scope and paper claim. NP writes next step only after DA.
- Direction C / INT8 remains STOPPED. Do not fold it into this phase.

---

## 10. Critical implementation details before coding

1. **Shared prefill state is P0.** Current D=256 OOR fallback uses session `decode_mode`; implement one canonical prefill and copy final state into each arena.
2. **Static token input is P0.** Device-resident token tensor; no `torch.tensor([[int(token_id)]])` per step; no `.item()`/host sync in captured replay.
3. **Arena geometry is P0.** Derive K/V from `qkv_sizes[0] // n_head`; do not retain E4's 128.
4. **Prefill chunking is a separate optimization.** Shared stepwise first; chunk 32/16 later with its own audit.
5. **Graph-only vs full-request benefit.** Report steady-state decode, warm request and cold first request separately. Capture is not free.
6. **Estimator naming.** Keep upper-median for v5 comparability; report conventional-median sensitivity; define even-sample estimator in the protocol.
7. **Fail-closed harness.** Require `state_evidence=True`, non-empty chains and non-null hashes; store actual process exit code and metadata in full-state JSON.

---

## 11. Deliverables

After review and audit, commit without changing v1.9:

- `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md` (this plan)
- `PHASE_III_CROSS_MODEL_PLAIN_LANGUAGE.md` (plain-language companion)
- `PHASE_III_GDN340M_PROTOCOL.md` + SHA256 freeze sidecar
- `reviews/PHASE_III_CROSS_MODEL_BLOCKERS.md` (updated with smoke outcomes)
- `results/manifests/phase_iii_gdn340m_manifest.json` + provenance
- per-run JSON + RM logs + full-state sidecar
- `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`
- if GDN-340M passes: `PHASE_III_KESTREL_PROTOCOL.md` and E33 evidence

**Immediate next action**: Kestrel WP6 (L=128/512/1024) exploratory; then Phase III red-line amendment and paper integration only after the Kestrel five-role review. Do not rerun WP0–WP5.

---

## 12. Claim boundary

- Success is not "GDN-340M also gets 4.774x".
- A correctness-only result with CI lower ≤1.2 is still a valid runtime-port result, but it cannot be called `SYSTEM_GATE_SUPPORTED`.
- Only after GDN-340M and Kestrel both pass full graph correctness and confirmatory performance may the paper extend the system conclusion from "E4 single-checkpoint demonstration" to "runtime transfer across two same-family D=256 checkpoints".
- Never claim "all linear-attention models".

---

## 13. References

- PyTorch CUDA semantics: https://docs.pytorch.org/docs/stable/notes/cuda
- `torch.cuda.graph`: https://docs.pytorch.org/docs/stable/generated/torch.cuda.graph.html
- NVIDIA compute capabilities (SM 8.6): https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
- NVIDIA CUDA Graph best practices: https://docs.nvidia.com/dl-cuda-graph/latest/torch-cuda-graph/best-practices.html
- FLA GatedDeltaNet layer: https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gated_deltanet.py
- NVlabs GatedDeltaNet: https://github.com/NVlabs/GatedDeltaNet
