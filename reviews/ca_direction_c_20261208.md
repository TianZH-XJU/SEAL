# CA Direction C / Cross-Model Audit — INT8 Weight-Only GEMV, CUDA Graph, Head-Dim Port

**Role**: Code/Artifact Auditor (CA)
**Date**: 2026-12-08 (local, UTC+8)
**HEAD at report time**: `f031504` (`E30 exploratory: cross-model checks + INT8 weight-only GEMV`)
**Audit snapshot**: working tree at `88c1746` + uncommitted E30 files, 15:23–15:36 local; commit `f031504` landed at 15:37:01 during the audit.
**Scope**: the eight named Direction C / cross-model files, the E30 artifacts under `results/phase_ii/{p7_int8,p6_cross_model,p4_fused_conv}`, the D=128 regression artifact, and `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md`.
**Verdict**: **CONDITIONAL** — the INT8 kernel/quantizer are numerically sound and the 1.45x graph+INT8 latency result is credible; but the model-level NLL protocol, the GEMV shape table, and the D=256 four-arm path have HIGH defects, and several graph/session claims need stronger controls before any paper use.

> **Concurrent-edit note.** At audit start `triadic-gdn-inference/scripts/p6_cross_model.py` was an untracked 246-line file; I read it in full. It is **absent from commit `f031504` and from the working tree at report time**. Findings on that file cite the 246-line snapshot (its SHA could not be captured before removal). All other audited files are present in `f031504` and are hashed in §1.1. No source or artifact was modified by this audit; two read-only probes were run outside the repo (no files written).

---

## 1. Audit scope and method

### 1.1 Files and snapshot hashes (SHA256)

| File | SHA256 | Notes |
|---|---|---|
| `triadic-gdn-inference/src/kernels/int8_gemv.py` | `A075E643…2E9C6103` | new kernel + quantizer |
| `triadic-gdn-inference/scripts/p7_int8_gemv.py` | `4BA9606C…463F42C3` | microbench |
| `triadic-gdn-inference/scripts/p7_int8_model.py` | `446D4E1B…B99D12E7C` | wrapper/model/NLL |
| `triadic-gdn-inference/scripts/p7_int8_graph.py` | `2F2D12FB…675B68B22` | graph capture |
| `triadic-gdn-inference/scripts/p6_cross_session.py` | `BCCE7EFA…4FF677ACB` | adapter session |
| `triadic-gdn-inference/scripts/p4_cross_model_conv.py` | `CA01FC64…C122AAFA` | conv at D=256/512 |
| `triadic-gdn-inference/src/models/triadic_gdn_decode.py` | `405E25B1…851474E5` | `_head_dim()` port |
| `triadic-gdn-inference/scripts/p6_cross_model.py` | **not hashed** | 246-line snapshot; removed before `f031504` |

### 1.2 Method

1. Read-only code review of all eight files and their dependencies (`gdn340m_adapter.py`, `gdn1300m_adapter.py`, `static_state_arena.py`, `p6_end_to_end_system.py`, the author `model.py`, the CuTe joint op, and `fused_conv_update.py`).
2. Artifact reconciliation against the code and against `results/manifests/e30_run_manifest.json` (all 11 manifest SHA256 values match the files; verified).
3. Two independent read-only probes:
   - **Kernel/quantizer probe** (RTX 3050 Ti, `conda exp`): `N,K` = (130,300), (1,1), (7,1024), (32000,1024); all-zero weight row; FP32 input; 2-D single-token input.
   - **Author-module identity probe** (meta device, no weight load): confirm whether the module built by `load_gdn340m` is the same class object that `install(author_model, …)` patches.

Probe results are quoted in §2/Q1 and §2/Q5.

---

## 2. Answers to the review questions

### Q1 — Is `int8_gemv` numerically correct (scale, accumulation dtype, masking), and is the quantizer symmetric/clamped correctly?

**Answer: YES for the audited [N,K] × [K] path; the kernel and quantizer are correct. There is one latent API bug (missing K check) that can read out of bounds if a caller passes a batched `[B,K]` vector (MEDIUM-5).**

Kernel (`src/kernels/int8_gemv.py`):

- Per-output-channel scale is applied once after the accumulation: `acc * s` (`:40-41`). `s` is FP32 (`quantize_int8_per_channel` returns `w32`-derived `scale`, `:46-49`), so the dequant multiply is FP32.
- Accumulation is FP32: `acc = tl.zeros((BLOCK_N,), dtype=tl.float32)` (`:30`), `w.to(tl.float32) * x[None,:]` (`:39`), `acc += tl.sum(..., axis=1)` (`:39`). The INT8 values are sign-extended by the signed int8→fp32 cast.
- Masking is correct on all four accesses: X `koff < K` with `other=0.0` (`:33`), W `(noff < N) & (koff < K)` with `other=0` (`:34-38`), SCALE `noff < N` with `other=0.0` (`:40`), OUT `noff < N` (`:41`). A partial `N` block and a partial `K` block both reduce to the correct result because the masked lanes contribute zero.
- Output is cast to the activation dtype at the store (`:41`); FP32 activations stay FP32 (verified).

Quantizer (`:44-49`):

- Symmetric per-output-channel: `scale = abs(amax(dim=1)).clamp_min(1e-12) / 127`, `q = round(w/scale).clamp(-127,127).to(int8)`. Range [-127,127] (not -128), which is the standard symmetric choice; the `clamp` is redundant after round but harmless.
- Zero rows are safe: `scale = 1e-12/127`, `q = 0`; the probe returned an all-zero contribution for a zero row.
- `round` is round-half-to-even; fine for this purpose.

Probe (read-only, no artifacts):

| Shape | out rel-L2 vs BF16 `F.linear` | Notes |
|---|---|---|
| 130×300 | 0.00800 | partial N and K blocks |
| 1×1 | 0.00000 | degenerate |
| 7×1024 | 0.01464 | small-N block |
| 32000×1024 | 0.00829 | production lm_head |
| zero row | row 0 = x[0]·1.0, rows 1–4 = 0 | correct |
| FP32 x | output dtype FP32 | dtype preserved |
| `[1,K]` x | output `[1,N]` | shape preserved |

The weight-only quant error (~0.008) dominates the output error; the kernel's FP32 accumulation is not the limiting error. This is the correct design.

**Latent bug** (`:52-58`): `K = x2.numel()` is not checked against `w_int8.shape[1]`. For a `[B,K]` input with `B>1`, the kernel uses `K=B*K0` and indexes `W + noff*K + koff`, which reads past the `[N,K0]` weight for the last output rows. The audited wrapper only passes `[1,K]` (`p7_int8_model.py:60-62`), so the reported numbers are safe, but the public function should assert `x2.numel() == w_int8.shape[1]` (and `x.numel()==K`). This is a MEDIUM latent bug, not a defect in the reported path.

### Q2 — Does `Int8Linear` fall back to BF16 for T>1 and B>1, and does graph capture actually use the INT8 kernels? Is the earlier zero-logits bug fixed?

**Answer: YES for the fallback and the capture branch; the zero-logits bug is fixed in the current code (replay-before-clone), but the after-replay comparison is not a first-step comparison and has no capture-time branch assertion.**

Fallback (`p7_int8_model.py:59-64`):

- Condition: `x.dim() >= 2 and x.shape[-2] == 1 and x.shape[0] == 1` → INT8; otherwise `self.linear(x)` → original BF16.
- T>1: `x.shape[-2] > 1` → BF16. B>1: `x.shape[0] > 1` → BF16. Both verified by inspection.
- Prefill (T=128 in `p7_int8_graph.py`, T=32/64 in `p7_int8_model.py`) therefore uses BF16, so the prefill state is identical between the BF16 and INT8 arms; the first decode comparison isolates the INT8 decode. This is a good design.

Graph capture (`p7_int8_graph.py:31-59`):

- During capture the hidden state is `[1,1,1024]`, so the wrapper branch is statically true and the Triton launch is recorded. CUDA stream capture records but does not execute the kernels (confirmed by the prior E28 CA probe, `reviews/ca_e28_graph_p4_20261208.md:35`); the replay executes them.
- The current order is **capture → synchronize → `g.replay()` → synchronize → clone** (`:44-50`). This is the fix for the earlier zero-logits bug: the capture output `out` is uninitialized until a replay writes it. The `152921` artifact has `bf16_norm = 0.0`, `int8_norm = 0.0`, and identical SHAs — the pre-fix run; the `152953` artifact has `bf16_norm = 376.61`, `int8_norm = 384.25`, and distinct SHAs. The final run is non-zero and therefore did replay before cloning.
- Residual weakness: there is no assertion/counter that all 97 `Int8Linear` wrappers took the INT8 branch during capture, and no graph-vs-eager-INT8 comparison from the same cloned state. The divergence from BF16 (0.059 rel-L2) and the 1.45x speedup corroborate that INT8 was captured, but a capture-time `torch.cuda.is_current_stream_capturing()` assertion or a per-wrapper counter would make it auditable.

**The after-replay comparison is not a first-step comparison.** `run_graph` does 5 warmups (state S5), capture (no execution; state S5), one replay (S6), then clones. It does **not** re-prefill after capture, unlike `p6_end_to_end_system.py:186`. So the 0.059 is after 6 state updates, not the first decode step. The artifact field is named `first_logits_rel_l2` (`p7_int8_graph.py:94`), which is a mislabel. The E30 doc correctly qualifies it as "after multi-step state", but a JSON consumer will not.

### Q3 — Is the 1.45x graph+INT8 speedup trustworthy, or could the graph have captured a BF16 fallback?

**Answer: The 1.45x is credible as a latency result on this GPU/model; the graph did not capture a BF16 fallback. The logits SHA difference is expected, but the "top-1 preserved" support is weak because it is measured after six drifted state updates.**

Evidence for INT8 in the graph:

1. Wrapper condition is statically true for `[1,1,1024]` (`p7_int8_model.py:60`); the branch is Python-level and is decided at capture time, so the graph records the Triton kernel, not `self.linear`.
2. The final artifact shows nonzero, distinct logits (`152953`: norms 376.61/384.25; SHAs `3b8317…` vs `d5ed9c…`; rel-L2 0.059). A BF16 fallback would produce identical SHAs and norms, as the pre-fix `152921` run did (both 0.0).
3. The timing is stable and large: 6.3427 ms BF16 vs 4.3745 ms INT8 = 1.450x; the three graph runs are 6.341/6.335/6.343 and 4.368/4.369/4.375 ms. A spurious capture would not reproduce a 1.97 ms delta three times.

Internal consistency with the eager result: eager BF16 30.996 ms (64/64 run) vs eager INT8 34.041 ms, while graph BF16 6.343 ms vs graph INT8 4.375 ms. If the GPU kernels were slower under INT8, the graph would not be 1.45x faster. The eager penalty is therefore most likely Python/launch overhead (Q4), and removing it exposes the weight-byte saving. The memory arithmetic is also consistent: ~686 MB BF16 linears + ~100 MB/step state at 6.34 ms ≈ 124 GB/s, vs ~343 MB INT8 linears + ~100 MB/step state at 4.37 ms ≈ 101 GB/s on a 3050 Ti Laptop (≈192 GB/s peak).

Caveats:

- The `g.replay()` happens once after 5 warmups and the clone is after that replay, so 0.059 is post-6-step drift, not first-step. "Top-1 agrees" after six steps is weak evidence of per-step numerical fidelity.
- There is no graph-vs-eager-INT8 same-state check. The correct control is: clone the post-prefill arena, run one eager INT8 step, then replay the graph from the same cloned state; expect bit-identical logits (or a very small difference) for the capture to be considered correct.
- The graph timing loop runs 50 replays from a drifted state; latency is state-independent, so the 1.45x is fine, but the correctness comparison is not first-step.

**Verdict on Q3: latency number trustworthy; correctness support CONDITIONAL.**

### Q4 — Is the eager INT8 slowdown (0.91–0.98x) explained by launch overhead? Any measurement bug?

**Answer: Launch overhead is the most plausible explanation and is consistent with the graph result, but the experiment does not isolate it; the 0.91x figure is within the observed run-to-run drift and should not be quoted as a precise effect.**

`p7_int8_model.py:148-184`:

- The decode step is launch-gap dominated on this 4 GB laptop GPU: the P6 E4 graph step is 6.34 ms while eager is 32–37 ms (`p6_regression_headdim_20261208_152002.json`). The model has 97 wrapped linears; replacing each cuBLAS/ATen call with a Triton Python launch adds per-call overhead, and `Int8Linear.forward` adds a Python shape check and two `reshape` calls (`:59-64`). The 0.64–3.05 ms penalty is the right order for ~97 × ~10–30 µs.
- `gpu_med` is measured between CUDA events around the whole iteration, so it includes **gaps caused by CPU launch delays**; it cannot distinguish "slower kernels" from "slower launches". A profiler trace (kernel durations vs gaps) or a wrapper-only microbench is needed.
- Measurement hygiene is weak: the two arms are built and run **sequentially, once per config**, with no interleaving or repetition. The BF16 arm alone varies from 30.996 ms (64/64) to 33.343 ms (32/16) — ~7% cross-config drift, the same order as the INT8 penalty. The 0.91x (64/64) is therefore not distinguishable from thermal/order drift; the "neutral-to-slower" conclusion is safe, the precise 0.91x is not.
- The two artifacts use different prompt/decode lengths (32/16 and 64/64), so 0.98x vs 0.91x is not a controlled comparison.
- The NLL computation is outside the timed region (after `e.record()`), so it does not contaminate the latency; it does contaminate the quality interpretation (see HIGH-2).

### Q5 — Does the `_head_dim()` port alter E4 behavior? Does it deliver D=256?

**Answer: It does not alter E4 (D=128) behavior; the regression artifact supports that, but weakly. It does not deliver a working D=256 bridge: the port is coupled to a process-global module object and `install()` patches the wrong class in `p6_cross_model.py`.**

E4 equivalence by inspection:

- The diff replaces literal `128` with `_head_dim()` in `_gate_parts` (`triadic_gdn_decode.py:135`), `_project` (`:144`), `prefill_forward` (`:159`), and `decode_forward` (`:187`); `install` adds `_AUTHOR_MOD["mod"] = author_model_module` (`:266`).
- For E4, `install` is called with the same public `model` module used to build the GPT (`p7_int8_model.py:86`), whose `HEAD_DIM` is 128. `_head_dim()` therefore returns 128, exactly the old constant. In `_gate_parts`, `D` was already unused, so that substitution is a no-op regardless. The code path is bit-identical for E4.
- Regression artifact `p6_regression_headdim_20261208_152002.json` (E4, 1 seed, 4 tokens): all four arms generate the same 4 tokens, `vs_baseline_first_logits.rel_l2 = 0.0`, and TPOT 6.43 ms graph vs 32.4–37.0 ms eager, consistent with the P6 v4 aggregate (4.838x over 50 seeds). It is plausible and consistent with the code diff.

Weaknesses of the regression evidence:

- It is **not** a same-seed pre/post A/B: the artifact uses seed 20263802 and 4 tokens, while the P6 v4 run uses seeds 20263702–20263751 and 16 tokens. There is no artifact from the pre-patch code on seed 20263802 to compare.
- `metadata.git_head = 88c1746` (pre-commit) and `metadata.code_sha256` hashes only `p6_end_to_end_system.py`, **not** `triadic_gdn_decode.py`. The artifact cannot prove which version of the changed file produced it.
- `--state-evidence` was not passed: `first_logit_sha256` is `null` and `state_chain` is `[]` for every arm. `p6_end_to_end_system.py:360-373` compares `None == None` and `[] == []`, so `correctness_gate_graph_vs_eager: true` is partly vacuous. The real correctness evidence in this run is the direct `vs_baseline_first_logits.rel_l2 = 0.0` comparison (which is independent of `state_evidence`) plus token equality.
- `gate_supported: true` is degenerate: a one-sample bootstrap gives `ci_lower = ci_upper = 5.7488` (`bootstrap_geo_ci`, `:293-305`), so the "gate" is just the point estimate. The E4 equivalence, not this flag, is the regression evidence.

D=256 failure:

- `load_gdn340m()` builds the GPT from the adapter's **private** module instance `g1_author_model` (`gdn340m_adapter.py:113-123`, `:505-524`, `:527-554`). `p6_cross_model.py:32` imports the **public** `model` module, and `:48` calls `install(author_model, gpt)`. Those are different module objects and different `TriadicGDN` classes. Probe output:
  - `pub is priv` → `False`
  - `pub.GPT is priv.GPT` → `False`
  - after `install(pub, gpt)`: `type(gpt.transformer.h[0].attn).forward is dispatch_forward` → `False`
- Consequently, `prefill()` runs the author's original `gdn_joint_call`, whose `_check` asserts `D == 128` (`third_party/cute-triadic-gdn/cute_triadic_gdn/ops/gdn_joint.py:239`). D=256 fails there, not in the FLA chunk. Even if prefill were worked around, `gpt(static)` in the decode would run the author's stateless forward, not `decode_forward`, so no `_STATE`/arena state would be used and the four-arm numbers would be invalid.
- `install` also sets the global `_AUTHOR_MOD` to the public module (HEAD_DIM=128). If the class patch had applied, `_head_dim()` would return 128 for a D=256 model and the `reshape(B,1,H,D)` in `decode_forward` would fail or silently mis-shape.
- The `_head_dim()` port is therefore **not exercised at D=256 at all**: `p6_cross_session.py` uses the adapter's `_attn_decode`, which computes `D = attn.qkv_sizes[0] // H` (`gdn340m_adapter.py:660`), not `_head_dim()`. The D=256 session result does not validate the port.

Recommended fix: compute `D` per instance, `D = self.qkv_sizes[0] // self.n_head` (the adapter already does this), and eliminate the `_AUTHOR_MOD` global; and install into `sys.modules[type(gpt).__module__]` (or return the module from `load_gdn340m`). If the bridge prefill is to run at D=256 on SM86, it also needs the adapter's stepwise fallback (`gdn340m_adapter.py:724-766`), because the FLA chunk needs 132612 B > 101376 B shared memory at D=256.

### Q6 — Any HIGH bug that invalidates the reported numbers?

**Answer: Three HIGH defects, none of which invalidates the core kernel or graph latency numbers, but each invalidates an associated claim/artifact:**

1. **HIGH-1** — `p6_cross_model.py` installs the bridge into the wrong author-module class; the D=256 four-arm path is not merely "blocked by prefill", it is structurally invalid as written. No four-arm number is reported, so no reported number is invalidated, but the stated blocker is wrong and the path must be fixed before any cross-model four-arm claim.
2. **HIGH-2** — the model-level NLL is off by one token and re-feeds the last prompt token; the reported `nll_delta -0.005` is not a teacher-forced next-token NLL. It remains a same-task A/B, so the latency numbers are untouched, but the quality artifact must be regenerated before it is cited.
3. **HIGH-3** — the GEMV microbench shape table is not the E4 geometry: `mlp_down` is benchmarked at `1024×5632` instead of `1024×2816`, and `gate` at `160×1024` instead of `168×1024`. The `mlp_down 1.40x` row is therefore not the E4 down projection and is likely optimistic. The model-level 0.91–0.98x measurement is direct and unaffected; the microbench table and the E30 §2.1 table are affected.

The graph 1.45x and the conv 2.91x are **not** invalidated by these three; they have their own qualification issues (MEDIUM-1/2 and LOW-3).

---

## 3. Findings

### HIGH-1 — `p6_cross_model.py` patches the wrong author class; D=256 four-arm is structurally invalid

**Evidence**

- `gdn340m_adapter.py:113-123` loads `third_party/TriadicLinearAttention/model.py` under the private name `g1_author_model`; `:505-524` builds the GPT with `mod = _configure_author_module(...)`; `:527-554` returns that GPT.
- `p6_cross_model.py:32` imports the public `model` module; `:46` calls `load_gdn340m`; `:48` calls `install(author_model, gpt)`.
- Probe: `pub is priv = False`, `pub.GPT is priv.GPT = False`; after `install(pub, gpt)`, the private `TriadicGDN.forward` is still the original (not `dispatch_forward`).
- The author's original forward calls `gdn_joint_call` → `_check`, which asserts `D == 128` (`cute-triadic-gdn/.../gdn_joint.py:239`). D=256 therefore fails in prefill; if it did not, the decode would be a stateless T=1 author forward (no `_STATE`/arena), so the four arms would not be measuring the same stateful decode.
- `install` also sets `_AUTHOR_MOD["mod"]` to the public module (`triadic_gdn_decode.py:266`), whose `HEAD_DIM` is 128; if the class patch had applied, `_head_dim()` would return 128 for a D=256 model.

**Impact**: the script cannot produce valid cross-model four-arm numbers as written. The E30 doc's §1.3 says the bridge prefill "uses the FLA chunk kernel, which asserts `D == 128`"; this misattributes the failure. The FLA chunk is D-generic but SMEM-limited at D=256 (`gdn340m_adapter.py:724`); the `D == 128` assert is the CuTe `_check` in the author path. The adapter's stepwise fallback is not used by this script.

**Fix**: install into `sys.modules[type(gpt).__module__]` (or have `load_gdn340m` return its module); then either add the adapter's stepwise prefill fallback to the bridge or state honestly that D=256 four-arm is blocked by SMEM + state management. The file is absent from `f031504`; if it is intentionally removed, record that in the E30 doc instead of claiming a D=128-only bridge.

### HIGH-2 — Model-level NLL is off by one token and duplicates the last prompt token

**Evidence** (`p7_int8_model.py`)

- Prefill consumes `prompt_ids` (`:152-153`), then `idx = prompt_ids[:, -1:]` (`:156`) re-feeds the last prompt token. The prefill's last-position logits (the correct predictor of `decode_ids[0]`) are discarded.
- Loop (`:161-179`): at step `i`, the input is `prompt_last` for `i=0`, then `decode_ids[i-1]` for `i>=1`; the CE target is `decode_ids[i+1]` (`:175`). The natural next token after `prompt_last` is `decode_ids[0]`, and after `decode_ids[i-1]` is `decode_ids[i]`. Every target is one step ahead; the context also contains a duplicated last prompt token.
- The artifact's NLL 8.699 (BF16) / 8.693 (INT8) on 63 tokens is consistent with this misaligned task, not a standard next-token NLL. The delta -0.005 is a valid A/B on the same wrong task, but it is not quality evidence.
- `first_logits` (`:171-172`) is also from the duplicated-context step; both arms share it, so the 0.0057/0.0065 rel-L2 A/B is valid but mislabeled "first step".

**Impact**: the `nll_delta` claim is not the stated metric. The E30 doc already forbids a quality claim, which limits the damage, but the artifact should not be cited as a teacher-forced NLL.

**Fix**: use the prefill's last logits for `decode_ids[0]`, then feed `decode_ids[i]` and score `decode_ids[i+1]` (or, equivalently, target `decode_ids[i]` at the current input); regenerate both artifacts; record `n_eval` and the tokenizer/source.

### HIGH-3 — GEMV microbench shapes are not the E4 geometry

**Evidence** (`p7_int8_gemv.py:3-4,49-50`)

- E4 config: `checkpoints/original/config.json` → `ffn_intermediate_size = 2816`, `n_head = 8`, `second_key_dim = 4`, `gate_rank = 128`. The author's `MLP.down_proj` is `[n_embd, ffn_intermediate] = [1024, 2816]` (`model.py:180`); the microbench uses `mlp_down 1024×5632` (twice the real K).
- The author's `gate_sizes = [H*E, H, gate_rank] = [32, 8, 128] = 168` (`model.py:149`); the microbench uses `gate 160×1024` (missing the `H=8` beta block).
- The microbench also omits `o_proj` (`1024×1024`), which is quantized in the model (`quantized_linears = 97`).
- The microbench calls `int8_gemv` with the default `block_n=8` (`:62`), while `Int8Linear` uses `block_n=16` (`p7_int8_model.py:62`); the benchmarked kernel is not the deployed kernel.
- The E30 §2.1 table copies the same wrong shapes.

**Impact**: the `mlp_down 1.40x` row is at `K=5632` (2× the real `K=2816`) and is likely optimistic; the `gate` row is at the wrong N; the "E4 shapes" claim is false for 2/5 rows; the deployed `block_n=16` is not characterized. The model-level 0.91–0.98x measurement is direct and unaffected.

**Fix**: use `(lm_head 32000×1024, qkv 3136×1024, o_proj 1024×1024, gate_up 5632×1024, down 1024×2816, gate 168×1024)` with `block_n=16` (and optionally report both 8/16); regenerate or relabel the artifact.

### MEDIUM-1 — Graph logits are post-6-step but labeled `first_logits_rel_l2`

**Evidence** (`p7_int8_graph.py:41-50,94`)

- 5 warmups advance the state to S5; capture records but does not execute (prior E28 probe); one `g.replay()` advances to S6; the clone is after that replay.
- There is no `prefill()` after capture, unlike `p6_end_to_end_system.py:186`, so the comparison is not from S0.
- The field name `first_logits_rel_l2` (`:94`) says first-step; the value 0.059 is post-6-step. The E30 doc qualifies it, but the JSON does not.

**Fix**: add `p6.reset_states(); gpt(input_ids)` (or re-prefill) after capture and before the one comparison replay, or rename the field to `post_replay_logits_rel_l2` and document the step count. Also record `n_state_steps` in the JSON.

### MEDIUM-2 — Graph correctness lacks a same-state eager control and a capture-time INT8 assertion

**Evidence** (`p7_int8_graph.py:44-50`)

- The INT8 branch is statically true under capture and the 1.45x/0.059 evidence corroborates it, but there is no per-wrapper counter and no graph-vs-eager-INT8 comparison from the same cloned state. The "top-1 preserved" claim is measured after six drifted steps.
- The BF16 baseline is well controlled: both arms use `p6.set_mode("fused")`, `set_fused_conv(True)`, the same arena and the same prefill (`:32-37`).

**Fix**: instrument `Int8Linear.forward` with `torch.cuda.is_current_stream_capturing()` and a counter; assert 97 captures; then clone the post-prefill arena, run one eager INT8 step, replay the graph from the same state, and compare logits bit-exactly.

### MEDIUM-3 — Eager INT8 slowdown is not isolated from launch overhead/order drift

**Evidence** (`p7_int8_model.py:148-184`)

- Sequential arms, one run per config, no interleaving, no repetitions. BF16 GPU medians differ by ~2.3 ms (7%) between the 32/16 and 64/64 runs; the INT8 penalty is 0.64–3.05 ms.
- `gpu_med` includes CPU launch-gap stalls, so it cannot separate kernel time from Python overhead.
- The two artifacts use different lengths, so 0.98x vs 0.91x is not controlled.

**Fix**: interleave BF16/INT8 per iteration (A/B/A/B) and repeat across seeds; report median paired ratios with CIs; add a `torch.profiler` trace or a wrapper-only overhead microbench.

### MEDIUM-4 — `Int8Linear` API hazards (bias, buffers, state_dict)

**Evidence** (`p7_int8_model.py:41-64`)

- No `linear.bias is None` guard: the INT8 path has no bias term, so a ≥500k-element biased `nn.Linear` would silently drop the bias; the fallback keeps it. Not triggered in E4/GDN-340M (the only large biased layer, `gate_out`, is 131k and not wrapped), but the wrapper is generic.
- `self.q`/`self.s` are plain attributes (`:45`), not buffers: a later `.to(device)`/`.half()` won't move them, and they are absent from `state_dict()`. The wrapper also changes parameter keys to `*.linear.weight`, so any later `load_state_dict`/`state_dict` round-trip is incompatible.
- The `weight` property forwards to `self.linear.weight` (`:56-57`), so the bridge's `lm_head.weight` use is fine.

**Fix**: assert `linear.bias is None` (or add a bias kernel), register `q`/`s` as buffers, and document that quantize must be last.

### MEDIUM-5 — `int8_gemv` has no K check; public API can read out of bounds

**Evidence** (`int8_gemv.py:52-58`)

- `K = x2.numel()` with no equality check against `w_int8.shape[1]`. A `[B,K]` input gives `K=B*K0` and `W + noff*K + koff` reads past the `[N,K0]` allocation for high `noff`.
- The audited wrapper passes only `[1,K]` (`p7_int8_model.py:60-62`), and the microbench passes `[K]` (`p7_int8_gemv.py:59`), so the reported numbers are safe. This is a latent public-API bug.

**Fix**: `assert x2.numel() == w_int8.shape[1]` and `assert x2.is_cuda`/same device; or reshape internally from a documented `[1,K]`.

### MEDIUM-6 — No tests and no exit gates for the new kernel/scripts

**Evidence**

- `tests/` has no reference to `int8_gemv`, `Int8Linear`, or `quantize_int8_per_channel` (grep: 0 matches).
- `p7_int8_gemv.py:73-80` returns 0 unconditionally; `p7_int8_model.py:248-252` and `p7_int8_graph.py:102-106` return 0 unconditionally. `all_finite` (`p7_int8_gemv.py:73`) is a NaN-only check (`x == x`), not an inf check. This violates `scripts/AGENTS.md` "Exit codes matter".
- The quantizer/kernel edge cases (partial N/K, zero row, FP16/FP32, `block_n` 8/16) are only covered by the one-off microbench, which uses good shapes only.

**Fix**: add `tests/test_int8_gemv.py` (skip without CUDA) and a CPU quantizer test; gate the scripts on `rel_l2 <= 1e-2`, `top1`, and finite output; return 1 on failure.

### MEDIUM-7 — `p6_cross_session` statistics are ratio-of-medians with no CI, and the regime is FP32 + stepwise prefill

**Evidence** (`p6_cross_session.py:26-47,86,90,93-98`)

- `median_ms_geomean_proxy` is a median (upper median for even counts), not a geomean. `speedup_fused_over_two_pass` is a ratio of those medians, not a paired median. Modes are run in a fixed order (`two_pass` → `fused` → `reference`), no randomization, n=2/6, no CI.
- Per-seed paired ratios from the artifacts:
  - GDN-340M n=6: `1.006, 1.110, 0.985, 1.092, 1.127, 1.169` → median 1.101, min 0.985.
  - Kestrel n=6: `1.072, 1.106, 0.934, 1.058, 1.032, 1.039` → median 1.048, min 0.934.
  - The headline 1.127/1.051 is the ratio of medians; one seed is below 1.0 in each. The E30 "preliminary, no CI" caveat is appropriate, but the JSON should compute paired ratios.
- `gpt = gpt.to(args.device)` (`:86`) keeps FP32 weights; the linear layers are slower than BF16, which dilutes the recurrent-kernel ratio. This is a non-production regime.
- The artifact does not record `prefill_impl`. On SM86, the D=256 FLA chunk needs 132612 B > 101376 B (`gdn340m_adapter.py:724-730`), so these runs used the stepwise FP32 prefill fallback; disclose it. The decode timing excludes prefill, so the speedup is unaffected, but the state/prefill path is not the production one.
- `graph_feasibility` (`:50-71`) fails on the H2D copy in `decode_one` (`gdn340m_adapter.py:772`) and would also be invalid due to state rebinding (`:693`). The doc's diagnosis is correct. The test would return `feasible: true` without checking replay output, which is too weak.

**Fix**: paired per-seed ratios + bootstrap CI; randomize/alternate mode order; run BF16 weights (or disclose FP32); record `prefill_impl`; make `graph_feasibility` verify replay correctness and state pointer stability.

### MEDIUM-8 — Evidence/metadata gaps

- `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md` §1.3 misattributes the D=256 failure to the FLA chunk (`D == 128` assert); the assert is the CuTe `_check`, and the FLA chunk is SMEM-limited. The adapter's stepwise fallback is not used by the deleted `p6_cross_model.py`.
- `results/manifests/e30_run_manifest.json` gives equal standing to the zero-logits `p7_int8_graph_20261208_152921.json` (`bf16_norm=0.0`, `int8_norm=0.0`, identical SHA) and the pre-fix `152829`; both are in the commit. Add `status: superseded`/`retracted` or exclude failed runs.
- The regression artifact's `git_head = 88c1746` predates `f031504`, and `code_sha256` covers only `p6_end_to_end_system.py`; `triadic_gdn_decode.py` is not hashed. Add a code hash for the changed file.
- `p7_int8_model` artifacts lack `data_source`, `tokenizer`, and `n_eval`; the script can silently fall back to random token ids with only a stdout warning (`:213-216`), so the artifact cannot prove real WikiText-2 tokens. Add `used_wikitext2`, tokenizer SHA, and `n_eval`.
- `p7_int8_gemv`/`model`/`graph` artifacts lack GPU/torch/triton metadata (graph has the seed; the others do not). Add for reproducibility.
- The E4 checkpoint `checkpoints/original` has no tokenizer; the script hard-codes `checkpoints/gdn340m/tokenizer.json` (`:200`). Both vocabularies are 32000, but the match is unverified; the NLL absolute value depends on it (the A/B delta less so).

### LOW

1. `p7_int8_model.py:219` `dec` has `n_decode+1` tokens, so the loop times 65 steps for `decode_tokens=64`; the extra step is timed but unscored. Record `n_steps_timed` or trim.
2. `p6_cross_session.py:31` `tokens_match` unused; `main` `cfg` unused; `p6_cross_model` `enable_stage_markers` unused.
3. `p4_cross_model_conv.py` exact 0.0 is credible by construction: `fused_conv_update.py:39-55` rounds each product and the sum to the compute dtype before SiLU, matching the bridge's `(h*w).sum` reference. The reference is the bridge's torch chain, not the author's `CausalConv` or FLA. The 2.91x is launch-bound (C=3072 is ~24 KB), not bandwidth; the E30 "kernel-level only" caveat is correct. The benchmark mutates `h_ref`/`h_f` across iterations; fine for timing, not a correctness issue.
4. `p6_cross_model` `metadata.model_sha256` calls `read_bytes()`; use a streaming hash for multi-GB checkpoints.
5. `p7_int8_graph.py` imports `time` unused; `p7_int8_model.py` imports `math` unused; `p6_cross_session.py` imports `time` used. Low hygiene.
6. `p7_int8_gemv.py:73` `all_finite` is NaN-only; rename `no_nan`.
7. `p7_int8_model.py:60` uses `x.shape[0] == 1` rather than `all(s == 1 for s in x.shape[:-1])`; for a 4-D `[1,1,1,K]` it is fine, but the condition is harder to read than necessary.
8. `p7_int8_model.py:67` threshold is a module default, not an argument; record the actual wrapped-layer list in the artifact so a reader can see the `gate` exclusion.

---

## 4. Artifact verification

| Artifact | Check | Result |
|---|---|---|
| `p7_int8_gemv_20261208_152535.json` | 5 cases, rel-L2 0.0080–0.0096, top-1 all agree, shapes | Kernel numbers consistent; 2 of 5 shapes wrong (HIGH-3); `block_n=8` not the deployed 16 |
| `p7_int8_model_20261208_152734.json` | 97 quantized, rel-L2 0.00571, top-1 agree, speedup 0.981, NLL delta -0.00687 | Latency A/B valid; NLL off-by-one (HIGH-2) |
| `p7_int8_nll64_20261208_153031.json` | 97 quantized, rel-L2 0.00653, top-1 agree, speedup 0.9106, NLL delta -0.00523 | Same; 63 CE terms, 65 timed steps |
| `p7_int8_graph_20261208_152953.json` | 6.3427 vs 4.3745 ms, 1.450x, norms 376.61/384.25, SHAs distinct, rel 0.05915 | Valid post-fix run; `first_logits_rel_l2` mislabeled (MEDIUM-1) |
| `p7_int8_graph_20261208_152921.json` | norms 0.0, SHAs identical, rel 0.0 | **Pre-fix zero-logits run; do not cite** |
| `p7_int8_graph_20261208_152829.json` | rel 0.0, no SHA/norm | Pre-fix/earlier run; do not cite |
| `p4_cross_model_conv_20261208_152306.json` | 3 geometries, rel 0.0, 2.91–3.13x | Exact by construction; launch-bound; kernel-level only |
| `p6x_session_gdn340m_20261208_152359.json` | 2 seeds, 8 tokens, 1.033x, tokens agree across modes | Underpowered; ratio-of-medians; FP32/stepwise |
| `p6x_session_gdn340m_n6_20261208_153252.json` | 6 seeds, 12 tokens, 1.127x, tokens agree | Paired min 0.985; median paired 1.101; no CI |
| `p6x_session_kestrel_20261208_153110.json` | 2 seeds, 8 tokens, 1.077x, tokens agree | Same caveats |
| `p6x_session_kestrel_n6_20261208_153432.json` | 6 seeds, 12 tokens, 1.051x, tokens agree | Paired min 0.934; median paired 1.048; no CI |
| `p6_regression_headdim_20261208_152002.json` | 1 seed, 4 tokens, all arms rel 0.0, graph 6.43 ms | E4-consistent; not a pre/post A/B; `gate_supported` degenerate; SHA/state null |

Manifest reconciliation: all 11 `e30_run_manifest.json` SHA256 values match the on-disk artifacts. The manifest includes the two invalid graph runs above; this is a traceability problem, not a hash mismatch.

---

## 5. Conditions for PASS

1. **p6_cross_model / D=256**: fix the install target (private module / `type(gpt).__module__`), make `_head_dim()` per-instance or delete the global, and either add the adapter's stepwise prefill fallback to the bridge or publish an honest "D=256 four-arm blocked by SMEM + state management" note. Remove or commit the script; do not claim a "D=128-only" bridge as the reason.
2. **NLL**: fix the target alignment (use prefill logits for `decode_ids[0]`; score `decode_ids[i+1]` after feeding `decode_ids[i]`), regenerate both `p7_int8_model_*` artifacts, and record `n_eval`/tokenizer/source. Until then, cite only the latency delta, not the NLL.
3. **GEMV shapes**: correct `mlp_down` to `1024×2816`, `gate` to `168×1024`, add `o_proj 1024×1024`, and run with `block_n=16` (match `Int8Linear`); regenerate or relabel the artifact and the E30 §2.1 table.
4. **Graph correctness**: re-prefill before the one comparison replay (or rename the metric and record the step count); add a capture-time INT8 counter/assertion and a graph-vs-eager-INT8 same-state check; quarantine the zero-logits/pre-fix artifacts in the manifest.
5. **E4 regression**: add a same-seed pre/post comparison and hash `triadic_gdn_decode.py` in the artifact; do not use `gate_supported` from n=1 as evidence.
6. **Kernel API/tests**: add the `K` equality assertion and a `bias is None` guard; register `q`/`s` as buffers; add `tests/test_int8_gemv.py` covering partial N/K, zero rows, FP16/FP32, and block sizes; make the scripts return non-zero on accuracy/finite failure.
7. **Session reporting**: compute paired per-seed ratios + bootstrap CI, randomize mode order, disclose FP32 weights and the stepwise prefill, and record `prefill_impl`; strengthen `graph_feasibility` to check replay correctness/state pointers.
8. **Evidence/metadata**: correct the E30 §1.3 FLA-vs-CuTe attribution; add status fields for superseded runs; add GPU/torch/triton/seed/data-source metadata to the p7 artifacts.

---

## 6. Overall

**CONDITIONAL.** The INT8 GEMV kernel is numerically correct for the audited path (per-channel symmetric quantization, FP32 accumulation, correct masking; probe rel-L2 0.008–0.015), the `Int8Linear` BF16 fallback for T>1/B>1 is correct, and the 1.45x graph+INT8 result is reproducible and internally consistent. However, the audit cannot sign off the Direction C evidence package as-is because:

- the model-level NLL is not a teacher-forced next-token NLL (HIGH-2);
- the GEMV microbench table does not describe the E4 geometry (HIGH-3);
- the D=256 four-arm script is structurally broken by an author-module identity bug, and its stated blocker is inaccurate (HIGH-1);
- the graph correctness comparison is post-6-step and lacks a capture-time INT8 assertion/same-state control (MEDIUM-1/2);
- the session speedups are underpowered ratio-of-medians on FP32 weights with stepwise prefill (MEDIUM-7).

The E4 D=128 behavior is preserved by the `_head_dim()` port by code inspection; the one-seed regression artifact is consistent but not a rigorous pre/post A/B, and its `gate_supported: true` is a degenerate n=1 bootstrap. No HIGH defect invalidates the 1.45x graph latency or the 2.91x exact conv kernel; the invalidations are confined to the NLL quality artifact, the GEMV shape table, and the (unreported) four-arm path.

*End of report. No source or artifact was modified.*

---

# FINAL CA VERDICT — post-`c158feb` corrections

**Date**: 2026-12-08 (after corrections, local UTC+8)
**Commit**: `c158feb` (`E30 corrections: valid 1024-token NLL, Direction C STOPPED at logit-drift gate, correct E4 GEMV shapes, paired cross-model stats`)
**Verdict**: **CONDITIONAL** — the **Direction C stop decision is accepted (PASS on governance)**; the corrected NLL v2, E4 GEMV shapes, cross-model paired numbers, and "not implemented" graph wording are accepted. No HIGH defect remains in the stop/governance claim or the corrected NLL; the GEMV **speedup range** is HIGH-risk because the uncommitted `block_n=16` v3 contradicts v2 (`o_proj` 0.60x, `gate_up` 0.90x vs v2 1.61x). The package still has disclosure/traceability conditions (§3); the v2/v3 reconciliation and paired-stat archive are the main follow-ups.

## 1. Correction-by-correction

| Prior finding | Status | Verification |
|---|---|---|
| **HIGH-1** `p6_cross_model.py` installs the bridge into the wrong author class | **RESOLVED** | File is absent from the tree and from `c158feb`. E30 §1.3 now says the full four-arm runtime was **not implemented**, not "D=128-only" or "infeasible"; the immediate capture error is the unpinned token H2D copy (`gdn340m_adapter.py:772`) plus state rebinding (`:693`). Correct down-scope. |
| **HIGH-2** NLL off-by-one / duplicated prompt / wrong tokenizer | **RESOLVED** | `p7_int8_nll.py:57-62` scores `target[0]` from the prefill logits; `:65-71` feeds `target[i]` and scores `target[i+1]`; no duplicated token. `:37-47` uses `checkpoints/tokenizer` (LlamaTokenizer, 32k), not the GDN-340M tokenizer. 1024 tokens scored, paired per-token deltas + 10k bootstrap CI (`:95-103`). |
| **HIGH-3** GEMV shapes not E4 | **RESOLVED for shapes; AT RISK for speedups** | `p7_int8_gemv.py:49-50` now uses `mlp_down 1024x2816` and `gate 168x1024`; v2 JSON matches. But the committed v2 still calls the default `block_n=8` (`:62`; `int8_gemv.py:53`), while `Int8Linear` uses `block_n=16` (`p7_int8_model.py:62`). A concurrent **uncommitted** v3 (`p7_int8_gemv_v3_20261208_161430.json`, script modified, `block_n=16`, 3 reps, `o_proj` added) gives `o_proj` 0.60x, `gate_up` 0.90x, `qkv` 1.02x, `down` 1.04x, lm_head 1.73x — contradicting the v2 `gate_up` 1.61x. The v2 1.04–1.63x range is not stable. |
| Graph JSON invalidity | **PARTIAL** | E30 §2.4/line 76 says only `_152953` is valid and the other two are invalid/not cited. **But** `e30_run_manifest.json` still lists `_152829`, `_152921`, the old `p7_int8_nll64_*`, and v1 GEMV/model with no `status`/`superseded_by`; the JSON files themselves carry no invalid marker. The doc is clear; the manifest is ambiguous. |
| Cross-model n=2 "1.033x/1.077x" ratio-of-medians | **RESOLVED numerically; PARTIAL traceability** | Doc now reports paired n=6 geomeans: 340M **1.079x [1.028,1.130]**, Kestrel **1.039x [0.990,1.077]**. I recomputed from the per-seed medians: 340M geomean 1.0795, 10k percentile bootstrap [1.0276,1.1299]; Kestrel 1.0385 [0.9900,1.0771]. Numbers match. But no script/JSON in `c158feb` computes the paired CI; `p6_cross_session.py:93-98` still computes a ratio of upper medians. |
| Graph "infeasible" | **RESOLVED wording** | E30 §1.3: "not implemented"; unpinned token tensor is fixable; state rebinding needs an arena port. Correct. |
| Direction C stop | **PASS** | `p7_int8_nll_v2...json`: `first_call_logit_rel_l2=0.0055623605`, `logit_drift_gate_1e-3=false`. `PHASE_II_PLAN.md:76` says abort on logit drift >1e-3; E30 §2.3, `EXPERIMENT_LOG.md` E30, and `FINAL_STATUS.md` all say STOPPED and forbid model/quality claims. |
| E4 `_head_dim` regression | **UNCHANGED / residual** | `p6_regression_headdim_20261208_152002.json` is still 1 seed × 4 tokens, `git_head=88c1746` (pre-commit), `code_sha256` covers only `p6_end_to_end_system.py`, no `triadic_gdn_decode.py` hash, no same-seed pre/post A/B; `gate_supported: true` is the degenerate n=1 bootstrap. The port remains behavior-preserving for E4 by inspection (module `HEAD_DIM=128`), but the D=256 bridge path is now gone with `p6_cross_model.py`. |
| INT8 API/tests | **UNCHANGED / residual** | `int8_gemv.py:52-58` still has no `K == w.shape[1]` check; `p7_int8_model.py:41-64` still has no `bias is None` guard and no buffers for `q`/`s`; no `tests/` coverage. Acceptable only because Direction C is stopped and the code is not a production path. |

## 2. Verified corrected numbers

**NLL v2** (`p7_int8_nll_v2_20261208_160009.json`)

- `prompt_len=128`, `target_len=1024`, `tokens_scored=1024`; BF16 NLL 7.337486, INT8 7.338162; mean delta **+0.0006756 nats**, paired 95% CI **[−0.0029278, +0.0042025]**.
- `quality_pass=true` against the pre-registered +0.05-nat margin (`p7_int8_nll.py:10,115-116`).
- `first_call_logit_rel_l2=0.00556236`, `logit_drift_gate_1e-3=false`; the stop is binding.
- The NLL alignment is correct. The first target's logits come from the prefill last position; the model body at T=128 uses BF16 fallback, while the `lm_head` sees a single token and is INT8 (`model.py:287`). The 0.005562 is therefore measured at the prefill last position with only the `lm_head` quantized (the T=128 body uses BF16 fallback); it is not the full-model first decode drift. The v1 model-level first decode drift was 0.005714/0.006531 (`p7_int8_model_20261208_152734.json`, `p7_int8_nll64_20261208_153031.json`); both exceed 1e-3, so the stop is robust. The doc should cite both to avoid implying 0.005562 is the full INT8 model's first decode.

**GEMV v2** (`p7_int8_gemv_v2_20261208_160217.json`)

- Shapes: `32000×1024`, `5632×1024`, `1024×2816`, `3136×1024`, `168×1024`; all rel-L2 0.00816–0.00913; all top-1 agree.
- Speedups: lm_head 1.631x, gate_up 1.611x, down 1.058x, qkv 1.036x, gate 1.624x. The shapes are now E4-correct.
- **Gate 1.62x is a baseline outlier, not a kernel win**: v2 BF16 0.086272 ms vs v1 0.031936 ms for the near-identical 160×1024 shape; INT8 is 0.05312 vs 0.050176 ms. The v1 gate was **0.64x**. A 5% shape change cannot explain a 2.7x slower BF16 baseline; the gate result should not be used as a robust speedup, and the doc's phrase "memory-bound-shape dependent (1.04–1.63x)" is inaccurate for a launch-bound 168-row GEMV.
- **BF16 baseline variance is large** for the same shapes across v1/v2: qkv BF16 0.080896 → 0.057312 ms; gate_up 0.079872 → 0.110560 ms; INT8 times are stable. The v2 speedup range is therefore sensitive to the BF16 baseline, not only the kernel. The doc reports the numbers without this variance.
- The model-relevant v2 speedups are lm_head/gate_up ~1.6x and down/qkv ~1.04–1.06x; the gate is below the 500k threshold and is not among the 97 quantized linears (`p7_int8_model.py:67-77`), so its 1.62x has no model-level meaning.
- **Concurrent uncommitted v3 (important):** `p7_int8_gemv_v3_20261208_161430.json` (script modified in the working tree, not in `c158feb`, the manifest, or the provenance) uses `block_n=16`, adds `o_proj 1024×1024`, and repeats 3×. Median speedups: lm_head 1.73x, gate_up **0.90x** (range 0.89–1.23), down 1.04x, qkv **1.02x** (range 0.70–1.03), `o_proj` **0.60x** (0.51–0.75), gate_below_threshold 0.67x. This contradicts the v2 gate_up 1.61x/gate 1.62x and shows that the v2 1.04–1.63x range is not a stable operator characterization; `o_proj` (1024×1024, ≥500k, so quantized in the model) is slower in v3. Do not publish the v2 range as the E4 operator result until v2/v3 are reconciled and the chosen run is committed.

**Conv geometry correction** (`E30...md:20`)

- The corrected doc now labels the `C=6144/D=512` case as a **synthetic width probe**, not the 1.3B checkpoint. The 1.3B config is `hidden_size=2048`, `num_heads=4`, `head_dim=256` → q/k/v each 1024 rows, so the q/k/v width is `C=3072/D=256`. **But** the 1.3B config has `use_short_conv=false`, and the adapter supplies a T8 synthetic identity conv (`gdn1300m_adapter.py:17,216-218,320-325`); it has no trained short conv to fuse. The `C=3072` case is the real GDN-340M/Kestrel conv width; the 1.3B only shares the q/k/v width. E30 line 20 should add the `use_short_conv=false` caveat. The 2.91x exactness at C=3072 remains operator-level only (no checkpoint instantiated).

**Cross-model paired** (from the n=6 artifacts)

- 340M: per-seed ratios `1.0055, 1.1100, 0.9855, 1.0924, 1.1269, 1.1685`; geomean **1.0795**, bootstrap [1.0276, 1.1299]; one regression (0.9855). Doc [1.028,1.130] matches.
- Kestrel: `1.0718, 1.1056, 0.9338, 1.0583, 1.0318, 1.0386`; geomean **1.0385**, bootstrap [0.9900, 1.0771]; one regression (0.9338). Doc [0.990,1.077] matches; CI includes 1.0, so "not significant" is correct.
- The doc's `two_pass`/`fused` columns (30.27/26.86; 28.17/26.81) are median-of-medians; dividing them gives 1.127/1.051, not the paired geomean. Label the columns or add the paired ratio to avoid a reader recomputing a different speedup.

**Stop** (`PHASE_II_PLAN.md:76`)

- Exact text: "If quality cannot be maintained (NLL floor gate, logit drift >1e-3, or greedy mismatch), abort Direction C."
- `logit_drift_gate_1e-3=false`; E30 §2.3/§3, `EXPERIMENT_LOG.md` E30, and `FINAL_STATUS.md` all say STOPPED and forbid model-level/quality-preserving claims. The NLL (+0.00068, CI including 0) is disclosed as supporting evidence only. This is the correct, conservative governance outcome.

## 3. Residual conditions (do not require re-running the stop evidence)

1. **`block_n`/v3**: the uncommitted v3 already uses `block_n=16` (matching `Int8Linear`) and adds `o_proj`, but it is not committed, manifested, or reflected in the doc/log. Commit it and update the table, or label v2 as the `block_n=8` characterization. The v3 medians (`o_proj` 0.60x, `gate_up` 0.90x, `qkv` 1.02x) mean the v2 "1.04–1.63x on E4 shapes" cannot stand as a general operator-level claim; narrow it to "lm_head/down are wins; qkv/gate_up/o_proj are neutral-to-slower in this run".
2. **Paired-stat archive**: add a small `p7`/`p6` analysis artifact or script that records the six per-seed ratios, the geomean, the bootstrap method/seed, and the CI for both checkpoints. The doc's numbers are reproducible, but `p6_cross_session.py:93-98` still implements the old ratio-of-medians.
3. **Invalid artifact status**: add `status: invalid/superseded` (or an explicit invalid list) for `p7_int8_graph_20261208_152829.json`, `_152921.json`, `p7_int8_nll64_20261208_153031.json`, and `p7_int8_gemv_20261208_152535.json` in `e30_run_manifest.json`; the doc marks them, the manifest does not.
4. **Drift provenance**: in E30 §2.2, state that 0.005562 is the prefill-output drift with only the `lm_head` quantized and cite the v1 full-model first decode 0.0057/0.0065 as the second, independent failure. The stop conclusion is unaffected.
5. **E4 regression**: add a hash of `triadic_gdn_decode.py` and, if the port is retained, a same-seed pre/post comparison; the current 1-seed/4-token artifact and `gate_supported` n=1 bootstrap are not sufficient for a code-change sign-off. The D=256 bridge path is now removed with `p6_cross_model.py`; record that the port has no D=256 validation.
6. **Code hygiene**: if the INT8 kernel/wrapper remain in the tree, add the `K` equality assert, the `bias is None` guard, `q`/`s` buffers, and the `tests/test_int8_gemv.py` edge cases. If Direction C is archived, mark the code "stopped/not for production" so its latent OOB/bias issues are not reused.
7. **Docstring/schema**: `p7_int8_gemv.py:3-4` still says `mlp_down 1024x5632` and `gate 160x1024`; the v2 JSON says `"schema": "p7_int8_gemv_v1"`. Correct both; they are low-risk but contradict the corrected shapes.
8. **Tokenizer provenance**: record the tokenizer SHA in the NLL artifact/provenance. `checkpoints/tokenizer` is the plausible E4 Llama-2 tokenizer (32k, `LlamaTokenizer`), and the v2 result is a paired A/B on the same tokens, so the delta is robust; the absolute NLL depends on the tokenizer choice.
9. **Conv 1.3B caveat**: E30 line 20 should state that the 1.3B config has `use_short_conv=false` and the adapter uses the T8 synthetic identity conv (`gdn1300m_adapter.py:17,216-218,320-325`), so C=3072 is the GDN-340M/Kestrel conv width; the 1.3B shares only the q/k/v width, and C=6144 remains a synthetic probe. This is a documentation accuracy fix, not a new experiment.

## 4. Final statement

**Direction C governance: PASS.** The pre-registered logit-drift stop condition at `PHASE_II_PLAN.md:76` is triggered, and the corrected evidence doc, experiment log, and status file all record the direction as STOPPED with model-level and quality-preserving claims forbidden. The corrected 1024-token NLL is a valid supporting measurement (+0.00068 nats, CI [−0.00293, +0.00420]) but does not override the drift gate. The corrected GEMV shapes and cross-model paired numbers are numerically correct, but the GEMV speedups are not stable across the committed v2 and the uncommitted `block_n=16` v3 (v3: `o_proj` 0.60x, `gate_up` 0.90x); the graph wording is correctly down-scoped to "not implemented".

**Corrected E30 evidence package: CONDITIONAL.** The three original HIGH findings are resolved in form: the NLL alignment is correct, the GEMV shapes are E4-correct, and the broken `p6_cross_model.py` path is removed with an honest "not implemented" statement. The GEMV **speedup range** is now HIGH-risk because the uncommitted v3 `block_n=16` run contradicts v2 (`o_proj` 0.60x, `gate_up` 0.90x); the stop decision is unaffected. The remaining items are traceability/disclosure and the v2/v3 GEMV reconciliation (the v3 run exists but is uncommitted). Until §3.1–§3.3 are closed, a reader using only the manifest can still pick an invalid graph/NLL artifact, and the GEMV numbers are unstable across v2/v3 (v2 gate 1.62x is a baseline outlier; v3 `o_proj` 0.60x, `gate_up` 0.90x). With those disclosures, the package is acceptable as an exploratory, stopped-direction record and must not support any paper-level INT8 or cross-model graph claim.

*Final CA verdict appended; no source or artifact was modified.*

---

# FINAL CA VERDICT — post-`64984a6` (v3)

**Date**: 2026-12-08 (after the v3 corrections, local UTC+8)
**Commit**: `64984a6` (`E30 v3: stable GEMV table (lm_head 1.73x only), self-describing NLL, paired cross-model artifact, graph caveat`)
**Verdict**: **CONDITIONAL** — conditional CA sign. The v3 evidence is numerically sound, the Direction C stop is correctly recorded, and the previously open EA/CA evidence conditions (GEMV `block_n`/`o_proj`, NLL self-description, paired-stat artifact, graph caveat) are closed. Two **mandatory documentation corrections** and two traceability items remain before any paper use. No experimental re-run is required.

## 1. What v3 closes

| Prior condition | Status | Verification |
|---|---|---|
| GEMV `block_n=8` / missing `o_proj` | **CLOSED** | `p7_int8_gemv_v3_20261208_161430.json`: 3 reps, `block_n=16`, adds `o_proj 1024×1024`. Stable: lm_head **1.73x [1.70,1.82]**; gate_up 0.90x [0.89,1.23], down 1.04x [1.02,1.04], qkv 1.02x [0.70,1.03], `o_proj` 0.60x [0.51,0.75], gate 0.67x [0.61,0.78]. E30 §2.1 matches the artifact. |
| NLL not self-describing | **CLOSED** | `p7_int8_nll_v3_20261208_161451.json`: 1024 per-token deltas (mean +0.0006756, CI [−0.0029278,+0.0042025]), tokenizer path + SHA256 `8eea70c4…`, text source, bootstrap seed 20261208/method, margin provenance. |
| Cross-model paired stats not archived | **CLOSED** | `p6x_paired_analysis_20261208_161655.json` + `analyze_cross_model_session.py`: 340M 1.07947 [1.02757,1.12992]; Kestrel 1.03855 [0.98997,1.07711]; 1/6 regressions each. E30 §1.2 matches. |
| Graph constant-token caveat | **CLOSED** | E30 §2.4: the valid `_152953` run repeats the same final prompt token for five warmups and the capture; 5.9% is constant-token repeat drift, not an autoregressive decode. 1.45x remains exploratory only. |
| Direction C stop | **CLOSED** | `p7_int8_nll_v3` `first_call_logit_rel_l2=0.0055623605`, `logit_drift_gate_1e-3=false`; `PHASE_II_PLAN.md:76`; E30 §2.3, `EXPERIMENT_LOG` E30, `FINAL_STATUS` all say STOPPED and forbid model/quality claims. |
| `p6_cross_model.py` / graph wording | **CLOSED** | File removed; E30 §1.3 says "not implemented", unpinned H2D at `gdn340m_adapter.py:772`, state rebind at `:693`. |
| Manifest hashes | **CLOSED for integrity** | All 18 `e30_run_manifest.json` SHA256 values match the files (verified). |

## 2. Mandatory corrections before any paper use

1. **E30 §3 permitted GEMV claim is still the superseded v2 range (HIGH, claim boundary).** Line 86 still says: "INT8 weight-only GEMV is **1.04-1.63x faster** on the E4 GEMV shapes." This is exactly the `block_n=8` v2 range the correction says is no longer cited; it contradicts E30 §2.1 and the v3 artifact (only lm_head 1.73x; other shapes 0.60-1.04x). Replace it with the v3 wording, e.g. "INT8 weight-only GEMV is a stable 1.73x only on lm_head; the other E4 GEMV shapes are neutral-to-slower (0.60-1.04x)." Until this line is fixed, the document's own "Permitted" section authorizes a false claim; do not cite it.
2. **E30 §2.2 cites the wrong NLL artifact (HIGH, traceability).** Line 56 says `p7_int8_nll_v2_*.json`, but the fields the doc describes — tokenizer path/SHA, text source, bootstrap seed/method, and all 1024 per-token deltas — exist only in `p7_int8_nll_v3_20261208_161451.json`; the v2 file is 598 bytes and has none of them. Change the citation to v3 (or add v3 and mark v2 superseded).
3. **Manifest status flags (MEDIUM, EA condition 9).** `e30_run_manifest.json` still lists `p7_int8_graph_20261208_152829.json`, `_152921.json`, `p7_int8_nll64_20261208_153031.json`, and the v1/v2 GEMV/NLL/model artifacts with no `status: invalid/superseded`. E30 line 77 says only `_152953` is valid; the manifest does not. Add flags or an explicit invalid/superseded list.
4. **1.3B conv caveat (MEDIUM, doc accuracy).** E30 line 20 says the 1.3B conv width is C=3072. The 1.3B config has `use_short_conv=false`, and the adapter supplies the T8 synthetic identity conv (`gdn1300m_adapter.py:17,216-218,320-325`); it has no trained short conv to fuse. C=3072 is the GDN-340M/Kestrel conv width; the 1.3B shares only the q/k/v width. Add the caveat so the 2.91x conv result is not attributed to a trained 1.3B conv.
5. **EA sign-off refresh (MEDIUM, governance).** The EA final section in `reviews/ea_direction_c_20261208.md` is still the post-`c158feb`/v2 text (it lists `o_proj` missing and `block_n=8` as open). v3 closes those; the EA narrative should be refreshed to `64984a6` before the five-role chain is complete. A CA sign does not substitute for EA sign-off.

## 3. Low-priority consistency fixes

- `p7_int8_gemv.py:3-4` docstring still says `mlp_down 1024x5632` and `gate 160x1024`; the executed v3 shapes are 2816/168.
- `p7_int8_gemv_v3...json` and `p7_int8_nll_v3...json` still declare `schema: p7_int8_gemv_v1` / `p7_int8_nll_v2`; update to v3.
- E30 §4 line 98 says the artifacts have no ckpt SHA; `e30_provenance.json` now records ckpt/git/GPU/torch/triton/script hashes. The individual artifacts still lack `exit_code`; clarify.
- `p7_int8_nll.py` docstring says "pre-registered here"; the artifact correctly says "prospectively specified ... no separate dated freeze". Align the wording.
- `p7_int8_gemv.py` has a duplicated `deq_err = cmp(...)` line in the v3 diff; harmless, but clean it.

## 4. Verified numbers (v3)

- **GEMV v3**: 6 shapes, 3 reps, `block_n=16`; output rel-L2 0.0082–0.0091; top-1 all agree. lm_head 1.7312x [1.7018,1.8178]; gate_up 0.9017x [0.8901,1.2267]; down 1.0400x [1.0196,1.0400]; qkv 1.0185x [0.6962,1.0330]; `o_proj` 0.6034x [0.5125,0.7497]; gate (below threshold) 0.6735x [0.6111,0.7844]. Only lm_head is a stable sizable win.
- **NLL v3**: prompt 128, target 1024, `tokens_scored=1024`; BF16 7.337486, INT8 7.338162; delta +0.0006756; percentile bootstrap 10k, seed 20261208, CI [−0.0029278,+0.0042025]; tokenizer SHA `8eea70c4…` matches `checkpoints/tokenizer/tokenizer.json`; first-call drift 0.005562; gate false.
- **Paired cross-model**: 340M 1.07947 [1.02757,1.12992], 1/6 regressions; Kestrel 1.03855 [0.98997,1.07711], 1/6, CI includes 1.0 (not significant). n=6, 12 tokens/seed.
- **Stop**: `PHASE_II_PLAN.md:76`; the 0.005562 drift is >1e-3; Direction C STOPPED; NLL is supporting only.
- **Graph**: only `_152953` valid; 6.3427 ms BF16 vs 4.3745 ms INT8 = 1.45x; 5.9% constant-token repeat drift; exploratory, not quality-preserving.

## 5. Final statement

**CONDITIONAL (conditional CA sign).** The v3 evidence is internally consistent and closes the substantive CA/EA conditions: the GEMV table is now the correct model block size with `o_proj` included and shows the honest result (only lm_head 1.73x; other shapes 0.60–1.04x), the NLL artifact is self-describing with 1024 per-token deltas and tokenizer SHA, the paired cross-model analysis is committed, and the graph caveat is correct. The Direction C stop at the 1e-3 logit-drift gate is the binding verdict and is recorded correctly. The package must not be cited as a model-level or quality-preserving INT8 result, and it must not be composed with P6's 4.84x.

The remaining blockers are documentary, not experimental: E30 §3 line 86 still authorizes the superseded 1.04–1.63x GEMV range, and E30 §2.2 still cites the v2 NLL artifact that lacks the fields the doc describes. Fix those two lines, add the manifest status flags and the 1.3B `use_short_conv=false` caveat, and refresh the EA final section to v3; then the package is a sound exploratory, stopped-direction record and the CA sign can be made unconditional. Until then: **CONDITIONAL**.

*Final CA verdict appended; no source or artifact was modified.*

---

# FINAL CA VERDICT — post-`5342990` (final document fixes)

**Date**: 2026-12-08 (after the `5342990` fixes, local UTC+8)
**Commit**: `5342990` (`E30 final doc fixes: v3 GEMV/NLL references, manifest status flags, 1.3B use_short_conv caveat`)
**Verdict**: **CONDITIONAL** — the two HIGH E30 document blockers are verified fixed, and the v3 numerical evidence is clean. Two artifact-integrity blockers remain before an unconditional SIGN: the provenance sidecar is stale, and the manifest marks the invalid 64-token NLL artifact `current` (with partial-only status for the 16-token model artifact). Both are documentation/provenance fixes; no re-runs are required.

## 1. Verified fixes

- **E30 line 56** now cites `p7_int8_nll_v3_*` and states v2 is superseded; the v3 artifact carries tokenizer path/SHA, text source, bootstrap seed/method, and all 1024 per-token deltas. Verified against `p7_int8_nll_v3_20261208_161451.json`.
- **E30 line 86** now states: stable **1.73x [1.70,1.82] on lm_head only**; other E4 shapes **0.60–1.04x**. This matches E30 §2.1 and `p7_int8_gemv_v3_20261208_161430.json`; the old 1.04–1.63x range is gone from the Permitted section.
- **E30 line 20** now says the 1.3B checkpoint has `use_short_conv=false` and q/k/v width C=3072; C=6144 is synthetic. This is the correct caveat.
- **Manifest statuses** are present for all 18 entries: n=2 sessions `superseded_by_n6`; v1/v2 GEMV `superseded_by_v3`; graph `_152829`/`_152921` `invalid`; `_152953` `exploratory_valid`; v3 GEMV/NLL, paired analysis, and analysis script `current`; hashes all match.
- **v3 evidence** is internally consistent: GEMV 3 reps at `block_n=16` with `o_proj`; NLL 1024 tokens; paired analysis 340M 1.07947 [1.02757,1.12992], Kestrel 1.03855 [0.98997,1.07711]; graph 1.45x with constant-token-repeat caveat; Direction C STOPPED at the 1e-3 drift gate.

## 2. Exact remaining blockers

1. **Provenance sidecar is stale (HIGH).** `e30_provenance.json` still has `"git_head": "c158feb…"`, the old `p7_int8_gemv.py` hash `433b6d36…` (current `342656a1…`), the old `p7_int8_nll.py` hash `4b68b431…` (current `d7e2e62f…`), and no `analyze_cross_model_session.py` entry (current `7ceafe4c…`). The manifest marks `e30_provenance.json` as `current` and hashes the stale file, so the v3 artifacts are not tied to their producing code. Update `git_head` to `5342990`, refresh the two script hashes, add the analysis script, re-hash the sidecar, and update its manifest entry. This was EA §7.2.3; it is the main reason the EA could not sign.
2. **Manifest marks the invalid 64-token NLL `current` (HIGH).** `p7_int8_nll64_20261208_153031.json` has `status: "current"`, but E30 §3 Forbidden explicitly says "Using the invalid 16/64-token NLL…" is forbidden; this is the off-by-one 64-token NLL. Set it to `invalid_off_by_one`/`superseded_by_v3`. If its timing (0.91x) is still used in E30 §2.4, add a scoped `timing_valid_nll_invalid` status or a timing-only artifact; a whole-artifact `current` is misleading and contradicts the document.
3. **Partial status for the 16-token model artifact (MEDIUM).** `p7_int8_model_20261208_152734.json` is `invalid_off_by_one`; its NLL is invalid, but its timing (0.98x) and first-step logits (0.005714) are cited in E30 §2.4/§2.3. A whole-artifact invalid status leaves the eager timing and the full-model first-step drift without a current artifact. Use a scoped status (`timing_valid_nll_invalid`) or a timing-only extraction; keep the NLL forbidden.
4. **EA review refresh (governance, MEDIUM).** `reviews/ea_direction_c_20261208.md` §7 is post-64984a6; `5342990` resolves its §7.2 items 1–2, but §7.5 still says not signed and §7.2 item 3 (provenance) remains. Add a `5342990` addendum/refresh before the five-role chain is complete. A CA sign does not substitute for EA sign-off.
5. **Lower-priority disclosures (not SIGN blockers once the above are fixed):** `p6x_paired_analysis_20261208_161655.json` is UTF-16LE with BOM (standard `json.load` needs `encoding="utf-16"`); E30 §4 line 98 still says there is no ckpt/git SHA in the JSON while `e30_provenance.json` has them; `p7_int8_gemv.py:3-4` still lists the old 5632/160 shapes; the v3 GEMV/NLL artifacts still declare `schema` v1/v2; the duplicated `deq_err` line remains. These are cleanup, not evidence defects.

## 3. Final statement

The two HIGH document blockers are fixed: E30 now cites the self-describing NLL v3, the Permitted GEMV claim matches the stable v3 table, the 1.3B caveat is correct, and the manifest has status flags. The v3 GEMV/NLL/paired/graph evidence and the Direction C stop are sound. The package is **not yet SIGN-clean** for two artifact-integrity reasons: the provenance sidecar still hashes the pre-v3 scripts and the old `c158feb` head, and the manifest labels the invalid 64-token NLL `current` while leaving the 16-token model artifact only partially represented. Fix the provenance sidecar and the two status entries (plus the EA `5342990` addendum), and the CA sign becomes unconditional. Until then: **CONDITIONAL**.

*Final CA verdict appended; no source or artifact was modified.*

---

# FINAL CA VERDICT — post-`9dab064` (v4)

**Date**: 2026-12-08 (after the v4 fixes, local UTC+8)
**Commit**: `9dab064` (`E30 v4: corrected schemas, v4 GEMV/NLL + paired v2 analysis, refreshed provenance (current hashes), manifest 21 entries`)
**Verdict**: **CONDITIONAL** — the v4 artifacts and provenance are clean and the stop evidence is sound, but the v4 GEMV numbers have not been carried into the E30 claim boundary/status/log, and the manifest hash for the analysis script is stale. Both are documentation/integrity fixes; no re-runs are required.

## 1. Verified clean in `9dab064`

- **Provenance**: `e30_provenance.json` schema `e30_provenance_v3`; `git_head_at_generation=5342990`; `ckpt_sha256=295ecd66…`; current script hashes match the files: `p7_int8_gemv.py 88ab0eff…`, `p7_int8_nll.py 561044a4…`, `analyze_cross_model_session.py c6e4c609…`.
- **Manifest statuses**: `p7_int8_nll64 → invalid_off_by_one`; `p7_int8_model_152734 → timing_valid_nll_invalid`; v3 GEMV/NLL `superseded_by_v4`; v4 GEMV/NLL, paired v2, provenance, analysis script `current`; nll16 absent; graph `_152829`/`_152921` invalid; `_152953` exploratory_valid; n=2 sessions superseded_by_n6.
- **v4 GEMV** (`p7_int8_gemv_v4_20261208_162904.json`, schema `p7_int8_gemv_v4`): lm_head **1.7467x [1.7129,1.8806]**; gate_up 1.1667x [1.1396,1.1847]; down 1.2157x [1.1961,1.6154]; qkv 0.9259x [0.9259,0.9265]; o_proj 0.7959x [0.6670,0.8817]; gate 0.7451x [0.7072,0.7600]. E30 §2.1 matches.
- **v4 NLL** (`p7_int8_nll_v4_20261208_162910.json`, schema `p7_int8_nll_v4`): 1024 tokens; delta +0.0006756; CI [−0.0029278,+0.0042025]; tokenizer SHA `8eea70c4…`; 1024 per-token deltas; bootstrap seed/method; margin provenance; first-call drift 0.005562; gate false. E30 §2.2 matches.
- **Paired v2** (`p6x_paired_analysis_v2_20261208_163140.json`, ASCII, relative path in `analyze_cross_model_session.py`): 340M 1.07947 [1.02757,1.12992]; Kestrel 1.03855 [0.98997,1.07711]; 1/6 regressions each. E30 §1.2 matches.
- **E30 caveats**: §1.2 upper-median/FP32-stepwise note; §1.1 1.3B `use_short_conv=false` caveat; §2.2 token-level CI caveat and lm_head-only drift provenance. Good.

## 2. Exact remaining blockers

1. **E30 §3 Permitted line 87 still carries the superseded v3 GEMV numbers (HIGH, claim boundary).** It says "stable **1.73x [1.70,1.82]** on lm_head only; the other E4 shapes are **0.60-1.04x**." The v4 table immediately above (and `p7_int8_gemv_v4_20261208_162904.json`) says lm_head **1.75x [1.71,1.88]** and the other shapes **0.75-1.22x** (unstable). The Permitted section is the claim boundary; it must be updated to the v4 numbers before any citation.
2. **`EXPERIMENT_LOG.md:502` and `FINAL_STATUS.md:70` still carry the v3 numbers (HIGH, status consistency).** Both say lm_head 1.73x [1.70,1.82] and other shapes 0.60-1.04x. Update them to the v4 stable/honest range (lm_head 1.75x [1.71,1.88]; other shapes 0.75-1.22x unstable), or explicitly mark the v3 lines superseded. A reader using `FINAL_STATUS.md` currently gets a range that contradicts the v4 artifact.
3. **Manifest hash for `analyze_cross_model_session.py` is stale (HIGH, artifact integrity).** The manifest entry is `sha256=7ceafe4c…`, `bytes=1154`, `status=current`; the committed v2 script is `c6e4c609…`, `1356` bytes (the provenance has the correct hash). Update the manifest hash/bytes and re-verify 21/21 entries. This is the only hash mismatch among the 21 entries.
4. **EA review refresh (governance, MEDIUM).** `reviews/ea_direction_c_20261208.md` §7 is still the pre-`9dab064` text (stale provenance, `nll64` current, v3 schemas). The v4 commit closes those; add a `9dab064` addendum before the five-role chain is complete. This is not a CA evidence blocker but the EA sign-off is not yet for the v4 package.

## 3. Lower-priority disclosures (not blockers once §2 is fixed)

- E30 §4 line 99 still says the artifacts have no ckpt/git SHA; `e30_provenance.json` now has them. The individual artifacts still lack `exit_code`; state that precisely.
- The v1/v2/v3 superseded artifacts remain in the manifest with correct statuses; that is fine, but a reader should use only the `current` v4 entries.
- `p7_int8_nll64` is `invalid_off_by_one`; E30 §2.4's 0.91x and §2.2's 0.0065 are taken from it. If those timing/logits values are retained, give them a `timing_valid_nll_invalid`/logits-valid scope or cite a timing-only extraction; otherwise use only the 0.98x/0.0057 from the model artifact. This is a provenance-scope issue, not a numerical one.
- The v4 GEMV table's `mlp_gate_up`/`mlp_down` gains (1.17x/1.22x) are numerically present but the same-run ranges are narrow only for gate_up and wide for down; keep the "unstable" qualifier and do not turn them into a general model-level claim. Only lm_head is a stable sizable operator gain.
- The obsolete `p7_int8_gemv.py` duplicate `deq_err` line and the `p7_int8_nll.py` "pre-registered" wording are cleanup; the v4 artifacts/schemas are correct.

## 4. Final statement

**CONDITIONAL (not SIGN).** The v4 evidence, schemas, provenance, paired analysis, and stop verdict are clean, and the two prior HIGH document blockers are fixed in the v4 table/NLL citation. The package is not yet SIGN-clean because the **v4 GEMV numbers are not propagated to the claim boundary/status/log** (`E30:87`, `EXPERIMENT_LOG:502`, `FINAL_STATUS:70` still say 1.73x/0.60-1.04x), and the **manifest hash for `analyze_cross_model_session.py` is stale** (`7ceafe4c…/1154` vs `c6e4c609…/1356`). Fix those three v3 references and the one manifest hash, add the EA `9dab064` addendum, and the CA sign becomes unconditional. Until then: **CONDITIONAL**.

*Final CA verdict appended; no source or artifact was modified.*

---

# FINAL CA VERDICT — post-`6fb6b23` (v4 provenance/manifest)

**Date**: 2026-12-08 (after the provenance/manifest refresh, local UTC+8)
**Commit**: `6fb6b23` (`E30 provenance v4: refresh GEMV hash after duplicate removal; manifest 21/21`) on top of `e5e832b`
**Verdict**: **CONDITIONAL** — all previously reported blockers are verified fixed except one stale line in `EXPERIMENT_LOG.md`. The v4 evidence, provenance, manifest, and E30 claim boundary are clean; fix the log line (and the EA addendum) and the CA sign becomes unconditional.

## 1. Verified clean in `6fb6b23`

- **E30 §3 line 87** is v4: lm_head **1.75x [1.71,1.88]**, other E4 shapes **0.75-1.22x**. This matches E30 §2.1 and `p7_int8_gemv_v4_20261208_162904.json`.
- **E30 §2.1 prose** is reworded: lm_head largest/most run-stable; gate_up/down >1 in v4 but run-sensitive; qkv/o_proj/gate slower.
- **E30 §2.4** cites only the `timing_valid_nll_invalid` 0.98x and the 0.0057 full-model first-step drift; the invalid 0.91x/0.0065 run is not cited in the E30 doc. **E30 §2.2 line 64** cites 0.0057 only.
- **`EXPERIMENT_LOG.md:502`** and **`FINAL_STATUS.md:70`** use the v4 GEMV set (1.75x/[1.71,1.88], 0.75-1.22x).
- **Manifest**: 21 entries, 21/21 SHA256 and byte counts match; `analyze_cross_model_session.py` is `c6e4c609…/1356`; statuses are correct (`nll64 invalid_off_by_one`, model `timing_valid_nll_invalid`, v3 `superseded_by_v4`, v4/paired-v2 `current`).
- **Provenance**: schema `e30_provenance_v4`, `git_head_at_generation=e5e832b`, ckpt SHA `295ecd66…`, GEMV hash `fec12fd2…` (matches current after duplicate removal), NLL `561044a4…`, analysis script `c6e4c609…`.
- **Duplicate `deq_err`** removed; only one occurrence remains (`p7_int8_gemv.py:67`).
- **v4 GEMV/NLL/paired v2** schemas and numbers verified; paired v2 is ASCII with a relative-path script.

## 2. Exact remaining blocker

1. **`EXPERIMENT_LOG.md:505` still says "Exploratory timing: eager 0.91-0.98x."** The 0.91x came from the invalid 64-token NLL (`p7_int8_nll64_20261208_153031.json`, now `invalid_off_by_one`), and the correction says the invalid 0.91x/0.0065 is not cited. E30 §2.4 is correct (0.98x only), but the log still advertises the invalid lower bound. Change it to "eager 0.98x" (or explicitly mark 0.91x invalid/superseded); no re-run is required. This is the only remaining numeric/claim inconsistency.

## 3. Governance/cleanup notes (not CA evidence blockers once §2 is fixed)

- `reviews/ea_direction_c_20261208.md` §8 is still the pre-`6fb6b23` text (it says the claim/status docs still carry v3 and the manifest analysis hash is stale; `6fb6b23` fixes both). Add a `6fb6b23` addendum before the five-role chain is complete. A CA sign does not substitute for EA sign-off.
- E30 §4 line 99 still says the artifacts have no ckpt/git SHA; `e30_provenance.json` now has them. The individual experiment JSONs still lack `exit_code`; state that precisely.
- The v4 `mlp_gate_up`/`mlp_down` gains (1.17x/1.22x) are present but run-sensitive (v3 measured 0.90x/1.04x); keep the "unstable" qualifier and do not turn them into a model-level claim. Only lm_head is a stable sizable operator gain.

## 4. Final statement

**CONDITIONAL (not SIGN).** The v4 evidence, schemas, provenance, manifest, claim boundary, E30 §2.4, `FINAL_STATUS`, and `EXPERIMENT_LOG:502` are clean. The sole remaining claim inconsistency is `EXPERIMENT_LOG.md:505`'s "eager 0.91-0.98x," which still cites the invalid 64-token run's 0.91x. Fix that line and add the EA `6fb6b23` addendum; then the CA sign becomes unconditional. Until then: **CONDITIONAL**.

*Final CA verdict appended; no source or artifact was modified.*

---

# FINAL CA SIGN — post-`fae79f9` (v4)

**Date**: 2026-12-08 (final, local UTC+8)
**HEAD**: `fae79f9` (`E30 provenance: record GEMV generation-hash note (88ab0eff pre-cleanup vs fec12fd2 committed); log 0.91x removed`)
**Verdict**: **SIGN (CA)** — the E30 exploratory, stopped-direction record is accepted for the audited scope. This sign does **not** authorize a model-level INT8 speedup, a quality-preserving claim, or a cross-model graph claim.

## 1. Final closure check

| Prior blocker | Status | Evidence |
|---|---|---|
| E30 §3 Permitted GEMV range still v3 | **CLOSED** | Line 87: lm_head **1.75x [1.71,1.88]**; other E4 shapes **0.75-1.22x**; matches `p7_int8_gemv_v4_20261208_162904.json` and E30 §2.1. |
| §2.1 prose | **CLOSED** | lm_head largest/most run-stable; gate_up/down >1 in v4 but run-sensitive (v3 0.90x/1.04x); qkv/o_proj/gate slower. |
| `EXPERIMENT_LOG:505` / `FINAL_STATUS:70` stale 0.91x/v3 | **CLOSED** | Log: eager 0.98x (`timing_valid_nll_invalid` model artifact); 0.91x from invalid 64-token NLL not cited. Status: v4 set 1.75x [1.71,1.88], other 0.75-1.22x. |
| E30 §2.4 / §2.2 drift provenance | **CLOSED** | §2.4 uses only 0.98x; §2.2 uses 0.0057; no 0.91x/0.0065 citation. |
| Manifest analysis-script hash | **CLOSED** | `analyze_cross_model_session.py` = `c6e4c609…/1356`; 21/21 manifest hashes and byte counts verified. |
| Provenance/GEMV generation hash | **CLOSED with note** | `e30_provenance_v4`: git `e5e832b`, ckpt `295ecd66…`, current script hashes (`p7_int8_gemv fec12fd2…`, NLL `561044a4…`, analysis `c6e4c609…`), and `generation_note` for v4 GEMV generated by `88ab0eff…` with only the idempotent duplicate `deq_err` removed. Verified diff: one duplicate line only; numbers unaffected. |
| Duplicate `deq_err` | **CLOSED** | `e5e832b` diff shows only `- deq_err = cmp(...)`; current file has one assignment. |
| EA sign-off | **CLOSED** | `reviews/ea_direction_c_20261208.md` §9: **SIGN (EA)** for the exploratory E30 record only. |

## 2. Residual non-blocking notes

1. **Literal generation provenance**: the v4 GEMV artifact was produced by `88ab0eff…` (pre-cleanup) and the committed script is `fec12fd2…`. The provenance records both hashes and the idempotent duplicate-only diff; numbers are unaffected. A literal byte-for-byte rerun is not required for this exploratory record; if a paper table ever needs it, regenerate with `fec12fd2…`.
2. **Artifact metadata**: individual E30 JSONs still lack P6-style `exit_code`/per-artifact env metadata; `e30_provenance.json` covers git base, checkpoint SHA, GPU, torch/triton, and script hashes. This is the acknowledged exploratory-record gap.
3. **Scope**: only the E30 v4 operator/stop record is signed. The 1.45x graph timing is exploratory and constant-token-repeat; no model-level INT8 speedup, no quality-preserving claim, no cross-model graph claim, and no composition with P6's 4.84x.

## 3. Sign-off

**SIGN (CA).** The E30 evidence is now internally consistent: the v4 GEMV table is the honest operator result (only lm_head is a stable sizable gain at 1.75x; other shapes 0.75-1.22x and run-sensitive), the v4 NLL is a self-describing 1024-token paired check with tokenizer SHA and per-token deltas, the cross-model paired analysis is committed and reproducible, the provenance/manifest are current, and the Direction C stop is correctly enforced at the pre-registered 1e-3 logit-drift gate. The remaining notes are provenance/metadata hygiene, not claim or numeric defects. This is a CA sign for the exploratory, stopped-direction record only; the paper-level claim boundary in E30 §3 and §4 remains binding.

*Final CA sign appended; no source or artifact was modified.*

---

# POST-SIGN ADDENDUM — `628264f`

**CA SIGN remains valid at `628264f`.**

- **Manifest entry 22 acknowledged.** `p6_regression_headdim_20261208_152002.json` is `status: exploratory_control_n1_not_cited`. It was added after the CA/EA/RM signs as a 1-seed/4-token control, is not cited in `E30_DIRECTION_C_EVIDENCE.md`, `FINAL_STATUS.md`, or `EXPERIMENT_LOG.md` (verified by search), and does not enter any E30 claim. `e30_provenance.json` v5 `manifest_notes` records it; manifest **22/22** hashes and byte counts verify. Its n=1 `gate_supported`/CI is degenerate, which is exactly why the `not_cited` status is correct.
- **Post-sign copyedits are disclosure-only.** E30 header says CA/EA/DA/RM/NP all SIGN; E30 §1.2/line 86, `FINAL_STATUS:69`, and `EXPERIMENT_LOG:498` add the n=6 t-CI caveat (340M t-CI lower **1.006**, borderline; Kestrel non-significant); E30:87 and `FINAL_STATUS:70` give the GEMV **median 0.75-1.22x** with observed run range **0.67-1.62**; provenance v5 adds cross-model checkpoint SHAs `gdn340m 57845cde…` / `kestrel 9a4ef958…`.
- **No numeric changes.** lm_head **1.75x [1.71,1.88]**; NLL **+0.00068 [−0.00293,+0.00420]**; session **1.079x / 1.039x** (with the new t-CI caveat); stop **0.00556 > 1e-3**. The copyedits tighten disclosure, not the numbers.

**SIGN (CA) remains valid at `628264f`** for the exploratory, stopped-direction E30 record only; no model-level INT8, quality-preserving, or cross-model graph claim is authorized. Entry 22 is acknowledged as an uncited post-sign control and does not alter the signed claim set.

*Post-sign addendum appended; no source or artifact was modified.*

---

# POST-SIGN REMEDIATION ADDENDUM — `ba82337`

**CA SIGN remains valid at `ba82337`.**

- **Entry 22 acknowledged.** `p6_regression_headdim_20261208_152002.json` (`status: exploratory_control_n1_not_cited`) is a post-sign 1-seed/4-token control; it is not cited in `E30_DIRECTION_C_EVIDENCE.md`, `FINAL_STATUS.md`, or `EXPERIMENT_LOG.md` and enters no E30 claim. Its n=1 `gate_supported`/CI is degenerate, so `not_cited` is correct. It is annotated in `e30_artifact_status_20261208.json` and `e30_provenance.json` v6 `manifest_notes`.
- **Post-sign edits are documentation/provenance/code-hygiene; there are no changes to the signed numeric results and no claim expansions.** The committed post-sign work (`155ae6c` synthetic-width labels, `4df796c` traceability/declaration, `a4a972c` single-run/`torch_chain` disclosure, per-instance `_head_dim`, shape asserts, fail-closed paired analysis v3, status sidecar, provenance v6) leaves the signed numbers untouched: lm_head **1.75x [1.71,1.88]**; NLL **+0.00068 [−0.00293,+0.00420]**; session **1.0795 [1.0276,1.1299] / 1.0385 [0.9900,1.0771]**; drift **0.00556 > 1e-3** → **STOPPED**. The conv-kernel claim is further restricted to all-synthetic/no-checkpoint width probes (a tightening within the signed kernel-level scope); the session table's per-mode ms are now geomeans, with the signed paired statistic unchanged. New caveats (real-weight lm_head rel-L2, t-CI/Bonferroni) are disclosures, not claim expansions.
- **Provenance/manifest.** `e30_provenance.json` v6 records generation `5342990`, freeze `e5e832b`, base `88c1746`, and worktree/blob/`scripts_at_generation` hashes; `p6x_paired_analysis_v3_20261208_212057.json` reproduces the same paired stats and adds t-CI/input-SHA metadata; the status sidecar has **22 annotations** marking invalid NLL/graph fields uncitable. The committed manifest is **24/24** entries hash- and byte-verified (entry 22 is the uncited control; entries 23–24 are the paired-v3 analysis and the status sidecar), not 22/22; **22** is the sidecar annotation count. No change to the signed numeric results or claim set.
- **Scope unchanged.** **SIGN (CA) remains valid at `ba82337`** for the exploratory, stopped-direction E30 record only; no model-level INT8, quality-preserving, or cross-model graph claim, and no composition with P6's 4.84x.

*Remediation addendum appended; no source or artifact was modified.*
