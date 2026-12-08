# EA Direction C / Cross-Model Protocol Audit (E30 / SEAL)

**Role**: Experiment Auditor (EA)
**Date**: 2026-12-08 (local, UTC+08:00; JSON timestamps are UTC)
**Audit snapshot**: `HEAD = f031504` ("E30 exploratory: cross-model checks + INT8 weight-only GEMV"), working tree clean; artifacts read as committed
**Objects**: `p4_cross_model_conv_*`, `p6x_session_*` (n=2 and n=6), `p7_int8_gemv_*`, `p7_int8_model_*`, `p7_int8_nll64_*`, `p7_int8_graph_*`, `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md`, `FINAL_STATUS.md` §E30, `EXPERIMENT_LOG.md` E30
**Verdict**: **CONDITIONAL** overall. **PASS** for the INT8 GEMV operator-level comparison and for the eager 0.91–0.98x result as an honest negative (with wording fixes). **CONDITIONAL** for the cross-model session and the conv geometry claims. **FAIL** for the NLL quality evidence and for the graph+INT8 correctness/quality claim as currently worded; the 1.45x timing itself is reproducible and may be reported only as a within-graph throughput observation.

Read-only audit. No GPU experiment was run. I parsed the JSON artifacts directly, recomputed the paired statistics, inspected the producing scripts and kernels, and re-verified every manifest hash. The only repo file written is this report.

---

## 0. Verdict summary

| Component | Verdict | One-line basis |
|---|---|---|
| INT8 GEMV microbench (`p7_int8_gemv_*`) | **PASS (operator-level, with disclosure)** | Same-GPU, same-input BF16 cuBLAS vs Triton W8A16; per-output-channel symmetric; fair as a kernel characterization. Must state the 0.64x gate and the `block_n` mismatch. |
| Eager model-level 0.91–0.98x (`p7_int8_model_*`, `p7_int8_nll64_*`) | **PASS as honest negative; CONDITIONAL wording** | Two single runs, different prompt lengths, no CI; 0.91x is dominated by BF16 variance (31.0 vs 33.4 ms while INT8 stays 34.0–34.1 ms). Launch-overhead diagnosis is supported, not directly decomposed. |
| Graph+INT8 1.45x (`p7_int8_graph_*`) | **CONDITIONAL for timing; FAIL for correctness/quality claim** | Timing reproducible 1.4499–1.4517x across three runs; 152921 is provably all-zero logits, 152829 is unverifiable (no norm/SHA fields), only 152953 is valid; that run is a constant-token repeat with 5.9% logit drift, 59x the plan's 1e-3 stop condition. |
| NLL delta (`p7_int8_nll64_*`, `p7_int8_model_*`) | **FAIL as quality evidence** | 64 evaluations (not 63; 16 in the short run), targets shifted by one token, wrong tokenizer for the E4 checkpoint, no per-token deltas/CI, 0.06% effect. Not evidence of non-inferiority or equivalence. |
| Cross-model session n=2/n=6 (`p6x_session_*`) | **CONDITIONAL; n=2 insufficient** | Reported 1.033x/1.077x are ratios of upper medians, not paired estimates. Paired geomeans: 1.06x (n=2, CIs meaningless), 1.08x [1.01,1.16] (340M n=6), 1.04x [0.98,1.10] (Kestrel n=6); one seed per checkpoint regresses. Need ~32–45 seeds for a ±2% CI. |
| Graph-infeasible negative (`graph_feasibility` in `p6x_session_*`) | **CONDITIONAL; down-scope** | Capture fails at the per-step token tensor's unpinned H2D copy (`gdn340m_adapter.py:772`), a fixable static-input issue. State rebinding is a separate multi-step design issue. Not ported, so "not implemented", not "infeasible". |
| Conv 2.91x (`p4_cross_model_conv_*`) | **PASS operator-level; CONDITIONAL label** | Bit-exact (0.0 rel-L2) at C=3136/3072/6144 vs the unfused torch chain. C=6144/D=512 is synthetic, **not** the 1.3B checkpoint (1.3B is C=3072/D=256). No checkpoint was instantiated or timed. |
| **Overall E30** | **CONDITIONAL** | Exploratory only; no paper claim. The timing numbers are usable after the corrections below. The NLL and graph-correctness claims are not usable as written. |

### Answers at a glance

| Question | Answer |
|---|---|
| 1. Are the GEMV shapes/comparisons fair? Is per-channel symmetric clear? Is 0.64x disclosed? | **Fair as an operator-level comparison**, with caveats. Per-channel symmetric W8A16 is in the kernel doc and evidence doc, not in the JSON. **0.64x is in the artifact/table/log but omitted from `FINAL_STATUS.md:70` and the "Permitted" bullet.** Add both. |
| 2. Is eager 0.91–0.98x an honest negative due to launch overhead, not kernel failure? | **Directionally yes.** The kernel microbench and graph experiment show the kernel is faster; eager is launch-bound. But the 0.91–0.98x range is two single runs with different prompt lengths; 0.91x is mostly BF16 run-to-run variance. Say "consistent with" launch overhead, not "proven". |
| 3. Is graph+INT8 1.45x valid? What correctness evidence is required? | **Timing yes; correctness no.** Valid run is a constant-token repeat (five warmups + capture of the same token), not an autoregressive decode; no BF16 graph-vs-eager control; 5.9% drift > 1e-3. Required: graph-path step-0 logits/top-1, BF16-graph control, 200-step per-step drift, NLL with correct tokenizer/alignment, nonzero/finite assertions. |
| 4. Is NLL −0.005 on 63 tokens meaningful? Minimum sample? | **No.** 64 evaluations (16 in the short run), off-by-one targets, wrong tokenizer, one 64-token chunk, no per-token CI. At plausible paired SD 0.05, 64 tokens gives SE ≈ 0.006; the delta is <1 SE. For a 0.005-nat half-width at SD 0.05, need ~384 tokens; for 80% power at a 0.01-nat margin, ~196. Pre-register the margin and use ≥1,000 tokens across ≥50 documents. |
| 5. Are 2-seed session results sufficient? What n? Is the graph negative correctly diagnosed? | **No.** n=2 gives meaningless CIs; the 1.033/1.077 are unpaired upper-median ratios. n=6 paired geomeans are 1.08x [1.01,1.16] and 1.04x [0.98,1.10]. Need ~32–45 seeds for ±2%, ≥50 tokens/seed, interleaved arms. Graph negative is **not** correctly diagnosed as fundamental: the capture error is the token tensor H2D copy; down-scope to "not ported". |
| 6. Is conv 2.91x a legitimate cross-geometry claim? What does it not show? | **Legitimate operator-level cross-geometry** at the tested widths. It is **not** cross-model: no checkpoint loaded, C=6144/D=512 is synthetic, the 1.3B model is C=3072/D=256. No full-model runtime at any of these widths. |
| 7. What must be forbidden/down-scoped? | See §7. The high-priority forbiddens: NLL quality/non-inferiority; "top-1 preserved" as a general graph claim; "lossless/bit-exact INT8"; "1.3B geometry" for C=6144; "graph infeasible" as a fundamental negative; unpaired 1.033/1.077/1.127/1.051 as paired estimates; "1.16–1.71x" without the 0.64x gate; composing 1.45x with P6 4.84x. |

---

## 1. Scope, method, artifact and provenance integrity

### 1.1 Artifacts audited

All 11 E30 JSONs are listed in `results/manifests/e30_run_manifest.json`; I recomputed every SHA256 and all 11 match.

| Artifact | Bytes | SHA256 (first 16) | Note |
|---|---:|---|---|
| `p4_fused_conv/p4_cross_model_conv_20261208_152306.json` | 1,227 | `eb766b11729e2d9e` | 3 geometry cases, all pass |
| `p6_cross_model/p6x_session_gdn340m_20261208_152359.json` | 2,564 | `da9b0f63bb3dfc95` | n=2, 8 tokens |
| `p6_cross_model/p6x_session_gdn340m_n6_20261208_153252.json` | 7,448 | `f06823f9c47d0e72` | n=6, 12 tokens |
| `p6_cross_model/p6x_session_kestrel_20261208_153110.json` | 2,526 | `756b6811a8372c52` | n=2, 8 tokens |
| `p6_cross_model/p6x_session_kestrel_n6_20261208_153432.json` | 7,303 | `a094e843f90738e4` | n=6, 12 tokens |
| `p7_int8/p7_int8_gemv_20261208_152535.json` | 1,786 | `8afa003c0299a64c` | 5 shapes |
| `p7_int8/p7_int8_model_20261208_152734.json` | 677 | `a6af3eb98da3a93d` | 16 decode tokens, prompt 32 |
| `p7_int8/p7_int8_nll64_20261208_153031.json` | 672 | `f895a03200c1b413` | 64 decode tokens, prompt 64 |
| `p7_int8/p7_int8_graph_20261208_152829.json` | 398 | `06cc0b6a262ea7d7` | **no norm/SHA fields** |
| `p7_int8/p7_int8_graph_20261208_152921.json` | 620 | `24f60557c24cb209` | **norm 0.0 / identical SHA** |
| `p7_int8/p7_int8_graph_20261208_152953.json` | 666 | `f8c332fbdaebe2e4` | only valid graph correctness run |

### 1.2 Code audited (SHA256 at audit time)

| File | SHA256 |
|---|---|
| `scripts/p7_int8_gemv.py` | `4BA9606C078A8C0DB9894BBA4E5EC1856925C03E98375E3FA4484846DE3F42C3` |
| `scripts/p7_int8_model.py` | `446D4E1B8FE7E374D13006E61323E7C43B2E22066C7C5229EA24F7BD99D12E7C` |
| `scripts/p7_int8_graph.py` | `2F2D12FBA91462BA7ED1AA5EE9E470BF7693A45FC834CE2B8343C0F675B68B22` |
| `scripts/p6_cross_session.py` | `BCCE7EFA830B12141DDC7287AD982A03DD578B4BFEF60DE9065C8C94FF677ACB` |
| `scripts/p4_cross_model_conv.py` | `CA01FC64A9BA9A51E47A4ABB260A795CE40C47332C4B8F8B4BBFB2ACC122AAFA` |
| `src/kernels/int8_gemv.py` | `A075E64397CCC0DCF5A555D53E3ED027C26C00C78F21D976E090E9A12E9C6103` |
| `src/kernels/fused_conv_update.py` | `A9F74501B0806AA013672D6BD303E0FBA84612372E7DA58611592F94F116CA08` |

### 1.3 Provenance gaps (HIGH for a benchmark package)

The E30 JSONs are materially less auditable than the P6 v4 JSON (`p6_full_v4_20261208_081043.json`), which embeds `gpu_name`, `torch_version`, `triton_version`, `git_head`, `code_sha256`, `ckpt_sha256`, `status`, `run_id`, and `exit_code`.

- **No `exit_code` in any E30 JSON.** `results/AGENTS.md` requires every JSON to carry the OS exit code. The scripts return 0 (or 1 for `p4_cross_model_conv.py` when `all_pass` is false) but never write it.
- **No environment/GPU/version/git/code SHA** in any E30 JSON. The E30 manifest is a hash list only: no commands, no exit codes, no environment.
- **No checkpoint SHA** in any E30 JSON. I verified the checkpoints independently: E4 `original` = `295ecd66…` (matches `model_manifest.json`), GDN-340M = `57845cde…` (matches `SHA256REGISTRATION.json`), Kestrel = `9A4EF95877A3C2BFBC67E8DEEDB85CC8D519B4AC24D3F2D756AFAB6B28C65F52` (EA-computed; **no registration file exists for Kestrel**). None of these is recorded in the artifacts.
- **`e30_run_manifest.json` is UTF-8 with BOM and CRLF.** Python's `json.load` without `encoding="utf-8-sig"` fails at byte 0; standard tooling will treat it as malformed. It is also not self-hashed or referenced from a parent manifest.
- **No stdout/stderr logs.** The p7 model script prints a fallback warning if WikiText-2/tokenizer loading fails (`p7_int8_model.py:216`); that warning is not captured anywhere, so the artifact cannot prove real text was used.
- **No per-token timings or per-token NLL deltas**, only medians/means. This blocks any CI or paired test.

These are provenance/auditability conditions, not numeric defects, but they are sufficient to keep E30 out of a paper until fixed.

---

## 2. Findings by question

### Q1. INT8 GEMV microbench: shapes, fairness, quantization scheme, 0.64x gate

**Artifact**: `p7_int8_gemv_20261208_152535.json`.

| Layer | N×K | out rel-L2 | weight-quant rel-L2 | BF16 ms | INT8 ms | speedup |
|---|---|---:|---:|---:|---:|---:|
| lm_head | 32000×1024 | 0.00826 | 0.00807 | 0.3707 | 0.2171 | **1.71x** |
| qkv | 3136×1024 | 0.00800 | 0.00807 | 0.0809 | 0.0553 | **1.46x** |
| mlp_down | 1024×5632 | 0.00905 | 0.00912 | 0.0962 | 0.0686 | **1.40x** |
| mlp_gate_up | 5632×1024 | 0.00829 | 0.00809 | 0.0799 | 0.0686 | **1.16x** |
| gate | 160×1024 | 0.00963 | 0.00818 | 0.0319 | 0.0502 | **0.64x** |

**What is fair.** The shapes match the E4 383M decode step (`checkpoints/original`): hidden 1024, ffn 2816 (gate_up 5632), qkv 3136, vocab 32000, gate 160. Both arms run on the same GPU, with the same `x`, 20 warmup iterations, 100 event-timed iterations, and the median. The BF16 arm is cuBLAS via `F.linear`; the INT8 arm is the Triton kernel. Quantization is offline and excluded from timing, which is correct for weight-only inference. The output rel-L2 is essentially the weight-quantization floor (0.80–0.96% vs 0.81–0.91%), so the kernel itself adds negligible error — that decomposition is a strength of the artifact.

**What must be disclosed.**

1. **The comparison is operator-level, not model-level.** The BF16 baseline is `F.linear(x.unsqueeze(0), W)` with M=1, i.e. a cuBLAS GEMM path. It is not necessarily the exact decode kernel used by the model, and it is not a tuned GEMV library. The 1.71x is vs cuBLAS BF16, not vs a roofline.
2. **Random Gaussian weights/activations, not real E4 weights.** Per-channel quantization error on Gaussian weights is not guaranteed to match the checkpoint's weight distribution (outliers, heavy tails). The model-level 0.57–0.65% is the real-weight check; the microbench is a shape-level characterization.
3. **`block_n` mismatch.** The microbench calls `int8_gemv(x, q, s)` with the default `block_n=8` (`p7_int8_gemv.py:62`; default at `int8_gemv.py:53`), while the model calls `int8_gemv(..., block_n=16, block_k=256)` (`p7_int8_model.py:62`). The microbench does not benchmark the deployed configuration. This matters most for the small `gate` case; align or report both.
4. **No bandwidth/counter evidence.** The kernel doc says "halves weight bytes", but the artifact measures time only. The 1.16–1.71x is consistent with a byte reduction but does not prove bandwidth is the limiter. Do not call it a bandwidth measurement.
5. **No CI/variance.** Medians of 100 iterations are reported without spread. The three-way repeat for the graph (1.4499–1.4517) shows the machine is stable, but the microbench should still report a spread or repeat the process.
6. **0.64x gate.** It is in the JSON, the evidence table (`E30_DIRECTION_C_EVIDENCE.md:55`), and the log (`EXPERIMENT_LOG.md:502`). It is **omitted** from `FINAL_STATUS.md:70` ("1.16-1.71x on main GEMV shapes") and from the "Permitted" bullet (`E30_DIRECTION_C_EVIDENCE.md:95`). That is a selective summary; the gate must be in the same sentence or the claim must say "four large shapes".
7. **Per-channel symmetric is not in the JSON.** The kernel docstring (`int8_gemv.py:1-12,44-49`) and the evidence doc (`E30_DIRECTION_C_EVIDENCE.md:57`) state it: per-output-channel symmetric, scale = max|W_row|/127, zero point 0, FP32 accumulation, on-the-fly dequantization, BF16 output. The JSON should carry a `quant_scheme` field so the artifact is self-describing.

**Verdict**: **PASS (operator-level)** with the above disclosures. The artifact is a valid kernel characterization; it is not a model-level or bandwidth claim.

**Permitted wording (exact):**

> "On the E4 383M checkpoint's decode shapes (batch=1, BF16 activations, weight-only symmetric per-output-channel INT8 with FP32 accumulation and on-the-fly dequantization), a custom Triton GEMV is 1.71x (lm_head 32000×1024), 1.46x (qkv 3136×1024), 1.40x (mlp_down 1024×5632), and 1.16x (mlp_gate_up 5632×1024) faster than cuBLAS BF16 in a 100-iteration median microbenchmark. The 160×1024 gate is 0.64x and is left in BF16 by the 500k-parameter threshold; it is not part of the model's 97 quantized linears. Output rel-L2 is 0.80–0.96%, essentially the 0.81–0.91% weight-quantization floor, so the kernel adds negligible error beyond quantization. These are operator-level timings on random tensors; quantization is offline and excluded; no bandwidth counter or end-to-end claim is made."

---

### Q2. Eager model-level 0.91–0.98x: honest negative or kernel failure?

**Artifacts**: `p7_int8_model_20261208_152734.json` (prompt 32 / decode 16), `p7_int8_nll64_20261208_153031.json` (prompt 64 / decode 64).

| Run | BF16 wall | INT8 wall | speedup | first-call logits rel-L2 | top-1 | NLL delta |
|---|---:|---:|---:|---:|---|---:|
| 16 decode | 33.381 ms | 34.016 ms | **0.9813x** | 0.005714 | agree | −0.006866 |
| 64 decode | 31.039 ms | 34.086 ms | **0.9106x** | 0.006531 | agree | −0.005228 |

**The negative is honest in sign.** INT8 is not faster eagerly, and the artifact says so. The kernel microbench shows the four large shapes are faster, and the graph experiment shows 1.45x when launch overhead is removed, so the eager result is **not** evidence that the GEMV kernel is slow. It is consistent with a launch/dispatch-bound regime: the INT8 path issues 97 Triton GEMV launches per step, while the BF16 path uses 97 cuBLAS calls; the extra per-launch overhead can cancel the memory saving.

**But the characterization is stronger than the evidence.**

- The two runs differ in **both** prompt length (32 vs 64) and decode length (16 vs 64). They are not a controlled length sweep. The 0.91x vs 0.98x difference is not attributable to decode length.
- The INT8 arm is stable (34.016 vs 34.086 ms, 0.2%), while the BF16 arm varies 33.381 vs 31.039 ms (7.5%). The 0.91x point estimate is therefore driven mainly by BF16 run-to-run variance, not by a measured INT8 penalty. A single run per arm cannot separate them.
- The timing includes `.float()` and a `torch.cuda.synchronize()` per step, both arms; that is acceptable for a relative comparison but is not a pure kernel time.
- "The extra Triton launches per linear cancel the memory-bandwidth saving" is an **inference**, not a direct decomposition. The graph experiment is a strong causal test (remove launch overhead → 1.45x), and the P6 host-dispatch share (45–52%) supports it, but this artifact alone does not count launches or measure dispatch time. Say "consistent with launch overhead".
- **Memory footprint is not reduced.** `Int8Linear` keeps the original BF16 `nn.Linear` for prefill/fallback and adds the INT8 weights plus FP32 scales (`p7_int8_model.py:41-64`). During decode the kernel reads the INT8 copy, but the BF16 copy remains resident. Do not claim "halves model memory" or a memory-footprint reduction; the claim is a halved **per-step read stream** for the quantized linears.

**Verdict**: **PASS as an honest negative**, **CONDITIONAL** on wording: report both runs, the BF16 variance, the different prompt lengths, and "consistent with" rather than "proven".

**Permitted wording (exact):**

> "In two single-run eager comparisons on the E4 383M checkpoint (32-token prompt/16 decode tokens and 64/64), weight-only INT8 decode is 0.98x and 0.91x the BF16 wall time (GPU-event ratios 0.98x/0.91x). The negative is consistent with per-launch dispatch overhead: the INT8 path issues 97 Triton GEMV launches per step and is stable at ~34.0–34.1 ms, while the BF16 arm varies 31.0–33.4 ms; the 0.91x point estimate is therefore dominated by BF16 run-to-run variance. This is an honest negative, not evidence that the GEMV kernel is slower: the kernel microbench and the graph experiment show otherwise. The two runs differ in prompt length and are not a controlled length sweep; no confidence interval or precise launch-overhead decomposition is claimed. The BF16 weights remain resident for prefill/fallback, so no memory-footprint reduction is claimed."

---

### Q3. Graph+INT8 1.45x: timing valid, correctness not established

**Artifacts**: `p7_int8_graph_20261208_152829.json`, `_152921.json`, `_152953.json` (E4 383M, P4 fused conv, 50 replays, median).

| File | BF16 ms | INT8 ms | speedup | rel-L2 | BF16 norm | INT8 norm | SHA equal | top-1 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 152829 | 6.3415 | 4.3684 | 1.4517 | 0.0 | absent | absent | absent | true |
| 152921 | 6.3354 | 4.3691 | 1.4500 | 0.0 | **0.0** | **0.0** | **yes** | true (vacuous) |
| 152953 | 6.3427 | 4.3745 | 1.4499 | **0.05915** | 376.608 | 384.254 | no | true |

**Timing is reproducible.** Three independent process runs give 1.4499–1.4517x, with BF16 6.335–6.343 ms and INT8 4.368–4.375 ms. The graph removes Python/launch overhead, and the ratio is stable to ~0.1%. This is a credible **within-graph** per-step timing. It is **not** an end-to-end or model-level throughput result, and it is **not** composable with P6's 4.84x (different arms, not measured together).

**Correctness is not established, and two files cannot support the 0.0 claim.**

- **152921 is provably degenerate**: `bf16_norm = int8_norm = 0.0`, identical logits SHA, `first_logits_rel_l2 = 0.0`, `top1_agree = true`. The 0.0 is zero-vs-zero, and the top-1 agreement is 0 == 0. It is not evidence of bit-exactness.
- **152829 is unverifiable**: it has only 11 keys and no norm/SHA fields. Its `rel = 0.0` cannot be distinguished from a degenerate run. Do not cite it for correctness.
- **152953 is the only valid run**: norms 376.6/384.3, different SHAs, rel-L2 5.915%, top-1 agrees. But its input is **the final prompt token, repeated**: `run_graph` sets `static = idx.clone()` and calls `gpt(static)` five times before capture and once inside capture (`p7_int8_graph.py:39-50`). It is not an autoregressive decode trajectory. The 5.9% is the BF16-vs-INT8 divergence after six repeats of the same token, not after six generated tokens.
- **No BF16 graph-vs-eager control.** The comparison is BF16-graph vs INT8-graph, so the 5.9% conflates graph-capture correctness with quantization/state drift. The P6 BF16 graph is exact, but the p7 graph uses a different model/patch path; a control is required to attribute the 5.9% to INT8 rather than the graph.
- **No first-step graph-path logits/top-1.** The model eager run's 0.57–0.65% is a different execution path. There is no graph-path step-0 (state-reset) correctness number.
- **No 200-step continuity.** The plan's graph acceptance criteria include 200-step state continuity; this artifact has 50 replays and does not check state/history after them. The 50 replays also advance the state under the same token; no per-step drift curve is recorded.
- **No NLL on the graph path.**

**The 5.9% is 59x the plan's stop condition.** `PHASE_II_PLAN.md:76` says: "If quality cannot be maintained (NLL floor gate, logit drift >1e-3, or greedy mismatch), abort Direction C." The model-level first-call drift is 0.57–0.65% (5.7–6.5x the 1e-3 gate) and the graph drift is 5.9% (59x). Under the plan's own rule, Direction C should have been aborted at the drift check. The E30 evidence doc presents the drift as a disclosure, not as a gate failure; the permitted wording still says "1.45x faster with top-1 preserved." That is a governance gap: either the 1e-3 threshold is inappropriate for weight-only INT8 (in which case a dated, pre-registered amendment/waiver with an INT8-specific threshold is required) or the result is a stop-condition failure, not a candidate optimization.

**Required evidence for a stronger claim.** In priority order:

1. **Static output buffer + assertions**: allocate the logits buffer before capture, copy into it inside the graph, and assert `norm > 0` and `torch.isfinite(...).all()` before writing the JSON. This alone would have prevented 152921.
2. **Graph-path step-0 correctness**: reset state, capture one decode step from the prefill state, compare BF16-graph vs BF16-eager and INT8-graph vs INT8-eager; report top-1 and rel-L2.
3. **Real autoregressive graph loop**: a static input-token buffer copied outside capture, with the next token chosen each step; at least 200 steps; per-step rel-L2 and top-1; state/history digests.
4. **BF16 graph-vs-eager control** to isolate graph-capture error from INT8 error.
5. **NLL with the correct tokenizer, fixed alignment, ≥1,000 tokens, per-token deltas, and a paired CI** (see Q4).
6. **A pre-registered INT8-specific drift threshold/waiver** if 1e-3 is not the right gate.

**Verdict**: **CONDITIONAL PASS for the 1.45x timing only; FAIL for the correctness/quality claim as written.** The exact permitted wording below is a throughput observation with the drift disclosed, not a quality-preserving speedup.

**Permitted wording (exact):**

> "On the E4 383M checkpoint with the P4 fused short-conv and CUDA-graph replay of one decode step (batch=1, 50 replays, median, three independent process runs), weight-only INT8 linears reduce the captured step from 6.335–6.343 ms (BF16) to 4.368–4.375 ms (INT8), a 1.450–1.452x speedup. This is a within-graph kernel-time ratio only; it is not an end-to-end or model-level throughput result and is not composed with the P6 4.84x. Correctness is not established: 152921 returned all-zero logits (norm 0.0) and 152829 has no norm/SHA fields; only 152953 is valid, and it compared logits after five warm-up repeats plus capture of the same token, not an autoregressive decode. That run found top-1 agreement but 5.9% logits rel-L2, which exceeds the plan's 1e-3 drift guardrail (Direction C stop condition); no quality-preserving or end-to-end claim is made."

---

### Q4. NLL delta −0.005 on 63 tokens: not meaningful, and the protocol is invalid

**Artifacts**: `p7_int8_model_20261208_152734.json` (16 decode), `p7_int8_nll64_20261208_153031.json` (64 decode).

**Count.** The code does `dec = ids[n_prompt : n_prompt + n_decode + 1]` (`p7_int8_model.py:219`) and then `for i, tok in enumerate(decode_ids)` with `if i + 1 < len(decode_ids)` (`p7_int8_model.py:161-176`). `len(dec) = n_decode + 1`, so the number of NLL evaluations is **`n_decode`**, not `n_decode − 1`:

- 64-decode run: **64** evaluations, not 63.
- 16-decode run: **16** evaluations, not 63 and not 15.

The "63 tokens" in `E30_DIRECTION_C_EVIDENCE.md:85`, `FINAL_STATUS.md:70`, and `EXPERIMENT_LOG.md:505` is wrong in both runs.

**Target alignment is off by one.** The loop initializes `idx = prompt_ids[:, -1:]` (`p7_int8_model.py:156`) after prefilling the **full** prompt (`gpt(prompt_ids)` at line 153). The last prompt token is therefore fed twice. The first target is `decode_ids[1]`, not `decode_ids[0]`; the fed sequence is `p_last, d0, d1, …, d63` and the scored targets are `d1, d2, …, d64`. `d0` is never scored, `d64` is scored from a context ending at `d63`, and every target is one token ahead of the true next token. A small simulation of the loop (prompt `p0..p3`, decode `d0..d5`) gives `(input p3, target d1)`, `(d0, d2)`, `(d1, d3)`, … instead of `(p3, d0)`, `(d0, d1)`, `(d1, d2)`, … . The BF16 and INT8 arms share the same misalignment, so the **delta** is internally paired, but the absolute NLL is not a standard teacher-forced WikiText-2 NLL and the "first-step" logits are the logits after re-feeding the last prompt token, not the first decode step.

**Tokenizer mismatch.** The E4 `original` checkpoint has no tokenizer files; `model_manifest.json:26-34` pins the **Llama-2 tokenizer** (`hf-internal-testing/llama-tokenizer`, revision `d02ad6c…`, stored in `checkpoints/tokenizer`). The p7 script hardcodes `checkpoints/gdn340m/tokenizer.json` (`p7_int8_model.py:200`), a different BPE (58,980 merges vs 61,249 in `checkpoints/tokenizer/tokenizer.json`; file hashes differ). The artifact does not record which tokenizer was used or whether the real-text path or the random fallback (`p7_int8_model.py:213-216`) ran. The absolute NLL inconsistency is consistent with this: `quality_full.json` reports **10.786** NLL/token for the same checkpoint SHA (`295ecd…`), while p7 reports **8.699**. The p7 NLL is therefore not a valid WikiText-2 NLL for the E4 model; the BF16-vs-INT8 delta is on the wrong token distribution and is not a valid quality check.

**No CI and one chunk.** The artifact stores only the mean NLL, not per-token CE or paired differences. The "64 tokens" are one contiguous 64-token chunk, not 64 independent samples; token-level CIs would understate the uncertainty. The observed delta is −0.005228 nats, i.e. **0.060%** of the BF16 NLL (and −0.006866, 0.088%, in the 16-token run).

**Significance.** Without the paired SD, no p-value or CI can be computed. At plausible paired SDs:

| Paired SD σ (nats) | SE at n=64 | t for Δ=0.0052 | 95% CI half-width at n=64 |
|---:|---:|---:|---:|
| 0.02 | 0.0025 | 2.09 | 0.0049 |
| 0.05 | 0.00625 | 0.84 | 0.0123 |
| 0.10 | 0.0125 | 0.42 | 0.0245 |

At σ=0.05 the delta is <1 SE and the CI includes 0; at σ=0.02 it is nominally ~2 SE, but even then the effect is 0.06% of NLL and the protocol is invalid. The artifact cannot distinguish these cases. "Within noise" is therefore also an overclaim: it implies equivalence, which was not tested. The correct statement is "not interpretable at this sample size and protocol."

**Minimum sample for a quality claim.** Pre-register a non-inferiority margin Δ and measure the paired SD σ on a pilot. For a 95% CI half-width δ: `n ≈ (1.96 σ / δ)²`. For 80% power at a one-sided 5% non-inferiority test: `n ≈ 7.84 σ² / Δ²`.

| Margin Δ (nats) | σ=0.02 | σ=0.05 | σ=0.10 |
|---:|---:|---:|---:|
| 0.005 | 61 / 125 | 384 / 784 | 1,537 / 3,136 |
| 0.010 | 15 / 31 | 96 / 196 | 384 / 784 |
| 0.020 | 4 / 8 | 24 / 49 | 96 / 196 |

(First number: 95% CI half-width; second: 80% power non-inferiority.) For a credible quality claim, use **≥1,000 tokens across ≥50 documents**, cluster/bootstrap by document, and add a downstream task (LAMBADA) with a pre-registered margin. The current 64-token single chunk is not close.

**Verdict**: **FAIL as quality evidence.** The NLL may be reported only as an inconclusive disclosure ("no quality claim"), after correcting the count, alignment, tokenizer, and CI. Better: drop the number and rerun.

**Permitted wording (exact):**

> "The NLL check is inconclusive and is not a quality result. The 64-token run evaluates 64 teacher-forced predictions (the 16-token run evaluates 16), not 63; the target is shifted by one token (the loop scores `decode_ids[i+1]` after feeding `decode_ids[i]`, with the final prompt token re-fed first); the script uses `gdn340m/tokenizer.json` while the E4 checkpoint's manifest-pinned tokenizer is the Llama-2 tokenizer in `checkpoints/tokenizer`; and the artifact records only the mean delta (−0.0052 nats, 0.06% of the NLL), not per-token deltas or a CI. No quality non-inferiority or equivalence claim is made. A valid check requires the correct tokenizer, corrected target alignment, ≥1,000 tokens across ≥50 documents, per-token deltas, a pre-registered margin, and a paired bootstrap CI; the current 64-token point estimate cannot distinguish a 0.005-nat effect from noise."

---

### Q5. Cross-model session: 2 seeds insufficient; the graph negative is over-diagnosed

**Artifacts**: `p6x_session_gdn340m_20261208_152359.json` (n=2, 8 tokens), `p6x_session_gdn340m_n6_20261208_153252.json` (n=6, 12 tokens), `p6x_session_kestrel_20261208_153110.json` (n=2, 8 tokens), `p6x_session_kestrel_n6_20261208_153432.json` (n=6, 12 tokens). Models: GDN-340M and Kestrel, both 24L/1024d/4 heads×256, E=1; Kestrel has tied embeddings. The session runs FP32 weights (`gpt.to(device)` with no dtype conversion; comment at `p6_cross_session.py:86`), not BF16; do not compare absolute ms to the BF16 E4 P6 numbers.

**The reported speedups are not paired statistics.** `p6_cross_session.py:93` computes `vals_sorted[len(vals) // 2]` and labels it `median_ms_geomean_proxy`; for even n this is the **upper median**, not the mean of the two middle values and not a geomean. `speedup_fused_over_two_pass = tp / fu` (`p6_cross_session.py:96-98`) is therefore a ratio of upper medians from possibly different seeds. Recomputed paired per-seed ratios:

| Checkpoint / n | Reported | Per-seed ratios (two_pass / fused) | Paired geomean | 95% CI (log, t) |
|---|---:|---|---:|---|
| GDN-340M, n=2 | 1.033x | 1.0330, 1.0867 | 1.0595 | [0.768, 1.462] (meaningless) |
| Kestrel, n=2 | 1.077x | 1.1157, 1.0076 | 1.0603 | [0.555, 2.025] (meaningless) |
| GDN-340M, n=6 | 1.127x | 1.0055, 1.1100, **0.9855**, 1.0924, 1.1269, 1.1685 | **1.0795** | **[1.006, 1.158]** |
| Kestrel, n=6 | 1.051x | 1.0718, 1.1056, **0.9338**, 1.0583, 1.0318, 1.0386 | **1.0385** | **[0.978, 1.103]** |

The evidence table (`E30_DIRECTION_C_EVIDENCE.md:28-31`) and `FINAL_STATUS.md:69` use the unpaired numbers. The n=2 results are not sufficient: the paired CI spans roughly 0.8–1.5 (340M) and 0.6–2.0 (Kestrel). Even at n=6, **Kestrel's CI includes 1.0**, and **one seed per checkpoint regresses** (340M seed 20264004 = 0.9855; Kestrel seed 20264004 = 0.9338). The claim "consistent with the E4 Phase I ~1.03x" is plausible for the geomean, but the per-seed spread is much wider than the reported range.

**What n is needed?** With SD(log ratio) ≈ 0.06–0.07 from the n=6 data, a 95% CI half-width of ±2% needs `n ≈ (1.96·0.067/0.02)² ≈ 43` seeds (340M) and `≈ 32` (Kestrel); ±1% needs ~130–175. Use ≥50 timed tokens per seed (not 8/12), interleave two_pass/fused (AB/BA) to control clock drift, and store all per-token timings. Until then: "preliminary, n=6, paired geomean, CI, per-seed range; no significance claim."

**The strongest correctness evidence is not reported.** Within every seed and both checkpoints, `two_pass`, `fused`, and `reference` generate **identical tokens** (100% for the tested 8/12 tokens; I verified all 16 seed-checkpoint groups: n=2×2 + n=6×2, each with two_pass vs fused and two_pass vs reference). This is good evidence that the fused and two-pass kernels agree with the FP32 naive reference at the token level. It should be in the evidence doc; the current table only shows timings. Caveat: the inputs are random token IDs (`p6_cross_session.py:32`), not real text, and the generated sequences are repetitive and contain EOS/rare tokens, consistent with the documented quality floor; this is a correctness check, not a quality check.

**Graph-infeasible negative: over-diagnosed.** The artifact's `graph_feasibility` error is `RuntimeError: Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned`. In `GDN340MSession.decode_one`, the only host→device construction is `ids = torch.tensor([[int(token_id)]], dtype=torch.long, device=self.device)` (`gdn340m_adapter.py:772`). This is an unpinned H2D copy of the token tensor, and it is **fixable** with a static input buffer. The state updates (`st.update(st_new)` at line 777; `hist[:, 1:, :].detach().clone()` at line 693) are device-side tensor rebinds; they are a separate obstacle for a Python-driven multi-step graph, not the cause of this error message. The current adapter is not graph-safe, but "graph is infeasible for GDN-340M/Kestrel" is not established: the static-input/arena port (the E4/P7 path) was not attempted. Report "capture attempt failed; the adapter graph path is not implemented", not "infeasible".

**Verdict**: **CONDITIONAL** — preliminary session speedup only; n=2 insufficient; n=6 paired geomeans 1.08x/1.04x with CIs; Kestrel not significant; graph negative down-scoped to "not ported".

**Permitted wording (exact):**

> "On GDN-340M and Kestrel (same GatedDeltaNet E=1 architecture, 24L/1024/4×256; Kestrel uses tied embeddings), the adapter's fused-vs-two_pass decode is preliminary: paired per-seed geomean 1.08x (n=6 seeds, 12 tokens; 95% CI [1.01, 1.16]) for GDN-340M and 1.04x (n=6; 95% CI [0.98, 1.10], not significant) for Kestrel; one seed per checkpoint regresses (0.99x and 0.93x). The n=2 runs are insufficient (paired geomeans 1.06x for both, with CIs spanning roughly 0.8–1.5 and 0.6–2.0). Generated tokens agree 100% across two_pass/fused/reference for all tested seeds and 8/12 tokens, which is the strongest correctness evidence here; inputs are random token IDs, not real text, and no quality claim is made. A stable speedup claim needs ~32–45 seeds (for a ±2% CI at the observed SD), ≥50 tokens per seed, and interleaved arm order. CUDA-graph capture of the adapter session was not achieved: the naive `decode_one` path constructs a token tensor with an unpinned H2D copy inside capture, and rebinds state per step for a Python-driven loop; a static-input/arena port was not attempted, so graph feasibility for these checkpoints is untested, not disproven."

---

### Q6. Conv kernel 2.91x at D=256/512: operator-level generalization, not cross-model

**Artifact**: `p4_cross_model_conv_20261208_152306.json`.

| Case | C | ACT | head_dim | out/hist rel-L2 | torch ms | fused ms | speedup |
|---|---:|---:|---:|---|---:|---:|---:|
| E4 383M width | 3136 | 3072 | 128 | 0.0 / 0.0 | 0.1669 | 0.0532 | **3.13x** |
| GDN-340M/Kestrel width | 3072 | 3072 | 256 | 0.0 / 0.0 | 0.1432 | 0.0492 | **2.91x** |
| synthetic width | 6144 | 6144 | 512 | 0.0 / 0.0 | 0.1454 | 0.0500 | **2.91x** |

**What is legitimate.** The kernel is bit-exact against the unfused torch chain (cat + elementwise multiply + sum + SiLU + history shift) for the tested random tensors, and 3.13x/2.91x faster. The C=3072/ACT=3072 case is the real GDN-340M/Kestrel conv width (24 layers, 4 heads×256, q/k/v 1024 each). The C=3136/ACT=3072 case is the E4 383M width (q/k/v 1024 each plus 64 channels; SiLU only on the first 3072). The operator-level generalization across widths is fair.

**What it does not show.**

1. **No full-model runtime at any geometry.** No checkpoint was instantiated; the inputs are random tensors. The 2.91x is an operator-level speedup, not an end-to-end TPOT gain. The conv is a small share of TPOT; the paper's Amdahl analysis must bound the end-to-end effect.
2. **Not a cross-model claim.** The kernel was not run on GDN-340M, Kestrel, or 1.3B weights. The only "cross" dimension is C/ACT/D.
3. **The C=6144/D=512 case is not the 1.3B geometry.** The evidence doc (`E30_DIRECTION_C_EVIDENCE.md:18`) labels it "1.3B geometry"; that is wrong. The 1.3B checkpoint's `q_proj`, `k_proj`, `v_proj` are each `[1024, 2048]` (safetensors header), i.e. 3×1024 = **C=3072**, and `head_dim=256` (config), not 512. The 1.3B model is covered by the C=3072 row, not the C=6144 row. The C=6144/D=512 case is a synthetic 4-head×512 probe.
4. **The baseline is the unfused eager chain, not a tuned conv library.** The 2.91x is vs `torch.cat` + broadcast multiply + `sum` + SiLU + history clone, which mirrors the production non-fused path but is not a cuDNN/torch conv baseline. Do not call it "2.91x vs PyTorch conv."
5. **Exactness is input-specific.** 0.0 rel-L2 is a strong result for the tested random BF16 tensors because the kernel replicates the reference's per-product and sum rounding (`fused_conv_update.py:39-55`). It does not prove exactness for all input distributions, though the arithmetic argument is stronger than a single test.

**Verdict**: **PASS (operator-level)** for the three tested widths; **CONDITIONAL** on removing the "1.3B geometry" label and adding the no-checkpoint/no-end-to-end caveat.

**Permitted wording (exact):**

> "The P4 fused short-conv kernel is bit-exact (rel-L2 0.0, max-abs 0.0) against the unfused torch chain on the tested random tensors and is 3.13x faster at C=3136/ACT=3072 (E4 383M width), 2.91x at C=3072/ACT=3072 (GDN-340M/Kestrel width), and 2.91x at C=6144/ACT=6144. The C=6144 case is a synthetic width probe, not the 1.3B checkpoint: the 1.3B checkpoint has q/k/v projections of 1024 each (C=3072, head_dim 256), so it is covered by the C=3072 row. These are operator-level results on one GPU against the unfused eager chain, not full-model speedups; no checkpoint was instantiated or timed at these widths, and the conv's small share of TPOT bounds any end-to-end gain."

---

## 3. Forbidden or down-scoped claims (Q7)

### 3.1 Must be forbidden before any documentation

| # | Forbidden claim / wording | Why | Permitted replacement |
|---|---|---|---|
| F1 | "INT8 gives a model-level speedup" (without the graph qualifier) | Eager is 0.91–0.98x; only the within-graph step is 1.45x | "Under CUDA-graph replay of one E4 decode step, INT8 is 1.45x the BF16 step; eager is 0.91–0.98x." |
| F2 | "1.45x end-to-end / model throughput" or "1.45x on top of P6 4.84x" | The 1.45x is a within-graph step ratio on E4, not an end-to-end measurement; different arms, not measured together | Report the 1.45x as a within-graph step ratio only; do not compose. |
| F3 | "Lossless / bit-exact INT8" or citing `first_logits_rel_l2: 0.0` | 152921 is zero-vs-zero; 152829 has no norm/SHA fields; only 152953 is valid and it is 5.9% | "The kernel adds negligible error beyond the 0.8–1.0% quantization floor; end-to-end logits drift 0.57–0.65% (eager) and 5.9% (graph, six repeats)." |
| F4 | "Top-1 preserved" as a general quality claim | Top-1 agrees at the measured step in one valid run; two files are degenerate; no long-horizon check | "Top-1 agreed at the measured step in the one valid graph run; no long-horizon or quality claim." |
| F5 | "Quality non-inferiority", "NLL within noise", "no degradation" | The NLL protocol is invalid (wrong tokenizer, off-by-one) and n=64 with no CI; "within noise" implies equivalence | "No quality conclusion can be drawn from the 64-token NLL check; it is not evidence of equivalence or non-inferiority." |
| F6 | "NLL delta −0.005 on 63 WikiText-2 tokens" | n is 64 (16 in the short run); the tokenizer is not the checkpoint's; targets are shifted | "NLL delta −0.0052 on 64 teacher-forced predictions (16 in the 16-token run), with a tokenizer mismatch and off-by-one alignment; not a quality result." |
| F7 | "Graph is infeasible for GDN-340M/Kestrel" | The capture error is a fixable token-tensor H2D copy; the static-input/arena port was not attempted | "The naive adapter capture attempt failed at the token-tensor H2D copy; the graph path is not implemented for the adapter, so feasibility is untested." |
| F8 | "2.91x at the 1.3B geometry" | C=6144/D=512 is synthetic; 1.3B is C=3072/D=256 | "2.91x at the synthetic C=6144/D=512 width; the 1.3B checkpoint is covered by C=3072/D=256." |
| F9 | "Cross-model generalization" for the conv microbench | No checkpoint was run; only widths were swept | "Cross-geometry operator-level generalization on random tensors." |
| F10 | "1.033x / 1.077x cross-model speedup" (n=2) as a paired estimate | Ratios of upper medians, not paired; CIs meaningless | "Preliminary paired geomean 1.06x at n=2 (CI not meaningful); n=6 1.08x [1.01,1.16] / 1.04x [0.98,1.10]." |
| F11 | "1.127x / 1.051x (n=6)" as paired estimates | Same upper-median bug; paired geomeans are 1.08/1.04 | Use the paired geomeans and CIs; disclose the one regression per checkpoint. |
| F12 | "0.91x is due to 64-token decode" | The two runs differ in prompt length and have no repeats; 0.91x is mostly BF16 variance | "0.91–0.98x across two single runs with different prompt lengths; the 0.91x is dominated by BF16 run-to-run variance." |
| F13 | "INT8 is 1.16–1.71x on all main shapes" without the 0.64x gate | The 160×1024 gate is 0.64x; it is left in BF16 | "1.16–1.71x on the four large shapes; the 160×1024 gate is 0.64x and is excluded from the model." |
| F14 | "P7 system validation" for the `p7_int8_*` runs | Addendum A1 says GEMV work is tracked separately (OPT-4/Direction C); no P7 pre-registration/authorization | "Exploratory Direction C (GEMV/INT8) result; not the P6/P7 system-validation stage." |
| F15 | "INT8 halves model memory" | Both BF16 and INT8 copies are resident; only the decode read stream is halved | "INT8 halves the per-step weight read stream for the quantized linears; the BF16 copy remains resident for prefill/fallback." |
| F16 | "Direction C passes the 1e-3 logit guardrail" | Model first-call drift 0.57–0.65% and graph 5.9% both exceed 1e-3 | "Direction C triggers the plan's logit-drift stop condition; the result is reported as a stop-condition failure/mechanism observation, not a candidate optimization." |

### 3.2 Must be down-scoped

- **"Graph replay infeasible in the adapter path"** → "naive capture failed; not ported." The p7 graph on the E4 model demonstrates the arena/bridge path is capture-safe; the adapter is a separate implementation.
- **"Honest negative"** for eager is fine, but must include "two single runs, different prompt lengths, no CI, 0.91x dominated by BF16 variance."
- **"Preliminary 1.03–1.13x"** for the session must be replaced by "n=6 paired geomean 1.08x [1.01,1.16] / 1.04x [0.98,1.10], one regression each; n=2 insufficient."
- **"Exact"** for the conv must be "bit-exact on the tested random tensors vs the unfused torch chain."

---

## 4. Required corrections before documentation

### P0 — must fix before any E30 number is cited outside this audit

1. **NLL**: either delete the NLL result or rerun with (a) the E4 checkpoint's manifest-pinned Llama-2 tokenizer (`checkpoints/tokenizer`), (b) corrected target alignment (first target = `decode_ids[0]`, do not re-feed the last prompt token), (c) per-token CE for both arms, (d) a paired CI, (e) ≥1,000 tokens across ≥50 documents, (f) a `tokenizer_sha`/`token_source`/`n_eval` field. Correct "63" → "64 (16 in the short run)" everywhere.
2. **Graph correctness**: add a static output buffer and `assert norm > 0 and torch.isfinite(logits).all()`; exclude 152829 and 152921 from correctness; replace the constant-token repeat with a real autoregressive graph loop; add a BF16 graph-vs-eager control and a 200-step per-step drift curve.
3. **Direction C gate**: record that the 0.57–0.65% and 5.9% drift exceed `PHASE_II_PLAN.md:76`'s 1e-3 stop condition. Either mark Direction C as aborted at the gate or file a dated, pre-registered amendment/waiver with a justified INT8-specific threshold. Do not call the 1.45x a "candidate optimization" without this.
4. **Conv label**: remove "1.3B geometry" from `E30_DIRECTION_C_EVIDENCE.md:18` and `EXPERIMENT_LOG.md:497`; the 1.3B checkpoint is C=3072/D=256 (q/k/v 1024 each). Call C=6144/D=512 "synthetic width."
5. **Cross-model statistics**: replace the unpaired 1.033/1.077/1.127/1.051 with the paired per-seed geomeans/CIs (1.06x n=2 meaningless; 1.08x [1.01,1.16] / 1.04x [0.98,1.10] n=6); state "one seed per checkpoint regresses"; do not claim significance at n=2.
6. **0.64x gate**: add it to `FINAL_STATUS.md:70` and the "Permitted" bullet, or explicitly scope the claim to "four large shapes."
7. **Graph-infeasible wording**: replace "infeasible" with "naive capture failed at the token-tensor H2D copy; the static-input/arena port was not attempted."

### P1 — before any paper use

- Add `exit_code`, GPU name, torch/triton versions, git HEAD, code SHA, checkpoint SHA, and `run_id` to every E30 JSON, matching `p6_full_v4`'s metadata block.
- Add `quant_scheme` (per-output-channel symmetric, scale = max|W|/127, zero point 0, FP32 accum, BF16 out) to the GEMV JSON.
- Align the microbench `block_n` with the model (`block_n=16`) or report both; state that the microbench uses random tensors and offline quantization.
- Store per-token timings and per-token NLL deltas, not just medians/means; store the `prefill_impl` (chunk vs stepwise) in the session artifacts.
- Add the Kestrel checkpoint SHA to a registration file and to the artifacts; add the gdn340m/E4 SHA fields.
- Fix `median_ms_geomean_proxy`: either compute a true median/geomean or rename it to `upper_median_ms` and do the paired analysis offline.
- Add the token-agreement result (100% across modes/seeds) to the cross-model evidence doc; note the random-input/quality-floor caveat.

### P2 — hygiene

- Rewrite `e30_run_manifest.json` as UTF-8 without BOM (or document `utf-8-sig`), and include commands, exit codes, environment, and script hashes.
- Fix `p6_cross_session.py` docstring ("16-token") to match the recorded 8/12; add explicit warmup before timing.
- Replace `all_finite` (`p7_int8_gemv.py:73`) with a real `torch.isfinite(out).all()` check; add the same to the model/graph scripts.
- Rename `first_logits_rel_l2` in the graph artifact to `step6_repeat_rel_l2` or add a `step_index` field; it is not the first step.
- Add the "no memory-footprint reduction" note to the INT8 model-level doc.

---

## 5. Overall verdict and sign-off

**CONDITIONAL SIGN (EA).** The E30 package is a useful exploratory characterization, and several pieces are solid: the GEMV microbench is a fair operator-level comparison; the eager 0.91–0.98x is an honest negative in sign; the conv kernel is bit-exact at the tested widths; the session's 100% token agreement across modes is good correctness evidence; and the 1.45x graph timing is reproducible. But the package is not submission-ready and cannot support a quality or model-level INT8 claim:

- The **NLL is invalid** as quality evidence (wrong tokenizer, off-by-one, n=64 not 63, no CI).
- The **graph correctness evidence is insufficient** (two of three files degenerate/unverifiable; the valid run is a constant-token repeat; 5.9% drift; no BF16 graph control; no 200-step continuity).
- The **Direction C stop condition is triggered** (0.57–0.65% and 5.9% > 1e-3) and is not recorded as a gate failure.
- The **cross-model statistics are unpaired** and the n=2 claims are not supportable; the n=6 Kestrel CI includes 1.0.
- The **conv 1.3B label is factually wrong** (C=6144 is synthetic; the 1.3B is C=3072).
- The **graph-infeasible negative is over-diagnosed** (token-tensor H2D copy, fixable; not a fundamental limitation).

**Conditions for a full PASS (EA):**

1. P0 items 1–7 closed, with the corrected artifacts re-hashed and the E30 manifest updated.
2. The NLL either removed or rerun with the correct tokenizer/alignment and a pre-registered CI; no quality claim until then.
3. The graph claim either reduced to the exact permitted wording in Q3 (throughput only, drift disclosed, stop-condition noted) or backed by the Q3 evidence list.
4. The cross-model claim reported as paired geomeans/CIs at n=6, "preliminary", with the Kestrel non-significance and the regressions disclosed.
5. The conv claim labeled "operator-level, cross-geometry, synthetic C=6144, no full-model runtime"; no "1.3B geometry."
6. The E30 doc, `FINAL_STATUS.md` §E30, and `EXPERIMENT_LOG.md` E30 synchronized to the corrected numbers/wording.

Until then: **no paper claim, no gate claim, no "quality-preserving" language, and no composition with P6 4.84x.**

---

## Appendix A — Recomputations and evidence

### A.1 Paired cross-model statistics

Computed from `per_seed[].median_ms` in the four `p6x_session_*` files (two_pass/fused paired by seed). 95% CI uses the t-distribution on log ratios (df = n−1; t = 12.706 for n=2, 2.571 for n=6). The reported `speedup_fused_over_two_pass` is the ratio of `median_ms_geomean_proxy`, which is the upper median across seeds (`p6_cross_session.py:93`), not a geomean and not paired.

### A.2 NLL loop alignment

For prompt `p0..p3`, decode `d0..d5`, the code produces `(input p3, target d1)`, `(d0, d2)`, `(d1, d3)`, `(d2, d4)`, `(d3, d5)`, with `n_eval=5` for `n_decode=5`; the correct teacher-forced pairs are `(p3, d0)`, `(d0, d1)`, `(d1, d2)`, `(d2, d3)`, `(d3, d4)`. The first decode token `d0` is never scored; the final prompt token is fed twice. This is a script bug, not a data issue; both arms share it, so the delta is paired but the absolute NLL is not a standard next-token NLL.

### A.3 Graph zero-logit evidence

`p7_int8_graph_20261208_152921.json`: `bf16_norm = 0.0`, `int8_norm = 0.0`, `bf16_logits_sha == int8_logits_sha`, `first_logits_rel_l2 = 0.0`, `top1_agree = true`. `p7_int8_graph_20261208_152829.json`: 11 keys, no norm/SHA fields; `first_logits_rel_l2 = 0.0` is unverifiable. `p7_int8_graph_20261208_152953.json`: norms 376.608/384.254, different SHAs, rel-L2 0.059153, top-1 true. The graph script clones `out[0]` after capture/replay but does not pin the output buffer or assert nonzero (`p7_int8_graph.py:50`); two of three runs therefore cannot support a correctness claim.

### A.4 1.3B geometry

`safetensors` header for `checkpoints/gdn1300m/model.safetensors`: `model.layers.0.attn.q_proj.weight [1024, 2048]`, `k_proj [1024, 2048]`, `v_proj [1024, 2048]`, `o_proj [2048, 1024]`; config `head_dim=256`, `num_heads=4`, `hidden_size=2048`. The conv width is 3×1024 = **3072**, not 6144. The C=6144/D=512 case has no corresponding checkpoint. The E4 `original` qkv is 3136 (3×1024 + 64); the GDN-340M/Kestrel qkv is 3072 (3×1024, 4×256).

### A.5 Provenance

All 11 E30 JSON SHA256 values match `e30_run_manifest.json` (verified with `encoding="utf-8-sig"` because of the BOM). The manifest itself has no `exit_code`, command, environment, or script hash. The E4 `original` checkpoint SHA `295ecd66…` matches `model_manifest.json`; the GDN-340M SHA `57845cde…` matches `SHA256REGISTRATION.json`; the Kestrel SHA `9A4EF958…` is EA-computed because no registration file exists. Code hashes are in §1.2; `HEAD = f031504`, working tree clean.

---

*End of original report (pre-correction snapshot, `f031504`).* 

---

## 6. FINAL EA VERDICT (post-`c158feb`, 2026-12-08)

**FINAL EA VERDICT: CONDITIONAL PASS — EA SIGN for the corrected E30 exploratory record.**

This section supersedes §0 for the post-`c158feb` state. Sections 0–5 remain the audit trail of the pre-correction package. I read the corrected evidence (`submission/artifacts/E30_DIRECTION_C_EVIDENCE.md`), the new artifacts (`p7_int8_nll_v2_20261208_160009.json`, `p7_int8_gemv_v2_20261208_160217.json`, `e30_provenance.json`), the new/updated scripts (`p7_int8_nll.py`, `p7_int8_gemv.py`), and the updated `FINAL_STATUS.md` / `EXPERIMENT_LOG.md`. No GPU run; no files modified except this append.

### 6.1 What is now closed

| Original finding | Correction | EA check |
|---|---|---|
| NLL invalid: wrong tokenizer, off-by-one, 63 vs 64 | `p7_int8_nll.py` uses `checkpoints/tokenizer` (E4 Llama-2), scores target[0] from prefill, feeds target[i] and scores target[i+1], 1024 targets, per-token deltas, 10k percentile bootstrap, +0.05-nat margin | **CLOSED (protocol).** Code path and artifact agree: 1024 scored, mean +0.0006756, CI [-0.0029278,+0.0042025], margin PASS, first-call drift 0.005562. The NLL is a valid paired check on one contiguous WikiText-2 chunk; it is supporting evidence, not a quality-preserving claim. |
| Stop condition ignored | E30 §2.3, `FINAL_STATUS:70`, `EXPERIMENT_LOG:494-505` record Direction C STOPPED at the 1e-3 gate | **CLOSED.** First-call drift 0.00556 > 1e-3; the NLL margin PASS does not overturn; the stop is the binding verdict. |
| Invalid graph runs cited | E30 §2.4 cites only `_152953`; `_152921` / `_152829` marked invalid in the doc and log | **CLOSED in the narrative.** The manifest still lists them without status flags (see §6.2). |
| "Graph infeasible" over-diagnosis | E30 §1.3 says "not implemented"; unpinned token-tensor H2D copy; state rebind would need an arena | **CLOSED.** Matches `gdn340m_adapter.py:772` and the p7/E4 arena path. |
| Conv 1.3B mislabel | E30 §1.1 and the log say 1.3B C=3072; C=6144 is synthetic | **CLOSED.** Checkpoint header confirms q/k/v `[1024,2048]`, `head_dim=256`. |
| Cross-model unpaired | E30 §1.2 reports paired n=6 geomeans 1.079 [1.028,1.130], 1.039 [0.990,1.077]; Kestrel not significant; 1/6 regressions each | **CLOSED in the doc.** I reproduced both CIs with a 10,000-resample percentile bootstrap over the six per-seed ratios (seed 20261208). |
| GEMV shapes wrong | v2 uses `mlp_down` 1024×2816 and `gate` 168×1024; the checkpoint header confirms both | **CLOSED for those two shapes.** The table is still not the model's full quantized set (see §6.2). |

### 6.2 Remaining required disclosures

These are non-blocking for the stop-condition verdict (which is correct and final) but blocking for any paper use.

1. **GEMV table is incomplete.** The model quantizes 97 linears = 4 per layer (`qkv`, `o_proj`, `gate_up`, `down`) + `lm_head`; `o_proj` 1024×1024 is missing from the v2 table, while the 168×1024 `gate` (172,032 < 500k) is included but **not quantized in the model**. The table covers 5 of the model's 6 GEMV shape families. Add `o_proj` and label `gate` as microbench-only, or state the 5/6 coverage explicitly.
2. **GEMV speedups are single-run and unstable.** The INT8 times are stable across v1/v2, but the BF16 cuBLAS baseline changed by −29% (qkv 0.0809→0.0573 ms) and +38% (gate_up 0.0799→0.1106 ms) for the **same shapes**, moving qkv from 1.46x to 1.04x and gate_up from 1.16x to 1.61x. The v2 1.04–1.63x is not a stable estimate. Repeat the process (≥3 runs, median/CI) or report the v1/v2 spread explicitly.
3. **`block_n` mismatch.** `p7_int8_gemv.py:62` still calls `int8_gemv(x,q,s)` with default `block_n=8`; `p7_int8_model.py:62` uses `block_n=16`. The microbench does not benchmark the deployed configuration. Run `block_n=16` or report both.
4. **NLL artifact is not self-describing.** The JSON has the mean, CI, margin, drift, and token count, but not the tokenizer path/hash, text source, bootstrap method/seed, or per-token deltas. E30 line 96 says "the corrected NLL artifact includes tokenizer choice... per-token-delta CI"; the artifact includes the CI summary, not the tokenizer choice or per-token deltas (the **script** does). Add `tokenizer_path`/`tokenizer_sha`, `text_source`, `bootstrap_seed`/`method`, and a per-token delta hash/array, or correct the sentence.
5. **NLL CI is token-level on one chunk.** The 1024 tokens are one contiguous WikiText-2 segment; the bootstrap resamples tokens, not documents, so the effective n is smaller and the nominal CI is optimistic. State "token-level bootstrap on one contiguous chunk"; cluster by document or add a document-level check. The +0.05-nat margin PASS is robust in magnitude (mean +0.0007 vs +0.05), but the CI should not be read as a document-level 95% CI.
6. **+0.05-nat margin provenance.** The script docstring says "pre-registered here before the run"; no independent dated/hashed protocol predates the run (the script and artifact were added together in `c158feb`). Label it "prospectively specified in the corrected NLL protocol" unless a dated freeze exists. The stop condition, not the margin, is the binding verdict.
7. **Cross-model stats lack a committed analysis artifact.** The E30 doc's 1.079 [1.028,1.130] / 1.039 [0.990,1.077] are reproducible by a percentile bootstrap over the six per-seed ratios, but no script, seed, or JSON records the method. The raw `p6x_session_*.json` still carries `median_ms_geomean_proxy` (an upper median) and the old `speedup_fused_over_two_pass`; do not use those fields. Add a small `p6x_paired_stats.json` or a stats script; keep n=6 preliminary and Kestrel non-significant. The two_pass/fused columns in E30 §1.2 are upper medians, not means; label them or replace them with the paired per-seed table. Also disclose the session regime: FP32 weights and the stepwise FP32 prefill fallback (SMEM), fixed mode order, 12 tokens/seed.
8. **Graph constant-token caveat.** The valid `_152953` run feeds the **same** final prompt token for five warmups and the capture. The 5.9% is a constant-token repeat drift, not an autoregressive decode. E30 §2.4 says "after multi-step state"; add "same token repeated" and keep the exploratory label.
9. **Manifest status flags.** `e30_run_manifest.json` still includes `_152829` and `_152921` with no `status: invalid/superseded`; add status flags or exclude them. The doc/log marking is correct, but a reader can still cite the manifest entries.
10. **Metadata remains partial.** `e30_provenance.json` now records git/ckpt/GPU/torch/triton/script hashes (verified), but the individual artifacts still lack `exit_code` and per-artifact run metadata. This is acceptable for an explicitly exploratory record; it is not acceptable for a paper table. The v2 GEMV artifact still declares `schema: p7_int8_gemv_v1`, and `p7_int8_gemv.py`'s docstring still lists the old 5632/160 shapes; update both to the corrected 2816/168 set.

### 6.3 Exact permitted final claim (copy-ready)

> "Direction C was stopped at its pre-registered logit-drift gate: the first-call logit rel-L2 is 0.00556 (>1e-3), even though the corrected 1024-token teacher-forced NLL delta is +0.00068 nats (token-level paired bootstrap 95% CI [−0.00293,+0.00420], inside the +0.05-nat supporting margin). The NLL is supporting evidence on one contiguous WikiText-2 chunk, not a quality-preserving claim. The INT8 GEMV operator microbench covers five E4 shapes at 1.04–1.63x (single-run; `o_proj` not included; the 168-wide gate is microbench-only); eager model-level is 0.91–0.98x; graph replay is 1.45x (three timing runs; one valid correctness run) but exploratory and not quality-preserving. Cross-model session decode (FP32, stepwise prefill, n=6, 12 tokens/seed) is 1.079x [1.028,1.130] (GDN-340M) and 1.039x [0.990,1.077] (Kestrel, not significant), preliminary; graph capture on the adapter path is not implemented. The conv kernel is exact at the tested widths; C=6144 is synthetic; the 1.3B conv width is C=3072."

### 6.4 EA sign-off

**CONDITIONAL PASS / EA SIGN.** The substantive Direction C findings are closed: the NLL is valid as a paired 1024-token check on one contiguous chunk, the stop condition is honored, the invalid graph runs are quarantined in the narrative, the conv label is corrected, and the cross-model paired statistics are reproducible. The remaining items are GEMV-table completeness/stability and artifact self-description; they do not change the stop-condition verdict but must be fixed before any paper use. The CA residual conditions 3 (`o_proj`/`block_n`), 4 (constant-token/replay control), 6 (kernel tests/exit codes), 7 (session regime disclosure), and 8 (metadata/status) remain for CA sign-off; this EA verdict does not substitute for them.

*End of §6 (post-c158feb verdict).*

---

## 7. FINAL EA VERDICT (post-64984a6/5342990, v3, 2026-12-08)

**FINAL EA VERDICT: CONDITIONAL — evidence is SIGN-ready; the E30 document and provenance sidecar need synchronization before SIGN.**

This section supersedes §6 for the post-`5342990` state (v3 artifacts from `64984a6`). I read the corrected `E30_DIRECTION_C_EVIDENCE.md`, the v3 GEMV/NLL artifacts, the paired-analysis artifact and script, the updated manifest/provenance, and the updated `FINAL_STATUS.md` / `EXPERIMENT_LOG.md`. No GPU run; only this append.

### 7.1 Verified corrections

| Item | v3 evidence | EA check |
|---|---|---|
| GEMV table | 6 cases including `o_proj`; gate labeled below threshold; 3 reps at `block_n=16`; lm_head **1.73x [1.70,1.82]**, gate_up 0.90x [0.89,1.23], down 1.04x [1.02,1.04], qkv 1.02x [0.70,1.03], o_proj 0.60x [0.51,0.75], gate 0.67x [0.61,0.78] | **CLOSED in the v3 artifact, `FINAL_STATUS:70`, the log, and E30 §2.1/§3 (committed in `5342990`).** Only lm_head is a stable, sizable gain. |
| NLL v3 | 1024 per-token deltas; `tokenizer_path` + SHA `8eea70c4…`; text source; bootstrap seed 20261208/method; margin provenance "prospectively specified... no separate dated freeze" | **CLOSED in content and citation.** The v3 artifact is self-describing; E30 §2.2 cites v3 (committed in `5342990`). |
| Margin provenance | No separate freeze; the script and artifact say so | **CLOSED.** |
| Cross-model paired | `p6x_paired_analysis_*.json` + `analyze_cross_model_session.py`: 340M **1.07947 [1.02757,1.12992]**, Kestrel **1.03855 [0.98997,1.07711]**, `n_regress=1` each | **CLOSED.** I decoded the artifact (UTF-16LE) and reproduced the E30 numbers. |
| Graph caveat | E30 §2.4: valid run repeats the same final prompt token for five warmups + capture; 5.9% is constant-token repeat drift | **CLOSED.** |
| Manifest/provenance | 18 entries; all hashes match; status flags added; provenance sidecar present | **18/18 hashes match; `p7_int8_nll64` is still marked `current`; sidecar is stale (see §7.2).** |

### 7.2 P0 — provenance/metadata before SIGN (no re-run required)

1. **E30 document fixes: closed in `5342990`.** §2.2 cites v3, §3 says "1.73x on lm_head only; other E4 shapes 0.60-1.04x," and §1.1 adds the 1.3B `use_short_conv=false` caveat. The claim boundary now matches the v3 table. No action.

2. **The provenance sidecar is stale.** `e30_provenance.json` still has `"git_head": "c158feb…"` and the **old** `p7_int8_gemv.py` / `p7_int8_nll.py` hashes (`433b6d36…` / `4b68b431…`). The current v3 script hashes are `342656a1…` / `d7e2e62f…`; `analyze_cross_model_session.py` is not in the sidecar at all. Update `git_head` to `64984a6…` (the v3-script commit; `5342990` is docs/manifest only), refresh the two script hashes, add the analysis script, re-hash the sidecar, and update its manifest entry. Otherwise the v3 artifacts are not tied to their producing code.

3. **Align the v3 schema labels.** The v3 NLL artifact's `schema` still says `p7_int8_nll_v2`, and the GEMV v3 artifact's `schema` says `p7_int8_gemv_v1`. Update `p7_int8_nll.py`/`p7_int8_gemv.py` and the artifacts to `p7_int8_nll_v3`/`p7_int8_gemv_v3` so the citation, filename, and schema agree. Low risk; changing the artifacts requires re-hashing the manifest, but no re-run is needed.

4. **Fix `p7_int8_nll64` status.** The manifest marks `p7_int8_nll64_20261208_153031.json` as `"current"`, but it is the old off-by-one 64-token NLL that E30 §3 forbids. Set it to `invalid_off_by_one`/`superseded_by_v3`. The sibling `p7_int8_model` is already `invalid_off_by_one`; this is the remaining inconsistent entry.

### 7.3 P1/P2 remaining disclosures

- **Manifest status flags: mostly closed in `5342990`.** Graph runs now carry `invalid`/`exploratory_valid`, and GEMV v1/v2/NLL v2 are superseded; only `p7_int8_nll64` remains mislabeled `current` (P0-4).
- **Paired-analysis encoding.** `p6x_paired_analysis_*.json` is UTF-16LE with BOM; standard `json.load` without `encoding="utf-16"` fails. Re-encode as UTF-8 (or document the encoding). `analyze_cross_model_session.py` has a hard-coded `D:\experiment-tzh` path and prints to stdout; add `--base`/`--out` or document the capture.
- **GEMV metadata hygiene.** `p7_int8_gemv.py:3-4` still says `mlp_down 1024x5632` and `gate 160x1024`; lines 67-68 duplicate `deq_err = cmp(...)`. Fix the docstring and duplicate line; the schema is covered by P0-3.
- **Drift provenance.** E30 §2.2 line 63's 0.005562 is the prefill-output drift with only `lm_head` quantized (the T=128 body uses the BF16 fallback). The v1 full-model first-decode drifts (0.005714 / 0.006531) independently exceed 1e-3; cite both so the stop is not read as depending on the lm_head-only number.
- **NLL CI scope.** The 1024 tokens are one contiguous WikiText-2 chunk; the bootstrap resamples tokens, not documents. State "token-level bootstrap on one contiguous chunk; not document-clustered." The +0.05-nat margin PASS is robust in magnitude (mean +0.0007 vs +0.05), but the CI should not be read as a document-level 95% CI.
- **Cross-model table columns.** E30 §1.2's `two_pass`/`fused` columns (30.27/26.86; 28.17/26.81) are upper medians; dividing them gives 1.127/1.051, not the paired geomean 1.079/1.039. Label them or replace them with the paired per-seed table.
- **Session regime.** E30 §1.2 should state that the session runs use FP32 weights and the stepwise FP32 prefill fallback (SMEM), with a fixed mode order and 12 tokens/seed. The paired speedup is unaffected, but the regime is not BF16/production.

### 7.4 Exact permitted final claim (after the P0 fixes)

> "Direction C was stopped at its pre-registered logit-drift gate: the first-call logit rel-L2 is 0.00556 (>1e-3), even though the corrected 1024-token NLL delta is +0.00068 nats (token-level paired bootstrap 95% CI [−0.00293,+0.00420], inside the +0.05-nat prospectively specified margin). The NLL is supporting evidence on one contiguous WikiText-2 chunk, not a quality-preserving claim. In the E4 GEMV microbench (3 reps, `block_n=16`), only lm_head shows a stable, sizable gain: 1.73x [1.70,1.82]; the other model shapes are neutral-to-slower (gate_up 0.90x [0.89,1.23]; down 1.04x [1.02,1.04]; qkv 1.02x [0.70,1.03]; o_proj 0.60x [0.51,0.75]); the 168-wide gate is below the model threshold (0.67x, microbench-only). Eager model-level is 0.91–0.98x; graph replay is 1.45x (three timing runs; one valid constant-token correctness run) but exploratory and not quality-preserving. Cross-model session decode (FP32, stepwise prefill, n=6, 12 tokens/seed) is 1.079x [1.028,1.130] (GDN-340M) and 1.039x [0.990,1.077] (Kestrel, not significant), preliminary; graph capture on the adapter path is not implemented. The conv kernel is exact at the tested widths; C=6144 is synthetic; the 1.3B shares the q/k/v width C=3072 but has no trained short conv (`use_short_conv=false`, synthetic identity conv)."

### 7.5 Sign-off

**CONDITIONAL (EA).** The v3 evidence and the E30 claim boundary are now sound: the NLL is a valid paired 1024-token check, the margin is prospectively specified, the GEMV table shows the honest result (only lm_head is a stable win), the cross-model paired numbers are reproducible, the graph caveat is present, and the E30 document fixes are committed in `5342990` (§2.2 cites v3; §3 says lm_head only; §1.1 adds the 1.3B `use_short_conv=false` caveat). The remaining blockers are provenance/metadata: `e30_provenance.json` still points at `c158feb` and the old p7 GEMV/NLL hashes (and omits `analyze_cross_model_session.py`), the v3 schema labels still say v2/v1, and the manifest marks the old `p7_int8_nll64` as `current` although it is the invalid off-by-one NLL. Fix these (no re-run), re-hash the sidecar/manifest, and EA will SIGN. Until then, the numeric claims in §7.4 are correct, but the package is not fully traceable.

*End of §7 (post-5342990 verdict).*

---

## 8. FINAL EA VERDICT (post-9dab064, v4, 2026-12-08)

**FINAL EA VERDICT: CONDITIONAL — v4 artifacts are correct and SIGN-ready; the E30 claim boundary, `FINAL_STATUS`/`EXPERIMENT_LOG`, and one manifest hash still carry v3 values.**

This section supersedes §7 for the post-`9dab064` state. I read the v4 GEMV/NLL artifacts, the paired-analysis v2 artifact and updated analysis script, the refreshed provenance sidecar, the 21-entry manifest, and the current E30 evidence/status/log. No GPU run; only this append.

### 8.1 Verified corrections

| Item | v4 evidence | EA check |
|---|---|---|
| Provenance sidecar | `git_head_at_generation: 5342990`; current hashes `p7_int8_gemv.py 88ab0eff…`, `p7_int8_nll.py 561044a4…`, `analyze_cross_model_session.py c6e4c609…`; analysis script included | **CLOSED.** All sidecar hashes match the current committed scripts. |
| GEMV v4 | schema `p7_int8_gemv_v4`; 6 cases; 3 reps at `block_n=16`; lm_head **1.75x [1.71,1.88]**, gate_up **1.17x [1.14,1.18]**, down **1.22x [1.20,1.62]**, qkv **0.93x**, o_proj **0.80x [0.67,0.88]**, gate **0.75x** | **CLOSED in the artifact and E30 §2.1 table.** Only the E30 §2.1 prose and §3 claim remain v3 (see §8.2). |
| NLL v4 | schema `p7_int8_nll_v4`; 1024 per-token deltas; tokenizer path/SHA `8eea70c4…`; text source; bootstrap seed 20261208/method; “prospectively specified” margin; CI caveat; lm_head-only drift provenance + full-model 0.0057/0.0065 second failure | **CLOSED.** The v4 artifact is self-describing and E30 §2.2 cites it. |
| Paired analysis v2 | ASCII, relative path; 340M **1.07947 [1.02757,1.12992]**, Kestrel **1.03855 [0.98997,1.07711]**, `n_regress=1` each | **CLOSED.** |
| Manifest | 21 entries; `nll64` = `invalid_off_by_one`; `p7_int8_model_152734` = `timing_valid_nll_invalid`; v3 = `superseded_by_v4`; v4/paired-v2 current | **Mostly closed: 20/21 hashes OK; `analyze_cross_model_session.py` is stale (see §8.2.4).** |
| E30 caveats | token-level CI/one chunk; upper-median/FP32-stepwise session note; 1.3B `use_short_conv=false`; graph constant-token caveat | **CLOSED.** |

### 8.2 P0 — documentation/manifest sync before SIGN (no re-run)

1. **E30 §3 “Permitted” still carries v3 GEMV numbers.** Line 87 says “stable 1.73x [1.70,1.82] on lm_head only; the other E4 shapes are 0.60-1.04x.” The v4 table directly above says lm_head **1.75x [1.71,1.88]**, gate_up **1.17x**, down **1.22x**, qkv **0.93x**, o_proj **0.80x**, gate **0.75x**. Replace with the v4 claim and the v3/v4 run-sensitivity caveat (exact wording in §8.4).
2. **E30 §2.1 prose is too strong for v4.** Line 52 says “Only `lm_head` is a stable, sizable gain….” The v4 table shows gate_up 1.17x [1.14,1.18] and down 1.22x [1.20,1.62] are also >1 in this run. Reword to “lm_head is the largest and most run-stable gain; gate_up/down are >1 in v4 but were 0.90x/1.04x in v3, so the non-lm_head results are run-sensitive.” Do not claim “only lm_head” when the cited v4 run says otherwise.
3. **`FINAL_STATUS.md:70` and `EXPERIMENT_LOG.md:502` still carry v3 numbers.** They say lm_head 1.73x and other shapes 0.60–1.04x. Update both to the v4 set (1.75x, 1.17x, 1.22x, 0.93x, 0.80x, 0.75x) or label them v3/superseded.
4. **The manifest’s analysis-script hash is stale.** Entry `analyze_cross_model_session.py` has `sha256 7ceafe4c…` and `bytes 1154`; the current file (and the provenance sidecar) is `c6e4c609…`, 1,356 bytes. Update the entry and re-hash the manifest. This is the only bad hash among 21 entries.

### 8.3 P2

- `p7_int8_gemv.py:67-68` still duplicates `deq_err = cmp(w_deq, w_bf16)`. Remove one line; no numeric effect.

### 8.4 Exact permitted final claim (v4, copy-ready)

> “In the v4 E4 GEMV microbench (3 reps, `block_n=16`), lm_head is the largest and most run-stable gain (**1.75x [1.71,1.88]**); gate_up is **1.17x [1.14,1.18]** and mlp_down is **1.22x [1.20,1.62]** in v4, but v3 measured gate_up 0.90x/mlp_down 1.04x, so the non-lm_head results are run-sensitive; qkv **0.93x**, o_proj **0.80x**, and the below-threshold gate **0.75x** are slower. The NLL delta is **+0.00068 nats** (token-level paired bootstrap 95% CI **[−0.00293,+0.00420]**, inside the +0.05-nat prospectively specified margin); the NLL is supporting evidence on one contiguous WikiText-2 chunk, not a quality-preserving claim. The first-call lm_head-only prefill drift is **0.00556** (>1e-3; the earlier full-model 0.0057/0.0065 is an independent second failure), so Direction C is **stopped**. Eager model-level is 0.91–0.98x; graph replay is 1.45x (three timing runs; one valid constant-token correctness run) but exploratory and not quality-preserving. Cross-model session decode (FP32, stepwise prefill, n=6, 12 tokens/seed) is **1.079x [1.028,1.130]** (GDN-340M) and **1.039x [0.990,1.077]** (Kestrel, not significant), preliminary; graph capture on the adapter path is not implemented. The conv kernel is exact at the tested widths; C=6144 is synthetic; the 1.3B shares the q/k/v width C=3072 but has no trained short conv (`use_short_conv=false`, synthetic identity conv).”

### 8.5 Sign-off

**CONDITIONAL (EA).** The v4 evidence is correct: the GEMV artifact is a proper 3-rep `block_n=16` table, the NLL v4 is self-describing, the paired analysis v2 is ASCII/relative, the provenance sidecar hashes match the current scripts, and the manifest statuses are mostly right. I am not signing yet because the **claim boundary and status docs still advertise v3 numbers** that the v4 table contradicts (especially “other shapes 0.60–1.04x” vs v4 gate_up 1.17x/down 1.22x), and the manifest’s analysis-script hash is stale. These are four documentation/manifest edits, not re-runs. Apply §8.2 and EA will **SIGN**; until then, use only the §8.4 v4 claim, not the v3 1.04–1.63x/0.60–1.04x text.

*End of §8 (post-9dab064 verdict).*

---

## 9. FINAL EA VERDICT (post-6fb6b23, v4, 2026-12-08)

**FINAL EA VERDICT: SIGN (EA) — the E30 exploratory, stopped-direction record is accepted.**

This section supersedes §8. I read the current E30 evidence, `FINAL_STATUS`/`EXPERIMENT_LOG`, the v4 GEMV/NLL artifacts, the paired-analysis v2 artifact/script, the refreshed provenance sidecar, and the 21-entry manifest. No GPU run; only this append.

### 9.1 Closure of the §8.2 P0 items

| Item | Check |
|---|---|
| E30 §3 v4 GEMV claim | **PASS.** Line 87 now says lm_head 1.75x [1.71,1.88]; other E4 shapes 0.75–1.22x; the NLL/stop sentence is intact. |
| E30 §2.1 wording | **PASS.** lm_head largest/most run-stable; gate_up/down >1 in v4 but 0.90x/1.04x in v3, so run-sensitive; qkv/o_proj/gate slower. |
| `FINAL_STATUS:70` / `EXPERIMENT_LOG:502` | **PASS.** Both now carry the v4 set (1.75x; gate_up 1.17x; down 1.22x; qkv 0.93x; o_proj 0.80x; gate 0.75x). |
| Manifest analysis-script hash | **PASS.** `c6e4c609…`, 1,356 B; all 21 entries hash-verified, no bad entries. |
| E30 §2.4 citation discipline | **PASS.** Cites only the `timing_valid_nll_invalid` 0.98x / 0.0057; the invalid 64-token 0.91x/0.0065 is explicitly not used. |
| Provenance sidecar | **PASS.** `git_head_at_generation: e5e832b`; GEMV `fec12fd2…`, NLL `561044a4…`, analysis `c6e4c609…`; all match the current committed scripts. |
| v4 schemas / paired v2 | **PASS.** GEMV `p7_int8_gemv_v4`, NLL `p7_int8_nll_v4`; paired v2 is ASCII with a relative path. |
| Duplicate line | **PASS.** `p7_int8_gemv.py` duplicate `deq_err` removed. |

### 9.2 Non-blocking provenance notes

1. **No-op cleanup after generation.** The v4 GEMV artifact was generated at 16:29, before the 16:37 commit `e5e832b` that removed the duplicate `deq_err` assignment. The sidecar records the cleaned script (`fec12fd2…`) at `e5e832b`; the artifact was generated by the pre-cleanup script (`88ab0eff…`). The removed line was an idempotent duplicate assignment, so the artifact is reproducible and the numbers are unaffected. If literal generation provenance is required, re-run with `fec12fd2` or record both hashes; this is a note, not a blocker.
2. **Artifact metadata gap.** The individual E30 JSONs still lack `exit_code`/P6-style per-artifact metadata; the sidecar covers env/git/ckpt/script hashes. This is the acknowledged exploratory-record gap. E30 is stopped/exploratory and supports no paper-level INT8 or cross-model graph claim.

### 9.3 Permitted claim

The exact v4 claim in **§8.4** remains the permitted wording. Do not use the v3 1.73x/0.60–1.04x text or the invalid 0.91x/0.0065 figures.

### 9.4 Sign-off

**SIGN (EA).** The four P0 items are closed: the E30 claim boundary and status docs now match the v4 artifacts, the manifest is 21/21, the analysis-script hash is current, and the provenance sidecar pins the current scripts. The v4 evidence is honest: only lm_head is the largest and most run-stable GEMV gain; gate_up/down are run-sensitive; the NLL is a valid paired 1024-token supporting check on one contiguous chunk; and the binding verdict remains **Direction C STOPPED** at the pre-registered 1e-3 logit-drift gate, with the full-model 0.0057 as an independent second failure. This signs the exploratory E30 record only; it does not authorize a model-level INT8, quality-preserving, or cross-model graph claim.

*End of §9 (post-6fb6b23 verdict).*

---

## 10. Addendum to §8.4 — eager timing citation (post-0af48e9, 2026-12-08)

**Purpose.** NP identified one inconsistency in the signed EA report: §8.4 still contains the phrase “Eager model-level is 0.91–0.98x,” while §9.3 and E30 §2.4 forbid citing the invalid 0.91x from `p7_int8_nll64_20261208_153031.json` (status `invalid_off_by_one`). This addendum supersedes that phrase; **§8.4 itself is not edited**.

**Correction.** The permitted eager timing citation is **0.98x only**, from `p7_int8_model_20261208_152734.json` (status `timing_valid_nll_invalid`: timing valid; its off-by-one NLL is invalid and is not used). The 0.91x from the 64-token NLL run is **not** part of the permitted claim and must not be cited. Use this sentence in place of the §8.4 phrase:

> “Eager model-level is **0.98x** (the valid timing in the `timing_valid_nll_invalid` model artifact `p7_int8_model_20261208_152734.json`; its NLL is invalid and not used). The 0.91x from `p7_int8_nll64_20261208_153031.json` (status `invalid_off_by_one`) is not part of the permitted claim.”

**Verification at HEAD `0af48e9`.** E30 header: “CA SIGN, EA SIGN; DA/RM/NP E30 reviews pending”; disposition section: Direction C closed, arena port deferred, no paper claim; manifest 22/22 hashes verified. E30 §2.4 already cites only the 0.98x/0.0057; the 0.91x/0.0065 is not used.

**Re-affirmation.** The final EA verdict remains **SIGN (EA)** for the exploratory E30 record. This addendum changes only the eager timing citation in §8.4; it does not reopen the Direction C stop (first-call lm_head-only drift 0.00556 > 1e-3; full-model 0.0057 as an independent second failure), the v4 GEMV result, the NLL supporting check, or the cross-model session result. No paper-level INT8, quality-preserving, or cross-model graph claim is authorized.

*End of §10 addendum.*

---

## 11. Post-sign remediation addendum (ba82337 / 611c41e / current HEAD 6bb6822, 2026-12-08)

**EA SIGN remains valid for the exploratory E30 numeric/claim record.** The post-sign edits — synthetic labels (`155ae6c`), traceability (`4df796c`), single-run/`torch_chain` disclosure (`a4a972c`), group-audit remediation, and the arena-only scope note (`611c41e`) — are documentation/provenance/code-hygiene. The numbers and permitted claim are unchanged: GEMV lm_head **1.75x [1.71,1.88]**, other medians **0.745–1.216x**; NLL **+0.00068 [−0.00293,+0.00420]**; session **1.0795/1.0385**; drift **0.00556 > 1e-3**. Direction C remains stopped; no paper claim.

**Verified.** The v3 paired analysis (`p6x_paired_analysis_v3_*`) reproduces the paired stats and adds t-CI (340M [1.0063,1.1580], Kestrel [0.9776,1.1033]) and input SHA256s. The status sidecar (`e30_artifact_status_20261208.json`) marks the invalid NLL/graph artifacts uncitable. The v4 artifacts were not overwritten (GEMV `458e211d…`, NLL `195f67be…`; timestamps 16:29/16:30). At the requested `ba82337`, the `611c41e` arena-note state, and current HEAD `6bb6822` (a docs-only `FINAL_STATUS` note), the E30 header records **all five roles SIGN** (the CA/EA-only header was the earlier `0af48e9` state), and the manifest is **24/24 hashes verified** (the 22/22 count is stale; entries 23/24 are the provenance and status sidecars).

**Substantive provenance issue — v6 `scripts_at_generation` is stale.** The field lists the 5342990 v3/v2/v1 scripts, not the v4/v3 generating scripts:
- `p7_int8_gemv.py 342656a1…` is the `64984a6` v3 script (schema `p7_int8_gemv_v1`); the v4 artifact has schema `p7_int8_gemv_v4` and was generated by the v4 script (`88ab0eff…` worktree; the sidecar's own `gemv_generation_note` says so). Field and note conflict.
- `p7_int8_nll.py 2d1282f2…` is the `64984a6` v3 script (schema `p7_int8_nll_v2`); the v4 artifact has schema `p7_int8_nll_v4` and was generated by the v4 script (`561044a4…` worktree / `c9ab845d…` LF).
- `analyze_cross_model_session.py 7ceafe4c…` is the v1 analysis (1,154 B); the v3 paired analysis was generated by `904c360d…` (4,707 B).

The note “at 5342990, the commit at which the v4 artifacts were generated” is inaccurate: 5342990 predates the v4 scripts; the v4 artifacts were generated from uncommitted v4 scripts. Correct `scripts_at_generation` to the actual generating hashes (or re-run v4 with the canonical script) and fix the note. This is a **provenance-accuracy defect only**: it does not change the numbers, the §8.4 permitted claim, or the SIGN for the numeric/claim record. Until corrected, do not cite v6 `scripts_at_generation` as the v4-producing code.

**Update (HEAD `469d1f0`; current HEAD `232158d`):** The EA `scripts_at_generation` finding is **closed**. The field now records the actual generating worktree hashes (p4 `ca01fc64…`, p6 `bcce7efa…`, GEMV `88ab0eff…` pre-cleanup, NLL `561044a4…`, model `446d4e1b…`, graph `2f2d12fb…`, analyze v3 `904c360d…`; `analysis_scripts_at_generation` adds v2 `c6e4c609…`), and the note correctly says 5342990 is only the nearest base. EA **SIGN remains valid** at `469d1f0` and the later docs/hash-cascade commits through `232158d`. Two residual documentation nits: `gemv_generation_note` still ends with the old “scripts_at_generation records 5342990 blobs for the other scripts” clause, and the provenance `annotation_sidecar` hash `98d4152f…`/14,207 B is stale against the status sidecar at `469d1f0` (`d4d4e6b9…`/13,893 B) and current HEAD (`cf42198c…`/14,332 B); refresh both. No numeric or claim change; the permitted claim remains §8.4.

**Closure (912f1f0; current HEAD 84731e3): EA residual nits closed at 912f1f0; EA SIGN remains valid; no numeric/claim change.**

*End of §11 addendum. No source, data, or other report was modified; only this append was made.*
