# Group Audit: INT8 Weight-Only GEMV Kernel + Microbenchmark (E30 / Direction C)

**Date**: 2026-12-08
**Auditor**: CUDA/Triton kernel audit (read-only subagent)
**Commit range**: `f031504^..d4d5ba6` (HEAD `d4d5ba6`, tag `v1.7`)
**Verdict**: **PASS** — no HIGH or MEDIUM findings. The kernel, the quantizer, and every v4
number were independently verified. Eight LOW findings, all non-blocking; none requires a
re-run. The only follow-up is one editorial reword (F1a) and one rounded bound (F1b).

**One-line answer on E30 §2.1**: supported. All 6 numeric rows reproduce exactly (medians,
ranges, rel-L2 to <= 1e-9), and the table's 2-dp rounding is correct. The only unsupported
reading is the prose superlative "most run-stable" in the within-run sense (it is true only
across v3 -> v4); see F1.

---

## 1. Scope and method

Read-only audit of:

| Item | Path | SHA256 |
|---|---|---|
| Kernel | `triadic-gdn-inference/src/kernels/int8_gemv.py` | `a075e64397ccc0dcf5a555d53e3ed027c26c00c78f21d976e090e9a12e9c6103` |
| Script | `triadic-gdn-inference/scripts/p7_int8_gemv.py` | `fec12fd217deabdb5154140b288b30c88ca502b76a5742f156d895a8de70ded0` |
| v4 artifact | `results/phase_ii/p7_int8/p7_int8_gemv_v4_20261208_162904.json` | `458e211de57be14c0d2a406477bcac456ca84069a0e1d99da0e20bfe790b20d2` (5123 B) |
| v3 artifact | `results/phase_ii/p7_int8/p7_int8_gemv_v3_20261208_161430.json` | `a50ab93a40620999bd6d5467e0c86279a53e39303c8b8d51f7e97e192a01e6bc` (5135 B) |
| Integration | `scripts/p7_int8_model.py` (Int8Linear, threshold, dispatch) | `446d4e1b8fe7e374d13006e61323e7c43b2e22066c7c5229ea24f7bd99d12e7c` |

The v4 hash and byte count match `results/manifests/e30_run_manifest.json:115-118`. The kernel
blob is byte-identical at `f031504`, `64984a6`, `9dab064`, `e5e832b`, `d4d5ba6`
(`a075e643...`), so the audited kernel is the one used for both v3 and v4.

What I ran (nothing wrote into the repo; `py_compile` was redirected with
`PYTHONPYCACHEPREFIX` and returned 0):

1. `python -m py_compile` on both files — exit 0.
2. Full numeric reproduction of v4 from `torch.manual_seed(20261208)` (no timing) — exact match
   (Section 4).
3. Independent kernel oracle: output vs FP32 `dequant(W) @ x` computed outside Triton, plus a
   correctly-rounded BF16 oracle; tail shapes `40x1000`, `17x300`, `1x1024`, `16x256`;
   dtypes BF16/FP16/FP32; 1-D and 2-D input; zero rows; `block_n` 8 and 16. GPU: RTX 3050 Ti
   Laptop, torch 2.14.1+cu130, triton 3.9.0.
4. Artifact arithmetic: medians, ranges, per-rep `bf16_ms/int8_ms`, duplicate detection, timer
   grid, effective bandwidth.
5. Quantization on **real** `checkpoints/gdn340m` tensors (read-only `safe_open`).

No `compute-sanitizer` is installed on this machine (no CUDA toolkit; torch bundles the
runtime), so OOB coverage is from masked-tail functional tests, not memcheck (F4).

---

## 2. Kernel audit — `src/kernels/int8_gemv.py`

### 2.1 Quantization math (lines 44-49)

```python
w32   = w.detach().float()                                   # :46
scale = w32.abs().amax(dim=1).clamp_min(1e-12) / 127.0       # :47
q     = torch.round(w32 / scale[:, None]).clamp(-127, 127).to(torch.int8)   # :48
```

* Axis is correct: `dim=1` reduces over K, so one scale per row = per **output channel** for a
  row-major `[N, K]` weight. This is the right axis for `y = x W^T`.
* Symmetric, zero-point 0, range `[-127, 127]` (asymmetric -128 unused). Correct for
  weight-only symmetric quantization; no zero-point is needed or claimed.
* `clamp_min(1e-12)` before the division: a zero row gives `scale = 7.874e-15`, `q = 0`, and
  `dequant = 0`; I verified `out[0] == 0` and no NaN. No division-by-zero.
* `max|row|/scale` is exactly 127.0 (checked on 4 real tensors), so `round()` can never produce
  128; the clamp is redundant but harmless. No int8 overflow, no ±127.5 edge case that escapes
  the clamp.
* Dequant on the fly is algebraically exact: the kernel accumulates `sum(w_q * x)` in FP32 and
  multiplies by the row scale **once** at the end (`int8_gemv.py:39-41`). Since the scale is
  constant per output row, `s * sum(w_q x) == sum((s*w_q) x)`. This is correct and cheaper than
  per-element dequant.

Rel-L2 checks (dequantized vs BF16 source):

| Weight | K | Quant rel-L2 | Note |
|---|---|---|---|
| Benchmark `32000x1024` N(0,1) | 1024 | 0.008068 (artifact) / 0.008068 (mine) | Gaussian, matches E30 0.0083 output |
| Real `lm_head.weight` `[32000,1024]` | 1024 | **0.011914** | 48% worse than the synthetic case |
| Real `mlp.down_proj` `[1024,2816]` | 2816 | 0.008540 | |
| Real `mlp.gate_proj` `[2816,1024]` | 1024 | 0.007698 | |
| Real `attn.o_proj` `[1024,1024]` | 1024 | 0.007967 | |

So "rel-L2 ~0.008" is correct **for the benchmark's N(0,1) weights**, which is what the artifact
reports; the deployed 340M lm_head is 0.0119 (F5). No rounding/axis/tail bug.

### 2.2 Kernel structure (lines 20-41)

* `pid = program_id(0)`, `noff = pid*BLOCK_N + arange(BLOCK_N)` (`:28-29`); one program per
  16 output rows.
* `acc = tl.zeros((BLOCK_N,), tl.float32)` (`:30`) — FP32 accumulation, as claimed.
* K loop: `x` masked (`koff < K`, `:33`), `w` masked on **both** axes
  (`noff < N` and `koff < K`, `:36`), both with `other=0`, so a tail contributes exactly zero.
* Indexing `W + noff[:,None]*K + koff[None,:]` (`:35`) is the correct row-major `[N,K]` stride;
  the minor axis is contiguous, so each row segment is coalesced.
* `acc += tl.sum(w.to(tl.float32) * x[None,:], axis=1)` (`:39`): promotion int8->FP32 is explicit,
  multiply and reduction are FP32. No `tl.dot` — correct for a GEMV (a `dot` needs M>=16 and
  would not help at batch 1); it also means no tensor-core precision path is involved.
* Epilogue: `(acc * s).to(OUT.dtype.element_ty)` (`:41`), store masked (`noff < N`). Output dtype
  follows the activation dtype (`:59`), so a BF16 activation yields BF16 logits like the baseline.
* No atomics, no cross-program writes: each program owns disjoint output rows. No race.
* `N` and `K` are `tl.constexpr` (`:23-24`), so each shape is a separate compilation; that is
  why JIT happens on the untimed first call (Section 3).

### 2.3 Independent correctness results

Oracle: `gold32 = (q.float()*s[:,None]) @ x.float()` in FP32 outside Triton; `gold_bf =
gold32.to(bfloat16)`.

| Shape | block_n | exact vs `gold_bf` | max abs vs `gold32` | deterministic | NaN/Inf |
|---|---|---|---|---|---|
| 32000x1024 | 16 | 31994/32000 (6 differ by exactly 1 BF16 ulp) | 0.320 | yes | none |
| 168x1024 (N tail: 8/16 valid) | 16 | 168/168 | 0.232 | yes | none |
| 1024x2816 | 16 | 1024/1024 | 0.463 | yes | none |
| 40x1000 (N and K tails) | 16 | 40/40 | 0.108 | yes | none |
| 17x300 (both tails, K<BLOCK_K) | 16 | 17/17 | 0.030 | yes | none |
| 1x1024 (N < BLOCK_N) | 16 | 1/1 | 0.182 | yes | none |
| 16x256 (exact tile) | 16 | 16/16 | 0.102 | yes | none |
| 3136x1024 / 5632x1024 | 8 | 3136/3136, 5631/5632 | 0.249 | yes | none |

The 6/32000 one-ulp differences are FP32 reduction-order effects (chunked `tl.sum` vs cuBLAS at
the BF16 rounding boundary), not a kernel error. All six artifact shapes (32000x1024,
5632x1024, 1024x2816, 3136x1024, 1024x1024, 168x1024) were individually re-run and match the
artifact numerics to <= 1e-9 (Section 4).

dtype/shape contract: 1-D input -> `[N]`, 2-D `[1,K]` -> `[1,N]`, output dtype = input dtype
(verified BF16/FP16/FP32); `x.reshape(-1)` handles a contiguous `[1,K]` without a copy.

**Residual risk**: `int8_gemv` does not assert `w_int8.shape[1] == x.numel()` or
`w_int8.is_contiguous()` (`:52-64`). A mismatched/non-contiguous W silently reads wrong memory
or garbage. All in-repo callers satisfy both (quantizer returns `.contiguous()` at `:49`), so
this is robustness, not a live bug (F7).

---

## 3. Microbenchmark audit — `scripts/p7_int8_gemv.py`

| Question | Answer | Evidence |
|---|---|---|
| Weights quantized once outside the timed loop? | **Yes.** `q, s` computed before any `bench()` call and captured by the lambda. | `:57`, `:65` |
| Does the timed INT8 call pay dequant the model does not? | **No.** Dequant is fused in the kernel (`int8_gemv.py:39-41`); the model pays the same per call. The *one-time* quantization cost (paid once at load) is outside the timed region for the INT8 arm; the BF16 arm has no such cost. | `:57`, `p7_int8_model.py:45` |
| BF16 baseline under the same conditions? | **Yes.** Same tensor/process, same `bench()` (`warmup=20`, `iters=100`), same per-iteration event pair + sync, same median-of-100; `F.linear` is the exact deployed `nn.Linear` op (the checkpoint linears have no bias). | `:29-39`, `:59`, `:64` |
| 3 reps? | **Yes**, but three *in-process* repetitions of `bench()`, not three process runs. | `:63-66` |
| CUDA sync? | **Yes**, after warmups and after every timed iteration; correct, but exposes launch latency (below). | `:32`, `:36` |
| Median and range? | Median of 100 per rep, median of 3 reps (`sorted(...)[1]`), range = min/max of the 3 ratios. | `:38-39`, `:68-74` |
| JIT compile inside timing? | **No.** The first `int8_gemv` call at `:60` compiles and runs before `bench()`; 20 warmups follow. | `:60`, `:29-32` |
| Overwrite guard / env gate | Present (`refusing to overwrite`, `TRITON_DEFAULT_FP_FUSION must be explicitly 0`). | `:12-13`, `:46-47` |
| Seed | `torch.manual_seed(20261208)`; reproduces the artifact exactly. | `:52` |

**Timer**: every stored value is an exact multiple of 32 ns (e.g. 0.05119999870657921 ms =
1599.99996 x 32 ns; 0.21398399770259857 ms = 6686.99993 x 32 ns). That is the event/timestamp
resolution, not a bug; the largest possible bias is 64 ns on a 50 us measurement (0.13%). It
does explain why qkv reps 0 and 1 are byte-identical (F2).

**Launch floor** (main methodological caveat, F3). Because the harness syncs after *every*
iteration, the measured interval includes the CPU enqueue gap (GPU idle between `s.record()`
and kernel arrival). Effective bandwidth from the v4 medians:

| Case | Weight MB (BF16 / INT8) | BF16 GB/s | INT8 GB/s | INT8 time |
|---|---|---|---|---|
| lm_head | 65.54 / 32.77 | 175.3 | 151.7 | 216.1 us |
| mlp_gate_up | 11.53 / 5.77 | 146.3 | 85.3 | 67.6 us |
| mlp_down | 5.77 / 2.88 | 90.8 | 55.2 | 52.2 us |
| qkv | 6.42 / 3.21 | 125.4 | 58.1 | 55.3 us |
| o_proj | 2.10 / 1.05 | 52.5 | 20.5 | 51.1 us |
| gate | 0.34 / 0.17 | 8.8 | 3.3 | 52.1 us |

At 151.7 GB/s the gate's 0.17 MB transfer is ~1.1 us, yet the call measures 52.1 us: ~50 us is
fixed call overhead. The same floor puts o_proj at ~44 us of overhead. So the 0.67-0.93x
small-shape results are **call-level dispatch ratios**, not kernel-throughput ratios; the
~10-20 us gap between the cuBLAS and Triton launchers alone explains o_proj/gate being < 1x.
This is faithful to the eager model path (which is why E30 §2.4 reports 0.98x eager) and does
not contradict any stated claim, but it should not be read as "the INT8 kernel is
memory-inefficient at these sizes".

**Where the 1.75x comes from**: lm_head is the only case large enough to amortize the call
overhead and approach HBM bandwidth; the BF16 arm is already at 175 GB/s (91% of the ~192 GB/s
part peak) and INT8 moves exactly half the bytes at 151.7 GB/s (79% of peak). The measured
1.73-1.75x is 86.5-87.3% of the 2.0x byte-ratio ceiling (1.7299 ratio-of-medians; 1.7467
median-of-ratios). The number is physically consistent and, if anything, conservative: an INT8
kernel reaching BF16's 175 GB/s plus the same ~10 us call overhead would land near 1.9x.

---

## 4. Independent recomputation of v4

Recomputed from the JSON (no trust in the stored aggregates), then re-derived from
`torch.manual_seed(20261208)` with the committed kernel:

| Case | Stored median | Recomputed | Stored range | Recomputed | Verdict |
|---|---|---|---|---|---|
| lm_head | 1.746673 | 1.746673 | [1.712881, 1.880628] | same | exact |
| mlp_gate_up | 1.166667 | 1.166667 | [1.139644, 1.184704] | same | exact |
| mlp_down | 1.215686 | 1.215686 | [1.196078, 1.615385] | same | exact |
| qkv | 0.925926 | 0.925926 | [0.925926, 0.926462] | same | exact |
| o_proj | 0.795918 | 0.795918 | [0.667032, 0.881653] | same | exact |
| gate_below_threshold | 0.745098 | 0.745098 | [0.707182, 0.760000] | same | exact |

* `speedup == bf16_ms / int8_ms` for all 18 reps (max residual < 1e-12).
* `speedup_median` is the middle of the 3 ratios (not the ratio of medians; for lm_head that
  distinction is 1.7467 vs 1.7299 - immaterial, but worth knowing).
* "other medians 0.75-1.22x": actual **0.7451-1.2157** (0.745 rounds to 0.75 at 2 dp; as a
  stated lower bound it is 0.005 optimistic - F1b).
* "run range 0.67-1.62": actual **0.6670-1.6154** across the 5 non-lm_head cases - exact.
* lm_head "1.75x [1.71,1.88]": **1.7467 [1.7129,1.8806]** - exact.

Seed reproduction (no benchmark): all six `weight_quant_rel_l2` and `out_rel_l2` values match
the JSON to **< 1e-9** (e.g. lm_head 0.0080681/0.0082634, down 0.0087407/0.0091316,
gate 0.0081204/0.0082665), and `top1_agree` is true for all six. This is strong evidence the
artifact was produced by the committed quantizer/kernel with the recorded seed.

Artifact is internally clean: 6 cases in the documented order, `all_finite: true`, `reps` carry
raw medians for both arms. (The `all_finite` predicate is only a NaN check on rel-L2 - F7.)

---

## 5. v3 vs v4 and the "largest / most run-stable" claim

v3 (script at `64984a6`) and v4 (script at `9dab064`) use the same kernel and the same measurement
code; the two script revisions differ only in the schema string, and `9dab064` -> HEAD only
removes a duplicated `deq_err` line. `provenance:18` records the pre-cleanup CRLF hash
`88ab0eff...`, which I verified equals CRLF(`9dab064` blob). Their rel-L2 values are
bit-identical; only timings differ.

Per-case stability (ratio max/min over the 3 reps; lower = more stable):

| Case | v3 spread | v3 rank | v4 spread | v4 rank | median change v3->v4 |
|---|---|---|---|---|---|
| lm_head | 1.0681 | 2nd | 1.0979 | **4th** | **+0.9%** |
| mlp_gate_up | 1.3782 | 4th | 1.0395 | 2nd | +29.4% |
| mlp_down | 1.0200 | **1st** | 1.3506 | 6th | +16.9% |
| qkv | 1.4837 | 6th | **1.0006** | **1st** | -9.1% |
| o_proj | 1.4628 | 5th | 1.3218 | 5th | +31.9% |
| gate | 1.2836 | 3rd | 1.0747 | 3rd | +10.6% |

* "**largest**": supported in both (v3 1.7312, v4 1.7467; next best is 1.2157). All six
  lm_head reps across v3+v4 lie in [1.7018, 1.8806], so "stable 1.75x [1.71,1.88] on lm_head
  only" is supported.
* "**most run-stable**": not supported *within a run* - qkv (1.0006) and mlp_gate_up (1.0395)
  are tighter than lm_head (1.0979) in v4, and mlp_down (1.0200) beats it in v3. It is supported
  *across versions*: lm_head's median moves 0.9%, versus 9-32% for every other case. The intended
  meaning is presumably the latter; reword to avoid a claim the artifact contradicts on its face
  (F1a).

No v3-vs-v4 contradiction of the E30 table: E30 already says gate_up/down were 0.90x/1.04x in v3
and are run-sensitive, and cites only v4. That disclosure is accurate.

---

## 6. Is E30 §2.1 supported?

`submission/artifacts/E30_DIRECTION_C_EVIDENCE.md:39-52` and the permitted claim at `:87`.

| Claim | Verdict | Evidence |
|---|---|---|
| "E4 shapes" | Supported | 3136x1024 and 168x1024 are the author model's fused `qkv_proj`/`gate_proj` (`gdn340m_weight_map.md:64`); 32000/5632/2816/1024 match config+map; 168*1024 < 500k threshold, so correctly labelled below-threshold. |
| "3 repetitions, model block_n=16" | Supported | Script `:63-66`, `:60/:65`; model uses `block_n=16` at `p7_int8_model.py:62`. "Repetitions" is in-process (F2). |
| output rel-L2 0.0083/0.0083/0.0091/0.0082/0.0084/0.0083 | Supported | Artifact lines 8, 39, 70, 101, 132, 163; reproduced to 1e-9. |
| top-1 agree | Supported | 6/6 `true`; reproduced. |
| lm_head 1.75x [1.71,1.88] | Supported | 1.746673 [1.712881, 1.880628]. |
| other medians 0.75-1.22x | Supported with rounding caveat | 0.7451-1.2157; the lower bound is 0.745, not 0.750 (F1b). |
| run range 0.67-1.62 | Supported | 0.6670-1.6154. |
| "largest ... gain" | Supported | Section 5. |
| "most run-stable" | **Not supported within-run; supported across v3/v4** | F1a. |
| gate_up/down >1 in v4, 0.90x/1.04x in v3, non-lm_head run-sensitive | Supported | v3 0.9017/1.0400; v4 1.1667/1.2157. |
| qkv/o_proj/gate slower 0.75-0.93x | Supported (call-level) | 0.9259/0.7959/0.7451; see F3 for interpretation. |
| "v1/v2 (block_n=8, single-run) and v3 (block_n=16, 3 reps) superseded; only v4 cited" | Supported | `f031504` script uses defaults (block_n=8) and one `bench` pair; `64984a6` uses 16/3 reps. |

No number in §2.1 is wrong. The only fix is the one superlative (plus the 0.745-vs-0.75
rounding, which also appears at `:87`); the claim boundary's substance is accurate as written.

---

## 7. Findings by severity

No HIGH. No MEDIUM.

### F1 - LOW - "most run-stable" (F1a) and the 0.75 lower bound (F1b) are imprecise
* **F1a - Evidence**: E30 `:52` "largest and most run-stable"; v4 artifact lines 30-33 vs
  124-125 (lm_head spread 1.0979 vs qkv 1.0006); E30 `:87` "0.75-1.22x" vs 0.745098 (`v4:184`).
* **F1b - Evidence**: the E30 range lower bound is 0.7451, which rounds to 0.75 but is not
  >= 0.75; the checkable statement should read 0.74x or 0.745x.
* **Impact**: a reader recomputing the ranges can show the superlative false within-run, and
  0.745 < 0.75. No numeric result changes; §3 and the stop decision are unaffected.
* **Fix (no re-run)**: "lm_head is the largest gain and the only one that reproduces across v3
  and v4 (1.75x both times, all reps > 1.70x)"; write "0.745-1.216x" or "0.74-1.22x".

### F2 - LOW - Repetition independence / timer grid / duplicate qkv reps not disclosed
* **Evidence**: `p7_int8_gemv.py:63-66` (3 in-process reps); v4 `:105-120` (qkv reps 0 and 1 are
  byte-identical; bf16 0.0512 ms and int8 0.055296 ms in all three); all times lie on a 32 ns
  grid. E30's column header says "range (3 runs)" (`:43`) and shows qkv `[0.93,0.93]` (`:48`).
* **Impact**: the range understates process/clock variability; the duplicate reps could be
  mistaken for a copy-paste error. The 32 ns grid is harmless (<= 0.13% on the smallest time).
* **Fix**: label "3 in-process repetitions (median of 100 each)", and add one sentence on the
  32 ns event resolution in §2.1 or the manifest.

### F3 - LOW - Small-shape speedups are launch-floor-bound, not bandwidth ratios
* **Evidence**: Section 3 table; `p7_int8_gemv.py:36` syncs every iteration, so the enqueue gap
  is timed. gate 52.1 us for a 1.1 us transfer; o_proj ~44 us of floor.
* **Impact**: 0.67-0.93x is a true call-level statement but not evidence about the kernel's
  memory efficiency. It *is* consistent with the eager model result (E30 §2.4 0.98x), so the
  package is coherent; the caveat is only about interpretation.
* **Fix**: one sentence in §2.1 ("call-level, launch-inclusive; small shapes are dispatch-bound;
  see graph-replay 1.45x for kernel-only"). Do not restate the small-shape ratios as a kernel
  quality comparison.

### F4 - LOW - The K-tail path is never exercised by the six benchmark shapes; no memcheck
* **Evidence**: K is 1024 or 2816, both multiples of BLOCK_K=256, so `koff < K`
  (`int8_gemv.py:33,36`) is always all-true in the artifact. N tail is exercised only by 168
  (8/16 valid).
* **Impact**: a K-tail regression would not be caught by re-running the benchmark. I tested
  K=1000 and K=300 out-of-band: exact (40/40, 17/17). `compute-sanitizer` is not installed, so
  there is no memcheck evidence.
* **Fix**: add one odd-K case (e.g. 168x1000) to the script for future runs; install
  compute-sanitizer in CI if OOB evidence is required.

### F5 - LOW - Gaussian weights make 0.008 a best-case quantization error
* **Evidence**: benchmark weights are `torch.randn` (`:56`); real `gdn340m` lm_head rel-L2 =
  **0.011914** vs the artifact's 0.008068 (+48%). down/gate/o_proj are 0.0077-0.0085.
* **Impact**: the 0.0083 output rel-L2 is correct for the reported experiment but should not be
  quoted as the model's weight error. Quality is separately measured on real weights (NLL v4),
  so no claim is false.
* **Fix**: if §2.1 is ever generalized, add "synthetic N(0,1) weights; real lm_head 0.0119".

### F6 - LOW - Artifact self-description / provenance gaps
* **Evidence**: v3's `schema` is `"p7_int8_gemv_v1"` (`v3:2`), not v3, so v1/v2/v3 are
  indistinguishable by schema; v4 carries no `block_n`, `block_k`, warmup/iters, seed, GPU,
  torch/triton, or `exit_code`; the kernel SHA (`a075e643...`) is absent from
  `e30_provenance.json` (scripts only, `:9-17`) and the manifest. E30 §4 already acknowledges the
  per-artifact metadata gap, and the sidecar covers env/git/ckpt/script hashes.
* **Impact**: E30's "block_n=16, 3 reps" is verifiable only from the script, not the data; the
  kernel itself is not hash-pinned.
* **Fix**: add `block_n/block_k/seed/warmup/iters` and `kernel_sha256` to the JSON/sidecar;
  relabel v3's schema if it is ever re-cited.

### F7 - LOW - `all_finite` is a NaN-only check; wrapper has no shape/contiguity assert
* **Evidence**: `p7_int8_gemv.py:78` tests `rel_l2 == rel_l2` (false only for NaN; `inf == inf`
  is true, so an infinite output would still pass); `int8_gemv.py:52-64` trusts W's shape/stride.
* **Impact**: the `all_finite: true` flag is weaker than its name; a misuse of `int8_gemv`
  (wrong K, non-contiguous W, batch > 1 flattened by `reshape(-1)`) silently computes garbage.
* **Fix**: rename to `rel_l2_not_nan` (or check `torch.isfinite(out).all()`), and assert
  `w.shape[1] == x2.numel()` and `w.is_contiguous()` in the wrapper.

### F8 - LOW - Deployed wrapper keeps the BF16 weight, so "halves weight bytes" is kernel-only
* **Evidence**: `p7_int8_model.py:44` stores `self.linear` (the original BF16 module) and only
  uses INT8 when `x.shape[-2] == 1` (`:60-64`); the fallback needs it. Kernel docstring
  `int8_gemv.py:5` says "Halves weight bytes versus BF16" (true for the streamed GEMV).
* **Impact**: resident model memory is ~1.5x, not 0.5x; E30 makes no memory claim, so this is
  scope hygiene for any future memory statement.
* **Fix**: if memory is ever claimed, drop `self.linear.weight` (or store a CPU copy) and say
  "streamed bytes halved".

---

## 8. Recommendations

1. (F1, editorial, no re-run) Reword E30 `:52` to "largest gain; the only one that reproduces
   at ~1.75x in v3 and v4 (all reps > 1.70x)"; change `:87` lower bound to 0.74x or 0.745x.
2. (F2/F3, one paragraph, no re-run) In §2.1 state: three in-process repetitions, median of 100
   per rep, 32 ns event resolution, call-level timing that includes launch; small shapes are
   dispatch-bound.
3. (F4/F6, next run only) Add an odd-K case and embed `block_n/block_k/seed/iters/kernel_sha256`
   in the artifact. If the kernel is ever optimized, add `num_warps`/`BLOCK_N` autotune and a
   CUDA-graph kernel-only timing.
4. (F7/F8, code hygiene) Add wrapper asserts/rename `all_finite`; do not claim model memory
   savings while `Int8Linear` retains the BF16 weight.

---

## 9. Limitations

* No `compute-sanitizer`/memcheck (not installed); OOB confidence comes from masked-tail
  functional tests and exact oracle agreement, not from a memory checker.
* I did not run the full benchmark (as instructed); timing conclusions use the v4 data plus
  bandwidth arithmetic. A concurrent process could not be ruled out for the original 16:29 run,
  but the NLL run's filename timestamp (16:29:10) equals the GEMV completion second and its file
  was written at 16:30:47, so any overlap is < 1 s and could only touch the last case (gate),
  not lm_head; the v3/v4 numerics are identical.
* Real-weight quantization was checked on `gdn340m` only (the checkpoint under test), not
  Kestrel or 1.3B.
* The bf16 reference inside the script is itself a BF16 GEMM; my FP32 oracle closes that gap,
  but the artifact's `out_rel_l2` is a distance-to-BF16-baseline, not distance-to-exact.

---

## 10. Statement

Read-only audit. No source, result, manifest, or doc was modified; the only file written is this
report. `py_compile` exited 0, and the v4 artifact hash still matches the manifest
(`458e211d...`, 5123 B).

**Verdict: PASS.** The INT8 weight-only GEMV kernel is numerically correct (per-output-channel
symmetric INT8, scale = max|row|/127, zero-point 0, fused dequant, FP32 accumulation, correct
N/K masks), and the microbenchmark is a fair, call-level comparison (same harness both arms,
pre-quantized weights, JIT outside timing, 3 repetitions with medians and ranges). The v4 numbers
reproduce exactly and support E30 §2.1 row-for-row, including lm_head 1.75x [1.71,1.88] and the
0.67-1.62x run range. The eight LOW findings are wording, disclosure, coverage, and robustness
items; none changes a number or the Direction C stop decision.

---

## Post-remediation recheck (requested HEAD 945d487; audited snapshot 232158d)

**Scope note.** The repository moved during this recheck: the requested `945d487` is an
ancestor, and the tree as read is `232158d` (concurrent provenance/manifest commits). The two
GEMV files are byte-identical between `945d487` and `232158d` (`git diff --quiet 945d487..HEAD --
src/kernels/int8_gemv.py scripts/p7_int8_gemv.py` is clean), and E30 §2.1/§3 text is unchanged;
only §1.1/§4 and provenance/manifest files moved. All line numbers below are for the audited
snapshot; at later commits (`912f1f0`/`84731e3`) the GEMV code, E30 §2.1/§3, and the manifest
entries are unchanged, while the status-sidecar GEMV entries shift from `:214-220`/`:241-251`
(v3/v4) to `:204-210`/`:231-239`. `git_head_at_generation` in provenance remains `5342990`, so the v4
kernel used is `a075e643...` (`git show 5342990:...int8_gemv.py`); the current kernel after the
asserts is `d849d156...`.

### 1. Status of the six LOW findings

| ID | Finding | Status | Evidence |
|---|---|---|---|
| F1a | "most run-stable" unsupported within-run | **CLOSED** | E30 `:56` now says "largest gain and the only shape that reproduces at ~1.75x across v3 and v4 (all reps >1.70x)" - the cross-version reading the data supports, no within-run superlative. |
| F1b | lower bound 0.745 rounded to 0.75 | **CLOSED** | E30 `:56` "0.745-1.216x" and "0.667-1.615x"; E30 `:94` repeats "0.745-1.216x (0.667-1.615)". |
| F2 | in-process reps / timer quantization / duplicate qkv reps undisclosed | **CLOSED in prose** | E30 `:58`: "3 in-process repetitions, each the median of 20 warmups + 100 event-timed iterations, 32 ns CUDA-event resolution; call-level timing includes launch ... qkv reps 0/1 are byte-identical due to timer quantization." Script docstring `:6-9` repeats the in-process/call-level/synthetic parts. Residual label only: E30 `:47` still says "range (3 runs)"; see R1. |
| F3 | small shapes are launch-floor-bound, not bandwidth ratios | **CLOSED** | E30 `:58`: "Small shapes (qkv/o_proj/gate) are launch-floor-bound (~45-50 us fixed call overhead), not bandwidth ratios." I independently measured ~50 us floor for gate (52.1 us total for a ~1.1 us transfer) and ~44 us for o_proj. |
| F4 | K-tail not exercised by the six shapes | **EXPLICITLY DEFERRED (disclosed)** | E30 `:58`: "The six shapes all have K a multiple of 256, so the K-tail is not exercised by this artifact (out-of-band tests pass)." No odd-K case was added (shapes unchanged at script `:57-59`); my out-of-band K=1000/K=300 tests still pass. |
| F5 | synthetic N(0,1) understates real lm_head error | **CLOSED** | E30 `:58`: "real-checkpoint lm_head rel-L2 is ~0.0119 (+48% vs ~0.0081 synthetic)"; script docstring `:9` and `weight_distribution` metadata `:70` disclose the synthetic distribution. |
| F6 | artifact self-description / kernel hash | **CLOSED for scripts/schema; kernel SHA explicitly deferred** | Script v5 metadata `:64-74` (`dtype` :67, `block_n/block_k` :68, `warmup/iters/reps` :69, `kernel_sha256` :72, `run_id` :66); provenance `:70` now pins the actual v4 generation script `88ab0eff...` (with the `scripts_at_generation_note` at `:76`), replacing the earlier 5342990-snapshot value; status sidecar v4 entry `:241-251` at `232158d` (`:231-239` at `912f1f0`) records `current`, `quality_ok: true`, `exit_code: 0`; manifest v4 entry `:147-150` is `current`, v3 `:119-122` is `superseded_by_v4`. The v4 *kernel* hash is not in provenance; v5 records it at runtime (`:72`) - see R3. |
| F7 | `all_finite` NaN-only; no wrapper asserts | **CLOSED** | Kernel asserts at `int8_gemv.py:55-68` reject 3-D/batch>1/wrong-K/wrong-scale/non-contiguous inputs (tested; all raise `ValueError`, valid 1-D/2-D/model-style calls still pass). Script `:100` adds `no_nan_outputs`, `:101-105` adds the `quality_ok` gate (`top1_agree and rel_l2 < 0.02 and not NaN`) and writes/returns `exit_code`; E30 `:58` still labels the legacy `all_finite` as NaN-only. |
| F8 | `Int8Linear` retains the BF16 weight | **CLOSED via disclosure / code deferred** | E30 `:58`: "`Int8Linear` retains the BF16 weight, so no model-memory saving is claimed." Code still keeps the fallback weight (`p7_int8_model.py:44`); no memory claim remains. |

### 2. Verification performed (read-only; no full benchmark run)

* `python -m py_compile` on `src/kernels/int8_gemv.py` and `scripts/p7_int8_gemv.py`: exit 0.
* Reproduced the v4 seed-20261208 numerics through the **new** wrapper: all six
  `weight_quant_rel_l2`/`out_rel_l2` values match the artifact to <1e-9 (lm_head
  0.0080681/0.0082634; down 0.0087407/0.0091316; gate 0.0081204/0.0082665). The asserts do not
  change any number.
* Contract tests on the new wrapper: valid 1-D -> `[N]`, `[1,K]` -> `[1,N]`, `[1,1,K]` after the
  `Int8Linear` reshape -> `[1,N]`; 3-D, batch-2, K=999, scale length 39, and a strided W slice
  all raise `ValueError`. Zero rows and 3e38 magnitudes still produce finite int8 weights.
* Manifest/status integrity at `232158d`: **24/24** manifest entries and **22/22** sidecar
  entries match file SHA256 and byte counts. The v4 artifact is unchanged
  (`458e211d...`, 5123 B); v3 is unchanged (`a50ab93a...`, 5135 B). (During the concurrent
  commits I observed transient 1-entry mismatches as the sidecar/provenance/manifest were being
  refreshed; the tree converged at `232158d`, where the sidecar's provenance entry was
  `current_at_generation` (`:207`/`:211`). Later commits (`84731e3`) moved that entry to
  `:306-313` and relabelled it `metadata_snapshot`, with a `scope_note` at `:316` stating that
  the authoritative provenance hash is in `e30_run_manifest.json`; the resulting 1/22 naive
  re-hash is therefore explicitly out of scope, not an error. The GEMV entries and the 24/24
  manifest still verify.)
* Confirmed the GEMV evidence itself was not regenerated: the v4 JSON hash is still the one in
  the manifest, and its schema remains `p7_int8_gemv_v4` (the v5 schema exists only in the
  script, as "future schema"; no v5 artifact was produced).

### 3. E30 §2.1 recheck

All six table rows still match the v4 artifact (lm_head 1.75x [1.71,1.88]; gate_up 1.17x
[1.14,1.18]; down 1.22x [1.20,1.62]; qkv 0.93x; o_proj 0.80x; gate 0.75x), and each new prose
claim in `:58` was independently confirmed: 3 in-process reps, 20 warmups + 100 event iterations,
32 ns grid, launch-inclusive call-level timing, ~45-50 us small-shape floor, real lm_head rel-L2
0.0119 vs 0.0081 synthetic, K-tail not exercised, `all_finite` NaN-only, BF16 weight retained.
`§3` (`:94`) now carries the corrected 0.745-1.216x / 0.667-1.615x bounds. E30 §2.1 is
**supported**; the only remaining divergence is the legacy table label R1.

### 4. Remaining items (non-blocking)

* **R1 - LOW (editorial)**: `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md:47` still has the
  column header "range (3 runs)" while `:58` correctly says "3 in-process repetitions". Change
  to "range (3 in-process reps)" or "range (3 reps)" so the table does not imply three process
  runs. No numeric effect.
* **R2 - LOW (new v5 code, default path unaffected)**: `p7_int8_gemv.py:50-52` exposes
  `--warmup/--iters/--reps` without validation. `--reps 1` raises `IndexError` at `:94`
  (`speeds[1]` on a one-element list); `--iters 0` raises `IndexError` at `:44`
  (`ts[len(ts)//2]` on an empty list); `--reps 2` labels the upper value as "median" at `:94`.
  Default `3/100/20` is fine. Suggest `if args.reps < 2 or args.iters < 1: raise SystemExit(...)`
  and a true median for even counts.
* **R3 - deferred**: the v4 artifact's kernel SHA (`a075e643...`) is not in
  `e30_provenance.json` (the file lists scripts only; no `int8_gemv.py` entry). Future runs
  record it at `p7_int8_gemv.py:72`; for v4 it is recoverable from
  `git_head_at_generation=5342990` (kernel blob `a075e643...`). Acceptable as an explicit
  deferral, worth adding to the sidecar if v4 is ever re-cited.
* **O1 - out of scope observation**: `scripts/p7_int8_gemv.py` still starts with a UTF-8 BOM
  (`ef bb bf`), as does the E30 markdown; the "BOM hygiene" commit touched
  model/nll/analysis scripts but not this one. Python accepts it and the provenance hash matches
  the BOM'd worktree bytes, so nothing is broken; it is only inconsistent with the hygiene
  commit's stated scope.

### 5. Disposition

F1a/F1b, F3, F5, F7 and F8 are closed; F4 is explicitly deferred/disclosed; F6 is closed for
the script/schema/sidecar with the kernel SHA deferred to v5. The GEMV kernel, the v4
artifact, and every number in E30 §2.1/§3 are unchanged and still reproduce. R1 and R2 are
non-blocking editorial/robustness items; R3 is an accepted deferral. No further re-run is
required for this remediation.

**Final: PASS for the remediation** - all six LOW findings are closed or explicitly deferred; R1/R2 are non-blocking polish/robustness items and R3 is deferred to the v5 kernel hash; no audited number, claim, or code path changed.
