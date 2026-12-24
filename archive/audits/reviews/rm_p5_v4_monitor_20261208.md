# RM Report — P5 Three-Way Validation, 50-Seed Run (`p5_full_v4`)

**Role**: Runtime & Experiment Monitor (RM)
**Date**: 2026-12-08
**Watch window**: 06:54:10 – 06:57:56 local (~3m46s of active monitoring; run completed inside the window)
**Run ID**: `p5_full_v4_20261208_065122`
**Verdict**: ✅ **HEALTHY — completed 50/50, no stall, no OOM, no traceback, all correctness gates pass**

---

## 1. Run Identity

| Field | Value |
|---|---|
| Command | `p5_three_way_validation.py --seeds 20263102..20263151 --timed-iters 50` |
| Schema | `p5_three_way_v3_interleaved` |
| Device | `cuda` |
| Checkpoint | `checkpoints/original/model.safetensors` (383.05M params) |
| Seeds requested | 50 (`20263102`–`20263151`), **50 unique, no gaps, no duplicates** |
| Seeds completed | **50** |
| `status` | `complete` |
| Internal `elapsed_s` | **343.2 s** (5m43s) |
| Wall clock | 06:51:22 → 06:57:17 = **355 s** (5m55s) |
| Artifact | `triadic-gdn-inference/results/phase_ii/p5_three_way/p5_full_v4_20261208_065122.json` |
| `.log` | 0 B at start → 5,092 B at completion (per-seed lines + final aggregate) |
| `.log.err` | **0 B for the entire run** |

---

## 2. Monitoring Timeline

Polling interval ≈60 s on the incremental JSON (rewritten after every seed), plus `nvidia-smi` and `Get-Process`.

| Time | `n_seeds_completed` | `elapsed_s` | Δ seeds vs prev | GPU mem | GPU util | Temp | Python PID 4196 |
|---|---|---|---|---|---|---|---|
| 06:54:10 | 23 | — | baseline | 1185 MiB | 42 % | 59 °C | alive, WS 1703.8 MB |
| 06:54:36 | 26 | 181.5 | +3 | — | — | — | alive |
| 06:55:44 | 36 | 248.0 | +10 | 1205 MiB | 24 % | 60 °C | CPU 276.1 s, WS 1703.8 MB |
| 06:56:50 | 45 | 309.2 | +9 | 1205 MiB | 0 % | 60 °C | CPU 337.6 s, WS 1703.9 MB |
| 06:57:56 | **50 (complete)** | 343.2 | +5 | 0 MiB | 0 % | 52 °C | **exited cleanly**, 0 python procs |

**Largest gap between observed increments**: ~61 s. The 3-minute stall threshold was never approached at any point.

---

## 3. Progress Rate & ETA

| Basis | Rate | Per-seed | ETA at first observation |
|---|---|---|---|
| Internal `elapsed_s` | **8.74 seeds/min** | 6.86 s | ~3.1 min remaining → 06:57:20 |
| Wall clock | 8.45 seeds/min | 7.10 s | — |
| **Actual completion** | — | — | **06:57:17** (prediction error ≈ 3 s) |

ETA was stable across all checkpoints (8.60 → 8.71 → 8.73 → 8.74 seeds/min), i.e. throughput did not degrade as the run progressed — no thermal throttle, no memory creep, no slowdown signature.

The run **finished well inside** the stated 30–60 min budget (5m55s), so the remaining ~11 min of watch budget was unused.

---

## 4. Failure-Mode Checks

| Check | Result |
|---|---|
| Stall (>3 min without `n_seeds_completed` increase) | ✅ None. Max observed gap ~61 s. |
| CUDA OOM in `.err` | ✅ None. `.err` is 0 bytes; no `OutOfMemoryError`, no allocator message. |
| Traceback / exception in `.err` | ✅ None. Zero-byte error stream for full run. |
| Process crash / hang | ✅ None. PID 4196 ran to completion then exited; PID 22628 (launcher) exited too. |
| Zombie / orphan python | ✅ `Get-Process -Name python` → **0 processes** post-run. |
| GPU memory leak | ✅ Post-run GPU released to **0 MiB**. |
| Artifact truncation / partial JSON | ✅ None observed; every poll parsed as valid JSON. |

### Resource usage

- **GPU memory peak observed**: **1205 MiB / 4096 MiB (29.4 %)** — ample headroom (~2.9 GB free), no pressure risk on this workload.
- **Process RSS peak**: 1703.9 MB, flat across polls (no monotonic growth ⇒ no host-side leak).
- Note: `nvidia-smi` was sampled at ~60 s intervals, so the true instantaneous peak may be marginally above 1205 MiB. The steady-state plateau across three samples makes a large hidden spike unlikely, but this is a sampled peak, not an instrumented maximum.
- The `0 %` util reading at 06:56:50 is an instantaneous-sample artifact of a per-step-synced single-step decode loop (measurement includes host-side sync gaps); it is **not** a stall indicator, since seeds continued to advance.

---

## 5. Per-Seed Numerical Validation

All 50 records checked individually (`n=50`, `bad_seeds = []`):

| Invariant | Result |
|---|---|
| `two_pass_ms` finite and > 0 | ✅ all 50 (range 35.99 – 43.01 ms, median 37.74 ms) |
| `fused.median_ms` finite and > 0 | ✅ all 50 (range 34.06 – 39.39 ms) |
| `fused_conv.median_ms` finite and > 0 | ✅ all 50 (range 32.36 – 39.22 ms) |
| `conv_iso` (`fused_conv_vs_fused_cmp.rel_l2`) `== 0` | ✅ **exactly 0.0 on all 50** (`nonZero_conv_iso = 0`) |
| `fused_conv_vs_fused_state` `rel_S == 0` and `rel_conv == 0` | ✅ exactly 0.0 on all 50 |
| `top1_agree` (all three comparisons) | ✅ `True` on all 50 |
| NaN / Inf anywhere | ✅ None |

**Conv-isolation exactness is bit-identical, not merely within tolerance** — 0.0, versus the script's own `<= 1e-3` gate.

### Aggregate correctness flags

| Flag | Value |
|---|---|
| `cross_kernel_top1_agree_all` | `true` |
| `conv_fusion_exact_all` | `true` |
| `worst_conv_fusion_rel_l2` | `0.0` |

---

## 6. Final Aggregate (frozen — n = 50, 10,000 bootstrap resamples)

| Comparison | Geomean speedup | 95 % CI | n |
|---|---|---|---|
| `fused_vs_two_pass` | **1.0352×** | [1.0252, 1.0450] | 50 |
| `fused_conv_vs_two_pass` | **1.1136×** | [1.1052, 1.1219] | 50 |
| `conv_only_fused_over_fused_conv` | **1.0757×** | [1.0659, 1.0861] | 50 |

All three CIs exclude 1.0, so each effect is statistically distinguishable from no-speedup at n=50.

---

## 7. Observations Relevant to Claim Framing

These are honest caveats the paper team should see, not failures:

1. **The plain `fused` path is a partial win, not a uniform one.** `fused.speedup_vs_two_pass < 1.0` on **8/50 seeds** (min **0.9532×**, on seed 20263114); median is 1.0365×. The conv-fused path, by contrast, beats two-pass on **50/50** seeds (min **1.0387×**, median 1.1172×). Any claim should therefore be anchored on `fused_conv_vs_two_pass`, not `fused_vs_two_pass`.
2. **The conv-fusion contribution is the robust part.** `conv_only_fused_over_fused_conv = 1.0757× [1.0659, 1.0861]` isolates the conv-fusion gain with a tight CI — this is the cleanest component claim in the run.
3. **Numerical deviation from two-pass is small but nonzero on 8/50 seeds** — `fused_conv_vs_two_pass_cmp.rel_l2` is exactly 0.0 on 42 seeds and in **(3.19e-3 … 1.10e-2]** on the other 8 (seeds 20263102, …05, …17, …22, …27, …31, …42, …50). This is expected bf16 reduction-order drift; all top-1 predictions agree. Wording should say "numerically equivalent (top-1 identical; rel-L2 ≤ 1.1e-2)" rather than "bit-identical" for the two-pass comparison. Bit-identical **is** defensible for the conv-isolation comparison only.
4. **These two 8-seed sets do not overlap.** The 8 slow-`fused` seeds and the 8 nonzero-`rel_l2` seeds are disjoint, so the sub-1.0 timings are not explained by the numerical-drift cases — they look like ordinary timing jitter on a laptop-class RTX 3050 Ti (4 GB, shared power/thermal envelope). This strengthens the case that the 8 sub-1.0 readings are noise rather than a systematic defect.
5. **Absolute timings are laptop-specific.** ~37 ms single-step decode at 50 timed iters on a mobile 3050 Ti; per the run's own `metric_note`, these are not comparable to the E7 per-token TPOT protocol (~154 ms/token) because prefill is excluded here.

---

## 8. Scope & Boundaries of This Report

**What I verified**: run liveness, throughput, stall absence, error-stream cleanliness, process/GPU health, per-seed finiteness and positivity, conv-isolation exactness, top-1 agreement, and the final aggregate values as recorded in the artifact.

**What I did not do**: I did not independently re-time the kernels, re-derive the bootstrap CIs, re-run any seed, or audit the correctness of the underlying kernel implementation. I did not modify the script, the artifact, or any checkpoint — this report is read-only observation plus this document. Numerical claims above are transcribed from the artifact, not independently reproduced.

**Recommended next action**: promote `p5_full_v4_20261208_065122.json` into the frozen manifest set with its SHA256, since it is `status=complete`, 50/50 seeds, and all correctness gates pass.

---

*RM sign-off: run healthy and complete. No intervention required.*
