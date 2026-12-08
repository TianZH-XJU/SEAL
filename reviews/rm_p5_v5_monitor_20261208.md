# RM Report — P5 Three-Way Validation, 50-Seed Run (`p5_full_v5`, rotated)

**Role**: Runtime & Experiment Monitor (RM)
**Date**: 2026-12-08
**Watch window**: 07:07:53 – 07:15:15 local (~7m22s; run completed inside the window)
**Run ID**: `p5_full_v5_20261208_070742`
**Verdict**: ✅ **PASS** — completed 50/50, exit 0, no stall, no OOM, no traceback, every per-seed gate and both aggregate correctness flags pass. One LOW-severity provenance note on `metadata.arm_order` (see §5).

---

## 1. Run Identity

| Field | Value |
|---|---|
| Command | `p5_three_way_validation.py --seeds 20263202..20263251 --timed-iters 50` |
| Schema | `p5_three_way_v5_rotated` (v4 was `p5_three_way_v3_interleaved`) |
| Device | `cuda` |
| Checkpoint | `checkpoints/original/model.safetensors` (383.05M params) |
| `ckpt_sha256` | `295ecd6605855b3bed9a6be6291064003b6a74bf97c8fca1b64bdc1cb9bdf9d5` |
| Seeds requested | 50 (`20263202`–`20263251`), **50 unique, no gaps, no duplicates** |
| Seeds completed | **50** |
| `status` / `exit_code` | `complete` / **0** |
| Internal `elapsed_s` | **414.3 s** (6m54s) |
| Wall clock | 07:07:42 (process start) → 07:14:50 (final artifact write) = **~428 s** (7m08s) |
| Artifact | `triadic-gdn-inference/results/phase_ii/p5_three_way/p5_full_v5_20261208_070742.json` (48,436 B) |
| `.log` | 5,095 B at completion (50 per-seed lines + final aggregate) |
| `.log.err` | **0 B for the entire run** |

The recorded `ckpt_sha256` was independently recomputed on disk with `Get-FileHash` after the run and matches (`295ECD66…BDF9D5`), and matches the historical E4/P2/P3/P4 value recorded elsewhere in `reviews/` and `results/correctness/conversion_error.json`.

---

## 2. Monitoring Timeline

Polling was on the incremental JSON (rewritten after every seed) plus `nvidia-smi` and `Get-Process`.

| Time | `n_seeds_completed` | `elapsed_s` | Δ vs prev | GPU mem / util | PID 9776 |
|---|---|---|---|---|---|
| 07:07:53 | — (no JSON yet) | — | baseline | 0 MiB / 0 % | alive (pid 7148 launcher, 9776 worker) |
| 07:09:04 | — | — | — | 1185 MiB / 27 % | alive, importing/building |
| 07:09:51 | — | — | — | 1185 MiB / 35 % | alive, CPU growing |
| 07:11:19 | **24** | 205.7 | +24 (first read) | 1185 MiB / 35 % | alive |
| 07:12:12 | **30** | 254.2 | +6 | 1185 MiB / 33 % | alive |
| 07:13:33 | **40** | 332.9 | +10 | 1185 MiB / 36 % | alive, CPU 358.3 s |
| 07:14:37 | **48** | 396.4 | +8 | — (not sampled) | alive, CPU 419.0 s |
| 07:15:15 | **50 (complete)** | 414.3 | +2 | **0 MiB / 0 %** | **exited cleanly**, no python procs |

**Stall check**: largest interval between my polls without an observed increment was **81 s** (07:12:12 → 07:13:33, during which 10 seeds actually completed). The 2-minute stall threshold was never approached, and no 2-minute interval passed without seed progress at the observed rate.

**Important caveat for future monitors**: `p5_full_v5.log` stayed **0 bytes until the process exited**, then flushed all 5,095 bytes at once. This is stdout redirection buffering in the PowerShell launch wrapper, **not** a hang. The incremental JSON is the reliable live signal; an empty `.log` mid-run should not be read as a stall.

---

## 3. Throughput & ETA

| Basis | Rate | Per-seed |
|---|---|---|
| Internal `elapsed_s`, steady state (24→48 seeds) | ~7.5–7.9 seeds/min | **7.6–8.1 s** |
| End-to-end (50 seeds / 414.3 s, incl. build/JIT) | 7.24 seeds/min | 8.29 s |
| v4 comparison (343.2 s / 50) | 8.74 seeds/min | 6.86 s |

v5 is ~17 % slower per seed than v4 (8.3 s vs 6.9 s end-to-end). The cause is visible in `write_summary` (`scripts/p5_three_way_validation.py:206`): it re-reads and SHA256-hashes the **1.43 GB** checkpoint on **every** per-seed incremental write. That is ~1–2 s of extra I/O per seed and fully accounts for the delta. This is overhead, not a health problem, but it makes the incremental artifact more expensive than it needs to be.

Throughput did not degrade across the run (Δ seeds per equal poll interval stayed ~6–10), so there is no thermal-throttle or memory-creep signature.

---

## 4. Failure-Mode Checks

| Check | Result |
|---|---|
| Stall (>2 min without `n_seeds_completed` increase) | ✅ None. Max observed no-change window 81 s. |
| CUDA OOM in `.err` | ✅ None. `.err` is 0 bytes for the whole run. |
| Traceback / exception in `.err` | ✅ None. Zero-byte error stream. |
| Process crash / hang | ✅ None. PID 9776 ran to completion and exited; launcher PID 7148 exited. |
| Zombie / orphan python | ✅ `Get-Process python` → 0 processes post-run. |
| GPU memory leak | ✅ Released to **0 MiB / 0 %** after exit. |
| Artifact validity | ✅ Every poll parsed as valid JSON; final file complete (`status=complete`, 50 results). |
| Artifact overwrite | ✅ New run ID; no frozen artifact touched. |

**Resource usage**

- **GPU memory peak observed: 1185 MiB / 4095 MiB (28.9 %)**, flat across all samples — ~2.9 GB headroom, no pressure risk.
- **Process RSS**: ~1.80 GB, steady (1,803,788,288 B → 1,803,784,192 B across a 15 s window; no growth).
- **CPU**: ~0.9 core average (155.7 s → 169.6 s over 15 s), consistent with a single-step, per-step-synced CUDA loop.
- Caveat: `nvidia-smi` was sampled at 20–80 s intervals, so 1185 MiB is a sampled peak, not an instrumented maximum. The flat plateau across five samples makes a large hidden spike unlikely.
- The 0 % GPU-util reading at 07:07:53 is the pre-CUDA import phase; the later 27–36 % readings are normal for this per-step-synced loop and are **not** a utilization metric of kernel occupancy.

---

## 5. Per-Seed Numerical Validation (`n = 50`, `bad_seeds = []`)

| Invariant | Result |
|---|---|
| `two_pass_ms` finite and > 0 | ✅ all 50 (34.55 – 52.71 ms, median 37.24 ms) |
| `fused.median_ms` finite and > 0 | ✅ all 50 (33.86 – 45.51 ms, median 35.71 ms) |
| `fused_conv.median_ms` finite and > 0 | ✅ all 50 (31.96 – 44.62 ms, median 33.52 ms) |
| `fused_conv_vs_fused_cmp.rel_l2 == 0` | ✅ **exactly 0.0 on all 50** |
| `fused_conv_vs_fused_state` `rel_S == 0`, `rel_conv == 0` | ✅ exactly 0.0 on all 50 |
| `fused_vs_two_pass_state` **present** | ✅ all 50; max `rel_S` = 3.61e-3, all `rel_conv` finite |
| `top1_agree` (all three comparisons) | ✅ `True` on all 50 |
| NaN / Inf anywhere | ✅ None |
| Seeds list exact | ✅ `20263202..20263251`, results in identical order |

The conv-fusion isolation is **bit-identical** (0.0), not merely inside the script's `<= 1e-3` gate.

**Arm-order rotation (the v5 change)**

- `metadata.arm_order` = `"latin-square rotation per round, seed-shifted"` ✅ present.
- Code-level confirmation: `_round_order()` (`scripts/p5_three_way_validation.py:260-264`) computes `shift = (round_idx + seed) % len(ARMS)` and returns a rotated arm list; it is applied to the 3 warmup rounds (`:307-308`) and all 50 timed rounds (`:317-318`).
- **LOW-severity gap**: rotation is *declared* in metadata and *implemented* in code, but the actual per-round arm order is **not persisted in the artifact**, so a third party cannot verify from data alone that e.g. the `fused` arm did not occupy position 1 disproportionately. The deterministic shift makes rotation true, but the evidence is source-level, not artifact-level.
- Recommendation: add a per-seed `arm_order_first_round` (or full 50×3 order) field if this artifact is to support a methods claim about position balancing.

---

## 6. Final Aggregates (n = 50, 10,000 bootstrap resamples)

| Comparison | Geomean speedup | 95 % CI | n |
|---|---|---|---|
| `fused_vs_two_pass` | **1.0442×** | [1.0335, 1.0553] | 50 |
| `fused_conv_vs_two_pass` | **1.1150×** | [1.1041, 1.1259] | 50 |
| `conv_only_fused_over_fused_conv` | **1.0678×** | [1.0578, 1.0776] | 50 |

Aggregate flags: `cross_kernel_top1_agree_all = true`, `conv_fusion_exact_all = true`, `worst_conv_fusion_rel_l2 = 0.0`.

All three CIs exclude 1.0.

### Cross-run consistency vs v4 (same machine, same ckpt, disjoint seeds)

| Comparison | v4 geomean [CI] | v5 geomean [CI] | Δ |
|---|---|---|---|
| `fused_vs_two_pass` | 1.0352 [1.0252, 1.0450] | 1.0442 [1.0335, 1.0553] | +0.90 pp |
| `fused_conv_vs_two_pass` | 1.1136 [1.1052, 1.1219] | 1.1150 [1.1041, 1.1259] | +0.14 pp |
| `conv_only` | 1.0757 [1.0659, 1.0861] | 1.0678 [1.0578, 1.0776] | −0.79 pp |

The rotated-order rerun reproduces v4 within ~1 pp on all three metrics; the `fused_conv` CIs overlap almost completely. This is the intended replication result and supports treating the v4/v5 spread as timing noise rather than run-to-run instability.

---

## 7. Metadata Block (as recorded)

| Field | Value |
|---|---|
| `run_id` | `p5_full_v5_20261208_070742` |
| `hostname` | `DESKTOP-MFC102C` |
| `pid` | 9776 |
| `ckpt_sha256` | `295ecd6605855b3bed9a6be6291064003b6a74bf97c8fca1b64bdc1cb9bdf9d5` |
| `gpu_name` | `NVIDIA GeForce RTX 3050 Ti Laptop GPU` |
| `gpu_total_memory_mib` | 4095 |
| `torch_version` | `2.14.1+cu130` |
| `triton_version` | `3.9.0` |
| `timed_iters` | 50 |
| `device` | `cuda` |
| `exit_code` | **0** |

Environment matches the repo's documented conda `exp` stack (`AGENTS.md`: torch 2.14.1+cu130, triton 3.9.0).

---

## 8. Observations Relevant to Claim Framing

These are honest caveats, not failures:

1. **The plain `fused` path remains a partial win.** `fused.speedup_vs_two_pass < 1.0` on **7/50 seeds** (min **0.9603×**, seed 20263202); median 1.0463×, max 1.1609×. `fused_conv` beats two-pass on **50/50** seeds (min **1.0181×**, median 1.1237×, max 1.1904×). The paper claim should stay anchored on `fused_conv_vs_two_pass`, not `fused_vs_two_pass`.
2. **Conv-only isolation is the robust component**: 1.0678× [1.0578, 1.0776], a within-seed ratio of fused vs fused_conv that is insensitive to two-pass denominator drift. It is <1 on only 2/50 seeds (min 0.9888×).
3. **Numerical deviation from two-pass is small and expected.** `fused_conv_vs_two_pass_cmp.rel_l2` is exactly 0.0 on 41/50 seeds and in [2.88e-3 … 1.21e-2] on 9 seeds (20263213, …14, …23, …24, …29, …38, …43, …45, …48); all top-1 agree. Use "numerically equivalent (top-1 identical; rel-L2 ≤ 1.21e-2)", not "bit-identical", for the two-pass comparison. Bit-identical **is** defensible only for the conv-isolation comparison (`fused_conv` vs `fused`, rel_l2 = 0.0).
4. **The sub-1.0 `fused` seeds and the nonzero-drift seeds are disjoint again** (as in v4), reinforcing that sub-1.0 timings are timing jitter on a 4 GB laptop GPU, not a correctness artifact.
5. **One slow-denominator outlier**: seed 20263210 has `two_pass_ms = 52.71` (vs median 37.24), inflating its ratios to 1.161×/1.181×. With 50 seeds and a geomean the effect is diluted, but the `fused` +0.90 pp shift vs v4 is plausibly partly denominator jitter. Do not quote a single-seed max as representative.
6. **Absolute timings are laptop-specific**; per the artifact's `metric_note`, this stream-elapsed single-step protocol is not interchangeable with E7's per-token TPOT (~154 ms/token, prefill amortized).

---

## 9. Scope & Boundaries

**Verified**: run liveness, throughput, stall absence, error-stream cleanliness, process/GPU health, checkpoint hash, per-seed finiteness/positivity, exact conv-isolation, presence of `fused_vs_two_pass_state`, top-1 agreement, final aggregates and metadata, and v4/v5 consistency.

**Not done**: I did not independently re-time kernels, re-derive the bootstrap CIs, re-run any seed, or audit the kernel implementation. I did not modify the script, artifact, checkpoint, or any frozen file — this report is read-only observation plus this document. Numerical values above are transcribed from the artifact, not independently reproduced.

**Recommended next actions**

1. Promote `p5_full_v5_20261208_070742.json` into the frozen manifest with its SHA256 — `status=complete`, 50/50, exit 0, all gates pass, and it independently reproduces v4 under rotated arm order.
2. (LOW) Persist per-seed/per-round arm order in the artifact so rotation is verifiable from data, not just code.
3. (LOW) Cache the checkpoint SHA256 once per process instead of re-hashing 1.43 GB on every incremental write; this should recover most of the ~17 % per-seed overhead versus v4.

---

*RM sign-off: run healthy and complete; 50/50 seeds, exit 0, all correctness gates pass, v4 reproduced within ~1 pp under rotated arm order. PASS.*
