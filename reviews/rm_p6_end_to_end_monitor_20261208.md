# RM Report — P6 End-to-End System Run, 50-Seed (`p6_full`)

**Role**: Runtime & Experiment Monitor (RM)
**Date**: 2026-12-08
**Watch window**: 07:27:16 – 07:32:30 local (~5m14s; run completed inside the window)
**Run ID**: `p6_full_20261208_072716`
**Verdict**: ⚠️ **CONDITIONAL PASS** — runtime is clean on every monitored axis: 50/50 seeds, exit 0, zero-byte `.err`, no stall, no OOM, all per-seed gates pass, and the 1.2× system gate is met at **4.77× [4.60, 4.93]**. Two documentary conditions must close before this artifact is cited (see §8): closed-loop token divergence on 4/50 seeds needs precise claim wording, and the plan-mandated per-step state-hash chain / logit sidecars are absent.

---

## 1. Run Identity

| Field | Value |
|---|---|
| Command | `p6_end_to_end_system.py --seeds 20263302..20263351 --n-tokens 16 --out …/p6_full_20261208_072716.json` |
| Schema | `p6_end_to_end_v1` |
| Device | `cuda` |
| Checkpoint | `checkpoints/original/model.safetensors` (1,532,214,360 B; **383.05 M params**) |
| `ckpt_sha256` | `295ecd6605855b3bed9a6be6291064003b6a74bf97c8fca1b64bdc1cb9bdf9d5` |
| Seeds requested | 50 (`20263302`–`20263351`) — **50 unique, exact, no gaps, no duplicates** |
| Seeds completed | **50** |
| `status` / `exit_code` | `complete` / **0** |
| Internal `elapsed_s` | **264.9 s** (4m25s) |
| Wall clock | 07:27:16 (process/log create) → 07:32:00 (final artifact write) ≈ **284 s** (4m44s) |
| Artifact | `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_full_20261208_072716.json` (166,690 B) |
| Artifact SHA256 | `1b5cafd8c1a2ad95eb93eca79bced0ae99672a69983c9702984c6b9d28087710` |
| `.log` | 5,796 B at completion (124 lines: 1 param line + 50 per-seed + final aggregate) |
| `.log.err` | **0 B for the entire run** |

`ckpt_sha256` was independently recomputed on disk with `Get-FileHash` after the run and matches, and matches the value used by E4/P2/P3/P4/P5. Runtime is 4m44s, inside the 3–8 min expectation.

---

## 2. Monitoring Timeline

Polling was on the incremental JSON (rewritten after every seed), plus `nvidia-smi` at 2 s resolution and `Get-Process`.

| Time | `n_seeds_completed` | `elapsed_s` | Δ seeds | GPU mem / util | PID 840 |
|---|---|---|---|---|---|
| 07:27:16 | — (no JSON) | — | — | 0 MiB / 0 % | start |
| 07:27:24 | — (no JSON) | — | — | — | alive, CPU 3.9 s (import/build) |
| 07:27:48 | 0 (no JSON yet) | — | — | 1147 MiB / 23 % | alive, CPU 69 s |
| 07:28:50 | **15** | 75.2 | +15 | 1147 MiB / 31 % | alive, CPU 118 s |
| 07:29:00 | 17 | — | +2 | — | alive |
| 07:29:52 | **27** | 137.1 | +10 | — | alive, CPU 181 s |
| 07:30:54 | **38** | 195.9 | +11 | 1147 MiB (peak observed) | alive, CPU 235 s |
| 07:31:59 | **50** | 262.3 | +12 | — | alive, finalizing (hashing ckpt) |
| 07:32:00 | **50, `complete`** | 264.9 | — | — | final write |
| 07:32:30 | 50, exit 0 | 264.9 | — | **0 MiB / 0 %** | **exited**, no python procs |

**Stall check**: largest observed interval without a seed increment was **62 s** (07:27:48 → 07:28:50, during which 15 seeds actually completed — the first JSON read simply had no file yet). The 2-minute threshold was never approached. Steady state 5.3 s/seed after build.

**Caveat for future monitors**: `p6_full.log` stayed **0 bytes until the process exited**, then flushed 5,796 B at once. The script prints with `flush=True`, but the launcher is `conda run -n exp python …`, which captures the child's stdout and releases it at exit. The incremental JSON is the only reliable live signal; an empty `.log` mid-run is **not** a stall. (The P5 report attributed the same symptom to the PowerShell wrapper; the actual mechanism here is `conda run`.)

---

## 3. Throughput

| Basis | Rate | Per-seed |
|---|---|---|
| Steady state (seed 15 @ 75.2 s → seed 50 @ 262.3 s) | 11.2 seeds/min | **5.35 s** |
| End-to-end (50 / 264.9 s, excl. build) | 11.3 seeds/min | 5.30 s |
| Wall incl. build (50 / 284 s) | 10.6 seeds/min | 5.68 s |

No throughput decay across the run (Δ seeds per equal poll interval stayed 10–12), so no thermal-throttle or memory-creep signature. Per-seed cost is higher than the P5 kernel loop (≈5.3 s vs ≈8.3 s/seed there, but P6 runs 4 arms × 16 decode steps, so the comparison is not like-for-like). As in P5, `write_summary` re-reads and SHA256-hashes the 1.53 GB checkpoint on **every** per-seed incremental write (`scripts/p6_end_to_end_system.py:292`, called at `:368`) — that is ~1–2 s/seed of pure I/O, i.e. roughly a quarter of the observed per-seed time.

---

## 4. Failure-Mode Checks

| Check | Result |
|---|---|
| Stall (>2 min without `n_seeds_completed` increase) | ✅ None. Max no-change window 62 s. |
| CUDA OOM in `.err` | ✅ None. `.err` 0 bytes for the whole run. |
| Traceback / exception in `.err` | ✅ None. Zero-byte error stream. |
| Process crash / hang | ✅ None. Worker 840 and `conda run` wrapper 24612 both exited. |
| Zombie / orphan python | ✅ `Get-Process python` → 0 post-run. |
| GPU memory release | ✅ 0 MiB / 0 % after exit. |
| Artifact validity at every poll | ✅ Parsed as valid JSON at 15/17/27/38/50 seeds; final file complete. |
| Artifact overwrite | ✅ New run ID; `p6_smoke_20261208_072625.json` untouched. Script refuses existing `--out`. |

**Resources**

- **GPU memory peak observed: 1147 MiB / 4096 MiB (28.0 %)** — flat plateau, ~2.9 GB headroom. Sampled at 2 s over the whole run (211 samples, 122 with an active CUDA context); idle reading outside the run is 0 MiB, so 1147 MiB is a genuine process footprint, not desktop compositor. Caveat: `nvidia-smi` reports per-process memory as `[N/A]` on this WDDM driver, so no per-PID attribution is possible.
- **GPU utilization peak: 97 %** — workload is genuinely on the GPU (bf16 weights ≈ 0.71 GiB + 4 static arenas is consistent with the 1.1 GiB peak).
- **Process RSS**: ~1.80 GB, flat (1,804,247,040 – 1,804,324,864 B across all samples). No growth.
- **CPU**: ~1.6 cores early (import/JIT), ~1.1 cores average over the run.

---

## 5. Per-Seed Numeric Validation (`n = 50`, 200 arm-records)

| Invariant | Result |
|---|---|
| All four arms present (`baseline_two_pass`, `fused_eager`, `fused_conv_eager`, `graph_fused_conv`) | ✅ 50/50 seeds, 0 missing |
| `decode_wall_ms_per_token` finite and > 0 | ✅ 200/200 (all four arms, all seeds) |
| `decode_gpu_ms_per_token`, `prefill_ms`, `total_loop_ms` finite and > 0 | ✅ 200/200 each |
| `token_agreement` present | ✅ 200/200 |
| `generated` length == `n_tokens` (16) | ✅ 200/200 |
| Token ids in `[0, vocab_size=32000)` | ✅ 3,200 ids, range [13, 30722], all `int` |
| Graph arm faster than baseline | ✅ 50/50; min **3.42×**, median **4.74×**, max **7.32×**; **0 seeds below 1.2×** |
| NaN / Inf anywhere | ✅ None |
| Seeds list exact | ✅ `20263302..20263351`, results in identical order |

**Absolute decode latency** (median across 50 seeds, wall / GPU-event / prefill):

| Arm | wall ms/token | gpu ms/token | prefill ms | wall range |
|---|---|---|---|---|
| `baseline_two_pass` | **39.06** | 39.01 | 51.24 | 36.15 – 51.46 |
| `fused_eager` | 38.92 | 38.88 | 51.43 | 34.22 – 51.28 |
| `fused_conv_eager` | 35.45 | 35.41 | 51.22 | 32.36 – 45.14 |
| `graph_fused_conv` | **8.14** | 8.08 | 50.12 | 7.00 – 11.23 |

Wall ≈ GPU-event for every arm (gap ≤ 0.06 ms), which is expected because the loop synchronizes per step: the event span absorbs CPU dispatch gaps, and the CUDA-graph arm minimizes them. Prefill is **not** graph-accelerated (~50–51 ms in all four arms), which is why the total-loop ratio sits below the decode ratio.

**Per-seed ratio spread vs baseline**

| Arm | min | p10 | median | p90 | max | seeds < 1.0 |
|---|---|---|---|---|---|---|
| `fused_eager` | 0.760 | 0.910 | 1.032 | 1.126 | 1.263 | 40 % |
| `fused_conv_eager` | 0.926 | 1.014 | 1.103 | 1.182 | 1.351 | 6 % |
| `graph_fused_conv` | 3.423 | 4.078 | 4.738 | 5.537 | 7.317 | 0 % |

`fused_eager` alone is a coin flip (40 % of seeds slower than baseline) — the win is carried by conv fusion, consistent with P5.

---

## 6. Final Aggregates (n = 50, 10,000 bootstrap resamples)

**`decode_tpot_ratio_vs_baseline`** (primary metric, TPOT = token-to-token wall, prefill excluded)

| Arm | Geomean | 95 % CI | n |
|---|---|---|---|
| `baseline_two_pass` | 1.0000 | [1.0000, 1.0000] | 50 |
| `fused_eager` | 1.0160 | [0.9898, 1.0421] | 50 |
| `fused_conv_eager` | 1.1020 | [1.0807, 1.1231] | 50 |
| **`graph_fused_conv`** | **4.7662** | **[4.6019, 4.9306]** | 50 |

**`total_loop_ratio_vs_baseline`** (prefill + 16 decode steps)

| Arm | Geomean | 95 % CI | n |
|---|---|---|---|
| `fused_eager` | 1.0174 | [0.9891, 1.0458] | 50 |
| `fused_conv_eager` | 1.0940 | [1.0681, 1.1214] | 50 |
| **`graph_fused_conv`** | **3.8350** | **[3.7111, 3.9686]** | 50 |

- `cross_arm_top1_agree` = **true**
- `system_gate_1_2x.arms_with_ci_lower_above_1_2` = `["graph_fused_conv"]` → **gate 1.2× SUPPORTED** (CI lower 4.60 ≫ 1.2)
- `system_gate_1_2x.arms_with_ci_upper_below_1_2` = `["baseline_two_pass", "fused_eager", "fused_conv_eager"]` → per PHASE_II_PLAN §12, `baseline_two_pass` and `fused_conv_eager` fall under rule 3 (`GATE_12X_NOT_SUPPORTED`, a valid publishable null result), while `fused_eager` is a §12 rule-4 `INCONCLUSIVE` case (next bullet)
- `fused_eager` decode CI includes 1.0 → under §12 rule 4 it is **INCONCLUSIVE**; no gain or loss may be claimed for that arm

---

## 7. Correctness Detail (the one non-trivial finding)

**Step-0 logits vs baseline**: top-1 agrees on **200/200** arm-records. `rel_l2` is exactly 0.0 on 36/50 seeds and nonzero on 14 seeds (20263303, 05, 08, 09, 11, 12, 16, 17, 20, 27, 32, 44, 45, 50), max **1.44e-2**; max absolute deviation 0.125 (≈ one bf16 ulp at that magnitude).

**Generated tokens**:

- `fused_eager`, `fused_conv_eager`, `graph_fused_conv` produce **byte-identical token streams on 50/50 seeds**. Conv fusion and CUDA-graph capture therefore add *zero* closed-loop divergence beyond the fused-vs-two-pass kernel difference. This is a strong internal-equivalence result.
- `baseline_two_pass` differs from the three fused arms on **4/50 seeds**, with `token_agreement` 0.875 (20263309), 0.875 (20263322), **0.25** (20263333), **0.4375** (20263345).

Inspection of those four streams shows the model is in a degenerate repeating cycle on random 128-token prompts, e.g.:

- seed 20263333 baseline: `28709, 384, 28768, 324, 28768, 314, 270, 384, 28768, 324, …` (period ≈ 6)
- seed 20263333 fused: `28709, 384, 7819, 282, 384, 7819, 282, 384, …` (period 3)

The divergence is a greedy near-tie flip that then cascades — the expected consequence of ~1e-2 logit drift in a self-feeding loop, not an implementation defect. Notably seed 20263333 has **bit-identical step-0 logits** (rel_l2 = 0.0) yet diverges at position 2, proving the drift enters through recurrent-state arithmetic ordering rather than the first-step logits.

---

## 8. Findings

**MEDIUM-1 — Closed-loop divergence must be worded precisely.** 4/50 seeds (8 %) do not reproduce the baseline's token stream, one at 0.25 agreement. The accurate claim is: *"the three fused arms are token-identical to each other on 50/50 seeds; all four arms agree on step-0 top-1 on 50/50; the baseline's generated stream differs on 4/50 seeds due to greedy near-tie flips in a degenerate repeating regime."* A blanket "identical generation" or "lossless" claim is not supported by this artifact.

**MEDIUM-2 — Plan-mandated evidence is missing.** `PHASE_II_PLAN.md` §11 requires (a) a per-step state-tensor SHA-256 hash chain with `torch.isfinite` checks at every step, and (b) full-vocab logit sidecars at step 0 and step 200 with SHA-256 in the manifest (for a 16-token P6 run the analogue of the second checkpoint is step 16). The P6 artifact has neither: correctness is reduced to a step-0 logit comparison plus generated-token agreement, with no state evidence at all. P5 did record `rel_S`/`rel_conv`; P6 is weaker on this axis. Either EA/CA explicitly waive the requirement for a system-integration run, or a sidecar run must be added before this artifact is cited as Phase II evidence.

**LOW-1 — Mixed statistic in the two ratio families.** `decode_wall_ms_per_token` is the **median** per-step time, while `total_loop_ms` is prefill + **sum** of steps. The decode ratio is median-based; the loop ratio is sum-based. Both are internally consistent across arms, but the artifact's `metric` string does not say so and a reader may assume both are means.

**LOW-2 — `elapsed_s` excludes build.** 264.9 s vs 284 s wall; build/import/model-load ≈ 24 s (07:27:16 → JSON created 07:27:40). Same convention as P5, worth documenting.

**LOW-3 — Metadata gaps.** `metadata` contains `hostname`, `pid`, `ckpt`, `ckpt_sha256`, `device`, `gpu_name`, `torch_version`, `n_tokens`, `seeds`, `metric`. Missing versus P5: `triton_version`, `gpu_total_memory_mib`, and any git commit/HEAD pin. Environment cannot be fully reconstructed from the artifact alone.

**LOW-4 — Checkpoint re-hash per seed.** `write_summary` recomputes SHA256 of 1.53 GB on every incremental write (~1–2 s/seed, ≈25 % of per-seed time). Cache it once per process.

**Positive note**: unlike P5 v5, `arm_order` **is** persisted per seed. 21 distinct orders across 50 seeds; graph arm ran last 9/50, `fused_conv_eager` last 16/50, `fused_eager` last 14/50, baseline last 11/50 — adequately balanced, and the drift is partly explained by `random.Random(seed).shuffle` over 50 fixed seeds.

---

## 9. Metadata Block (as recorded)

| Field | Value |
|---|---|
| `run_id` | `p6_full_20261208_072716` |
| `hostname` | `DESKTOP-MFC102C` |
| `pid` | 840 |
| `ckpt_sha256` | `295ecd6605855b3bed9a6be6291064003b6a74bf97c8fca1b64bdc1cb9bdf9d5` |
| `gpu_name` | `NVIDIA GeForce RTX 3050 Ti Laptop GPU` |
| `torch_version` | `2.14.1+cu130` |
| `n_tokens` | 16 |
| `device` | `cuda` |
| `exit_code` | **0** |
| `status` | `complete` |

---

## 10. Scope & Boundaries

**Verified**: run liveness and throughput, stall absence, error-stream cleanliness, process/GPU health and memory release, checkpoint hash (independently recomputed), seed list integrity, per-seed finiteness/positivity/completeness across all four arms, token-id validity, per-seed graph-vs-baseline speedup, cross-arm token identity, final aggregates and gate flags, metadata completeness, and log/artifact consistency.

**Not done**: I did not re-time kernels, re-derive the bootstrap CIs, re-run any seed, profile launch counts, or audit the kernel/graph implementation. I did not modify the script, artifact, checkpoint, log, or any frozen file — this report is read-only observation plus this document. All numbers are transcribed from the artifact, not independently reproduced.

**Recommended next actions**

1. *(HIGH, claim wording)* Record in `PAPER_DRAFT.md` / `RESEARCH_STATUS.md` that P6 supports **decode-TPOT 4.77× [4.60, 4.93]** and **total-loop 3.84× [3.71, 3.97]** for the graph arm only, scoped to batch=1, 128-token prompt, 16 generated tokens, bf16, RTX 3050 Ti Laptop 4 GB. State the 4/50 token-divergence result explicitly.
2. *(HIGH, audit)* EA + CA to either waive `PHASE_II_PLAN.md` §11's state-hash chain and logit sidecar for P6 in writing, or schedule a sidecar run that emits them.
3. *(MEDIUM)* Freeze `p6_full_20261208_072716.json` (SHA256 `1b5cafd8…87710`) into `results/correctness/golden_manifest.json`; it is currently absent from the manifest.
4. *(LOW)* Cache the checkpoint SHA256 once per process; add `triton_version`, `gpu_total_memory_mib`, `gpu_memory_peak_mib`, `started_at`, and `git_head` to `metadata`.
5. *(LOW)* Clarify in the `metric` string that decode uses the median step and total-loop uses the sum.

---

## 11. Overall

The run is operationally clean and the headline gate is met with a wide margin: **4.766× decode-TPOT [4.6019, 4.9306]**, 50/50 seeds, exit 0, no errors, no stall, 1.12 GiB peak GPU. No runtime cause for concern exists anywhere in the artifact.

The conditions are documentary, not numerical: (i) the 4/50 closed-loop token divergences require precise claim wording, and (ii) the plan-mandated state-hash chain and logit sidecars are absent, so the artifact cannot yet carry a "numerically equivalent" claim on its own.

**CONDITIONAL PASS** — promote to PASS once items 1–2 above are closed.

---

*RM sign-off: 50/50 seeds, exit 0, `.err` empty, no stall (max gap 62 s), all per-seed invariants hold, graph arm 3.42–7.32× faster on every seed, gate 1.2× supported at 4.77× [4.60, 4.93]. Conditions: claim wording for the 4/50 token divergences; EA/CA waiver or sidecar for the missing state-hash chain.*
