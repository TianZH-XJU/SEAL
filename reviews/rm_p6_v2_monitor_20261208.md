# RM Report — P6 End-to-End v2 Replication (`p6_full_v2`)

**Role**: Runtime & Experiment Monitor (RM)
**Date**: 2026-12-08
**Watch window**: 07:54:18 – 07:59:32 local (run started 07:54:06, completed 07:59:13)
**Run ID**: `p6_full_v2_20261208_075406`
**Verdict**: ⚠️ **CONDITIONAL PASS** — every runtime and numeric criterion passes: 50/50 seeds, exit 0, empty `.err`, no stall, four new metadata fields present, decode gate met at **5.104× [4.889, 5.334]**, and the prior run replicates. The single condition is provenance-only: the exact v2 script bytes were replaced 25 s after the run when v3 was prepared, so the artifact's recorded `code_sha256` cannot be re-verified from the current tree (see §8, MEDIUM-1). No numeric result is in question.

---

## 1. Run Identity

| Field | Value |
|---|---|
| Command | `python triadic-gdn-inference/scripts/p6_end_to_end_system.py --seeds 20263502..20263551 --n-tokens 16 --out …/p6_full_v2_20261208_075406.json` |
| Launcher | `conda run -n exp python …` (wrapper PID 14544, worker PID 25772) |
| Schema | `p6_end_to_end_v1` |
| Device / GPU | `cuda` / NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4095 MiB (torch) |
| Checkpoint | `checkpoints/original/model.safetensors` (1,532,214,360 B; 383.05 M params) |
| `ckpt_sha256` | `295ecd6605855b3bed9a6be6291064003b6a74bf97c8fca1b64bdc1cb9bdf9d5` |
| Seeds | **50 unique, exact** `20263502`–`20263551`, no gaps/duplicates, results in order |
| Seeds completed | **50 / 50** |
| `status` / `exit_code` | `complete` / **0** |
| Internal `elapsed_s` | **287.38 s** (4m47s) |
| Wall clock | 07:54:06 (process/log create) → 07:59:14 (log flush) ≈ **308 s** (5m08s); build/model-load ≈ 21 s |
| Artifact | `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_full_v2_20261208_075406.json` |
| Artifact size / SHA256 | **179,330 B** / `370fd0013503ae302beeaeac384b9a7b2c278eca2c0106846ff06fcdcf9073f1` |
| `.log` | 5,995 B, 126 lines (1 param line + 50 per-seed + final aggregate) |
| `.log.err` | **0 B for the entire run** |

The run ID is new; the v1 artifact was not overwritten (§4). `ckpt_sha256` matches the value used by E4/P2/P3/P4/P5 and the v1 run.

---

## 2. Monitoring Timeline and Liveness

Polling was on the incremental JSON (rewritten after every seed), plus `nvidia-smi`, `Get-Process`, and `Get-Content` on `.err` at ~30 s.

| Time | `n_seeds_completed` | `elapsed_s` | Δ seeds | Notes |
|---|---|---|---|---|
| 07:54:06 | — | — | — | wrapper/log created |
| 07:54:18 | — (no JSON) | — | — | worker alive, CPU 7.6 s, GPU 8 MiB (pre-context) |
| 07:54:29 | — (no JSON) | — | — | logs still 0 B |
| 07:54:46 | — | — | — | first JSON appears (18,009 B) |
| 07:54:50 | **5** | 26.8 | — | 5.4 s/seed |
| 07:55:31 | **11** | 61.6 | +6 | 5.6 s/seed |
| 07:56:06 | **17** | 95.7 | +6 | GPU 1147 MiB / 61 °C |
| 07:56:41 | **23** | 131.7 | +6 | — |
| 07:57:17 | **29** | 169.0 | +6 | `.err` 0 B |
| 07:57:51 | **35** | 201.3 | +6 | — |
| 07:58:25 | **41** | 233.9 | +6 | — |
| 07:58:59 | **47** | 268.1 | +6 | CPU 304 s cumulative |
| 07:59:13 | **50** | 287.4 | +3 | final artifact write |
| 07:59:14 | 50 | 287.4 | — | log flushed 5,995 B |
| 07:59:32 | **50, `complete`** | 287.4 | — | exit 0, worker gone |

**Stall check**: the largest interval between polls without a seed increment was **41 s** (07:54:50 → 07:55:31), and six seeds completed inside it. The 2-minute threshold was never approached. Steady state was **5.5–5.7 s/seed**.

**Throughput**: 50 / 287.4 s = **10.44 seeds/min**, **5.75 s/seed** internal; 50 / 308 s = 9.74 seeds/min wall. This is 8.5 % slower per seed than v1 (5.30 s), consistent with the host being ~9 % slower during this window (§7).

**Log-buffering caveat (same as v1)**: `p6_full_v2.log` stayed **0 B until process exit**, then flushed 5,995 B at 07:59:14. `conda run` captures the child's stdout and releases it at exit, despite `flush=True` in the script. An empty `.log` mid-run is **not** a stall; the incremental JSON is the live signal.

---

## 3. Failure Modes, Process and GPU Health

| Check | Result |
|---|---|
| Stall (>2 min without `n_seeds_completed` increase) | ✅ None. Max observed gap 41 s. |
| CUDA OOM / traceback / exception in `.err` | ✅ None. `.err` **0 B** for the whole run. |
| Error/warn strings in `.log` (`error|warn|fail|nan|inf|oom|traceback`) | ✅ **0 matches**. |
| Process crash / hang | ✅ None. Wrapper 14544 and worker 25772 both exited after final write. |
| Zombie / orphan from this run | ✅ None at 07:59:32. |
| Artifact valid JSON at every poll | ✅ Parsed at 5/11/17/23/29/35/41/47/50 seeds. |
| Artifact overwrite | ✅ New run ID; `p6_full_20261208_072716.json` untouched (mtime 07:32:00, SHA256 `1b5cafd8…87710`). |
| Per-seed numeric invariants | ✅ 200/200 arm-records finite/positive; 3,200 token ids in `[0, 32000)`; all `generated` length 16; no NaN/Inf. |

**Resources (observed at ~30 s sampling)**

- **GPU memory peak: 1147 MiB / 4096 MiB = 28.0 %** — flat plateau across all samples; ~2.9 GiB headroom. No growth.
- **Host private memory peak observed: 5,412 MB (5.29 GiB)**; working-set peak 3,211 MB. Values oscillate between ~3.9 and ~5.4 GB, matching a transient **+1.53 GB `args.ckpt.read_bytes()`** allocation in `write_summary` (`scripts/p6_end_to_end_system.py:320`), not a leak. System RAM 15.68 GB; no pressure.
- **CPU**: 304 s cumulative over 287 s wall ≈ **1.06 cores** average.
- **GPU utilization**: 24–61 % at poll instants (workload is latency-bound at batch 1); the 5.1× latency delta confirms execution on the GPU.

> **Do not misread the current GPU usage**: a follow-on **v3** run (`p6_full_v3_20261208_075952.json`, `--state-evidence`, seeds 20263602–651) started at **07:59:52**, after v2 completed. PID 25396 held 1149 MiB at 08:01. That memory belongs to v3, not to a v2 leak. No overlap with v2 execution.

---

## 4. Metadata Verification (the four requested fields)

| Field | v2 value | Check |
|---|---|---|
| `triton_version` | **3.9.0** | ✅ Present, matches the `exp` environment |
| `gpu_total_memory_mib` | **4095** | ✅ Present, matches the 4 GB RTX 3050 Ti (nvidia-smi rounds to 4096) |
| `git_head` | **`3c93b6ca01287126f36679bf16b7efa400521aed`** | ✅ Present, matches `git rev-parse HEAD` after the run |
| `code_sha256` | **`9715b2dad2c618ff045c6a2f31dd35d2dbf6d30fd11ea48e553bd2e8b1c4289f`** | ⚠️ Present, but does **not** match the current script (`c0bd99e4…`); see §8 MEDIUM-1 |
| `triton_version` / `torch_version` | 3.9.0 / **2.14.1+cu130** | ✅ Expected environment |
| `ckpt_sha256` | `295ecd66…df9d5` | ✅ Matches v1 and prior P-series |
| `device` / `gpu_name` / `n_tokens` | `cuda` / RTX 3050 Ti Laptop / 16 | ✅ |

This closes the four metadata gaps flagged as LOW-3 in the v1 report. Still absent: `gpu_memory_peak_mib` and `started_at` (LOW, §8).

The script implements these at `scripts/p6_end_to_end_system.py:324-327` and writes the summary incrementally at `:405` after each seed.

---

## 5. Final Results (n = 50, 10,000 bootstrap resamples)

**`decode_tpot_ratio_vs_baseline`** — primary metric; decode TPOT = token-to-token wall, prefill excluded

| Arm | Geomean | 95 % CI | n |
|---|---|---|---|
| `baseline_two_pass` | 1.0000 | [1.0000, 1.0000] | 50 |
| `fused_eager` | 1.0167 | [0.9691, 1.0627] | 50 |
| `fused_conv_eager` | 1.1373 | [1.0886, 1.1855] | 50 |
| **`graph_fused_conv`** | **5.1039** | **[4.8889, 5.3343]** | 50 |

**`total_loop_ratio_vs_baseline`** — prefill + 16 decode steps (approximate, see artifact note)

| Arm | Geomean | 95 % CI | n |
|---|---|---|---|
| `baseline_two_pass` | 1.0000 | [1.0000, 1.0000] | 50 |
| `fused_eager` | 1.0118 | [0.9653, 1.0584] | 50 |
| `fused_conv_eager` | 1.1353 | [1.0937, 1.1760] | 50 |
| **`graph_fused_conv`** | **3.9401** | **[3.7987, 4.0900]** | 50 |

**Gate flags**

- `gate_supported` = **true**.
- `system_gate_1_2x.arms_with_ci_lower_above_1_2` = **`["graph_fused_conv"]`** only. CI lower **4.889** is **4.07× the 1.2 threshold** — gate met with a wide margin.
- `system_gate_1_2x.arms_with_ci_upper_below_1_2` = `["baseline_two_pass", "fused_eager", "fused_conv_eager"]`.
  - `fused_eager` CI includes 1.0 → **INCONCLUSIVE**; no gain/loss claim.
  - `fused_conv_eager` is a statistically supported small gain (**1.137× [1.089, 1.186]**) but its CI upper is below 1.2 → **fails the 1.2× system gate** (valid null result for that gate).
  - `baseline_two_pass` is the reference.

**Absolute medians (wall ms/token)**

| Arm | wall | GPU-event | prefill | total loop |
|---|---|---|---|---|
| `baseline_two_pass` | 42.61 | 42.56 | 56.84 | 763.0 |
| `fused_eager` | 41.30 | 41.25 | 56.57 | 740.7 |
| `fused_conv_eager` | 36.97 | 36.80 | 55.30 | 668.9 |
| `graph_fused_conv` | **8.28** | 8.19 | 54.86 | 190.3 |

**Per-seed ratio spread vs baseline**

| Arm | min | median | max | seeds < 1.0 |
|---|---|---|---|---|
| `fused_eager` | 0.612 | 1.030 | 1.323 | **19/50 (38 %)** |
| `fused_conv_eager` | 0.623 | 1.164 | 1.613 | 7/50 (14 %) |
| `graph_fused_conv` | **3.416** | **5.045** | **8.016** | **0/50** |

`graph_fused_conv` p10 = 4.315, p90 = 6.062; **no seed below 1.2×**, minimum 3.42×. `fused_eager` remains a coin flip and carries no claim. Arm order was a valid permutation on all 50 seeds, with **20 distinct orders**; graph ran last 16/50, baseline 16/50, eager 10/50, conv 8/50 — adequately balanced for within-seed ratios.

---

## 6. Correctness and Token Agreement

| Invariant | Result |
|---|---|
| `cross_arm_top1_agree_step0` | **true** (50/50 seeds) |
| Step-0 top-1 vs baseline | **200/200** arm-records agree (150/150 non-baseline) |
| Step-0 `rel_l2` exactly 0 | **117/150** arm-records (39/50 seeds); 11 seeds nonzero, max **1.087e-2** (seed 20263526) |
| Fused arms token-identical to each other | **50/50 seeds** — eager, conv-eager, and graph produce byte-identical 16-token streams |
| Generated length / token-id validity | 16 everywhere; all ids in `[0, 32000)` |

**Closed-loop `token_agreement` vs baseline** (fraction of 16 positions equal; identical values for all three fused arms on every seed):

| Agreement | Count | Seeds |
|---|---|---|
| **1.0000** | **45** | 45 seeds |
| 0.5625 | 1 | 20263534 |
| 0.5000 | 1 | 20263535 |
| 0.3750 | 1 | 20263512 |
| 0.1875 | 1 | 20263520 |
| **0.0625** | 1 | **20263548** |

`baseline_two_pass` is 1.0 on all 50 by construction. The five divergences are greedy near-tie flips that cascade in a degenerate repeating regime, not step-0 errors:

- seed **20263548** (agreement **1/16**, `rel_l2` 7.68e-3): baseline `722, 3460, 13, 13, 28740, 28723, …`; fused `722, 1379, 722, 1379, …` — divergence at position 1, then period-2 collapse.
- seed **20263520** (3/16, `rel_l2` 0.0): baseline period 2; fused period 3 after position 3.
- seeds **20263512**, **20263534**, **20263535** have `rel_l2` exactly 0.0 yet diverge at positions 6, 9, and 4 respectively — proving the drift enters through recurrent-state arithmetic ordering, not the first-step logits.

The accurate claim is: *"all four arms agree on step-0 top-1 on 50/50 seeds; the three fused arms are token-identical to each other on 50/50 seeds; 45/50 baseline streams are reproduced exactly, with 5/50 closed-loop divergences (minimum 1/16 agreement) caused by greedy near-tie flips in a degenerate repeating regime."* A blanket "lossless generation" claim is unsupported.

---

## 7. Replication vs `p6_full_20261208_072716` (v1)

Seeds are **disjoint** (v1: 20263302–20263351; v2: 20263502–20263551), so this is an independent-seed replication, not a paired rerun.

**Decode TPOT ratio (geomean [95 % CI])**

| Arm | v1 | v2 | Δ geomean | CI overlap |
|---|---|---|---|---|
| `baseline_two_pass` | 1.0000 | 1.0000 | 0.00 % | exact |
| `fused_eager` | 1.0160 [0.9898, 1.0421] | 1.0167 [0.9691, 1.0627] | **+0.08 %** | yes |
| `fused_conv_eager` | 1.1020 [1.0807, 1.1231] | 1.1373 [1.0886, 1.1855] | **+3.21 %** | yes |
| **`graph_fused_conv`** | **4.7662 [4.6019, 4.9306]** | **5.1039 [4.8889, 5.3343]** | **+7.09 %** | yes (4.889–4.931) |

**Total-loop ratio (geomean [95 % CI])**

| Arm | v1 | v2 | Δ geomean |
|---|---|---|---|
| `fused_eager` | 1.0174 [0.9891, 1.0458] | 1.0118 [0.9653, 1.0584] | −0.55 % |
| `fused_conv_eager` | 1.0940 [1.0681, 1.1214] | 1.1353 [1.0937, 1.1760] | +3.78 % |
| **`graph_fused_conv`** | **3.8350 [3.7111, 3.9686]** | **3.9401 [3.7987, 4.0900]** | **+2.74 %** |

**Why the graph ratio moved +7 % — host state, not a graph regression.** Absolute medians show the whole host ran slower during v2:

| Arm | v1 wall ms | v2 wall ms | Δ |
|---|---|---|---|
| `baseline_two_pass` | 39.06 | 42.61 | **+9.1 %** |
| `fused_eager` | 38.92 | 41.30 | +6.1 % |
| `fused_conv_eager` | 35.45 | 36.97 | +4.3 % |
| `graph_fused_conv` | 8.14 | **8.28** | **+1.7 %** |

Prefill rose **+8.0 % to +10.9 %** on all four arms, and total wall time rose 8.5 % — a consistent host-load/thermal signature. Graph decode is nearly fixed-cost (+1.7 %), while the CPU-dispatch-bound baseline absorbed the full slowdown, inflating the ratio. Cross-check: using v1's baseline median (39.06 ms) with v2's graph median (8.28 ms) gives **4.72×**, essentially v1's 4.77×. The defensible headline range is therefore **4.77–5.10× decode TPOT**, with **4.77×** the conservative value.

A two-sample comparison of per-seed ratio distributions (different seeds, so descriptive only): graph MW p = 0.011 / KS p = 0.012; conv p = 0.040 / 0.003; eager p = 0.58 / 0.27. The graph shift is real in the sample but fully explained by the baseline slowdown above.

**Correctness replication**: v1 had 4/50 divergences (0.875, 0.875, 0.25, 0.4375); v2 has 5/50 (0.5625, 0.5, 0.375, 0.1875, 0.0625). Rates are consistent (**8 % vs 10 %**), and both runs show all three fused arms token-identical to each other on every seed. This is a stable property of the fused-vs-two-pass arithmetic ordering, not a one-off.

**Caveat**: v1 recorded no `code_sha256`, so cross-run code identity cannot be proven. v2 added the metadata instrumentation (including a per-seed `git rev-parse` and script hash), which sits outside the timed arm loop and cannot explain the decode deltas, but the benchmark path is not byte-certified across v1/v2.

---

## 8. Findings

**MEDIUM-1 — v2 code version is identified only by hash; the bytes are gone.** The artifact records `code_sha256 = 9715b2da…4289f`, but the current `scripts/p6_end_to_end_system.py` hashes to **`c0bd99e4…4d2e`** and mtime **07:59:38** — 25 s after the final artifact write (07:59:13) and 14 s before v3 launched (07:59:52). The v3 artifact independently confirms `c0bd99e4…`, so the file was updated for v3 after v2 finished. The script is **untracked** (`git status` → `?? triadic-gdn-inference/scripts/p6_end_to_end_system.py`), so `git_head` does not pin it and the v2 bytes cannot be recovered from git. The run-time hash is internally consistent and the metadata code path was observed live during the run (lines 324-327), so this is a reproducibility/provenance gap, **not** evidence of result contamination. Condition: archive the exact v2 source (editor history, a copy, or a commit) or re-run the v2 seed range from a pinned commit and confirm the decode ratios.

**LOW-1 — Schema string not bumped.** The artifact still declares `"schema": "p6_end_to_end_v1"` even though v2 renamed `cross_arm_top1_agree` → `cross_arm_top1_agree_step0` and added `gate_supported`. Downstream consumers keying on the schema may silently miss the new fields. Bump to `p6_end_to_end_v2` and document the key rename.

**LOW-2 — Closed-loop divergence wording.** 5/50 seeds (10 %) do not reproduce the baseline stream, one at 1/16 agreement. This is consistent with v1's 4/50 and is caused by greedy near-tie flips; it must be stated explicitly whenever the run is cited (§6).

**LOW-3 — Ratio is host-sensitive.** The v2 graph ratio is 7 % higher than v1 mainly because the baseline slowed 9.1 % while graph slowed 1.7 %. Cite **4.77–5.10×**, not 5.10× alone; do not present the v2 number as an improvement over v1.

**LOW-4 — Checkpoint re-hash per seed.** `write_summary` calls `args.ckpt.read_bytes()` (1.53 GB) on every incremental write, causing the observed 3.9–5.4 GB host-memory oscillation and ~1–2 s/seed of I/O. Cache the hash once per process. This is inherited from v1 and does not affect decode timing (summary runs after the timed arms).

**LOW-5 — State-hash evidence still absent in v2.** v2 did not pass `--state-evidence`; the artifact contains no per-step state hash chain or logit sidecars (the v1 report's MEDIUM-2 condition). The follow-on v3 run is currently executing with `--state-evidence`; evaluate that artifact separately rather than treating v2 as closing the gap.

**LOW-6 — Metadata still lacks peak/start fields.** The four requested fields are present, but `gpu_memory_peak_mib` and `started_at` remain absent, so peak memory and build time must be reconstructed externally. Add them when touching `write_summary`.

**Positive notes**: all four requested metadata fields present for the first time; `git_head` matches HEAD exactly; v1 artifact untouched; new run ID enforced; arm order persisted and balanced; zero error-stream bytes; no stall; GPU footprint flat at 1147 MiB.

---

## 9. Scope and Boundaries

**Verified**: run liveness and throughput; stall absence; `.err`/`.log` cleanliness; process and GPU health; host/GPU memory behavior; checkpoint and artifact hashes; seed-list integrity; per-seed finiteness/positivity/completeness across all four arms; token-id validity; per-seed graph speedup; cross-arm token identity; final aggregates, CIs, and gate flags; metadata completeness; replication against v1; non-overwrite of the v1 artifact.

**Not done**: I did not re-time kernels, re-derive the bootstrap CIs, re-run any seed, inspect the Triton/CUDA-graph implementation, or audit the in-flight v3 run. I did not modify the script, checkpoint, artifact, logs, or any frozen file. This report is read-only observation plus this document; all numbers are transcribed from the artifact, not independently reproduced.

**Recommended next actions**

1. *(MEDIUM, provenance)* Recover and commit the exact v2 script bytes, or re-run seeds 20263502–20263551 from a pinned commit and confirm the ratios. Add the script to git so `git_head` covers it.
2. *(MEDIUM, artifact)* Freeze `p6_full_v2_20261208_075406.json` (SHA256 `370fd001…073f1`) into `results/correctness/golden_manifest.json`; it is currently absent (28 entries, no `p6_full*`).
3. *(LOW)* Bump the schema to `p6_end_to_end_v2` and document the `cross_arm_top1_agree_step0` / `gate_supported` changes.
4. *(LOW, claims)* Record: **decode TPOT 4.77–5.10×**, conservative **4.77× [4.60, 4.93]**; **total loop 3.84–3.94×**; graph arm only; 45/50 exact token reproduction, 5/50 divergences (min 1/16); `fused_conv` ≈1.14× but below the 1.2× gate; `fused_eager` inconclusive.
5. *(LOW)* Cache the checkpoint SHA256; add `gpu_memory_peak_mib` and `started_at`.

---

## 10. Overall

Operationally and numerically this is a clean, successful replication: **50/50 seeds, exit 0, zero-byte error stream, no stall, 1147 MiB peak GPU, 5.75 s/seed**, with all four requested metadata fields now recorded and `git_head` matching HEAD. The system gate is met by the graph arm at **5.104× decode TPOT [4.889, 5.334]** and **3.940× total loop [3.799, 4.090]**; the v1 result (**4.766× [4.602, 4.931]**) replicates within CI, with the +7 % difference explained by a ~9 % slower host during v2.

The only condition is provenance: the v2 source was replaced for v3 after the run and is untracked, so the recorded `code_sha256` cannot be re-verified from the current tree. **CONDITIONAL PASS** — promote to PASS once the v2 source is archived/committed (or the seed range is re-run from a pinned commit) and the artifact hash is frozen.

---

*RM sign-off: 50/50 seeds, exit 0, `.err` 0 B, no stall (max gap 41 s), 1147 MiB GPU peak, all per-seed invariants hold, graph arm 3.42–8.02× faster on every seed, gate 1.2× supported at 5.104× [4.889, 5.334]. Condition: preserve the exact v2 script bytes; v1 replication is consistent at 4.766× [4.602, 4.931].*
