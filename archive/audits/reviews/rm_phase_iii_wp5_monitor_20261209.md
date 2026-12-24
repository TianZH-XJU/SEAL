# RM Report — Phase III WP5 GDN-340M 50-Seed Confirmatory Run

**Role**: Runtime & Experiment Monitor (RM)
**Date**: 2026-12-09
**Watch window**: 01:50:09 – 01:57:08 local (run launched 01:49:58, artifacts written 01:55:47–48, all processes exited by 01:57:08)
**Run ID**: `gdn340m_confirmatory_50seed_20261209_014959`
**Verdict**: ✅ **PASS** — 50/50 seeds, 200/200 arm rows, `exit_code: 0`, no OOM/CUDA error/non-finite value, no stall, GPU active at every poll, `correctness_graph_vs_conv_all=true`, peak 1,656 MiB (torch) / 1,809 MiB observed. One procedural caveat only: the log is block-buffered and became readable solely at process exit, so live seed-line counting was impossible (see LOW-1); no numeric or artifact criterion is affected.

---

## 1. Run Identity

| Field | Value |
|---|---|
| Command | `conda run -n exp python triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py --seeds 20265202 … 20265251 --out .../gdn340m_confirmatory_50seed_20261209_014959.json` |
| Launcher chain | powershell PID **5904** → cmd PID **28204** → python worker PID **28100** |
| Script | `triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py` |
| Schema | `phase_iii_gdn340m_four_arm_v1` |
| Device / GPU | `cuda` / NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4,096 MiB |
| Checkpoint | `checkpoints/gdn340m/model.safetensors` — 380.68 M params (log line 1) |
| `ckpt_sha256` | `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` (matches 10-seed pilot) |
| Seeds | exact `20265202`–`20265251`, 50 unique, no gaps or duplicates |
| Seeds completed | **50 / 50** |
| `exit_code` / `n_seeds` | **0** / **50** (no `status` field in this schema) |
| Internal `elapsed_s` | **345.30 s** (5m45s) |
| Wall clock | 01:49:59 (log create) → 01:55:48 (log flush) ≈ **349 s**; ≈ 6.9 s/seed |
| Protocol | aligned 127-token prefill + 128th prompt token first decode + 16 decode; prefill excluded from TPOT |

---

## 2. Monitoring Timeline

Poll interval ~30–36 s. Because the `.log` stayed at 0 B until exit (see §5), live liveness was established from worker CPU time, `nvidia-smi` utilization/memory, and process existence.

| Time | log B | Worker CPU (s) | GPU mem (MiB) | GPU util | Temp °C | Notes |
|---|---|---|---|---|---|---|
| 01:50:09 | 0 | — | 1,729 | 0 % | 48 | worker 28100 alive; model on GPU; only CUDA app |
| 01:50:43 | 0 | — | 1,809 | 36 % | 61 | active |
| 01:51:18 | 0 | — | 1,767 | 34 % | 65 | active |
| 01:51:53 | 0 | — | 1,771 | 38 % | 69 | active |
| 01:52:22 | 0 | 163.2 | 1,803 | 43 % | 67 | CPU advancing ≈1 core |
| 01:52:57 | 0 | 196.1 | 1,809 | 39 % | 69 | active |
| 01:53:32 | 0 | 228.4 | 1,771 | 40 % | 67 | active |
| 01:53:46 | 0 | 241.5 | 1,771 | 25 % | 69 | active |
| 01:54:21 | 0 | 274.6 | 1,809 | 81 % | 71 | peak temp |
| 01:54:57 | 0 | 307.4 | 1,769 | 34 % | 70 | active |
| 01:55:13 | 0 | 322.3 | 1,809 | 40 % | 70 | active |
| **01:55:47** | 0 | — | — | — | — | **JSON written, 647,468 B** |
| **01:55:48** | **22,960** | — | — | — | — | **log flushed (235 lines); worker exited** |
| 01:56:23 | 22,960 | gone (0) | 1,789 | 40 % | 65 | worker gone; separate PID 7740 on GPU (see INFO-1) |
| 01:57:08 | 22,960 | — | **0** | **0 %** | 56 | wrapper 5904/cmd 28204 gone; GPU idle |

No poll gap exceeded ~36 s. GPU utilization was non-zero at every sample and CPU time rose monotonically, so no >3 min stall occurred. The 50-seed elapsed (6.9 s/seed) is slightly faster than the 10-seed pilot (76.3 s → 7.6 s/seed), consistent with no slowdown.

---

## 3. Artifact Verification

| Item | Value |
|---|---|
| Log | `triadic-gdn-inference/results/phase_iii/gdn340m_confirmatory_50seed_20261209_014959.log` — 22,960 B, **235 lines** (1 param line + 200 arm lines + 34-line aggregate) |
| Log SHA256 | `1bf5359530a8ee4de3f50652d1176ec7de9b534e3fcacee8f6280ec697c87686` |
| JSON | `triadic-gdn-inference/results/phase_iii/gdn340m_confirmatory_50seed_20261209_014959.json` — 647,468 B |
| JSON SHA256 | `696bf62ada3f90760d4f28f098dacd6460d671b98f6dacd4d8c3c76ff260f87c` |
| `[P8]` lines | **200** = 50 seeds × 4 arms; each arm appears exactly 50× |
| Per-seed structure | all 50 results carry all four arm blocks; `generated` length = 16 in every graph block |
| `pointer_stable` | `True` on all 200 arm rows (0 failures) |
| `correctness_graph_vs_conv` | `tokens`, `state_chain`, `first_logit_sha` all true on 50/50 seeds; aggregate `true` |
| Non-finite / non-positive TPOT | 0 (JSON contains no `NaN`/`Infinity`) |
| Error scan | no `Error`, `Traceback`, `OOM`, `out of memory`, `CUDA`, `nan`, `inf` matches in log |
| Seed coverage | 50 unique, first `20265202`, last `20265251`, 0 duplicates |

---

## 4. Observed Results (for DA cross-check only)

| Arm | Geo-mean TPOT ratio vs baseline | 95% bootstrap CI | Per-seed ratio range |
|---|---|---|---|
| `baseline_two_pass` | 1.0000 | [1.0000, 1.0000] | 1.000–1.000 |
| `fused_eager` | 1.0418 | [1.0060, 1.0780] | 0.700–1.352 |
| `fused_conv_eager` | 1.1083 | [1.0688, 1.1473] | 0.729–1.525 |
| `graph_fused_conv` | 3.0499 | [2.9692, 3.1441] | 2.646–4.734 |

- Log arm medians: baseline 29.87 ms, fused_eager 28.60 ms, fused_conv_eager 26.42 ms, graph 10.00 ms per decode token.
- `peak_memory_mib` (torch, JSON): **1,656 MiB**; `nvidia-smi` observed ceiling **1,809 MiB / 4,096 MiB** (44 %), temperature ceiling 71 °C.
- No seed produced a non-finite or zero measurement; graph TPOT stayed within 9.96–10.50 ms across seeds.

---

## 5. Findings

**HIGH**: none.
**MEDIUM**: none.

**LOW-1 — `.log` is not live-readable; progress lines appear only at exit.**
Evidence: the file was 0 B at every poll from 01:49:59 through 01:55:13, then appeared at 01:56:23 with all 235 lines and a 01:55:48 mtime. The script uses `print(..., flush=True)` (lines 177–178), so the buffering occurs above the script: `conda run` captures child stdout unless `--live-stream` is passed. Consequence: the mandated "count `[P8] seed=...` lines" check cannot be done live; liveness had to be inferred from CPU/GPU telemetry. Recommendation for future confirmatory runs: launch with `conda run --live-stream -n exp …` or invoke `python` directly, so the log grows incrementally. No data impact.

**INFO-1 — Transient second GPU process after artifact write.**
At 01:56:01, python PID 7740 (plus PID 20468) started and used the GPU; both were gone by 01:57:08, and GPU returned to 0 MiB. The monitored JSON (01:55:47) and log (01:55:48) were already final, and the measurement loop had ended before 01:56:01, so there was no concurrency with the timed decode window. Recorded for provenance only; exact command line could not be captured (process had exited before query).

**INFO-2 — No separate `.err` file.**
stderr was merged into the single `.log`; the error scan over that file is clean. `status` is absent from the schema (only `exit_code`/`n_seeds`), as expected for this script.

---

## 6. Overall

The WP5 50-seed confirmatory run completed normally and unattended:

- 50/50 seeds, 200/200 arm measurements, seeds exactly 20265202–20265251;
- `exit_code = 0`, `correctness_graph_vs_conv_all = true`, all `pointer_stable = true`;
- no OOM, CUDA error, non-finite value, or stall; GPU active at every ~35 s poll;
- peak memory 1,656 MiB torch-allocated / 1,809 MiB device-observed on a 4,096 MiB GPU;
- artifacts written once, hashes recorded above, no overwrite of prior results.

**Final status: COMPLETE / PASS**, with one low-severity procedural note (buffered log) for the next run's launch command. Monitoring stopped because the run exited; the process was not restarted or modified.

*Monitor: RM (read-only). No code, checkpoint, or artifact was modified during this watch.*
