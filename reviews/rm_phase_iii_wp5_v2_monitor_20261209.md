# RM Report — Phase III WP5 v2 GDN-340M 50-Seed Confirmatory Run (Runtime Monitor)

**Role**: Runtime Monitor (RM)
**Date**: 2026-12-09
**Watch window**: 02:02:50 – 02:09:54 local (run launched 02:02:50; artifacts written 02:08:34; worker exited by 02:08:35)
**Run ID**: `gdn340m_confirmatory_v2_50seed_20261209_020250`
**Verdict**: ✅ **PASS** — 50/50 seeds, 200/200 arm rows, `exit_code: 0`, no OOM / CUDA error / non-finite value, no stall, GPU active at every poll, `correctness_graph_vs_conv_all = true`. The `conda run --live-stream` fix worked: the `.log` grew incrementally and `[P8] seed=...` lines were countable while the run was in flight (closes LOW-1 of the v1 monitor report). No HIGH or MEDIUM findings.

---

## 1. Run Identity

| Field | Value |
|---|---|
| Launcher chain | powershell PID **12816** → cmd PID **1724** → conda PID **10756** → conda-script python **28436** → **python worker PID 8292** |
| Command | `conda run -n exp --live-stream python triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py --seeds 20265402 … 20265451 --out .../gdn340m_confirmatory_v2_50seed_20261209_020250.json` |
| Env var | `TRITON_DEFAULT_FP_FUSION="0"` set by launcher |
| Script | `triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py` (unmodified during watch) |
| Schema | `phase_iii_gdn340m_four_arm_v1` |
| Checkpoint | `triadic-gdn-inference/checkpoints/gdn340m/model.safetensors` |
| `ckpt_sha256` | `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` (matches v1 50-seed run) |
| Params | 380.68 M (log line 1) |
| Seeds | exact `20265402`–`20265451`, 50 unique, no gaps/dupes (fresh set vs v1 `20265202`–`20265251`) |
| Seeds completed | **50 / 50** |
| `exit_code` / `n_seeds` | **0** / **50** |
| Internal `elapsed_s` | **340.21 s** (5m40s) ⇒ ≈ 6.8 s/seed, ≈ 1.7 s per arm measurement |
| Protocol | aligned 127 prefill + 128th prompt token first decode + 16 decode; prefill excluded from TPOT; canonical prefill shared by all arms |

---

## 2. Monitoring Timeline

Polling every ~30–100 s. Unlike v1, the log was live: byte count and seed count advanced monotonically. Clock times are approximate (±30 s), anchored to log creation 02:02:50 and final artifact write 02:08:34.

| Time (≈) | Log bytes | `[P8]` rows | Seeds | GPU mem | GPU util | Temp | Power | Notes |
|---|---|---|---|---|---|---|---|---|
| 02:02:52 | 0 | 0 | 0 | 1,729 MiB | 0 % | 47 °C | — | worker 8292 alive, checkpoint loaded, GPU allocated |
| 02:03:52 | 3,444 | 36 | 9 | 1,771 MiB | 40 % | 61 °C | 44.9 W | live lines flowing (~5.5 s/seed); only CUDA app = PID 8292 |
| 02:05:02 | — | 76 | 19 | 1,769 MiB | 37 % | 65 °C | 44.8 W | steady, arm order randomized per seed |
| 02:06:35 | — | 136 | 34 | 1,767 MiB | 22 % | 67 °C | 47.2 W | SM clock 1,957 MHz |
| 02:08:35 | — | 200 | 50 | — | — | — | — | JSON present; aggregate `pass: true`; worker + wrappers gone |
| 02:09:54 | 22,966 | 200 | 50 | 0 compute apps | — | — | — | artifacts final; SHA256 recorded |

No poll gap exceeded ~100 s; the entire run lasted 340 s, so a >3 min stall was impossible without the run overrunning. CPU time of PID 8292 rose monotonically (166.1 s by the mid-run poll) and every GPU sample during execution was non-zero utilization. **No stall, no restart, no intervention.**

---

## 3. Artifact Verification

| Item | Value |
|---|---|
| Log | `triadic-gdn-inference/results/phase_iii/gdn340m_confirmatory_v2_50seed_20261209_020250.log` — **22,966 B**, **236 lines** (1 param line + 200 arm lines + 35-line aggregate JSON), mtime 02:08:34 |
| Log SHA256 | `8879E064014F350F703F69FFA835A75DBAF5797CA61DEF15920DFD1EBEFC8405` |
| JSON | `triadic-gdn-inference/results/phase_iii/gdn340m_confirmatory_v2_50seed_20261209_020250.json` — **653,172 B**, mtime 02:08:34 |
| JSON SHA256 | `1130928CA04F76186FAD7FFC71D5C862B834C644D7240C0CD62087CC204B0A00` |
| `[P8]` coverage | 200 rows = 50 seeds × 4 arms; each arm exactly 50× |
| Arm blocks parsed | 200/200 have `decode_wall_ms_per_token > 0`; 0 `NaN`/`Infinity` bytes in JSON |
| `pointer_stable` | `true` on 200/200 |
| `logits_finite` | `true` on 200/200 |
| `graph_capture` | `true` on all 50 `graph_fused_conv` blocks; `false` on the three eager arms (expected) |
| `correctness_graph_vs_conv` | `tokens`, `state_chain`, `first_logit_sha` all true on 50/50 seeds; `correctness_graph_vs_conv_all = true` |
| Error scan (log) | 0 matches for `Error`, `Traceback`, `OOM`, `out of memory`, `CUDA`, `NaN`, `inf`, `ptr=False` (case-insensitive) |
| Seed coverage | 50 unique, first `20265402`, last `20265451`, no duplicates |
| Prior artifacts | v1 files untouched (`…_20261209_014959.*` mtimes 01:55:47/48) |

---

## 4. Observed Results (for DA cross-check only — not a claims verdict)

| Arm | Geo-mean TPOT ratio vs baseline | 95 % bootstrap CI (10,000) | Per-seed ratio range | Wall TPOT mean / min / max (ms) |
|---|---|---|---|---|
| `baseline_two_pass` | 1.0000 | [1.0000, 1.0000] | 1.000–1.000 | 29.33 / 26.67 / 34.89 |
| `fused_eager` | 1.0629 | [1.0380, 1.0874] | 0.802–1.305 | 27.59 / 25.46 / 35.07 |
| `fused_conv_eager` | 1.1370 | [1.1065, 1.1682] | 0.933–1.443 | 25.80 / 23.23 / 33.24 |
| `graph_fused_conv` | **2.9290** | [2.8751, 2.9891] | 2.676–3.488 | **9.99** / 9.95 / 10.13 |

- All 50 seeds exceed the 2× graph threshold (min per-seed ratio 2.676); graph TPOT is tight (9.95–10.13 ms).
- `peak_memory_mib` (torch): **1,656 MiB**; `nvidia-smi` ceiling observed **1,771 MiB / 4,096 MiB (43 %)**, temperature ceiling 67 °C, power ≤ 47.2 W. No allocator pressure on the 4 GiB laptop GPU.
- v1→v2 shift for the headline arm: 3.0499 → 2.9290, with CIs touching only at the boundary (v1 lower 2.9692 vs v2 upper 2.9891). Both intervals exclude 2×. Flagged to DA as a seed-set sensitivity question, not a runtime anomaly.

---

## 5. Findings

**HIGH**: none.
**MEDIUM**: none.

**LOW-1 (resolved from v1) — log now live.**
Evidence: `.log` grew 0 B → 3,444 B (9 seeds live) → 22,966 B (50 seeds) across the watch, and `[P8]` row counts advanced 0 → 36 → 76 → 136 → 200, matching `print(..., flush=True)` at script lines 185–186. `conda run --live-stream` removed the v1 buffering problem; live seed counting is now possible and was performed. No follow-up needed.

**INFO-1 — `fused_eager` per-seed ratios dip below 1.**
Lowest per-seed ratio 0.802, and 1.0 lies only just outside the fused_eager CI lower bound (1.0380). Runtime behavior is consistent (no outliers in wall ms beyond the documented tail). This is a statistical-strength question for DA/CA, not a monitoring defect.

**INFO-2 — Single-process GPU exclusivity confirmed.**
`nvidia-smi --query-compute-apps` returned only PID 8292 during execution; nothing else touched the device, so the 9.95–10.13 ms graph timings are not contaminated by co-tenancy. v1's transient post-run PID 7740 did not recur.

**INFO-3 — stderr merged into the single `.log`.**
No separate `.err`; the error scan over the combined stream is clean. Schema carries `exit_code` (0) and no `status` field, as expected.

---

## 6. Overall

The WP5 v2 50-seed confirmatory run completed normally and unattended:

- 50/50 fresh seeds (`20265402`–`20265451`), 200/200 arm measurements, each arm exactly 50×;
- `exit_code = 0`, `pass = true`, `correctness_graph_vs_conv_all = true`, `pointer_stable` and `logits_finite` true on all 200 rows;
- no OOM, CUDA error, non-finite value, buffer/graph-capture failure, or stall; GPU utilized at every in-flight poll;
- peak memory 1,656 MiB torch-allocated / 1,771 MiB device-observed on a 4,096 MiB GPU; temp ≤ 67 °C;
- artifacts written once at 02:08:34 with hashes recorded above; v1 artifacts and code untouched.

**Final status: COMPLETE / PASS.** Monitoring stopped because the run exited cleanly. No code, checkpoint, or result artifact was modified, and the run was not restarted.

*Monitor: RM (read-only). Report written after completion; artifact hashes verified at 02:09:54.*
