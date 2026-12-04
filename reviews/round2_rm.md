# R2 RM 审计 — Gate A Smoke 后运行时复审（48h 循环 Round 2 第 2/4 审计，CA 之后 / EA 之前，只读）

- 顺序与角色：CA → RM → EA → DA；本报告在 CA PASS（`reviews/round2_ca.md`）之后、EA/DA 之前完成，为唯一写入。
- 只读声明：仅用只读命令与逐行读取——`nvidia-smi`、`Get-CimInstance Win32_Process`、`git status/rev-parse`、`Get-FileHash/Get-Item`、`ConvertFrom-Json`、源码/产物/日志读取。**未改源码/数据/其他报告，未运行任何 GPU 实验或 benchmark，未终止任何进程。**
- 审计时刻：2026-11-27（UTC+08:00），工作目录 `D:\experiment-tzh`；HEAD=`c8c645ead4ec98d94be1a0826250f62c5380b1d1`（与 CA/R1 基线一致）。
- 重要边界：**子进程 exit code 未被直接捕获，全程不声称“直接观测到 exit=0”**；manifest/RM 日志中的 `exit=NOT_CAPTURED` 为事实，本审计不回填、不伪造。

## 1. 运行登记核对 — PASS（一致）

`gateA_manifest.json` / `phase1_profile_rm.log` / `SEAL_48H_LEDGER.md` §2.1 / `checkpoints/seal_48h_checkpoint.json` / 两份 stdout 终态 JSON 逐项交叉一致：

| 项 | fused_r1 | two_pass_r1 |
|---|---|---|
| PID | 23416 | 32752 |
| elapsed | 105.7 s | 107.0 s |
| mode / L / S / batch | fused / 64 / 2 / 1 | two_pass / 64 / 2 / 1 |
| fp_fusion | `"0"` | `"0"` |
| exit | **NOT_CAPTURED**（未直接捕获） | **NOT_CAPTURED** |
| stage_status / missing / finite / state | available / [] / true / 24 | available / [] / true / 24 |
| peak load / profile (MiB) | 1028.77 / 820.32 | 1028.77 / 820.32 |

- orchestrator PID=42956、fp_fusion=0、analyzers_exit=0/0（manifest 与分析日志一致）。
- 源码 `profile_model_decode.py` L88–89 对 `TRITON_DEFAULT_FP_FUSION!=0` 直接 `RuntimeError`，成功落盘即证明执行时为 0；`fp_fusion` 在 meta×2/sidecar×2/manifest 全为 `"0"`。

## 2. 记录缺口判定（重点）— 非阻塞；不影响 Gate A 有效性；不构成禁止的 N/A 沿用

- 缺口如实存在：orchestrator 误把 RM 日志/manifest 写到 `$root\results\end_to_end`（应为 `$wd\results\end_to_end`），导致 START/END 实时戳与子进程 exit 未直接捕获；START/END 由产物 mtime 恢复、时长由秒表、exit 推断而非直读。`gateA_manifest.json`(`exit="NOT_CAPTURED"`,`logging_gap`)、`phase1_profile_rm.log`（NOTE 行）、checkpoint `failed_attempts` 均已披露，**无伪造值**。
- **不影响有效性的证据链**（Gate A 为短 Smoke：L64/S2、synthetic token、仅验 stage-marker 可识别性，非性能/数值结论实验）：
  - 两份 stdout 均打印完整终态 JSON 到 `main()` 末尾（finite=true、state_count=24、stage_status=available、含 peak 值）；
  - 两份 trace 完整落盘且可解析（23029 / 23269 个 traceEvents），meta/sidecar mtime 与 START/END 恢复戳自洽（trace 06:42:46 / meta 06:42:54；trace 06:44:29 / meta 06:44:41）；
  - 两个分析命令 exit=0/0，stderr 为空，stdout 解析成功且与落盘 `gateA_summary.json` / compare 结果一致；
  - checkpoint `abort_conditions`（nonzero exit / Traceback / OOM / non-finite / state!=24 / rel_logits>5% / 双缺 / 冻结 hash 变化 / peak>3600MiB）无一触发。
- 缺口性质：属**可观测性/记录完备性缺陷**，非运行失败证据。对 CA 实现层结论为 N/A（见 `round2_ca.md` §4）；对 RM 运行时层则**登记并判为非阻塞**，但明确排除“直接观测 exit=0”的宣称。
- **N/A 沿用判定**：本短跑的 N/A 模式须满足 R1 RM §5 五项登记“缺一不可”，而本跑 exit 一项为 `NOT_CAPTURED`，故**不授予裸 N/A**，改以“PASS（含已披露缺口）”结论，避免用 N/A 掩盖缺口。**该缺口不得以任何形式沿用到正式 T3/T4/T5**：正式 T3 必须完整 RM（逐跑 PID/START–END/直接 exit/显存/温度/util/残留 + 产物哈希前后对比），且须先修复 orchestrator 路径使 exit 被直接捕获。

## 3. 异常扫描与产物完整性 — PASS

- `gateA_fused_r1.err.log` / `gateA_two_pass_r1.err.log` 仅各 2 行 USDT kineto `profiler_start`/`profiler_stop`；全 `logs/48h/gateA_*.err.log` grep `Traceback|OutOfMemory|CUDA out of memory|OOM|NativeCommandError|Error|Killed|Exception` **零命中**。`gateA_compare.err.log`、`gateA_summary.err.log` 为空（0 行）。
- 产物存在且可解析（大小 / mtime UTC+08:00）：

| 文件 | 大小 (B) | mtime |
|---|---|---|
| gateA_fused_r1.trace.json | 7,461,560 (7.46 MB) | 06:42:46 |
| gateA_two_pass_r1.trace.json | 7,542,196 (7.54 MB) | 06:44:29 |
| gateA_fused_r1_meta.json / sidecar.json | 7,654 / 492,814 | 06:42:54 |
| gateA_two_pass_r1_meta.json / sidecar.json | 7,735 / 492,820 | 06:44:42 |
| gateA_summary.json | 2,187 | 06:44:47 |
| phase1_correctness_state_snapshot.json | 5,361 | 06:44:48 |

- `ConvertFrom-Json` 全部 PARSE_OK（含两份 trace）。compare：`max_abs_diff=0.0`、`rel_logits=0.0`（阈值 0.05）、`finite_ok=true`、24 层全 finite 且 shape 匹配、`correctness_pass=true`。summary：`n=2`、7 标签、6×ok + host gap derived、`all_stages_identifiable=true`。分析命令 exit=0/0。

## 4. 资源与阈值 — PASS

| 门槛 | 实测 | 阈值 | 判定 |
|---|---|---|---|
| 单次运行 | 105.7 s / 107.0 s | < 10 min (600 s) | PASS |
| 两跑合计 | 212.7 s (≈3.5 min) | < 40 min | PASS |
| peak 显存 load / profile | 1028.77 / 820.32 MiB | < 3600 MiB（总 4096） | PASS |
| 运行后 GPU | 9 MiB / 4096 MiB，49 °C，6.82 W，util 0% | ≈9/4096、低温低功耗 | PASS |
| OOM / 超时 / Traceback | 无 | 无 | PASS |

- 残留进程：`Get-CimInstance Win32_Process` 对 PID 23416/32752/42956 及越界 PID 41492/43032 全部 `NOT_RUNNING`；命令行含 `seal|triadic|profile_model_decode|analyze_profile` 的命中仅为本审计自身的 PowerShell 查询进程。**无 SEAL/实验残留进程**。R1 登记的 `D:\ccar-lab` 两 python 进程（41492/43032）属工作区之外，即便存在也不计为 SEAL 残留；本轮二者均已退出。

## 5. 冻结产物 / 原始 E7 — PASS（hash 与 mtime 未变）

与 R1 基线逐项复核实测一致：

| 文件 | SHA256 | mtime | 结果 |
|---|---|---|---|
| `T3_APPROVAL_PACKET.md` | 0CFD4850…B2D2A（全值匹配） | 06:07:06 | 未变 |
| `NEXT_PHASE_EXECUTION_TREE.md` | A54EC0D5…E9C0DEE（全值匹配） | 06:24:18 | 未变 |
| `checkpoints/original/model.safetensors` | 295ECD66…9D5（全值匹配） | 11-26 03:14:02 | 未变 |
| `results/end_to_end/e7_recomputed_stats.json`（原始 E7） | 5CB32741…0C0EF | 11-27 02:34:24 | 未变 |
| decode_check_L128/L512_S16、two_pass_frozen_E3、fused_bv16_w8_profile | 全部 MATCH | 与 R1 同 | 未变 |

- `git status --short` 改动集仍为 §10 四工具文件 + `reviews/plan_supervisor_init.md` + Gate A 预期产物/报告，无新增 kernel/state/权重或冻结产物改动（与 CA §1 一致）。

## 结论

**PASS**（Gate A 短 Smoke 运行时安全通过，含一项已披露的非阻塞记录缺口）。依据：运行登记一致、产物/exit=0/0 分析完整可解析、无 OOM/Traceback/NativeCommandError、显存与时长全在阈值内、GPU 回落低温低功耗、无 SEAL 残留进程、冻结产物与原始 E7 hash/mtime 未变。**不声称直接观测到子进程 exit=0**（manifest 明确 `NOT_CAPTURED`）；记录缺口被判为可观测性缺陷而非运行失败，故**不授予裸 N/A、亦不构成正式实验禁止的 N/A 沿用**。**允许进入 EA/DA 顺序裁定**。强制约束：正式 T3/T4/T5 必须完整 RM、先修复 orchestrator 使 exit 直捕，Gate A 的 N/A/缺口处理**不得沿用**。报告路径：`reviews/round2_rm.md`。
