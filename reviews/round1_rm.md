# R1 RM 审计 — Gate A 执行前运行时预检（48h 循环 Round 1 第 2/4 审计，只读）

- 顺序：CA（`reviews/round1_ca.md`，2026-11-27 06:36:46，结论 PASS）之后、EA 之前执行。本审计**只读**：未修改源码/数据/其他报告，未启动任何 GPU 实验或 benchmark；仅运行只读系统命令（nvidia-smi、Get-CimInstance Win32_Process、git status、Get-FileHash/Get-Item）。本文件为唯一写入。
- 审计时刻：2026-11-27（UTC+08:00），工作目录 `D:\experiment-tzh`。
- 基线背景：`checkpoints/seal_48h_checkpoint.json` 显示 `current_round=1`、`current_phase=ROUND1_AUDIT_PRE_GATE_A`、`task_status.gate_a=AUTHORIZED_NOT_RUN`、`run_ids_used=[]`、`completed_runs=[]`；`reviews/gate_a_execution_record.md` / `ca_gate_a_diff.md` / `ea_gate_a_signoff.md` 均为本轮 CA 之前的**规划/设计记录**，非实际执行记录。

## 1. GPU 状态 — PASS
`nvidia-smi --query-gpu=...` 与 `--query-compute-apps=...` 实核：

| 项 | 实测 | 期望/阈值 | 判定 |
|---|---|---|---|
| 显卡 | NVIDIA GeForce RTX 3050 Ti Laptop GPU | 单卡 | OK |
| 显存占用 / 容量 | **9 MiB / 4096 MiB** | ≈9 / 4096 | PASS |
| GPU utilization | 0 % | ≈0 | PASS |
| 温度 | 49 °C | 正常 | PASS |
| 功耗 | 6.82 W（power limit N/A） | 空闲 | PASS |
| compute-apps | 仅 `ChatGPT.exe` PID 5876，used_memory=`[N/A]`（Windows 桌面应用，非实验） | 无实验进程 | PASS |

结论：无其他进程占用 GPU，无残留显存。Gate A 显存上限 3600 MiB 相对 4096 MiB 总容量有 496 MiB 余量，需在执行中实测 Peak。

## 2. 进程 — PASS（无本工作区残留）
`Get-CimInstance Win32_Process` 检索 python / pytest / benchmark / nvidia-smi：

- PID 41492 `D:\ccar-lab\.venv\Scripts\python.exe D:\ccar-lab\tests\ccar_phase3_data.py`
- PID 43032 `C:\Users\zyc\AppData\Local\Programs\Python\Python311\python.exe D:\ccar-lab\tests\ccar_phase3_data.py`
- PID 42116 `C:\Users\zyc\miniconda3\envs\exp\python.exe -c "import torch; ..."`（本审计自身的瞬时探测进程，已退出）

上述两个 `ccar_phase3_data.py` 进程属于**工作区之外**的 `D:\ccar-lab` 项目，未出现在 nvidia-smi compute-apps、不占用 GPU，与本实验无关，判为越界但非阻塞；RM 仅登记，不终止。**未发现**命令行含 `triadic-gdn-inference` / `pytest` / `profile_model_decode` / `analyze_profile` 的残留实验进程（唯一命中为审计自身的 PowerShell 查询进程）。

## 3. 环境 — 条件 PASS（1 项强制前置）
| 项 | 实测 |
|---|---|
| Python | 3.12.16（`C:\Users\zyc\miniconda3\envs\exp\python.exe`，`sys.executable` 实核） |
| torch | 2.14.1+cu130 |
| CUDA | `torch.cuda.is_available()=True`，`device_count=1` |
| CUDA_VISIBLE_DEVICES | 未设置（None），单卡可见，无屏蔽 |
| **TRITON_DEFAULT_FP_FUSION** | **未设置（进程环境 None；User/Machine 持久化亦为空）** |
| 工作目录 | `D:\experiment-tzh` |

**告警（强制前置条件）**：Gate A 启动前必须在同一 shell 中显式设置 `TRITON_DEFAULT_FP_FUSION=0` 并随命令记录；当前为空，不满足“Gate A 前须显式设为 0”。此项若未落实即视为环境预检 FAIL / 禁止开跑。

## 4. 冻结产物与日志基线 — 已记录，未变更
SHA256（大写）与 mtime（2026-11-27 为当日）：

| 文件 | SHA256 | mtime |
|---|---|---|
| `checkpoints/seal_48h_checkpoint.json` | `4D8AE9C360950049A055B52DE225B32B09412A9F9B64FB0BAFE947760465E869` | 11-27 06:34:12 |
| `results/end_to_end/decode_check_L128_S16.json` | `C5C60D134D2C22641689C412BE38827395A2D99FE120B655C3A6156941BDCB52` | 11-26 03:43:59 |
| `results/end_to_end/decode_check_L128_S16_corrected.json` | `314FA2D8E30C3837CBC325BEBE4F1D00F57DA133493CBCBAC60714CE2EC8C12D` | 11-26 05:49:59 |
| `results/end_to_end/decode_check_L16_S4.json` | `78868D9E3FCB0A06E30ED1F98D62D73E9034514FB353B8898FD3304F30B00F7C` | 11-26 03:31:53 |
| `results/end_to_end/decode_check_L512_S16.json` | `2BE1CC7C63EB2774C8FDECC6EBF1E9B61D5477EEB286380AC62656B209760A3D` | 11-26 03:45:30 |
| `results/end_to_end/decode_check_L512_S16_corrected.json` | `EC0CED5836CEF7FCCBB0AAF7F72AB030F6506DB22837B2F0BCB778740480F768` | 11-26 05:49:59 |
| `results/end_to_end/e7_recomputed_stats.json` | `5CB32741826956AF42C5F6A1862A70058E985B96B8990504A2B300D7F6B0C0EF` | 11-27 02:34:24 |
| `results/microbench/two_pass_frozen_E3.json` | `AE3D87090E0107830D5B650DF27338CDCD1944DF4B7DC0A0CD2CC8C8FA0A9973` | 11-26 02:49:09 |
| `results/microbench/fused_bv16_w8_profile.json` | `D03DF51E0D9F81DE30EFB71618672888AE5457860116BA44D225754E37D09F88` | 11-26 03:11:54 |

日志基线（大小 / mtime）：
- `results/t2_smoke_analyze.log` 1760 B / 11-27 03:47:26
- `results/t2_smoke_fused.log` 1870 B / 11-27 03:46:28
- `results/t2_smoke_two_pass.log` 1876 B / 11-27 03:47:24
- `results/e7_formal.log` 9358 B / 11-26 03:45:32

本轮新增产物检查：`reviews/` 下本轮仅有 `round1_ca.md`（06:36:46）与本文件；`results/end_to_end/` 下 **无** `gateA_*` 文件、`无 phase1_profile_rm.log`、`无 phase1_correctness_state_snapshot.json`。`results/end_to_end/` 现有 `profile_fused_L128.*` / `profile_two_pass_L128.*` / `profile_t2_summary.json` 均为 T2（3:46–3:47）产物，非 Gate A。

## 5. 风险判定
- 硬件/数据安全风险：**无阻塞项**。GPU 空闲、无残留进程、冻结产物与日志基线完整、无 gateA_* 产物被提前写入；CA 已 PASS，Gate A 授权仍有效（PS §43/§46、checkpoint `AUTHORIZED_NOT_RUN`）。唯一告警为 §3 的 `TRITON_DEFAULT_FP_FUSION` 未显式置 0 —— 属**执行前置条件**，落实后不构成风险。
- **Gate A 短跑 RM 可 N/A**（依 gate_a_execution_record.md §43.3 / checkpoint 约定），但必须登记：`PID`、`START–END`（时间戳）、`exit code`、`Peak 显存（MiB）`、`无残留进程`五项，缺一不可；N/A 需写明理由（短跑、L64/S2、synthetic token、非数值结论实验）。
- **正式 T3 必须完整 RM**（逐跑 PID/时间/exit/显存/温度/util/残留 + 产物哈希前后对比），**Gate A 的 N/A 不得沿用到 T3/T4/T5**。

## 6. 上限与告警项
- 单次运行 **> 10 min** → 立即停止并上报。
- Gate A 两跑（fused/two_pass）合计 **> 40 min** → 立即停止并上报。
- 显存 Peak **> 3600 MiB** → 立即停止（同时对照 checkpoint abort condition `peak>3600MiB`）。
- 其他 abort（沿用 checkpoint）：nonzero exit / Traceback / CUDA OOM / non-finite / `state_count!=24` / `rel_logits>5%` / trace+fallback 双缺 / 冻结 hash 变化。
- 告警（非阻塞）：(a) `TRITON_DEFAULT_FP_FUSION` 未设置，开跑前必须显式 `=0`；(b) `D:\ccar-lab` 两个 python 进程越界存在，登记但不清理；(c) 若 EA 显式传的唯一 run_id（如 `fused_r1`/`two_pass_r1`）与既有 `run_ids_used=[]` 冲突，须先更新台账。

## 结论
**环境预检 = 条件 PASS**（硬件/进程/产物基线 PASS；强制前置：Gate A 前显式 `TRITON_DEFAULT_FP_FUSION=0`，否则 FAIL 不得开跑）。**允许进入 Gate A**（在 CA PASS + 该前置落实 + EA 签署命令与阈值之后）。**RM 模式：Gate A 短跑 = N/A（须登记 PID/START-END/exit/Peak 显存/无残留）；正式 T3 = 完整 RM，N/A 不得沿用。** 报告路径：`reviews/round1_rm.md`。
