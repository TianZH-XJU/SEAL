# Round 3 — Runtime & Experiment Monitor（RM）审计报告（2/4，CA → RM → EA → DA 串行，只读）

- 角色/顺序：SEAL 主循环 RM；在 CA PASS（`reviews/round3_ca.md`）之后、EA/DA 之前完成；本报告为唯一允许写入。
- 只读声明：仅用只读命令（nvidia-smi、Win32_Process、Get-FileHash/Get-Item、git、Select-String、逐行读取）；**未改源码/数据/其他报告，未运行任何 GPU 实验或 benchmark，未终止进程**。
- 审计时刻：2026-11-27（UTC+08:00，约 06:56），工作目录 `D:\experiment-tzh`，HEAD=`c8c645ead4ec98d94be1a0826250f62c5380b1d1`（与 CA/台账/checkpoint 一致）。
- 本轮范围：Gate A 已完成；主进程只写规划材料、更新台账/checkpoint 与 Issue #3 评论，未启动正式 T3/T4/T5/T6。

## 1. 未授权运行扫描 — PASS

- 全仓递归 `formal_*` 命中仅 `FORMAL_T3_APPROVAL_REQUEST.md`（规划文档，非结果产物）；`results/end_to_end/formal_*` **不存在**。
- `results/` 下最新实验产物 mtime 全部 ≤ `06:45:44`（Gate A 时段）；晚于此的只有台账/审批申请/审计报告（06:49–06:56）。**无新 trace / benchmark / TPOT 产物**。
- `logs/48h/` 8 个文件大小与 mtime 与 R2 一致（≤06:44:48），**无长跑日志增长**。

## 2. 进程与 GPU — PASS

- `nvidia-smi`：GPU0 RTX 3050 Ti Laptop，**9 MiB / 4096 MiB，46 °C，6.67 W，util 0 %**（空闲低温低功耗，与 R2 回落态一致）。
- `Get-CimInstance Win32_Process` 关键词（python/pytest/benchmark/profile_model_decode/analyze_profile/seal/triadic）命中仅本审计自身 PowerShell 查询进程；原 Gate A PID 23416/32752/42956 及越界 `D:\ccar-lab` 进程均不存在。**无 SEAL 残留实验进程，无越界进程**。

## 3. Gate A 产物保持 — PASS

- 9 个 `gateA_*`（2 trace / 2 txt / 2 meta / 2 sidecar / 1 summary）+ `gateA_manifest.json` + `phase1_correctness_state_snapshot.json` + `phase1_profile_rm.log` 全部存在。
- 大小/mtime 与 `round2_rm.md` §3 逐项一致：fused trace 7,461,560 B@06:42:46、two_pass trace 7,542,196 B@06:44:29、meta 7,654/7,735 B、sidecar 492,814/492,820 B、summary 2,187 B@06:44:47、snapshot 5,361 B@06:44:48、manifest/RM log 1,392/872 B@06:45:44。
- `logs/48h/` 8 文件完整；两份 `*.err.log` 仅各 2 行 USDT kineto 信息，`Traceback|OOM|NativeCommandError|Error|Killed|Exception` grep **零命中**；compare/summary err 日志 0 行。
- `phase1_profile_rm.log` / `gateA_manifest.json` 仍如实标注 `exit=NOT_CAPTURED`、`logging_gap`，**未升格为“直接观测 exit=0”、未回填伪造值**。

## 4. 冻结产物与原始 E7 — PASS（hash/mtime 与 R2 一致）

| 文件 | SHA256（首/尾） | mtime |
|---|---|---|
| `T3_APPROVAL_PACKET.md` | 0CFD4850…B2D2A（全值匹配） | 06:07:06 |
| `NEXT_PHASE_EXECUTION_TREE.md` | A54EC0D5…E9C0DEE（全值匹配） | 06:24:18 |
| `triadic-gdn-inference/checkpoints/original/model.safetensors` | 295ECD66…BDC1CB9BDF9D5（全值匹配） | 11-26 03:14:02 |
| `results/end_to_end/e7_recomputed_stats.json`（原始 E7） | 5CB32741…0C0EF（全值匹配） | 11-27 02:34:24 |
| decode_check_L128/L512_S16、two_pass_frozen_E3、fused_bv16_w8_profile | 全值 MATCH | 与 R2 同 |

- `git status`：源码改动仍为 Gate A 白名单 4 文件 + `reviews/plan_supervisor_init.md`，其余为未跟踪报告/产物/台账；**无 kernel/state/模型数学/冻结产物改动**。

## 5. 台账 / checkpoint 一致性 — PASS；CA 非阻塞观察确认非阻塞

- `checkpoints/seal_48h_checkpoint.json`：`run_ids_used=["fused_r1","two_pass_r1"]`；`completed_runs` 两跑 PID 23416/32752、`exit=NOT_CAPTURED`、elapsed 105.7/107.0 s、stage_status=available、finite=true、state_count=24；`failed_attempts` 一条（orchestrator 路径写错）。与 `gateA_manifest.json`、`phase1_profile_rm.log`、台账 §2.1、`round2_rm.md` §1 逐项一致。
- `current_phase=ROUND3_READONLY_AUDITS`、`formal_t3=NOT_AUTHORIZED`，与“仅规划轮”相符。
- CA §6 两项：`gate_a_post_review="PENDING"` 的时序字面差、`dirty_expected_files` 未列入新审批申请/新报告，均属**记账/措辞层面**，不改变运行安全属性、授权边界或证据真实性，**确认为非阻塞**，不构成运行风险。

## 6. 正式 T3 的 RM 前置 — PASS（申请材料已明确）

`FORMAL_T3_APPROVAL_REQUEST.md` §1/§6 已写明：① 修 Gate A 缺陷、**直接捕获子进程 `exit=`**（禁 `NOT_CAPTURED` 沿用）；② **N/A 禁止沿用**；③ 单次 >10 min / 总窗口 >40 min / 显存 >3600 MiB（含非零退出、OOM、非有限、state≠24、rel_logits>5%、trace+fallback 双丢、冻结 hash 变化）→ 报告并中止；④ UTF-8 日志格式 `START <mode> L<L> run=<k> pid=<pid> <iso8601>` / `END ... exit=<n> ...`，显式 `pid=`/`exit=`。前置完整；本轮未启用。

## 结论

**PASS** — 只读规划轮：无未授权运行与 `formal_*` 产物、无新 trace/benchmark/TPOT、无长跑日志增长；GPU 空闲、无 SEAL/越界残留进程；Gate A 产物与 logs/48h 完整未变；冻结产物与原始 E7 hash/mtime 未变；台账/checkpoint 与实况一致，CA 记账观察非阻塞；正式 T3 RM 前置条款齐备。不声称直接观测到 Gate A 子进程 `exit=0`（仍为 `NOT_CAPTURED`）；Gate A 缺口/N/A 处理不得沿用到正式 T3。允许按序进入 EA → DA。报告路径：`reviews/round3_rm.md`。
