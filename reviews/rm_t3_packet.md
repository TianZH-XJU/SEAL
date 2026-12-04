# RM 审查报告 —— T3 审批包 §9 监视计划（PLANNING ONLY）

- **角色**：运行监视智能体（RM），只读；本报告为唯一新建文件，未改源码/数据/日志/其他报告。
- **审查对象**：`D:\experiment-tzh\T3_APPROVAL_PACKET.md`（7,602 B，mtime 2026-11-27 06:04:42 +08:00），重点 §9「RM 阈值（本包仅计划）」，交叉 §2/§6/§7/§8/§11/§12。
- **设计判定**：**DESIGN PASS（条件通过）** —— §9 要求项逐条齐备且阈值可执行；下列 4 项为「正式启用前须落实」的细化项，不改变设计结论。
- **本轮判定**：**RM = N/A** —— PLANNING ONLY / NOT AUTHORIZED（§3、§12 `PENDING_PS_REVIEW`），本轮无 GPU、无实验、无进程、无日志增长。

## 1. 本轮 N/A 取证

| 项 | 实测 |
|---|---|
| 进程 / GPU | `python / pytest / benchmark / nvidia-smi` 进程 0 命中；GPU **9 MiB / 4096 MiB、util 0%** |
| 日志增长 | 最新结果日志仍为 T2 的 `t2_smoke_analyze.log`（1,760 B，03:47:26）；`phase1_profile_rm.log` **不存在**；无结果文件 mtime 晚于审批包 06:04:42 |
| 产物 | `phase1_profile_*.trace.json`、`phase1_profile_events.json`、`phase1_profile_summary.md`、`phase1_correctness_state_snapshot.json`、`phase1_profile_metadata.json` 均不存在 |
| git | HEAD `71335e5f9e898459385cfe8beb050bc4b2e8c50b`，与包内基线一致；审批包本身为 untracked（计划文档） |

## 2. §9 要求项逐条核对

| 要求 | §9 原文 | 可执行性 | 说明 |
|---|---|---|---|
| 登记编排 PID + 每模式子 PID | 已写明 | 可执行（需细化） | §2 每 mode/L 建议 **3 次短采集**（2×2×3=12 次 profile + sidecar），仅「每模式子 PID」不足以归属每次采集；须登记每次运行的子 PID（见 §3-a） |
| 统一日志路径 | `results/end_to_end/phase1_profile_rm.log` | 可执行 | 路径明确、未与 T2 日志混用；当前尚未生成（计划态） |
| START/END 格式 | `START/END <mode> L<L> exit=<n> <iso8601>` | 可执行（需细化） | 含 mode/L/exit/ISO8601，满足配对与退出码判定；缺 PID 与 repeat/run id，无法区分同一 mode/L 的 3 次采集（见 §3-a） |
| 单次采集 >10 min | 已写明 | 可执行 | 阈值明确；需以 START→END 计时，不改变 |
| 总计 >40 min | 已写明 | 可执行（需定义窗口） | 建议定义为正式采集首 START→末 END，**不含 Gate A Smoke 与失败重试**（见 §3-c） |
| 非零退出 | `exit=<n>` | 可执行 | END 行记录退出码；`exit≠0` 即告警中止 |
| OOM | 已写明 | 可执行 | 建议扫描 `CUDA out of memory / Failed to allocate / OOM`；避免把 Kineto 的 `NativeCommandError` 包装误判（见 §3-d） |
| 非有限 | 已写明 | 可执行 | §6 要求 `finite` 对 logits/S/conv_hist 同时成立；T2 stage JSON 已有 `finite=true` 先例，建议写盘 `allow_nan=False` 并显式布尔字段 |
| state≠24 | 已写明 | 可执行 | §6/§7 sidecar 含 `state_count`；T2 已实测 24；缺字段须标 unavailable 而非 PASS |
| 显存 >3600 MiB | 已写明 | 可执行 | 阈值明确且低于 4GB；T2 `peak_memory_mb≈1029.786` 证明字段可获取 |
| Gate A Smoke 可 N/A + 理由 | 已写明 | 可执行 | 与 §12 一致（PS 若 YES 仅授权 L64/S2 Gate A）；T2 Smoke 已有 N/A+理由先例（`reviews/rm_t2_smoke.md`） |
| 正式采集必须 RM | 已写明 | 可执行 | §9 末句与 §11 RM 行、§12「再次签署并启用 RM」三处一致，不存在 N/A 漏洞 |

**结论**：用户指定核对的 8 类项（PID/日志格式、单次/总时长、退出/OOM/非有限/state、显存、Smoke N/A、正式强制 RM）全部存在且可执行 → **DESIGN PASS**。

## 3. 启用前须落实的细化项（非阻断设计）

1. **a. per-run 标识**：START/END 增加 `pid=<n> run=<idx>`（idx 为同 mode/L 的第 1–3 次采集），并在运行登记中列出 12 次采集 + sidecar 的子 PID，避免 3 次短采集的超时/退出无法归属。
2. **b. 与 §8 对齐**：§8 的 `rel_logits>5%`、`trace 与 fallback 均丢失`、`冻结 hash 变化` 未列入 §9 告警清单；RM 至少「记录并报告」，或由 §11 明确移交 DA/CA，避免出现中止条件无人监视。
3. **c. 窗口定义**：明确「总计 >40 min」的起止与是否含 Gate A / 重试；ISO8601 固定 `+08:00` 或 UTC，避免跨日/时区歧义。
4. **d. 编码与信息项白名单**：统一 UTF-8 无 BOM 写日志（T2 日志为 UTF-16LE + BOM）；把 Kineto USDT `profiler_start/stop` 及其 PowerShell `NativeCommandError` 包装列为信息项，不计入错误计数。

## 4. 结论

**DESIGN PASS（条件通过）**；本轮 **RM = N/A**（PLANNING ONLY、无 GPU/进程/日志增长），无告警触发、无需中止。正式 T3 采集启用 RM 前须落实 §3 的 a–d 四项；Gate A Smoke 可按 §9 标 N/A 并写明理由。历史 E3–E9 长跑 RM 报告结论仍有效，本轮未改动。
