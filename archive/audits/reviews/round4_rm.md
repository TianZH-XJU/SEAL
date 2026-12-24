# Round 4 — Runtime & Experiment Monitor（RM）审计报告（2/4，CA → RM → EA → DA 串行，只读）

- 角色/顺序：SEAL 主循环 RM；在 CA PASS（`reviews/round4_ca.md`）之后、EA/DA 之前完成；本报告为唯一允许写入。
- 只读声明：仅用只读命令（`nvidia-smi`、`Get-CimInstance Win32_Process`、`Get-FileHash/Get-Item`、`git status/diff/rev-parse`、递归文件枚举、`Get-Content`/`Select-String`）；**未改源码/数据/其他报告，未运行任何 GPU 实验或 benchmark，未终止进程**。
- 审计时刻：2026-11-27（UTC+08:00，约 07:03），工作目录 `D:\experiment-tzh`，HEAD=`c8c645ead4ec98d94be1a0826250f62c5380b1d1`（与 CA/台账/checkpoint 基线一致）。
- 本轮范围：无实验；主进程仅新增三份只读规划文档（`DATA_CONTRACT_FIELDS.md`、`T4_PAIRED_TPOT_PROTOCOL_DRAFT.md`、`T5A_OPTIMIZATION_PROPOSAL_SKELETON.md`，均 07:00）及此前的 `FORMAL_T3_APPROVAL_REQUEST.md`（06:53）/`SEAL_48H_LEDGER.md`（06:55）/`checkpoints/`（06:55），未启动正式 T3/T4/T5/T6。

## 1. 未授权运行扫描 — PASS

- 全仓递归 `formal_*` 命中仅 `FORMAL_T3_APPROVAL_REQUEST.md`（规划文档）；`results/end_to_end/formal_*` **不存在**，无正式结果产物。
- `results/`、`logs/`、`triadic-gdn-inference/checkpoints/` 递归核查：**无任何文件 mtime > 06:46:00**（Gate A 末产物 06:45:44 之后零新增）；最新实验产物仍为 12 个 `gateA_*`/`phase1_*`（06:42–06:45）。**无新 trace / benchmark / TPOT / 质量产物**。
- `logs/48h/` 8 文件与 R3 §1/§3 逐项一致（大小：0/5363/321/418/0/2189/321/424 B，mtime 06:42:34–06:44:48），**无长跑日志增长**。

## 2. Gate A 产物保持 — PASS（与 R3 逐项一致）

- 9 个 `gateA_*`（2 trace / 2 txt / 2 meta / 2 sidecar / 1 summary）+ `gateA_manifest.json` + `phase1_correctness_state_snapshot.json` + `phase1_profile_rm.log` 全部存在，共 12 项。
- 大小/mtime 与 `round3_rm.md` §3 完全一致：fused trace 7,461,560 B@06:42:46、two_pass trace 7,542,196 B@06:44:29、meta 7,654/7,735 B、sidecar 492,814/492,820 B、summary 2,187 B@06:44:47、snapshot 5,361 B@06:44:48、manifest 1,392 B / RM log 872 B 均@06:45:44。
- `gateA_manifest.json` 与 `phase1_profile_rm.log` 仍如实标注两跑 `exit=NOT_CAPTURED`、`logging_gap`，analyzers_exit=0/0；**未升格为“直接观测 exit=0”、未回填伪造值、未沿用 N/A**。

## 3. GPU 与进程 — PASS

- `nvidia-smi`：GPU0 RTX 3050 Ti Laptop，**9 MiB / 4096 MiB，45 °C，6 W，util 0%，P8 空闲态**（与 R3 回落态一致，低温低功耗）。唯一 GPU 上下文进程为 `ChatGPT.exe`（PID 5876，桌面应用，非 SEAL、非 `D:\ccar-lab`）。
- `Get-CimInstance Win32_Process` 关键词（python/pytest/benchmark/profile_model_decode/analyze_profile/seal/triadic/torchrun）命中仅本审计自身 PowerShell 查询进程；Gate A PID 23416/32752/42956 及越界 `D:\ccar-lab` PID 41492/43032 均不存在。**无 SEAL 残留实验进程，无越界工作区进程**。

## 4. 冻结产物与原始 E7 — PASS（hash/mtime 与 R2/R3 一致）

| 文件 | SHA256（首/尾） | mtime |
|---|---|---|
| `T3_APPROVAL_PACKET.md` | 0CFD4850…B2D2A（全值匹配） | 06:07:06 |
| `NEXT_PHASE_EXECUTION_TREE.md` | A54EC0D5…E9C0DEE（全值匹配） | 06:24:18 |
| `triadic-gdn-inference/checkpoints/original/model.safetensors` | 295ECD66…BDC1CB9BDF9D5（全值匹配） | 11-26 03:14:02 |
| `results/end_to_end/e7_recomputed_stats.json`（原始 E7） | 5CB32741…0C0EF（全值匹配） | 11-27 02:34:24 |
| `decode_check_L128_S16` / `decode_check_L512_S16` / `two_pass_frozen_E3` / `fused_bv16_w8_profile` | 全值 MATCH | 与 R2/R3 同（03:43:59 / 03:45:30 / 02:49:09 / 03:11:54） |

- `git status` 改动集与 R3 一致：Gate A 白名单 4 工具文件 + `reviews/plan_supervisor_init.md`，其余为未跟踪报告/产物/台账。`plan_supervisor_init.md` diff 仍仅 §46/§47（单 hunk、+44 行），逐条复核为“未扩权、正式 T3/T4/T5/T6 仍 BLOCKED、完整 RM 前置、N/A 不得沿用、永久边界不变”，**无新增授权、无 kernel/state/模型数学/冻结产物改动**。

## 5. 台账 / checkpoint 一致性 — PASS；CA 非阻塞观察维持非阻塞

- `checkpoints/seal_48h_checkpoint.json`（mtime 06:55）：`run_ids_used=["fused_r1","two_pass_r1"]`；`completed_runs` 两跑 PID 23416/32752、`exit=NOT_CAPTURED`、elapsed 105.7/107.0 s、stage_status=available、finite=true、state_count=24；`failed_attempts` 一条（orchestrator 路径写错）。与 `gateA_manifest.json`、`phase1_profile_rm.log`、`SEAL_48H_LEDGER.md` §2.1、`round3_rm.md` §5 逐项一致。三份新文档均未登记为已执行任务（T4 `NOT_AUTHORIZED`、T5a `CONDITIONAL_PLANNING`），无“未授权标 DONE”。
- CA §6 两项确认**仍非阻塞**：① `DATA_CONTRACT_FIELDS.md` 用中文“规划字段定义，未授权任何新实验”表达（语义明确，无英文 `PLANNING ONLY / NOT AUTHORIZED` 标注）；② checkpoint `current_phase=ROUND3_READONLY_AUDITS`、`next_task=ROUND3_CA_AUDIT` 仍滞后于 R4（R3 DA 已建议 `ROUND4_READONLY_PLANNING_T3_PENDING_PS`），台账 §1 轮次表亦未补 R3/R4 行。二者属措辞/记账滞后，不改变运行安全属性、授权边界或证据真实性；**建议主进程在本轮末（DA 后）统一更新 checkpoint 指针/轮次表并补英文标注，无需 RM 改文件**。

## 6. 48 小时循环资源上限 / 恢复点与正式 T3 前置 — PASS（保持明确，本轮未启用）

- 恢复点明确：`SEAL_48H_LEDGER.md` §3“读 checkpoint → 核 HEAD → 查进程 → 查未完成产物 → 从最近有效节点继续，不重跑已完成实验”，§5 错误与重试策略，头部“每轮结束必须更新 checkpoint 与下一任务指针”；checkpoint `window_start=2026-11-27`/`window_end_estimate=2026-11-29`、`head`/`remote_head` 一致、`ahead_behind=[0,0]`、`abort_conditions` 9 项（含 peak>3600MiB）、`permanent_boundary` 均完整。
- 正式 T3 若获批，RM 前置条款在 `FORMAL_T3_APPROVAL_REQUEST.md` §6、`DATA_CONTRACT_FIELDS.md` §5/§7、`plan_supervisor_init.md` §47.3 中齐备且未被削弱：① 修 orchestrator 路径、**直接捕获子进程 `exit=`**（禁 `NOT_CAPTURED` 沿用）；② **N/A 禁止沿用**、不升格“直接观测 exit=0”；③ 单次 >10 min / 总窗口 >40 min / 显存 >3600 MiB（含非零退出、OOM、非有限、state≠24、rel_logits>5%、trace+fallback 双丢、冻结 hash 变化）→ 报告并中止；④ UTF-8 日志 `START <mode> L<L> run=<k> pid=<pid> <iso8601>` / `END ... exit=<n> ...` 显式 `pid=`/`exit=`，逐跑登记 PID/显存/温度/util/残留/产物哈希前后对比。前置完整；本轮未启用。

## 结论

**PASS** — 只读规划轮：无未授权运行与 `formal_*` 结果产物、无新 trace/benchmark/TPOT/质量产物、无长跑日志增长；Gate A 12 项产物与 logs/48h 完整未变；GPU 9/4096 MiB、低温低功耗、util 0，无 SEAL 或越界残留进程；冻结产物与原始 E7 hash/mtime 未变；台账/checkpoint 与实况一致，CA 两项记账观察确认为非阻塞（建议主进程轮末处理）；48h 恢复点与资源上限明确，正式 T3 RM 前置条款齐备。不声称直接观测到 Gate A 子进程 `exit=0`（仍为 `NOT_CAPTURED`）；Gate A 缺口/N/A 处理不得沿用到正式 T3。**允许按序进入 EA → DA。** 报告路径：`reviews/round4_rm.md`。
