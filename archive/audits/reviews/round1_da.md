# R1 DA 审计 — Gate A 执行前独立偏离审计（48h 循环 Round 1 第 4/4，只读）

- 顺序合规：CA（`round1_ca.md`，06:36:46，PASS）→ RM（`round1_rm.md`，06:38:08，条件 PASS）→ EA（`round1_ea.md`，06:39:49，SIGN_OFF）→ **本 DA**。已按 CA→RM→EA→DA 严格顺序执行。
- 只读声明：未改源码/数据/其他报告、未运行 GPU 或 benchmark；仅用只读 shell / `gh issue view` / `git status` / 文件读取核对。本报告为唯一写入文件。
- 实核基线：`git rev-parse HEAD`=`c8c645ead4ec98d94be1a0826250f62c5380b1d1`，工作树仅 §10 四工具文件 + `plan_supervisor_init.md` modified，其余为审查记录/台账/checkpoint（无 kernel/模型/冻结产物越界）；`results/end_to_end/` 无 `gateA_*` 产物，`run_ids_used=[]`、`gate_a=AUTHORIZED_NOT_RUN`，确认 Gate A 尚未运行。

## 1. 任务依赖与授权 — PASS

- PS §46.1–46.2 `AUTHORIZATION_STILL_VALID`：YES **仅授权 Gate A**（L64/S2，fused/two_pass 各一次），未扩权；§46.2-5 的 EA SIGN_OFF 前置现由 `round1_ea.md` + `ea_gate_a_signoff.md` 满足（§46 为当时点快照，不覆写历史记录）。
- GitHub 实核：#3 `OPEN / GATE_A_AUTHORIZED`（正式 T3 未授权）；#4 `OPEN / NOT AUTHORIZED`（T4 paired TPOT，需 T3 完成+新签字）；#5 `OPEN / CONDITIONAL`（收口分支，不自动解锁）；#6 Epic（planning/governance）；#7 `planning` 标签；#8 `blocked`；#9 `blocked`。与执行树 §0/§11、台账 §2、checkpoint `task_status` 完全一致。
- 正式 T3（L128/L512）、T4/T5/T6、优化实施、benchmark/TPOT/CI、质量评测、framework/E2E8/CUDA Graph 均未误授权、未提前执行；永久边界（算子 1.809× 与模型 1.03× 并列、系统 FAIL/NO-GO、Stage7 BLOCKED_BY_ENV、Stage8 CLOSED_NO_GO、E2/E8 FROZEN、已读全文=0）不变。

## 2. 研究目标与范围 — PASS

- Gate A `purpose="stage_marker_availability"`、note 明示 "not a TPOT/bottleneck measurement"；每模式 n=1、仅 L64/S2，`instrumentation_overhead_us=None`；未把 n=1 标记检查写成瓶颈结论、TPOT 或正式 T3。
- 无重复实验：唯一 `fused_r1` / `two_pass_r1`、`gateA_` 前缀与 T2 `profile_*` 分离、执行前 glob 无同 ID 产物；无过度优化迹象：diff 恰为 4 个工具文件（+510/-77 含文档），阶段标记为默认关闭的只读 `record_function` 包裹，无 tile sweep、无 kernel 参数改动。

## 3. 证据质量 — PASS（进入 Smoke 充分；实测项仍待 R2 判定）

- 本轮逻辑测试为 `9 passed`（纯 CPU，`tests/test_profile_tool.py`）：CA 在 `round1_ca.md`（54.91s）与 `ca_gate_a_diff.md`（52.00s）两次独立重跑，EA 复核引用；执行记录步骤 4 亦有 24.77s 记录。CA DIFF PASS、RM 条件 PASS、EA SIGN_OFF、PS §46 有效，四份签署足以放行 Smoke。
- 历史归档未被误当新证据：全仓 `37 passed` 均标注为归档本地记录、远端无 CI 可验（PHASE1/T3 包、AUDIT_CLOSURE §48、多份审计）；E7 n=5 被明确定义为同一 state 轨迹相关样本、不得构造独立 bootstrap CI。`round1_*.md` 中 grep 无 `37 passed`/`n=5`/`E7` 引用，无混用。
- 边界：执行前签署**不替代事后判定**；7 阶段可识别性、sidecar/finite/state_count=24、rel_logits≤5%、trace 产物可解析、Peak<3600MiB 须由 R2 的 CA 产物复审 + DA sidecar/schema 检查 + EA SIGN_OFF + PS 再裁定确认。

## 4. 48 小时循环合规性 — PASS（3 项非阻断观察）

- 台账 `SEAL_48H_LEDGER.md`、checkpoint（round=1、phase=ROUND1_AUDIT_PRE_GATE_A、next_task=RUN_GATE_A_SMOKE、run_ids/completed_runs 为空）已建立；HEAD/remote 0/0；四审计顺序经文件 mtime 实核。
- 失败恢复与上限明确：普通错误最多 3 次有间隔重试、确定性错误先修复、重复失败关闭尝试并切分支、单任务失败不终止主循环；单跑>10min / 两跑合计>40min / Peak>3600MiB 停止；T4 最多 50 对、优化最多两轮、Branch E 有界补充诊断一次，防止无限 profile/sweep。
- 非阻断观察：(a) 台账 §3 定义统一目录 `logs/48h/` 但当前未物理创建，且与 EA 签署的 `results/end_to_end/gateA_*.log` 路径口径需统一；(b) run_id 仅规划未消费（`run_ids_used=[]`）属跑前正常态；(c) RM 检查时 `TRITON_DEFAULT_FP_FUSION` 未设置，须作为 C1 在开跑同一 shell 显式置 0。

## 5. 偏离风险 — PASS（无阻塞项）

- 未发现伪造阶段数值：`unavailable` 不补值，`host_dispatch_launch_gap` 由真实 `cpu_wall_us−cuda_event_us` 派生并标 clamped，`instrumentation_overhead_us=None` 明示未测。
- 未扩大修改范围、未改 kernel/state 语义：diff 限白名单；`S`/`conv_hist` 写入顺序、切片、qk normalize、kernel 参数逐字未变。
- 未覆盖原始产物：`gateA_` 前缀隔离、唯一 run_id、冻结 hash（T3 包/执行树/model.safetensors）三份审计实核一致。
- 执行期须强制：C1 `TRITON_DEFAULT_FP_FUSION=0`；C2 UTF-8 日志；C3 跑后比对两 meta 的 token_hash/seed/length/steps/fp_fusion/checkpoint_sha256/baseline_commit；C4 命令3/4 捕获 exit；RM 短跑 N/A 仍需登记 PID/START-END/exit/Peak/无残留；任何重跑换新 run_id 并同步命令4 sidecar 路径。

## 结论与下一步

**CONTINUE — 仅运行 Gate A（L64/S2，fused/two_pass 各一次）。** 下一步：PS 据 §43/§46 最终放行 → 按 EA 签署 4 条命令落实 C1–C4 执行 → R2 严格顺序四审计 + PS 裁定。Gate A 通过则**停止本轮 GPU 工作**，只准备正式 T3 审批材料（write-only），**不得同轮跑 L128/L512**；失败则最多一个最小 instrumentation 修复子任务、只重跑受影响 Smoke，仍失败 `DIAGNOSTIC_INCONCLUSIVE` 收口。报告路径：`reviews/round1_da.md`。
