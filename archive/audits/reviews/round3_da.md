# Round 3 — Mainline Deviation Auditor（DA）审计报告（4/4，CA → RM → EA → DA 串行，只读）

- 角色/顺序：SEAL 主循环 DA；在 CA PASS（`round3_ca.md`）→ RM PASS（`round3_rm.md`）→ EA `DESIGN_READY_PENDING_PS`（`round3_ea.md`）之后完成。本报告为 R3 唯一新增写入。
- 只读声明：仅用 `git rev-parse/status`、`Get-ChildItem`、逐行读取、`Select-String`；**未改源码/数据/台账/checkpoint/其他报告，未运行 GPU 或任何 benchmark**。
- 实核基线：HEAD=`c8c645ead4ec98d94be1a0826250f62c5380b1d1`；工作树改动仍为 Gate A 白名单 4 文件 + `reviews/plan_supervisor_init.md`，其余为未跟踪审计/台账/Gate A 产物；递归 `formal_*` 仅命中规划文档 `FORMAL_T3_APPROVAL_REQUEST.md`，`results/end_to_end/formal_*` 不存在。无越界、无伪造执行。

## 1. 正式 T3：设计合格但无 PS YES → 必须继续 BLOCKED（裁定保留 BLOCKED）

- EA 结论为 `DESIGN_READY_PENDING_PS`，不是 `APPROVED`；申请文档标题/§1/§8 通篇 `PLANNING ONLY / NOT AUTHORIZED / 仅申请不得执行`，§53 生命周期明文 `PS YES → RM 启用` 为放行前置。当前 checkpoint `formal_t3=NOT_AUTHORIZED`、`formal_t3_approval=BLOCKED`，PS §47.2 明列正式 T3 一律仍 BLOCKED 且 §43/§46 的 YES 仅限 Gate A、不扩权。
- PS §47.1 `GATE_A_PASS / INCONCLUSIVE` 仅表示“可申请正式 T3”，不代表 T3 已完成、不代表瓶颈已确认、不代表系统 FAIL/NO-GO 可翻转；§47.3 缺一不可前置为：新审批 + 新 CA 实际 diff、完整 RM（直捕 exit、N/A 禁用）、固定协议、correctness sidecar、abort 条件；§47.5 下一允许步骤仅为“准备审批材料并重新发起审批（CA diff + 完整 RM + EA + DA + PS）”。
- 结论：**不得执行任何 GPU 采集（L128/L512 正式 T3 禁止）**。允许把 `FORMAL_T3_APPROVAL_REQUEST.md` 作为**待批材料**原样保留（台账任务 3 可记 `DONE_PREP`，仅指材料准备完成），但不得将其升格为授权或进度。`exit=NOT_CAPTURED` 缺口与 N/A 处理不得沿用到正式实验。

## 2. 等待授权期间的允许/禁止工作（逐项裁定四候选）

**允许（只读/规划，满足前置，不构成执行授权）**：
1. 统一数据合同字段清单 — 允许。据执行树 §2 逐字整理 schema_version/run_id/UTC/commit/dirty/环境指纹/checkpoint+tokenizer hash/mode/context/steps/batch/dtype/fp_fusion/seed/token hash/mode_order/reset+prefill/PID/exit/trace backend/instrumentation/correctness/分层时间/`abort_reason`/异常重试/显存峰值口径；落实 EA 非阻塞观察 #2，供后续 DA 逐字核验。仅文档产出。
2. T4 优化前 paired TPOT **协议草案** — 允许（仅草案）：30 blocks、AB/BA 随机化 seed、CI 跨门槛最多扩至 50、3–5 对 Smoke 不入统计、预注册主配置与多重比较、bootstrap CI。前置 T3 完成 + Smoke + 新 CA/EA/PS；草案不得预置任何样本/结果。
3. T5a 条件优化提案**骨架** — 允许（仅骨架）：分支 A–E、可证伪假设、观测事实/目标 stage/不确定性、代码白名单/不变量/回滚、分层验收、成本与 abort、公平比较、最多两轮。前置 T3 机制明确 + T4 基线；骨架状态保持 `CONDITIONAL_PLANNING`，不得定稿为可实施方案。
4. 台账/checkpoint/审计链维护 — 允许，由主进程轮末执行（本 DA 不写）：R3 四审计落痕；`gate_a_post_review` 由 `PENDING` 同步为 `DONE`（CA §6 观察）；`dirty_expected_files` 补列 `FORMAL_T3_APPROVAL_REQUEST.md` 与 R1/R2/R3 报告；`Issue #3` 标 `GATE_A_PASS_FORMAL_T3_PENDING_APPROVAL` 保持 OPEN；不改任何 `formal_*` 状态值。

**必须等待 T3 机制证据或新审批（禁止）**：正式 T3 GPU profile；T4 实际 paired TPOT 采集（含 Smoke 跑）；T5a 由骨架升格为已批准提案（无机制证据时分支不得选定）；T5b 实施/局部实验、T6 复测；benchmark/TPOT/质量/bootstrap/CI 实际运行；kernel/math/state 语义改动；框架/E2E8/CUDA Graph 解禁。

## 3. 偏离风险（四项逐项封堵）

- **规划写成进度**：禁止。checkpoint 保持 `formal_t3=NOT_AUTHORIZED`、`formal_t3_approval=BLOCKED`、`t4/t5b/t6=NOT_AUTHORIZED`；不得出现 `formal_*` 结果产物，不得把“材料 DONE_PREP”写成“审批通过/T3 完成”。
- **T5a 骨架当优化授权**：禁止。执行树 §7 明确 T5a=CONDITIONAL PLANNING、只写提案不改代码；完成骨架 ≠ PS YES，不改代码白名单、不动归档基线。
- **提前构造 T4 样本**：禁止。30 paired blocks / AB/BA / Smoke 3–5 对不得预先生成、伪造或提前跑 harness；统计单位必须真实独立、reset+prefill、不共享 state 轨迹，不得用 n=1 或合成点冒充。
- **Gate A n=1 当瓶颈证据**：禁止。PS §47.1 性能维度 `INCONCLUSIVE`；Gate A `purpose=stage_marker_availability`、`independent=false`、无 bootstrap/CI、`overhead=null`、`host_gap` 含 profiler 插桩；recurrent 占比保持 `UNCONFIRMED`。不得据 host gap 或单次差异推断瓶颈、speedup 或门槛翻转。

## 4. 48 小时循环合规 — R1–R3 四审计按序留痕（PASS）

- mtime 实核严格递增：R1 CA 06:36:46 → RM 06:38:08 → EA 06:39:49 → DA 06:40:54；R2 CA 06:47:53 → RM 06:49:20 → EA 06:51:33 → DA 06:52:50；R3 CA 06:56:11 → RM 06:57:26 → EA 06:58:29 → 本报告。无倒序、无角色省略、无越权。
- 执行树 §2 要求 CA/EA/DA/PS/RM 每任务留痕、不适用写 N/A + 理由；纯文档/只读轮 RM 可 N/A + 理由，但**不得省略四审计链**。若下一轮仍为只读规划轮，仍需完整 CA→RM→EA→DA 顺序留痕（RM 可记述无运行态）；本 DA 不构成对后续轮的预签。

## 5. 穷尽与停止 — 建议明确上报 BLOCKED，禁止无限空转

- 执行树 §0 目的“不因瓶颈不明或收益不显著而无限循环”，Branch E 有界补充诊断一次、优化最多两轮、T4 扩样上限 50 对，均体现有界原则。
- 本轮四候选规划物料产出后，若继续推进必须依赖用户/PS 新决策（PS YES + 新 CA diff + 完整 RM + EA + DA），DA 建议主进程**明确报告 BLOCKED 依赖并停止新增轮次**：保留待批材料、冻结台账状态、不再伪造进度或重复空转审计。仅在新授权到达时按 §53 生命周期重启。

## 裁定

**BLOCKED**（执行主线：正式 T3 设计合格但无 PS YES，继续 BLOCKED、不得 GPU 采集；保留申请为待批材料）。下一任务指针：`next_task → ROUND4_READONLY_PLANNING_T3_PENDING_PS`（仅当 §2 四候选尚未穷尽；产出即止）；`formal_t3` 执行指针保持 `BLOCKED_PENDING_PS_YES`；物料穷尽后 → 上报 BLOCKED 依赖并停止轮次（不 CLOSE，不 BRANCH）。

**可做清单**：统一数据合同字段清单（逐字版）；T4 paired TPOT 协议草案（30 blocks、AB/BA、CI 跨门槛≤50、Smoke 3–5 对不入统计）；T5a 骨架（分支 A–E、可证伪假设、最多两轮）；台账/checkpoint/审计链维护（为主进程轮末动作，DA 仅写本报告）。

**禁止清单**：正式 T3/T4/T5b/T6 执行与任何 GPU 采集；把申请/骨架/草案写成授权或进度；提前构造或伪造 T4 样本；把 Gate A n=1 当瓶颈证据；benchmark/TPOT/质量/bootstrap/CI 实跑；kernel/math/state 语义改动；框架/E2E8/CUDA Graph 解禁；伪造 exit 或沿用 N/A；覆盖原始产物或翻转永久边界（1.809×/1.03× 并列、系统 FAIL/NO-GO、Stage7/8、E2/E8 冻结、LAMBADA/RULER 未评测、已读全文=0）。

报告路径：`reviews/round3_da.md`。
