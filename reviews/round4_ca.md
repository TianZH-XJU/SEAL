# Round 4 — Code Auditor（CA）审计报告（1/4，按 CA→RM→EA→DA 串行）

- 角色：SEAL 主循环 CA；本轮范围：R4 只读规划文档一致性与工作树/边界审计。
- 结论：**PASS**（三份只读规划文档与权威源一致，无越界，可继续 R4 RM→EA→DA）。
- 日期：2026-11-27（UTC+08:00）。唯一写入：`reviews/round4_ca.md`；未改源码/数据/其他报告，未运行 GPU。

## 1. HEAD 与工作树（无新增越界改动）

- `git rev-parse HEAD` = `c8c645ead4ec98d94be1a0826250f62c5380b1d1`，与 R3 及台账/checkpoint 基线一致，无新增提交。
- `git diff HEAD --name-status -- triadic-gdn-inference/` 仍恰为 Gate A 白名单 4 文件：`scripts/analyze_profile.py`、`scripts/profile_model_decode.py`、`src/models/triadic_gdn_decode.py`、`tests/test_profile_tool.py`；无第 5 个源码文件。
- 实审 `triadic_gdn_decode.py` diff：仅新增 `STAGE_LABELS`/`_STAGE_MARKERS`/`enable_stage_markers`/`_mark`，`record_function` 只读区间包裹原运算，state 写序、conv history、kernel 数学、dtype 均未变，marker 默认关闭；与 R3 `round3_ca.md` §1 记录一致，**无新增 kernel/state/模型数学/冻结产物改动**。
- 递归检索 `formal_*`：仅 `FORMAL_T3_APPROVAL_REQUEST.md`（规划文档），`results/end_to_end/formal_*` 不存在；未运行正式 T3/T4/T5/T6。`reviews/plan_supervisor_init.md` diff 仍仅 §46/§47，无新增授权。

## 2. 与权威源逐字一致性（执行树 §2/§5/§6、T3 审批包、DATA_CONTRACT）

| 核对项 | 三文档落点 | 权威源 | 一致 |
|---|---|---|---|
| 字段名逐字（`fp_fusion`/`mode_order`/`exit_code`/`trace_backend`/`instrumentation_overhead_us`/`host_gap_clamped`/`rel_logits`/`rel_threshold`/`state_count`） | DATA_CONTRACT §1–§7 | 树 §2、T3 包 §2/§4/§7/§9 | ✓ |
| 7 阶段标签（含 `short_convolution` 非 `short_conv`、`host_dispatch_launch_gap` 派生 + clamp） | DATA_CONTRACT §6；T5a §2 分支 | T3 包 §3、树 §4 | ✓ |
| two_pass 分母 + 5%：`rel_logits=max_abs(fused−two_pass)/max_abs(two_pass)`、`rel_threshold=0.05` | DATA_CONTRACT §4 | T3 包 §6（分母 two_pass、>5% 中止） | ✓ |
| exit 直捕 / N/A 不沿用：`exit_code` 必须直捕，`NOT_CAPTURED` 仅历史、不得沿用 | DATA_CONTRACT §2/§7 | 树 §2/§3、T3 包 §9、R3 CA §4 | ✓ |
| snapshot 计时外：独立 correctness run 且在计时区间外 | DATA_CONTRACT §4 | 树 §2、T3 包 §6 | ✓ |
| 五层不相加：CPU op/CUDA op/CUDA kernel/区间/launch 分层，`instrumentation_overhead_us` 单列，禁止跨层相加 | DATA_CONTRACT §3 | 树 §2、T3 包 §4 | ✓ |
| T4：30 paired blocks、AB/BA 随机化、CI 跨门槛最多 50 对、3–5 对 Smoke 不入统计、L128/L512×S16/S32、paired log/geo-mean/bootstrap、CUDA Event 与 CPU wall 分列、主配置预声明不择优 | T4 §1–§4 | 树 §6、§1 流程图 | ✓ |
| T5a：分支 A–E 触发/允许/禁止逐项对应；一次一瓶颈/一次一因素；最多两轮（第二轮须解释首轮+新证据）；T5b 白名单分支/FLA oracle·two_pass correctness/停止回滚；T6 新审批不复用 T4 样本 | T5a §1–§4 | 树 §5、§7、§8 | ✓ |

## 3. PLANNING ONLY / NOT AUTHORIZED 状态

- T4 标题与状态行明确 `PLANNING ONLY / NOT AUTHORIZED`、"草案，未授权，不得执行"，§5 末句"本草案不授权任何 GPU 运行、样本采集、bootstrap 或 CI 计算"；前置"正式 T3 完成且获新 PS YES"。
- T5a 标题与状态行明确 `CONDITIONAL PLANNING / NOT AUTHORIZED`、"骨架，未授权"，§5 末句"本骨架不授权任何优化实施"；前置"T3 明确机制 + T4 基线完成 + 新 PS YES"。
- DATA_CONTRACT 状态行"规划字段定义，未授权任何新实验"——语义等同 PLANNING/NOT AUTHORIZED，未写成进度或授权。三文档均为条件规划，未声称已执行/已获批；台账 §35 将 T4 列为 `NOT_AUTHORIZED`，R3 DA 将 T5a 列为 `CONDITIONAL_PLANNING`、T5b `NOT_AUTHORIZED`，无冲突。

## 4. 永久边界保持

- 三文档（T4 §5、T5a §5）与台账/checkpoint 一致保持：算子 **1.809×** 与模型 **1.03×** 并列、系统 FAIL/NO-GO、Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 冻结、LAMBADA/RULER 未评测、质量非劣未证、已读全文=0。
- T4 §5 明言 E7 1.03265×/1.02638× 仅为 n=5 相关样本历史观察、不得构造独立 bootstrap CI；算子与模型 TPOT 并列。T5a §3"局部 microbench 加速 ≠ 模型 TPOT 提升；不得提前写正向系统结论"，未翻案 NO-GO。checkpoint `formal_t3=NOT_AUTHORIZED`、`stage7/stage8` 不变。

## 5. 越界 / 伪造 / 覆盖 / 规划当授权风险

- 越界：无。三文档均为只读规划，工作树源码改动仍限白名单 4 文件；无新增内核/state/冻结产物改动；PS 文档未新增授权。
- 伪造：无。字段定义要求 trace 实际写出才标 `torch_structured`、overhead 未测则 `null`、阶段缺失保留 `unavailable`/`aggregate`/`unknown` 不插补；未伪造观测值或升格 `exit=NOT_CAPTURED`。
- 覆盖：无。所有产物仍唯一 `run_id`、`gateA_`/`formal_` 前缀分离，原始产物未改写。
- 规划当授权：无。三文档通篇 NOT AUTHORIZED、前置新审批齐全，未把骨架/草案写成优化实施许可；无 `formal_*` GPU 产物。

## 6. 非阻塞观察（不影响 PASS）

1. `DATA_CONTRACT_FIELDS.md` 未使用英文原词组 `PLANNING ONLY / NOT AUTHORIZED`，而用中文"规划字段定义，未授权任何新实验"表达；语义明确无歧义，不构成 CHANGES_REQUIRED。如需三文档措辞完全统一可由主进程补英文标注。
2. checkpoint `current_phase=ROUND3_READONLY_AUDITS`、`next_task=ROUND3_CA_AUDIT` 尚未同步到 R4（R3 DA 已建议 `ROUND4_READONLY_PLANNING_T3_PENDING_PS`）；属记账滞后，非越权或伪造。

## 7. 结论

**PASS** — 三份新增只读规划文档与 `NEXT_PHASE_EXECUTION_TREE.md` §2/§5/§6、`T3_APPROVAL_PACKET.md`、`DATA_CONTRACT_FIELDS.md` 来源逐字一致；PLANNING/NOT AUTHORIZED 与永久边界保持；工作树无越界改动、无 `formal_*` 产物。可继续 R4 RM → EA → DA 串行审计。
