# Round 5 — Mainline Deviation Auditor（DA）审计报告（4/4，CA → RM → EA → DA 串行，只读）

- 角色/顺序：SEAL 主循环 DA；R5 第四位，在 CA PASS（`round5_ca.md`，误引修正后复审 PASS）→ RM PASS（`round5_rm.md`）→ EA `EVIDENCE_ADMISSIBLE_READONLY`（`round5_ea.md`）之后完成。本报告为 R5 唯一新增写入。
- 只读声明：仅用 `read`/`grep`/只读 `git status·rev-parse·diff` 审阅；**未改源码/数据/台账/checkpoint/其他报告，未运行 GPU 或任何 benchmark，未终止进程**。
- 实核基线：HEAD `04fec2c0c6a5ccf296ad27c3a7ecabe470cfd981`（local/remote 一致）；工作树未跟踪仅 `PROFILING_GUIDANCE_NOTES.md` + `round5_ca/rm/ea.md` + 本报告，`git diff`/`git diff --cached` 均空；无 `results/end_to_end/formal_*` 产物。
- **总裁定：正式 T3 仍 `BLOCKED_PENDING_PS_YES`（PS=NOT_YES）；用户"允许更新/继续"不构成对正式 T3 或任何 GPU 实验的授权，判否。仅保留有界的文档级 CONTINUE（见 §3 指针）。本报告不出 CONTINUE 到执行态、不出 BRANCH、不出 CLOSE。**

## 1. 正式 T3 授权状态 vs 用户"允许更新/继续" — 判否

- 状态实核：checkpoint L31–33 `current_round=4`、`current_phase=BLOCKED_PENDING_PS_YES`、`next_task=WAIT_FOR_PS_YES_THEN_ROUND5_T3`；L38 `formal_t3=BLOCKED_PENDING_PS_YES`、L49 `ps_formal_t3=NOT_YES`；台账 §2 任务 4 同为 `BLOCKED_PENDING_PS_YES`；`FORMAL_T3_APPROVAL_REQUEST.md` 标题 `PLANNING ONLY / NOT AUTHORIZED`、§7 生命周期写明须 PS YES 后方可 RM 启用与执行。
- 用户语句性质："允许更新、继续、不许停、就算阻塞用 MCP chrome-devtools 搜索指导后继续"——其内容是**授权文档更新与阻塞时继续只读检索指导**，并明确"搜索指导"这一动作，而非 `PS 明确 YES`。它既不是 §7 生命周期的"PS 任务前检查 → CA 预审 → 最小实现 → 逻辑测试 → CA diff PASS → EA SIGN_OFF → PS YES → RM 完整启用 → 执行 → DA → CA+PS 收口"任一步的签署，也不满足 §47.3 五项前置（新审批 + CA 实际 diff、完整 RM、固定协议、correctness sidecar、abort 条件）。
- 结论：**不得把"允许更新/继续"解释为对正式 T3 或任何 GPU 实验的授权**。它只放行文档级更新与只读指导检索；凡涉及 L128/L512 profile、`formal_*` 产物、T4/T5b/T6 仍须各自新决策。不得因"不许停"而把授权闸门当作已开。

## 2. R5 四审计顺位、笔记证据可采信、EA 观察是否必修 — 合规 / 非必修

- 顺位合规：CA（含误引 CHANGES_REQUIRED → 修毕复审 PASS）→ RM PASS → EA EVIDENCE_ADMISSIBLE_READONLY → 本报告 DA，四角色齐全、无倒序、无省略；三份前序报告各自只写自身文件，符合"只读多审计"约束。纯文档轮 RM 仍逐轮留痕（非 N/A 省略）。
- 证据可采信：EA 裁定笔记作为**外部官方语义指导证据**可采信，仅限只读用途——三处直引逐字准确、误引已闭环（L13 明示旧 autograd 句不得混引 2.15）、与 Gate A 实现五项映射经源码/产物核实、无性能/瓶颈/TPOT 结论、未新增实验产物。DA 同意该裁定，且 GA 产物 mtime/内容未被触碰（与 RM §1/§3 一致）。
- EA 两条非阻塞观察（L12 括号把 `profile_memory` 与 `with_stack` 并列为直引开销来源；笔记未逐字写"n=1 非独立"）：EA 明示"不影响结论"、"非本次必需改动"，CA 复审亦判括号为非直引的合理指认。**结论：不构成下一轮必须修正项，主进程无强制义务**；若执行 §3 文档更新，可顺手做措辞收紧（把括号改为仅指 `record_shapes`/`with_stack`，或补"n=1、非独立、无 CI"字样），但**严禁为修观察而把旧 `Enabling memory profiling or source attribution incurs additional profiler overhead` 句重新引回 2.15**。

## 3. 无 PS YES 下真正有用且不需新决策的更新工作（候选穷尽）

| 候选 | 裁定 | 依据与边界 |
|---|---|---|
| ① 把笔记 §3 五条提示并入 `FORMAL_T3_APPROVAL_REQUEST.md` | **允许，唯一实质文档任务** | 笔记 §3 自述"待审批时纳入"；并入现有 `NOT AUTHORIZED` 规划文档的 §4/§6 属明确文档更新，不需新决策；须保持标题/状态行、§7 生命周期、所有闸门与永久边界逐字不变，不得把"设计提示"写成"已执行/已授权"。 |
| ② 修正 EA 两条非阻塞观察 | **可选，与①合并做** | 非合规必需；若做仅措辞收紧，不恢复旧 autograd 引文，不改变任何状态/授权。 |
| ③ 台账 / checkpoint / 审计链同步 | **允许，主进程轮末执行（本 DA 不写）** | 台账 §1 补 R5 行（CA PASS／RM PASS／EA EVIDENCE_ADMISSIBLE_READONLY／DA BLOCKED）、§2 任务 4 保持 `BLOCKED_PENDING_PS_YES`；checkpoint `current_round=5`、`audit_rounds.R5`、`dirty_expected_files` 增列笔记与 `round5_*.md`，`next_task` 仍 `WAIT_FOR_PS_YES_THEN_ROUND5_T3`、`ps_formal_t3` 仍 `NOT_YES`。只记账，不升格任何任务。 |
| ④ 继续保留/新增四审计轮次 | **禁止（无新对象即空转）** | R5 已按序完成；在没有新审计对象、无新授权的前提下新开 R6/R7 属伪造进度式空转，与执行树"不无限循环"及 R4 DA §2 一致。"不许停"只约束授权范围内仍有可做工作时不空转；此处可做工作限于①③，做完后停等外部决策是合规 BLOCKED 等待。 |

- **下一任务指针（给主进程）**：①把 `PROFILING_GUIDANCE_NOTES.md` §3 五条提示并入 `FORMAL_T3_APPROVAL_REQUEST.md` §4/§6（保持 `PLANNING ONLY / NOT AUTHORIZED` 与全部闸门不变），②顺手按 EA 观察做措辞收紧（不得回引旧 autograd 句），③轮末同步台账 R5 行 + checkpoint `current_round=5`/`audit_rounds.R5`/`dirty_expected_files`（含笔记与 R5 报告）且 `next_task` 不变；完成后**无新决策的实质工作穷尽，停等 PS YES，不开 R6**。

## 4. 永久边界与 Gate A 状态；三类隐患 — 保持 / 无现存隐患

- Gate A：`DONE_GATE_A_PASS`、PS §47 `GATE_A_PASS / INCONCLUSIVE`（n=1、非独立、无 CI）未翻案；R1–R5 审计链完整、四角色按序留痕；无 `formal_*` 结果产物。
- 永久边界逐项保持：算子 1.809× 与模型 1.03×/1.026× 并列、系统 `FAIL_NO_GO`、Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 `FROZEN`、质量非劣未证、LAMBADA/RULER 未评测、已读全文=0；`exit=NOT_CAPTURED` 缺口如实保留、未升格为"直接观测 exit=0"、未沿用 N/A。
- 三类隐患检查：①"外部文档当实验数据"——笔记仅作官方语义核对，无性能/瓶颈/TPOT/speedup/CI 结论，无新产物，**无**；②"规划当进度"——五条提示标注"待审批时纳入/不构成授权"，台账与 checkpoint 未把检索标 DONE，**无**；③"旧 autograd 误引带回"——CA 已把第 12 行改为 2.15 原文、L13 明示不得混引，EA 独立核验一致，**当前无**，但合并入审批文档时须严防复发。

## 5. 恢复点（若 PS YES 真正到来）

- 触发条件：checkpoint `ps_formal_t3` 由 `NOT_YES` 经**明确 PS 决策**改为 YES（用户"继续"不算），且 §7 生命周期顺序走完。
- 重启位置：从 `FORMAL_T3_APPROVAL_REQUEST.md` §7 的"PS 任务前检查 → CA 预审"重启，新一轮（R6）**完整重走 CA→RM(完整启用，非 N/A)→EA→DA**：修 orchestrator 路径并直捕 `exit=`、纯逻辑测试、CA diff PASS、EA SIGN_OFF、PS YES、RM 完整启用（显式 `pid=`/`exit=`、abort 阈值、3600MiB 上限）→ 执行 → DA 结果审计 → CA+PS 收口。
- **不重跑 Gate A**（已 `DONE_GATE_A_PASS`）；下游 T4 须 T3 完成 + Smoke + 新审批，T5a 须机制证据 + T4 基线 + 新 PS YES，T5b/T6 各须新审批，不得搭车授权。

## 裁定与禁止清单

**BLOCKED**（正式 T3 / 任何 GPU 实验；PS 未 YES）；仅 §3 ①③ 为有界文档级 CONTINUE，不进入执行态。

禁止清单：① 不得把"允许更新/继续/不许停"当作 PS YES 或正式 T3 授权；② 不得启动任何 GPU/benchmark/`formal_*` 采集；③ 不得重跑 Gate A 或沿用 `NOT_CAPTURED`/N/A 到正式 T3；④ 不得把外部文档当实验数据、把规划/检索标进度或 DONE；⑤ 不得把旧 autograd "memory profiling overhead" 句重新引回 2.15；⑥ 不得修改永久边界、系统 FAIL/NO-GO 或任何冻结项；⑦ 不得在无新对象时新开 R6/R7 空转；⑧ 本 DA 不得写入本报告以外任何文件。

报告路径：`reviews/round5_da.md`。
