# SEAL 48 小时自主连续执行台账

> 启动：2026-11-27（UTC+08:00）；窗口上限约至 2026-11-29（UTC+08:00）。
> 主计划：`NEXT_PHASE_EXECUTION_TREE.md`（唯一主计划）。事实源：`RESEARCH_STATUS.md`、`PROJECT_STATUS.md`、`TASK_LOG.md`、`EXPERIMENT_LOG.md`、PS 章节。
> 本台账为主进程持久状态；每轮结束必须更新 checkpoint 与下一任务指针。不得把未授权任务标记为 DONE。

## 0. 启动基线（已核验）

| 项 | 值 |
|---|---|
| HEAD | `c8c645ead4ec98d94be1a0826250f62c5380b1d1` |
| remote main | 同 SHA，ahead/behind 0/0 |
| 工作树 | 8 个 Gate A 预期改动（4 工具文件 + 4 报告/记录），无 kernel/模型/冻结产物改动 |
| T3 审批包 SHA256 | `0CFD485054A57B1CD565D12ED63CAC554B062B21FCD124394BC0D0D3531B2D2A` |
| 执行树 SHA256 | `A54EC0D52A063E2A1E5CF6B444EFFB5950A69B7E1DA780ED79DE4E9C0DECCDEE` |
| 逻辑测试 | `python -m pytest -q tests/test_profile_tool.py` → 9 passed |
| Gate A 审计前置 | CA `DIFF PASS`（`reviews/ca_gate_a_diff.md`）；EA `SIGN_OFF`（`reviews/ea_gate_a_signoff.md`）；PS §46 `AUTHORIZATION_STILL_VALID` |

## 1. 审计轮次记录（严格 CA → RM → EA → DA 顺序）

| 轮次 | 范围 | CA | RM | EA | DA | 结论 | 下一任务 |
|---|---|---|---|---|---|---|---|
| R1 | Gate A 执行前就绪 | PASS `reviews/round1_ca.md` | 条件 PASS `reviews/round1_rm.md` | SIGN_OFF `reviews/round1_ea.md` | CONTINUE `reviews/round1_da.md` | 四审计按序完成 | 运行 Gate A Smoke |
| R2 | Gate A Smoke 后复审 | PASS `reviews/round2_ca.md` | PASS `reviews/round2_rm.md` | GATE_A_PASS `reviews/round2_ea.md` | CONTINUE `reviews/round2_da.md` | Gate A 工具链通过；仅可申请正式 T3 | PS 复签 + 准备正式 T3 审批材料（只读） |
| PS | Gate A 结果复签 | — | — | — | — | §47 GATE_A_PASS；Issue #3 更新为 GATE_A_PASS_FORMAL_T3_PENDING_APPROVAL | R3 只读审计轮 |
| R3 | 正式 T3 审批材料准备（只读） | PASS `reviews/round3_ca.md` | PASS `reviews/round3_rm.md` | DESIGN_READY_PENDING_PS `reviews/round3_ea.md` | BLOCKED `reviews/round3_da.md` | 审批申请设计合格但无 PS YES，不得执行 GPU | R4 只读规划轮 |
| R4 | 只读规划文档与收尾 | PASS `reviews/round4_ca.md` | PASS `reviews/round4_rm.md` | T4/T5a DESIGN_READY_PENDING_PS `reviews/round4_ea.md` | BLOCKED `reviews/round4_da.md` | 候选穷尽；依赖 PS/用户决策，暂停等待，不空转 | 恢复轮 R5 |
| R5 | 恢复后 chrome-devtools 指导检索与有界文档更新 | PASS（误引修正后）`reviews/round5_ca.md` | PASS `reviews/round5_rm.md` | EVIDENCE_ADMISSIBLE_READONLY `reviews/round5_ea.md` | BLOCKED + 有界文档 CONTINUE `reviews/round5_da.md` | 5 条指导并入正式 T3 申请；仍无 PS YES，不开 R6 | BLOCKED_PENDING_PS_YES |

## 2. 任务队列与状态

| 序 | 任务 | 状态 | 授权来源 | 前置 | 备注 |
|---|---|---|---|---|---|
| 1 | Gate A（L64/S2，两模式） | DONE_GATE_A_PASS | PS §43 / §46 | R1/R2 四审计 + EA GATE_A_PASS | 两模式 stage_status=available、7 标签全识别、finite、state=24、rel_logits=0.0、correctness_pass=true；见下方证据 |
| 2 | Gate A Smoke 后复审 | DONE | — | 1 完成 | R1/R2 四审计按序完成，DA CONTINUE |
| 3 | 正式 T3 审批材料 | DONE_PREP | 需新 PS | 1 通过 + PS §47 GATE_A_PASS | `FORMAL_T3_APPROVAL_REQUEST.md` 已写；只准备文档，不跑 GPU |
| 4 | 正式 T3 profile（L128/L512） | BLOCKED_PENDING_PS_YES | 需新 CA/EA/PS/RM | 3 获批 + PS §47 后新 YES | `FORMAL_T3_APPROVAL_REQUEST.md` 已备且 EA DESIGN_READY_PENDING_PS；不得与 Gate A 同轮运行 |
| 5 | T4 优化前 paired TPOT | BLOCKED_PENDING_PS_YES | 需新审批 | 4 完成 | `T4_PAIRED_TPOT_PROTOCOL_DRAFT.md` 已备且 EA DESIGN_READY_PENDING_PS；30 pairs，CI 跨门槛最多 50 |
| 6 | T5a 优化提案 | CONDITIONAL_PLANNING_DONE | 需 T3 机制 + T4 基线 + 新 PS YES | 4/5 | `T5A_OPTIMIZATION_PROPOSAL_SKELETON.md` 已备且 EA DESIGN_READY_PENDING_PS；只写提案，不改代码 |
| 7 | T5b 单机制实现+局部验证 | NOT_AUTHORIZED | 需新审批 | 6 | 最多两轮 |
| 8 | T6 优化后 paired TPOT | NOT_AUTHORIZED | 需新审批 | 7 | 不复用 T4 样本 |
| 9 | T7 研究收口 | NOT_STARTED | — | 有效 T3/T4 | 四类出口之一 |

## 2.1 Gate A 实测证据（2026-11-27，UTC+08:00）

| 项 | fused_r1 | two_pass_r1 |
|---|---|---|
| run_id / PID | `fused_r1` / 23416 | `two_pass_r1` / 32752 |
| L / S / batch / fp_fusion | 64 / 2 / 1 / 0 | 64 / 2 / 1 / 0 |
| stage_status | `available` | `available` |
| missing_stages | `[]` | `[]` |
| 7 阶段 | 6×`ok` + host gap `derived`，各 count=96 | 同左 |
| trace_backend | `chrome` | `chrome` |
| finite / state_count | true / 24 | true / 24 |
| peak load / profile (MiB) | 1028.77 / 820.32 | 1028.77 / 820.32 |
| token_hash / seed / commit | 1b98cc02… / 20261126 / c8c645e | 同左 |
| exit code | **未直接捕获**（orchestrator 路径写错，见下） | 同左 |
| 日志 | `logs/48h/gateA_fused_r1.{out,err}.log` | `logs/48h/gateA_two_pass_r1.{out,err}.log` |

- 产物：`results/end_to_end/gateA_*.trace.json`（7.46/7.54 MB）、`*_meta.json`、`*_sidecar.json`、`gateA_summary.json`、`phase1_correctness_state_snapshot.json`。
- correctness：`rel_logits=0.0`（阈值 0.05，分母=two_pass 末位置完整词表），`finite_ok=true`，24 层全部 finite 且 shape 匹配，`correctness_pass=true`。
- 分析命令 exit=0/0；stderr 无 Traceback/OOM；GPU 回落 9 MiB/4096、50°C、6.87W；无 SEAL 残留进程（2 个 python 属越界 `D:\ccar-lab`）。
- **记录缺口（如实登记，不伪造）**：orchestrator 误把 RM 日志与 manifest 写到 `$root\results\end_to_end`（实际应为 `$wd\results\end_to_end`），导致 START/END 实时时间戳与子进程 exit code 未直接捕获；已按产物 mtime 与秒表时长在 `results/end_to_end/phase1_profile_rm.log` 与 `gateA_manifest.json` 中恢复并标注 `exit=NOT_CAPTURED`。此项须由 R2 RM/EA 判定是否影响 Gate A 结论。

## 3. run_id 与日志约定

- Gate A：`fused_r1`、`two_pass_r1`（唯一、不覆盖）；前缀 `gateA_`。
- 统一日志目录：`logs/48h/`；实验日志 `results/end_to_end/gateA_*.log`（UTF-8）。
- RM 日志：`results/end_to_end/phase1_profile_rm.log`（START/END/PID/exit/时间戳）。
- checkpoint：`checkpoints/seal_48h_checkpoint.json`，每轮结束更新。
- 恢复流程：读 checkpoint → 核 HEAD → 查进程 → 查未完成产物 → 从最近有效节点继续，不重跑已完成实验。

## 4. 不可篡改边界

- 算子 1.809× 与模型 L128 1.03265× / L512 1.02638× 分开并列；1.2× 门槛未通过。
- E7 n=5 为同一 state 轨迹相关样本，不构造独立 bootstrap CI。
- 质量非劣未证明；LAMBADA/RULER 未评测；已读全文=6（2026-11-30 起，`LITERATURE_FULLTEXT_NOTES.md`）。
- 系统 FAIL / NO-GO；Stage7 `BLOCKED_BY_ENV`；Stage8 `CLOSED_NO_GO`；E2/E8 冻结。
- 不得伪造数据、覆盖原始产物、删除失败记录、绕过审计或扩大授权。

## 5. 错误与恢复策略

- 普通错误最多 3 次有间隔重试；确定性错误先修复再测；重复失败关闭当前尝试并切分支。
- 单任务失败不终止主循环；记录现场、恢复调度、转下一允许任务。
- 无授权 GPU 实验永不执行；无用户决策时执行所有允许的规划/文档/审计任务。

## 6. E14 真实堵塞点轮（2026-11-30，追加）

| 项 | 记录 |
|---|---|
| 授权 | 所有者指示：提出 5-10 假设并分析、发现真实堵塞点、ACL 级结果前不停、严禁等审批 |
| 执行 | 纯 CPU census：8 份 trace（r3 4/4 统一排除规则落台账）、2.8s、exit=0、产物 `e14_kernel_census.json` 不覆盖 |
| 结论 | 两级堵塞点成立：wall=launch/dispatch ≥45.0-52.2%（下界）+ GPU=GEMV/GEMM 家族 75.0-77.6%（MLP 42.5-45.2% 最大；recurrent 9.9-11.5%）；H1/H7 PARTIAL、H2-H6/H8 CONFIRMED；计数预测证伪三处如实落账 |
| 审计 | CA×2 PASS、EA E14_VERDICT_STAND+§F 六项（已全文落 E14）、RM PASS、DA CONTINUE、Plan `plan_e14_closure.md` |
| 状态 | T7 升级为起草含两级堵塞点的 NEGATIVE_RESULT_WITH_MECHANISM；OPT-3/OPT-4 旁挂新闭环 |

## 7. 文献全文阅读轮（2026-11-30，追加）

| 项 | 记录 |
|---|---|
| 执行 | 纯 CPU/网络只读：chrome-devtools 导航 + a11y 快照（核心论文 205KB 存档）+ 6 篇 webfetch 全文提取；2.8s census 之外的零 GPU |
| 产出 | `LITERATURE_FULLTEXT_NOTES.md`（FT-1…FT-6 公式级笔记 + 综合定位）、`RELATED_WORK.md` §6、`CORE-THINKING.md` §12 追加、`RESEARCH_STATUS.md` §13、`ACL_PAPER_GAP_ANALYSIS.md` #8 行 ◐ 升级 |
| 档位 | 已读全文 **0 → 6**；剩余 4 篇（DeltaProduct/KDN/CCQ/SDM）摘要级、按需补读 |
| 审计 | CA PASS（`ca_literature.md`，4 修正已落盘）、RM PASS（`rm_literature.md`）、EA EVIDENCE_ADMISSIBLE（`ea_literature.md`）、DA CONTINUE（`da_literature_verdict.md`）、Plan（`plan_paper_draft.md`） |
| 状态 | 文献轮 CLOSED；下一主线=PAPER_DRAFT.md（v0.1 已起）→ 五角色审计 |

## 8. 论文草稿轮（2026-11-30，追加）

| 项 | 记录 |
|---|---|
| 产出 | `PAPER_DRAFT.md` v0.1→v0.2→v0.3（七节 + T1-T5 + References 六条 + 前置八红线；v0.3 打磨=EA N1-N4） |
| 审计 | CA 三轮（11 必修→2 半闭→词级 1，`ca_paper_draft.md` 全链 PASS）；RM PASS（`rm_paper_draft.md`）；EA DRAFT_EVIDENCE_PASS（12 组独立重算全中，`ea_paper_draft.md`）；DA CLOSED=`PAPER_DRAFT_v0.2_AUDITED`（`da_paper_draft_verdict.md`）；Plan v0.3 清单（`plan_paper_v03.md`） |
| 记账 | EA N2 保留 4.0-4.3% 主口径 + T2 底层注 3.91-4.25%；OPT 编号以 T7 §6 为权威源、草稿去裸编号；chrome arxiv 页已 close |
| 状态 | 里程碑 CLOSED；剩余=泛化（须新授权 GPU）、统计（可选）、质量（披露型）、artifact 打包（纯 CPU）、写作 v0.3+ |

## 9. OPT-3 无插桩直测轮（2026-12-01，追加）

| 项 | 记录 |
|---|---|
| 执行 | 9 次全直捕 exit=0（smoke + 8 矩阵）；无 profiler/无 record_function；K=16 唯一裁定档；determinism 4/4；冻结 21/21 |
| 结论 | **8/8 `LAUNCH_BOUND_CONFIRMED_JOINT`**（D=1.864-2.110、余量 ≥1.243×）；直测精确区间 47.39-53.64% 与派生下界 45.0-52.2% 并列；45-52% 下界由推断升级为直接计时时态 |
| 披露 | E7 锚 OUT-LOW（fused L128 −5.70%/−5.54%）；K 稳定性未获确认（4/8）；两窗执行；census 冻结清单缺口 |
| 审计 | CA 方案+diff PASS（F1-F3 修复）、EA SIGN_OFF→SMOKE_PASS→**OPT3_VERDICT_STAND**、RM 9/9 直捕+21/21、DA `OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT` CLOSED、Plan、PS §51 |

## 10. OPT-4 microbench 轮（2026-12-01，追加）

| 项 | 记录 |
|---|---|
| 执行 | 3/3 直捕 exit=0（smoke + r1/r2 全 family）；真实权重只读；冻结 22/22（census 入列） |
| 结论 | 双分支 r1 SUB_ROOFLINE 0.5683 / r2 MEMORY_BOUND 0.6253 + 端点跨越披露（gate_up 1.67× 漂移、反事实 <0.60）+ 不做单一强标签；isolated 6.3-8.3% 佐证 span 被非执行因素主导；mlp 备忘 closed (partially explained) |
| 审计 | CA 多轮 PASS（含 predetermined-verdict bug 修复）、EA SIGN_OFF→**OPT4_VERDICT_STAND**（选项 A 双分支）、RM 3/3 直捕 22/22、DA `OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE`、Plan 收口、PS §52 |

## 11. Artifact 打包 + ACL 再闭合 + 主线终裁（2026-12-01，追加）

| 项 | 记录 |
|---|---|
| Artifact | copy-only：ARTIFACT_PACKAGE.md（复现序列+审计链索引，Gate A exit=NOT_CAPTURED 如实）、ENVIRONMENT_FINGERPRINT.json（脱敏）、DATA_TABLE_INDEX.json（gateA 2/formal 12/census 1/opt3 9/opt4 3/correctness 3）、scripts/artifact_index.py；CA PLAN PASS（4 必修闭环） |
| ACL 再闭合 | #9 可复现 ◐→✅；OPT-3/4 双直测折叠入机制证据 |
| DA 终裁 | **`MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING`**：十维度 ✅4/◐3/✗3；评审者六指令全达成；四层证据链完整互恰；FAIL/NO-GO 保持、1.809× 与 1.03× 并列逐字一致；"不停"指令的 CPU 可达集已穷尽 |
| 阻塞（须用户） | a-1 泛化（第二模型/硬件+授权）、a-2 T4/OPT-1 统计（所有者 YES+GPU）、a-3 质量评测解冻（决策+授权） |
| 可选（纯 CPU） | b-1 论文 v0.5→投稿版、b-2 剩余 4 篇按需补读、b-4 投稿出口选择 |

## 12. b-1/b-2/b-4 CPU 收尾轮（2026-12-01，追加）

| 项 | 记录 |
|---|---|
| b-2 | 4 篇补读（DeltaProduct/KDN/CCQ/SDM），已读全文 **6→10**；10 篇全文复核后独占空白仍成立 |
| b-1 | PAPER_DRAFT v0.5→**v1.0 投稿候选**：Related Work 扩至 10 篇全文、**#5 对照公平性闭环**（two-pass=同 recurrence/仅执行策略不同+FLA grep=0+CuTe SM90+）、References 十条终版 |
| b-4 | `B4_VENUE_RECOMMENDATION.md`：匹配度矩阵（系统 workshop ★★★★☆ / Findings ★★★☆☆ / ACL主会 ★★☆☆☆ / arXiv ★★★★★），**默认 `WORKSHOP_OR_ARXIV_FIRST`**，用户三项解锁后升 Findings→主会（★★★★☆） |
| 终态 | 十维度 ✅5/◐3/✗2；**CPU 可达集真正穷尽**；剩余仅用户门控三项 + LaTeX 机械工作 |


## 13. T4 补救与 r2 预注册条目（E17 骨架，2026-12-01，r2 启动前预写）

> A6（DA 收口项 iv）：本条目在 r2 任何进程启动前预写（A7 commit 时间戳即不可变先证）。数值字段由 A2/A3 回填，**边界字段不可改**。

| 项 | 记录 |
|---|---|
| 背景 | 五角色并行审核对 T4 r1 全 FAIL（CA/RM/EA/DA 各报告 audit/T4_L128_*.md）；根因 = 并发双胞胎 TOCTOU + AB/BA 未实现 + n=30 提前终局；事件披露 = `T4_INCIDENT_LOG.md` I-01…I-09 |
| 数据集声明 | **r1 = exploratory（只读归档，不删不改）；r2 = 唯一 confirmatory 分析集（预注册 `T4_REMEDIATION_PLAN.md` A2/A3/A7）；r1+r2 无条件并报，禁止池化、禁止按结果选集、禁止因 CI 不好看重跑（一次性 QC → 另预注册 r3）**；披露：声明时 r1 数值（geo 1.14 / CI [0.96,1.37]）已知 |
| r2 数值 | **r2 n=50（confirmatory FINAL，2026-12-01）：geo 1.0856 / CI [1.0255, 1.1577] / median 1.0531 → `GATE_12X_NOT_SUPPORTED`（CI 上界 < 1.2）**；CI 不含 1.0 为**次级/非 gate/非多重校正旁证**（fused 配对差异，幅度 < 1.2×；不得写作 'significantly faster'）；截尾(0.5<sp<2) n=48 geo 1.0488（仅披露）；离群 block10=2.367/block15=2.605（逐块披露）；per-arm max/min 2.66×/2.75×；speedup 0.699–2.605；扩样 30→50 依预注册仅一次、上限 50；**plan 100 行 = 60 skip_exists（blocks 0–29 原样复用）+ 40 ran（blocks 30–49），40/40 exit=0 attempts=[0]、配平 100/100**；**窗口敏感性披露：base 窗口 geo 1.1145 [1.0299,1.2301] vs 扩样窗口 geo 1.0437 [0.9720,1.1163]（p≈0.26，晚窗绝对墙钟低 27–30%）；gate 判定对窗口稳健（晚窗上界 1.1163<1.2），须并报**；n=30 base 曾见 geo 1.1145 CI [1.0299,1.2301]（如实并列） |
| 扩样 | **L128：触发并完成 30→50（仅一次，上限 50）→ n=50 终局 `GATE_12X_NOT_SUPPORTED`；L512：r2 确认集扩样至 50（A3 L53 义务履行）→ n=50 geo 1.0249 CI [0.9779,1.0823] `GATE_12X_NOT_SUPPORTED`（CI 含 1.0）；**T4 双配置 n=50 终局齐备，等待五角色终审复签**；功效四数（RM，**历史估算，基于 r1 sd≈0.506**）：n≈58 排除 1.0 / n≈117 达 80% 功效 / n≈377 达 NOT_SUPPORTED（r1 方差口径；实际 r2 n=50 已直接达 NOT_SUPPORTED，故 n≈377 非本集需求）/ GATE_12X_SUPPORTED 在点估 1.086 下 n≤50 不可达 |
| 永久边界（不可改） | **1.809×（operator）与 1.03×（model）并列报告；r2 的 1.14/1.137 等任何 T4 数值不得替代 1.03× 锚点、不得作 speedup 宣称（只有 CI 判定）**；系统 gate **FAIL/NO-GO** 保持；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO` 不变；E2/E8 冻结；**质量非劣性未证**（G3 完成后仍未证——两 checkpoint 均地板，见 §13.3/§13.5）；全文精读 = 10 |
| G3 口径联动 | **G3 已完成（见 §13.3）：LAMBADA 地板平行、RULER 地板 → 仅可称"受控检查未见可测差异，受地板效应限制不构成非劣性证据"；禁"质量成功/等价/无退化/受控检查通过"式宣称；CI 含 0 不推出等价** |
| 审计链 | r2 完成后 CA/RM/EA/DA/Plan **复签**（T4_REMEDIATION_PLAN §3.6 门）——复签前 T4 不得结账 |


### 13.1 附记：L512 r1 矩阵完成（2026-12-01，追加）

| 项 | 记录 |
|---|---|
| 完成 | L512 60/60（30 对），全 finite + state_count=24 + fp_fusion=0，30/30 配对 seed/token_hash 一致，23 个进程 exit=0 直捕（18-29 段后台 job 逐个 WaitForExit） |
| r1 数值 | geo 1.0333 / CI [0.844, 1.276] / median 1.019 / 截尾(0.5<sp<2, n=23) geo 0.989 → INCONCLUSIVE（跨 1.0 与 1.2） |
| 判定义务 | CI 跨 1.2 → L512 同样触扩样（A3，独立于 L128，各至多 50 对） |
| 偏离披露 | L512 30/30 two_pass-first（与 L128 fused-first 相反）——A9 预声明，缓解：两配置顺序相反而 geo 几乎同（1.140/1.033），判定 CI 均跨 1.0/1.2 不依赖顺序 |
| 定性 | r1 = exploratory（含并发污染窗 L128 与旧 launcher 序偏差 L512）；confirmatory 角色由 r2 承担 |

### 13.2 T4 r1/r2 并报表（DA 收口项，2026-12-01 追加）

| config | set | n | geo | CI95 | median | 截尾(0.5<sp<2) | 判定 |
|---|---|---|---|---|---|---|---|
| L128 | r1 exploratory（污染窗 20–29、AB/BA 未实现） | 30 | 1.1399 | [0.960, 1.371] | 1.043 | n=26, 1.055 | INCONCLUSIVE（跨 1.0/1.2） |
| L128 | **r2 confirmatory** | 50 | **1.0856** | **[1.0255, 1.1577]** | 1.0531 | n=48, 1.0488 | **GATE_12X_NOT_SUPPORTED** |
| L512 | r1 exploratory（全 two_pass-first 序偏差） | 30 | 1.0333 | [0.844, 1.276] | 1.0188 | n=23, 0.989 | INCONCLUSIVE（跨 1.0/1.2）→ 扩样义务已由 r2 n=50 履行（终局见上 r2 FINAL 行） |
| L512 | **r2 confirmatory FINAL** | 50 | **1.0249** | **[0.9779, 1.0823]** | 1.0303 | n=49, 1.0062 | **GATE_12X_NOT_SUPPORTED**（CI 上界 1.0823 < 1.2；CI 含 1.0）；扩样 blocks 30–49 依 A3 执行（100 行 = 60 skip + 40 ran，0 失败、配平 200/200 全日志）；**离散度披露：per-arm 3.84×/4.10×（>3× 预注册披露线，仅披露不重跑）**；n=30 暂定值 1.0350 [0.9618,1.1271] 如实并列 |

口径：r1 与 r2 无条件并报，禁止池化/选集；1.2× gate 判定只看 confirmatory 集；CI 不含 1.0 为次级/非 gate/非多重校正的旁证，最终措辞须以 1.2× 判定为主，禁"significantly faster"/"1.0856× speedup"式宣称。

### 13.3 G3 质量评测全量（2026-12-01 追加）

| 项 | 记录 |
|---|---|
| 执行 | 12 run + 8 summary 全 exit=0（FULL_EXIT=0）；`phase1_profile_g3.log` 直捕；内存峰值 1.03–1.09GB < 3.5GB 中止线 |
| LAMBADA | n=5153 全量；acc fused 0.0448 / two_pass 0.0448 / reference 0.0450；配对 bootstrap CI [-0.06, 0.0]pp → `QUALITY_PARITY_WITHIN_CI`（四分支规则，margin 5pp） |
| RULER | 自然文本 NIAH（1K/2K/4K × 3 任务 × 50 样本/模式）；全模式 0/50 → **地板效应**，CI [0,0] 退化 → 如实披露"parity 不具信息量" |
| 口径 | 仅"受控检查/未见可测差异"；**质量非劣性未证**（模型 NLL≈10.79/CE≈8.71 近随机）；禁"质量成功/等价/无退化"宣称 |
| 输入保真 | 8/8 summary `prefill_mode_invariant=true`（跨模式 input_ids_sha256 全等） |
| LAMBADA 覆盖 | n=5153 全量；**单 token 末词 43.5% / 多 token 56.5%** 均按完整末词生成评分；按 n≈5k 的功效半宽**约 1.4pp**（margin 5pp 为保守共用） |
| RULER 独立性质疑 | 9 个 cell 中 4 个存在**重复 prompt**（unique n=47–50）且共用同一 haystack 拼装源——**『50 independent samples』属表述过强，如实披露为『近独立（47–50 unique）』**；地板效应下不影响结论但须并报 |
| 日志注记 | `phase1_profile_g3.log` 有 6 条良性 `ERRTAIL`（tokenizer >2048 警告，无 traceback），非『零 ERRTAIL』，如实记录 |

### 13.4 G1 泛化验收 + G5 首候选（2026-12-01 追加）

| 项 | 记录 |
|---|---|
| G1 验收 | **GDN 340M（E=1 实例）fused + 双模式 PASS，G1_EXIT=0**：(a) prefill_max 3.14e-5/3.09e-5、decode_max 1.67e-3/2.01e-3 ≤1e-2；(b) greedy 200/200=1.0 ≥0.95；(c) state 24 层全 finite、(1,4,256,256) fp32 == 官方。官方侧 = fused_recurrent 单进程 bundle（104,892,645B，六项 provenance），我方侧仅加载自家模型（4GB OOM 规避） |
| G1 事件 | FLA chunk SMEM 132612>101376（RTX 3050 Ti）→ stepwise 回退（我方 kernel 全序列）；bf16 每步量化致 0.024 FAIL → fp32 kernel 输入修至 3e-5；stale 产物归档；全序列见 `G1_INCIDENT_LOG.md` G1-01…05 |
| **G1 跨模型复现** | **`CROSS_MODEL_REPLICATED`（三侧全部复现）**（v2 kernel-only 口径，`opt_g1_replication_v2_*.json` + 三方 `opt_g1_replication_three_way.json`，REPL_EXIT=0）：ours fused A/step **126.64ms**/G_ub **46.05ms**/D=**2.75**/top2 **65.8%**；ours two_pass 162.83/55.64/D=2.93/70.9%；official FLA 156.23/19.81/D=7.89/76.4%——**三侧 D>1.5 且 top2>50%，top kernel 全为 GEMV 家族（≈72%），与 E4 权重流主导结构同构**；**三方 A/step 标签 `DIVERGENT`**（fused vs official 18.9%；two_pass 4.2% CONSISTENT；±10% 预注册）——A/step 三方报告非 speedup 宣称；**v1 G_ub 双计数已披露（G1-06，判定不变）**；**n=1 A 块 + 运行间 ±5–15% 摆动须并报**（G1-07） |
| G5 P1 compile | **`GUARDRAIL_FAIL`**：10 对中 4 对（pair1/2/4/6）rel_logits **1.10–2.13% > 1% 严档** → 按预注册**不计算 CI、不作任何收益宣称**；通过的 6 对原始比值 0.225–0.449（geo 0.277）仅作 raw 观测留档，**引用必须带护栏失效披露**（EA `EA_g5_p1_review.md` §5 措辞）；EA 审 PASS（20/20 exit=0、10/10 配对 shuffle 全等、分析产物无 point_gain/ci95_gain 键） |
| G5 P2 graph | **`P2_CAPTURE_INFEASIBLE`**：10/10 graph 载荷 `method_valid=false`、wall/state 全 null（无计时宣称）、rebind 检测于 24/24 层实证（`triadic_gdn_decode.py` `st['S']=S.detach()` 使 CUDA Graph 回放非法）→ 按预注册如实记录不可行；analysis 无 CI 键；EA 审 PASS（20/20 exit=0、probe 先于 capture、无计时回退路径） |
| G5 P4 | 依预注册仅在 P1 CONFIRMED 时触发——P1 未 CONFIRMED → **不执行**（协议内） |
| G5 P3 tf32 | **`NO_EFFECT`**：点估 +0.26%、CI [-6.0%, +6.1%]、10/10 对、护栏全过（rel_logits 0.0% ≤1%）、env 证实开关生效（highest→high）；EA 审 PASS（AB/BA 0 失配 6/4 混排） |
| 口径 | A/step 只回答"方法是否减少 wall"，非 speedup 宣称；禁门槛翻转 |

### 13.5 G1-Q 质量子研究（NLL 门裁决，2026-12-01 追加）

| 项 | 记录 |
|---|---|
| 预注册 | `G1Q_QUALITY_PLAN.md` v1.1（CA 方案 PASS 后、任何运行前 commit `f0aae48`/`cc68580`）：NLL>9.5 floor-abort 门、LAMBADA n=300 分层（seed 20261201）、smoke、sha 单次生成、参考侧变更披露 |
| 执行 | `--nll-gate` 完成（GATE_EXIT=0）：官方 fused_recurrent 侧 wikitext2 验证集 1024×8 段，**mean NLL = 9.571 > 9.5**（分段 8.69–9.97；随机基准 ln32000=10.37）→ **`ABORT_FLOOR`** |
| 裁决 | **按预注册规则：G1-Q 矩阵不执行**（模型质量不可评，floor）；`opt_g1q_nll_gate.json` 落盘为证；`opt_g1q_samples.json`（300/300）保留备用 |
| 意义 | **两个模型（E4 NLL≈10.79、GDN 340M NLL≈9.57）均为近随机质量** → LAMBADA/RULER 类绝对质量在本项目 checkpoint 上本质上不可评；"质量非劣性未证"边界**保持且机制性解释**（不是没跑，是跑了也无从评——G3 跑了地板、G1-Q 按门刹车） |
| 口径 | 禁"质量成功/等价/无退化"；G3 结论不变；省 2.2h GPU 由预注册门自动节省 |
| 协议差异披露 | E4 NLL 10.79（`quality_full.json`，4×32-token 样本，G3 naive-recurrence 参考口径）与 GDN 9.57（本门，8×1024 段，官方 fused_recurrent 路径）**协议不同，仅作各自模型的 floor 证据并列，不作直接数值比较** |
