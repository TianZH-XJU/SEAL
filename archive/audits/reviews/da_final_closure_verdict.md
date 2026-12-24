# DA 主线收尾终裁（Mainline Final Closure Verdict）

> 裁定方：Deviation Auditor（主线偏离审计）。日期：2026-12-01（UTC+08:00）。HEAD `ce1cbe2602985a2473f089bcbee2712fe22822b9`（实核：工作树 dirty=0、local==origin/main、`git rev-parse` 一致）。
> 性质：只读终裁，不运行 GPU、不改源码/数据/其他报告；唯一写入 = 本文件。职权依据：评审者指令「做主线收尾终裁」+ `da_opt4_verdict.md` §4 预告的「两项收尾完成前不得宣告项目终结态」——本终裁即该终结态的 DA 侧裁定。
> 核验方式：逐项实读 `ACL_PAPER_GAP_ANALYSIS.md`（HEAD diff）、`ARTIFACT_PACKAGE.md`、`triadic-gdn-inference/results/{ENVIRONMENT_FINGERPRINT,DATA_TABLE_INDEX}.json`（存在性与内容抽样）、`EXPERIMENT_LOG.md` E13–E16、`RESEARCH_STATUS.md` §6/§12/§14/§15、`PAPER_DRAFT.md`（v0.5 头部与红线）、`reviews/plan_supervisor_init.md` §50–§52、`checkpoints/seal_48h_checkpoint.json`（round 15）、`SEAL_48H_LEDGER.md` §7–§10、`BOTTLENECK_HYPOTHESES.md`、`reviews/ca_artifact_plan.md`、gh Issue 状态（#1–#3 CLOSED，#4–#9 OPEN 与旁挂清单一致）。

## 0. 一句话终裁

**CLOSE**——评审者指定的主线序列（OPT-3 → OPT-4 → artifact 打包 → ACL 差距再闭合）在 `ce1cbe2` 全部完成且证据可复核；`NEGATIVE_RESULT_WITH_MECHANISM` 候选由四层证据链完整支撑、永久边界零漂移；剩余项**无一可由本闭环自行推进**：要么须用户提供资源/决策（3 项），要么是纯 CPU 可选项（投稿打磨，不改变任何已裁定数值）。无死锁、无未落账 CPU 阻塞项。

## 1. 问题 1：「ACL 级别结果」覆盖度的最终诚实判定

### 1.1 评审者原始指令逐项对照（六项）

| 指令 | 达成 | 证据 |
|---|---|---|
| 提出 5-10 个假设并分析 | ✅ | `BOTTELNECK→BOTTLENECK_HYPOTHESES.md` H1-H8（8 个，落 5-10 区间）+ 预注册三分支裁定；计数预测三处证伪（H1/H2/H3）与 H7 降格**如实留痕**（EXPERIMENT_LOG E14） |
| 发现真实堵塞点 | ✅ | E14 两级堵塞点（wall 级 host launch/dispatch ≥45.0-52.2% 下界 + GPU 级 GEMV/GEMM 权重流 75.0-77.6% exec、recurrent 仅 9.9-11.5%）；roofline gap 38.5-39.8×；且经 E15 升级为"推导+直接计时"双层 |
| 实验记录 | ✅ | `EXPERIMENT_LOG.md` E1-E16 全字段（授权/协议/运行/裁定/披露/边界）落账；r3 排除规则、CUPTI 污染、E7 锚 OUT-LOW 等不利项全部在档 |
| 五角色持续审计 | ✅（含一处如实注记） | R1-R6 + Gate A/正式 T3/E14/OPT-3/OPT-4/文献/论文草稿共 8 个阶段闭环，CA/RM/EA/DA/Plan 逐环留痕，PS §41-§52；**注记**：最后两项（artifact 打包 + ACL 再闭合）按 DA §4 预授权以"纯 CPU 文档步"先例执行（footprint = `ca_artifact_plan.md` CA 方案审计 + checkpoint round 15 + 本 DA 终裁；Plan/PS 收口签随本报告后置），与 OPT-3/OPT-4 的完整新五角色链不同构——这是预注册先例（ACL 差距历次更新同款），**不构成偏离**，但终裁如实记明，禁事后补写伪签 |
| MCP chrome 调研 | ✅ | `RELATED_WORK.md` §1（核心论文 MCP snapshot 存档 `results/research/arxiv_2609_36529_mcp_snapshot.txt`）、`LITERATURE_FULLTEXT_NOTES.md`（MCP chrome 导航 + webfetch 全文 6 篇）、`PROFILING_GUIDANCE_NOTES.md` |
| 不停止直到 ACL 级结果 | ✅（CPU 可达部分已穷尽） | 主线自 P0 起未停机：T3→E14→OPT-3→OPT-4→文献→论文 v0.5→artifact→差距再闭合；剩余"ACL 级"缺口全部为 GPU/资源型或定稿型，见 §2 分类 |

### 1.2 十维度最终口径（以维度表逐行为准）

| # | 维度 | 终态 | 性质 |
|---|---|---|---|
| 1 | 研究问题 | ✅ | 已闭环 |
| 2 | 机制证据 | ✅ | **已升级为四层链**（E13+E14+E15+E16，详 §3） |
| 3 | 统计严谨 | ◐ | 结构性上界已证 ≪1.2×；E7 相关样本如实披露；30-block paired 属增强非必需，待所有者决策 |
| 4 | 理论量化 | ✅ | Amdahl 以实测核占比代入、区间带包住实测 |
| 5 | 对照公平性 | ◐（证据面已闭合） | two-pass 合理 baseline + FLA 无 fused_recurrent/CuTe SM86 不可用已实证；剩余=论文正面论证（纯 CPU，v0.5 已含） |
| 6 | 泛化性 | ✗ | 单模型/单 GPU/单 workload；**须用户提供资源/决策**，否则走严格限定 claim 路线（v0.5 红线 7 已采用） |
| 7 | 质量/长上下文 | ✗（披露型） | LAMBADA/RULER 未评测、质量非劣未证；tokenizer 已 pin、条件具备但须所有者解冻授权 |
| 8 | 文献深度 | ◐ | 全文 6 篇（公式级笔记）；剩余 4 篇摘要级按需补读（纯 CPU 可选） |
| 9 | 可复现 artifact | ✅ | HEAD `ce1cbe2` 闭合：`ARTIFACT_PACKAGE.md` + `ENVIRONMENT_FINGERPRINT.json`（脱敏）+ `DATA_TABLE_INDEX.json`（机器可读，gateA 2/formal 12/census 1/opt3 9/opt4 3/correctness 3 实数核验）+ `scripts/artifact_index.py`；copy-only 零重跑零覆盖，Gate A exit=NOT_CAPTURED 与 OPT-4 smoke 复审追溯性**如实呈现** |
| 10 | 写作 | ◐→未定稿 | v0.5 审计版草稿（七节+红线+References）；定稿=纯 CPU 可继续 |

**最终诚实计数：✅4（#1/#2/#4/#9）、◐3（#3/#5/#8）、✗3（#6/#7/#10）。**

**两处非阻塞记账瑕疵（如实记录，均纯 CPU 可修，不改变任何裁定）**：
1. `ACL_PAPER_GAP_ANALYSIS.md` L39 统计口径行「✅4/◐4/✗2」与该表逐行口径不一致：泛化性被同时列入 ◐4 与 ✗2（维度表 #6 为 ✗），且该行前半「3✅/5◐（含可复现）」与同行的「更正逐维 ✅4」并存。以维度表逐行为准（✅4/◐3/✗3）。
2. `SEAL_48H_LEDGER.md` 止于 §10（OPT-4 轮），artifact+ACL 再闭合轮（checkpoint round 15）无对应 §11 小节；该轮记录现由 `ARTIFACT_PACKAGING_PLAN.md`/`ca_artifact_plan.md`/`ARTIFACT_PACKAGE.md`/checkpoint 承担。
两项均建议随下一次（且仅为）文档提交补齐，**不构成 CLOSE 前置**。

## 2. 问题 2：缺口性质分类

### (a) 须用户提供资源/决策（阻塞清单——本闭环无权/无资源自行闭合）

| # | 缺口 | 所需 | 依据 |
|---|---|---|---|
| a-1 | **OPT-2 泛化实验**（维度 #6 ✗） | 第二模型规模或第二硬件 + 新授权（新五角色闭环）；在获得前，论文维持严格限定 claim「消费级 SM86 单模型 E4 383M」 | `plan_e14_closure.md` L84、`da_paper_draft_verdict.md`、v0.5 红线 7 |
| a-2 | **OPT-1 / T4 统计增强**（维度 #3 ◐） | 所有者 YES + GPU：30 paired blocks、AB/BA、CI 对 1.2×。判定维持"增强非必需"——结构性上界 1.041-1.060× 已证 ≪1.2×，统计确认不改变 FAIL/NO-GO 方向 | `T4_PAIRED_TPOT_PROTOCOL_DRAFT.md`、PS §50.3 |
| a-3 | **质量评测解冻**（维度 #7 ✗，披露型） | 所有者决策 + GPU 授权：LAMBADA/RULER 受控评测以证质量非劣；不解冻则维持披露型限制声明（当前口径已如实） | `checkpoints` permanent_boundary `quality_nonis_inferiority=NOT_PROVEN` |

### (b) 纯 CPU 可继续（可选项清单——不阻断 CLOSE，均不改变已裁定数值/边界）

| # | 事项 | 说明 |
|---|---|---|
| b-1 | 论文定稿打磨 v0.5→投稿版（维度 #10） | 含 #5 正面论证定稿、图表（两级堵塞点分解、H1-H8 终裁表、census family 图、E13 稀释/锚点图）、References 署名对 abs 快照核验（CA 已指出 4 个署名暂不可由仓内证据复现）、投稿格式 |
| b-2 | 剩余 4 篇按需补读（维度 #8 ◐） | DeltaProduct/KDN/CCQ/SDM 摘要级→全文，按写作需要触发 |
| b-3 | 记账补齐（见 §1.2 两处瑕疵） | ledger §11 + ACL 统计口径行修正；随下一次文档提交 |
| b-4 | 投稿出口选择 | 依 `ACL_PAPER_GAP_ANALYSIS.md` §5：机制明确的负面结果 → 系统与分析向 track / ML 系统会议；该选择属所有者决策范畴（列出备选项即可） |

## 3. 问题 3：研究结论是否已固化——四层证据链完整性核验

**判定：`NEGATIVE_RESULT_WITH_MECHANISM` 候选已固化（四层链齐且互恰）。**

| 层 | 证据 | 实核要点 | 状态 |
|---|---|---|---|
| L1 | E13 三层稀释 + Amdahl 锚 | ①1.809× 模型内不复现（in-situ 0.77-1.34× 符号不稳）；②recurrent 命名核 4.0-4.3% TPOT（in-window 5.2-5.7%）；③1.809× 全额兑现上限 1.018-1.026×、核无限加速上限 1.041-1.060×，**包住 E7 实测 1.026-1.033×** | ✅ |
| L2 | E14 两级堵塞点 | wall 级 launch/dispatch ≥45.0-52.2%（MIXED 下界语义如实）+ GPU 级 GEMV/GEMM 权重流 75.0-77.6%（MLP 42.5-45.2% 最大；recurrent 9.9-11.5%，与 L1 口径自洽：~10%×kernel-sum/TPOT 上界） | ✅ |
| L3 | E15（OPT-3）直接计时时态 | 8/8 `LAUNCH_BOUND_CONFIRMED_JOINT`、D=1.864-2.110（对 1.5 端点余量 ≥1.243×）、determinism 4/4、直测 47.39-53.64% 与派生下界**并列引用**（证据形态升级、数值不升级）；K 稳定性未确认 4/8 与 E7 锚 OUT-LOW 如实披露 | ✅ |
| L4 | E16（OPT-4）isolated 佐证 | isolated 权重流执行 6.3-8.3% of A/step（乐观下界≠in-situ）vs 同族 in-situ 36-41% → 佐证 in-situ span 被非执行因素主导；双分支端点敏感（r1 0.5683 SUB_ROOFLINE / r2 0.6253 MEMORY_BOUND、gate_up 1.67× 漂移披露、反事实均 <0.60）**不做单一强标签**；mlp 备忘 closed (partially explained) | ✅ |

**系统判定与并列口径保持**：1.2× 门槛 **FAIL / NO-GO 维持**（1.041-1.060× 上限 < 1.2× 为结构性证明，任何统计/优化分支不可翻转）；算子 **1.809×** 与模型 **1.032653×/1.026383× 并列**在 E13-E16 边界行、checkpoint `permanent_boundary`、`PAPER_DRAFT.md` 红线 2、`ARTIFACT_PACKAGE.md` §5 全部逐字核验一致；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 冻结、质量未证、LAMBADA/RULER 未评测不变。**四层中无任何一层、无任何分支（含 WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED）可翻转永久边界任一项**——与 PS §50.5/§51.1.4/§52.1.4 预注册条款一致。

## 4. 问题 4：CLOSE 的成立性

1. 评审者指令的主线序列四步全部 CLOSED 且各自有可复核收口物：OPT-3（`10864fe` 前一链 `bee796a`+E15）、OPT-4（`10864fe`+E16）、artifact 打包（`aac9e9b`）、ACL 差距再闭合（`ce1cbe2`）。
2. "ACL 级别结果前不停"的 CPU 可达集已穷尽：机制（L1-L4）、理论、文献深度、可复现包、审计版草稿 v0.5 全部落地；剩余缺口 §2(a) 三项**全部**须用户提供资源/决策——继续运行只会空转或越权（PS §50.3/§50.4.5 明示"不覆盖任何 GPU 运行"），故"停"在此处恰是对"不要停"指令的忠实执行终点，而非偏离。
3. §2(b) 四项纯 CPU 可选项均不改变任何已裁定数值、边界或 claim，属"投稿准备"而非"ACL 级结果"阻塞——按需启动即可，不构成 CONTINUE 理由。
4. 五角色终局：本报告为 DA 侧终裁；其后 Plan/PS 收口签（建议 §53）与本报告一并构成最后轮的闭环留痕。禁任何角色借本终裁代签 PS 或重启 GPU 项。

## 5. 终裁

**CLOSE —— 主线在 HEAD `ce1cbe2` 终结，状态 `MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING`。**

- **阻塞清单（须用户提供资源/决策）**：a-1 泛化实验（第二模型/硬件+新授权）；a-2 T4/OPT-1 统计增强（所有者 YES+GPU）；a-3 质量评测解冻（LAMBADA/RULER，所有者决策+授权）。
- **可选项清单（纯 CPU 可继续）**：b-1 论文 v0.5→投稿版（含 #5 论证定稿、图表、References 署名核验）；b-2 剩余 4 篇按需全文补读；b-3 ledger §11 + ACL 统计口径行记账补齐；b-4 投稿出口选择（系统/分析向 track 备选）。
- **固化结论**：`NEGATIVE_RESULT_WITH_MECHANISM` 候选成立（四层链完整、互恰、不利项全披露）；系统 **FAIL / NO-GO**；算子 **1.809×** 与模型 **1.032653×/1.026383×** 并列；单模型/单 GPU/质量未评测限制如实在题名候选与摘要中声明。
- **红线（继承并终局锁定）**：任何后续活动不得翻转永久边界任何一项、不得把 isolated 数据当 in-situ 真值、不得以任何单分支（MEMORY_BOUND/SUB_ROOFLINE）作强标签、不得借"严禁等我审批"重启任何 GPU 项——a-1/a-2/a-3 各须显式新授权 + 新五角色闭环。

> 落款：DA 终裁完成。本报告为唯一写入；HEAD `ce1cbe2`，工作树 clean，local==remote。
