# 正式 T3 完成后的下一步计划（SEAL 主循环第五角色：Plan）

> 审计人：下一步计划（Plan）。日期：2026-11-30（UTC+08:00）。
> 输入（只读）：EA `reviews/ea_formal_results.md`（`DIAGNOSTIC_COMPLETE_WITH_MECHANISM` + §7 五项修正口径）、CA `reviews/ca_formal_post.md`（PASS）、RM `reviews/rm_formal_post.md`（PASS）、DA `reviews/da_formal_verdict.md`（CONTINUE）；`EXPERIMENT_LOG.md` E13（L176–190）；`checkpoints/seal_48h_checkpoint.json`（round 8、`formal_t3=RUN_COMPLETED_12_RUNS_ANALYSIS_PENDING`、`next_task=EA_ATTRIBUTION_VERDICT_THEN_CA_DA_PLAN`）；`reviews/plan_supervisor_init.md`（止于 §48.6，无 §49）；`RESEARCH_STATUS.md`（仍 2026-11-27 版）；`ACL_PAPER_GAP_ANALYSIS.md`（T3 前快照）；`NEXT_PHASE_EXECUTION_TREE.md` §9–§11；`T4_PAIRED_TPOT_PROTOCOL_DRAFT.md`、`T5A_OPTIMIZATION_PROPOSAL_SKELETON.md`；`TASK_LOG.md`。
> 方法：只读取证（read/grep/只读 shell 解析 JSON/git 只读）。**唯一写入即本文件**；未改源码/数据/其他报告，未运行 GPU。
> 职权：Plan 不授权任何新实验。T3 出口为 `DIAGNOSTIC_COMPLETE_WITH_MECHANISM`（非 INCONCLUSIVE/NO_SINGLE_DOMINANT）→ 触发 §48.2.2 的"下一步计划须先落盘重审批"条款不适用，收口链属 §48.2.1 流程内；T4/T5b/T6 及任何 GPU 运行仍须项目所有者新决策 + 新授权。本报告不改变任何永久边界。

---

## 0. 状态基线：收口链首步已完成

- 四角色裁定齐备：EA 机制成立（须按 §7 修正口径表述）、CA 执行版本零改动 PASS、RM 跑后六项全 PASS、DA `CONTINUE`（授权已用尽、主线转零 GPU 收口链、T5 recurrent 分支判科学上不可行）。
- **E13 已落盘并经本 Plan 只读核验**：`EXPERIMENT_LOG.md` L176–190 已完整采用 EA §7 全部修正口径——三层稀释（含"1.809× 在模型内核不复现"）、绝对量锚点（1.018–1.026× / 无限核加速 1.041–1.060×）、raw 1.06–1.09×/conv 归一化 1.11–1.15× 区间表述、L128_two_pass_r3 CUPTI 污染标注、双口径 share、mlp 核执行 ~45–47% vs span 13% 的 T5 备忘、边界行（12 采集非独立样本、profile≠TPOT、无 speedup 宣称）。→ **P0 自 RESEARCH_STATUS 更新起**。
- 尚待同步的缺口：RESEARCH_STATUS（§5.3 仍"初步，不足归因"、§6 假设表未落定、§7 无 T3 DONE/T5 判定）、ACL 差距文档（#2 仍 ✗、#4 仍 ◐）、PS 日志（无 §49 收口签）、checkpoint 台账（round 8、ANALYSIS_PENDING、t7=NOT_STARTED）、Issue #3 仍 OPEN。

---

## 1. 第一层：立即零 GPU 收口链（主进程可自主完成，无需新授权）

| ID | 任务 | 前置 | 授权需求 | 产出 | 量级 | 需所有者决策 |
|---|---|---|---|---|---|---|
| P0-1 | **RESEARCH_STATUS.md 更新** | E13 ✓（已落盘核验） | 无需新授权（§48.2.1 流程内文档步；DA §1.3 既定） | §5.3 由"初步，不足归因"→三层稀释+绝对锚点已验证机制；§6 假设表逐项落定（"recurrent 占比小"=已证实（双口径）；"其他阶段主导"=已证实（mode-independent）；"E7 噪声"=风险仍在（n=5 相关样本）；"寄存器/occupancy"=未单独测）；§7 任务状态 T3 DONE=`DIAGNOSTIC_COMPLETE_WITH_MECHANISM`、T5 recurrent 分支=`INFEASIBLE_BY_MECHANISM`；recurrent 占比按 EA §4 双口径文案**原样落**（span 18.6–20.8% + 核执行 ~8–10%，禁称 span 为"计算占比"、禁跨层相加）；§9 下一步改"零 GPU 收口 + 可选 T4 待所有者决策"；更新时间戳 | ~0.5–1h CPU | 否 |
| P1-2 | **ACL_PAPER_GAP_ANALYSIS.md 闭环** | P0-1 | 无需新授权（文档步） | 维度 #2 机制证据 ✗→✅（12 runs + EA 归因）、#4 理论量化 ◐→✅（实测占比代入 + 绝对锚点 + 三层敏感性）；统计口径行 1✅/4◐/5✗ → **3✅/3◐/4✗**；§0 一句话结论更新（"不再差机制，差统计/泛化/文献/写作"）；§4 计划表 P0/P1 行标记完成并注明时点快照沿革（原"当前唯一硬阻塞"行为写作时点值）；§5 出口评估 → `NEGATIVE_RESULT_WITH_MECHANISM` 候选 | ~1–2h CPU | 否 |
| P1-3 | **PS §49 收口签** | P0-1（DA 硬前置：EA §7 修正口径已落收口文本） | PS 流程步（§48.6 预告的"另行收口裁定"） | `reviews/plan_supervisor_init.md` **纯追加** §49：T3 CLOSED=`DIAGNOSTIC_COMPLETE_WITH_MECHANISM`（条件=修正口径落实，已满足）；T5 recurrent 分支登记 mechanism-based infeasible；T4 处置=待项目所有者决策；本授权（§48）用尽声明；不覆写 §34–§48 | ~0.5h CPU | 否 |
| P1-4 | **checkpoint 台账同步** | P1-3 | §48.2.1 台账步 | `formal_t3`→`DONE_DIAGNOSTIC_COMPLETE_WITH_MECHANISM`；`t5a_proposal`→`CLOSED_INFEASIBLE_BY_MECHANISM`（t5b/t6 维持 NOT_AUTHORIZED 并加备注）；`t7_closure`→`IN_PREP`；`current_phase`→`T7_CLOSURE`、`next_task`→`T7_MATERIAL`；round 8→9；`permanent_boundary` 块零改动 | ~15min | 否 |
| P1-5 | **Issue 同步（gh）** | P1-3（#3 的 OPEN 守护条件"12 采集+EA 归因+CA/DA/PS 复核"此后才齐） | 只更新本项目既有 Issue 状态（DA §1.3 既定处置） | **#3 关闭**=`T3_DONE_DIAGNOSTIC_COMPLETE_WITH_MECHANISM`；#4 标注"DA 判非必需（结构性上界 1.041–1.060×<1.2×），若跑须新授权"；#5（T7）同步"收口材料准备中，NEGATIVE_RESULT_WITH_MECHANISM 候选"；#7/#8 标注 recurrent 分支 mechanism-based infeasible，未来提案仅可瞄准 mode-independent 且须全新授权；#9 维持 blocked 并注明判定依据 | ~15–30min | 否 |
| P2-1 | **T7 收口材料** | P1-1…P1-5 | 文档步（DA §1.3 P2 既定） | 按执行树 §10 出口清单成文：算子 1.809×/模型 1.03×（E7 n=5 相关样本如实标注）并列；T3 三层机制+各层证据等级；审计链（CA×3/RM/EA/DA/Plan）与失败异常披露（smoke_r0 ABORT、r3 CUPTI 污染、L512_fused_r3 均匀偏慢）；**`NEGATIVE_RESULT_WITH_MECHANISM` 候选声明（机制完整、统计确认待定）**；附论文叙事骨架（见 §3）与 mlp 反差 T5 备忘；若后续 T4 执行则升级为正式判定 | ~0.5–1 天 CPU | 否 |

优先级沿用 DA §1.3（E13/RESEARCH_STATUS=P0；ACL/PS§49+台账/Issue=P1；T7 材料=P2），避免裁定偏离。

## 2. 第二层：需项目所有者新决策的可选实验（不决策即自动搁置，不阻断第一/三层）

| ID | 任务 | 前置 | 授权需求 | 产出 | 量级 | 需所有者决策 |
|---|---|---|---|---|---|---|
| OPT-1 | **T4 优化前独立 paired TPOT（30 blocks）** | 项目所有者新决策 + 新授权 + PS 新签；`T4_PAIRED_TPOT_PROTOCOL_DRAFT.md` 已有设计草案，须 CA/EA 重新审查 + 完整 RM | **新授权**（§48.2.2/DA §1.2 明文：不得借"找到之前不要停止"扩权） | paired log(speedup) + geometric mean + bootstrap 95% CI 对 1.2×（AB/BA、30 对、跨门槛≤50 对预注册扩样）——把 E7 n=5 相关观察升级为正式统计判定，供论文统计严谨维度（ACL #3）；预期方向为 CI 上界 <1.2×（与结构性上界 1.041–1.060× 一致）但以实测为准 | GPU 数小时；全链 2–4 天（审计链主导） | **是** |
| OPT-2 | **mlp 核执行 ~45–47% vs span ~13% 反差的诊断性 microbench**（EA §7.7 T5 备忘） | 项目所有者新决策 + 新授权（涉 GPU microbench） | **新授权** | mode-independent 阶段主导性的隔离验证，为"未来优化只能瞄准 mode-independent/launch 节奏"提供类比论证材料；不做则该反差仅以附注形式进 T7 材料（P2-1 内含，零 GPU） | GPU 分钟级；全链 0.5–1 天 | **是** |

理由锚点：DA 已判 T4 对用户核心问题与门槛判定**非必需**——1.809× 即便做到无穷，模型级上限 1.041–1.060× < 1.2×（named/in-window 双口径包住 E7 1.026–1.033×）；T4 只能加固统计层，不能翻转任何判定。两项均为"提高论文强度"性质，故必须由所有者权衡成本。

## 3. 第三层：论文路径更新（零 GPU）

- **维度对照更新**：机制已找到 → ACL 差距 **#2（机制证据）✗→✅、#4（理论量化）◐→✅**；新口径 3✅（#1/#2/#4）/3◐（#5 对照公平性、#8 文献、#9 artifact）/4✗（#3 统计、#6 泛化、#7 质量、#10 写作）。
- **剩余缺口与处置**：#3 统计严谨 = OPT-1 可选，或如实披露 E7 n=5 相关性 + 三层机制上界论证；#6 泛化 = 补第二规模/硬件须新授权，否则 claim 严格限定"消费级 SM86 单模型（E4 383M）"；#8 全文文献 = 核心+5–8 篇全文阅读（纯 CPU，无需授权）；#10 写作 = 图表（七阶段时间线、三层稀释示意、Amdahl 实测对比、双口径 share 表）+ 全文。
- **6–10 周估计重估**：原估计含 P0–P5。现 P0/P1（正式 T3，估 1–2 天）已完成（实际约 1 天）；P3 的 recurrent 优化分支被机制关闭（省 1–3 周）；剩 P4 1–2 周 + P5 3–6 周 → **约 4–8 周到可投稿草稿**；若采纳 OPT-1 再 +2–4 天。原 6–10 周区间仍覆盖、下修成立。风险保留：若 OPT-1 判 INCONCLUSIVE（CI 跨门槛且到 50 对上限）或文献全文阅读暴露 novelty 重叠，则出口降级为 workshop/技术报告。
- **`NEGATIVE_RESULT_WITH_MECHANISM` 论文叙事骨架（5 句）**：
  1. 我们在 SM86 消费级 GPU 上为 Triadic GDN recurrent decode 实现了 correctness 对齐的 single-read fused Triton kernel，算子级 p50 加速 1.809×（56.320µs vs 101.888µs）。
  2. 但在真实 383M 模型 decode 中，模型级收益仅 1.026–1.033×，远低于 1.2× 系统门槛（E7 n=5 相关样本，如实标注统计强度）。
  3. 同协议 12 次采集的逐事件归因给出**三层稀释机制**：1.809× 在模型内核不复现（in-situ ~1.0–1.3×、符号不稳）；命名核仅占 TPOT 3.9–5.7%、stage span 由 host-launch 节奏主导（GPU 忙碌率 ~10%）；绝对量锚点把模型级 Amdahl 上限定死在 1.018–1.060×。
  4. 因此任何 recurrent kernel 优化——包括把算子加速做到无穷——都不可能把模型 TPOT 推过 1.2×；decode 由 mode-independent 阶段主导（span 口径 short conv ~26%、output norm/proj ~23%、gate ~15%、MLP ~13.5%）。
  5. 结论：局部 kernel 加速不必然传递为模型级 decode 加速，且该传递边界可被三层稀释机制定量预测与封顶——这是一个可复用的"算子级收益→模型级收益"传递性分析框架。

## 4. 第四层：风险与红线（所有收口文本强制；违反即构成 DA §1.4 偏离）

1. **12 次采集为时间线稳定性复测、非独立样本**：禁 bootstrap/CI/均值当独立统计；E7 n=5 同为相关样本；OPT-1 之前的任何文本不得给模型级区间估计。
2. **禁 speedup/TPOT 改善/门槛翻转宣称**：模型级 ~1.03× < 1.2×，FAIL/NO-GO 维持；T3 只是**解释** 1.809×→1.03×，不是把 1.03 变大；`amdahl_predicted 1.1026/1.1022` 永远以"被拒绝的朴素假设"身份出现。
3. **EA §7 修正口径是 T3 CLOSED 的硬前置，必须落进所有收口文本**：三层稀释（非双层）+ 绝对量锚点（1.018–1.026×/上限 1.041–1.060×）+ 区间表述（raw 1.06–1.09×、conv 归一化 1.11–1.15×、上界 ~1.15×）+ L128_two_pass_r3 CUPTI 污染标注（核时长不可用）+ 双口径 share（span 18.6–20.8% + 核执行 ~8–10%，禁单引 span 20.8% 当"计算占比"、禁跨层相加）。
4. **禁写"recurrent 是瓶颈"**（span 口径 conv/onorm 更大、核口径 mlp 最大）；引用 r3 核时长的任何表格必须带 CUPTI 污染标注。
5. **profile ≠ TPOT**（Kineto 失真 ~5.34×、span 层 ~2.4×）；1.809× 与 1.032653×/1.026383× 永远并列报告。
6. **永久边界不变**：Stage7=`BLOCKED_BY_ENV`、Stage8=`CLOSED_NO_GO`、E2/E8 冻结（21/21 hash 0 mismatch）、质量非劣未证、LAMBADA/RULER 未评测、已读全文=0；T4/T5b/T6/CUDA Graph/框架解禁/任何 GPU 运行须项目所有者新授权。

## 5. 优先级排序任务清单（摘要）

| 优先级 | 任务 | 一句理由 |
|---|---|---|
| P0 | E13 落盘（**已完成，核验 ✓**）→ RESEARCH_STATUS 更新 | DA 裁定的两个 P0：机制已闭环而权威状态文件仍停在"初步不足归因"，是收口链上唯一阻碍一切签收的状态缺口 |
| P1 | ACL 差距闭环 → PS §49 收口签 → checkpoint 台账 → Issue 同步 | DA §1.3 既定次序门：无 PS §49 则 #3 的 OPEN 守护条件不满足，Issue 关不了、台账停在 ANALYSIS_PENDING 会让任何重启误判状态 |
| P2 | T7 收口材料 → 论文路径推进（全文文献/图表/写作） | 机制+审计链已齐备只差组织成文；机制层闭环后论文是最高价值主线，剩余缺口全为 CPU 工作 |
| OPT（须所有者决策） | T4 30-block paired TPOT；mlp 核/span 反差 microbench | 前者只加固论文统计强度（结构性上界已证 <1.2×），后者是 T5 备忘诊断——均不改变门槛判定，故必须由所有者权衡成本 |

**依赖图（一句话）**：E13（✓ 已完成）→ RESEARCH_STATUS → ACL 差距 → PS §49 →（checkpoint ∥ Issue 同步）→ T7 收口材料 → 论文主线（文献→图表→写作）；OPT-1/OPT-2 旁挂于项目所有者决策之后、不阻断主线任何一步。

## 6. 边界声明

本报告为计划文档：不改变任何授权状态与永久边界；§2 两项在项目所有者书面决策前一律不得执行；第一层全部步骤零 GPU、零源码改动、不触碰冻结产物与 Gate A/E7 原始数据。

报告路径：`reviews/plan_next_steps.md`。
