# ACL 级分析论文差距分析与计划（只读评估，不授权任何新实验）

> 日期：2026-11-30（UTC+08:00）。HEAD `3b7c54f107586d6cbfaccdf5e41712167661305b`（已核验 local/remote 一致、dirty=0、0/0）。
> 性质：**文档级分析**。不运行 GPU、不改源码、不改变任何授权状态与永久边界。
> 回答三个问题：(1) 离 ACL 级分析论文还差多少内容；(2) 与专家分析的差距；(3) 计划。

## 0. 一句话结论

**当前不是"差写作"，而是"差核心实验证据与机制"。** 已有：一个经过 correctness 验证的 1.809× 算子原型、一个诚实的模型级 1.03× 负面观察、一套可用的阶段标记工具链（Gate A 通过）。还缺：正式 T3 机制诊断、T4 独立配对统计、（条件触发的）单机制优化与复测、泛化性/质量补充、以及从零开始的论文写作与全文文献阅读。若机制做实，具备投系统/分析向会议的潜力；若机制未解，ACL 主会不成立，现实出口是 workshop/负面结果短文。

## 1. 当前资产清单（每项有证据指针）

| 资产 | 内容 | 证据 |
|---|---|---|
| 算子原型 | single-read fused recurrent decode，FLA oracle correctness，0 spills，1.809×（bv16/w8），state 读+写 6→4 MiB，launch 2→1 | `results/microbench/fused_bv16_w8_profile.json`、`reviews/data_analyst_e6.md` |
| 模型级负面观察 | E7：L128 1.032653× / L512 1.026383×，但 n=5 同 state 轨迹、顺序固定 | `results/end_to_end/decode_check_L*_S16.json`、`e7_recomputed_stats.json` |
| 阶段标记工具链 | Gate A：7 标签全识别（6×ok count=96 + derived host gap）、finite、state=24、rel_logits=0.0、chrome trace | `results/end_to_end/gateA_*`、`phase1_correctness_state_snapshot.json`、PS §47 |
| 数据与审计合同 | 统一字段清单、五层计量不相加、exit 直捕要求、RM 阈值 | `DATA_CONTRACT_FIELDS.md`、`T3_APPROVAL_PACKET.md`、`FORMAL_T3_APPROVAL_REQUEST.md` |
| 文献边界 | 10 篇已核实摘要（核心 1 + 相关 9），9 类 novelty 重叠风险已识别；**已读全文=6（2026-11-30：核心 1 + 相关 5，`LITERATURE_FULLTEXT_NOTES.md`）** | `RELATED_WORK.md` §1–§4、`LITERATURE_FULLTEXT_NOTES.md` |
| 基线空缺证据 | vendored FLA `triadic_gdn/` 无 `fused_recurrent`（grep=0）；官方 CuTe 仅 SM90/100/103，SM86 不可用 | `RELATED_WORK.md` §3 |
| 审计链 | R1–R5 四角色按序审计 + PS §41–§47，66 份报告 | `reviews/round*_*.md`、`reviews/plan_supervisor_init.md` |
| 现有写作 | `FINAL_REPORT.md`（实测 4,007 字符 / 6,039 字节，结论/证据/限制/贡献/边界）；`RESEARCH_STATUS.md`（权威状态）；**无论文草稿、无图** | 文件长度已实测 |

## 2. ACL 级要求逐项对照

| # | 维度 | 状态 | 差距与所需工作 |
|---|---|---|---|
| 1 | 研究问题 | ✅ 已有 | "局部算子加速为何不能传递到模型 decode"成立且未被 RELATED_WORK 覆盖 |
| 2 | 机制证据（**最关键**） | ✅ **已闭环且升级（2026-11-30 E14）** | 正式 T3 归因矩阵（E13）+ kernel census（E14）：**两级堵塞点**——wall 级 host launch/dispatch ≥45.0-52.2%（下界，`MIXED_GPU_LAUNCH` 0.4782-0.5503）+ GPU 级 GEMV/GEMM 权重流家族 75.0-77.6%（MLP 42.5-45.2% 最大，recurrent 仅 9.9-11.5%）；roofline gap 38.5-39.8×；H1-H8 终裁与计数证伪如实落账 |
| 3 | 统计严谨 | ◐ 部分 | E7 n=5 相关样本不可用于 CI；T4 30 paired blocks 可选（结构性上界已证 ≪1.2×，统计确认属增强非必需，待所有者决策） |
| 4 | 理论量化 | ✅ **已闭环（2026-11-30）** | Amdahl 已用实测核占比（~4-5.7% TPOT）代入并给出区间带；不再依赖 6% 假设算例 |
| 5 | 对照公平性 | ✅ **已闭环（2026-12-01）** | two-pass = 同 recurrence/dtypes/协议、仅执行策略不同（PAPER_DRAFT v1.0 Baseline fairness 段）；FLA 无 fused_recurrent（grep=0）+ CuTe SM90+ 佐证"最强可得公平对照"；10 篇全文确认无更公平对照可引 |
| 6 | 泛化性 | ✗ 缺 | 单模型（E4 383M）、单 GPU（RTX 3050 Ti 4GB SM86）、单 workload；至少需第二规模/第二硬件或严格限定 claim |
| 7 | 质量/长上下文相关性 | ✗ 缺 | LAMBADA/RULER 未评测、质量非劣未证明；tokenizer 已 pin（`d02ad6cb…`），条件具备但未执行 |
| 8 | 文献深度 | ◐ **已升级（2026-11-30）** | 已读全文 **0→6**（核心 Triadic + GDN/Kimi/HLA/KLA/GDN-2，公式级溯源笔记 `LITERATURE_FULLTEXT_NOTES.md`）；ACL 级还需 2-4 篇补读（DeltaProduct/KDN/CCQ/SDM 按需） |
| 9 | 可复现性 | ✅ **已闭环（2026-12-01）** | `ARTIFACT_PACKAGE.md`（一键复现命令序列 + 审计链 per-阶段索引）、`ENVIRONMENT_FINGERPRINT.json`（脱敏实采）、`DATA_TABLE_INDEX.json`（机器可读索引：gateA 2/formal 12/census 1/opt3 9/opt4 3/correctness 3）、`scripts/artifact_index.py`；copy-only 零重跑零覆盖 |
| 10 | 写作 | ◐ **v1.0 投稿候选 + 出口建议已备（2026-12-01）** | `PAPER_DRAFT.md` v1.0（七节+T1–T5+10 条 References 终版）；`B4_VENUE_RECOMMENDATION.md`：默认 `WORKSHOP_OR_ARXIV_FIRST`，用户三项解锁后升 Findings→主会（★★★★☆）；剩余=LaTeX 化（纯机械） |

**统计口径（2026-12-01 b-4 执行后终态）**：十维度 **✅5**（#1/#2/#4/#5/#9）、**◐4**（#3 统计、#8 文献 10 篇全文、#10 写作 v1.0 候选+出口建议已备、——不，#10 计 ◐ 因 LaTeX 化未做）、更正：**✅5 / ◐3 / ✗2**（#6 泛化、#7 质量为用户门控）。**CPU 可达集经 b-1/b-2/b-4 后真正穷尽**——剩余仅用户门控三项（泛化/T4 统计/质量解冻）与 LaTeX 机械工作。四层证据链完整支撑 `NEGATIVE_RESULT_WITH_MECHANISM`；出口默认 `WORKSHOP_OR_ARXIV_FIRST`。

## 3. 与专家分析的差距

1. **专家不会把机制未解当主结果**：会先设计判别性实验区分"recurrent 占比小 / projection-GEMV 主导 / host launch gap"三个假设（执行树 §5 分支 A–E 已是骨架），用一次同协议 profile 收敛到单一机制，而不是停留在解释性 Amdahl 算例。
2. **配对独立设计从第一天开始**：不会出现 E7 那种同轨迹 n=5、顺序固定、事后才承认统计不足的设计。
3. **量化插桩失真**：会专门检查"有插桩 vs 无插档"的相对排序稳定性，确认 profiler 不改变结论方向。
4. **把假设换成测量**：用实测 stage 占比代入 Amdahl，报 CI 与敏感性，而不是假设 6%。
5. **正面处理单硬件限制**：要么补第二个硬件/模型规模，要么把 claim 明确限定在"消费级 SM86 单模型"并解释其含义。
6. **知道负面结果的分级**：`WITH_MECHANISM` 才是论文级贡献；`MECHANISM_UNRESOLVED` 只能投 workshop/短文——所以专家会把资源押在机制实验上，而不是继续调 tile。

## 4. 计划（依赖顺序 + 门槛 + 量级）

| 阶段 | 内容 | 前置 | 产出/出口 | 量级估计 |
|---|---|---|---|---|
| P0 | PS 明确 YES | 你/PS 决策（**当前唯一硬阻塞**） | 正式 T3 获批 | 即时 |
| P1 | 正式 T3：L128/L512×两模式、S=8、每配置 3 次非独立短采 | P0 + 完整 RM | `DIAGNOSTIC_COMPLETE_WITH_MECHANISM` / `NO_SINGLE_DOMINANT` / `INCONCLUSIVE` | 1–2 天（含审计链） |
| P2 | T4 优化前独立 paired TPOT（30 blocks、AB/BA、CI 对 1.2×） | P1 完成 + **新 PS YES** | 模型级收益的统计判定 | 2–4 天 |
| P3 | 机制分支：T5a 单一可证伪提案 → T5b 一次一机制（≤2 轮）→ T6 复测 | P1 有可干预机制 + P2 基线 + **新 PS YES**（T5b/T6 各须单独审批） | `NEGATIVE_RESULT_WITH_MECHANISM`（最强论文形态）或两轮后收口 | 1–3 周 |
| P4 | 论文专用补充：全文文献阅读（核心+5–8 篇）、第二规模/硬件（若可得）、质量中立受控检查、artifact 打包 | 与 P2/P3 并行 | 泛化与相关工作深度 | 1–2 周 |
| P5 | 写作：图表（阶段时间线、paired 森林图、Amdahl 实测对比）+ 全文 | P1–P4 | 可投稿草稿 | 3–6 周 |

**总计**：若 P0 立即解锁且机制顺利，约 **6–10 周**到可投稿；若 P1 得 `INCONCLUSIVE` 或 P3 两轮无效，ACL 主会不成立，转 workshop/技术报告（P4/P5 相应缩减）。

## 5. 发表现实评估（三种出口）

1. **机制明确的负面结果**（T3+T4+T5/T6 全通）：可投 ACL/EMNLP 系统与分析向 track 或 ML 系统会议；novelty 由 RELATED_WORK 的 9 类重叠风险反面支撑（无人做过"传递边界"分析）。
2. **机制未解的负面结果**：只能 workshop/短文/技术报告，如实标注限制。
3. **INCONCLUSIVE**：不可发表为分析论文，只能作为工程报告。

## 6. 边界（不变）

算子 1.809× 与模型 1.032653×/1.026383× 并列；系统门槛 FAIL / NO-GO；Stage7 `BLOCKED_BY_ENV`；Stage8 `CLOSED_NO_GO`；E2/E8 冻结；质量非劣未证；LAMBADA/RULER 未评测；已读全文=6（2026-11-30 起详 `LITERATURE_FULLTEXT_NOTES.md`）；本文档不授权任何实验。
