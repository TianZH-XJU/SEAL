# Round 6 — Experiment Results Auditor（EA）审计报告（3/4，CA → RM → EA → DA 串行，只读）

- 角色/顺序：SEAL 主循环 EA；在 R6 CA PASS（`reviews/round6_ca.md`，F1–F3 修正后复审 PASS）、RM PASS（`reviews/round6_rm.md`）之后、DA 之前完成。本报告为唯一允许写入。
- 只读声明：仅用 `glob`/`read`/`grep`/只读 `Get-Content`/`Select-String`（含独立 UTF-8 字节解码复核）；**未改源码/数据/台账/checkpoint/其他报告，未运行 GPU/benchmark，未启动任何实验，未构造任何统计量**。写入仅本报告一个文件。
- 审计对象：`ACL_PAPER_GAP_ANALYSIS.md`（未跟踪新文档）——**文档级差距分析**，非实验结果；本报告按"已有/缺失陈述 ↔ 原始证据"逐项核对，不审写作质量本身。
- 审计时刻：2026-11-30（UTC+08:00）；工作目录 `D:\experiment-tzh`；HEAD `3b7c54f107586d6cbfaccdf5e41712167661305b`（与 R6 CA/RM 基线一致）。

## 1. "已有/缺失"陈述逐项对照原始证据 — PASS

| 文档陈述 | 独立核验（本 EA） | 判定 |
|---|---|---|
| 算子 1.809×（bv16/w8）、0 spills、state 读+写 6→4 MiB、launch 2→1 | `two_pass_rerun.json` p50=101.88800096511841 µs ÷ `fused_bv16_w8.json` p50=56.32000043988228 µs = 1.809×（逐位复算）；`fused_bv16_w8_profile.json` `fused_n_spills=0`；two_pass 读 4,194,304B+写 2,097,152B=6 MiB → fused 2,097,152B+2,097,152B=4 MiB；`launch_count` 2→1 | 一致 |
| E7 L128 1.032653× / L512 1.026383×，n=5 同 state 轨迹、顺序固定 | `e7_recomputed_stats.json` `1.0326526851682796`/`1.0263832374112531` 逐位吻合（文档按 6 位舍入）；`decode_check_L128_S16.json`/`_L512_` 每 mode（reference/two_pass/fused）恰 5 个样本同文件（同轨迹），p50 与 stats JSON 全等；T4 草案 §5、执行树 §0 同口径 | 一致 |
| Gate A 7 标签（6×ok count=96 + derived host gap）、finite、state=24、rel_logits=0.0、**仅 n=1 标记可用性** | `gateA_summary.json`（7 标签、`finite=true`、`state_count=24`、每 mode 恰 1 次 run：fused_r1/two_pass_r1）；`gateA_fused_r1_meta.json` 6×`ok`（各 `count=96`）+1×`derived`；`phase1_correctness_state_snapshot.json` `rel_logits=0.0<0.05`；summary 自带 note "checks stage-marker availability only; NOT a TPOT/bottleneck measurement" | 一致 |
| `formal_*` 产物=0、正式 T3 未运行 | 全仓 glob `**/formal*` 无结果产物命中；`FORMAL_T3_APPROVAL_REQUEST.md` 标题即 "PLANNING ONLY / NOT AUTHORIZED"；与 RM §1 扫描一致 | 一致 |
| 质量非劣未证、LAMBADA/RULER 未评测 | `FINAL_REPORT.md:29/45`（LAMBADA 20 例探针 EM=0 属协议不可达、未形成可用证据）、`PROJECT_STATUS.md:28`、执行树 §0 永久边界三处同口径 | 一致 |
| 已读全文=0 | `RELATED_WORK.md:11`（已读全文=无）、`:49`（仍未读全文）、执行树 §0.31（全文阅读数为 0） | 一致 |
| FLA 无 `fused_recurrent`（grep=0）、CuTe 仅 SM90+ | 本 EA 独立 grep vendored `fla/ops/triadic_gdn/` 全部 5 个 .py：0 命中（目录恰 chunk/chunk_bwd/chunk_fwd/naive/__init__）；`cute-triadic-gdn/README.md:8` "Hopper (H100, sm90) and Blackwell (sm100/sm103)"，无 SM86 | 一致 |
| 文献 10 篇（核心1+相关9）、9 类重叠风险 | `RELATED_WORK.md` 证据分级表合计 10 篇；§4.2 列 9 类（DeltaRule chunkwise/Householder/KDA/erase-write 解耦/Kalman/读侧 covariance/稀疏寻址/key-norm/高阶 scan） | 一致 |
| `FINAL_REPORT.md` 实测 4,007 字符 / 6,039 字节（F1 闭环值） | 本 EA 独立 UTF-8 字节解码：`chars=4007`、`bytes=6039`，逐位一致 | 一致 |
| tokenizer pinned `d02ad6cb…`；E4 383M；RTX 3050 Ti 4GB SM86 | `gateA_fused_r1_meta.json:17` `d02ad6cb9dd2c2296a6332199fa2fdca5938fef0`；`FINAL_REPORT.md:8` 383M；`environment_manifest.json` "NVIDIA GeForce RTX 3050 Ti Laptop GPU" | 一致 |
| 审计链 66 份报告 | 文档写作时点 `reviews/*.md`=66（现因本轮 CA/RM/EA 报告递增，CA 已核当时点数） | 一致 |

## 2. 三类越界风险核查 — PASS

- **未把 Gate A n=1 当机制/TPOT 证据**：§1 仅称"阶段标记工具链（Gate A 通过）"，§2 D2 明写"Gate A 只是 n=1 标记可用性，不是阶段时间分布"；全篇无任何据 Gate A 推断瓶颈/占比/TPOT 的句子。与 `gateA_summary.json` 自带 disclaimer 一致。
- **未把规划当进度**：P0–P5 全部以"前置/产出/量级估计"表格化表述；P0 标注"当前唯一硬阻塞（你/PS 决策）"，与 checkpoint `ps_formal_t3=NOT_YES`、PS §47.2（T3/T4/T5/T6 一律 BLOCKED）一致；全篇无 DONE/已执行/已授权字样；§6 末句"本文档不授权任何实验"。
- **未构造任何 CI/bootstrap**：全篇唯一涉及统计处为 §2 D3"E7 n=5 相关样本**不可用于 CI**；需 T4 30 paired blocks、AB/BA、paired log+bootstrap"——是把 CI/bootstrap 列为**未做的所需工作**，非结果宣称；无任何区间/分位数推断/p 值/重采样数值。

## 3. 10 维度状态与量级估计 — PASS

- 计数自洽：1 ✅（D1）/ 4 ◐（D4/D5/D8/D9）/ 5 ✗（D2/D3/D6/D7/D10），与 §2 统计口径行一致；每个 ✗ 均有未执行实据（`formal_*=0`、n=5 相关样本、单模型单 GPU、LAMBADA/RULER 未评测、0 页草稿），每个 ◐ 与实况相符（Amdahl 6% 系解释性算例，`RESEARCH_STATUS.md:111`"只是解释性计算，不是实测占比"；two-pass 合理 baseline + FLA/CuTe 不可用已独立复核；日志/trace/合同齐备但无一键复现）。
- **条件化表述确认**：总计行明示"**若** P0 立即解锁**且**机制顺利，约 6–10 周到可投稿"；各阶段量级（1–2 天/2–4 天/1–3 周/1–2 周/3–6 周）列名即"量级估计"，全部以 PS YES + 新审批为前提，无任何承诺性/完成性措辞；P3 出口"或两轮后收口"保留失败分支。未执行实验均以"缺/未运行/未证"表述，未发现任何一处把估计写成承诺。

## 4. 计划 P0–P5 门槛与依赖 — PASS（F1–F3 闭环后）

- **P0**（PS 明确 YES，唯一硬阻塞）：与 `FORMAL_T3_APPROVAL_REQUEST.md`（NOT AUTHORIZED、生命周期含 PS YES）、PS §47.2/§47.5、执行树 §11 行 3 一致。
- **P1**（P0 + 完整 RM；L128/L512×两模式、S=8、每配置 3 次非独立短采；三分类出口）：与 FORMAL_T3 §2（三分类）、§3（S=8、3 次短采、"非独立 TPOT 样本、无 bootstrap/CI/均值"）、§7（CA diff → EA → PS YES → RM 启用）逐项一致。
- **P2**（前置"P1 完成 + **新 PS YES**"）：与 `T4_PAIRED_TPOT_PROTOCOL_DRAFT.md:3` 前置逐字一致；30 blocks、跨门槛≤50 对、AB/BA、paired log+bootstrap、CI 对 1.2×（草案 §1–§4）一致；草案 §5 明禁"用 E7 构造独立 bootstrap CI"——文档同判。
- **P3**（前置"P1 有可干预机制 + P2 基线 + **新 PS YES**（T5b/T6 各须单独审批）"）：与 `T5A_OPTIMIZATION_PROPOSAL_SKELETON.md:3` 前置及 §4"T6 须新审批、不复用 T4 样本"、执行树 §11 行 6–7 一致；单一可证伪提案、≤2 轮、T6 复测、`NEGATIVE_RESULT_WITH_MECHANISM` 收口（执行树 §9 行 7、§1 流程图 W 节点）一致；分支 A–E 骨架确为执行树 §5。
- **机制是论文成立的前提**：§0（"机制做实…；若机制未解，ACL 主会不成立"）、§2 D2 标注"最关键"、§3.6（专家知道 WITH_MECHANISM 才是论文级贡献）、§5 出口分级——四处一贯明示，无任何"机制未解也能投主会"的暗示。
- F1 复核：`ACL_PAPER_GAP_ANALYSIS.md` L22 现值 4,007 字符/6,039 字节，与本 EA 独立 UTF-8 解码逐位一致；F2/F3 修正文本在位（L56/L57 含"新 PS YES"）。**三处 CA 修正全部确认闭环。**

## 5. 永久边界与三种发表现实出口 — PASS

- §6 边界逐项在仓且未变：1.809× 与 1.032653×/1.026383× 并列（`FINAL_REPORT.md:7–8/45`）；系统门槛 FAIL/NO-GO（`DECISIONS.md:18`）；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`（`PROJECT_STATUS.md:27–28`）；E2/E8 冻结；质量非劣未证；LAMBADA/RULER 未评测；已读全文=0。
- 三种出口与执行树 §9–§10 证据分级如实映射：① WITH_MECHANISM（`NEGATIVE_RESULT_WITH_MECHANISM`，执行树 §9 行 7/§10 四出口之一）→ 系统与分析向主会/ML 系统会议——该映射为评审判断，但其**当前不可得性**被如实标注（前置 T3/T4/T5/T6 全未运行）；② `NEGATIVE_RESULT_MECHANISM_UNRESOLVED`（执行树 §9 行 8"停止盲目优化，报告限制"）→ 仅 workshop/短文/技术报告；③ `INCONCLUSIVE` → 不可发表为分析论文（工程报告）。与 §0 一句话结论、P3 失败分支、§4 总计行（"若 P1 得 INCONCLUSIVE 或 P3 两轮无效，ACL 主会不成立"）内部自洽。
- RM §5 两项记账级观察（checkpoint `next_task` 轮次记账、`updated_utc` 陈旧）已知悉：均未升格任何授权（phase 仍 `BLOCKED_PENDING_PS_YES`、PS 仍 NOT_YES），不影响本文档任何陈述；与 P0"唯一硬阻塞"表述不冲突。归 DA 知悉即可。

## 结论

**FACTS_CONSISTENT** — 受审文档的每一条"已有/缺失"陈述均与原始证据逐位一致（含本 EA 独立复算 1.809×、E7 六位、UTF-8 字符数、FLA grep=0、CuTe README）；未把 Gate A n=1 升格为机制/TPOT 证据、未把规划当进度、未构造任何 CI/bootstrap；10 维度标记与量级均为条件化估计；P0–P5 门槛依赖与 FORMAL_T3/T4 草案/T5a 骨架一致且机制前提明示；永久边界与三种出口如实。CA F1–F3 确认闭环。允许按序进入 DA。报告路径：`reviews/round6_ea.md`。
