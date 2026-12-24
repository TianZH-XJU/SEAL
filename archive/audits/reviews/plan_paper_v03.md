# 本轮收尾计划与 v0.3 打磨清单（SEAL 主循环第五角色：Plan）

> 审计人：下一步计划（Plan）。日期：2026-11-30（UTC+08:00）。
> 输入（只读）：`reviews/da_paper_draft_verdict.md`（里程碑 CLOSED `PAPER_DRAFT_v0.2_AUDITED`；EA N1-N4 转 Plan；§1.5 轮末记账四项；§1.3 OPT-2 编号消歧）、`reviews/ea_paper_draft.md`（§7-N1..N4 + §1 数值面 12/12）、`reviews/ca_paper_draft.md`（§9-§10 遗留可选项）、`reviews/rm_paper_draft.md`（§4 浏览器残留 / §5 台账预告）、`PAPER_DRAFT.md` v0.2（HEAD `b2b7d8d`）、`T7_CLOSURE_MATERIAL.md` §6、`ACL_PAPER_GAP_ANALYSIS.md`、`SEAL_48H_LEDGER.md`、`checkpoints/seal_48h_checkpoint.json`、OPT-2 全仓检索、git 状态（3 份未跟踪审计报告）。
> 方法：只读取证。**本文件为唯一写入**；未改源码/数据/冻结产物/其他报告，未运行 GPU。
> 职权：Plan 只登记、不执行落账（记账四项由主进程按 §2 执行）；不授权任何新实验；OPT-1..4 全部旁挂。本报告零新数值——§1 中出现的 1.1026/1.1022、3.91-4.25%、45-47% 均为既有裁定产物（`formal_t3_summary.json`、EA formal §0/§2.5、预注册原窗）的写全/转录，非新值。

---

## 0. 结论速览

里程碑 **CLOSED `PAPER_DRAFT_v0.2_AUDITED` 维持**（EA N1-N4 非阻塞，EA/DA 双明示不构成闭环前置）。本轮收尾 = ①登记 v0.3 打磨清单（§1）→ ②轮末记账四项按 §2 顺序由主进程执行 → ③OPT-2 编号按 §3 以 T7 §6 为准统一 → ④下一轮 CPU 主线：ACL 差距表十维度再闭环 → artifact 打包清单 → v0.3 提交（§4），泛化/统计/质量三缺口如实标"须新授权或属披露型"（§4.4）。禁止项复述见 §5。

---

## 1. v0.3 打磨清单（EA N1-N4 + CA 遗留可选项；全部措辞/标签级，不触及任何裁定数值）

行号指 `PAPER_DRAFT.md` v0.2（HEAD `b2b7d8d`）。每项 ≤ 一句编辑，均为非阻塞：漏做不阻断任何闭环，全做亦不产生新证据。

| # | 来源 | 位置 | 现文 | 修改方向 | 边界 |
|---|---|---|---|---|---|
| P1 | EA N1 | L82 机制段 | "Compounding **the two dilutions** (kernel slice within stage, stage within decode)" | 改 "the **stage-level and decode-level** dilutions"，或加半句 "(the in-situ layer is T2 row 1)"；两法可并用 | 防"双层"误读；禁退回旧"双层/≤1.10×"口径（红线 #5）；第①层 in-situ 内容与 <1.06× 上限不动 |
| P2 | EA N2 | L14 摘要 / L64 T2 Share 行 | "4.0-4.3% of decode TPOT" | **保留 4.0-4.3%（链条标准化裁定带）为主口径**，T2 加注 "(chain-standardized band; underlying EA-formal values 3.91-4.25%; no derived band moves)"；摘要可仅加 "chain-standardized"（详见 §1.1） | 不改裁定带本身；派生带零变动（3.91% → Amdahl 1.0178 仍落 1.018-1.026 内） |
| P3 | EA N3（=CA 建议 #6） | L90 §6 OPT 句 | "registered as follow-ups under the same audit protocol" | 收紧为 "registered as follow-ups **pending a new five-role authorization loop; this draft authorizes none**"（与 footer L106 对齐） | 红线 #8 措辞收紧；OPT 处置状态不变（旁挂未授权） |
| P4 | EA N4 | L12 摘要自标 | "draft, ~140 words"（实 ~195） | 改 "~195 words" 或删去自标 | 零风险 |
| P5 | EA N4（后半）/CA §10.3 | L27 C3 / L94 §7 | 单引 named 口径 | 对齐双口径 "(named 4.0-4.3% / in-window 5.2-5.7%)" | 可选项、优先级最低（派生已在摘要/T2 展示） |
| P6 | CA §10.3 | L67 T2 被拒朴素行 | "would predict ~1.10x" | 写全 "1.1026/1.1022（`formal_t3_summary.json` 原序）"，保持 rejected 身份与拒绝理由 | JSON 转录；身份不变 |
| P7 | CA §9.1 #8 残留 | L71 T4 H5 | 修正值 42.5-45.2% 已全稿一致、溯源未写 | 加 "(pre-registered window 45-47%; corrected on EA recomputation)" | 预注册原窗转录；终裁不变 |
| P8 | DA §1.3 | `T7_CLOSURE_MATERIAL.md` §6 表下 + 存活文档 | OPT-2 裸编号两义 | 按 §3 统一方案加消歧注 | 历史报告一律不动 |
| P9 | 版本位 | L1 / L106 | "v0.2" | 升 "v0.3" + 一行打磨记录（EA N1-N4 + CA 可选项落位） | — |

可选低优先追加（CA 一轮建议 #5/#7 残留，非 DA 登记项，主进程自定）：L43 unattributed "(7.8%)" 写区间 "7.3-7.9%" 并补归组率 92.3%（均为 EA §A 裁定值转录）。

### 1.1 N2 处理方式裁定建议（3.9-4.3% vs 4.0-4.3%）

- **选项 A（建议采纳）：保留 4.0-4.3% 为主口径 + 加底层披露注**。理由：① 4.0-4.3% 是 E13 台账以降**全链一致**的链条标准化裁定带（DA formal、`plan_next_steps.md`、`plan_paper_draft.md`、`plan_e14_closure.md`、CA §1.1 同带），草稿单独改主口径会造成"草稿 vs 全链审计文本"数字不同源，制造新的对账差异——比 0.09pp 的 cosmetic 下沿差更重要；② v0.3 约束是"不触及裁定数值"：加注为纯披露，改主口径即触及裁定带呈现；③ 诚实性由注满足（底层 3.91%/4.25% 不再隐没，EA N2 的关切闭合）；④ 派生带双方向验证零变动（1.0178 仍落 1.018-1.026 内，上限/包络/方向全不变）。
- **选项 B（EA 字面建议之一，不推荐）**：摘要主口径改 "~3.9-4.3%"。引入草稿内（摘要 vs T2）与草稿 vs 台账双值并存，须额外解释舍入来源；仅当所有者明确要求以 EA 口径为主时采用，且届时 T2 仍保留 4.0-4.3% 并加同注。
- 判定依据：EA N2 自述"不改亦不损任何派生带"；DA §1.1 判定其为链条标准化裁定带、非阻塞。**P2 按 A 案登记。**

---

## 2. 轮末记账四项执行顺序（主进程执行；Plan 只登记）

**顺序：① 台账 §8 → ② checkpoint 四字段 → ③ chrome close_page（任意时点，可最先或并行）→ ④ 单次提交（必须最后）。**
理由：①② 是状态文件，须先落盘才能被 ④ 一并固定；③ 与仓库无关（惰性页释放 ~0.3 GB RAM，无仓库痕迹）；④ 最后执行、单次提交收全本轮全部产出，固定一个干净基线（E14 轮 P0-8 先例）。DA 的 ①-④ 编号是逻辑分组而非严格时序，唯 ④ 必须收尾。

**① `SEAL_48H_LEDGER.md` 补 §8 论文草稿轮小节**（建议内容，沿用 §6/§7 五行格式）：

| 项 | 记录 |
|---|---|
| 执行 | 纯文档轮零 GPU：`PAPER_DRAFT.md` v0.1（`c2e9ecd`）→ v0.2（`dbb4044`/`89d25fa`/`b2b7d8d` 一词修复）；CA 11 必修 → 复审余 3 → 终审余 1 词全闭环 |
| 结论 | 里程碑 **CLOSED `PAPER_DRAFT_v0.2_AUDITED`**：`NEGATIVE_RESULT_WITH_MECHANISM` 成稿（七节 + T1-T5 + References + 八红线；1.809× 与 1.03× 并列、两级堵塞点、三层稀释双口径、Amdahl 双带、被拒朴素行、H1-H8 计数证伪、roofline 四 p50 全落位） |
| 审计 | CA PASS（`ca_paper_draft.md` §10.3 预签 + DA diff 级确认）、RM PASS（`rm_paper_draft.md`）、EA **DRAFT_EVIDENCE_PASS**（`ea_paper_draft.md`，0 实质 + 4 非阻塞 N1-N4）、DA **CONTINUE + CLOSED**（`da_paper_draft_verdict.md`）、Plan（`plan_paper_v03.md`） |
| 状态 | EA N1-N4 + CA 遗留可选项登记为 v0.3 打磨清单（`plan_paper_v03.md` §1）；OPT-1..4 全部旁挂（须新五角色闭环）；下一 CPU 主线 = ACL 差距表再闭环 → artifact 打包 → v0.3 提交 |

**② checkpoint 字段**（建议值 = DA §1.5；`permanent_boundary` 零改动，其余字段不动）：
- `current_round`: 11 → **12**；`current_phase`: `LITERATURE_FULLTEXT_DONE` → **`PAPER_DRAFT_V0_2_AUDITED`**；`next_task`: `PAPER_DRAFT_FIVE_ROLE_AUDIT` → **`PLAN_V03_POLISH_AND_BOOKKEEPING`**；`updated_utc`: 回填实际轮末时戳。

**③ chrome-devtools 残留页 `close_page`**（RM §4）：仅 1 个 arxiv 页（2609.36529v1，~264 MB 惰性驻留，非本轮泄漏）——释放即可，可在 ① 前后任意时点执行，无仓库痕迹、不入提交。

**④ 单次提交（最后）**：`reviews/rm_paper_draft.md` + `reviews/ea_paper_draft.md` + `reviews/da_paper_draft_verdict.md` + `reviews/plan_paper_v03.md`（本报告，DA ④ 项的自然扩展——第五角色产出同属本轮基线，历轮惯例）+ `SEAL_48H_LEDGER.md`（§8）+ `checkpoints/seal_48h_checkpoint.json`（② 字段）。一次固定基线；不混入任何源码/数据/冻结产物/历史日志改动。

---

## 3. OPT-2 编号统一方案（记账级，状态零变动）

- **权威源 = `T7_CLOSURE_MATERIAL.md` §6 处置表**（现行）：OPT-1 = T4 30-block 独立配对 TPOT + bootstrap CI；**OPT-2 = 第二模型规模/第二硬件泛化**；OPT-3 = launch-gap 无插桩直测；OPT-4 = GEMV/GEMM 权重流 microbench（**含 mlp 反差复核**——即旧 OPT-2 项已并入此行）。四项全部"须新五角色闭环、当前未授权"，处置状态不变。
- **旧义（mlp 反差 microbench）仅存历史报告，一律不动**（回改即伪造历史）：`reviews/plan_next_steps.md` L36/L70、`reviews/da_e14_verdict.md` L4/L27、`reviews/plan_e14_closure.md` L4/L126/L138、`reviews/plan_supervisor_init.md` §1142。
- **消歧注落点（v0.3 顺带，仅存活文档）**：
  1. `T7_CLOSURE_MATERIAL.md` §6 表下加一行编号注："本表为 OPT 编号唯一权威源；历史报告（`plan_next_steps.md`/`da_e14_verdict.md`/`plan_e14_closure.md`）中的 OPT-2 指 mlp 反差 microbench（已并入本表 OPT-4'含 mlp 反差复核'），本表 OPT-2 = 第二模型规模/第二硬件泛化。"
  2. `PAPER_DRAFT.md` 未受污染（仅引 OPT-3/4，两义全仓一致）——维持"裸编号 + 文字"格式；v0.3 若依 CA 建议 #6 口径在 §6 补 OPT-1/OPT-2 占位，裸编号必须旁附文字（如 "OPT-2 (second-scale/hardware generalization)"）。
  3. 其后所有新文档通则：裸 OPT-n 一律旁附文字说明；遇编号冲突以 T7 §6 为准。
- **不变项**：四项处置状态（全部未授权旁挂）、草稿 OPT-3/4 现有引用、四份历史报告原文。

---

## 4. 下一轮 CPU 主线排序（零 GPU，"不要停"覆盖）

**排序：ACL 差距表再闭环 → artifact 打包清单 → v0.3 提交**（= DA §2 指针 2 次序；v0.3 提交居末位，把全部 CPU 收尾改动一次固定）。

### 4.1 `ACL_PAPER_GAP_ANALYSIS.md` 十维度再闭环（建议最终状态）

| # | 维度 | 再闭环后状态 | 缺口属性如实标注 |
|---|---|---|---|
| 1 | 研究问题 | ✅ 无剩余 | — |
| 2 | 机制证据 | ✅（E13+E14 双闭环，两级堵塞点） | — |
| 3 | 统计严谨 | ◐ | **须新授权（OPT-1）或属披露型**：草稿已如实披露 n=5 相关/无 CI；关闭须 OPT-1 GPU 新授权，可选增强 |
| 4 | 理论量化 | ✅（实测占比代入 Amdahl，双带包住观测） | — |
| 5 | 对照公平性 | ◐→**证据面闭合** | grep=0、CuTe SM90+、"fair, same recurrences" 已散载 §1/§2/§4；余为 v0.3 归拢成段（措辞级，零新证据） |
| 6 | 泛化性 | ✗ | **须新授权 GPU 的硬缺口**（OPT-2 T7 §6 义：第二规模/硬件）；否则 claim 恒久限定（草稿已限定） |
| 7 | 质量/长上下文 | ✗ | **披露型缺口**：LAMBADA/RULER 未评测已如实披露（红线 #7）；关闭须新授权评测 |
| 8 | 文献深度 | ◐→**实质达标** | 6 篇全文支撑定位；余 4 篇按需（草稿已摘要级诚实引用并排除数学定位） |
| 9 | 可复现 artifact | ◐ | 纯 CPU 投稿准备项（§4.2 执行） |
| 10 | 写作 | ✗→◐ | v0.2 七节+T1-T5+References+八红线已四关审计；余 v0.3 打磨 + 投稿格式/图表 |

统计口径段同步更新：**✅=3（#1/2/4）+ 证据面闭合=2（#5/8，余注记级）+ ◐=3（#3/9/10）+ ✗=2（#6/7）**；"ACL 级别结果"**尚未 100% 达成**；无死锁（CPU 路径全部可继续且被"不要停"覆盖，GPU 项全部有主、待所有者决策）。

### 4.2 artifact 打包清单（#9，纯 CPU，投稿准备项）

1. **一键复现脚本/README**：microbench、Gate A、E7 TPOT、E13 矩阵、E14 census 的命令、参数与执行顺序；**明标"验证性重跑属 GPU、须新授权"——打包本身零 GPU**。
2. **环境指纹**：GPU 型号/驱动、CUDA/Triton/torch 版本、tokenizer pin SHA（`d02ad6cb…`）、seed/token 序列、`TRITON_DEFAULT_FP_FUSION=0` 等环境开关。
3. **数据表**：`e14_kernel_census.json`/`e7_recomputed_stats.json`/microbench JSON 入包索引 + 冻结 21 清单 SHA256 manifest + T1-T5 表格数据化。
4. **审计链索引**：66+ 报告 + 五角色签署指针（`AUDIT_CLOSURE`/各 verdict 汇总行）。
5. 边界：不重跑任何实验、不改冻结产物；仅产出清单/脚本/manifest 文档。

### 4.3 三缺口如实标注（不可 CPU 关闭，防"打磨伪装成进展"）

泛化（#6）= **须新授权 GPU**；统计（#3）= OPT-1 **须新授权**（或维持披露型成立）；质量（#7）= **披露型缺口**（关闭须新授权评测）。三者全部待所有者决策 + 新五角色闭环，本轮与下一轮 CPU 路径均不触碰；CPU 路径只关闭 #5/#8（注记级）、#9（打包）、#10（打磨）。

### 4.4 v0.3 提交（排序末位）

`PAPER_DRAFT.md` 按 §1 清单打磨 + T7 §6 消歧注 + §4.1 ACL 改动，完成后按文档轮惯例走轻量审计链（CA diff 级复核 + RM 零 GPU 核验 + EA 数值抽验 + DA 偏离裁定；`b2b7d8d` 一词修复先例）再提交固定基线。EA N1-N4 不构成任何闭环前置（EA 签署/DA §1.1 双明示）。

---

## 5. 禁止项复述（本轮与下一轮全程有效）

1. **GPU 全项旁挂**：任何 GPU 运行——OPT-1/2/3/4、泛化第二硬件/模型、LAMBADA/RULER 质量评测、T4/T5b/T6、CUDA Graph——须所有者新决策 + 新五角色闭环；"严禁等我审批 / ACL 级结果前不停"不构成扩权（DA formal §1.2 原则，第四次维持）。
2. **八红线全部保持**（草稿前置块 / DA literature §1.3）：禁 speedup/门槛翻转（~1.10× 仅以被拒身份出现）；1.809× 与 1.032653×/1.026383× 永并列禁拆单报；12 采集非独立、E7 n=5 相关、禁 bootstrap/CI/模型级区间估计；census≠TPOT、禁单引 span 当计算占比、禁跨层相加、禁写"recurrent 是瓶颈"、r3 核时长必带 CUPTI 标注、禁 `LAUNCH_BOUND_CONFIRMED`；三层稀释口径禁退回旧"双层/≤1.10×"；六"不可声称" + Kimi/KLA 标 server/FLA 栈 + 无阶段归因 + GDN-2 正面引（目录级）；单模型/单 GPU/质量未评/带宽 vendor spec/FT-6 目录级披露；草稿与 v0.3 均不授权任何实验。
3. **历史与产物不动**：不改源码/数据/冻结产物/E2/E8/Gate A/E13/E14 原始产物；不回改历史记录与既有审计报告（含 OPT-2 旧义所在四份历史文档）；v0.3 打磨不得伪装成新证据；不得借 EA 注记未修为由阻断既已签核的闭环；DA 之外不得代行裁定。
4. **记账边界**：ledger/checkpoint 仅按 §2 字段更新，`permanent_boundary` 零改动；单次提交不混入源码/数据/冻结产物。

---

## 6. 边界声明

本计划不改变任何授权状态与永久边界：算子 1.809× 与模型 1.032653×/1.026383× 并列；系统门槛 FAIL/NO-GO 不翻转；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结；质量非劣未证；LAMBADA/RULER 未评测；census ≠ TPOT/CI；无 GPU 运行授权（OPT-1..4 均须新五角色闭环）。

报告路径：`reviews/plan_paper_v03.md`。
