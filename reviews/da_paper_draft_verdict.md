# DA 主线裁定 — 论文草稿轮（PAPER_DRAFT.md v0.1→v0.2，纯文档）四关后主线裁定

> 审计人：Mainline Deviation Auditor（DA）。日期：2026-11-30（UTC+08:00）。
> 对象：CA `reviews/ca_paper_draft.md`（v0.1 CHANGES_REQUIRED 11 项 → v0.2 复审余 3 → 终审余 1 词，§10.3 预签"修后 PASS"；一词修复已落 `b2b7d8d`）、RM `reviews/rm_paper_draft.md`（PASS）、EA `reviews/ea_paper_draft.md`（**DRAFT_EVIDENCE_PASS**，0 实质问题 + 4 条非阻塞打磨注记 N1-N4）、`PAPER_DRAFT.md` v0.2（HEAD `b2b7d8d`）、`ACL_PAPER_GAP_ANALYSIS.md` 十维度、`T7_CLOSURE_MATERIAL.md` §6 OPT 处置表、`checkpoints/seal_48h_checkpoint.json`、git 状态（HEAD `b2b7d8d`，工作树仅本轮报告未跟踪）。
> 方法：只读取证 + DA 独立抽验（`git show b2b7d8d` diff 级确认一词修复；census JSON 逐字段复算 H1 比值/busy/kernels-per-step/家族 share/roofline/936 链/归组率；checkpoint 逐字段核验；OPT 编号全仓检索消歧）；**本文件为唯一写入**；未改源码/数据/冻结产物/其他报告，未运行 GPU。
> 职权边界：DA 不授权任何新实验；OPT 处置为裁定建议，GPU 执行须新五角色闭环。

---

## 0. 裁定速览

**里程碑 CLOSED：`PAPER_DRAFT_v0.2_AUDITED`**（四关齐全 + DA 独立抽验一致；EA 4 条注记非阻塞，**转交 Plan 登记 v0.3 打磨**，不作为闭环前置）。主线 **CONTINUE**（"ACL 级结果前不停"仍有效：剩余 CPU 工作 = v0.3 打磨、ACL 差距表再闭环、artifact 打包）。OPT-3/OPT-4 **维持旁挂**（"增强非必需"判定维持，须新五角色闭环）。永久边界全部不变。

---

## 1. 逐问题裁定

### 1.1 论文草稿里程碑可否 CLOSED — **可以**

- **四关齐全、次序正确**（CA → RM → EA → DA；EA 头部明引 RM 已入档）：
  - **CA 全链 = PASS 落账**：11 项必修（3 实质）→ v0.2 复审余 3 → 终审余 §10.2 一处一词级必修，同时 §10.3 预签"§10.2 修后 CA 直接判 PASS（仅 diff 级确认该一行）"。**DA 独立 diff 级确认**：`b2b7d8d` 中 `PAPER_DRAFT.md` 仅一行改动 —— T2 L64 "(kernel-window GPU busy ~10%)" → "(**profile-span** GPU busy ~10%)"，恰为 CA §10.2 指定修法；EA §1-9 与 RM 非阻塞观察 #2 交叉确认同一事实。数值面：CA ~60 项逐项对账 + References 六条 arXiv abs 外部核验 + EA 12 组独立重算（超要求的 6 组）全一致。
  - **RM PASS**：零 GPU（9 MiB / 44°C / util 0%，无 SEAL python）；4 提交纯文档、零 kernel/实验/冻结改动；冻结 21/21 完好（checkpoint + E7 SHA256 抽验全中）；工作树干净。
  - **EA DRAFT_EVIDENCE_PASS**：数值 12/12 可溯重算一致；四处叙事同口径；结论边界与 8 处上/下界方向全对；八红线逐条落位；相关工作公平（六"不可声称"零违反）；引用可溯（含 2 条 arXiv 活源复核）。0 项实质问题。
- **DA 独立抽验（census JSON 4 config 逐字段，非转抄 CA/EA）**：H1 原始比值 0.48137/0.47825 落 T4 "0.4782-0.5503" 区间且 4/4 `MIXED_GPU_LAUNCH`；busy 11.8/12.8% 落带；kernels/step 1347/1371；三链 336+336+264=936；MLP 42.9/42.5%、recurrent 10.6/11.5%、qkv 15.0/14.7% 落带；roofline floor 3.9901ms、gap 38.52/39.78×；730.6167 MiB = 766.1 MB；TPOT 153.691/158.71ms 与 T5 逐位一致；归组率 92.3%；`bandwidth_note` 原文含 "vendor spec; not measured" —— 草稿 T1/T2/T4/T5 及摘要全部一致 ✓。
- **EA 4 条注记的处置 = 转 Plan（v0.3），非闭环前置**：EA 签署明示"均为措辞/标签级、不构成 CHANGES_REQUIRED、不阻断 DA 裁定"。闭环判据是**裁定数值忠实 + 八红线落位**（CA/EA/DA 三方独立验证均过），不是零缺陷。DA 复核 N1/N2 的红线邻近性后同意非阻塞：N1 "the two dilutions" 字面计两层，但第①层 in-situ 证据已在 T2 行 1 呈现、上限写 <1.06×（非旧 ≤1.10×），CA 同句已判合规，属误读防御措辞；N2 "4.0-4.3%" 为链条标准化裁定带（E13 台账以降全链一致），EA formal 底层 3.91% 不动任何派生带（1.0178 仍落 1.018-1.026 内）。要求先修后闭环将超出登记判据，属越权。
- **裁定**：论文草稿轮 **CLOSED 为 `PAPER_DRAFT_v0.2_AUDITED`**。草稿含全部裁定数值（1.809×/1.032653×/1.026383× 并列、两级堵塞点、三层稀释双口径、Amdahl 双带、被拒朴素行、H1-H8 三处计数证伪、roofline 四 p50）与八红线，`NEGATIVE_RESULT_WITH_MECHANISM` 成稿成立。

### 1.2 "ACL 级别结果"覆盖度 — **四大件已齐；所列三项成立但不穷尽**

对照 `ACL_PAPER_GAP_ANALYSIS.md` 十维度（本轮后实况）：

| # | 维度 | 现状 | 剩余 |
|---|---|---|---|
| 1 | 研究问题 | ✅ | 无 |
| 2 | 机制证据 | ✅（E13+E14 双闭环，两级堵塞点） | 无 |
| 3 | 统计严谨 | ◐ | OPT-1（T4 paired TPOT）可选；草稿已如实披露 n=5 相关/无 CI |
| 4 | 理论量化 | ✅（实测占比代入 Amdahl，双带包住观测） | 无 |
| 5 | 对照公平性 | ◐→**证据面闭合** | grep=0、CuTe SM90+、"fair, same recurrences" 已散载 §1/§2/§4；余为归拢成段（v0.3 措辞级，零新证据） |
| 6 | 泛化性 | ✗ | **OPT-2（T7 §6 义：第二规模/硬件）**，须新授权 GPU；否则 claim 恒久限定（草稿已限定） |
| 7 | 质量/长上下文 | ✗ | **披露型缺口**：LAMBADA/RULER 未评测（草稿/红线 #7 已如实披露）；关闭须新授权评测 |
| 8 | 文献深度 | ◐→**实质达标** | 6 篇全文支撑定位；余 4 篇按需（草稿已摘要级诚实引用并排除数学定位） |
| 9 | 可复现 artifact | ◐ | 一键打包未做（**纯 CPU**，投稿准备项） |
| 10 | 写作 | ✗→◐ | v0.2 七节+T1-T5+References+八红线已审计；v0.3 打磨（EA N1-N4+CA 遗留可选项）+投稿格式/图表 |

**诚实结论**：所提"机制证据 ✅、理论量化 ✅、文献 ✅（6 篇全文）、论文草稿 ✅ v0.2"四大件成立；所列剩余三项（泛化 GPU 新授权、统计 OPT-1 可选、写作 v0.3+）成立且为主要缺口，**但不穷尽**——十维度口径另余两项未列：**#7 质量（披露型缺口）**与 **#9 artifact 打包（纯 CPU）**；#5/#8 证据面已闭合。总判定："ACL 级别结果"**尚未 100% 达成**——剩余 = 1 项须新授权 GPU 的硬缺口（泛化）+ 1 项披露型缺口（质量，可选关闭）+ 1 项可选统计增强（OPT-1）+ 纯 CPU 收尾（v0.3、差距表再闭环、打包）。无死锁：CPU 路径全部可继续且被"不要停"覆盖，GPU 项全部有主（待所有者决策）。

### 1.3 OPT-3/OPT-4 — **维持旁挂，"增强非必需"判定维持**

- 机制证据链已闭环（E13 三层稀释+Amdahl 锚 + E14 两级堵塞点），论文主叙事**不依赖** OPT-3/4：OPT-3 只把 launch 下界升为无插桩点值（注册 MIXED 语义已诚实含"可能更高"）；OPT-4 只细化 GPU 级堵塞点成因归属（in-situ 慢 2-3× 的解释）。二者不翻转任何裁定方向，属 reviewer-proofing 增强。
- 草稿以"registered follow-ups / under new audit loops"身份引之（红线 #8 合规）；EA N3 建议正文收紧为 "pending a new five-role authorization loop; this draft authorizes none" → 登记 v0.3。
- 无新五角色闭环存在；"严禁等我审批/ACL 前不停"不构成 GPU 扩权（DA formal §1.2 原则，E14/文献轮两度重申，本轮第三次维持）。与 OPT-1/OPT-2 同表同置（T7 §6 处置表，全部未授权）。
- **OPT-2 编号消歧（登记为非阻塞记账项）**：旧义 = mlp 反差 microbench（`plan_next_steps.md`/`da_e14_verdict.md`/`plan_e14_closure.md`，历史报告按惯例不动）；新义 = 第二规模/硬件泛化（`T7_CLOSURE_MATERIAL.md` §6 现行权威处置表，旧 mlp 项已并入 OPT-4"含 mlp 反差复核"；`plan_paper_draft.md` 同新义）。**草稿仅引用 OPT-3/OPT-4（两义全仓一致），未受污染**；v0.3 顺带在存活文档统一以 T7 §6 为准、裸编号旁附文字说明。

### 1.4 偏离检查 — **无偏离**

1. **草稿未把规划当结果** ✓：CA §5 零新数值零新实验；EA 12 组重算 + DA census 抽验全中；C2"预注册审计协议"描述的是已执行事实（Gate A/E13/E14 + 66+ 报告链真实存在）；OPT 项仅以 registered follow-ups 出现非结果；"likely lm_head"留疑；被拒朴素 Amdahl 行以 rejected 身份呈现。
2. **EA 注记非闭环前置** ✓（§1.1 裁定：闭环判据 = 数值忠实 + 红线落位，均已过；注记转 Plan v0.3）。
3. **不须现在补读剩余 4 篇** ✓：判据 = 草稿实际引用需要（da_literature §1.4-4）；草稿 §2 已摘要级诚实引用并 "excluded from mathematical positioning"（红线 #6 合规，EA §5 复核）；当前草稿零处引其数学细节 → 补读判据未触发，现在补读属无据 CPU 支出。
4. 除 OPT-2 编号漂移（§1.3，记账级）外，无其他实质或程序偏离。

### 1.5 永久边界与轮末记账 — **边界全部保持；记账为主进程收尾项**

- checkpoint 逐字段核验：算子 **1.809×** 与模型 **1.032653×/1.026383×** 并列；`FAIL_NO_GO` 不翻转；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 `FROZEN`（RM 21/21 复核 + 2 哈希抽验全中）；质量非劣 `NOT_PROVEN`；LAMBADA/RULER `NOT_EVALUATED`；`full_text_read=6` —— 全部未动 ✓。本轮零 GPU ✓。
- **轮末记账（主进程收尾，非 DA 职权，RM §4/§5 已预告）**：① `SEAL_48H_LEDGER.md` 补 **§8 论文草稿轮小节**；② checkpoint `current_round` 11→12、`current_phase`→`PAPER_DRAFT_V0_2_AUDITED`（建议值）、`next_task`→`PLAN_V03_POLISH_AND_BOOKKEEPING`、`updated_utc` 回填（`permanent_boundary` 零改动）；③ chrome-devtools 残留页 `close_page`（RM §4：1 个 arxiv 页 ~264MB，惰性、非本轮泄漏）；④ 提交未跟踪的 `rm_paper_draft.md`/`ea_paper_draft.md`/本报告，固定基线。

---

## 2. 结论与任务指针

**CONTINUE（主线）+ 里程碑 CLOSED `PAPER_DRAFT_v0.2_AUDITED`**。EA 4 条注记转 Plan v0.3；OPT-3/OPT-4（连同 OPT-1/OPT-2）维持旁挂。

**下一任务指针**：
1. **Plan 第五角色**：新 plan 报告登记 v0.3 打磨清单（EA N1-N4 + CA 遗留可选项：摘要词数自标、C3/§7 双口径、1.1026/1.1022 写全、H5 修正溯源句 + N3 OPT 措辞收紧 + OPT-2 编号消歧按 T7 §6）并执行 §1.5 轮末记账四项。
2. **其后 CPU 主线**（零 GPU，"不要停"覆盖）：`ACL_PAPER_GAP_ANALYSIS.md` 再闭环（#10 ✗→◐ 记 v0.2 审计完成；#5/#8 注记更新）→ artifact 打包（#9）→ v0.3 打磨提交。
3. **GPU 项一律旁挂**：泛化（OPT-2 新义）、质量评测、OPT-1、OPT-3/OPT-4 —— 待所有者决策 + 新五角色闭环，不自动执行。

**禁止清单**：任何 GPU 运行（OPT-1/2/3/4、泛化第二硬件/模型、质量 LAMBADA/RULER 评测、T4/T5b/T6、CUDA Graph）——须所有者新决策 + 新五角色闭环，"严禁等我审批/ACL 前不停"不扩权；speedup/门槛翻转/模型级区间估计（12 采集非独立、E7 n=5 相关、无 bootstrap/CI）；1.809× 与 1.03× 拆开单报；census 当 TPOT、单引 span 当计算占比、跨层相加、写"recurrent 是瓶颈"、`LAUNCH_BOUND_CONFIRMED`、r3 核时长不带 CUPTI 标注、退回旧"双层/≤1.10×"口径；声称发明 Triadic/高阶/chunkwise/state-tiling/gated delta rule/KDA kernel/key-norm/erase-write 解耦/"首次高阶或首次三阶 chunk-parallel"；引 Kimi/KLA 长上下文数字不标 server/FLA 栈+无阶段归因；引 4 篇摘要级论文做数学推导判断；引 GDN-2 附录 C.5/J 结论而不补读两节；隐去单模型/单 GPU/单 workload/质量未评/带宽 vendor spec 局限；改源码/数据/冻结产物/E2/E8/Gate A/E13/E14 原始产物；回改历史记录与既有审计报告（含 OPT-2 旧义所在历史报告）；借 EA 注记未修为由阻断既已签核的闭环、或把 v0.3 打磨伪装成新证据；DA 之外代行本裁定。

报告路径：`reviews/da_paper_draft_verdict.md`。
