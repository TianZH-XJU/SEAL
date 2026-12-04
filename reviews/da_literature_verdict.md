# DA 主线裁定 — 全文文献阅读轮收口（档位 0→6）

> 审计人：Mainline Deviation Auditor（DA）。日期：2026-11-30（UTC+08:00）。
> 对象：CA `reviews/ca_literature.md`（PASS，4 修正已落 `bfed696`）、RM `reviews/rm_literature.md`（PASS）、EA `reviews/ea_literature.md`（EVIDENCE_ADMISSIBLE）、`LITERATURE_FULLTEXT_NOTES.md`、`checkpoints/seal_48h_checkpoint.json`（HEAD `7578755`）。
> 方法：只读取证（read/grep/git/JSON 解析核验 checkpoint 语义完整性）；**本文件为唯一写入**；未改源码/数据/其他报告，未运行 GPU。
> 职权边界：DA 不授权任何新实验；OPT-3/OPT-4 处置为裁定建议，GPU 执行须新五角色闭环。

---

## 0. 裁定速览

**CONTINUE**。文献轮 **CLOSED**（`LITERATURE_FULLTEXT_DONE`，档位 0→6 成立）；主线下一任务 = **论文草稿 `PAPER_DRAFT.md`（P0，零 GPU）**，OPT-3/OPT-4 维持**旁挂增强**（须新五角色闭环，不阻断草稿）。所有者"ACL 级结果前不停"条款由 CPU 主线（草稿）持续满足，不构成对 GPU 实验的扩权。

---

## 1. 逐问题裁定

### 1.1 文献轮可否 CLOSED — **可以**

- **五角色合规**：CA PASS（6/6 公式逐字核验、档位与磁盘证据相称、范围合规 2 提交均纯文档）→ RM PASS（零 GPU、冻结 21 项 5/21 哈希复核全中、RM 明示文献轮按约定不入 run log）→ EA EVIDENCE_ADMISSIBLE（档案链 1:1 映射、FT-3/FT-5 存档+活源双重逐字命中、FT-6 目录级标注诚实不冒充、发现 1–7 全部非阻塞）。四关齐全、次序正确。
- **档位链完整（本 DA 独立核验）**：checkpoint 经 `git show bfed696` vs 工作区语义比对，仅 4 个台账字段变化——`current_round` 10→11、`current_phase`→`LITERATURE_FULLTEXT_DONE`、`next_task`→`DA_VERDICT_THEN_PAPER_DRAFT`、`permanent_boundary.full_text_read` 0→6；**其余全部逐字段相同**（1.809×/1.032653×/1.026383×、`FAIL_NO_GO`、Stage7/8、E2/E8 FROZEN、run 台账、abort 条件均未动）。JSON 为合法 UTF-8 无 BOM（HEAD `7578755` 修复后验证 parse 通过；此前 PowerShell 报错系 GBK 控制台解码伪影，非文件缺陷）。`full_text_read` 是 **RM 预告的轮末回填计数器**（rm_literature §5 明示 "Flag for round-end backfill: 0→6"），不是冻结值——0→6 属规定动作，非边界篡改。
- **工作树干净、HEAD 一致**：`git status --short` 空，HEAD = `7578755`，与 checkpoint 回填提交一致。
- **残余（非阻塞，转下一文档提交顺带）**：①`SEAL_48H_LEDGER.md` 尚无文献轮小节（RM 预告的另一项轮末回填）；②存活文档仍有 8 处陈旧 "已读全文=0"（清单见 §1.4-3）；③checkpoint `updated_utc` 仍为 2026-11-27。均不影响 CLOSED 判定。

### 1.2 下一步主线优先级 — **论文草稿先行；OPT-3/4 仍为旁挂**

- **`PAPER_DRAFT.md` 判 P0**，理由：①零 GPU、纯文档，落在既定授权惯例内（E13/E14/T7/ACL 差距同为无新授权文档步），与所有者"严禁等我审批"直接相容——条款驱动的是"不停做允许的 CPU 工作"，草稿正是该工作；②输入全部就绪：`T7_CLOSURE_MATERIAL.md`（机制+证据链+贡献表述+局限）、`LITERATURE_FULLTEXT_NOTES.md` 综合定位结论+六条"不可声称"清单、`ACL_PAPER_GAP_ANALYSIS.md` L39 三句骨架、`plan_next_steps.md` §3 五句骨架；③ACL 差距 #10（写作）是当前最大 ✗ 硬缺口（0 页草稿），而 #8（文献）本轮已 ◐、#2/#4 已 ✅——草稿是通往"ACL 级结果"的唯一关键路径步；④草稿先行可**暴露哪些 claim 最弱**，从而以证据驱动决定 OPT-3/OPT-4 是否值得其五角色成本，避免为跑而跑。
- **OPT-3/OPT-4 维持旁挂**（RESEARCH_STATUS §12 / T7 §6 既定口径不变）：两者均为 GPU 实验，按仓库既定规则须新五角色闭环（PS 设计签→CA→RM→EA→DA），DA 本轮不授权。"ACL 级结果前不停"不构成对 GPU 实验的扩权依据（沿用 da_formal_verdict §1.2 "不得借'不要停止'扩权"原则）；其收益为**升级既有结论**（OPT-3 验证 45–52% 下界的无插桩版本、OPT-4 细化 GPU 级堵塞点），不改任何判定方向，草稿可先按现口径写作、后按 OPT 结果定点强化，无需重构。
- **无死锁**：主线 CPU 工作（草稿）不等待 OPT；OPT-3/4 若启动则与草稿并行旁挂，各自闭环。

### 1.3 论文草稿硬约束（写作轮红线，违反即 DA 偏离）

1. **禁 speedup / TPOT 改善 / 门槛翻转宣称**：模型级 ~1.03× < 1.2×，FAIL/NO-GO 维持；草稿是"解释 1.809×→1.03×"的负面机制论文，不是把 1.03 变大；`amdahl_predicted 1.1026/1.1022` 永以"被拒绝的朴素假设"身份出现。
2. **并列报告**：算子 1.809× 与模型 1.032653×/1.026383× 永远并列，禁止合并成单一数字。
3. **统计口径**：12 采集=非独立时间线稳定性复测，禁 bootstrap/CI/均值当独立统计；E7 n=5 同轨迹相关样本如实标注；OPT-1 未跑，不得给模型级区间估计。
4. **census ≠ TPOT/CI**；CUPTI 上界语义强制（原始 kernel-sum/TPOT = GPU 份额**上界**、launch 份额**下界**）；引用 r3 核时长必须带 CUPTI 污染标注；profile wall ≠ TPOT（失真 ~5.3×）；禁跨层相加、禁单引 span 20.8% 当"计算占比"、禁写"recurrent 是瓶颈"（span 口径 conv/onorm 更大、核口径 MLP 最大）。
5. **三层稀释+绝对锚点口径（EA §7 修正版）强制**：1.809× 模型内不复现（in-situ 符号不稳）→ 核仅占 TPOT ~4–5.7%/GPU exec ~10% → Amdahl 锚点 1.018–1.026×、核无限加速上限 1.041–1.060×、归一化上界 ~1.15×；禁退回旧"双层/≤1.10×"表述。
6. **六篇全文"不可声称"清单必须进 Related Work 边界**：不发明 Triadic/高阶/chunkwise-parallel/state-tiling（FT-1）；不发明 gated delta rule（FT-2）；不包装 KDA kernel/vLLM，Kimi 6.3×@1M 须表述为"长上下文 KV-cache 消除收益、server 栈、短上下文无收益"并与本项目互补（FT-3）；不声称"首次高阶线性注意力/首次三阶 chunk-parallel"（FT-4）；不声称 key-norm 步长，KLA 2.1×@32K 须表述为"无阶段归因的 FLA 栈长上下文观测"（FT-5）；不声称 erase/write 解耦，且**必须正面引用 GDN-2 附录 C.5/J 解码内核存在性**（FT-6）。
7. **局限声明强制**：单模型（E4 383M）/单 GPU（RTX 3050 Ti 4GB SM86）/单 workload；带宽为 vendor spec 未实测；质量非劣未证（LAMBADA/RULER 未评测）；FT-6 附录 C.5/J 引用内容为目录级确认（若引用其结论须先补读两节全文）。
8. **草稿自身不授权任何实验**；OPT-3/4 在文中只能以"增强实验（待新闭环）"身份出现。

### 1.4 偏离检查 — **无实质偏离；3 项非阻塞残留**

1. **调研未写成新结论** ✓：EA §3 + 本 DA 复核确认，笔记综合结论引用的本项目数字（≥45–52% wall、75–78% GPU exec、~4–5% TPOT、1.809×→1.02–1.06×）全部是 E13/E14/E7 **既裁定值**的保守侧转引；本轮零新实验、零新数值、零 novelty 宣称，六条 FT 均带"不可声称"清单且方向正确（含 FT-6 主动要求正面引用他人）。
2. **档位无虚高** ✓：CA 6/6 公式逐字核验、EA 抽 2 篇存档+活源双重逐字命中、FT-6 目录级如实降格标注；唯一措辞项（FT-3 毫秒数）经 EA 证实为**图注原文数字**（CA 检索假阴性），现标注偏保守属安全方向。
3. **跨文档陈旧残留（存活文档，下轮文档提交顺带清扫，非阻塞）**：`ACL_PAPER_GAP_ANALYSIS.md` L19/L71、`T7_CLOSURE_MATERIAL.md` L51/L55、`RESEARCH_STATUS.md` L6 头部（与 §13 内部不一致）、`CORE-THINKING.md` L184 档位表行（与 L221 追加不一致）、`RELATED_WORK.md` L11 档位表行、`SEAL_48H_LEDGER.md` §4/L77、checkpoint `updated_utc`。**历史记录（EXPERIMENT_LOG E13/E14 边界行、round1–6 审计报告、AUDIT_CLOSURE、PHASE_REPORT、T5A 骨架、FORMAL_T3 申请书等）一律不改**——它们是时点真实记录，回改即伪造历史。
4. **剩余 4 篇（DeltaProduct/KDN/CCQ/SDM）：按需，不阻断** ✓。定位结论仅由 6 篇全文级支撑（EA §5 越级检查通过）；Related Work 可按摘要级档位诚实引用 4 篇的 novelty 边界（`RELATED_WORK.md` §2 已有核验条目）；仅当草稿需引其数学细节（如 DeltaProduct Householder 乘积）时才补全文，补读判据=草稿实际引用需要，非预设任务。

### 1.5 永久边界 — **全部保持 ✓**

checkpoint 语义比对逐字段确认：1.809×（算子）与 1.032653×/1.026383×（模型）并列；系统门槛 FAIL / NO-GO 不翻转；Stage7=`BLOCKED_BY_ENV`、Stage8=`CLOSED_NO_GO`；E2/E8 FROZEN（RM 21/21 复核）；质量非劣未证；LAMBADA/RULER 未评测；无授权 GPU 运行（RM nvidia-smi 0% util 证实）；`full_text_read` 0→6 为预告的计数器回填，不属边界项。本轮无任何越界写入源码/数据/冻结产物。

---

## 2. 结论与任务指针

**CONTINUE** — 文献轮 CLOSED（`LITERATURE_FULLTEXT_DONE`，档位 0→6 成立），主线进入论文草稿轮（零 GPU）。

**下一任务指针（文件级）**：
1. 新建 `PAPER_DRAFT.md`（引言/方法/实验/分析/局限性），两级堵塞点表格 + 三层稀释机制图（图表可先文字/ASCII 占位）；素材=`T7_CLOSURE_MATERIAL.md` §1–§5、`LITERATURE_FULLTEXT_NOTES.md` 综合定位结论、`ACL_PAPER_GAP_ANALYSIS.md` L39 骨架；§1.3 红线全文前置。
2. 同轮文档提交顺带清扫 §1.4-3 列出的 7 处存活文档陈旧 "已读全文=0" + ledger 文献轮小节 + checkpoint `updated_utc`；**历史记录不动**。

**禁止清单**：任何 GPU 运行（含 OPT-3/OPT-4，须新五角色闭环，DA 不授权）；speedup/门槛翻转/模型级区间估计（12 采集非独立、E7 n=5 相关、无 bootstrap）；1.809× 与 1.03× 拆开单报；census 当 TPOT、单引 span 当计算占比、跨层相加、写"recurrent 是瓶颈"、r3 核时长不带 CUPTI 污染标注、退回旧"双层/≤1.10×"口径；声称发明 Triadic/高阶/chunkwise/state-tiling/gated delta rule/KDA kernel/key-norm 步长/erase-write 解耦/"首次高阶或首次三阶 chunk-parallel"；引 Kimi/KLA 长上下文数字而不标 server 栈+无阶段归因；引 4 篇摘要级论文做数学推导判断；引 GDN-2 附录 C.5/J 结论而不补读两节；隐去单模型/单 GPU/单 workload/质量未评/带宽 vendor spec 局限；改源码/数据/冻结产物/E2/E8；回改历史日志与既有审计报告；覆盖 Gate A/E7 原始产物与 RM 日志；借"不要停止/ACL 前不停"扩权至新实验。

报告路径：`reviews/da_literature_verdict.md`。
