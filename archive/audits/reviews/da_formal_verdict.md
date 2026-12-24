# DA 主线裁定 — 正式 T3 归因矩阵收口（正式 T3 生命周期终点审计）

> 审计人：Mainline Deviation Auditor（DA）。日期：2026-11-30（UTC+08:00）。
> 对象：EA 结果审计 `reviews/ea_formal_results.md`（DIAGNOSTIC_COMPLETE_WITH_MECHANISM）、CA 跑后 `reviews/ca_formal_post.md`（PASS）、RM 跑后 `reviews/rm_formal_post.md`（PASS）、`formal_t3_summary.json`/meta 抽查、`checkpoints/seal_48h_checkpoint.json`、`NEXT_PHASE_EXECUTION_TREE.md` §9/§10/§11、Issue #3（gh 只读）。
> 方法：只读（read/grep/只读 shell 解析 JSON、gh issue view）；**本文件为唯一写入**；未改源码/数据/其他报告，未运行 GPU。
> 职权边界：DA 不授权任何新实验；下述 T4/T5/T6 处置均为裁定建议，正式生效须 PS/项目所有者。

---

## 0. 裁定速览

**CONTINUE**（进入零 GPU 收口链，不开任何新实验）。机制已回答用户核心问题；正式 T3 可收口为 `DIAGNOSTIC_COMPLETE_WITH_MECHANISM`（以 EA §7 修正口径落实为前置条件）；授权已用尽；recurrent-kernel 优化分支判**科学上不可行**（非仅未授权）。

---

## 1. 逐问题裁定

### 1.1 机制是否回答"1.809× 为什么只变成 1.03×" — **是**

- **独立复核（非转抄 EA）**：用 EA §8 的原始锚点自算——two_pass L128 r1 命名核 63,841us / 8 步 = 7,980us/step = TPOT 158.710ms 的 **5.0%** → 1.809× 下 Amdahl 1.023×、核无限加速上限 1.053×；与 EA 报的 4.0–4.3%（1.018–1.026× / 1.041–1.060×）同一量级带，均 ≪1.2×，E7 实测 1.026–1.033× 落在带内。**锚点对 run 选择稳健**。
- 三层稀释逻辑闭环且与 `FORMAL_T3_RUN_PLAN` §研究问题（"1.809× 的算子收益在模型 decode 中损失到哪里"）逐层对应：①1.809× 在模型内核层面不复现（in-situ ~1.0–1.3× 符号不稳）；②核仅占 stage span 个位数百分比、span 由 host-launch 节奏主导；③绝对量锚点把模型级上限定死在 1.018–1.060×。定量包住观测 → **机制完整**。
- **正式 T3 可 CLOSED 为 `DIAGNOSTIC_COMPLETE_WITH_MECHANISM`**，硬性前置：E13/RESEARCH_STATUS 收口文本必须采用 EA §7 修正口径（三层稀释+绝对锚点+归一化上界 ~1.15×+r3 CUPTI 污染标注+双口径 share+红线 6 条），**不得按旧"双层/≤1.10×"表述收口**。
- **Issue #3**：待 PS 收口签（§49）后更新为 `T3_DONE_DIAGNOSTIC_COMPLETE_WITH_MECHANISM` 并 CLOSE（其 OPEN 守护条件"12 采集+EA 归因+CA/DA/PS 复核"即将满足；T4→#4、优化→#7–#9、T7→#5 各归各 Issue）。DA 本轮不改 Issue（职权只读）。

### 1.2 授权边界 — **已用尽；T4/T5/T6 须单独授权；T5(recurrent) 判科学上不可行**

- 2026-11-30 用户 P0 scope = 仅正式 T3 归因矩阵（checkpoint `user_authorization` 明载 not_covered: T4/T5/T6）。矩阵 12/12 完成、归因完成、机制找到 → **"找到之前不要停止"条款亦已满足**，本授权就此用尽。
- T4 paired TPOT、T5a/T5b、T6 按执行树 §11 与 PS §48.2.2 **均须新授权**，不得借"不要停止"扩权。
- **T5 recurrent-kernel 优化分支**：机制给出结构性上界——核无限加速模型级上限 **1.041–1.060× < 1.2× 门槛**。这不是"未授权所以暂缓"，而是**科学上不可行**：任何核优化（含把 1.809× 做到 ∞）都不可能把模型 TPOT 提到 1.2×。建议：①在 E13/RESEARCH_STATUS 记为 mechanism-based infeasible；②Issue #7/#8 标注该判定；③若未来仍有优化提案，只能瞄准 mode-independent 阶段（mlp 核执行 ~45–47%、launch 节奏），须全新授权+新机制证据，且**不得写"recurrent 是瓶颈"**（红线 3）。

### 1.3 主线下一步 — 零 GPU 收口链（优先级排序）

按 §9 决策表，"T3 机制明确"已满足、"T4 CI 上界<1.2×"以机制形式结构性满足 → 状态 = **`NEGATIVE_RESULT_WITH_MECHANISM` 候选**。后续：

1. **P0 写 E13**（EXPERIMENT_LOG 正式 T3 条目：12 runs/审计链/三层稀释机制/绝对锚点，采用 EA §7 全部修正口径）。
2. **P0 更新 RESEARCH_STATUS.md**（§5.3 由"初步不足归因"→已验证机制；§6 假设表逐项落定；§7 任务状态：T3 DONE、T5 判定；recurrent 占比按 §4 双口径文案更新）。
3. **P1 更新 ACL_PAPER_GAP_ANALYSIS.md**（归因差距闭环，注明时点快照沿革）。
4. **P1 PS 收口签（§49）+ checkpoint 台账同步**（formal_t3→DONE、t5→INFEASIBLE_BY_MECHANISM、t7 状态、current_phase/next_task 推进）。
5. **P1 Issue 同步**：#3 关闭（T3_DONE_DIAGNOSTIC_COMPLETE_WITH_MECHANISM）；#7/#8 标注 infeasible；#5 (T7) 同步。
6. **P2 T7 研究收口材料**（按 §10 四出口准备；当前可写"NEGATIVE_RESULT_WITH_MECHANISM 候选——机制完整、统计确认待定"）。
7. **T4 统计确认：对用户核心问题与门槛判定均为非必需**（结构性上界 1.04–1.06×<1.2× 已由机制证明；T4 只能把 E7 n=5 相关观察升级为正式 CI，无法翻越门槛）。是否跑 T4 = 项目所有者新决策+新授权，不属本授权、不阻断收口。

### 1.4 偏离检查 — **无实质偏离；一项收口前置风险**

- 12 次非独立采集**未**被当 TPOT 样本（红线 4 在位：n=3 仅时间线稳定性、无 bootstrap/CI）✓。
- **无** speedup/TPOT 改善/门槛翻转宣称（红线 5：模型级仍 ~1.03× < 1.2×，FAIL/NO-GO 维持）✓。
- confound runs **未**混入结论：L128_two_pass_r3 CUPTI 污染仅 span 可用、L512_fused_r3 均匀 ~1.7× 已定界，稳定对口径为主、污染标注强制 ✓。
- **收口前置风险（须盯）**：EA §7 五项修正尚未落进 E13/RESEARCH_STATUS（均未写）——若按原始双层表述收口即构成偏离；本裁定已把"修正口径落实"设为 CLOSED 的硬前置（§1.1）。
- 轻微备注：RM 报告头部拼写 `DIAGNOSTIC_COMPLETE_WITH_MEANISM` 为笔误（EA 原文拼写正确）；RM D1–D5 披露项均非阻塞、不改变门槛结论。

### 1.5 永久边界 — **全部保持 ✓**

1.809×（算子）与 1.032653×/1.026383×（模型）**并列报告**；系统门槛 FAIL / **NO-GO** 不翻转；Stage7=`BLOCKED_BY_ENV`、Stage8=`CLOSED_NO_GO`；E2/E8 冻结（21/21 hash 0 mismatch）；质量非劣未证；LAMBADA/RULER 未评测；profile ≠ TPOT；已读全文=0。本次归因收口不改变以上任何一条。

---

## 2. 结论

**CONTINUE** — 主线进入零 GPU 收口链（E13 → RESEARCH_STATUS → ACL 差距 → PS §49 收口签+台账 → Issue 同步 → T7 材料），全部为文档/台账/流程步，无新实验。下一任务指针：**写 E13（采用 EA §7 修正口径）**，随后按 §1.3 优先级推进。

**禁止清单**：T4/T5b/T6 任何 GPU 运行（须新授权）；借"不要停止"扩权；把 12 次采集当 TPOT 样本/bootstrap/CI；speedup/门槛翻转宣称；按旧"双层/≤1.10×"表述收口（必须三层稀释+绝对锚点+≤1.15×）；单引 span 20.8% 当"计算占比"；引用 r3 核时长不标注 CUPTI 污染；写"recurrent 是瓶颈"；触碰 kernel/state 数学、E2/E8/框架/CUDA Graph 解禁；覆盖 Gate A/E7 原始产物与 RM 日志；DA 之外任何人代行本裁定。

报告路径：`reviews/da_formal_verdict.md`。
