# 主线终局收口计划（SEAL 主循环第五角色：Plan — 最终收口）

> 审计人：下一步计划（Plan）。日期：2026-12-01（UTC+08:00）。
> 输入（只读）：DA 终裁 `reviews/da_final_closure_verdict.md`（**CLOSE** = `MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING`；§1.2 两处记账瑕疵 + §2(a) 阻塞清单 a-1/a-2/a-3 + §2(b) 可选清单 b-1–b-4 + §4.4「其后 Plan/PS 收口签（建议 §53）……禁任何角色借本终裁代签 PS 或重启 GPU 项」）；git 实核：HEAD `17f0ff9`，工作树 clean，local==origin/main；`17f0ff9` 恰收 4 文件 = DA 终裁报告（+94 行）+ b-3 三项落账（`SEAL_48H_LEDGER.md` §11 +10 行、`ACL_PAPER_GAP_ANALYSIS.md` L39 统计口径行 1 行换、`checkpoints/seal_48h_checkpoint.json` 8 行处改）——即 DA §1.2 预定「随下一次（且仅为）文档提交补齐」的那次提交，CLOSE 后置条件已满足；gh 只读：Issue #1–#3 CLOSED、#4–#9 OPEN；**Epic #6 终局备注已在案**（MAINLINE_CLOSED + 四层链一句话 + 阻塞/可选清单 + 永久边界，与 DA §5 逐项一致）；**Issue #5 末条评论止于 OPT-4 收口，终态未登记**（唯一 Issue 缺口）；`reviews/plan_supervisor_init.md` 现止于 §52（无 §53）。
> 方法：只读取证（read/grep/git/gh 只读）。**唯一写入 = 本文件**；未改源码/数据/其他报告；未运行 GPU。
> 职权：Plan 不授权任何新实验、不执行任何落账写入（以下全部步骤由主进程按本计划执行）、**不代签 PS**（DA §4.4 红线）；本计划不改变任何永久边界与已裁定数值——收口链零数值变更。

---

## 0. 状态基线（终局盘点）

| 项 | 状态 | 证据（本轮只读实核） |
|---|---|---|
| DA 终裁 | ✅ 已落账 | `reviews/da_final_closure_verdict.md`（CLOSE；十维度 ✅4/◐3/✗3 以维度表逐行为准；四层证据链完整互恰；FAIL/NO-GO 保持、1.809× 与 1.032653×/1.026383× 并列逐字一致）；`17f0ff9` 已提交 |
| 记账补齐 ledger §11 | ✅ 已落账 | L133–141 六行：Artifact（copy-only 四件套）/ ACL 再闭合（#9 ◐→✅、OPT-3/4 双直测折叠入机制证据）/ **DA 终裁行**（`MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING`、✅4/◐3/✗3、六指令全达成、CPU 可达集穷尽）/ 阻塞（a-1/a-2/a-3）/ 可选（b-1/b-2/b-4）——artifact+ACL 再闭合轮+DA 终裁行三要素齐 |
| ACL 统计口径行修正 | ✅ 已落账 | L39 =「✅4（#1/#2/#4/#9）、◐3（#3/#5/#8）、✗3（#6/#7/#10）」——泛化双计瑕疵（旧口径同时列入 ◐4 与 ✗2）已清除，以 §2 维度表逐行为准；对 `17f0ff9` diff 实核为 1 行替换、表体（L26–37）零改动 |
| checkpoint | ✅ 已落账 | `current_round=16`、`current_phase=MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING`、`next_task=BLOCKED_ON_USER_RESOURCES_OR_CPU_OPTIONAL`、`updated_utc=2026-12-01T04:30:00Z`；`permanent_boundary` 块逐字节保持（operator 1.809 / 1.032653 / 1.026383 / FAIL_NO_GO / BLOCKED_BY_ENV / CLOSED_NO_GO / FROZEN / NOT_PROVEN / NOT_EVALUATED / 6） |
| Epic #6 登记 | ✅ 已落账 | 终局备注：MAINLINE_CLOSED + 四层链 + BLOCKED（a-1 泛化/a-2 统计/a-3 质量解冻）+ CPU-optional（b-1/b-2/b-4）+ 永久边界逐字——覆盖「MAINLINE_CLOSED + 阻塞/可选清单」要求，核验通过，**无需重复评论** |
| Issue #5 终态 | ❌ 待执行 | 末条评论止于 OPT-4 收口（PS 52）；终态（T7 出口裁定 + 主线终结 + 阻塞/可选 + 边界）未登记 → 本计划 P0-1 |
| PS §53 收口签 | ❌ 待执行（主进程裁量采纳） | DA §4.4 建议；`plan_supervisor_init.md` 现止于 §52 → 本计划 P0-2（建议稿 §3） |
| 最终提交 | ❌ 待执行 | 工作树现仅本报告（untracked）；单次提交 + push → 本计划 P0-3 |

非阻塞观察（如实注记，零处置）：ledger §11 可选行列 b-1/b-2/b-4 而未列 b-3——因 b-3 即由同一提交 `17f0ff9` 完成自身，无残余项可列；不为此再开任何提交或改动。

---

## 1. P0 顺序清单（剩余步骤，全部纯 CPU 文档/状态动作）

| 序 | 事项 | 一句必含点 |
|---|---|---|
| P0-1 | gh Issue #5 终态评论（只评论，不关闭不新建） | §2.1 钉死文案逐字使用：T7 终态出口 = `NEGATIVE_RESULT_WITH_MECHANISM` 候选成立（四层链一句话）+ `MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING` + 阻塞 a-1/a-2/a-3（须所有者）+ 可选 b-1/b-2/b-4（纯 CPU）+ 永久边界逐字 + 证据指针（DA 终裁、ledger §11、checkpoint round 16、`ce1cbe2`/`17f0ff9`）+ Issue 保持 OPEN 作 pending-owner 登记簿 |
| P0-2 | PS §53 收口签（DA §4.4 建议；主进程以 PS 身份复核落章，**Plan 不代签**） | §3 建议稿：`MAINLINE_CLOSED_RATIFIED` 四点确认（终局状态/阻塞与可选处置/红线终局锁定/永久边界不变）+ 监督状态（主循环终结、不构成任何预授权）；不采纳时最后轮留痕口径 = DA 终裁 + 本 Plan 报告 + Issue 评论（DA §1.1 注记），不构成偏离 |
| P0-3 | 最终提交（**单次**，含本 Plan 报告） | 白名单恰 1–2 文件：`reviews/plan_final_closure.md`（必含）+ `reviews/plan_supervisor_init.md`（仅当 P0-2 采纳，§53 纯文末追加）；基线 `17f0ff9` clean；提交信息含 `MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING`；提交后 push origin main 并核验 local==remote==新 HEAD；此后**无下一轮**（§4 自查清单逐项过） |
| P0-4 | 主进程向用户输出最终报告 | §5 四件套逐字可用：四层证据链一句话总结 + 阻塞清单（须用户提供）+ 可选项清单（纯 CPU 可继续）+ 永久边界逐字复述；输出时点 = 最终提交推送核验之后 |

**依赖顺序**：P0-1 先行（Issue 登记在提交前完成，使提交信息可引用「Issue 全同步」终态）→ P0-2 次之（PS 收口签先于基线固定，沿 §51/§52「基线提交在先生效」体例倒置为收口体例：签随最后提交一并固定）→ P0-3 单次提交固定基线（含本报告与 §53，无半更新状态）→ P0-4 用户报告最后输出（引用已固定的 commit 哈希）。全程零 GPU、零源码、零数值。

---

## 2.1 Issue #5 终态评论钉死文案（逐字可用；英文沿 #5 既有评论体例）

> MAINLINE final state (DA final closure verdict, 2026-12-01): exit = NEGATIVE_RESULT_WITH_MECHANISM, candidate solidified — the four-layer evidence chain is complete and mutually consistent: (L1) E13 three-layer dilution + Amdahl anchor (recurrent named kernel only 4.0-4.3 percent of TPOT; full-realization bound 1.018-1.026x and infinite-kernel-speedup bound 1.041-1.060x bracket the observed E7 1.026-1.033x); (L2) E14 two-level bottleneck (wall-level host launch/dispatch >= 45.0-52.2 percent lower bound + GPU-level GEMV/GEMM weight streaming 75.0-77.6 percent of exec, recurrent only 9.9-11.5); (L3) OPT-3 uninstrumented direct timing 8/8 LAUNCH_BOUND_CONFIRMED_JOINT (D = 1.864-2.110; directly measured 47.39-53.64 percent cited alongside, not in replacement of, the derived lower bound); (L4) OPT-4 isolated real-weight microbench, dual-branch endpoint-sensitive (r1 0.568 SUB_ROOFLINE / r2 0.625 MEMORY_BOUND, no single strong label; isolated all-family exec 6.3-8.3 percent of A/step vs in-situ exec ~36-41 percent corroborates that in-situ spans are dominated by non-execution factors). Mainline status = MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING (checkpoint round 16, next_task = BLOCKED_ON_USER_RESOURCES_OR_CPU_OPTIONAL); the reviewer's six directives are all met and the CPU-reachable set is exhausted, so stopping here is the faithful endpoint of the do-not-stop directive. BLOCKED pending owner resources/decisions: a-1 generalization experiment (second model scale or second hardware + explicit new authorization + a new five-role loop; until then the paper keeps the strictly scoped claim "consumer SM86, single E4 383M model"); a-2 T4/OPT-1 statistical strengthening (owner YES + GPU; judged enhancement-not-required — the structural bound 1.041-1.060x is already far below the 1.2x gate, so statistics cannot flip FAIL/NO-GO); a-3 quality-eval unfreeze (LAMBADA/RULER controlled evaluation, owner decision + GPU authorization; otherwise the disclosure-type limitation stands, which is already honest). CPU-optional (no numeric or boundary change): b-1 paper v0.5 -> submission version (dimension-#5 positive-argument finalization, figures, References byline checks — CA flagged 4 bylines not reproducible from in-repo evidence); b-2 four remaining related works read on demand (DeltaProduct/KDN/CCQ/SDM); b-4 venue choice (mechanism-clear negative result -> systems-and-analysis track / ML-systems venue; owner decision). Permanent boundaries unchanged and terminally locked: operator 1.809x and model 1.032653x/1.026383x reported together; system gate FAIL / NO-GO; Stage7 BLOCKED_BY_ENV; Stage8 CLOSED_NO_GO; E2/E8 frozen; quality non-inferiority not proven; LAMBADA/RULER not evaluated; full-text reads = 6. No GPU item may restart without explicit new authorization plus a new five-role loop; isolated data must not be cited as in-situ truth; neither dual branch may be used as a single strong label. Evidence: reviews/da_final_closure_verdict.md; SEAL_48H_LEDGER.md §11; checkpoints/seal_48h_checkpoint.json (round 16); commits ce1cbe2 + 17f0ff9. This issue stays OPEN as the pending-owner registry (a-1/a-2/a-3); closing it is the owner's call.

**边界**：不关闭 #5、不新建任何 Issue、不改 #4/#7/#8/#9 状态（#4–#9 保持 OPEN 与 DA 终裁实核口径「与旁挂清单一致」）；#3 已 CLOSED 不回改。

---

## 3. PS §53 收口签建议稿（主进程裁量采纳；采纳时逐字或改写落章，不采纳则如 §1 P0-2 留痕口径收口）

> **采纳前置**：本章须由主进程以 PS 身份现签落章（`reviews/plan_supervisor_init.md` 文末纯追加）；Plan 及任何子角色**不得代签**（DA §4.4 红线）。建议稿全文：

> ## 53. 主线终局收口签（DA 终裁 CLOSE 后的 PS 复签：MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING，2026-12-01）
>
> 证据：DA 主线收尾终裁 `reviews/da_final_closure_verdict.md`（**CLOSE**，`MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING`；基线 `ce1cbe2` 实核 clean/同步；十维度 ✅4/◐3/✗3 以维度表逐行为准；四层证据链完整互恰；评审者六指令全达成；阻塞 a-1/a-2/a-3 与可选 b-1/b-2/b-4 分类钉死）→ 主进程按 DA §2(b) b-3 落账并于 `17f0ff9` 提交（该提交即 DA §1.2 预定的「下一次且仅为」文档提交）：`SEAL_48H_LEDGER.md` §11（artifact + ACL 再闭合 + DA 终裁行 + 阻塞/可选行）、`ACL_PAPER_GAP_ANALYSIS.md` L39 统计口径行修正（泛化双计瑕疵清除，逐维度 ✅4/◐3/✗3，表体零改动）、`checkpoints/seal_48h_checkpoint.json` round 16（`MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING` / `BLOCKED_ON_USER_RESOURCES_OR_CPU_OPTIONAL`，permanent_boundary 块零改动）→ Epic #6 终局备注（MAINLINE_CLOSED + 阻塞/可选清单）→ Issue #5 终态评论 → Plan `reviews/plan_final_closure.md`（最终收口计划，含本签建议稿）。基线 PS 实核：HEAD `17f0ff9`、工作树 clean、local==origin/main。
>
> ### 53.1 裁定
> **MAINLINE_CLOSED_RATIFIED**——四点确认：
> 1. **终局状态**：SEAL 主循环以 `MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING` 终结；固化结论 = `NEGATIVE_RESULT_WITH_MECHANISM` 候选成立（四层链 E13/E14/E15/E16 完整互恰、不利项全披露）；系统 FAIL / NO-GO；算子 **1.809×** 与模型 **1.032653×/1.026383×** 并列。
> 2. **后续处置**：a-1（第二模型/硬件 + 新授权新闭环）、a-2（所有者 YES + GPU；判定维持增强非必需——结构性上界 1.041-1.060× 已证 ≪1.2×）、a-3（质量评测解冻，决策+授权）为全部剩余阻塞项——各须所有者显式新授权 + 新五角色闭环方可重启，禁借「严禁等我审批」生效（§50.3/§50.4.5 同款）；b-1/b-2/b-4 纯 CPU 可选，不改变任何已裁定数值/边界，按需启动。
> 3. **红线终局锁定（DA 终裁 §5 逐字）**：任何后续活动不得翻转永久边界任何一项、不得把 isolated 数据当 in-situ 真值、不得以任何单分支（MEMORY_BOUND/SUB_ROOFLINE）作强标签、不得借「严禁等我审批」重启任何 GPU 项。
> 4. **永久边界不变**：Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 冻结、质量非劣未证、LAMBADA/RULER 未评测、已读全文=6。
>
> ### 53.2 监督状态
> 本章为最后轮的 PS 收口签（位置 = DA 终裁 + Plan 收口计划之后；只写本报告、不覆写 §34–§52、不改其他文件、未运行 GPU）。主循环至此终结：checkpoint round 16、`next_task=BLOCKED_ON_USER_RESOURCES_OR_CPU_OPTIONAL`；本轮零 GPU、零数值变更、零伪签补签。任何重启（a-1/a-2/a-3）从新 CA/EA/PS 授权链开始，本签不构成任何预授权。

---

## 4. 最终提交规范（**单次**；基线 `17f0ff9`）

- **白名单（严格两项内，越出即中止）**：`reviews/plan_final_closure.md`（本报告，必含）+ `reviews/plan_supervisor_init.md`（仅当 P0-2 采纳，§53 纯文末追加）。无任何源码/数据/结果 JSON/冻结产物/既有报告改动。
- **提交前自查（逐项过，任一不符即中止）**：①`git status` 恰 = 白名单文件，无白名单外漂移；②`17f0ff9` 落账三项维持原样（ledger §11 / ACL L39 / checkpoint round 16 逐字未再改动，**数值零变更**）；③gh：Issue #5 终态评论已发、Epic #6 终局备注在案、#4–#9 全 OPEN、无新建 Issue；④冻结产物与 Gate A/E7/E13–E16 原始产物零触碰。
- **提交信息示例**：`Final closure: Plan report + PS §53; MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING, next_task=BLOCKED_ON_USER_RESOURCES_OR_CPU_OPTIONAL`（未采纳 §53 时去掉「+ PS §53」）。
- **提交后**：push origin main；核验 local==remote==新 HEAD；向用户输出 §5 四件套（引用最终 commit 哈希）；**主循环终结，无下一轮、无后续提交**。

---

## 5. 最终用户报告要点（供主进程输出——四件套，逐字可用）

### 5.1 四层证据链一句话总结

**1.809× 算子收益为何在模型 decode 中坍缩为 1.03×**：E13 三层稀释 + Amdahl 锚证明 recurrent 命名核仅占 TPOT 4.0-4.3%、即便核无限加速上限也只有 1.041-1.060×（包住 E7 实测 1.026-1.033×），E14 kernel census 定位两级堵塞点（wall 级 host launch/dispatch ≥45.0-52.2% + GPU 级 GEMV/GEMM 权重流 75.0-77.6% exec），OPT-3 无插桩直测 8/8 联合确认 `LAUNCH_BOUND`（D=1.864-2.110、直测 47.39-53.64% 与派生下界并列），OPT-4 isolated 真实权重 microbench（全家族仅 6.3-8.3% of A/step vs in-situ exec 36-41%、双分支端点敏感不做单一强标签）佐证 in-situ span 被非执行因素主导——1.2× 门槛 **FAIL / NO-GO** 为结构性证明、任何统计或优化分支不可翻转，`NEGATIVE_RESULT_WITH_MECHANISM` 成立。

### 5.2 阻塞清单（须用户提供资源/决策；本闭环无权/无资源自行闭合）

| # | 缺口（维度） | 须用户提供 | 未提供时的既定路线 |
|---|---|---|---|
| a-1 | OPT-2 泛化实验（#6 ✗） | 第二模型规模或第二硬件 + 显式新授权 + 新五角色闭环 | 论文维持严格限定 claim「消费级 SM86 单模型 E4 383M」（v0.5 红线 7 已采用） |
| a-2 | OPT-1/T4 统计增强（#3 ◐） | 所有者 YES + GPU：30 paired blocks、AB/BA、CI 对 1.2× | 维持「增强非必需」判定：结构性上界 1.041-1.060× 已证 ≪1.2×，统计确认不改变 FAIL/NO-GO 方向 |
| a-3 | 质量评测解冻（#7 ✗，披露型） | 所有者决策 + GPU 授权：LAMBADA/RULER 受控评测以证质量非劣 | 维持披露型限制声明（当前口径已如实） |

### 5.3 可选项清单（纯 CPU 可继续；均不改变已裁定数值/边界，不阻断 CLOSE）

| # | 事项 | 说明 |
|---|---|---|
| b-1 | 论文 v0.5→投稿版定稿（#10） | 含 #5 正面论证定稿、图表（两级堵塞点分解、H1-H8 终裁表、census family 图、E13 稀释/锚点图）、References 署名对 abs 快照核验（CA 已指出 4 个署名暂不可由仓内证据复现）、投稿格式 |
| b-2 | 剩余 4 篇按需补读（#8 ◐） | DeltaProduct/KDN/CCQ/SDM 摘要级→全文，按写作需要触发 |
| b-3 | 记账补齐 | ✅ **已完成**：ledger §11 + ACL 统计口径行 + checkpoint round 16 已随 `17f0ff9` 落账（本计划 §0 核验） |
| b-4 | 投稿出口选择 | 机制明确的负面结果 → 系统/分析向 track / ML 系统会议（`ACL_PAPER_GAP_ANALYSIS.md` §5）；属所有者决策，此处列备选项 |

### 5.4 永久边界逐字复述

**固化结论（DA 终裁 §5 逐字）**：
"`NEGATIVE_RESULT_WITH_MECHANISM` 候选成立（四层链完整、互恰、不利项全披露）；系统 **FAIL / NO-GO**；算子 **1.809×** 与模型 **1.032653×/1.026383×** 并列；单模型/单 GPU/质量未评测限制如实在题名候选与摘要中声明。"

**红线（继承并终局锁定，DA 终裁 §5 逐字）**：
"任何后续活动不得翻转永久边界任何一项、不得把 isolated 数据当 in-situ 真值、不得以任何单分支（MEMORY_BOUND/SUB_ROOFLINE）作强标签、不得借「严禁等我审批」重启任何 GPU 项——a-1/a-2/a-3 各须显式新授权 + 新五角色闭环。"

**checkpoint `permanent_boundary`（round 16 实值，逐字节保持）**：operator_speedup=**1.809**；model_tpot_l128=**1.032653**；model_tpot_l512=**1.026383**；system_gate=**FAIL_NO_GO**；stage7=**BLOCKED_BY_ENV**；stage8=**CLOSED_NO_GO**；e2_e8=**FROZEN**；quality_nonis_inferiority=**NOT_PROVEN**；lambada_ruler=**NOT_EVALUATED**；full_text_read=**6**。

---

## 6. 禁止项复述（本计划全部步骤强制；违反即构成偏离）

1. **禁任何 GPU 运行**——a-1/a-2/a-3 全部未解禁；「严禁等我审批」不得作授权源（PS §50.3/§50.4.5 同款）；不得以任何"复跑补验"名义触发 GPU。
2. **禁伪签/补签/倒签**——PS §53 只能由主进程以 PS 身份现签；Plan 及任何子角色不得代签（DA §4.4）；既有留痕缺口（如 `ea_opt4_smoke.md` 未落盘）沿 DA §2 授权的追溯性说明先例，**不补写任何补签文件**。
3. **禁掩盖披露**——四项 OPT-4 披露、E7 相关样本、E7 锚 OUT-LOW、K 稳定性 4/8、泛化双计瑕疵及其修正均须如实可见（修正已以 `17f0ff9` 公开 diff 呈现）；最终用户报告必须原样携带 §5 全部四件套，不得省略阻塞/可选/边界任何一项。
4. **禁任何数值变更**——收口链零数值改动；ledger §11 / ACL L39 / checkpoint 均为记账与状态动作，非数值裁定变更；永久边界逐字保持。
5. **禁触碰冻结产物/E2/E8/Gate A 原始行/RM 日志**——收口链全程只读。
6. **禁再开第二轮提交或补漏轮**——最终提交单次；发现白名单外漂移即中止并交主进程复核，不得以"补提交"掩盖。

---

## 7. 一句话依赖图

b-3 记账三件已随 `17f0ff9` 落账（✓，本计划 §0 逐项核验）→ **P0-1 Issue #5 终态评论**（§2.1 钉死文案）→ **P0-2 PS §53 收口签**（§3 建议稿，主进程裁量、不代签）→ **P0-3 最终单次提交**（含本 Plan 报告 [+§53]，push + local==remote 核验）→ **P0-4 主进程输出最终用户报告**（§5 四件套）→ 主循环终结于 `MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING` / `BLOCKED_ON_USER_RESOURCES_OR_CPU_OPTIONAL`。

## 8. 边界声明

本报告为计划文档：不改变任何授权状态与永久边界；不执行任何落账写入（P0-1..P0-4 全部由主进程依本计划执行，落账措辞以 DA 终裁 §5 钉死句为准绳复核）；全程零 GPU、零源码改动、零数值变更、不触碰冻结产物与任何原始数据；收口后任何重启各须所有者显式新授权 + 新五角色闭环。

报告路径：`reviews/plan_final_closure.md`（本文件，本次 Plan 唯一写入）。
