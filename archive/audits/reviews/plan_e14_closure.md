# E14 收口计划（SEAL 主循环第五角色：Plan）

> 审计人：下一步计划（Plan）。日期：2026-11-30（UTC+08:00）。
> 输入（只读）：CA 方案 `reviews/ca_e14_plan.md`（PLAN PASS，3 必修闭环）、CA diff `reviews/ca_e14_diff.md`（DIFF PASS）、EA `reviews/ea_e14_results.md`（**E14_VERDICT_STAND** + §F 六项记录性修正）、RM `reviews/rm_e14.md`（PASS）、DA `reviews/da_e14_verdict.md`（**CONTINUE**，零 GPU 收口链既定排序 ①-⑥）；`BOTTLENECK_HYPOTHESES.md`（预注册原文，无终裁节）、`EXPERIMENT_LOG.md`（末条 E13，L176-190）、`RESEARCH_STATUS.md`（§5.3/§6/§7 现状）、`ACL_PAPER_GAP_ANALYSIS.md`（E13 后快照，#2 已 ✅ 但无两级堵塞点）、`SEAL_48H_LEDGER.md`（无 "E14" 字样）、`checkpoints/seal_48h_checkpoint.json`（round 9、`current_phase=FORMAL_T3_CLOSED_MECHANISM`、无 E14 条目）、`reviews/plan_next_steps.md`（OPT-1/OPT-2 旁挂先例）；git status（HEAD `8065314`，E14 链全为新增/untracked，唯一 tracked 改动 = `tests/test_profile_tool.py` +54 行纯追加）。
> 方法：只读取证（read/grep/只读 shell 解析 JSON/git 只读）。**唯一写入即本文件**；未改源码/数据/其他报告，未运行 GPU。
> 职权：Plan 不授权任何新实验、不执行任何落账写入（落账由主进程按本计划执行）；OPT-3/OPT-4 仅登记为旁挂条件，其执行须另走完整五角色闭环。本报告不改变任何永久边界。

---

## 0. 状态基线

- 四角色齐备且零偏离：两级堵塞点按 EA 修正口径可宣布；**EA §F 六项 = 落账硬前置**（DA §1.1 先例同等处置：任何 E14 收口文本未落六项即构成偏离）；H1-H8 终裁标签由 DA §1.2 锁定（H1 PARTIAL、H7 PARTIAL 降格结构性、其余 CONFIRMED；无整体 FALSIFIED；H1/H2/H3 计数预测证伪须逐项留痕）。
- 台账缺口（RM §5 + 本轮只读复核）：EXPERIMENT_LOG 无 E14 条目；RESEARCH_STATUS 无 E14 状态；BOTTLENECK_HYPOTHESES 无终裁节；ACL 差距文档无两级堵塞点；ledger 无 E14 行；checkpoint `task_status` 无 e14 键、round 9、`next_task=COMMIT_THEN_ISSUE_SYNC_THEN_T7_MATERIALS`（E13 链遗留指针）；E14 新产物两件（`results/end_to_end/e14_kernel_census.json` 65,914B、`logs/48h/e14_census.log`）+ 脚本 + 测试 +54 行均未提交。
- 主线定性（DA §1.2）：机制证据链**已闭环**（E13 三层稀释 + 绝对锚点回答"1.809×→1.03×"；E14 两级堵塞点回答"154ms/token 堵在哪里"）；剩余硬缺口在泛化/全文文献/写作，不在机制精度 → 本收口链全部零 GPU、属所有者 P0 第 4 步自然延伸，无需新授权。

---

## 1. P0 顺序清单（文件级；每项一句必含点）

| 序 | 目标文件（动作） | 一句必含点 |
|---|---|---|
| P0-1 | `EXPERIMENT_LOG.md`（新增 E14 条目，置于 E13 之后） | 两级堵塞点（launch/dispatch **≥45.0-52.2% 下界** + GPU GEMV/GEMM 家族 **75.0-77.6%**、MLP 42.5-45.2% 最大、recurrent 9.9-11.5%）+ H1-H8 终裁表 + **EA §F 六项修正全文落账** + r3 **4/4 全排除**规则 + 红线（census≠TPOT/CI、CUPTI 上界语义、profile wall≠TPOT） |
| P0-2 | `RESEARCH_STATUS.md`（增量更新，**不动 E13 既有文本**） | 追加"真实堵塞点已裁定（两级）"小节 + T7 状态升级 + §7 任务表加 E14 行（DONE，`E14_VERDICT_STAND`）+ 时间戳 |
| P0-3 | `BOTTLENECK_HYPOTHESES.md`（**只许追加**带时戳终裁节，禁改 §0-§5 预注册原文一字） | H1-H8 逐项 CONFIRMED/PARTIAL + 证据指针（census JSON / EA 报告行号 / DA §1.2），含计数预测证伪三留痕 |
| P0-4 | `ACL_PAPER_GAP_ANALYSIS.md`（再闭环增量） | #2 机制证据补两级堵塞点强注（维度计数不变 3✅/3◐/4✗）+ 剩余硬缺口清单（#6 泛化/#8 全文文献/#10 写作；#3 统计=OPT-1 可选）+ 4-8 周估计复核 |
| P0-5 | `SEAL_48H_LEDGER.md` + `checkpoints/seal_48h_checkpoint.json`（台账同步） | ledger 加 E14 行（CPU-only、不入 RM 运行日志口径）；checkpoint 加 `e14_kernel_census` 状态键、round 9→10、`current_phase`/`next_task` 前推、`permanent_boundary` 零改动 |
| P0-6 | `reviews/plan_supervisor_init.md`（**纯追加** §50 收口签，不覆写 §34-§49） | E14 CLOSED=`E14_VERDICT_STAND`（两级堵塞点）；硬前置核验声明（§F 六项已见于 P0-1..P0-4 文本）；OPT-3/OPT-4 登记为非必需增强；本轮授权（P0 假设判别）用尽声明 |
| P0-7 | Issue 同步（gh，只更新既有 Issue 状态） | #3 关闭=`T3_DONE_DIAGNOSTIC_COMPLETE_WITH_MECHANISM`（守护条件已满足）；#5 T7 同步"材料升级为含两级堵塞点的 NEGATIVE_RESULT_WITH_MECHANISM 候选"；#7/#8/#9 标注 recurrent infeasible 依据补强（recurrent 仅 9.9-11.5% GPU exec）；OPT-3/OPT-4 登记进 Epic #6 执行树备注 |
| P0-8 | git 提交（固定基线，单次） | 一个 commit 收全 E14 链：预注册文档追加节 + 四份收口文本 + ledger/checkpoint + reviews 五角色报告 + census JSON/log + 脚本 + 测试 +54 行；提交信息写明 `E14_VERDICT_STAND` 与两级堵塞点 |
| P0-9 | `T7_CLOSURE_MATERIAL.md`（**新建**，仓库根目录，沿用 `T4_*_DRAFT.md` 命名惯例；提交后起草，随下一提交入库） | `NEGATIVE_RESULT_WITH_MECHANISM` **升级版**：在 E13 版骨架上加两级堵塞点 + H1-H8 终裁 + 计数证伪如实披露 + OPT-1..4 处置表 |

**顺序理由（依赖图）**：P0-1 先行——EXPERIMENT_LOG 是全仓声明的事实源，EA §F 硬前置的第一落点，后续每份文本的证据指针都指向它 → P0-2 权威状态文件引用 P0-1 → P0-3 登记表终裁引用 census 工件与 EA/DA 报告（追加放在原文之后，保证"先注册后裁定"的时序可审计）→ P0-4 跨 E13+E14 综合再闭环 → P0-5/P0-6 台账与 PS 签的**硬前置是 §F 六项已落 P0-1..P0-4 文本**（E13 P1-3 先例），故必须后置 → P0-7 Issue 关闭条件（CA/EA/RM/DA/PS 复核齐）在 P0-6 之后满足 → P0-8 固定基线一次成形，避免半更新状态被误判 → P0-9 T7 材料引用已提交的稳定基线。OPT-1..4 全程旁挂，不阻断任何一步。

---

## 2. 逐项展开（目标文件 × 必含内容点 × 顺序理由）

### 2.1 P0-1 `EXPERIMENT_LOG.md` E14 条目

- **表结构**：沿用 E12/E13 条目式（授权/运行/结果/裁定/审计/边界行）。
- **授权行**：项目所有者 P0（2026-11-30，`BOTTLENECK_HYPOTHESES.md:3-4`："5-10 个假设并分析……严禁等我审批；补充 GPU 实验另行五角色闭环"）+ CA 方案 PLAN PASS + CA diff DIFF PASS + EA/RM/DA 链指针。
- **运行行**：纯 CPU（stdlib 解析 8 份 trace，~2.8s，零 GPU、零 kernel/model/state 改动、trace/meta 只读）；新增产物仅 `e14_kernel_census.json` + `e14_census.log`（RM PASS 认证）；"CPU 脚本不入 RM 运行日志"口径注明。
- **两级堵塞点（裁定行，EA 修正措辞锁定）**：
  - (i) wall 级（注册 MIXED 语义内）：launch/dispatch 份额 = 1−原始比值 → **≥45.0-52.2%（下界）**，CUPTI 膨胀使真实 launch 份额可能更高；GPU busy 仅 11.8-13.1%（**必须带 "kernel-window 口径" 标签**，禁混写 profile-wall ~7.6%）；小核病理 ~1,200 kernels/step <50µs（EA 实测 1208-1212；三条注册链 336+336+264=936/step，median ~9-12µs）。**禁写 `LAUNCH_BOUND_CONFIRMED`**（<25% 专属）。
  - (ii) GPU 计算级：**GEMV/GEMM 权重流家族（mlp+qkv+o/gate）= 75.0-77.6% GPU exec**；MLP 42.5-45.2% 为最大计算消费者；qkv 14.7-15.9%、o/gate 16.5-17.8%；recurrent 仅 **9.9-11.5%**（与 E13 named-kernel≈TPOT 4.0-4.3% 口径自洽：stage 口径含 144/step 非命名核 + CUPTI 上界方向）。top kernel 家族：BF16 gemv2T（392/trace）+ 两枚 CUTLASS GEMM。
- **H1-H8 终裁表**（预注册规则裁定，无一项事后放宽）：
  | # | 终裁 | 必含修正注 |
  |---|---|---|
  | H1 | **PARTIAL** | 4/4 落 MIXED 分支如实（0.4782/0.4814/0.4845/0.5503）；强 launch-bound 判据未达；**计数预测 400-600 → 实测 1347/1371 被证伪、已修正、不参与裁定**（doc:15 预授权） |
  | H2 | **CONFIRMED** | median 9.4-11.7µs、exec 4.1-6.9% ≪ span 25.6-26.0%；**计数预测 120-200 → 336 被超出，同等如实记录** |
  | H3 | **CONFIRMED** | 264/step、exec 3.3-4.8% ≪ span 15.4-16.1%；**计数预测 72-168 → 264 被超出，同等如实记录** |
  | H4 | **CONFIRMED** | **标签修正**：o_proj 大核为 CUTLASS GEMM（38.1ms 族）非 GEMV |
  | H5 | **CONFIRMED** | **数值窗修正 45-47% → 42.5-45.2%**（禁沿用旧窗）；家族标签 "GEMV/GEMM 权重流"（非纯 GEMV）；exec:span 反差 3.1-3.5× |
  | H6 | **CONFIRMED** | 38.5-39.8×（766.1MB/192GB/s=3.99ms floor 复算通过；192GB/s 注明厂商理论峰值） |
  | H7 | **PARTIAL（降格结构性支持）** | 6 标记 GPU span 覆盖 kernel window **77.7-79.9%** → 标记外墙 ~20-23% 须标注"**EA 结构性重算、非 census 工件**"、仅结构性判断禁作精确值；unattributed 7.3-7.9%（config 均值 7.56-7.70%）exec 主体为**单枚大 gemv2T/step（疑 lm_head，~4.3-6.4ms/step、占桶 88-92%）**，禁描述为纯小核 |
  | H8 | **CONFIRMED** | count 差 **0.0%**、exec share 绝对差 0.46pp(L128)/1.47pp(L512) <5%；recurrent 168 vs 192/step 符合 fused 单核 vs two_pass 双核预期 |
- **EA §F 六项修正**：逐项落账——① qkv 区间 **14.7-15.9%**（two_pass L128=14.74% 低于旧宣称下沿 15.0%）；② o/gate **16.5-17.8%**、家族合计 **75.0-77.6%**；③ H2/H3 计数证伪与 H1 **同等留痕**（禁只记 H1）；④ H5 窗修正 + 家族标签；⑤ H7 降格 + lm_head 注；⑥ r3 统一排除规则（见下行）。
- **r3 排除规则（独立一行）**：**4/4 全部排除**——2 份已知 confound（L128_two_pass_r3 CUPTI ~10×、L512_fused_r3 时钟 ~1.7×），另 2 份（L128_fused_r3、L512_two_pass_r3）按对称规则一并排除；**同时补正 census JSON `excluded` 字段只点名 2/4 份理由的披露瑕疵（落账文本补写，禁改 JSON 工件）**。
- **红线行（用户指定三项 + 既有边界）**：census ≠ TPOT/speedup/CI 样本（12 采集非独立、无 bootstrap/CI、per_run_ratios 逐 run 披露、r1:r2 差可达 15.3pp 如实可见）；**CUPTI 上界语义**（原始 kernel-sum/TPOT 为 GPU 份额上界、launch 份额下界；MIXED+下界措辞、禁折减值参与裁定）；**profile wall ≠ TPOT**（kernel-window/step 608.5-632.6ms ≈ TPOT 3.96-4.00×、全 profile wall ~5.3×）。另附：两级堵塞点为**结构性归因，不构成任何加速宣称**；归组率 92.30-92.44%、unattributed 408=51/step 未摊派；roofline 仅先验算术。
- **审计行**：CA×2 PASS + EA `E14_VERDICT_STAND`（§F 六项）+ RM PASS + DA `CONTINUE` + Plan 本报告；外部 `D:\ccar-lab\acl_root` 同名进程经 RM 取证为外部工作区、非本仓工作。
- **边界行**：算子 1.809× 与模型 1.03× 并列；FAIL/NO-GO、Stage7/8、E2/E8 冻结、质量非劣未证、LAMBADA/RULER 未评测、已读全文=0 全部不变。
- **顺序理由**：EXPERIMENT_LOG 是声明的事实源与 EA §F 硬前置的第一落点；先落它使 P0-2..P0-4 的证据指针全部指向同一条目，且与 DA §1.2(a) 排序 ① 一致。

### 2.2 P0-2 `RESEARCH_STATUS.md` 增量更新

- **总原则：不动 E13 既有文本**（§6 的三层稀释、双口径表、假设表 2026-11-30 更新行保持原样），只追加/更新状态。
- **追加小节（建议 §5.6 或 §6 末尾追加段）"真实堵塞点已裁定（2026-11-30，E14 kernel census）"**：两级堵塞点按 EA 修正口径一句话 + 指针（`EXPERIMENT_LOG.md` E14 条目、`reviews/ea_e14_results.md`、`BOTTLENECK_HYPOTHESES.md` 终裁节）；注明"结构性归因、无 CI、CUPTI 上界语义"。
- **§7 任务表更新**：加一行 "E14 堵塞点假设判别 | DONE（2026-11-30）：两级堵塞点裁定成立（`E14_VERDICT_STAND`），H1-H8 终裁（H1/H7 PARTIAL，余 CONFIRMED）"；**T7 行升级**：`READY_TO_DRAFT` → `IN_PREP_UPGRADED`（材料升级为**含两级堵塞点的 `NEGATIVE_RESULT_WITH_MECHANISM`**，起草位置 `T7_CLOSURE_MATERIAL.md`，见本计划 §3）。
- **§7 管理同步行追加**：本轮新增 `BOTTLENECK_HYPOTHESES.md`（预注册+终裁节）、E14、`reviews/{ca_e14_plan,ca_e14_diff,ea_e14_results,rm_e14,da_e14_verdict,plan_e14_closure}.md`。
- **头部时间戳更新**；§9 下一步若引用则仅追加"零 GPU 收口链执行中"句，不重写既有条目。
- **顺序理由**：权威状态文件必须引用已落盘的 E14 条目（P0-1）作事实源；增量式更新避免覆写 E13 审计留痕（DA §2 指针 2 同款要求）。

### 2.3 P0-3 `BOTTLENECK_HYPOTHESES.md` 终裁节（只许追加）

- **形式**：文末新增 "## 6. 终裁记录（2026-11-30 追加；§0-§5 预注册原文未改动一字）"，带时戳与审计链指针；**禁改 §1 假设表、§3 裁定规则、H1 计数预测 400-600 等任何预注册文字**（终裁只许以追加节形式对照原文）。
- **必含内容**：H1-H8 逐项终裁标签 + 一行证据 + 指针——H1 **PARTIAL**（4/4 MIXED 如实；计数 400-600→1347/1371 证伪留痕，`ea_e14_results.md` §B 行 1、doc:15 预授权）；H2 **CONFIRMED**（计数 120-200→336 留痕）；H3 **CONFIRMED**（72-168→264 留痕）；H4 **CONFIRMED**（o_proj=CUTLASS GEMM 标签修正）；H5 **CONFIRMED**（窗 45-47%→42.5-45.2%；家族 "GEMV/GEMM 权重流"）；H6 **CONFIRMED**（38.5-39.8×）；H7 **PARTIAL（结构性支持）**（span 覆盖 77.7-79.9%、标记外 ~20-23% 标注"EA 结构性重算非 census 工件"；unattributed 主体疑 lm_head）；H8 **CONFIRMED**（count 0.0%/exec 0.46pp、1.47pp）。
- **附两级堵塞点宣布行**（EA §C/DA §1.1 措辞锁定）与 r3 4/4 排除行；计数预测三处证伪以"被检验的预测、已修正"身份出现，**禁倒退为"预测正确"**。
- **顺序理由**：终裁节引用 census 工件与 EA/DA 报告，须在事实源（P0-1）与状态文件（P0-2）落定后追加，保证"先注册（原文未动）→ 后裁定（追加节）"的时序对 EA 复核可见；DA §2 指针 3。

### 2.4 P0-4 `ACL_PAPER_GAP_ANALYSIS.md` 再闭环

- **#2 机制证据维度最终状态**：维持 ✅ 并补两级堵塞点强注——机制证据链经 E14 后为"三层稀释 + Amdahl 绝对锚点 + 两级堵塞点（wall 级 launch/混合 ≥45.0-52.2% 下界 + GPU 级 GEMV/GEMM 家族 75.0-77.6%）"完整闭环，**decode 主叙事（mode-independent 两级主导 + recurrent 仅 9.9-11.5%）当前证据已足够支撑**；注明口径红线（无 CI、CUPTI 上界、profile wall ≠ TPOT）。
- **统计口径行复核**：维度计数不变（3✅/3◐/4✗：#1/#2/#4 ✅；#5/#8/#9 ◐；#3/#6/#7/#10 ✗）——E14 强化 #2 而不改计数。
- **剩余硬缺口清单（ACL 级结果）**：#6 泛化（单模型/单 GPU/单 workload——补第二规模/硬件须新授权，否则 claim 严格限定"消费级 SM86 单模型 E4 383M"）；#8 全文文献（核心+5-8 篇全文阅读，纯 CPU 零授权）；#10 写作（0 页草稿，图表：两级堵塞点分解图、H1-H8 终裁表、census top-kernel 家族图、E13 稀释/锚点图）；**#3 统计=可选项**（OPT-1 30-block paired TPOT；结构性上界已证 ≪1.2×，统计确认属增强非必需）；#7 质量维持缺、#9 artifact 打包 CPU 可做。
- **4-8 周估计复核**：E14 已在原 P1 量级内完成（约 1 天）；P3 recurrent 分支已被机制关闭（省 1-3 周）；剩 P4 文献+图表 1-2 周、P5 写作 3-6 周 → **4-8 周到可投稿草稿的估计维持成立**；若采纳 OPT-1 再 +2-4 天、OPT-3/OPT-4 各 +0.5-1 天（GPU 分钟级 + 审计链主导）。出口评估维持：`NEGATIVE_RESULT_WITH_MECHANISM` 候选成立且经 E14 加固。
- **头部日期/口径注更新**（本轮 HEAD `8065314` → 以提交后 SHA 为准，沿用"以当前 main ref 为准"惯例）。
- **顺序理由**：跨文档综合须在四份裁定/登记文本之后；DA §1.2(a) 排序 ④。

### 2.5 P0-5 台账 / checkpoint 同步

- `SEAL_48H_LEDGER.md`：新增 E14 行——纯 CPU 只读分析轮、零 GPU、不入 RM 运行日志（口径注明）、产物两件（census JSON 65,914B + log 2,688B）、裁定 `E14_VERDICT_STAND`、五角色链指针；不覆写任何既有行。
- `checkpoints/seal_48h_checkpoint.json`：`task_status` 增键 `"e14_kernel_census": "DONE_VERDICT_STAND_TWO_LEVEL_BOTTLENECK"`；`current_phase` → `"E14_CLOSED_TWO_LEVEL_BOTTLENECK"`；`next_task` → `"T7_MATERIAL_UPGRADE_THEN_PAPER_PATH"`；`current_round` 9→10；`updated_utc` 刷新；`completed_runs`/`failed_attempts`/`abort_conditions` 不动（CPU 轮零新 run）；**`permanent_boundary` 块零改动**。
- **顺序理由**：台账记录的是"收口文本已落 + PS 已签"状态，须后置于 P0-1..P0-4、P0-6；RM §5 已预留该时序（"应由主进程在本轮末补记"，非阻塞）。

### 2.6 P0-6 PS 追加签（`reviews/plan_supervisor_init.md`）

- **纯追加 §50**（不覆写 §34-§49）：E14 CLOSED=`E14_VERDICT_STAND`（两级堵塞点，EA 修正口径）；**硬前置核验声明**——§F 六项修正 + r3 4/4 排除 + 红线已见于 P0-1..P0-4 落账文本（逐项打钩）；OPT-3/OPT-4 登记为"增强非必需、须新五角色闭环"；本轮授权（所有者 P0 假设判别链）用尽声明；"不要停"覆盖其后的论文路径 CPU 工作（文献/图表/写作/artifact）。
- **顺序理由**：PS 收口签的进入条件 = EA §F 修正已落实进收口文本（E13 §49 先例：条件=修正口径落实）；签后 Issue 关闭的守护条件方齐。

### 2.7 P0-7 Issue 同步（gh）

- **#3**：若仍 OPEN，关闭为 `T3_DONE_DIAGNOSTIC_COMPLETE_WITH_MECHANISM`（12 采集 + EA 归因 + CA/DA/PS 复核齐备）；附 E14 一句注（两级堵塞点已裁定）。
- **#5（T7 研究收口）**：同步"材料升级中：含两级堵塞点的 `NEGATIVE_RESULT_WITH_MECHANISM`，起草于 `T7_CLOSURE_MATERIAL.md`"。
- **#7/#8/#9**：recurrent 分支 infeasible 依据补强——E14 实测 recurrent 仅 **9.9-11.5% GPU exec**（与 E13 TPOT 4-5.7% 自洽）；未来任何优化提案只能瞄准 mode-independent/launch 结构且须全新授权。
- **Epic #6 执行树**：OPT-3/OPT-4 登记为旁挂项（同 OPT-1/OPT-2 格式：非必需、须新闭环）。
- **顺序理由**：Issue 关闭条件依赖 PS 签与台账齐备；gh 操作只改状态、不改仓库内容，置于提交前后皆可，但按 DA §2 排序置于提交前完成以便提交信息可引用最终状态。

### 2.8 P0-8 提交（固定基线）

- **单次 commit** 收全 E14 链：`BOTTLENECK_HYPOTHESES.md`（追加节）、`EXPERIMENT_LOG.md`（E14 条目）、`RESEARCH_STATUS.md`、`ACL_PAPER_GAP_ANALYSIS.md`、`SEAL_48H_LEDGER.md`、`checkpoints/seal_48h_checkpoint.json`、`reviews/{ca_e14_plan,ca_e14_diff,ea_e14_results,rm_e14,da_e14_verdict,plan_e14_closure}.md`、`results/end_to_end/e14_kernel_census.json`、`logs/48h/e14_census.log`、`triadic-gdn-inference/scripts/analyze_formal_traces.py`、`tests/test_profile_tool.py`（+54 行纯追加）。提交信息示例：`E14 kernel census closed: E14_VERDICT_STAND — two-level bottleneck (launch/dispatch >=45.0-52.2% lower bound; GEMV/GEMM family 75.0-77.6%), H1-H8 final verdicts, EA Sec.F six corrections recorded`。
- **提交前自查**：git status 干净度与 E13 提交前同口径核对（唯一 tracked 改动 = 测试 +54 行纯追加；无其他漂移）；禁把 census JSON 的任何"再修正"混入（披露瑕疵在文本层补正）。
- **顺序理由**：一次固定基线避免半更新状态被任何重启误判（ledger 恢复流程从 checkpoint+HEAD 查进度）；提交信息本身构成 E14 收口的不可变记录。

### 2.9 P0-9 T7 收口材料（`T7_CLOSURE_MATERIAL.md`，升级版起草）

- **起草位置**：仓库根目录新建 `T7_CLOSURE_MATERIAL.md`（沿用 `T4_PAIRED_TPOT_PROTOCOL_DRAFT.md`/`T5A_OPTIMIZATION_PROPOSAL_SKELETON.md` 大写命名惯例）；在 P0-8 提交后起草、随下一提交入库（引用已固定的基线 SHA）。
- **必含要素（`NEGATIVE_RESULT_WITH_MECHANISM` 升级版 = E13 版 + E14 增量）**：
  1. 并列头条：算子 **1.809×** vs 模型 **1.032653×/1.026383×**（E7 n=5 相关样本如实标注）；FAIL/NO-GO 不变。
  2. E13 机制：三层稀释 + Amdahl 绝对锚点（1.018-1.026×/1.041-1.060×）——回答"1.809×→1.03× 为何"。
  3. **E14 两级堵塞点**（EA 修正措辞）：wall 级 launch/dispatch **≥45.0-52.2% 下界**（MIXED+可能更高语义）、busy ~12%（kernel-window 标签）、~1,200 小核/step；GPU 级 **GEMV/GEMM 权重流 75.0-77.6%**（MLP 42.5-45.2% 最大）、recurrent 仅 **9.9-11.5%**——回答"154ms/token 堵在哪里"。
  4. **H1-H8 终裁表**（同 §2.1 表），计数预测三处证伪以"被检验的预测、已修正"身份如实披露（H1 400-600→1347/1371、H2 120-200→336、H3 72-168→264）。
  5. 审计链与异常披露：五角色链报告指针；smoke_r0 ABORT（exit NOT_CAPTURED）、r3 4/4 排除（2 confound + 2 对称）、L128_two_pass_r3 CUPTI ~10×、L512_fused_r3 时钟 ~1.7×、外部 `D:\ccar-lab` 同名进程排除取证。
  6. 负面结果声明（升级句）："局部 kernel 加速不必然传递为模型级 decode 加速，且传递边界可被定量封顶；decode 由 mode-independent 的两级结构主导（host launch/混合 + GEMV/GEMM 权重流），recurrent 优化空间已被三重证据封死（占比 9.9-11.5%、in-situ 不复现、Amdahl 上限 <1.2×）"。
  7. 论文叙事骨架（6 句，= E13 5 句 + 第 4 句改写为两级堵塞点版本）。
  8. 红线与边界声明：census≠TPOT/CI、CUPTI 上界语义、profile wall≠TPOT、结构性归因≠加速宣称、永久边界清单。
  9. **可选增强处置表**：OPT-1（T4 paired TPOT，统计层）、OPT-2（mlp 反差 microbench）、OPT-3（launch-gap 直测）、OPT-4（GEMV 权重流 microbench）——均非必需、均须新闭环；不做时论文以如实披露方式成立（见 §4）。
- **顺序理由**：T7 材料是收口链的终点产物，引用 P0-1..P0-8 的全部稳定指针；DA §1.2(a) 排序 ⑥。

---

## 3. OPT-3 / OPT-4 旁挂条件与所需闭环

| ID | 内容 | 回答的问题 | 判定 | 旁挂条件（若执行） | 不做时论文处置 |
|---|---|---|---|---|---|
| OPT-3 | **launch-gap 无插桩直测**（不经 profiler 的 host 调度间隙测量） | 把 launch/dispatch "下界 ≥45.0-52.2%" 升级为点值 | **增强非必需**（DA §1.2(b)：注册 MIXED 语义已诚实含"launch 可能更高"，点值不改变任何裁定方向） | ① 完整五角色闭环（CA 方案 → 实现/CA diff → 运行 → EA → RM → DA → Plan），禁借"严禁等我审批"扩权（doc:4 明文 + DA §1.4(b)）；② GPU 前置条款全启用（RM §6 待命：exit 直捕、peak ≤3600MiB、10min 预警/40min 硬超时）；③ 预注册判别口径（点值落区间的解释规则先落文后运行）；④ 产物入 EXPERIMENT_LOG 新条目并回填 ACL #2 强注 | 如实写下界语义 + "CUPTI 膨胀使真实份额可能更高"即可，论文成立不受影响 |
| OPT-4 | **GEMV/GEMM 权重流 microbench**（隔离复现 in-situ mlp/qkv/o_proj 核并对照） | 归属 E13 已证的"in-situ 慢 2-3×"成因（内存布局/launch 节奏/其它） | **增强非必需**（E13 已证现象存在；成因归属是 reviewer-proofing 细化） | 同 OPT-3 全四条；另须预注册"隔离 vs in-situ 对照"判别标准与 confound 控制（时钟/CUPTI 标注沿用 E13 教训） | in-situ 慢 2-3× 以已证事实 + 未归属成因的方式如实进 T7 材料第 5 要素 |

- 登记位置：P0-4 ACL 文档 OPT 行 + P0-7 Epic #6 备注 + P0-9 T7 处置表；与 OPT-1/OPT-2 同级旁挂，**不阻断收口链任何一步**。
- 两者均为 GPU 分钟级、审计链主导 0.5-1 天/项；即便未来任一角色判"必需"，也只是提升论文强度、不能翻转门槛判定或永久边界。

---

## 4. 禁止项复述（所有落账文本强制；违反即构成 DA §1.4 偏离）

1. **禁任何 GPU 运行**（launch-gap 直测、GEMV/GEMM microbench、T4/T5b/T6、CUDA Graph、质量评测）——须新五角色闭环。
2. **禁写 `LAUNCH_BOUND_CONFIRMED`**、禁折减值参与裁定、禁无 "kernel-window" 口径标签的 busy、禁把 H7 墙级 ~20-23% 当 census 工件精确值（须标"EA 结构性重算"）。
3. **禁旧窗与新标签误用**：禁 "45-47%"（用 42.5-45.2%）、禁 "纯 GEMV"（用 "GEMV/GEMM 权重流"）、禁 qkv "≥15.0%"（用 14.7-15.9%）、禁 o/gate "~17-21%"（用 16.5-17.8%）。
4. **禁掩盖计数预测证伪**：H1（400-600→1347/1371）、H2（120-200→336）、H3（72-168→264）须同等如实记录为"被检验的预测、已修正"，禁只记 H1、禁倒退为"预测正确"。
5. **禁把 census/12 采集当 TPOT/speedup/bootstrap/CI 样本**；census ≠ TPOT（kernel-window/step ≈ TPOT 3.96-4.00×、profile wall ~5.3×）。
6. **禁改 `BOTTLENECK_HYPOTHESES.md` 预注册原文**（终裁只许带时戳追加节）；禁改 E13 既有文本（RESEARCH_STATUS 增量式）。
7. **禁把 `D:\ccar-lab\acl_root` 进程/产物当本仓工作或引用**；后续监控见同名进程一律按外部处理。
8. **禁 unattributed 摊派进 6 stage**、禁把 unattributed 主体（疑 lm_head 单枚大 gemv2T，占桶 exec 88-92%）写成纯小核；**禁修改 census JSON 工件**（`excluded` 字段披露瑕疵在文本层补正）。
9. **禁触碰冻结产物/Gate A/E13 原始数据/kernel/model/state、解禁 E2/E8/框架**；21/21 SHA256 纪律沿用。
10. **禁任何 speedup/门槛翻转/NLP 贡献宣称**；两级堵塞点为结构性归因；永久边界（1.809×/1.03× 并列、FAIL/NO-GO、Stage7/8、质量非劣未证、LAMBADA/RULER 未评测、已读全文=0）全部不变；禁 DA 之外代行 DA 职权。

---

## 5. 一句话依赖图

四角色裁定（✓ 齐备）→ **P0-1 EXPERIMENT_LOG E14** → P0-2 RESEARCH_STATUS → P0-3 假设登记表终裁（追加）→ P0-4 ACL 再闭环 → P0-5 ledger/checkpoint → P0-6 PS §50 追加签 → P0-7 Issue 同步 → P0-8 提交固定基线 → P0-9 `T7_CLOSURE_MATERIAL.md` 升级起草 → 论文主线 CPU 工作（全文文献→图表→写作→artifact）；OPT-1..4 旁挂于新闭环之后、不阻断任何一步。

## 6. 边界声明

本报告为计划文档：不改变任何授权状态与永久边界；不执行任何落账写入（全部 P0 步由主进程依本计划执行，EA 在落账时复核 §F 六项落实）；全程零 GPU、零源码改动、不触碰冻结产物与 Gate A/E13/E14 原始数据。

报告路径：`reviews/plan_e14_closure.md`。
