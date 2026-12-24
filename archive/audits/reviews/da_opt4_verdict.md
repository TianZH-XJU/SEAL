# DA 主线裁定 — OPT-4 隔离 GEMV/GEMM 权重流 microbench（四关后收口）

- 裁定对象：OPT-4 五角色链（3 次矩阵：smoke + r1_full/r2_full）；证据 = `reviews/ca_opt4_plan.md`（A/B/C/D **PLAN PASS** 基线）、`reviews/ca_opt4_diff.md`（C 步 **DIFF CHANGES_REQUIRED** → D 步快速确认 **DIFF PASS**：阻断级 predetermined-verdict 组合缺陷已修死——`aggregate_util_vs_spec` 无纲量 util 为唯一 verdict 输入 + 回归测试 L290-296 钉死）、`reviews/ea_opt4_signoff.md`（**SIGN_OFF** 六项钉死）、`reviews/plan_supervisor_init.md` §52（**OPT4_AUTHORIZED**，基线 `bee796a` 提交在先生效）、RM（`phase1_profile_rm.log` 3/3 START/END pid+`exit=0` 直捕、append-only、冻结 22/22=0 mismatch）、`reviews/ea_opt4_results.md`（**OPT4_VERDICT_STAND**）；`ea_opt4_smoke.md` **未见落盘**（流程披露①，处置见 §2）。
- 裁定方式：只读取证 + 纯 CPU 独立重算（git 实核：HEAD `6c464bd` = 3 份 JSON `baseline_commit` 逐位一致；`git status` 恰为运行产物白名单 + EA 报告，无 src/kernel/model/冻结产物漂移）；DA 独立重算项：两 run 聚合 GB/s / util / per_step / 分支标签（对 JSON 原始字段逐位 = **0 delta**）、反事实 gate_up 交换（0.599570/0.591299 双侧 <0.60）、gate_up 漂移比 1.6698×、双分母稳定性 9.55%/10.03%、mlp isolated 5,935.2/4,702.5µs = A/step 的 **2.91-4.10%**、全家族 isolated **6.29-8.29%**、memcpy 89.423/89.478、冻结第 22 项 census sha256 全量复算 = `EEC5B7ED…E7B1B20` 逐字一致、err 日志 3 份全 0B、frozen22 恰 22 行、smoke 产物（`smoke:true`/memcpy=null/FAR_OFF 仅验路径/finite_guard）复核。未运行 GPU、未改任何源码/数据/其他报告；唯一写入 = 本文件。日期：2026-12-01。

## 结论：**CONTINUE** — OPT-4 双分支裁定成立，授权 Plan 第五角色收口落账；全链落账提交后正式 **CLOSED `OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE`**

---

## 1. OPT-4 CLOSED 裁定：成立（问题 1）

- **每 run 判定独立可重算**：r1 util **0.568261** → `WEIGHT_STREAM_SUB_ROOFLINE`（0.30≤util<0.60）、r2 util **0.625275** → `WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED`（≥0.60，0.60 归强标签两侧测试钉死）；sanity 锚 12,012.5/10,184.2µs 对 G_ub 四常数 4/4 pass；smoke 按 `smoke:true` 正确排除。**双分支并报 + 端点跨越披露 + 不做单一强标签 = 唯一可采信裁定**：跨 0.60 端点 ⇒ 聚合强标签 run 敏感，如实披露（描述性）；EA 否决选项 B（两 run 均值 0.5968 = 未预注册的事后聚合量变更 + 静默择保守标签，触 PS §52 "换加权迁移端点＝授权自动失效"）与选项 C（无 inconclusive 注册支、不得造支）**核验正确**。
- **gate_up 单族漂移归因成立（DA 反事实独立复算）**：r1 配 r2 gate_up wall → util 0.5996<0.60；r2 配 r1 → 0.5913<0.60——单族交换双侧消除跨越 ⇒ 跨越完全由 gate_up 0.5475→0.9141（109.73→65.72µs/call，**1.6698×** run 间漂移）驱动；漂移机制未定位（无 GPU 时钟/温度记录，按 E14 r3 先例如实登记）。其余 6/7 family 两 run 同支稳定，**大 family 达/近可实现读带宽、小 family 远离 roofline 的结构结论两 run 稳健**。
- **分母口径核验**：spec 192GB/s 不变（EA §E 否决"89.5GB/s 为真实带宽上限"推断 = 把单向读吞吐除以双向拷贝载荷率的口径错误，复算 1.219-1.342× 无意义成立）；memcpy 仅载荷率经验参考、双口径并列（2× 流量 ~178.9 ≈ spec 的 93%）；lm_head/gate_up r2 有效单向读吞吐与 D2D 隐含总流量同量级（0.98-1.03×）只作描述性表述 ✓。
- **状态串**：`OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE` 准予（编码双分支并报 + 端点敏感如实），由 Plan 收口落账 + 单次提交固定基线后正式置入 checkpoint/台账（OPT-3 同款两步式）。

## 2. 两项流程披露处置（问题 2）：①追溯性说明准予、非伪造；②E16 披露即可

1. **EA smoke 复审签文件缺失**：EA 已在 results 审计（§A/§F）内**实质复核 smoke 全部门槛**（exit=0 直捕、stdout JSON 可解析、wall finite、`smoke:true` 不入聚合、memcpy=null 跳过、FAR_OFF 仅验路径）——DA 本轮独立复核同样全过。**裁定：准予以 EA results §4/§A/§F 的实质复核记录为据签发追溯性说明**，落 E16 + 落账文档措辞钉死："smoke 复审实质完成于 EA results 审计内，而非独立 smoke 复审签；`reviews/ea_opt4_smoke.md` 未落盘登记为已知流程缺口（非追溯违规）"。**禁止追溯性伪造**：不得补写/倒签 `ea_opt4_smoke.md` 或任何补签文件——闭环第 6 环缺口以披露闭合，不以伪签闭合。
2. **拒覆盖复跑验证无留痕**：签署 §4.4 钉死步骤未兑现（RM 日志恰 3 对、err 日志 3 份全 0B、无 .md 痕迹）。**裁定：E16 披露即可**——三 run_id 唯一、全部新文件零覆盖、拒覆盖代码路径 L193-194 经 CA diff 行级核验在案，属流程留痕缺口而非有效性缺口；**不得以 GPU 复跑补验**（超出 PS §52 三次运行授权；代码路径核验 + 零覆盖事实已足以支撑披露级处置）。

## 3. PAPER_DRAFT v0.5 + E16 落账清单（问题 3）：四点齐备 + T7 §6 备忘可关闭（口径钉死）

- ①**T1 GPU 行**补 OPT-4 isolated 数据：大 family 达/近设备可实现读带宽（lm_head 183.4/183.8GB/s、gate_up r2 175.5 与 D2D 隐含总流量 ~179GB/s 同量级 0.98-1.03×、qkv r2 144.2 达 ~81%——描述性，**禁写"已证实触及带宽上限"**）、小 family 远离（host dispatch 主导，1.4-3.8µs 纯字节时间 vs 24-50µs wall）、isolated 全家族 **6.3-8.3%**/mlp **2.91-4.10%** of A/step 佐证（非证明）in-situ exec/span 读数被非执行因素主导；②**§3 协议**补 OPT-4 一句（隔离热循环、无 profiler、真实权重、聚合 util 预注册端点 0.60/0.30、每 run 判定、n=2 非独立无 CI）；③**§6 局限**补端点敏感性披露（聚合强标签在 0.60 端点处 run 敏感、gate_up 1.67× 漂移、机制未定位）+ **isolated ≠ in-situ**（暖缓存无交错乐观下界）；④**E16 落 `EXPERIMENT_LOG.md`**：全数值（109.106/120.053GB/s、0.568261/0.625275、12,012.5/10,184.2µs、memcpy 89.42/89.48、gate_up 1.6698×）+ 四项披露原文（拒覆盖无留痕、smoke 复审签缺失 + 本裁定 §2 追溯性说明、双分母 9.55%/10.03%、时钟温度未记录）+ 765.33 vs 766.11MB/token "干净核对、不做等式宣称"措辞 + E14 台账注记（census `weight_mb_per_token` 730.6 vs floor×192 隐含 766.1 的 4.9% 字段口径差，预存、不触本轮任何量）。
- 随账更新：`DATA_CONTRACT_FIELDS.md` 登记 `opt4_*` 字段、`RESEARCH_STATUS.md`、`SEAL_48H_LEDGER.md`、`checkpoints/seal_48h_checkpoint.json`（**permanent_boundary 块零改动**）、gh Issue 同步、落账后单次提交；措辞一律按 EA §B/§C/§E 钉死句引用，禁自创口径。
- **T7 §6 mlp 反差备忘：可关闭，口径钉死**——备忘登记的交付物（isolated vs census 描述性对照表）已交付；反差 ~10-15×（mlp isolated 2.91-4.10% vs census exec 42.5-45.2%）已获**部分解释**：isolated 为暖缓存无交错**乐观下界**、in-situ exec 读数被 CUPTI 逐核膨胀（同族真实执行放大约 5-6×）+ launch 交错/冷效应主导，与 E13/E14/E15 自洽。落账标注"closed (partially explained)"；**禁写"反差已完全归因/已消除"**；残余（膨胀精确倍数、gate_up 漂移机制）留 §6 局限披露。T7 §6 处置表 OPT-3/OPT-4 行随落账更新为已执行。

## 4. 下一主线（问题 4）：OPT-4 落账提交后 = artifact 打包 → ACL 差距再闭合（纯 CPU 收尾，准予启动）

- 评审者顺序指令（唯一授权源，逐字）："随后对 OPT-4（GEMV微基准）执行相同操作，然后进行制品打包和ACL差距重新闭合"——OPT-4 收口后剩余即此两项，随后主线见底。**准予启动 artifact 打包计划**（新计划文件，纯 CPU 文档/打包步，无需新五角色 GPU 闭环；先例 = ACL 差距更新"文档步、无需新授权"）：打包白名单钉死 **copy-only**（一键复现清单 + 只读副本/清单/脚本），冻结 22 项、E2/E8、Gate A 原始行、checkpoint 权重**零修改零覆盖**；打包后 `ACL_PAPER_GAP_ANALYSIS.md` 再闭合（维度 #9 可复现 artifact ◐→✅、统计口径行随 OPT-3/OPT-4 证据更新、§0 一句话结论同步）。**T4/T5/T6/OPT-1/OPT-2 仍旁挂**（各自须新授权新闭环，不解禁）；两项收尾完成前不得宣告项目终结态。

## 5. 永久边界与偏离裁定（问题 5）：全部不变、无越权

- **永久边界逐字保持**：算子 1.809× 与模型 1.03×（1.032653×/1.026383×）并列；系统 FAIL/NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 16 行 `PRE_GENERATED_FROZEN_UNUSED`；质量非劣未证、LAMBADA/RULER EM 未评测；已读全文=6。**OPT-4 任一分支落点（含 r2 `WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED`）均不得用于翻转上述任何一项**（PS §52.1.4 逐字保持）。
- **偏离裁定：无越权**。执行侧未重跑凑数（两 run 均入账）、未改端点/分母/加权/锚/中止语义（任何此类改动须回 EA/PS 复签——未发生）；双分母 9.55%/10.03% 属未钉死分母约定的如实双披露，非违门；两项流程缺口均为签认/留痕层，不触算术有效性，处置见 §2；r1/r2 同窗背靠背（02:25:09-02:25:23 +08、n=2 非独立）已如实登记；无 speedup/门槛翻转/TPOT 重定义宣称；isolated≠in-situ 三份 JSON 声明 ✓。

## 下一任务指针（文件级）

1. **Plan 第五角色**：`reviews/plan_opt4_closure.md` — 按本裁定 §3 清单出收口落账计划（E16 + PAPER_DRAFT v0.5 四点 + 两流程缺口补正说明 + DATA_CONTRACT_FIELDS + RESEARCH_STATUS/ledger/checkpoint/gh Issue 同步 → 单次提交固定基线 → checkpoint 置 `OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE` + T7 §6 备忘关闭标注）。
2. **随后 artifact 打包**：新计划 `ARTIFACT_PACKAGING_PLAN.md`（纯 CPU、copy-only 白名单、冻结产物只读）→ 执行 → `ACL_PAPER_GAP_ANALYSIS.md` 再闭合（#9 ◐→✅ + 统计口径行更新）。

## 禁止清单

① 任何 GPU 运行（T4/T5/T6/OPT-1/OPT-2/CUDA Graph/质量评测全部未解禁；拒覆盖补验不得以 GPU 复跑替代披露）；② 补写/倒签 `ea_opt4_smoke.md` 或任何伪签（追溯性说明≠补签）；③ 事后换聚合口径：两 run 均值 0.5968、以 memcpy 载荷 89.5 或 2× 流量作 spec 替代、换加权/端点/分母（触 PS §52 授权自动失效）；④ 声明单一聚合强标签、或写"inconclusive"为新裁定分支（未注册）；⑤ 写"已证实触及带宽上限"、"89.5GB/s 为真实上限故超上限不可能"、"反差已完全归因"、"无失真直接证明"、"双独立验证"；⑥ 用任一分支翻转永久边界任何一项；⑦ 触碰冻结 22 项/E2/E8/Gate A 原始行/checkpoint 权重（artifact 打包仅 copy-only）；⑧ 掩盖四项披露中任何一项；⑨ 把 isolated 数据当 in-situ 真值写入任何落账/论文文本（isolated=乐观下界）；⑩ 借"严禁等我审批"作授权源、DA 之外代行本裁定/代签 PS。

报告路径：`reviews/da_opt4_verdict.md`（本文件，本次裁定唯一写入）。
