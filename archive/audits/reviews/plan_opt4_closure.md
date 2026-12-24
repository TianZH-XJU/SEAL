# OPT-4 闭环收口计划（SEAL 主循环第五角色：Plan）

> 审计人：下一步计划（Plan）。日期：2026-12-01（UTC+08:00）。
> 输入（只读）：DA `reviews/da_opt4_verdict.md`（**CONTINUE**，§3/§4 逐项指定本清单，裁定 `OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE` 提交后正式 CLOSED）、EA `reviews/ea_opt4_results.md`（**OPT4_VERDICT_STAND**，§A-§F 钉死措辞 = 落账唯一措辞源）、EA 签署 `reviews/ea_opt4_signoff.md`（**SIGN_OFF** 六项钉死 + §4 CA 非阻塞 4 项处置）、CA `reviews/ca_opt4_plan.md`（PLAN PASS）+ `reviews/ca_opt4_diff.md`（DIFF PASS，util 唯一 verdict 输入 + 回归测试 L290-296 钉死）、PS `reviews/plan_supervisor_init.md` §52（**OPT4_AUTHORIZED**，基线 `bee796a` 提交在先生效，§52.1.3 收口硬门、§52.1.4 边界不翻转）、`OPT4_GEMV_MICROBENCH_PLAN.md` v2、RM 证据 `triadic-gdn-inference/results/end_to_end/phase1_profile_rm.log` opt4 段（3/3 START/END pid+`exit=0` 直捕、append-only、冻结 22/22=0 mismatch）、`results/end_to_end/opt4_{smoke_opt4,r1_full,r2_full}.json`（本轮只读逐位回读核验：agg 109.1060/120.0528 GB/s、util 0.568261/0.625275、per_step 12,012.5/10,184.2µs、sanity 4/4+4/4、lm_head 0.9554/0.9573、qkv 0.8148/0.7512、gate_up 0.5475/0.9141（109.73→65.72µs/call）、down 0.2183/0.2307、o_proj 0.0990/0.1044、gate_proj 0.0488/0.0740、gate_out 0.0274/0.0343、memcpy 89.423/89.478、smoke 1-family N=20 memcpy=null）；落账目标现状：`EXPERIMENT_LOG.md`（末条 **E15**，L207 起，**无 E16**）、`PAPER_DRAFT.md`（v0.4，T1 GPU 行/§3/§6 均无 OPT-4）、`DATA_CONTRACT_FIELDS.md`（末节 §8 opt3_*，**无 opt4_* 字段**）、`RESEARCH_STATUS.md`（末节 §14，无 OPT-4 节）、`T7_CLOSURE_MATERIAL.md` §6（mlp 反差备忘开启、处置表 OPT-3/OPT-4 行均未标已执行）、`SEAL_48H_LEDGER.md`（末节 §9）、`checkpoints/seal_48h_checkpoint.json`（round 13、`OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`、`next_task=OPT4_LOOP_LAUNCH`、无任何 opt3/opt4 摘要键——OPT-3 收口实际执行即为最小硬改式，本轮沿此先例）；git 实核：HEAD `6c464bd` = 3 份 JSON `baseline_commit` 逐位一致，`git status` 恰为运行产物白名单 + 2 份评审报告（`ea_opt4_results.md`/`da_opt4_verdict.md`；`ea_opt4_smoke.md` **确未落盘** = 流程披露①），无 src/kernel/model/冻结产物漂移；gh 只读：Issue **#5**（T7 收口）与 **Epic #6** 均 OPEN。
> 方法：只读取证（read/grep/git/gh 只读 + JSON 纯 CPU 回读）。**唯一写入即本文件**；未改源码/数据/其他报告，未运行 GPU。
> 职权：Plan 不授权任何新实验、不执行任何落账写入（落账由主进程按本计划执行）；本报告不改变任何永久边界；下一主线（artifact 打包）仅为 DA §4 已准予启动的计划预告。

---

## 0. 状态基线

- 五角色链齐备且零越权：CA PLAN PASS + DIFF PASS（阻断级 predetermined-verdict 缺陷修死：`aggregate_util_vs_spec` 无纲量 util 为唯一 verdict 输入，回归测试 L290-296 钉死）→ EA SIGN_OFF（六钉死）→ **PS §52 `OPT4_AUTHORIZED`**（基线 `bee796a` 提交在先生效）→ smoke（**实质复核完成于 EA results 审计 §A/§F 内，独立复审签文件未落盘——披露①，DA §2 准予追溯性说明、禁伪签**）→ 3 次矩阵（smoke + r1/r2_full；RM 3/3 直捕、冻结 22/22）→ EA 结果 `OPT4_VERDICT_STAND` → DA **CONTINUE**（双分支裁定成立 + DA 独立重算 0 delta：反事实 0.5996/0.5913、漂移比 1.6698×、双分母 9.55%/10.03%、冻结第 22 项 sha256 全量复算逐字一致）→ 本 Plan。PS §52.1.3 收口硬门（smoke 不入聚合 + sanity 4/4 + 稳定性如实披露 + mlp 反差对照表 + EA/DA/Plan 各自另签 → E16 + PAPER_DRAFT v0.5 + 单次提交）已全部满足。
- 裁定核心：**双分支并报 + 端点跨越披露 + 不做单一强标签 = 唯一可采信裁定**——r1 util **0.568261** → `WEIGHT_STREAM_SUB_ROOFLINE`、r2 **0.625275** → `WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED`（0.60 归强标签、测试两侧钉死）；跨越**完全**由 gate_up 0.5475→0.9141（109.73→65.72µs/call，**1.6698×** run 间漂移）驱动（DA 反事实独立复算：单族交换双侧消除跨越、均落 <0.60）；漂移机制未定位（无 GPU 时钟/温度记录，E14 r3 先例如实登记）。大 family 达/近可实现读带宽、小 family 远离 roofline 的**结构结论两 run 稳健**。
- 台账缺口（本轮只读复核）：EXPERIMENT_LOG 无 E16 条目；PAPER_DRAFT v0.4 无 OPT-4 数据；`DATA_CONTRACT_FIELDS.md` 无 `opt4_*` 字段（EA §F 账面披露项）；`RESEARCH_STATUS.md` 无 §15；T7 §6 mlp 反差备忘未关闭（处置表 OPT-3/OPT-4 两行均未标已执行）；`SEAL_48H_LEDGER.md` 无 §10；checkpoint round 13、无 OPT-4 状态；OPT-4 运行产物 + EA/DA 两份评审报告未提交。
- 主线定性（DA §4，评审者顺序指令唯一授权源逐字）：「随后对 OPT-4（GEMV微基准）执行相同操作，然后进行制品打包和ACL差距重新闭合」——本计划只收口 OPT-4（零 GPU、纯落账链）；收口后剩余 = **artifact 打包 → ACL 差距再闭合**两项纯 CPU 收尾，随后主线见底。

---

## 1. P0 顺序清单（文件级；每项一句必含点）

| 序 | 目标文件（动作） | 一句必含点 |
|---|---|---|
| P0-1 | `EXPERIMENT_LOG.md`（追加 **E16** 条目，置于 E15 之后） | 双分支并报 r1 `SUB_ROOFLINE` 0.5683 / r2 `MEMORY_BOUND` 0.6253 + gate_up 0.547→0.914（1.67×）驱动跨越 + 反事实 0.5996/0.5913 均 <0.60 + 不做单一强标签；全数值（agg 109.106/120.053 GB/s、per_step 12,012.5/10,184.2µs、memcpy 89.42/89.48）+ 逐 family + isolated 6.3-8.3% vs in-situ exec 36-41% + mlp 反差表 closed (partially explained) + 四项披露原文 + 冻结 22/22 + CA 非阻塞 4 项按签署处置 |
| P0-2 | `PAPER_DRAFT.md`（v0.4 → **v0.5**，四点） | ①T1 GPU 行补 isolated（大 family 近拷贝隐含流量 ~179GB/s 同量级、小 family FAR_OFF、isolated 6.3-8.3% 佐证）；②§3 补 OPT-4 一句（隔离热循环、真实权重、聚合 util 端点 0.60/0.30、每 run 判定、n=2 无 CI）；③§6 补端点敏感 + isolated≠in-situ 两条；④**摘要/结论零改动**（双分支不进摘要避免过度简化） |
| P0-3 | `DATA_CONTRACT_FIELDS.md`（追加 §9） | `opt4_*` 字段登记（EA §F 账面披露项；含 util 唯一 verdict 输入、sanity 锚四 config dict、memcpy 载荷率口径、smoke 陷阱注记） |
| P0-4 | `RESEARCH_STATUS.md`（追加 **§15**，镜像 §14 体例；不动既有节） | OPT-4 双分支收口节 + 状态串 `OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE` + 披露一行 + 边界不变；（非强制建议项）§7 任务表补 OPT-3/OPT-4 行 + 管理同步行 |
| P0-5 | `T7_CLOSURE_MATERIAL.md`（§6 两处更新） | mlp 反差备忘 → **closed (partially explained)**（禁"完全归因"）；处置表 OPT-3/OPT-4 两行随账更新为已执行（DA §3 明令） |
| P0-6 | `SEAL_48H_LEDGER.md`（纯追加 **§10**，镜像 §9 表式） | 授权/执行/裁定/披露/审计/状态六行 + E14 台账注记（census `weight_mb_per_token` 730.6 vs floor×192 隐含 766.1 的 4.9% 字段口径差，预存、不触本轮任何量） |
| P0-7 | `checkpoints/seal_48h_checkpoint.json`（台账同步） | round 13→**14**、`current_phase=OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE`、`next_task=ARTIFACT_PACKAGING_MAINLINE`、`failed_attempts` 零新增；**permanent_boundary 块零改动**；（建议项）`task_status` 加 `opt4_gemv_microbench` 键 + `opt4_gemv_microbench` 摘要键（镜像 e14 体例） |
| P0-8 | gh Issue 同步（只评论/备注，不新建不关闭） | **#5 评论**：OPT-4 双分支收口（两分支数值 + gate_up 反事实 + 四项披露 + mlp 备忘 closed (partially explained)）；**Epic #6 备注**：OPT-4 CLOSED、下一主线 = artifact 打包（纯 CPU）→ ACL 差距再闭合；禁触 #3/#7/#8/#9 |
| P0-9 | git 提交（固定基线，**单次**） | 一个 commit 收全 OPT-4 链（P0-1..P0-8 落账文本 + 3 份评审报告 + 3 份 JSON + 7 份日志/冻结清单 + RM 日志追加）；提交信息写明 `OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE`；提交后 OPT-4 正式 **CLOSED**（DA §1 两步式） |

**顺序理由（依赖图，沿 E15 先例）**：P0-1 先行——EXPERIMENT_LOG 是全仓声明的事实源与 DA §3 清单第一落点，后续每份文本的证据指针都指向 E16 → P0-2 论文四点引用 E16 数值（措辞以 EA §B/§C/§E 钉死句为准绳，禁自创口径）→ P0-3/P0-4/P0-5 随账文档（合同字段 + 权威状态 + T7 备忘）引用已落盘的 E16 → P0-6 ledger §10 记录"收口文本已落"状态 → P0-7 checkpoint 前推 round/phase/next_task（**必须后置于 P0-1..P0-6**，台账记录的是落账完成态）→ P0-8 Issue 同步在提交前完成，使提交信息可引用最终状态 → P0-9 单次提交固定基线、避免半更新状态被重启误判；artifact 打包在提交后另行启动，**不在本提交内**。

---

## 2. 逐项展开（目标文件 × 必含内容点 × 措辞钉死）

### 2.1 P0-1 `EXPERIMENT_LOG.md` E16 条目（置于 E15 之后，纯追加）

- **表结构**：沿用 E14/E15 条目式（`## E16 — OPT-4 隔离 GEMV/GEMM 权重流 microbench（已执行，双分支裁定 OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE）` + `| 键 | 记录 |` 表）。**措辞一律按 EA `ea_opt4_results.md` §B/§C/§E + DA 裁定钉死句引用，禁自创口径**。
- **授权行**：评审者 2026-11-30 顺序指令「OPT-3 → OPT-4（GEMV微基准）→ artifact 打包 → ACL 差距再闭合」逐字引用为唯一授权源（"严禁等我审批"仅节奏语境、不列为授权源）+ CA PLAN PASS + CA DIFF PASS（util 唯一 verdict 输入 L77-79/L157/L171 + 回归测试 L290-296）+ EA SIGN_OFF 六钉死 + **PS §52 `OPT4_AUTHORIZED`**（基线 `bee796a` 提交在先生效）+ 五角色链指针。
- **协议行**：**7 family 真实权重**（qkv/gate_proj/gate_out/o_proj/gate_up/down 各 24 层 + lm_head 1；F32 lazy 读 → `.to(torch.bfloat16)`（同 `load_e4_model.py:48`）→ `.cuda()`，只读不落盘）；**聚合 util 三分支**（`aggregate_util_vs_spec` = Σ(bytes×reps) ÷ Σ(真实 wall µs×reps) ÷ 192 spec，无纲量、**唯一 verdict 输入**；端点预注册 **0.60/0.30**，0.60 归强标签、测试两侧钉死；GB/s 裸值仅 `aggregate_gb_s` 描述分列）；**wall 裁定**（perf_counter 块首尾 sync、热循环无逐步 sync；CUDA Event 双轨仅描述）+ **D2D memcpy 参考**（≥256MB `copy_()`，经验参考、不作 spec 替代，H2D 禁用缺席兑现）+ **sanity 锚**（Σ(wall×calls_per_step) ≤ G_ub 四 config 常数 73,983/75,903/84,891/76,706µs，任一 FAIL 中止）；bytes = 权重+bias 2B/entry（activation 不计，权重流口径声明）；无 profiler；`TRITON_DEFAULT_FP_FUSION=0` 硬断言 fail-fast；N=200/family、warmup 20 逐步 sync；25 项逻辑测试；n=2 同窗非独立、无 bootstrap/CI。
- **执行行**：smoke + r1_full/r2_full **3/3 .NET 直捕 pid+exit=0**（16.7/7.1/6.5s ≪ 10min）；RM 日志 append-only（Gate A 原始行保留）；r1/r2 同窗背靠背（02:25:09-02:25:23 +08）如实登记；**冻结 22/22 = 0 mismatch**（21 项 + 第 22 项 `e14_kernel_census.json` sha256 = `EEC5B7EDE4C9C37C75ECEA233B83170F0B2B87DF592653CB99D20A4F2E7B1B20`，EA/DA 双独立全量复算逐字一致）；err 日志 3 份全 0B；smoke 按 `smoke:true` 正确排除（单 family N=20、memcpy=null、FAR_OFF 仅验路径）；`opt4_*` 新文件零覆盖。
- **裁定行（双分支并报，钉死）**：r1 聚合 **109.106040 GB/s**、util **0.568261** → `WEIGHT_STREAM_SUB_ROOFLINE`、per_step **12,012.5µs**；r2 **120.052781 GB/s**、util **0.625275** → `WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED`、per_step **10,184.2µs**；sanity 锚对 G_ub 四常数 **4/4+4/4 pass**。**跨 0.60 端点 ⇒ 聚合强标签 run 敏感（描述性披露，非新增裁定分支——三分支无 inconclusive 注册支）；双分支并报 + 不做单一强标签 = 唯一可采信裁定**；两 run 均值 0.5968 属未预注册事后聚合量变更、EA §B 否决（触 PS §52.2 授权自动失效）。
- **归因行**：跨越**完全**由 **gate_up 0.5475→0.9141**（wall/call 109.73→65.72µs，**1.6698×** run 间漂移）驱动——DA 反事实独立复算：r1 配 r2 gate_up → util **0.5996**<0.60；r2 配 r1 → **0.5913**<0.60；单族交换双侧消除跨越；漂移机制未定位（无 GPU 时钟/温度记录，按 E14 r3 先例如实登记）。其余 6/7 family 两 run 同支稳定，**"大 family 达/近可实现读带宽、小 family 远离 roofline"结构结论两 run 稳健**。
- **逐 family 行**：lm_head 65.5MB **0.955/0.957**（183.4/183.8GB/s）、qkv 6.4MB **0.815/0.751**（156.4/144.2，r2 达 D2D 隐含总流量 ~81%）、gate_up 11.5MB 0.547/**0.914**（105.1/175.5GB/s——r2 与 D2D 拷贝隐含总 DRAM 流量 **~179GB/s 同量级 0.98×**，描述性）；中档 down **0.218/0.231**、o_proj **0.099/0.104**；小 family 远离：gate_proj 0.34MB **0.049/0.074**、gate_out 0.26MB **0.027/0.034**（纯字节时间 1.4-3.8µs vs wall 24-50µs ⇒ host dispatch/launch 开销主导，FAR_OFF 描述性）。
- **份额行（钉死，EA §C）**：isolated 热循环下 GEMV/GEMM 全家族真实执行 ≈ **A/step 的 6.3-8.3%**（r1 7.42-8.29%、r2 6.29-7.03%），远小于同族 in-situ exec 读数（GPU exec 的 75.0-77.6%，折合 A/step 的 **~36-41%** = 56.0-65.9ms/step CUPTI 膨胀上界）——**佐证（非证明）** in-situ exec/span 读数被非执行因素（CUPTI 逐核膨胀约 5-6× + launch 交错/冷效应）主导；**isolated = 暖缓存无交错乐观下界、isolated ≠ in-situ**，in-situ 占比仍以 E14 census 为结构证据；与 E15（A/step > 1.86×G_ub）方向自洽。
- **memcpy 行（钉死，EA §E）**：D2D `copy_()` 256MB 实测 **89.423/89.478GB/s** = **双向拷贝载荷率**（bytes-copied/s），DRAM 总流量 2×（一读一写）≈ **178.9/179.0GB/s ≈ spec 的 93%**——双口径并列披露；memcpy 仅经验参考、不作 spec 替代；**禁写"89.5GB/s 为真实带宽上限故 aggregate 超上限不可能"**（单向读吞吐 ÷ 双向载荷率 = 口径错误，EA 复算 1.219-1.342× 无意义）；lm_head/gate_up r2 有效单向读吞吐与 D2D 隐含总流量同量级（0.98-1.03×）**只作描述性表述，禁写"已证实触及带宽上限"**。
- **mlp 反差对照行（PS §52.1.3 交付物，描述性）**：mlp（gate_up+down）isolated r1 **5,935.2** / r2 **4,702.5µs/step** = A/step 的 **2.91-4.10%** vs census mlp exec **42.5-45.2%**（CUPTI 膨胀上界）——反差 ~10-15×，**closed (partially explained)**（isolated 乐观下界 + 逐核膨胀 + launch 交错主导，与 E13/E14/E15 自洽）；**禁写"反差已完全归因/已消除"**，残余（膨胀精确倍数、gate_up 漂移机制）留论文 §6 披露；**765.33 vs 766.11MB/token（0.10%）"干净核对、不做等式宣称"** 措辞按签署 §5.3 落账。
- **四项披露行（原文落账，任一缺失即清单不完整）**：①**EA smoke 复审签文件未落盘**——smoke 复审**实质完成于 EA results 审计（§A/§F）内、非独立复审签**；按 DA §2 签发**追溯性说明**："smoke 复审实质完成于 EA results 审计内，`reviews/ea_opt4_smoke.md` 未落盘登记为已知流程缺口（非追溯违规）"；**禁止补写/倒签任何补签文件**。②**拒覆盖复跑验证无留痕**（签署 §4.4 钉死步骤未兑现：RM 日志恰 3 对、err 全 0B、无 .md 痕迹）——**披露级处置即可**（三 run_id 唯一、全部新文件零覆盖、代码路径 L193-194 经 CA diff 行级核验在案；**不得以 GPU 复跑补验**，超出 PS §52 三次运行授权）。③**r1/r2 稳定性双分母**：|Δ|/mean = **9.55%**（门内）、|Δ|/r1 = **10.03%**（名义超 10%）——分母约定未钉死，两口径并列如实披露，均描述性。④**GPU 时钟/温度态未记录**（E14 r3 先例）。另：**gate_up 单 family 漂移单列一行披露**（机制未定位），连同四项一并入账。
- **CA 非阻塞 4 项按签署处置行**：①队列深度披露（per-family 热循环 ~4,800 无 sync launch 触 ~1,024 pending = 良性 host 背压，账面披露）；②finite guard 先验（`conversion_error.json` 315 tensors、max_abs 0.015554 复验 + 3 run `finite_guard=true`）；③memcpy 有效值口径 → 按 §E 双口径钉死；④拒覆盖复跑未留痕 → 披露②处置（唯一处置缺口，不翻转裁定）。
- **随记行**：DA/EA 指定随账——`DATA_CONTRACT_FIELDS.md` §9 `opt4_*` 字段登记；T7 §6 mlp 备忘 closed (partially explained) + 处置表 OPT-3/OPT-4 行更新为已执行；**E14 台账注记**：census 自身 `weight_mb_per_token`=730.6MB 与其 floor×192 隐含 766.1MB 差 4.9% = **预存 E14 工件字段口径差、不触本轮任何量**（如实注记，E14 条目原文零改动）；`baseline_commit` 无 git_dirty 字段（OPT-3 同款，运行时 untracked 脚本属预期）。
- **审计行**：CA `ca_opt4_plan/diff.md`（PASS×2，25 tests）→ EA `ea_opt4_signoff.md`（SIGN_OFF 六钉死）→ PS §52（`OPT4_AUTHORIZED`）→ RM（3/3 直捕、append-only、冻结 22/22）→ EA `ea_opt4_results.md`（`OPT4_VERDICT_STAND`）→ DA `da_opt4_verdict.md`（CONTINUE，双分支裁定成立）→ Plan 本报告。
- **边界行**：无 speedup/门槛翻转/TPOT 重定义宣称；**任一分支落点（含 r2 `WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED`）均不得用于翻转永久边界任何一项**（PS §52.1.4 逐字保持）：算子 1.809× 与模型 1.03×（1.032653×/1.026383×）并列；系统 FAIL/NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 16 行 `PRE_GENERATED_FROZEN_UNUSED`；质量非劣未证、LAMBADA/RULER 未评测；已读全文=6；isolated ≠ in-situ（3/3 JSON 声明）；单模型（checkpoint sha `295ecd66…`）/单 GPU；n=2 非独立无 CI；192GB/s spec 未实测。
- **状态行**：OPT-4 **CLOSED** = `OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE`（按 DA §1/§15 两步式：全链落账 + 单次提交固定基线后正式生效）。

### 2.2 P0-2 `PAPER_DRAFT.md` v0.5 四点（摘要/结论零改动）

- **头部**：v0.4 → **v0.5（2026-12-01）**；draft 注记行补一句 OPT-4 升级说明（isolated microbench 双分支、全部数值溯源 `opt4_*.json`/E16）；红线清单 (1)-(8) 保持。
- **① T1 GPU 行补 isolated（该行末尾追加，不动 wall 行与既有数值）**："isolated hot-loop microbench (OPT-4, real weights, 24 layers x 7 families): large families run at/near the device's achievable read bandwidth — lm_head 183.4/183.8 GB/s, gate_up r2 175.5, qkv r2 144.2 (0.98-1.03x of the D2D-copy implied total DRAM flow ~179 GB/s, descriptive); small families far off roofline (byte-time 1.4-3.8µs vs wall 24-50µs, host-dispatch dominated); aggregate util r1 0.568 / r2 0.625 (dual branch); isolated family total ≈ 6.3-8.3% of A/step — corroborating (not proving) that in-situ exec/span readings are dominated by non-execution factors." **禁写"已证实触及带宽上限"**。
- **② §3 协议补 OPT-4 一句**（第三测量段 OPT-3 句之后）："An isolated GEMV/GEMM weight-streaming microbench (OPT-4) times the seven weight families (24 layers each + lm_head) with real checkpoint weights in a profiler-free hot loop; the pre-registered aggregate-util endpoints are 0.60/0.30, adjudicated per run (n=2, non-independent, no CI), with a D2D-copy empirical reference reported alongside (never substituting) the vendor spec."
- **③ §6 局限补两条**：(a) **端点敏感性**——"the aggregate strong label is run-sensitive at the 0.60 endpoint (r1 0.568 sub-roofline vs r2 0.625 memory-bound); the crossing is driven entirely by one family's 1.67x run-to-run drift (gate_up, mechanism unlocated), so both branches are reported and neither is claimed"; (b) **isolated ≠ in-situ**——"the microbench is a warm-cache, non-interleaved optimistic lower bound; in-situ shares remain those of the E14 census (CUPTI-inflated upper bounds)"。
- **④ 摘要/§7/结论零改动**：双分支不进摘要/结论（避免把 run 敏感端点落点过度简化为单一叙事）；T2/T3/T4/T5 行零改动。
- **红线**：措辞逐句按 EA §B/§C/§E 钉死句引用；禁丢 "≥/at least/lower bound/CUPTI 上界" 语义；禁把 isolated 写成 in-situ 真值；禁"双独立验证"式表述。

### 2.3 P0-3 `DATA_CONTRACT_FIELDS.md` §9 `opt4_*` 字段登记

- 文末追加"## 9. opt4_* 字段登记（2026-12-01 追加）"：`schema_version=opt4_weight_stream_v1`、`created_utc`/`baseline_commit`（无 git_dirty 字段，OPT-3 同款注记）、`run_id`、`smoke`、`n_reps`/`warmup_reps`、`weight_source`（真实 checkpoint 只读，CA 命名差异注记）、`isolated_not_in_situ=true`、`fp_fusion=0`（硬断言）、`families[]`（family/shape/`bytes_per_call`（权重+bias 2B/entry）/`calls_per_step`/`wall_us_per_call`/`gb_s_wall`/`util_vs_spec`/per-family verdict 并列不作强标签）、`aggregate_gb_s`（描述分列）、**`aggregate_util_vs_spec`（唯一 verdict 输入）**、`aggregate_verdict`（三分支端点 0.60/0.30，0.60 归强标签）、`per_step_weight_stream_us` + `sanity_anchor_per_step_le_g_ub`（四 config pass dict，任一 FAIL 中止）、`spec_note`（vendor ~192GB/s 未实测）、`memcpy_d2d_reference`（mode/bytes/seconds_per_copy/gb_s；**载荷率口径注记：DRAM 总流量 2×，仅经验参考**）、`correctness_rel_logits="N/A+理由"`、`finite_guard`。**smoke 陷阱注记**：`smoke:true` 单 family N=20、`memcpy_d2d_reference=null`、其 FAR_OFF 仅验路径，不入任何聚合。性质：文档层登记（EA §F 账面披露项），只追加不覆写 §1-§8。

### 2.4 P0-4 `RESEARCH_STATUS.md` 增量随账

- **总原则：不动 §6/§12-§14 既有文本**，只追加。
- **追加 §15（镜像 §14 体例）"OPT-4 隔离权重流 microbench双分支收口（2026-12-01，追加节）"**，四行：①一句裁定（双分支并报 r1 SUB_ROOFLINE 0.5683 / r2 MEMORY_BOUND 0.6253、端点跨越由 gate_up 1.67× 漂移驱动、反事实 0.5996/0.5913、不做单一强标签；大 family 近拷贝隐含总流量 ~179GB/s 同量级/小 family FAR_OFF 结构两 run 稳健；isolated 6.3-8.3% vs in-situ exec 36-41% 佐证非执行因素主导；memcpy 双口径 89.4/89.5 载荷、2×≈179≈spec 93%）；②状态行（OPT-4 **CLOSED** = `OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE`；Issue #5 已评论同步）；③披露一行（四项流程/描述性披露 + gate_up 漂移 + T7 §6 mlp 备忘 **closed (partially explained)**）；④指针 + 边界注（`EXPERIMENT_LOG.md` E16、`reviews/{ea_opt4_results,da_opt4_verdict}.md`；任一分支不翻转任何永久边界；isolated ≠ in-situ；E7 仍是唯一 TPOT 锚）。头部时间戳更新。
- **非强制建议项（主进程裁量）**：§7 任务表补"OPT-3 直测 / OPT-4 权重流 microbench"两行（DONE + 状态串）+ 管理同步行补本轮新增文件清单——注：OPT-3 收口实际执行未在 §7 表加行（本轮只读复核确认），故此为完整性建议、非 DA §3 硬性清单；若加，两行同加。

### 2.5 P0-5 `T7_CLOSURE_MATERIAL.md` §6 两处更新（DA §3 明令）

- **mlp 反差备忘 → 关闭**：在 OPT-4 处置行（L47）或 §6 备忘处标注 **"closed (partially explained)（2026-12-01）"**——交付物（isolated vs census 描述性对照表）已交付；反差 ~10-15× 部分解释（isolated 乐观下界 + CUPTI 逐核膨胀 + launch 交错/冷效应，与 E13/E14/E15 自洽）；**禁写"反差已完全归因/已消除"**；残余（膨胀精确倍数、gate_up 漂移机制）由论文 §6 披露承接。
- **处置表两行更新为已执行**：OPT-3 行（L46）→ "已执行并 CLOSED（2026-12-01，`OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`）"；OPT-4 行（L47）→ "已执行并 CLOSED（2026-12-01，`OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE`，双分支并报）"；OPT-1/OPT-2 行保持"须新授权新闭环"不动；节标题"当前全部未授权"可随之补注"（OPT-3/OPT-4 已于 2026-12-01 执行并关闭）"。

### 2.6 P0-6 `SEAL_48H_LEDGER.md` §10（纯追加，镜像 §9 表式并扩展）

- 文末追加"## 10. OPT-4 隔离 GEMV/GEMM 权重流 microbench 轮（2026-12-01，追加）"，六行：**授权**（评审者顺序指令逐字 + PS §52 `OPT4_AUTHORIZED`，基线 `bee796a` 提交在先生效）/ **执行**（GPU 分钟级 3 次：smoke + r1/r2 全 7 family N=200 + D2D 参考；.NET 直捕 3/3 exit=0（16.7/7.1/6.5s）；RM 日志 append-only；r1/r2 同窗背靠背 n=2 非独立如实；冻结 **22/22**=0 mismatch（含 census sha256 全量复算）/ **裁定**（双分支并报 r1 0.5683 SUB_ROOFLINE / r2 0.6253 MEMORY_BOUND + 端点跨越由 gate_up 1.67× 漂移驱动（反事实 0.5996/0.5913 均 <0.60）+ 不做单一强标签；大/小 family 结构结论两 run 稳健；isolated 6.3-8.3% vs in-situ exec 36-41% 佐证；memcpy 双口径 2×≈179≈spec 93%；mlp 反差 closed (partially explained)）/ **披露**（四项：拒覆盖复跑无留痕、smoke 复审签追溯性说明、双分母 9.55%/10.03%、时钟温度未记录 + gate_up 漂移机制未定位；**E14 台账注记**：census `weight_mb_per_token` 730.6 vs floor×192 隐含 766.1 的 4.9% 字段口径差，预存工件、不触本轮任何量）/ **审计**（CA×2 + EA 签署/结果 + PS §52 + RM + DA + Plan 指针）/ **状态**（OPT-4 CLOSED=`OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE`；下一主线 = **artifact 打包（纯 CPU copy-only）→ ACL 差距再闭合**，评审者指示最后两项；T4/T5/T6/OPT-1/OPT-2 旁挂不解禁）。

### 2.7 P0-7 `checkpoints/seal_48h_checkpoint.json`

- `current_round` 13→**14**；`current_phase` → **`OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE`**；`next_task` → **`ARTIFACT_PACKAGING_MAINLINE`**；`updated_utc` 刷新（2026-12-01）。
- **`failed_attempts` 零新增**（3/3 全 exit=0）；**`permanent_boundary` 块零改动（逐字节保持）**；`user_authorization`/`prerequisites`/`abort_conditions` 不动。
- **建议项（非阻塞，主进程裁量）**：`task_status` 增键 `"opt4_gemv_microbench": "DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE"`；新增 `opt4_gemv_microbench` 摘要键（镜像 `e14_bottleneck_census` 体例）：`status: "DUAL_BRANCH_ENDPOINT_SENSITIVE"`、`r1: "util 0.568261 -> WEIGHT_STREAM_SUB_ROOFLINE (109.106 GB/s, per_step 12,012.5us)"`、`r2: "util 0.625275 -> WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED (120.053 GB/s, per_step 10,184.2us)"`、`crossing_driver: "gate_up 0.5475->0.9141 (109.73->65.72us/call, 1.6698x); counterfactual swap 0.5996/0.5913 both <0.60; mechanism unlocated"`、`no_single_strong_label: true`、`memcpy: "D2D payload 89.42/89.48 GB/s; total DRAM flow 2x ~179 = 93% of spec (descriptive)"`、`isolated_vs_insitu: "all-family isolated 6.3-8.3% of A/step vs in-situ exec ~36-41% (CUPTI-inflated upper bound); isolated = optimistic lower bound, not in-situ"`、`disclosures: "refuse-overwrite rerun left no trace (disclosure-level); EA smoke re-review substantively done inside results audit (ea_opt4_smoke.md not saved, known gap); r1/r2 dual denominators 9.55%/10.03%; GPU clocks/temp not recorded"`。——注：OPT-3 收口实际执行即未加摘要键（本轮实核 checkpoint 无任何 opt3 键），沿最小硬改先例时以 round/phase/next_task 三项为 DA 硬清单。

### 2.8 P0-8 gh Issue 同步（只评论/备注，不新建不关闭）

- **Issue #5（T7 收口）评论**：OPT-4 隔离权重流 microbench 收口——双分支并报（r1 util 0.568261 `WEIGHT_STREAM_SUB_ROOFLINE` / r2 0.625275 `WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED`），端点跨越由 gate_up 1.67× run 漂移驱动（反事实 0.5996/0.5913 均 <0.60），不做单一强标签；大 family 达/近可实现读带宽、小 family FAR_OFF 两 run 稳健；isolated 全家族 6.3-8.3% of A/step vs in-situ exec ~36-41%（膨胀上界）佐证非执行因素主导；memcpy D2D 双口径（载荷 89.4/89.5、2× 总流量 ≈179≈spec 93%）；T7 §6 mlp 反差备忘 **closed (partially explained)**；四项披露如实（含 smoke 复审签追溯性说明、拒覆盖复跑无留痕）；状态串 `OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE`；措辞注记一句（isolated=乐观下界 ≠ in-situ；任一分支不翻转永久边界；无 CI）。
- **Epic #6 备注**：OPT-4 CLOSED（提交后生效）；下一主线 = **artifact 打包**（新计划 `ARTIFACT_PACKAGING_PLAN.md`，纯 CPU copy-only）→ **ACL 差距再闭合**（`ACL_PAPER_GAP_ANALYSIS.md` #9 ◐→✅ 等），评审者指示最后两项；T4/T5/T6/OPT-1/OPT-2 仍旁挂须各自新授权新闭环。
- 禁新建任何 Issue；禁关闭 #5/#6；禁更新 #3/#7/#8/#9 状态。

### 2.9 P0-9 提交（固定基线，单次）

- **单次 commit** 收全 OPT-4 链：`EXPERIMENT_LOG.md`（E16）、`PAPER_DRAFT.md`（v0.5）、`DATA_CONTRACT_FIELDS.md`（§9）、`RESEARCH_STATUS.md`（§15）、`T7_CLOSURE_MATERIAL.md`（§6）、`SEAL_48H_LEDGER.md`（§10）、`checkpoints/seal_48h_checkpoint.json`、`reviews/{ea_opt4_results,da_opt4_verdict,plan_opt4_closure}.md`、3 份 `results/end_to_end/opt4_*.json`、`logs/48h/frozen_before_opt4_full22.txt` + 6 份 `logs/48h/opt4_*.log`、`results/end_to_end/phase1_profile_rm.log`（append-only 追加）。提交信息示例：`OPT-4 weight-stream microbench closed: OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE — dual branch (r1 util 0.568 SUB_ROOFLINE / r2 0.625 MEMORY_BOUND), 0.60 crossing driven by gate_up 1.67x drift (counterfactual 0.5996/0.5913 both below), no single strong label, isolated 6.3-8.3% of A/step vs in-situ exec 36-41%, frozen 22/22`。
- **提交前自查**：git status 与本计划 §0 实核清单一致（无白名单外漂移、无 src/kernel/model/冻结产物改动、E7/E13/E14/E15/opt3 产物零覆盖）；冻结 22 项无 mismatch；P0-1..P0-8 文本落齐后方可提交。
- **提交后**：OPT-4 正式 **CLOSED**（DA §1/§15 两步式）；下一动作 = artifact 打包计划（§3），不在本提交内。

---

## 3. 下一主线预告（DA §4 已准予启动；非本计划授权执行项）

- **`ARTIFACT_PACKAGING_PLAN.md`（新计划文件，纯 CPU 文档/打包步）**：先例 = ACL 差距更新"文档步、无需新五角色 GPU 闭环"。打包白名单钉死 **copy-only**：①一键复现 README（环境指纹：torch/triton/driver/GPU 型号/seed/`TRITON_DEFAULT_FP_FUSION=0` 等环境变量 + 复现命令序列）；②脚本清单（执行入口 + 审计重算脚本，只读副本）；③数据表索引（E7/E13/E14/E15/E16 + `opt3_*`/`opt4_*` JSON 的字段级索引，指针至 `DATA_CONTRACT_FIELDS.md`）；④审计链索引（`reviews/` 全报告清单 + commit 哈希 + Issue 链接）。**冻结 22 项、E2/E8、Gate A 原始行、checkpoint 权重零修改零覆盖（只读副本/清单）**。
- **随后 `ACL_PAPER_GAP_ANALYSIS.md` 再闭合**：维度 #9 可复现 artifact ◐→✅；统计口径行随 OPT-3/OPT-4 证据更新；§0 一句话结论同步。
- **主线见底声明门槛**：上述两项完成前不得宣告项目终结态；T4/T5/T6/OPT-1/OPT-2 仍旁挂（各自须新授权新闭环，不解禁）。本节为预告，artifact 打包的落账顺序以届时 DA/评审链为准。

---

## 4. 禁止项复述（所有落账文本强制；违反即构成偏离，DA 禁止清单逐项）

1. **禁任何 GPU 运行**——T4/T5/T6/OPT-1/OPT-2/CUDA Graph/质量评测全部未解禁；拒覆盖复跑验证**不得以 GPU 复跑替代披露**（超出 PS §52 三次运行授权）。
2. **禁伪签补签**——不得补写/倒签 `reviews/ea_opt4_smoke.md` 或任何补签文件；smoke 复审缺口以 DA §2 授权的**追溯性说明**闭合，不以伪签闭合。
3. **禁事后换聚合口径**——两 run 均值 0.5968、以 memcpy 载荷 89.5 或 2× 流量作 spec 替代、换加权/端点/分母（触 PS §52.2 授权自动失效）。
4. **禁单一强标签声明**、禁造"inconclusive"新裁定分支（未注册）。
5. **禁写"已证实触及带宽上限"、"89.5GB/s 为真实上限故超上限不可能"、"反差已完全归因/已消除"、"无失真直接证明"、"双独立验证"**。
6. **禁用任一分支翻转永久边界任何一项**（含 r2 `WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED`；PS §52.1.4 逐字保持）。
7. **禁触碰冻结 22 项/E2/E8/Gate A 原始行/checkpoint 权重**——收口链全程只读；RM 日志 append-only。
8. **禁掩盖四项披露中任何一项**（拒覆盖无留痕、smoke 复审签追溯性说明、双分母 9.55%/10.03%、时钟温度未记录；gate_up 漂移单列披露）。
9. **禁把 isolated 数据当 in-situ 真值**写入任何落账/论文文本（isolated = 暖缓存无交错乐观下界 ≠ in-situ；in-situ 占比仍以 E14 census 为结构证据）。
10. **禁借"严禁等我审批"作授权源**、禁 DA 之外代行本裁定/代签 PS。

---

## 5. 一句话依赖图

五角色链 + PS §52 齐备（✓）→ **P0-1 E16**（双分支全数值 + 逐 family + 四项披露 + CA 非阻塞 4 项 + 随记）→ **P0-2 PAPER_DRAFT v0.5**（四点，摘要/结论零改动）→ **P0-3 DATA_CONTRACT §9**（opt4_* 字段）→ **P0-4 RESEARCH_STATUS §15** → **P0-5 T7 §6**（mlp 备忘 closed (partially explained) + 处置表两行已执行）→ **P0-6 ledger §10**（含 E14 台账注记）→ **P0-7 checkpoint**（round 14、`OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE`、`ARTIFACT_PACKAGING_MAINLINE`、permanent_boundary 零改动）→ **P0-8 Issue #5 评论 + Epic #6 备注** → **P0-9 单次提交固定基线** → OPT-4 正式 **CLOSED** → 下一主线 = **`ARTIFACT_PACKAGING_PLAN.md`（纯 CPU copy-only）→ ACL 差距再闭合**（评审者指示最后两项，提交后另行启动）。

## 6. 边界声明

本报告为计划文档：不改变任何授权状态与永久边界；不执行任何落账写入（P0-1..P0-9 全部由主进程依本计划执行，落账措辞以 EA §B/§C/§E 钉死句为准绳复核）；全程零 GPU、零源码改动、不触碰冻结产物与 Gate A/E7/E13/E14/E15 原始数据；§3 artifact 打包为 DA §4 已准予的预告、其执行另行按届时评审链落账。

报告路径：`reviews/plan_opt4_closure.md`（本文件，本次 Plan 唯一写入）。
