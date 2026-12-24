# OPT-3 闭环收口计划（SEAL 主循环第五角色：Plan）

> 审计人：下一步计划（Plan）。日期：2026-12-01（UTC+08:00）。
> 输入（只读）：DA `reviews/da_opt3_verdict.md`（**CONTINUE**，§3 指定本清单）、EA `reviews/ea_opt3_results.md`（**OPT3_VERDICT_STAND**，§A-§F 钉死措辞）、EA 签署 `reviews/ea_opt3_signoff.md`（六项钉死）、EA smoke `reviews/ea_opt3_smoke.md`（**SMOKE_PASS_ALLOW_MATRIX**，§4.1 必改已按钉死口径落实）、CA `reviews/ca_opt3_plan.md`（PLAN PASS）+ `reviews/ca_opt3_diff.md`（DIFF PASS，22 tests）、PS `reviews/plan_supervisor_init.md` §51（**OPT3_AUTHORIZED**，§51.1.3 收口硬门）、`OPT3_LAUNCH_GAP_PLAN.md` v2、RM 证据 `results/end_to_end/phase1_profile_rm.log` opt3 段（9/9 START/END pid+exit=0 直捕、append-only、冻结 21/21=0 mismatch）；`EXPERIMENT_LOG.md`（末条 E14，L192-205）、`PAPER_DRAFT.md`（v0.3）、`SEAL_48H_LEDGER.md`（末节 §8）、`checkpoints/seal_48h_checkpoint.json`（round 12、`current_phase=PAPER_DRAFT_V0_2_AUDITED`）、`RESEARCH_STATUS.md`（§7/§12-§13）、`DATA_CONTRACT_FIELDS.md`（无 opt3 字段）；git 实核（HEAD `7e690a1`，untracked = 9 份 `opt3_*.json` + 18 份 run 日志 + 2 份冻结清单 + 3 份 review（ea_opt3_smoke/results、da_opt3_verdict）+ 本计划，唯一 tracked 改动 = RM 日志 append-only 追加，无源码/冻结产物漂移）。
> 方法：只读取证（read/grep/git 只读）。**唯一写入即本文件**；未改源码/数据/其他报告，未运行 GPU。
> 职权：Plan 不授权任何新实验、不执行任何落账写入（落账由主进程按本计划执行）；OPT-4 仅作计划骨架预告，其执行须另走完整五角色闭环 + PS §52。本报告不改变任何永久边界。

---

## 0. 状态基线

- 五角色链齐备且零越权：CA×2 PASS → EA SIGN_OFF（六钉死）→ PS §51 `OPT3_AUTHORIZED`（基线 `7e690a1` 提交在先生效）→ smoke `SMOKE_PASS_ALLOW_MATRIX` → 8 次矩阵（RM 9/9 直捕、冻结 21/21）→ EA 结果 `OPT3_VERDICT_STAND` → DA `CONTINUE` → 本 Plan。PS §51.1.3 收口硬门（九次运行 + EA smoke 复审 + EA 结果审计 + DA/Plan 各自签署）已全部满足。
- 裁定核心：**8/8 `LAUNCH_BOUND_CONFIRMED_JOINT`**，per-run D **1.864-2.110**（精确 1.8643-2.1099）、config 均值 **1.875-2.090**（1.8746-2.0902）、对 1.5 阈值余量 **1.243-1.393×**（最弱 L512_fused_r2 仍高 24.3%）；determinism 4/4（18 块末哈希逐位相等）；直测非 GPU 份额 **per-run 47.39-53.64%**（config 均值 47.84-53.35%），与 E14 注册下界 45.0-52.2% **并列引用、不替代**（共享同一 G_ub 常数，**不是** GPU 侧两个独立估计）。证据形态升级（推断 → 直接计时）、**数值不升级**。
- 台账缺口（本轮只读复核）：EXPERIMENT_LOG 无 E15 条目；PAPER_DRAFT 仍 v0.3（T1 wall 行/摘要/§3/§6 均无 OPT-3）；`DATA_CONTRACT_FIELDS.md` 无 `opt3_*` 字段（CA 方案 §4 非阻塞遗留）；SEAL_48H_LEDGER 无 OPT-3 节（末节 §8）；checkpoint round 12、无 `opt3_launch_gap` 键、`next_task=ACL_GAP_RECLOSURE_THEN_ARTIFACT_PACKAGE_THEN_V03_COMMIT`（v0.3 链遗留指针）；OPT-3 全部运行产物 + 三份评审报告未提交。
- 主线定性（DA §2）：评审者顺序指令 = **OPT-3 → OPT-4（GEMV microbench）→ artifact 打包 → ACL 差距再闭合**；本计划只收口 OPT-3（零 GPU、纯落账链，属 DA §1 已授权收口），OPT-4 为下一闭环另行启动。

---

## 1. P0 顺序清单（文件级；每项一句必含点）

| 序 | 目标文件（动作） | 一句必含点 |
|---|---|---|
| P0-1 | `EXPERIMENT_LOG.md`（新增 **E15** 条目，置于 E14 之后） | 8/8 `LAUNCH_BOUND_CONFIRMED_JOINT` + 全数值（D per-run 1.864-2.110/config 均值 1.875-2.090/余量 ≥1.243×/直测区间 47.39-53.64% 与 45.0-52.2% 并列）+ 四项披露原文（E7 OUT-LOW、K 未获确认、两窗 230.4min、census 冻结缺口）+ 冻结 21/21 + 措辞红线 |
| P0-2 | `PAPER_DRAFT.md`（v0.3 → **v0.4**，五点） | ①T1 wall 行升级"联合裁定：无插桩直测 + E14 联合、直测区间 47.39-53.64% 与 45.0-52.2% 并列"；②摘要 launch 措辞加直接计时时态（保持 at least + CUPTI 注记）；③§3 补 OPT-3 第三测量段一句；④§6 补 K 稳定性披露 + E7 锚 OUT-LOW；⑤§7 不改（结论未变） |
| P0-3 | `DATA_CONTRACT_FIELDS.md`（追加 OPT-3 字段节） | `opt3_*` 字段登记（DA 补①，CA 方案 §4 落账步义务；含 smoke 字段陷阱注记） |
| P0-4 | `RESEARCH_STATUS.md`（增量随账，**不动 E13/E14 既有文本**） | 追加 §14"launch 下界获无插桩直测佐证"节 + §7 任务表加 OPT-3 行（DONE，`OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`）+ 头部时间戳 |
| P0-5 | `SEAL_48H_LEDGER.md`（纯追加 **§9**，镜像 §6-§8 体例） | OPT-3 轮台账行：授权（评审者指令 + PS §51）/执行（9/9 直捕 exit=0、冻结 21/21）/结论（8/8 联合裁定 + 证据形态升级非数值升级）/四项披露/审计链/下一主线 OPT-4 |
| P0-6 | `checkpoints/seal_48h_checkpoint.json`（台账同步） | round 12→**13**、`current_phase=OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`、`next_task=OPT4_LOOP_LAUNCH`、新增 `opt3_launch_gap` 摘要键；**permanent_boundary 块零改动** |
| P0-7 | gh Issue 同步（只更新既有 Issue，不新建/不关闭） | **#5 评论**：OPT-3 直测升级（8/8、D 1.864-2.110、直测区间与 E14 下界并列、"联合裁定非双独立验证"注）；**Epic #6 备注**：OPT-4 登记为下一闭环（须新五角色 + PS §52） |
| P0-8 | git 提交（固定基线，**单次**） | 一个 commit 收全 OPT-3 链（P0-1..P0-6 全部落账文本 + 三份评审报告 + 9 份 JSON + 20 份日志/清单 + RM 日志追加）；提交信息写明 `OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`；提交后 OPT-3 正式 **CLOSED**（DA §1） |

**顺序理由（依赖图）**：P0-1 先行——EXPERIMENT_LOG 是全仓声明的事实源与 DA §3 清单第一落点，后续每份文本的证据指针都指向 E15 → P0-2 论文五点引用 E15 数值（措辞红线以 E15 落账为准绳）→ P0-3/P0-4 随账文档（合同字段 + 权威状态文件）引用已落盘的 E15 → P0-5 ledger §9 记录"收口文本已落"状态 → P0-6 checkpoint 前推 round/phase/next_task 并固化 `opt3_launch_gap` 摘要（**必须后置于 P0-1..P0-5**，台账记录的是落账完成态，E14 P0-5 先例）→ P0-7 Issue 同步在提交前完成，使提交信息可引用最终状态（E14 P0-7 先例）→ P0-8 单次提交固定基线、避免半更新状态被重启误判；OPT-4 新闭环在提交后另行启动，**不在本提交内**。

---

## 2. 逐项展开（目标文件 × 必含内容点 × 顺序理由）

### 2.1 P0-1 `EXPERIMENT_LOG.md` E15 条目

- **表结构**：沿用 E12-E14 条目式（授权/设计/执行/裁定/披露/审计/边界行）。
- **授权行**：评审者（所有者指定闭环监督方）2026-11-30 顺序指令「OPT-3 → OPT-4 → artifact 打包 → ACL 差距再闭合」逐字引用为唯一授权源（"严禁等我审批"仅节奏语境、不列为授权源）+ CA PLAN PASS + CA DIFF PASS + EA SIGN_OFF + **PS §51 `OPT3_AUTHORIZED`**（基线 `7e690a1` 提交在先生效）+ 五角色链指针。
- **设计行（协议）**：**联合三分支判别量 `D = A_step(K=16) / G_ub(config-matched)`**；G_ub = E14 census 四常数（73,983/75,903/84,891/76,706µs，对 `e14_kernel_census.json` 原值取整）；**裁定基准唯一 = K=16 档**（与 E7 异步 16 步块、E14 per-step 口径同构），K=4/8 仅描述性；**E7 锚 A-regime 同构**（异步 16 步块 + 末次单 sync，`check_model_decode.py:66-85`），±5% 容差区间外向取整钉死；预注册三分支（D≥1.5 → `LAUNCH_BOUND_CONFIRMED_JOINT`（1.5 归强标签）；[0.8,1.5) → `MIXED_CONFIRMED_JOINT`；D<0.8 → 触发调查不得硬解释）；determinism 末态哈希跨 run 硬门；22 项逻辑测试；无插桩（无 profiler、无 record_function，perf_counter 交替 S/A 块 ×3，K∈{4,8,16}）；rel_logits N/A+理由（无 paired 对比，护栏 = finite + state_count + 末态哈希）。
- **执行行**：**9/9 直捕 exit=0**（smoke_opt3 按 `smoke:true` 正确排除聚合 + 8 次矩阵：L128 fused/two_pass r1/r2 → L512 two_pass/fused r1/r2）；RM 日志 append-only（Gate A 原始行保留）；单次最长 119s ≪ 10min；**冻结 21/21 = 0 mismatch**（`frozen_before_opt3_full21.txt` 矩阵首跑前 21:14:38 落盘，EA 独立重算）；fp_fusion=0 硬断言；产物 9 份 `opt3_*.json` 新文件不覆盖。
- **裁定行**：**8/8 `LAUNCH_BOUND_CONFIRMED_JOINT`**——per-run D **1.864-2.110**（精确 1.8643-2.1099）、config 均值 **1.875-2.090**（1.8746-2.0902）、对 1.5 阈值余量 **1.243-1.393×**（最弱 run 仍高 24.3%）；无插桩 A16 全 8 run 超出 E14 CUPTI 膨胀上界 1.86× 以上 ⇒ 即便 GPU 全程跑在膨胀上界也无法绑定供给。**determinism 4/4**（r1/r2 全部 18 块末 state 哈希 + token_hash 逐位相等，8 run 共享同一 token_hash）。**直测非 GPU 份额 per-run 47.39-53.64%（config 均值 47.84-53.35%）与 E14 注册下界 45.0-52.2% 并列引用、不替代**——两口径共享同一 G_ub 常数（E14 census），不是 GPU 侧两个独立估计；**证据形态升级（推断 → 直接计时）、数值不升级**；论文措辞上限 = **"无插桩直接计时 + E14 联合裁定"**，**禁写"无失真直接证明"、禁写"双独立验证"**。
- **E7 偏离行（如实，DA 补②随记）**：fused L128 两 rep 落锚区间下方 **OUT-LOW −5.70%/−5.54% vs p50**（低于带下沿 0.74%/0.59%；合 1.26σ/1.23σ——E7 自身 5 样本 sd=6,955.6µs 即均值 4.5%；低于 E7 自身观测 min 仅 2.4%/2.2%）；归因 = 跨日/跨 commit（E7 `362ed12` → OPT-3 `7e690a1`）/热机态锚漂移 + E7 自身离散，方向为 A 合法略快、两 rep 一致偏低、**无择优重跑痕迹**；**带下沿 D=1.973 ≥1.5 不可能翻转分支**（E7 p50 处 D=2.077）；处置 = 签署 §1 预钉死"超差如实标注、不中止、不得重跑凑数"，**无越权**。warmup 首块留证一句随记（L128_fused_r1 首块含 178-257kµs 瞬态尖峰，其余 run 160-181k 平稳，无异常量级）。
- **K 稳定性行（如实，措辞钉死）**：**"队列饱和不影响稳态吞吐"在本矩阵未获确认**——K 敏感性极差判据（<5%）**4/8 未达成**（k_spread 4.30/12.45/11.18/7.56/2.49/5.42/4.16/2.37%，超线者 L128_fused_r2、L128_two_pass_r1/r2、L512_two_pass_r2；驱动 = n=3 块均值 wall 噪声 + 计划已注 K=4 块首 ~9% 瞬态，单纯瞬态说不完备）；**K=4/8 仅描述性，裁定基准 K=16 不受影响；机制上队列饱和只会压低 D，不会抬到 ~2**。禁写"已确认不受影响"、禁反写成裁定缺陷。
- **EA 两披露行（如实）**：①**两窗执行**——L128 四跑 21:14-21:19（+08，5.0min）、L512 四跑次日 01:09-01:15（5.8min）、**窗间 230.4min、原因未在 RM 日志留痕如实登记**（"总窗>40min"中止条款系连续执行窗语义、未被触发；逐跑/逐窗均远小于 10min/40min 界；唯一跨窗检验 E7 锚漂移 ≤5.7% ≪ D 余量 24.3%；判低风险不入裁定）；②**census 未入冻结清单**（已知缺口）——兜底三重（脚本内嵌 G_ub 常数 + 签署逐值核验 + EA 原值重读）已核可接受，登记为已知缺口 + **OPT-4 轮纳入冻结清单的建议**（勿写为追溯违规）。
- **审计行**：CA `ca_opt3_plan/diff.md`（PASS×2，22 tests）→ EA `ea_opt3_signoff.md`（SIGN_OFF 六钉死）→ PS §51（`OPT3_AUTHORIZED`）→ EA `ea_opt3_smoke.md`（`SMOKE_PASS_ALLOW_MATRIX`）→ RM（9/9 直捕、append-only、冻结 21/21）→ EA `ea_opt3_results.md`（`OPT3_VERDICT_STAND`）→ DA `da_opt3_verdict.md`（CONTINUE）→ Plan 本报告。
- **边界行**：无 speedup/门槛宣称；A/step ≠ TPOT（**E7 仍是唯一 TPOT 锚**）；n=1/config/rep 非独立、无 bootstrap/CI；单模型（ckpt 前缀同一 295ecd66…）/单 GPU 局限保持；算子 1.809× 与模型 1.03× 并列、FAIL/NO-GO、Stage7/8、E2/E8 冻结、质量非劣未证、LAMBADA/RULER 未评测全部不变；E7/E13/E14 产物零触碰。
- **状态行**：OPT-3 **CLOSED** = `OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`（按 DA §1：全链落账提交后正式生效）。

### 2.2 P0-2 `PAPER_DRAFT.md` v0.4 五点

- **头部**：v0.3 → **v0.4（2026-12-01）**；status 行改"no new numbers beyond E13/E14/OPT-3 adjudicated values"；红线清单保持 (1)-(8) 并把措辞上限补为"无插桩直接计时 + E14 联合裁定（禁'无失真直接证明'/'双独立验证'）"。
- **① T1 wall 行升级**：`host launch/dispatch share of TPOT` 一格由"≥ 45.0-52.2% (lower bound)"升级为**"联合裁定：无插桩直测 + E14 联合——≥45.0-52.2%（E14 census 下界）与直测区间 47.39-53.64%（OPT-3 per-run）并列；8/8 runs D = A16/G_ub = 1.864-2.110 (per-run)"**；busy 11.8-13.1% 与 ~1,347-1,371 kernels/step 保留。
- **② 摘要 launch 措辞**：在"host launch/dispatch accounts for at least 45.0-52.2% of decode wall time"后加直接计时时态一句（如"an uninstrumented direct-timing probe, jointly adjudicated against the census upper bound, brackets the host-supply share at 47.39-53.64% per run (8/8, D 1.86-2.11x)"）；**保持 "at least" 语义与 CUPTI 膨胀注记**，不加"双独立验证"。
- **③ §3 协议补 OPT-3 一句**（第三测量段）：无插桩 perf_counter 交替 S/A 块 ×3（K∈{4,8,16}）、联合判别量 D=A16/G_ub（G_ub = census kernel-sum 上界四常数）、**K=16 唯一裁定基准**、预注册三分支端点（1.5/0.8）、cross-run 末态哈希 determinism 硬门、n 非独立无 CI。
- **④ §6 局限补两条**：K 稳定性披露——措辞**逐字钉死**为"队列饱和不影响稳态吞吐在本矩阵未获确认（4/8 超 5% 极差判据；K=4/8 仅描述性，裁定基准 K=16 不受影响；机制上饱和只会压低 D，不会抬到 ~2）"，禁写"已确认不受影响"、禁反写成裁定缺陷；E7 锚 OUT-LOW——直测 A16 在 fused L128 两 rep 低于 E7 锚带下沿 5.70%/5.54%（锚带内漂移 1.26σ/1.23σ，跨日/跨 commit/热机态归因；带下沿 D=1.973 ≥1.5 不可能翻转分支）。
- **⑤ §7 不改**：结论句为 E14 下界口径、仍然成立——OPT-3 只以直测佐证方向、不改任何数值或结论；本轮零触碰 §7。
- **红线**：禁丢 "≥/at least/lower bound" 语义；禁把 47.39-53.64% 写成对 45.0-52.2% 的"替换/修正"；摘要/正文全部保持 CUPTI 上界语义注记。

### 2.3 P0-3 `DATA_CONTRACT_FIELDS.md` opt3 字段登记（DA 补①）

- 文末追加"## 8. OPT-3 launch-gap 探针字段（2026-12-01 追加）"：顶层标识沿用 §1（`run_id`/`created_utc`/`baseline_commit`/`git_dirty`/`checkpoint_sha256`/`token_hash`/`fp_fusion`=0）+ OPT-3 专有字段——`k_list`、`a_step_k16_us`、`d_ratio_k16`、`verdict_joint`（三分支端点归属：1.5 归强标签/0.8 归 MIXED）、`k_spread_pct`、`k_saturation_stable_lt5pct`、`as_ratio_descriptive_k16`（仅描述）、`determinism_check`、`g_ub_source`、`correctness_rel_logits`（N/A+理由）、块末 state 哈希（仅记录不作等值中止）；**smoke 陷阱注记**：`smoke:true` run 的 `a_step_k16_us` 承载 K=4 fallback 值、不入任何聚合（CA diff 留档口径）。
- 性质：文档层登记（CA 方案 §4 非阻塞遗留的落账步义务），不违反 OPT-3 已审的 2 文件代码白名单；只追加不覆写 §1-§7。

### 2.4 P0-4 `RESEARCH_STATUS.md` 增量随账

- **总原则：不动 E13/E14 既有文本**（§6/§12 保持原样），只追加/更新。
- **追加 §14（镜像 §12 体例）"launch 下界获无插桩直测佐证（2026-12-01，OPT-3，追加节）"**：一句裁定（8/8 `LAUNCH_BOUND_CONFIRMED_JOINT`、D 1.864-2.110 per-run、直测区间 47.39-53.64% 与 E14 下界 45.0-52.2% 并列、证据形态升级非数值升级）+ 指针（`EXPERIMENT_LOG.md` E15、`reviews/ea_opt3_results.md`、`reviews/da_opt3_verdict.md`）+ 红线注（联合裁定非双独立验证、无 CI、E7 仍是唯一 TPOT 锚）。
- **§7 任务表**：加一行"OPT-3 launch-gap 直测 | **DONE（2026-12-01）：`OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`**（8/8 联合裁定，D 余量 ≥1.243×，直测区间与 E14 下界并列）"；管理同步行追加本轮新增文件清单（`OPT3_LAUNCH_GAP_PLAN.md` 已在基线内、E15、`reviews/{ca_opt3_plan,ca_opt3_diff,ea_opt3_signoff,ea_opt3_smoke,ea_opt3_results,da_opt3_verdict,plan_opt3_closure}.md`、9 份 `opt3_*.json`）；下一步指针 = OPT-4 新闭环。
- 头部时间戳更新。

### 2.5 P0-5 `SEAL_48H_LEDGER.md` §9（纯追加）

- 文末追加"## 9. OPT-3 无插桩 launch-gap 直测轮（2026-12-01，追加）"，镜像 §6-§8 表式：**授权**（评审者顺序指令 + PS §51 `OPT3_AUTHORIZED`，基线提交在先生效）/ **执行**（GPU 分钟级 9 次：smoke + 8 矩阵，.NET 直捕 9/9 exit=0、单次最长 119s、冻结 21/21=0 mismatch、RM 日志 append-only、`opt3_*` 新文件不覆盖）/ **结论**（8/8 `LAUNCH_BOUND_CONFIRMED_JOINT`：per-run D 1.864-2.110、config 均值 1.875-2.090、余量 1.243-1.393×；直测区间 47.39-53.64% 与 E14 下界 45.0-52.2% 并列；**证据形态升级非数值升级**；determinism 4/4）/ **披露**（E7 OUT-LOW 两 rep −5.70%/−5.54% 带内漂移；K 稳定判据 4/8 未达"未获确认"；两窗执行窗间 230.4min 原因未留痕；census 未入冻结清单→OPT-4 建议纳入）/ **审计**（CA×2 + EA 签署/smoke/结果 + PS §51 + RM + DA + Plan 指针）/ **状态**（OPT-3 CLOSED；下一主线 = OPT-4 GEMV/GEMM microbench 新五角色闭环 + PS §52）。

### 2.6 P0-6 `checkpoints/seal_48h_checkpoint.json`

- `current_round` 12→**13**；`current_phase` → **`OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`**；`next_task` → **`OPT4_LOOP_LAUNCH`**；`updated_utc` 刷新（2026-12-01）。
- **新增 `opt3_launch_gap` 摘要键**（镜像 `e14_bottleneck_census` 体例）：`status: "DONE_8_OF_8_LAUNCH_BOUND_CONFIRMED_JOINT"`、`d_per_run: "1.864-2.110 (exact 1.8643-2.1099)"`、`d_config_mean: "1.875-2.090"`、`margin_vs_1p5: "1.243-1.393x"`、`direct_timing_non_gpu_share: "47.39-53.64% per-run, cited alongside E14 lower bound 45.0-52.2% (shared G_ub, not two independent estimates)"`、`determinism: "4/4 (all 18 block-end hashes bit-identical)"`、`disclosures: "E7 anchor OUT-LOW -5.70%/-5.54% (1.26σ/1.23σ in-band drift, cannot flip branch); K-stability not established (4/8 >5% spread); two execution windows 230.4min apart (reason unlogged, continuous-window semantics not triggered); e14_kernel_census.json not in frozen list (triple fallback verified, include in OPT-4)"`。
- `failed_attempts` **零新增**（9/9 全 exit=0，无失败尝试）；两窗执行事实以披露随记入 `opt3_launch_gap.disclosures`（DA §1 口径）。
- `task_status` 增键 `"opt3_launch_gap": "DONE_LAUNCH_BOUND_CONFIRMED_JOINT_8_OF_8"`；建议同轮补 `run_ids_used`/`completed_runs` 的 opt3 批次行（镜像 formal 批次格式、纯追加、9 条 exit=0 记录）——台账完整性建议项、非 DA §3 硬性清单。
- **`permanent_boundary` 块零改动**（逐字节保持）；`user_authorization`、`prerequisites`、`abort_conditions` 不动。

### 2.7 P0-7 gh Issue 同步（只更新既有 Issue）

- **Issue #5（T7 研究收口）评论**：OPT-3 直测升级——launch/dispatch 下界（E14 ≥45.0-52.2%）获无插桩直接计时 + E14 联合裁定佐证（8/8 `LAUNCH_BOUND_CONFIRMED_JOINT`、D per-run 1.864-2.110、直测区间 47.39-53.64% 与 45.0-52.2% 并列）；状态串 `OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`；措辞注记一句（联合裁定、非双独立验证；E7 仍是唯一 TPOT 锚；determinism 4/4、冻结 21/21）。**不关闭 #5**（T7 材料升级另行）。
- **Epic #6 执行树备注**：OPT-4（GEMV/GEMM 权重流 microbench）登记为下一五角色闭环（须新计划 + CA×2 + EA 签署 + **PS §52** + smoke + 矩阵 + EA/DA/Plan）；EA 披露②的"census 纳入冻结清单"随 OPT-4 落实。
- 禁新建任何 Issue；禁更新 #3/#7/#8/#9 状态（本轮不涉及其裁定）。

### 2.8 P0-8 提交（固定基线，单次）

- **单次 commit** 收全 OPT-3 链：`EXPERIMENT_LOG.md`（E15）、`PAPER_DRAFT.md`（v0.4）、`DATA_CONTRACT_FIELDS.md`、`RESEARCH_STATUS.md`、`SEAL_48H_LEDGER.md`（§9）、`checkpoints/seal_48h_checkpoint.json`、`reviews/{ea_opt3_smoke,ea_opt3_results,da_opt3_verdict,plan_opt3_closure}.md`、9 份 `results/end_to_end/opt3_*.json`、18 份 `logs/48h/opt3_*.log` + `frozen_before_opt3.txt`/`frozen_before_opt3_full21.txt`、`results/end_to_end/phase1_profile_rm.log`（append-only 追加）。提交信息示例：`OPT-3 launch-gap direct timing closed: OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT — 8/8 joint verdict (D 1.864-2.110 per-run, margin >=1.243x), direct-timing interval 47.39-53.64% cited alongside E14 lower bound 45.0-52.2%, determinism 4/4, frozen 21/21`。
- **提交前自查**：git status 与本计划 §0 实核清单一致（无白名单外漂移、无源码/冻结产物改动、E7/E13/E14 产物零覆盖）；冻结 21/21 无 mismatch；P0-1..P0-6 文本落齐后方可提交。
- **提交后**：OPT-3 正式 **CLOSED**（DA §1）；下一动作 = OPT-4 新闭环启动（§3），不在本提交内。

---

## 3. OPT-4 计划骨架预告（供 `OPT4_GEMV_MICROBENCH_PLAN.md` 下一闭环起草；非授权运行）

- **授权源（沿用 CA 必修①先例）**：评审者顺序指令「OPT-3 → OPT-4（GEMV microbench）→ artifact 打包 → ACL 差距再闭合」逐字引用为唯一授权源；"严禁等我审批"仅节奏语境；**PS §52 授权签**位置镜像 §51（EA 执行前签署之后、smoke 之前，基线提交在先生效，越界自动失效条款同款）。
- **研究问题与核心价值**：GPU 级堵塞点（GEMV/GEMM 权重流家族 75.0-77.6% exec，MLP 42.5-45.2% 最大）的**绝对真实执行时间与可达带宽利用率**。E14/G_ub 为 **CUPTI 膨胀上界**（73,983µs 等四常数），census 份额只能给上界语义；766.1MB/token 权重流 @ 厂商 192GB/s = 3.99ms 地板 vs TPOT 153.7-158.3ms（38.5-39.8× gap）、真实带宽占用未知 ⇒ **只有隔离、无插桩的 microbench 能给出 GPU 侧真实时间——此即 OPT-4 核心价值**（与 OPT-3 把 wall 级下界升级为直测同一逻辑，对象换成 GPU 级）。
- **必含要素（七项）**：
  1. **逐层 family 清单**：qkv / o_proj / MLP fc1 / fc2 / gate（+ lm_head gemv2T，E14 unattributed 主体疑点）——每 family 按实际形状登记（MLP 2816 维两 GEMV 等）与**字节数**（BF16 权重流）。
  2. **逐 family 无插桩 sync-timing 协议**：warmup / reps / CUDA event 计时规程预注册（禁 CUPTI）。
  3. **可达带宽 vs 192GB/s 规格上限**：加 memcpy/triad 参考实测作分母（防"厂商理论峰值"单一分母，H6 注记先例）；有效带宽 = 766.1MB ÷ 隔离实测 t。
  4. **占 A16/step 的份额推断**：隔离绝对时间 → 与 E14 in-situ 上界份额**联合表述**（隔离绝对值 + in-situ 上界），回答权重流在 OPT-3 已直测的 A16 中占多少。
  5. **三分支预注册（先落文后运行）**：bandwidth utilization **≥60% → "memory-bound confirmed"**；**<60% → "sub-roofline，launch/occupancy 问题"**（端点归属写死）。
  6. **五角色闭环 + PS §52**：新计划 → `reviews/ca_opt4_plan.md`（A/B/C）→ 实现 + 纯逻辑测试 → `reviews/ca_opt4_diff.md`（C/D）→ `reviews/ea_opt4_signoff.md` → **PS §52** → smoke → `reviews/ea_opt4_smoke.md` → 矩阵（RM pid/exit 直捕 + 冻结 hash 全量轮）→ `reviews/ea_opt4_results.md` → DA → Plan。
  7. **白名单（预计 2 文件级）**：新 microbench 脚本 + 测试追加；协议要素沿用——exit 直捕、fp_fusion=0 硬断言、`opt4_*` 新文件拒覆盖、n 非独立无 CI、不宣称 speedup/不触碰 1.2× 门槛；**冻结清单建议纳入 `e14_kernel_census.json`**（EA 披露②闭环）。
- **措辞红线**：隔离 ≠ in-situ（E13 已证 in-situ 慢 2-3×），禁把 microbench 写成 in-situ 真值或"第二独立估计"；附带价值 = 复核 E13 mlp 反差成因归属；本节为预告，**不构成任何授权**，OPT-4 GPU 运行须待 PS §52。

---

## 4. 禁止项复述（所有落账文本强制；违反即构成偏离）

1. **禁任何 GPU 运行**——OPT-4/T4/T5/T6/CUDA Graph/质量评测均未解禁，须新五角色闭环 + **PS §52** 签；本收口链全程零 GPU。
2. **禁写"无失真直接证明"、"双独立验证"**——上限 = "无插桩直接计时 + E14 联合裁定"；两口径共享同一 G_ub 常数。
3. **禁数值升级错误表述**——证据形态升级（推断 → 直接计时），**数值本身不变**：E14 注册下界 45.0-52.2% **不被替换**、只被直测区间 47.39-53.64% 并列佐证；禁丢 "≥/下界/at least" 语义、禁丢 CUPTI 膨胀注记。
4. **禁掩盖四项披露**——K 稳定性"未获确认"（4/8 超 5%）、E7 锚 OUT-LOW 两 rep（−5.70%/−5.54%）、两窗执行（窗间 230.4min 原因未留痕）、census 未入冻结清单，任何一项缺失即清单不完整。
5. **禁触碰永久边界、Gate A 原始行、E7/E13/E14 产物、冻结产物**——21/21 SHA256 纪律沿用；RM 日志 append-only（Gate A 原始行字节级保留）。
6. **禁改 ±5% 容差、K=16 裁定基准、三分支端点（1.5/0.8）等已钉死语义**——任何此类改动须回 EA 复签（未发生、不得发生）。
7. **禁借"严禁等我审批"作授权源**——OPT-4 授权源 = 评审者顺序指令逐字引用；禁 DA 之外代行裁定、代签 PS。
8. **禁把 OPT-4 microbench 预告当 in-situ 真值写入任何落账文本**；禁 TPOT 重定义（E7 仍是唯一 TPOT 锚）、speedup、门槛翻转宣称；禁弱化单模型/单 GPU 局限。

---

## 5. 一句话依赖图

五角色链 + PS §51 齐备（✓）→ **P0-1 E15**（全数值 + 四项披露 + DA 补②随记）→ **P0-2 PAPER_DRAFT v0.4**（五点）→ **P0-3 DATA_CONTRACT**（opt3_* 字段，DA 补①）→ **P0-4 RESEARCH_STATUS**（§14 + §7 行）→ **P0-5 ledger §9** → **P0-6 checkpoint**（round 13、`OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`、`OPT4_LOOP_LAUNCH`、permanent_boundary 零改动）→ **P0-7 Issue #5 评论 + Epic #6 备注** → **P0-8 单次提交固定基线** → OPT-3 正式 **CLOSED** → 下一闭环 = **OPT-4**（新计划 `OPT4_GEMV_MICROBENCH_PLAN.md` + 五角色 + PS §52，提交后另行启动）。

## 6. 边界声明

本报告为计划文档：不改变任何授权状态与永久边界；不执行任何落账写入（P0-1..P0-8 全部由主进程依本计划执行，EA 落账时按 §2.1 钉死措辞复核）；全程零 GPU、零源码改动、不触碰冻结产物与 Gate A/E7/E13/E14 原始数据；OPT-4 骨架仅为下一闭环预告、不构成授权。

报告路径：`reviews/plan_opt3_closure.md`（本文件，本次 Plan 唯一写入）。
