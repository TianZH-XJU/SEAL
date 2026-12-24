# EA smoke 复审（矩阵前硬门）— OPT-3 `smoke_opt3`

- 复审对象：`triadic-gdn-inference/results/end_to_end/opt3_smoke_opt3.json` + `logs/48h/opt3_smoke.out.log`/`.err.log` + RM append-only 日志（`phase1_profile_rm.log`）+ `logs/48h/frozen_before_opt3.txt`；对照合同 = `OPT3_LAUNCH_GAP_PLAN.md` v2 §3/§4 + `reviews/ea_opt3_signoff.md` 六项钉死 + PS `reviews/plan_supervisor_init.md` §51（`OPT3_AUTHORIZED`）。
- 复审方式：只读取证（read/grep/git log/status/diff、SHA256 全量重算为 CPU 纯只读）；未运行 GPU、未改任何源码/数据/其他报告；本文件为唯一写入。日期：2026-11-30。
- 基线实核：HEAD = `7e690a1`（"OPT-3 authorization chain: plan v2 CA PASS, probe + 22 tests, EA signoff, PS 51"）= smoke JSON `baseline_commit` 逐位一致；工作树 delta 恰为 5 项运行工件（RM log 仅 +2 行 append、`frozen_before_opt3.txt`、smoke out/err log、`opt3_smoke_opt3.json`），**无源码漂移、无冻结产物触碰、无白名单外改动**。

## 1. smoke 门槛逐项（6/6 全过）

| 门槛 | 证据（EA 直读） | 判定 |
|---|---|---|
| exit=0 直捕 | `phase1_profile_rm.log`：`START fused L128 run=smoke_opt3 pid=29052 21:00:06+08:00` / `END … exit=0 21:01:06+08:00`；git diff 实核仅追加 2 行、Gate A/formal 原始行字节级保留；单次 ~60s ≪ 10min 窗 | **PASS** |
| finite=true | JSON `final_logits_finite: true` | **PASS** |
| state_count=24 | JSON `state_count: 24`（Gate A/正式 T3 全 24 先例同构） | **PASS** |
| 无 OOM/Traceback | `opt3_smoke.err.log` 0 字节；`out.log` 仅参数量 + 摘要 JSON，无异常文本 | **PASS** |
| JSON 可解析 | 全文实读成功，schema 字段齐备（baseline_commit、checkpoint_sha256_prefix、fp_fusion、token_hash、k_list、S/A×3 交替块、末态哈希、correctness_rel_logits=N/A+理由） | **PASS** |
| 防覆盖生效 | 脚本 `:220-221` `refusing to overwrite` + `:201` `--run-id required=True` 实读；`results/end_to_end` 84→85 恰 +1 新文件、现存 `opt3_*` 仅 `opt3_smoke_opt3.json` 一项（PS §51 已预核零冲突） | **PASS** |

附加一致项：`created_utc` 21:01:01+08:00 先于 END 行 21:01:06（次序合法）；`fp_fusion:"0"`、`smoke:true`、`mode/length=fused/128`、6 块 S,A,S,A,S,A 全 k=4，与合同逐项吻合。

## 2. K=4 fallback 指示性标注 + E7 锚一致性

- **D=2.0668 仅指示性，判定成立**：裁定基准唯一 = K=16 档（计划 L11、PS §51.1.1、EA 签署 §3 三处钉死）；smoke JSON 自披露 `k_list:[4]` + `smoke:true`；脚本 `adjudication_a_step_us` 仅在 16 缺席时回退最大可用 K（`:60-64` 注释自证）。`verdict_joint=LAUNCH_BOUND_CONFIRMED_JOINT` 与 `k_spread_pct=0.0`（单档自洽）均无裁定意义，聚合侧按 `smoke:true` 过滤即安全；字段名 `a_step_k16_us`/`d_ratio_k16` 在 smoke 下承载 K=4 值为签署时已留档的标签陷阱（签署非阻塞 #1），本复审再次钉死到结果审计。
- **内部算术复核（EA 重算）**：a_step 均值 = mean(152,449.98 / 159,907.67 / 146,364.58) = **152,907.408µs** ✓；D = 152,907.408/73,983 = **2.066791** ✓；`g_ub_us=73,983` 对 `e14_kernel_census.json` 原值 73,982.62575 取整 ✓（其余三 config 常数 75,903/84,891/76,706 亦经 census 原值重读一致）；s_step 均值 183,534.95（12 步重算）✓。
- **E7 锚**：E7 fused L128 `per_token_us` p50 = **153,691.26892µs**（`e7_recomputed_stats.json:62` 实读）；偏差 = 152,907.41/153,691.27 − 1 = **−0.51%**，落 ±5% 钉死区间 **[146,006, 161,376]** 内 ✓。smoke 的锚核验本身叠加 K=4 指示性，双重描述性，无任何裁定效力——处理正确。

## 3. 授权链 + 矩阵放行性

- **链完整**：评审者 2026-11-30 指令（计划 L3 逐字引用）→ CA `ca_opt3_plan.md` A/B/C **PLAN PASS** → `ca_opt3_diff.md` C/D **DIFF PASS**（F1-F3 闭环、22 tests）→ EA `ea_opt3_signoff.md` **SIGN_OFF** → **PS §51 `OPT3_AUTHORIZED`**（`plan_supervisor_init.md:1196-1211` 实读）→ **基线 `7e690a1` 提交在先**，smoke 于基线提交后运行（JSON 内嵌同一 commit 前缀佐证）；§51.2 生效条款（基线固定后 YES 生效）满足 ✓。「严禁等我审批」未列为授权源 ✓。
- **矩阵可放行**：8 次 = L128 fused/two_pass r1/r2 → L512 two_pass/fused r1/r2（计划 §3 顺序，同正式 T3 mode_order）✓；每 config determinism_check = `--compare-final-hash <r1> <r2>` 4 对全 pass 硬门（子命令 `:204-208` 在档；插入序稳定哈希 + 正式 T3 24 模块逐位相等先例在档；fail → 中止矩阵交 DA）✓。放行条件见 §4.1。

## 4. 复审发现

### 4.1 必改一项（矩阵窗口内落实；不阻本次 smoke 通过，不须回 CA）

**RM 冻结范围短缺 8/21**：合同三处（计划 §3 L37、PS §51.1.1、EA 签署 §4）均钉死 **21/21** 冻结 hash 前后比对；实际 `frozen_before_opt3.txt` 仅 **8 条**，且恰为 `frozen_before_formal.txt` 21 条清单的**前 8 项**（model.safetensors、decode_check_L128/L512、e7_recomputed_stats、fused/two_pass/two_pass_rerun/fused_bv16_w8_profile）——即探针实际读取的全部冻结数据；被排除 13 项（T3_APPROVAL_PACKET、FORMAL_T3_RUN_PLAN、11 项 gateA_* 工件）均在 OPT-3 写入面之外，且属 Gate A/T3 轮工件而非本探针依赖。
**EA 独立补证（2026-11-30，SHA256 全量重算，纯 CPU 只读）**：8/8 与冻结快照逐位一致；其余 13 项亦逐位复算——**全 21/21 = 0 mismatch**。故完整性无实际损失，RM 陈述「8 项 0 mismatch」属实但范围不及合同口径。
**处置（矩阵前落实）**：① RM 按钉死口径把 21 项全量纳入矩阵窗口比对（矩阵前 + 8 次矩阵后各独立一轮，任一 mismatch → 中止）；② 8/21 短缺在 RM 日志/台账如实登记为执行偏离，本复审即该偏离的 EA 复签（判低风险：核心 8 项已覆盖探针全部冻结依赖，剩余 13 项经独立重算未变）；③ 本偏离不触发 §51.2 自动失效——未触碰冻结产物（21/21 实核 0 mismatch）、未改 ±5% 容差/K=16 基准/任何中止语义。

### 4.2 K=4 瞬态偏置不污染矩阵（结论：无需矩阵前修正）

矩阵 8 次均为独立 fresh 进程（.NET Process 直捕逐跑重启；同 seed/token/prefill 重载；warmup 4 步；S/A 交替吸收 run 内漂移）——smoke 的 K=4 块首 ~9% 瞬态偏置只落在其自身指示性 `a_step`，无任何跨进程持久状态可携带；矩阵裁定档 K=16 钉死，敏感性 K=4/8 仅描述性字段。污染路径不存在。

### 4.3 非阻塞（留结果审计核对）

1. `e14_kernel_census.json`（G_ub 源）不在两份冻结清单任一；现有兜底 = 脚本内嵌常数 + 签署时逐值核验 + 本复审原值重读三重；建议矩阵窗口冻结比对顺带纳入。
2. `a_step_k16_us`/`d_ratio_k16` 字段名陷阱延续钉死：聚合必须按 `smoke:true` 过滤，不得引用 smoke 值出结论。
3. smoke 单跑无 r1/r2 对，`determinism_check` 矩阵阶段首次适用；smoke 现值留证 = `final_state_sha256` 记录（未做跨 run 比对，符合合同）。
4. 首步 warmup wall vs 后续（签署非阻塞 #4 延续）：smoke S 块首步 177,389µs vs 后续 ~165,728-167,706µs，无异常量级，留证充分。

## 结论：**SMOKE_PASS_ALLOW_MATRIX**

六项门槛全过、授权链完整且基线提交在先、K=4 指示性标注如实、E7 锚 −0.51% 带内；附加**必改条件 §4.1**（矩阵窗口冻结比对须按钉死口径执行全 21 项并登记 8/21 偏离），矩阵 8 次 + 每 config determinism_check 硬门按 §51.1.3 放行。smoke 的 D=2.0668 / LAUNCH_BOUND_CONFIRMED_JOINT 均不具裁定效力，正式裁定俟矩阵 K=16 档。

报告路径：`reviews/ea_opt3_smoke.md`（本文件，本次复审唯一写入）。
