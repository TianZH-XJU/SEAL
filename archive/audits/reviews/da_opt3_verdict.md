# DA 主线裁定 — OPT-3 无插桩 launch-gap 直测闭环（四关后收口）

- 裁定对象：OPT-3 九次矩阵全链（smoke + 8 正式）；证据 = `reviews/ca_opt3_plan.md`（A/B/C **PLAN PASS**）、`reviews/ca_opt3_diff.md`（C/D **DIFF PASS**，F1-F3 + 22 tests）、`reviews/ea_opt3_signoff.md`（**SIGN_OFF** 六钉死）、`reviews/plan_supervisor_init.md` §51（**OPT3_AUTHORIZED**，基线 `7e690a1` 提交在先）、`reviews/ea_opt3_smoke.md`（**SMOKE_PASS_ALLOW_MATRIX**，§4.1 必改 full21 已按钉死口径落实）、RM（`phase1_profile_rm.log` 9/9 START/END pid+`exit=0` 直捕、append-only、冻结 21/21=0 mismatch）、`reviews/ea_opt3_results.md`（**OPT3_VERDICT_STAND**）。
- 裁定方式：只读取证（read/grep/git 实核：HEAD `7e690a1` = 9 份 JSON `baseline_commit` 逐位一致；工作树恰为 9 份 `opt3_*.json` + run 日志 + 两份冻结清单 + RM 日志追加，无源码/冻结产物漂移）；未运行 GPU、未改任何源码/数据/其他报告；唯一写入 = 本文件。日期：2026-12-01。
- DA 独立抽验（对 EA 结果审计逐项对表，全一致）：per-run D **1.8643-2.1099**（config 均值 1.8746-2.0902）、对 1.5 阈值余量 **1.243-1.393×**；G_ub 四常数（73,983/75,903/84,891/76,706µs）= `e14_kernel_census.json` 原值取整；determinism 4/4（18 块末哈希逐位相等）；OPT-3 口径非 GPU 份额 **per-run 47.39-53.64%**（config 均值 47.84-53.35%）；E14 注册下界 45.0-52.2% 原值保持。

## 结论：**CONTINUE** — OPT-3 裁定成立，授权 Plan 第五角色收口落账；全链落账提交后正式 **CLOSED `OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`**

---

## 1. OPT-3 CLOSED 裁定：成立

- **联合裁定 8/8 `LAUNCH_BOUND_CONFIRMED_JOINT` 可独立重算**：无插桩 A16 全 8 run 超出 E14 CUPTI 膨胀上界 1.86× 以上 ⇒ 即便 GPU 全程跑在膨胀上界也无法绑定供给；determinism 4/4、冻结 21/21、smoke 按 `smoke:true` 正确排除，全部硬门通过。
- **证据形态升级成立（数值不升级）**：论文 wall 级 "host launch/dispatch ≥45.0-52.2%（下界）" 由 **E14 census 推断（kernel-sum/TPOT 之补）** 升级为 **"无插桩直接计时 + E14 上界联合裁定"**——OPT-3 直测非 GPU 份额 47.39-53.64%（per-run）为并列引用的直测区间；两口径**共享同一 G_ub 常数**（E14 census），**不是 GPU 侧两个独立估计**。
- **措辞红线钉死（落账/论文硬约束）**：上限 = "无插桩直接计时 + E14 联合裁定"；**禁写**"无失真直接证明"、**禁写**"双独立验证"、禁丢 "≥/下界/at least" 语义、禁丢 CUPTI 膨胀注记。E14 的 45.0-52.2% 注册下界**不被替换**，只被直测佐证。
- 状态串入 checkpoint/台账：`OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`（含 failed_attempts 无、两窗执行披露随记）。

## 2. 下一主线优先级：OPT-4 新五角色闭环（评审者顺序第 2 位）

- 评审者指示顺序 **OPT-3 → OPT-4（GEMV microbench）→ artifact 打包 → ACL 差距再闭合**；OPT-3 收口（本裁定 → Plan → 落账 → 提交）后，**OPT-4 即下一项，镜像本 OPT-3 模式启动新五角色闭环**：新计划（预注册判别口径）→ CA 方案（A/B/C）→ 实现 + 纯逻辑测试 → CA diff（C/D）→ EA 执行前签署 → **PS §52 授权签**（位置镜像：EA 签后、smoke 前；基线提交在先生效）→ smoke → EA smoke 复审 → 矩阵（RM pid/exit 直捕 + 冻结 hash 全量轮）→ EA 结果审计 → DA → Plan。
- 授权源教训沿用（CA 必修① 先例）：评审者本次顺序指令逐字引用为唯一授权源；"严禁等我审批"仅节奏语境，不得列为授权源。
- **本裁定不解禁 T4/T5/T6/框架/E2E8/CUDA Graph/质量评测**；OPT-4 与 OPT-3 同为单独授权闭环，互不外溢（PS §51.2 同款自动失效条款）。

## 3. PAPER_DRAFT v0.4 落账清单：五点齐备 + DA 补两项 = 完整

任务列五点全部必要：①T1 wall 行加 OPT-3 直测证据（D=1.86-2.11 per-run、8/8 联合裁定、直测区间 47.39-53.64% 与 E14 下界 45.0-52.2% 并列、"无插桩直接计时 + E14 联合裁定"措辞）；②摘要 launch 措辞同升级（"at least"语义 + CUPTI 注记保持）；③§3 协议加 OPT-3 第三测量段（无插桩 perf_counter 交替 S/A 块、联合判别量 D=A16/G_ub、K=16 唯一裁定基准、预注册三分支、determinism 末态哈希硬门、n 非独立无 CI）；④局限加 K 稳定性披露——措辞钉死为 **"队列饱和不影响稳态吞吐在本矩阵未获确认（4/8 超 5% 极差判据；K=4/8 仅描述性，裁定基准 K=16 不受影响；机制上饱和只会压低 D，不会抬到 ~2）"**，禁写"已确认不受影响"、禁反写成裁定缺陷；⑤E15 落 `EXPERIMENT_LOG.md`（全数值 + 五项披露原文）。

- **EA 两项披露必须写入（裁定：须）**：①**两窗执行**入 E15——L128 四跑 21:14-21:19（+08）、L512 四跑次日 01:09-01:15、窗间 230.4min、**原因未留痕如实登记**（"总窗>40min"为连续执行窗语义、未被触发，一并注明）；②**census 未入冻结清单**——兜底三重（脚本内嵌常数 + 签署逐值核验 + EA 原值重读）已核可接受，登记为已知缺口 + **OPT-4 轮纳入冻结清单的建议**（勿写为追溯违规）。
- **DA 补充两项（缺则清单不完整）**：①`DATA_CONTRACT_FIELDS.md` 登记 `opt3_*` 字段（CA 方案 §4 非阻塞遗留，落账步义务）；②E7 锚 OUT-LOW 描述性披露入 E15（fused L128 −5.70%/−5.54% vs p50 = 1.26σ/1.23σ 锚带内漂移；带下沿 D=1.973 ≥1.5 不可能翻转分支；跨日/跨 commit/热机态归因），warmup 首块留证一句随记。
- 随账更新：`RESEARCH_STATUS.md`、`SEAL_48H_LEDGER.md`、`checkpoints/seal_48h_checkpoint.json`（round/phase/next_task + `opt3_launch_gap` 摘要键；**permanent_boundary 块零改动**）、gh Issue 同步（OPT-3 关闭 + OPT-4 登记，只更新既有 Issue）、**落账后单次提交固定基线**；精确值优先（"~48-54%" → 47.39-53.64%）。

## 4. 偏离裁定：无越权

- **E7 偏离处置合规**：签署 §1 预钉死"超差 → 如实标注、不中止、不得重跑凑数"；EA 按此判 −5.70%/−5.54% vs p50、不翻转分支、未改容差/基准/中止语义（任何此类改动须回 EA 复签——未发生）⇒ **无越权**；两 rep 一致偏低、无择优重跑痕迹。
- 两处执行偏离（两窗执行、smoke 轮 8/21 冻结短缺）均判低风险、已按钉死口径补救（full21 21/21 EA 独立重算）、不入裁定、须登记 E15——处置正确。
- **OPT-3 未重定义 TPOT**：A/step ≠ TPOT，E7 仍是唯一 TPOT 锚；无 speedup/门槛翻转宣称；单模型/单 GPU 局限保持；E2/E8/冻结产物/Gate A 原始行零触碰（21/21=0 mismatch 实核）。**永久边界全部保持**（1.809×/1.03× 并报、FAIL/NO-GO、n 非独立无 CI 等不变）。

## 5. OPT-4 计划要点预告（供下一闭环预注册，非授权运行）

- **研究问题**：GPU 级堵塞点（GEMV/GEMM 权重流家族 75.0-77.6% exec，MLP 42.5-45.2% 最大）的**绝对真实执行时间与带宽利用率**。E14/G_ub 为 **CUPTI 膨胀上界**（73,983µs 等四常数），census 份额只能给上界语义；766.1MB/token 权重流 @ 厂商 192GB/s = 3.99ms 地板 vs TPOT 153.7-158.3ms（38.5-39.8× gap），真实带宽占用未知 ⇒ **microbench（隔离、无插桩计时）才能给出 GPU 侧真实时间——此即 OPT-4 核心价值**（与 OPT-3 把 wall 级下界升级为直测同一逻辑，对象换成 GPU 级）。
- **预注册判别口径建议**：按实际形状（MLP 2816 维两 GEMV、qkv、o/gate、lm_head gemv2T）测隔离绝对时间/step → 有效带宽 = 766.1MB ÷ t → **利用率 vs 实测可达带宽**（建议加 memcpy/triad 参考实测，防"厂商理论峰值"单一分母，H6 注记先例）；与 E14 份额**联合表述**（隔离绝对值 + in-situ 上界份额）。**措辞红线**：隔离 ≠ in-situ（E13 已证 in-situ 慢 2-3×），禁把 microbench 写成 in-situ 真值/第二独立估计；附带价值 = 复核 E13 mlp 反差成因归属。
- 协议要素沿用：exit 直捕、fp_fusion=0 硬断言、拒覆盖、`opt4_*` 新文件、冻结 hash 全量轮（**建议纳入 `e14_kernel_census.json`**——EA 披露②闭环）、n 非独立无 CI、不宣称 speedup/不触碰 1.2× 门槛；白名单预计 2 文件级（新 microbench 脚本 + 测试追加）。

## 下一任务指针（文件级）

1. **Plan 第五角色**：`reviews/plan_opt3_closure.md` — 按本裁定 §3 清单出收口落账计划（E15 + PAPER_DRAFT v0.4 五点 + EA 两披露 + DA 补两项 → RESEARCH_STATUS/ledger/checkpoint/DATA_CONTRACT → gh Issue 同步 → 单次提交固定基线 → checkpoint 置 `OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`）。
2. **OPT-4 新五角色闭环启动**：新计划 `OPT4_GEMV_MICROBENCH_PLAN.md`（L3 逐字引用评审者顺序指令为唯一授权源）→ `reviews/ca_opt4_plan.md`（A/B/C）→ 实现 + 纯逻辑测试 → `reviews/ca_opt4_diff.md`（C/D）→ `reviews/ea_opt4_signoff.md` → PS §52 → smoke → `reviews/ea_opt4_smoke.md` → 矩阵 → `reviews/ea_opt4_results.md` → DA → Plan。

## 禁止清单

① 任何 GPU 运行无新五角色闭环 + PS §52 签（OPT-4/T4/T5/T6/CUDA Graph/质量评测均未解禁）；② 写"无失真直接证明"、"双独立验证"、TPOT 重定义、speedup、门槛翻转；③ 掩盖 K 稳定性"未获确认"、E7 OUT-LOW、两窗执行、census 冻结缺口四项披露中的任何一项；④ 触碰冻结产物/E2/E8/Gate A 原始行/kernel/model/state；⑤ 改 ±5% 容差、K=16 裁定基准、三分支端点等已钉死语义；⑥ 借"严禁等我审批"作授权源；⑦ DA 之外代行本裁定、代签 PS；⑧ 把 OPT-4 microbench 预告当 in-situ 真值写进任何落账文本；⑨ 单模型/单 GPU 局限表述弱化。

报告路径：`reviews/da_opt3_verdict.md`（本文件，本次裁定唯一写入）。
