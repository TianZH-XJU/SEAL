# DA 审计 — T4 L128 配对结果的决策质量（Decision Auditor）

- 日期：2026-12-01；角色：DA（五角色审计链第 4 环），对抗式、决策导向。
- 审计对象：T4 L128 30 paired blocks 结果与其 "INCONCLUSIVE" 陈述判定；L512 执行中（审计时 20/30 对完成）。
- 方法：**独立重算**（未使用任何现成分析产物——`t4_paired_analysis.json` 审计时并不存在）、逐字比对预注册规则、执行顺序取证（JSON `created_utc` vs RM 日志 vs 文件 mtime）、全库 grep 显著性宣称。
- 独立重算脚本：`C:\Users\zyc\AppData\Local\Temp\opencode\da_t4_stats.py`（只读原始 JSON，不写入仓库）。

## 1. 独立重算（Finding 1 — PASS）

L128，30/30 对 valid（finite=true、state_count=24 双臂全过，无作废块）：

| 量 | 上下文声称 | DA 独立重算 | 一致 |
|---|---|---|---|
| n valid | 30/30 | 30/30（invalid=0） | ✅ |
| geometric mean speedup | ≈1.1399 | **1.1399** | ✅ |
| bootstrap 95% CI（10k, seed 20261126, percentile） | ≈[0.96, 1.3712] | **[0.9600, 1.3709]** | ✅ |
| median | 1.043 | **1.0430** | ✅ |
| CI 含 1.0 | 是 | 是（lo=0.960 ≤ 1.0） | ✅ |
| CI 含 1.2 | （未明说） | **是**（hi=1.371 ≥ 1.2） | 关键 |

分布诊断（决策相关）：sd(log speedup)=0.5056（几何标准差≈1.66×，噪声极大）；min 0.261 / max 5.095；8/30 对 <1.0；仅 6/30 对 >1.2。core 26 对（0.67–1.65 区间）gmean=1.0548——1.14 的点估计主要由 block 8/23/25/28/29 等少数大正离群块抬升，median 1.043 更接近主体。**点估计 1.14 不稳健，但结论层面（跨界 INCONCLUSIVE）不依赖其稳健性。**

## 2. 判定映射到预注册规则（Finding 2 — CONDITION，核心发现）

预注册规则逐字（`T4_EXECUTION_PLAN.md` L16–L20，"判定（预注册三分支）"）：

> - CI 下界 > 1.2× → `GATE_12X_SUPPORTED`（限实测范围）
> - CI 上界 < 1.2× → `GATE_12X_NOT_SUPPORTED`（确认未达门槛——**预期落点**…）
> - **跨越 1.2× → 扩至 50 对；仍跨 → `INCONCLUSIVE`**
> - 另报：CI 是否含 1.0（fused 与 two_pass 无差异的零假设）

旁证同款：`NEXT_PHASE_EXECUTION_TREE.md` L248 "CI 跨门槛：按预注册上限扩样，**之后** INCONCLUSIVE"；L310 "T4/T6 CI 跨越 1.2×**且到上限** → INCONCLUSIVE → 停止扩样"；`T4_PAIRED_TPOT_PROTOCOL_DRAFT.md` L32 同。

**匹配结果**：L128 CI [0.96, 1.371] **同时跨界 1.0 与 1.2**。三个终态分支中：SUPPORTED（下界>1.2）不成立；NOT_SUPPORTED（上界<1.2）不成立（1.371 > 1.2）；因此落在第三分支——但第三分支的**预注册动作是"扩至 50 对"**，只有扩到上限仍跨才允许写终态 `INCONCLUSIVE`。

- ✅ 方向与标签终局正确：上界 <1.2 需 n≈371（见 §5），远超预注册上限 50，扩样**不可能**改变终态；INCONCLUSIVE 是必然终点。
- ❌ 但**在 n=30 就把 INCONCLUSIVE 写成终态判定，尚不满足预注册规则**——L128 必须先扩至 50 对（L512 是另一 config 的 30 对矩阵，**不履行** L128 的扩样义务）。
- ⚠️ 若"INCONCLUSIVE"的理由被写成"CI 含 1.0"，则属规则错配：**含 1.0 是"另报"旗标（side report），不是三分支判定的依据**；判定只能对 1.2× 门槛。
- 当前正确状态表述应为：`CROSSES_12X_EXPANSION_REQUIRED（n=30，待扩至 50）→ 终态预期 INCONCLUSIVE`。

## 3. 台账与文字一致性（Finding 3 — PASS，附条件）

- `SEAL_48H_LEDGER.md`（末节 §12）、`EXPERIMENT_LOG.md`（末条 E16）、`TASK_LOG.md`、`PAPER_DRAFT.md`（v1.0 仍写 "T4 statistical strengthening" 为 user-gated）：**均无 T4 结果条目**——因此当前**不存在过度宣称**（无"fused 更快"、无"统计显著"）。
- 永久边界现文本核验：`PAPER_DRAFT.md` L4 红线 1/2/7 保持（1.809× 与 1.026–1.033× 并列、无 speedup/门槛翻转、质量未评测）；L88 "quality non-inferiority unproven; LAMBADA/RULER unevaluated"；L112 全文 10 篇；FAIL/NO-GO、Stage7/8、E2/E8 均无翻案文字。**未发现任何红线侵犯。**
- 条件：T4 落账（E17 + 台账节 + PAPER_DRAFT 升级）时必须 (a) 写 INCONCLUSIVE/未完成扩样的如实状态；(b) 1.809× 与 1.03× 继续并列，**T4 的 1.14 点估计不得替换 1.03× 模型级锚**（E7 仍是唯一 TPOT 锚）；(c) 保留"CI 含 1.0 = 不可测差异"的 side report；(d) E7 L128 点 ≈0.94 与本 CI 的方向张力如实披露（E7 n=5 非独立，不构成矛盾，但不得宣称 T4 "推翻 E7"）。

## 4. 执行顺序取证（Finding 4 — FAIL，新发现）

CA diff（`reviews/ca_t4_diff.md` L19）与 EA 签署（`reviews/ea_t4_signoff.md` L10）均逐字确认：

> "AB/BA 由 block index parity 决定（block 偶数 fused-first、奇数 two_pass-first）✓" / "**AB/BA**：block index parity 决定 fused-first vs two_pass-first ✓"

执行实况（由每个 JSON 的 `created_utc` + RM 日志交叉取证）：

- **L128：30/30 对全部 fused-first**（含全部 15 个奇数块 → 15/30 对违反 parity 规则）。
- **L512：20/20 对全部 two_pass-first**（含全部 10 个偶数块 → 10/40 对违反；且持续中）。
- `t4_paired_blocks.py` **代码内不存在任何排序/parity/orchestrator 逻辑**（`main()` 仅 config/block/arm/seed；计划 §3 承诺的 `--plan <config.json>` orchestrator 模式**未实现**）；顺序由外部启动器决定，无任何落盘的预注册顺序清单。
- `T4_EXECUTION_PLAN.md` §5 红线："**AB/BA 预注册不事后挑**"——执行未按预注册顺序运行，CA/EA 的 ✓ 与执行事实**相互矛盾**（审计链中存在未被证实的勾选）。

影响评估（诚实版）：两 config 的臂序**系统性相反**（L128 F→T、L512 T→F）而 gmean 几乎相同（1.1399 vs 暂态 1.1370），这**削弱**了"单向时间漂移制造假收益"的解释；且判定层（CI 含 1.0 且跨 1.2）在两种序下均为跨界，**不危及 INCONCLUSIVE 标签本身**。但：(a) 点估计 1.14 略高于 E7 的 1.03，F-first-T-later 的顺序偏差方向恰为抬高 L128 比值，不能不披露；(b) 预注册偏差必须进入 EA 结果审计与台账披露，CA/EA 的错误 ✓ 须更正留痕。

**附带数据完整性异常（Finding 5 — CONDITION，EA 已在查）**：`opt_t4_L128_block26_fused`、`block27_two_pass`、`block29_two_pass` 三文件 mtime 均为 **05:43:06（同一秒，±2ms）**，晚于各自 `created_utc` 6–8.5 分钟，schema 与内容看似完整——即**创建后被统一改写过**（主进程 EA 输出中已标注 "manual strip incident"，正在审计）。在 EA 给出解释（改写了什么、为什么、是否触值）之前，L128 结果**不得收口**。旁证：logs/48h 中 blocks 0–2 的 04:23–04:34 日志 step_wall（390–709ms）与矩阵 JSON（168ms）不同——属 smoke/早期运行，与矩阵产物分离，需 EA 在结果审计中把 smoke 不入统计的边界写清。

## 5. n=60（L512/扩样）能否解决？（Finding 6 — CONDITION，honesty check）

基于 L128 实测 sd(log)=0.5056、mean log=0.1309（正态近似 + 实测 bootstrap 校验）：

| n | 95% CI（点估计 1.14 保持、方差平稳假设） | 跨 1.0？ | 跨 1.2？ | 分支 |
|---|---|---|---|---|
| 30（实测） | [0.960, 1.371] | 是 | 是 | 扩样（非终态） |
| 50（预注册上限） | ≈[0.991, 1.311] | **是（临界）** | 是 | 终态 INCONCLUSIVE |
| 60 | ≈[1.003, 1.295] | **临界：恰好压线** | **是** | 仍 INCONCLUSIVE（1.2 门槛） |
| 需 lower>1.0 | n≥**58**（最好情形） | | | |
| 需 upper<1.2 | n≈**371** ≫ 上限 50 | | | |

- **诚实结论 1**：即便 L512 跑满 n=60，若点估计保持 1.14，排除 1.0 只是**刀刃边缘**（1.003），且分布右偏（median 1.043 ≪ gmean 1.14），percentile bootstrap 很可能仍含 1.0；**1.2× 门槛在任何预注册可及的 n 下都不可能闭合** → 主判定**必然停留在 INCONCLUSIVE**。
- **诚实结论 2（L512 更糟）**：L512 暂态 n=20 sd(log)=0.6489、gmean 1.137 → n=60 外推 CI≈[0.965, 1.340]，**双界皆跨，n=60 大概率仍 INCONCLUSIVE**。
- **适当行动（推荐决策）**：
  1. **完成 L512 30 对矩阵**（在途，不中断——它回答的是另一格矩阵，非 L128 扩样）。
  2. **L128 按预注册扩至 50 对**（+20 对 ≈ 40 进程 ≈ 40 分钟，廉价且是规则义务）；扩后仍跨 → 按规则以 INCONCLUSIVE 收口，**停止扩样**（执行树 L310 有界原则，不得为"凑显著"突破 50 上限）。
  3. 若论文确实需要在 1.0 问题上有判别力 → **方差削减须走新预注册协议**（如单进程内交替计时两臂消除进程间漂移、加长 S、稳钟/独占 GPU、per-step 配对），属新 CA/EA/PS 闭环，**不在本授权内**。
  4. **不建议停线**：T4 的 INCONCLUSIVE 是有界、诚实的终点；G3（质量）与 G5（即插即用）回答正交问题、各自授权齐备，不受 T4 结果依赖（见 §6）。

## 6. 顺序与依赖（Phase G / G3 / G5）（Finding 7 — PASS）

- `PHASE_G_PLAN.md`：G1–G5 各自独立五角色链、"共享基线提交一次"；G2（T4）与 G3（质量）、G5（即插即用）**无相互前置**。G3 红线是"不做质量成功宣称、CI 含 0 只称受控检查通过"；G5 红线是"只答 A/step 是否下降，不宣称 speedup/门槛翻转"。
- 依赖判断：T4 INCONCLUSIVE **不阻塞** G3/G5——质量非劣性（当前"未证明"）与 pluggable 收益是独立命题；反之 G3/G5 的任何结果也不得用来软化 T4 判定。"完成 L512 → EA T4 结果审计 → DA 收口 → G3/G5 依次各自开环"是**正确顺序**；无依赖被违反。
- 唯一顺序约束：G3 必须**保持四分支预注册与非劣性不宣称**，且在 G3 关闭前，任何 writeup 继续写 "quality non-inferiority NOT proven / LAMBADA-RULER unevaluated"。

## 7. 显著性宣称 grep（Finding 8 — PASS）

全库 `*.md` 检索 `significant|证明|显著` 近 T4/fused/speedup：

- `T4_EXECUTION_PLAN.md` L8："…收益在统计上是否**显著**非零…"——是预注册的**研究问题**，非结果宣称。
- `reviews/round3_da.md` L37："不因瓶颈不明或**收益不显著**而无限循环"——有界原则表述，非宣称。
- `reviews/runtime_monitor_e7.md` L101："该实验不可作为 fused 端到端**显著**加速的证据"——**否定式**。
- 未检索到任何文档声称 T4 结果统计显著、p<0.05、CI 排除 1.0、或"fused 更快"类结论。**PASS**（该红线目前干净；落账时不得成为首个违规者）。

## 8. 汇总表

| # | 发现 | 裁定 |
|---|---|---|
| 1 | 统计量独立重算全部吻合（30/30、1.1399、[0.960,1.371]、median 1.043、含 1.0 与 1.2） | **PASS** |
| 2 | 判定映射：n=30 时预注册规则要求"扩至 50 对"，终态 INCONCLUSIVE 尚早；且"含 1.0"只是另报旗标不是判定依据 | **CONDITION** |
| 3 | 台账/论文暂无 T4 条目、无过度宣称；永久边界文字全部完好 | **PASS**（附落账 4 条约束） |
| 4 | AB/BA parity 顺序未按预注册执行（L128 30/30 F-first、L512 20/20 T-first；harness 无排序逻辑、--plan orchestrator 未实现）；CA/EA 的 ✓ 与事实矛盾 | **FAIL** |
| 5 | 3 个结果文件在创建后同一秒（05:43:06）被改写，成因未解释（EA "manual strip incident" 在查） | **CONDITION** |
| 6 | n=60 不能解决主判定：1.2 门槛需 n≈371（>上限50）；1.0 问题 n=60 临界且右偏下大概率仍含 1.0；L512 方差更大 | **CONDITION**（honesty：如实报 INCONCLUSIVE + 有界停止） |
| 7 | L512→(EA→DA)→G3/G5 顺序无依赖违反；各 G 子项独立开环 | **PASS** |
| 8 | 全库无 T4 统计显著性宣称 | **PASS** |

## 9. 推荐决策（Recommended decision）

**接受 "INCONCLUSIVE" 的方向与终局，但 T4 L128 暂不收口**，须完成以下四项后再由 EA→DA 复签：

1. L128 按预注册扩至 50 对（规则义务，成本约 40 分钟），扩后仍跨 1.2 → 以 `INCONCLUSIVE（到上限）` 正式收口，停止扩样；
2. EA 结果审计中**如实披露 AB/BA parity 未实现**（含 CA/EA 前序 ✓ 的更正留痕）与两 config 臂序相反而点估计一致的证据；
3. EA 解释 3 文件 05:43:06 同秒改写事件（改了什么、为何、是否触值），未解释前禁收口；
4. 落账（E17/台账/PAPER_DRAFT）遵守 §3 的四条边界约束；G3/G5 按各自闭环**并行/顺序推进不受阻**，不得因 T4 INCONCLUSIVE 顺延或借其结果宣称。

红线总评：operator 1.809× 与 model 1.03× 并列、FAIL/NO-GO、Stage7 BLOCKED_BY_ENV、Stage8 CLOSED_NO_GO、E2/E8 冻结、质量非劣性未证、LAMBADA/RULER 未评、全文=10 —— **全部未被侵犯**；唯一被违反的是 T4 自身的预注册执行红线（AB/BA）与终态判定的程序性前置（50 对扩样）。

DA_VERDICT: FAIL (预注册 AB/BA parity 顺序未实现且 CA/EA 已签 ✓ 与执行事实矛盾——L128 30/30 fused-first、L512 全部 two_pass-first；n=30 时按预注册规则应处"扩至 50 对"分支而非终态 INCONCLUSIVE；3 个结果文件创建后同秒改写未解释。统计量本身独立重算全部吻合、无显著性宣称、无永久边界侵犯，完成 §9 四项整改后可复签 PASS)
