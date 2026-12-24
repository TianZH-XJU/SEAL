# EA 正式 T3 实验结果审计与归因分析（E 步）

> 审计人：Experiment Results Auditor（EA）。日期：2026-11-30（UTC+08:00）。
> 对象：`results/end_to_end/formal_*`（12 次正式采集 + smoke_r0/r0b + `formal_t3_summary.json` + `phase1_profile_rm.log` + `logs/48h/` + `formal_cmp_L128/L512` correctness snapshot）。
> 方法：**只读 + 纯 CPU 复核脚本**（JSON 重聚合、SHA256、chrome trace 逐事件解析）。未改任何源码/数据/报告，未运行 GPU。
> 本报告为归因分析（E 步）交付物；不含任何 speedup/TPOT 改善或门槛翻转宣称。

---

## 0. 结论速览

**裁定：`DIAGNOSTIC_COMPLETE_WITH_MECHANISM`（含修正）**。机制成立但须修正为**三层稀释**而非双层，且需替换一处方向性修正（conv 归一化使 rec stage 优势上修到 ~1.11–1.15×，而非 ≤1.10×）。双层稀释的原始结论方向正确、定量上限成立；新增的最强证据是**绝对量锚点**：two_pass recurrent 命名核每步仅 ~6.2–6.8ms，占 E7 TPOT 的 ~3.9–4.3%（in-window 全核口径 ~5.2–5.7%），由此 Amdahl 上限即便按 1.809× 也只有 1.018–1.026×，与 E7 实测 1.026–1.033× 同带；即便核无限加速上限也只有 1.041–1.060×。

recurrent 占比可依 T3_APPROVAL_PACKET §0 的更新条件（7 阶段可识别 ✓ / 同协议 ✓ / 配对口径 ✓ / correctness pass ✓）从 UNCONFIRMED 更新为**双层口径**：GPU 时间线 span 占比 two_pass 20.73–20.82%、fused 18.59–18.80%（n=3，share 对均匀时钟缩放稳健）；**核执行时间占比（新增）** named ~8–10%、in-window ~9–12%（12 run 全部落在此带，包括两个异常 run）。不得将 span 占比称为"计算占比"。

---

## 1. A 项：协议完整性核验（全部 PASS，含 3 条轻微备注）

| 检查 | 结果 |
|---|---|
| 12 份 meta 身份 | **全部一致**：`formal=true, smoke=false, steps=8`，run_id 与 (mode,L) 匹配，checkpoint SHA `295ECD66…BDC1CB9BDF9D5`、`token_hash=fb11a2ba…`、baseline `2e92245…`、`finite=true`、`state_count=24`、stage count=384（=24 层×8 步×2，两模式一致的 record_function 计数伪影，真实调用 192）逐项通过 |
| summary 重算 | `formal_t3_summary.json` 的 mean/min/max/spread((max−min)/**mean**)/share/six-sum/host-gap 由 12 份 meta **逐位精确复现**（相对误差 0） |
| RM 日志 | 12/12 正式 START/END 对，实时亚秒时间戳 + pid + **exit=0 直捕**；smoke_r0 有 ABORT 记录（`exit_not_captured_no_artifacts_no_stdout_flush`）且**无残留 meta**（正确作废）；smoke_r0b `smoke:true, steps:2`，聚合按设计排除（各 config n_runs=3，仅 r1–r3）✓ |
| 阈值 | 单次 89–134s ≪10min；总窗口 06:13–06:39 ≈26min ≪40min；peak_profile 820.3MiB ≪3600MiB；无 OOM/Traceback（.out/.err 日志逐份扫描，UTF-8 干净）|
| correctness | L128 `rel_logits=0.007937=0.0625/7.875`、L512 `0.012821=0.125/9.75`，均 <5% 阈，finite/state_count/24 层全过；配对 (fused_r1, two_pass_r1)；**Gate A 原始根 snapshot 未被覆盖**（根文件 hash 与冻结一致，`formal_cmp_*` 为独立子目录）|
| 冻结 hash | **21/21 全部 SHA256 MATCH、0 mismatch**（复核超出此前"8 条核心"的部分核验；含 1.5GB model.safetensors）|
| E7 复算 | 1.032653×/1.026383× 由 p50 逐位复现；p90 speedup 0.9865/1.0539 确认跨 1.0 |

**轻微备注（不构成 FAIL）：**
1. `logs/48h/formal_smoke_r0b.log` 为 UTF-16LE（PowerShell BOM 重定向），非声明的 UTF-8；仅 smoke，不入聚合，内容可读且正常。
2. RM 日志头部 Gate A L64 段落保留 `exit=NOT_CAPTURED` 历史注记（属原始产物、append-only，正确做法）。
3. `qkv_projection` 的 span 在稳定 run 间即有 41–161% 极差（launch 节奏噪声主导），属已知小 stage（share ~2%），不污染主结论。

## 2. B 项：主循环读数 1–6 的逐条独立核验

### 2.1 读数 1（单 run 稳定性）——大体成立，一处重要细化

- `L128_two_pass_r3`：五个大 stage span 一致偏快 **2.03–2.48×**，cpu_wall 2.02× ✓（rec 366,776 vs 747,706/788,047；conv 462,595 vs 880,361/995,807）。但 **qkv 塌缩 11×**（8,066us），且**命名核时长非物理压缩 ~10×**：`_pass1_delta+_pass2_update` 从 r1 的 332.5us/call 掉到 r3 的 32.3us/call（比隔离 microbench 101.9us 还快 3×，物理上不可能）→ **该 run 的 CUPTI 核计时被污染**（时钟域/事件丢失，与背景负载一致），span 仅可作"≈2× 均匀压缩时间线"用，核时长不可用。share 仍大体在带内（rec 21.5% vs 稳定 20.6–20.7%；conv 27.2% 略偏）。
- `L512_fused_r3`：五个大 stage 0.57–0.61、cpu_wall 0.59，**干净均匀偏慢 ~1.7×**，核时长同向（+35–52%）→ 与 GPU 时钟/背景负载 confound 相符 ✓。
- 结论：**share 稳健、绝对值不稳健**成立；但须补一句：summary 的 (two_pass,L128) 均值包含被污染的 r3（按协议 n=3 全入），rec 均值 634,176 vs 稳定对均值 767,877（−17%）——稳定对比较才是正确口径（主循环已如此使用 ✓），报告中应注明该均值污染。

### 2.2 读数 2（share 表）——逐位复现 ✓

two_pass rec 20.815%/20.727%，fused 18.591%/18.803%；conv 25.59–26.03%、onorm 22.71–23.81%、gate 15.36–16.10%、mlp 13.02–13.60%、qkv 2.04–2.32%——与主循环给值全部一致（我的重算 = summary 逐位复现，见 §1）。逐 run rec share：fused 18.48–18.70%、two_pass 20.60–21.55%，跨 run 稳定。

### 2.3 读数 3（stage 级优势 ≪ 算子级 + conv confound）——方向成立，**上界须修正**

稳定对复算：L128 fused rec 723,994 vs two_pass(r1+r2) 767,877 → **1.0606×**；L512 fused(r1+r2) 770,936 vs two_pass(3 run) 841,802 → **1.0919×** ✓。
identical-work conv：L128 fused/two_pass = **1.0807**（fused 会话每单位工作慢 8.1%）；L512 = **1.0183**。"±8% 量级时钟 confound 存在"公允 ✓（另注：two_pass r1 vs r2 conv span 自差 13%，conv 探针本身亦有噪声，宜报区间）。
**修正**：conv 归一化在比值上是对称的（两侧 whichever 慢都乘同一 conv 比），故归一化后 rec stage 优势为 **1.146×（L128）/ 1.112×（L512）**，即 confound 校正**上修**而非下修 fused 优势。稳健表述应为：**raw 1.06–1.09×，conv 归一化 1.11–1.15×，稳健上界 ~1.15×，任何口径都 ≪ 1.809×**。"约束在 ≤~1.10×"略紧。附带收益：conv 归一化后的合成预测（1.027/1.021）比 raw 合成（1.012/1.018）更贴近 E7 实测（1.033/1.026）。

### 2.4 读数 4（逐 call 与 k≈233us≈12%）——算术 ✓，机制须重构

逐 384-call：two_pass r1 1,947.2us vs fused r1 1,842.8us，差 104.4us ✓；按 1.809× 假设反解 mode-dependent 切片 k=233.4us=12.0% ✓（算术无误）。
**但 trace 逐事件归因给出更底层的事实：**
- meta 的 `self_device_us` **等于 gpu_user_annotation 窗口时长之和**（GPU 侧 wall span，逐位验证），**不是核执行时间**。整个 profile 区段 GPU 忙碌率仅 **~10%**（L128_fused_r1：全部核 497,814us / span 4,859,307us）；各 stage 窗口内核占比仅 3–11%（rec：fused 7.7–10.4%、two_pass 2.8–11.0%）——profiling 下 decode 是 **host-launch-bound**，span 由发射节奏决定。
- fused 命名核 `_fused_recurrent_decode` 仅占其 stage span 的 **5.2–8.5%**（r1：36,455/707,619）；two_pass 命名核 `_pass1_delta+_pass2_update` 占 6–11%。其余 ~90% 是张量准备/归一化/cast/clone/发射间隙构成的 span。
- **关键新证据：1.809× 在模型内核层面不成立**。in-situ 命名核比值（稳定 run）：L128 逐 run 1.34/0.93/0.77/1.23（稳定均值 1.13×）；L512 0.88–1.20（均值 1.04×）——**符号不稳、从未接近 1.809**；且两模式核在模型内都比隔离 microbench 慢 2–3×（fused 190–305us/call vs 56.3us）。故"k≈12% 核切片"应改述为："**核只占 span 的个位数百分比（~5–11%），span 差主要由发射节奏差构成**；若强以 1.809× 拟合 span 差，得 mode-dependent 切片 ~12%，与直接测得的 5–11% 同量级"。

### 2.5 读数 5（双层稀释合成）——成立并升级为**三层稀释**

- 朴素 Amdahl（1.809× × span share 20.8%）→ 1.1026/1.1022（summary 复现 ✓）vs E7 1.0327/1.0264：T3 数据解释了该落差。
- **绝对量锚点（新增，最稳健）**：two_pass 命名核/步 6,750us（L128）/6,198us（L512）= TPOT 的 **4.25%/3.91%**；in-window 全核 9,006/8,195us = **5.67%/5.18%**。Amdahl：按 1.809× → named 1.019/1.018，in-window 1.026/1.024；**无限核加速上限 1.044/1.041（named）、1.060/1.055（in-window）**。E7 实测 1.033/1.026 落在 [named, in-window] 带内——机制定量包住观测；超出 named 预测的残差与 launch 2→1（24 层×每步）量级相容（未单独测，属 T4）。
- 修正后的机制（三层）：**(i) microbench→模型内核**：1.809× 塌缩到 ~1.0–1.3×（符号不稳，CUPTI/时钟噪声大，证据等级中低）；**(ii) 核→stage span**：核仅占 span ~5–11%，span 为发射节奏主导，stage 级优势 raw 1.06–1.09×/归一化 1.11–1.15×（证据等级高，n=3，±8% confound 已由 conv 探针定界）；**(iii) stage→模型**：rec span 占六段和 ~18.6–20.8%、六段和占 profiled wall 52–60%、profiled wall ≈5.34× TPOT；绝对核工作占 TPOT ~3.9–5.7% → 上限 1.02–1.06×（证据等级高）。

### 2.6 读数 6（host gap / wall≠TPOT）——数值 ✓，语义须补一句

host_dispatch_launch_gap 244–349us vs cpu_wall 6.31–7.82s（≤0.006%）、smoke 315.5us ✓；wall/step 789–884ms vs E7 TPOT 153.7–158.7ms → **5.34× Kineto 失真** ✓；六段 span/step 380–528ms vs TPOT → span 层 ~2.4× 失真 ✓。"profile 时间不作 TPOT"边界全程保持 ✓。
**语义修正**：该派生量只度量**全区段事件对边界**的松弛；它"极小"不等于"host 非主要因素"——trace 证明 host 发射节奏恰恰是 stage span 的主要成分（GPU ~90% 空转）。正确表述：**边界 host gap 可忽略，但 host-launch 节奏内嵌于各 stage span，是稀释机制的载体之一**。

## 3. C 项：裁定论证

- **不是 `DIAGNOSTIC_INCONCLUSIVE`**：Gate A 通过、12/12 exit=0、correctness 双 config pass、冻结 0 mismatch、7 阶段全部可识别；唯一被污染 run（L128_two_pass_r3 核计时）可由"n=3 仅时间线稳定性、非独立样本"协议条款排除，不触及结论。
- **不是 `DIAGNOSTIC_NO_SINGLE_DOMINANT_STAGE`**：该标签回答的是"谁是瓶颈"，而 T3 研究问题（FORMAL_T3_RUN_PLAN §研究问题）是"**1.809× 在哪里损失**"——三层稀释 + 绝对量锚点已定量回答并与 E7 同带。附带观察（无单一主导 stage：conv 25.6–26.0% 与 onorm 22.7–23.8% 的 span 都大于 rec；核执行层面 mlp 占 ~45–47% 为最大）与机制不矛盾，应作为附注而非主裁定。
- **`DIAGNOSTIC_COMPLETE_WITH_MECHANISM` 成立的条件**：报告必须采用 §2.5 修正后的表述（三层稀释 + 绝对量锚点 1.018–1.060× 包住 E7），并明示各层证据等级；(i) 层证据等级中低（in-situ 核比值符号不稳），若主循环坚持只写双层（核占 stage ~12% + stage 占 decode ~20%），结论方向仍对，但会 (a) 漏掉"1.809× 在模型内核层面已不成立"这一半，(b) 把 ≤1.10× 写得过紧（应为 ≤~1.15×，raw 1.06–1.09）。

## 4. D 项：recurrent 占比更新（UNCONFIRMED → 同协议实测，双层口径）

**允许更新**（满足 packet §0：7 阶段可识别 ✓ 同 checkpoint/token/dtype/steps ✓ fused/two_pass 成对 ✓ stage 区间可识别 ✓ correctness pass ✓）。更新文案建议：

> recurrent 占比（T3 同协议实测，n=3，share 对均匀时钟缩放稳健）：**GPU 时间线 span 口径**（六 record_function stage span 和为分母）two_pass L128 20.82% / L512 20.73%，fused 18.59% / 18.80%；**核执行时间口径**（六段 in-window 核时和为分母）named ~8–10%（12 run 全带内，含两个异常 run，跨模式/跨 L 最稳）。旧 2.3%/4.0% 已撤销、0.88%/1.54% 仅为粗估，由本实测取代。**不得称 span 口径为"计算/设备占比"，不得跨层级相加。**

## 5. E 项：宣称风险扫描（现有产物 0 违例；写作红线 6 条）

现有 summary/meta/sidecar 检查：无 speedup/TPOT 宣称、方向注记写死（two_pass/fused 加速比，>1=fused 更快）、smoke 排除、share 未跨层相加、`op_speedup_reference=1.809` 仅作对照常量、E7 仅作对照——**0 违例**。后续写作红线：
1. stage 比值只报区间（raw 1.06–1.09 / 归一化 1.11–1.15）+ confound 定界，不得给点值 speedup 宣称；
2. `amdahl_predicted 1.1026/1.1022` 必须永远以"被拒绝的朴素假设"身份出现，不得当预测成绩；
3. 不得写"recurrent 是瓶颈"——span 口径 conv/onorm 更大，核口径 mlp 最大；rec 只是 two_pass 下六段中最大的 GDN stage span 之一；
4. n=3 为时间线稳定性，不得 bootstrap/CI/当独立样本；
5. 门槛不翻转：模型级仍 ~1.03× < 1.2×，系统 FAIL/NO-GO 维持；本次只是**解释**了 1.809×→1.03×，不是把 1.03 变大；
6. 任何引用 L128_two_pass_r3 核时长的表格必须标注"CUPTI 污染，仅 span 可用"。

## 6. F 项：永久边界核对（不变 ✓）

1.809×（microbench p50 56.320us vs 101.888us，bv16/w8 口径，经 `fused_bv16_w8_profile.json`/E6 台账复核）与模型级 1.032653×/1.026383× **并列报告**；系统门槛 FAIL / NO-GO；Stage7=`BLOCKED_BY_ENV`、Stage8=`CLOSED_NO_GO`；E2/E8 冻结（21/21 hash 未动）；质量非劣未证；LAMBADA/RULER 未评测；profile ≠ TPOT。本次审计不改变以上任何一条。

## 7. 关键修正意见汇总（给主进程）

1. **[必改]** 机制表述从"双层稀释"升级为"**三层稀释**"：新增第一层（microbench→模型内核，1.809× 塌缩至 ~1.0–1.3×、符号不稳，模型内核比隔离慢 2–3×）；并把"核切片占 stage ~12%"改为"**核仅占 stage span ~5–11%，span 差由发射节奏主导**"（12% 是按 1.809× 假设反解的上界拟合值）。
2. **[必改]** rec stage 级优势上界：`≤~1.10×` → **raw 1.06–1.09×，conv 归一化 1.11–1.15×（上界 ~1.15×）**；并注明 conv 探针自身噪声（two_pass r1/r2 自差 13%）。
3. **[必改]** 增补**绝对量锚点**作为机制主证据：two_pass 命名核 ≈4.0–4.3% TPOT（in-window ≈5.2–5.7%）→ 1.809× 下 Amdahl 1.018–1.026×、无限加速上限 1.041–1.060×，包住 E7 1.026–1.033×。
4. **[必改]** 占比更新采用 §4 双层口径文案（span 18.6–20.8% + 核执行 ~8–10%），禁止单独引用 20.8% 当"计算占比"。
5. **[应改]** 注明 (two_pass,L128) summary 均值含被污染 r3（span ≈2× 均匀压缩、核时长 10× 非物理压缩、CUPTI 污染），稳定对口径为准。
6. **[应改]** "host gap 极小非主要因素"改为"边界 gap 可忽略，但 host 发射节奏内嵌于 stage span（GPU profiling 下 ~90% 空转），是稀释载体"。
7. **[备注]** smoke_r0b 日志 UTF-16（cosmetic）；qkv span 在稳定 run 间即 41–161% 极差（launch 噪声，share ~2%，勿用于任何结论）；mlp 核执行占比 ~45–47% 与其 span 占比 13% 的大反差值得写入 T5 备忘。

## 8. 证据与复现

- 复核脚本（纯 CPU，临时目录，不入库）：meta 重聚合/summary 逐位复现、SHA256×21、trace 逐事件归因（bisect 窗口匹配，gpu_user_annotation 1152=6×192，kernel/memcpy 11,160/11,352，未匹配 408 均为 step 间隙核）、E7 p50 复算。
- 关键原始数值锚点（供 DA/CA 抽查）：rec span 稳定对 723,994/767,877（L128）、770,936/841,802（L512）；conv 1,013,830/938,084（L128）、1,061,257/1,042,141（L512）；命名核 r1 36,455 vs 63,841us（L128）、57,638 vs 46,997us（L512）；全 trace 核时 497,814us vs span 4,859,307us（L128_fused_r1，忙碌率 10.2%）；E7 TPOT 153.69/158.71ms（L128 p50）。

**EA 签署：归因分析闭环，建议主进程按 §7 修正后以 `DIAGNOSTIC_COMPLETE_WITH_MECHANISM` 收口 T3；无门槛翻转，永久边界不变。**
