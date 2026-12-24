# ACL-zh 第 5 节（结果与分析）审稿报告

**日期**：2026-12-10  
**角色**：结果分析审稿（只读；未改动论文）  
**对象**：`acl-zh/paper-zh.html` 第 5 节，表 2–4；旁及第 4 节表 1、第 6–7 节复用的数字。  
**对照**：`research/ACL_100_WRITING_STYLE.md`；`triadic-gdn-inference/results/phase_iii/` 下的 confirmatory、gate、full-state 与 real-request JSON；`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V6.md`、`PHASE_III_KESTREL_PROTOCOL.md`；`submission/artifacts/E36_REAL_REQUEST_EVIDENCE.md`。  
**结论**：**REVISE**（不是 PASS。大部分数字可追溯，但因果归因和两处事实错误必须先修。）

---

## 0. 总评

这一节的骨架是对的：P1 主结果、P2 四臂分解、P3 正确性、P4 跨 checkpoint、P5 E36 瓶颈，五段各承担一个功能；A1/A2 的 1.06/1.13 也确实被用来排除“kernel-only”解释，而不是单纯堆数字。E36 也承担了“prefill 是下一个瓶颈”的叙事功能，方向正确。

但当前稿有三个必须先修的问题：

1. **因果归因过强**：四个执行臂全部运行在固定地址 arena 上；A3 与 A2 的唯一差异是 graph capture/replay。因此 2.621×/2.782× 是“kernel 融合 × graph 回放”相对一个 **已经修复 state ownership 的 eager 基线** 的增益，不是“state ownership + graph”相对原始 eager 的增益。P2 的“只能来自 state ownership 改造与 graph 回放的组合”在实验设计上不成立。
2. **1/50 句与原始 JSON 不符**：GDN-340M 的 fused eager 是 **0/50**，不是 1/50；Kestrel 的 baseline 与 fused eager 才各是 1/50（同一 seed 20266448）。表 3 只列了 baseline 分歧，正文却多写了 fused eager，表文不一致。
3. **E36 的 16.3 s 是跨实验混用**：E36 的 L=512 prefill 是 **16.90–17.33 s**；16.3 s 来自 WP6 v2 的时间分解，不是 E36。应改为 16.9–17.3 s。

---

## 1. 逐项核对表

| 正文主张 | 原始证据 | 实测值 | 判定 |
|---|---|---|---|
| GDN 2.621× [2.594, 2.650] | `gdn340m_confirmatory_v6_50seed_20261209_030655.json` → `aggregate.decode_tpot_ratio_vs_baseline.graph_fused_conv` | 2.62109 [2.59384, 2.65044] | ✅ |
| Kestrel 2.782× [2.748, 2.817] | `kestrel_confirmatory_50seed_20261209_034848.json` 同字段 | 2.78156 [2.74816, 2.81729] | ✅ |
| A1 1.056× / 1.059× | 两 JSON 的 `fused_eager` | 1.05646 / 1.05913 | ✅ |
| A2 1.126× / 1.127× | 两 JSON 的 `fused_conv_eager` | 1.12590 / 1.12692 | ✅ |
| A3/A2 2.328× [2.306, 2.351] / 2.468× [2.443, 2.495] | 逐 seed `ratios.graph_fused_conv / ratios.fused_conv_eager` 重算 | 2.3280 [2.3065, 2.3524] / 2.4683 [2.4428, 2.4950] | ✅（上界 2.351 vs 2.352 属 bootstrap 随机性） |
| 中位数敏感性 2.605× [2.564, 2.641] / 2.745× [2.704, 2.806] | 两 JSON 的 `median_ratio_vs_baseline` | 2.60473 / 2.74466，CI 精确匹配 | ✅ |
| 二者都超过 1.2× 门槛 | `gdn340m_gate_v6_...json`、`kestrel_gate_...json` | `rule` 要求 CI lower > 1.2 + 50/50 + 5/5 + health；GDN 2.594、Kestrel 2.748；两者 `SYSTEM_GATE_SUPPORTED` | ✅ |
| Graph vs A2 50/50 | 两 JSON 每个 seed 的 `correctness_graph_vs_conv` | tokens / state_chain / first_logit_sha 全为 true，50/50 | ✅ |
| baseline 与 fused eager 各 1/50 分歧 | 两 JSON 的 `generated` 列表逐 seed 比较 | GDN：baseline 1/50（20266841），fused eager **0/50**；Kestrel：baseline 1/50、fused eager 1/50（均为 20266448） | ❌ 正文“各有 1/50”错误 |
| full-state 5/5，rel-L2 0.0 | `gdn340m_full_state_v6_...json`、`kestrel_full_state_wp5_...json` | `n_pass=5`、`all_pass=true`、`max_*_rel_l2=0.0` | ✅（但正文未写参照臂是 A2） |
| 200/200 健康行 | 两 confirmatory JSON 的 50×4 行 | 200 行/检查点全为 `pointer_stable`、`logits_finite`、`all_steps_finite` | ✅（“200”是行数，不是 seed 数） |
| 1,658 MiB 峰值 | 两 confirmatory JSON 的 `peak_memory_mib` | 1,658 | ✅（仅确认实验；E36 为 1,681–1,860） |
| E36 请求 1.007–1.386× | 六个 `*_real_request_L*.json` | 最小 1.00735（GDN L1024/N16），最大 1.38645（GDN L128/N128） | ✅ |
| 加回 tensor_ms 后最大 1.349× | 同上，`(eager+tensor)/(graph+tensor)` | GDN L128/N128 = 1.3486；最大即 1.349 | ✅ |
| E36 prefill 4.2 / 16.3–17.3 / 33.9–34.1 s | 同上 `prefill_ms` | 4.243–4.340 / **16.895–17.335** / 33.936–34.123 | ❌ 16.3 错误 |
| E36 每单元一次测量 | 六个最终 JSON，每个 2 行 | 表中 12 个 cell 各 1 次测量 | ✅（应限定“表 4 的每个 cell”） |
| 表 2 ms/token 25.92 / 24.53 / 22.85 / 9.93；27.28 / 25.92 / 24.32 / 9.94 | 两 JSON 逐 seed `decode_wall_ms_per_token` 的 50-seed 中位数 | 25.920 / 24.528 / 22.851 / 9.932；27.278 / 25.925 / 24.317 / 9.939 | ✅（但表注未说明“中位数”） |
| 表 2 表注“加速比相对 A0” | A3/A2 行 | A3/A2 是相对 A2 | ❌ 表注需加例外 |
| 表 3 full-state 行 | full-state JSON 的 `comparison` | `graph_fused_conv vs fused_conv_eager` | ⚠️ 正文/表注未写参照臂 |
| 表 1 峰值 1,658 MiB | confirmatory JSON | 1,658；E36 L1024 为 1,860 | ⚠️ 未限定协议，易被读成全局峰值 |

---

## 2. 三个必须先修的问题

### 2.1 四臂全部使用固定地址 arena；2.62× 不能被写成“state ownership + graph”

**证据**：`triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py:83` 对每个 arm 都构造 `GDN340MArenaSession`；`src/models/gdn340m_arena.py:37-41` 在会话构造时分配 `StaticStateArena`，`decode_step` 直接读写 `buf.S` / `buf.conv_hist`（同文件 77-91、117-135 行）。四个 arm 的实际差异只有：

| Arm | Recurrent | Conv | Runtime | 共享前提 |
|---|---|---|---|---|
| A0 | two-pass | reference | eager | 固定地址 arena + 原位更新 |
| A1 | fused | reference | eager | 同上 |
| A2 | fused | fused | eager | 同上 |
| A3 | fused | fused | CUDA Graph | 同上 |

术语上还要注意：A0 的“eager”只表示**不捕获 graph**；它的递推是 two-pass Triton kernel，不是纯 eager Torch。建议在 Baseline 首次出现时定义“eager = 不捕获 graph”，避免读者把 A0 当成原始 eager 参考路径。

因此：

- A0→A1→A2 是 kernel 融合的增量；A2→A3 是 graph 回放的增量；
- **state ownership 是四个 arm 的共同前提，已在 A0 中；A3/A0 的对比没有被设计成 state ownership 的操纵，因此不能把 2.62× 归因于它**；
- 2.621× = 1.126× × 2.328×；2.782× = 1.127× × 2.468×。这是“kernel 融合 × graph 回放”相对 arena-eager 基线的乘积，不是“state ownership + graph”相对原始 eager 的增益。

当前 P2 的“总增益……只能来自 state ownership 改造与 graph 回放的组合”会误导审稿人以为 A3 才引入 arena。必须改成：**“A0–A2 已运行在同一固定地址 arena 上；A3 只增加 graph 回放。因此 2.328×/2.468× 是 graph 回放的纯净增量；state ownership 是 graph 回放的前提，但本消融不单独估计它的贡献。”** 这不会削弱论文，反而把基线说得更强、因果更干净。

**建议同时改第 4 节 Baseline 末句**：在“A3 在 A2 基础上加入 CUDA Graph 捕获与回放”后加一句：“四个执行臂都使用 StateArena 的固定地址缓冲；A0→A1→A2 只改变 kernel，A2→A3 只增加 graph 捕获。因此本消融分离的是 kernel 融合与 graph 回放，而不是 arena 与 graph。”

### 2.2 1/50 的路径归属错误

**证据**（逐 seed 比较 `generated`）：

- GDN-340M：`baseline_two_pass` 仅在 seed **20266841** 与 graph 分歧（1/50）；`fused_eager` 与 graph **50/50 一致**；`fused_conv_eager` 50/50。
- Kestrel：`baseline_two_pass` 与 `fused_eager` 均在 seed **20266448** 与 graph 分歧（各 1/50）；`fused_conv_eager` 50/50。

所以“baseline 与 fused eager 路径各有 1/50 个种子”对 GDN 是错的（fused eager 是 0/50）。建议改为：

> “GDN-340M 的 baseline 在种子 20266841 与图路径出现 token 分歧（1/50），fused eager 与图路径 50/50 一致；Kestrel 的 baseline 与 fused eager 均在种子 20266448 出现 token 分歧（各 1/50）。”

并在表 3 增加一行“fused eager 分歧：GDN 0/50；Kestrel 1/50（seed 20266448）”，否则正文与表格继续不一致。

### 2.3 E36 的 16.3 s 是 WP6 v2 的数字

**证据**：E36 的 `prefill_ms` 为 GDN 4,243.09 / 17,334.92 / 33,936.20，Kestrel 4,339.93 / 16,894.98 / 34,123.18，即 **4.24–4.34 s / 16.90–17.33 s / 33.94–34.12 s**。`EXPERIMENT_LOG.md` 中 WP6 v2 的时间分解才是“4.3/16.3/32.6 s”。当前稿把 WP6 v2 的 16.3 写进了 E36 段落。建议改为“L=128 约 4.2–4.3 s，L=512 约 16.9–17.3 s，L=1024 约 33.9–34.1 s”。

---

## 3. 逐段修改建议

**逐段判定**：P1 **REVISE（小修）**；P2 **REVISE（中修，因果句必须改）**；P3 **REVISE（1/50 事实错误）**；P4 **REVISE（小修，首句）**；P5 **REVISE（中修，16.3 事实错误 + 边界）**。

### P1（主结果段，第 144 行）

1. **保留首句结论**“StateArena 在两个检查点上都改善了解码 TPOT”，这是合格的 claim-first 开头。
2. 在 CI 后补一句“排除了什么解释”：**“两个 CI 下界（2.594/2.748）都远离 1，排除了‘收益只是噪声或单次波动’的解释。”** 现在 P1 只有证据和边界，没有排除句。
3. 把“本文要检验的是 **state ownership** 对逐 token 执行的影响”改为 **“固定地址运行时上的 graph 回放对逐 token 执行的影响”**。按 2.1，state ownership 不是本消融的独立因子，这样写才与实验设计一致。
4. 在绝对量句后加一句防止“绝对量/比值”混淆：**“25.92/9.93 = 2.610、27.28/9.94 = 2.744，是种子级中位数之比；正文的 2.621/2.782 是逐 seed 配对比值的几何平均，两者不必完全相等。”** 表 2 的表注也应同步说明。
5. 段末补点题/过渡句：**“这确立了收益的存在与量级；下一段检验收益来自 kernel 算术，还是来自固定地址运行时上的 graph 回放。”** 现在段末停在“避免把 decode 收益误写成端到端吞吐”，是边界句，不是点题句。
6. 若保留“这些数字是仅解码的指标”，建议把清单写全：**“不含 prefill、模型加载、图捕获、分词与请求调度/批处理”**；当前“仅解码”已足够，但列全可避免读者把 TPOT 当端到端。
7. P1 与 P2 重复了 A3 的 2.621/2.782；P2 可改为“上段的 2.621×/2.782×”，把版面留给 A3/A2 的增量，减少数字重复。

### P2（四臂分解段，第 146 行）

1. **首句改成结果结论**，不要用“四臂比较是整篇论文的因果证据”这种元话：**“收益的主要来源不是 kernel 算术：A1/A2 只到 1.06–1.13×，而 A2→A3 的 graph 回放单独给出 2.328×/2.468×。”**
2. **必须加 arena 披露**（见 2.1）：**“四个执行臂都运行在固定地址 arena 上；A0→A1→A2 只改变 kernel，A2→A3 只增加 graph 捕获。”** 这是本节最重要的一句，没有它，读者会以为 A0 是原始 eager、A3 才引入 state ownership。
3. 把“A3 加入 graph 回放后达到 2.621× 与 2.782×”改为 **“A3 在 A2 的同一 arena/kernel 路径上只增加 graph 捕获与回放，达到 2.621×/2.782×”**，强调 A2→A3 的唯一差异。
4. 加乘法恒等式，证明分解闭合、不是数字堆砌：**“两条链相乘：1.126×2.328=2.621，1.127×2.468=2.782。”** 这是把四臂从“表格”变成“因果链”的最直接写法。
5. 把“总增益……只能来自 state ownership 改造与 graph 回放的组合”改为：**“在本文设计中，总增益来自 kernel 融合与 graph 回放；state ownership 是 graph 回放的前提，但 A0 已使用同一 arena，因此本消融不单独估计 state ownership 的贡献。”** 这是必须修的因果句。
6. 把“四臂比较是整篇论文的因果证据”改为 **“四臂比较是本文区分 kernel 融合与 graph 回放的关键证据”**；“整篇论文”范围过大。
7. **段末改成点题句**：**“A1/A2 的上限只有 1.13×，因此 2.62–2.78× 不能被解释为 kernel 更快；它来自固定地址运行时上的 graph 回放。”** 现在段末“表 2 给出分解，常规中位数敏感性见正文而非另设表格”是排版元话，不是结果句。
8. 若保留“常规中位数敏感性”，改为 **“以逐 seed 比值中位数计的敏感性同向（见 P1），结论不变”**，并删掉“见正文而非另设表格”；不要把 2.605/2.745 在 P1、P2 重复两遍。
9. 在 A3/A2 数字后注明 **“相对 A2 的逐 seed 配对比值几何平均；不是用表 2 的 ms/token 中位数相除”**，与表 2 表注一致。

### P3（正确性段，第 161 行）

1. **保留首句**“图路径不是数值捷径”，这是合格的 claim-first 开头。
2. **修正 1/50 句**（见 2.2）：GDN baseline 1/50（20266841）、fused eager 0/50；Kestrel baseline 与 fused eager 各 1/50（20266448）。
3. **表 3 加一行“fused eager 分歧”**（GDN 0/50；Kestrel 1/50，seed 20266448），或从正文删掉 fused eager，只保留 baseline；两者必须一致。
4. 全状态句加参照臂：**“以 A2（fused-conv eager）为参照，比较步骤 1、2、4、8、16 的完整 logits、完整 S 与完整卷积历史……”** 现在读者不知道 full-state 是跟谁比；JSON 的 `comparison` 明确是 `graph_fused_conv vs fused_conv_eager`。
5. “最大相对 L2 误差为 0.0”建议写成 **“rel-L2 = 0（张量相等）”**，比“0.0”更像一个可核对的事实；若担心“逐位”过强，可写“rel-L2 = 0.0（在打印精度内）”。
6. “每个检查点的 200 个执行臂行”改为 **“每个检查点 50 个 seed × 4 个 arm = 200 行”**；否则“200/200”容易被误读为 200 个 seed。
7. 把 200/200 与 1,658 MiB 从正文移到表 3（或只保留一处）。当前 P3 在一段内出现 50/50、1/50、seed 号、5/5、五个 step、0.0、200/200、1,658，数字密度过高，且 1,658 在 Method、表 1、表 3、P3 出现四次。
8. 段末在“因此速度来自执行方式，而不是数值捷径”后补边界：**“这是相对 A2 的路径等价性，不是相对原始 eager 的普适正确性；质量非劣性未建立。”** Limitations 已有类似句，但 Results 先说清可避免过度解读。
9. 末句“如果 graph 只是跳过计算……”很好，保留；它正是“排除了什么解释”的句子。

### P4（跨 checkpoint 段，第 175 行）

1. 首句“两个检查点是相互独立的证据”改为 **“两个独立权重 pin 复现了同一分解，而不是一个合并样本”**。两者同架构、同协议、同 GPU，只是权重/训练数据不同；“independent evidence”容易被读成独立实现或独立架构。
2. 保留“不同 checkpoint 哈希、不同 seed、不同初始 state 哈希、不同嵌入配置”；这些都能在 JSON/协议中核到（GDN state SHA `9e40d162…`，Kestrel `11f828dc…`）。
3. “Kestrel 使用绑定嵌入，需要复制映射”建议精确为 **“Kestrel 的绑定嵌入需要 lm_head 的 tied-copy 映射”**，与 `TIED_COPY` 的实现对应。
4. “state ownership 的收益不是某一个 checkpoint 的偶然”改为 **“graph 回放在固定地址运行时上的收益不是某一个 checkpoint 的偶然”**，与 2.1 的因果修正一致。
5. 段末“两个独立 pin 的权重上复现了同一分解”可以保留，但建议加半句 **“这是权重级复现，不是架构级泛化”**；下一句已经说“不能作为跨架构通用性”，合在一起更顺。
6. “二者都超过 1.2× 门槛”可补证据“CI 下界 2.594/2.748”，但 P1 已有；若嫌重复，可写“二者的 CI 下界都远高于 1.2×”。
7. 不建议在这里引入第三个 checkpoint 或 E4；当前“两个同家族 D=256、单 GPU、不平均”的边界是干净的。
8. P4 的“二者都超过 1.2× 门槛”只说了 gate 的一个条件；gate JSON 的 `rule` 是“CI lower > 1.2 **AND** 50/50 **AND** 5/5 **AND** health”的合取。建议改为 **“两个 gate 均为 `SYSTEM_GATE_SUPPORTED`（CI 下界、50/50、5/5 与 health 全部满足）”**；同时把第 4 节“正确性与全状态检查是独立条件”改为“同一预注册 gate 的并列条件”，避免读者以为 gate 只看 1.2×。

### P5（E36 探索性请求段，第 177 行）

1. **首句改成结果结论**：**“完整请求只获得 1.007–1.386×：prefill 稀释了 decode 收益，并指出下一个瓶颈。”** 现在“展示了……也指出了……”是功能描述，不是结果 claim。
2. “每个单元只有一次测量”改为 **“表 4 的每个单元是一次测量”**，把范围限定在表 4；Kestrel L128 实际上还有更早的 `kestrel_real_request_20261209_052459.json` 与 `v2` 两次运行，审稿人若查到会追问“为什么只报一次”，限定范围更稳。
3. **修正 prefill 数字**（见 2.3）：**“L=128 约 4.2–4.3 s，L=512 约 16.9–17.3 s，L=1024 约 33.9–34.1 s。”** 删掉 16.3。
4. “16 token 响应的解码节省只有不足一秒”改为 **“16 token 仅节省 0.25–0.30 s”**；这比“不足一秒”更精确，也更能解释为什么 prefill 主导。
5. **补全 tensor_ms 边界**：在正文或表 4 注中写 **“tensor_ms 是 prompt 张量化与首次 CUDA 上下文初始化的时间（约 0.6–1.3 s，一次性）；加回方式是在 eager 与 graph 两侧同时加入同一 tensor_ms，因此加回列是保守下界。”** 当前“张量暂存项”太模糊，读者无法复现 1.386→1.349。
6. **补全请求总时间的排除项**：当前只说不含 tensor_ms，实际上还不含分词器加载（70–98 ms）、模型加载（约 5 s）、图捕获（20–25 ms）。建议写 **“请求总时间 = 分词 + prefill + decode；不含分词器加载、模型加载、图捕获与 tensor_ms”**；Limitations 的“不含张量暂存与分词加载”也要同步改成“不含分词器加载、张量暂存、模型加载与图捕获”。
7. 若空间允许，补一句冷启动边界：**“把模型加载与图捕获计入后，冷启动比值为 1.006–1.198×”**（E36 的 `graph_cold_speedup`）。这会让“不是端到端吞吐”的边界更完整，也防止审稿人问“为什么不算模型加载”。
8. “两个检查点的趋势一致”改为 **“两个检查点的描述性趋势相同（n=1/cell，无 CI）”**；n=1 时“一致”容易被读成统计复现。
9. “所有比值仍大于 1.0”改为 **“最低仍为 1.007×”**；1.007 与 1.0 的差别很重要，精确写更稳。
10. 段末“这并不否定 decode 的贡献；它说明下一项必须优化的是 prefill”是很好的点题句，保留。可再加半句 **“prefill 占请求总时间约 91–99%”**，把“稀释”量化。

---

## 4. 表格修改建议

### 表 1（第 131–140 行，第 4 节）

1. **峰值 1,658 MiB 加协议限定**：改为“确认实验（16-token 解码）峰值分配”，并在表注写“E36 请求实验因更长 prefill 达 1,681–1,860 MiB”。否则表 1/表 3 的 1,658 与 E36 的 1,860 会被认为矛盾。
2. 参数量 3.8068 亿与日志 `number of parameters: 380.68M` 一致；但 checkpoint 的 numel 并不相同（Kestrel 366.76M、GDN 399.53M，与 tied embedding 和适配器映射有关）。建议表注写“运行时模块计数”，避免读者用文件大小反推。
3. 如果表 1 已列峰值，表 3 可删除“峰值分配”行，避免同一数字在 Method、表 1、表 3、P3 出现四次。

### 表 2（第 148–159 行）

1. **表注加例外**：现在写“加速比为相对 A0 的逐 seed 配对比值几何平均”，但 A3/A2 行是相对 A2。改为“除 A3 相对 A2 行外，加速比相对 A0；A3/A2 行相对 A2”。
2. **定义 ms/token**：加“ms/token 为 50 个 seed 的种子级 TPOT 中位数；加速比为逐 seed 配对比值几何平均，故列间相除不必等于加速比”。这直接解决 25.92/22.85=1.134 vs 1.126 的可见不一致。
3. 在表注或 Baseline 段写“A0–A3 均在固定地址 arena 上运行；A0→A1→A2 只改变 kernel，A2→A3 只增加 graph 捕获”。这是表 2 最重要的缺失上下文。
4. A3/A2 行可加“graph 回放增量”而不是只写“A3 相对 A2”，让读者一眼看出这是纯净增量。
5. 不建议在表中加入 2.605/2.745 的 median sensitivity；正文已有，表 2 保持五行更干净。但若正文删掉，可加一行“median sensitivity”。

### 表 3（第 163–173 行）

1. **加 fused eager 分歧行**：GDN 0/50；Kestrel 1/50（seed 20266448）。或从 P3 删掉 fused eager；不能正文说“各有 1/50”、表里只有 baseline。
2. **全状态行加参照臂**：改为“全状态（Graph vs A2）步骤 1/2/4/8/16”，与 JSON 的 `comparison` 一致。
3. **200/200 加单位**：行名改为“健康 / 指针行（50 seed × 4 arm）”，避免被读成 200 个 seed。
4. 1,658 MiB 加“确认实验”限定；若表 1 已限定，可保留但不要重复解释。
5. 表注可补一句“Graph-vs-A2 的 50/50 是 token、逐层状态摘要与首 logit SHA；全张量相等仅来自 5-seed full-state”，把“摘要 vs 全张量”的边界写进表注，而不只放在正文。

### 表 4（第 179–188 行）

1. **表注解释加回公式**：写“加回值 = (eager_request + tensor_ms) / (graph_request + tensor_ms)；tensor_ms 为 prompt 张量化/首次 CUDA 上下文初始化（约 0.6–1.3 s，一次性）”。当前“斜线前后分别为报告值 / 加回记录的张量暂存项后的值”不足以复现 1.386→1.349。
2. 表注补“请求总时间不含分词器加载、模型加载、图捕获与 tensor_ms；冷启动比值更低（1.006–1.198×）”。若嫌长，至少写“模型加载与图捕获不计入”。
3. 表注已写“每个单元一次测量，无提示级 CI”，很好；可再加“同一文本来源（`PAPER_DRAFT.md`）”，让单文本边界更清楚。
4. 若表 4 保留 12 个 cell，建议在表注写“L 为提示长度，N 为生成 token 数；每个 cell 一次测量”，避免读者把 L/N 搞反。

---

## 5. 风格检查（对照 `ACL_100_WRITING_STYLE.md` §6.5/§9.4）

| 段落 | 结论先行 | 证据 | 排除了什么解释 | 点题句 | 判定 |
|---|---|---|---|---|---|
| P1 主结果 | ✅ “改善了解码 TPOT” | ✅ CI、绝对 TPOT、median | ❌ 只给“不含 prefill/加载”的边界，未给“排除噪声/偶然”的句子 | ❌ 段末是边界句 | 需小修 |
| P2 四臂 | ⚠️ 首句是“这是因果证据”，不是结果 | ✅ A1/A2/A3 + A3/A2 | ✅ 排除 kernel-only | ❌ 段末是“表 2 见正文” | 需中修 |
| P3 正确性 | ✅ “不是数值捷径” | ✅ 50/50、1/50、5/5、200/200 | ✅ 排除“跳过计算” | ✅ 末句 | 1/50 需修 |
| P4 跨 checkpoint | ⚠️ “独立证据”是方法声明 | ✅ 哈希/seed/state/embedding | ✅ 排除“单 checkpoint 偶然” | ✅ 末句 | 首句需改 |
| P5 E36 | ⚠️ “展示了……也指出了”是功能描述 | ✅ 范围、趋势、prefill | ✅ 排除“decode 收益是假的” | ✅ 末句 | 首句/数字需修 |

---

## 6. 优先级与 PASS 条件

**P0（必须修，否则不能 PASS）**

1. 在 §4 Baseline 和 §5 P2 明确“四个 arm 都在同一 arena 上；A3 只增加 graph”；把“state ownership + graph 的组合”改为“kernel 融合 × graph 回放；state ownership 是前提，不是被单独估计的因子”。
2. 修正 1/50：GDN fused eager 0/50；Kestrel baseline 与 fused eager 各 1/50（20266448）；表 3 同步。
3. 修正 E36 prefill：16.3 → 16.9–17.3 s（4.2 可顺手改为 4.2–4.3 s，属精度改进而非硬错误）。

**P1（强烈建议，影响可审性）**

4. 表 2 表注加 A3/A2 例外 + ms/token 定义。
5. 表 3 全状态加“Graph vs A2”；200/200 加“50×4”。
6. 1,658 MiB 加“确认实验”限定，并与 E36 的 1,681–1,860 划清边界。
7. P5 补全 tensor_ms 定义、模型加载/图捕获排除项与冷启动边界。

**P2（文风/一致性）**

8. P1 补“排除噪声”句与点题句；P2 首句改成结果句、段末改成点题句；P4 首句改成“两个独立权重 pin”；P5 首句改成结果句。
9. 统一“A2 / fused-conv eager / Graph”的称呼；表 3 与正文用同一套。
10. 减少 1,658 的重复（Method、表 1、表 3、P3 四处）；P2 不重复 P1 的 2.621/2.782，用“上段”。
11. 英文稿 `paper-new/main.tex` 有同样的 1/50、16.3、A3/A2 表注问题，中文修完后需同步，否则两稿会再次分叉。
12. 证据文档 `submission/artifacts/E36_REAL_REQUEST_EVIDENCE.md` 的状态写的是“not a paper claim”，而论文现在把 E36 放进表 4；建议把文档状态改为“exploratory case study, reported as such”，否则 traceability 审稿会追问“为什么 not a paper claim 又进论文”。

---

## 7. 证据路径

- GDN confirmatory：`triadic-gdn-inference/results/phase_iii/gdn340m_confirmatory_v6_50seed_20261209_030655.json`
- Kestrel confirmatory：`triadic-gdn-inference/results/phase_iii/kestrel_confirmatory_50seed_20261209_034848.json`
- GDN full-state：`triadic-gdn-inference/results/phase_iii/gdn340m_full_state_v6_20261209_031353.json`
- Kestrel full-state：`triadic-gdn-inference/results/phase_iii/kestrel_full_state_wp5_20261209_035538.json`
- GDN gate：`triadic-gdn-inference/results/phase_iii/gdn340m_gate_v6_20261209_031444.json`
- Kestrel gate：`triadic-gdn-inference/results/phase_iii/kestrel_gate_20261209_035626.json`
- E36：`triadic-gdn-inference/results/phase_iii/{gdn340m,kestrel}_real_request_L{128,512,1024}_20261209_052*.json`
- 四臂实现：`triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py`（第 83 行统一 `GDN340MArenaSession`）
- Arena 实现：`triadic-gdn-inference/src/models/gdn340m_arena.py`（第 37–41、77–91、117–135 行）
- E36 证据文档：`submission/artifacts/E36_REAL_REQUEST_EVIDENCE.md`
- 协议：`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V6.md`、`PHASE_III_KESTREL_PROTOCOL.md`

---

**最终判定：REVISE。** 数字基础是扎实的；把 arena 共同前提说清、把 1/50 与 16.3 改对、把 P1/P2 的结论句和点题句补齐，这一节就可以从“表格解释”变成“因果链”。
