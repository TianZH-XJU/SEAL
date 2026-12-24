> **NP UPDATE 2026-12-08 (P6-v4): SUPERSEDED.** This document predates E28/E29/P6. Its graph-correctness conclusion is RETRACTED; see EXPERIMENT_LOG.md E28/E29, RESEARCH_STATUS.md section 16, and reviews/np_e28_plan_20261208.md. Do not cite sections 1.1/4/7 as current.

﻿# SUPERSEDED - see FINAL_STATUS.md / EXPERIMENT_LOG.md E29 (2026-12-08)

> This document reflects the state at commit 3c93b6c before the E28/E29 closure. It is retained for history. Current state: E28 retracted the E27 graph-correctness FAIL (two protocol bugs); P3 50-seed exact 5.395x; P4 fused conv 2.93x kernel; P5 three-arm 1.044/1.115x; P6-v4 confirmatory runtime 4.838x decode TPOT [4.647, 5.024], gate SYSTEM_GATE_SUPPORTED pending five-role sign-off; v4 complete 2026-12-08T00:15:52Z.

---

# SEAL 项目当前研究状态与阶段性结论（2026-12-08）

> **基线核验**：仓库 `D:\experiment-tzh`，当前 `main` 分支 `HEAD` 为 `3c93b6c`（工作区干净）。  
> **定位说明**：本文档基于截至 `2026-12-08` 的代码、实验输出与五角色审计记录，对项目当前真实状态进行核查，并将下一阶段的研究主线整理为可直接用于内部对齐与论文撰写的学术表述。Phase I 冻结数据与历史基线仍以 [EXPERIMENT_LOG.md](file:///D:/experiment-tzh/EXPERIMENT_LOG.md)、[PAPER_DRAFT.md](file:///D:/experiment-tzh/PAPER_DRAFT.md) 及 `triadic-gdn-inference/results/` 中原始 JSON 为事实源；本文档不覆写历史冻结记录，也不自动授权新的 GPU 全量实验。

---

## 一、当前状态核查摘要

### 1.1 总体判断

截至 `3c93b6c`，项目已完成 Phase I 的瓶颈归因与跨模型边界检验，并完成了 Phase II 的静态状态设计（P1）、CUDA Graph 捕获可行性检查（P2）以及 E27/P3 公平协议复测（v1 与 v2 关闭轮）。当前最核心的状态边界如下：

1. **Phase I 结论稳固**：算子级融合优化有效，但端到端模型 decode 收益受制于主机侧提交/调度开销与权重流式读取结构，1.2× 系统门槛未获支持（`GATE_12X_NOT_SUPPORTED`）。
2. **Phase II CUDA Graph 尚未形成有效加速结论**：旧版 E27（50 seeds，几何均值 5.477×）因输出读取与状态对齐校验存在缺陷，不能作为已验证的加速证据；修复对齐逻辑后的 v2 复测（`p3_fixed_alignment_20261206_044935`，5 seeds）在 SM86 上仍出现 5/5 数值一致性不通过（`GRAPH_REPLAY_CORRECTNESS_FAIL`）。
3. **根因尚未实证锁定**：目前关于 `torch.compile(flex_attention)`、state mutation 或 SM86 Triton/Graph 兼容性的解释仍属待验证假设，需要通过独立消融实验进行原因隔离。

### 1.2 现有文档与审计记录的核查差异

在核对代码、原始 JSON 结果与现有状态文档后，发现以下不一致之处需要在后续文档维护中修正或保持清醒区分：

| 检查对象 | 核查发现 | 实际事实源 |
|---|---|---|
| [RESEARCH_STATUS.md](file:///D:/experiment-tzh/RESEARCH_STATUS.md) | 头部仍标注 `2026-12-05` 与基线 `8639bc0`；§7.5 仍将 P2 标为 `PENDING`；§9 仍保留 Phase I 早期“只执行 Gate A”旧指引，且存在多处 UTF-8 乱码字符（``）。 | 当前 `HEAD` 为 `3c93b6c`；P2 已于 2026-12-04 完成（[p2_full_20261204_205406.json](file:///D:/experiment-tzh/triadic-gdn-inference/results/phase_ii/p2_full/p2_full_20261204_205406.json)，3/3 seeds PASS）。 |
| E27 v2 `rel_l2` 数值区间 | [ca_e27_closure_v2_20261206.md](file:///D:/experiment-tzh/reviews/ca_e27_closure_v2_20261206.md)、[ea_e27_closure_v2_20261206.md](file:///D:/experiment-tzh/reviews/ea_e27_closure_v2_20261206.md)、[da_e27_closure_v2_20261206.md](file:///D:/experiment-tzh/reviews/da_e27_closure_v2_20261206.md) 与 [RESEARCH_STATUS.md](file:///D:/experiment-tzh/RESEARCH_STATUS.md) §7.5 均写作 `0.19–1.63`（疑沿用了 v1 的下界 `0.192`）。 | [p3_fixed_alignment_20261206_044935](file:///D:/experiment-tzh/triadic-gdn-inference/results/phase_ii/p3_tpot/p3_fixed_alignment_20261206_044935/) 5 个 JSON 文件的实测 `logit_rel_l2` 分别为 `1.633`、`0.583`、`0.608`、`0.444`、`1.330`，实际区间为 **0.444–1.633**。 |
| [EXPERIMENT_LOG.md](file:///D:/experiment-tzh/EXPERIMENT_LOG.md) E27 条目 | 文末仍引用 `2-seed smoke test` 与 v1 目录 `p3_graph_vs_eager_20261205_144546/`，尚未同步至 v2 目录。 | v2 审计已针对 `p3_fixed_alignment_20261206_044935/`（5 seeds）完成，代码对齐修复已在 [p3_tpot_subprocess.py](file:///D:/experiment-tzh/triadic-gdn-inference/scripts/p3_tpot_subprocess.py) 落地。 |
| [submission/README.md](file:///D:/experiment-tzh/submission/README.md) 与 [submission/paper/main.tex](file:///D:/experiment-tzh/submission/paper/main.tex) | `submission/README.md` 版本停留在 `v1.4 (6034e08)`，Key Claims 表中仍残留旧的 `CUDA Graph TPOT reduction | 5.47x` 行；`main.tex` 第 171 行存在 Markdown 语法 `**three**`；此外按 [np_e27_closure_v2_20261206.md](file:///D:/experiment-tzh/reviews/np_e27_closure_v2_20261206.md)，`ACL-READY` 状态当前为 `CONDITIONAL PASS`，尚待根因消融与最终 PDF 重编译。 | `main.tex` 正文 T9 已更新为 `GRAPH_REPLAY_CORRECTNESS_FAIL`，但需清理格式瑕疵并补齐消融与重编译。 |

---

## 二、研究主线重新界定

在消费级 GPU（RTX 3050 Ti Laptop，4 GB，SM86）上，限制 recurrent-state 语言模型 decode 延迟的关键并不只是单个 recurrent kernel 的计算速度，而是主机侧调度与提交开销、细粒度 kernel 启动序列、权重访存带宽以及状态生命周期管理的共同作用。将运行期调度优化（例如静态状态管理与 CUDA Graph replay）引入 decode 路径是一条合理的系统研究方向，但任何性能收益都必须以严格的状态等价性与数值一致性验证为前提。

按当前证据链，本研究不以“通过 CUDA Graph 获得了 5.477× 加速”作为核心论断，而应表述为一项关于瓶颈归因与受约束运行期优化的系统研究：

> 我们系统分析了资源受限 GPU 上 recurrent-state 语言模型 decode 阶段的性能瓶颈，证明孤立的算子级融合优化难以突破主机调度与权重流式访存造成的端到端上限；在此基础上，我们进一步探索了面向静态状态管理的运行期执行重构与选择性算子融合，并表明诸如 CUDA Graph 等运行期优化的收益评估必须与状态等价性、执行路径一致性及模型结构适用边界联合验证。

这一表述在逻辑上分为三个层次：已获充分实验支撑的瓶颈定位结论、处于严谨验证闭环中的运行期假设，以及尚待补充证据的选择性执行优化。

---

## 三、已确立的实证结论：瓶颈定位与收益稀释机制

Phase I 的实验已经为后续工作提供了明确且经审计确认的定量基础。

1. **算子级收益真实存在，但模型级转化率极低**：在 E6 算子微基准中，single-read fused recurrent decode kernel 相比对齐的 two-pass Triton 基线实现了 **1.809×** 加速（p50 由 `101.888 µs` 降至 `56.320 µs`，state 全局内存往返由 6 MiB 降至 4 MiB，launch 次数由 2 降至 1，寄存器溢出为 0）。然而，在 E4 模型（383M/400M Triadic GDN）的 E7 端到端测量中，decode TPOT 仅由 `158.710 ms` 降至 `153.691 ms`（L128，**1.032653×**）及由 `158.335 ms` 降至 `154.265 ms`（L512，**1.026383×**）。T4 独立配对统计（$n=50$）同样未支持 1.2× 系统门槛（L128 几何均值 `1.0856`，95% CI `[1.0255, 1.1577]`；L512 几何均值 `1.0249`，CI `[0.9779, 1.0823]`，均判定为 `GATE_12X_NOT_SUPPORTED`）。
2. **Amdahl 上限与三层稀释解释了收益损失**：E13 正式归因表明，recurrent 命名核仅占 two-pass TPOT 的 **4.0–4.3%**（kernel window 内占 5.2–5.7%）。按该占比计算，即使 1.809× 算子加速全部兑现，端到端理论上限也仅为 **1.018–1.026×**；即使将该算子无限加速，端到端上限仍只有 **1.041–1.060×**，恰好覆盖 E7 实测区间。
3. **两级真实瓶颈主导 decode 延迟**：E14 trace census 与无插桩直测 OPT-3 共同表明，单步 decode 包含约 **1,347–1,371** 个 kernel（其中 conv 336、out-norm 336、gate 264 三条小核链合计 936 次启动，中位耗时 8.7–11.7 µs），主机侧 launch/dispatch 开销占 TPOT 的下界为 **45.0–52.2%**（OPT-3 联合裁定 8/8 `LAUNCH_BOUND_CONFIRMED_JOINT`，$D = A_{\text{step}}/G_{\text{ub}} = 1.864\text{–}2.110$）。在 GPU 侧执行时间中，GEMV/GEMM 权重流式计算家族占 **75.0–77.6%**（MLP 42.5–45.2%，o/gate 16.5–17.8%，qkv 14.7–15.9%），且理论带宽下限（766.1 MB/token @ 192 GB/s ≈ 3.99 ms）与实测 TPOT（153.7–158.7 ms）之间存在 **38.5–39.8×** 的差距。

上述结果表明，在该硬件与工作负载条件下，decode 性能受限并非源于单个 recurrent kernel 的计算效率，而是由大量细粒度算子启动、CPU 提交开销以及模型结构决定的权重读取模式共同主导。

---

## 四、运行期优化假设与当前验证状态

基于 Phase I 的归因结论，Phase II 转向减少动态分配与主机提交开销：通过 `StaticStateArena` 固定 recurrent state 与卷积历史缓冲区的内存地址（P1），尝试以 graph-safe 的执行路径捕获并回放单步 decode（P2/P3），并在必要时对短小 kernel 链实施选择性融合（P4）。

目前围绕 CUDA Graph 的三组证据必须严格区分其可证明的边界：

| 证据来源 | 实测结果 | 可支持的结论 | 不可外推的结论 |
|---|---|---|---|
| **P2 全量检查**<br>（[p2_full_20261204_205406.json](file:///D:/experiment-tzh/triadic-gdn-inference/results/phase_ii/p2_full/p2_full_20261204_205406.json)） | 3/3 seeds（`20261202–20261204`）捕获成功，200 步 replay 状态全部有限，校验 `logit_rel_l2 = 0.0` | 在特定测试配置与 P2 校验流程下，静态状态地址可满足 Graph capture 与多步 replay 的结构可行性 | 不能证明所有模型、所有注意力路径及独立实例对齐条件下均保持数值等价 |
| **E27 旧版 50-seed 批次**<br>（[p3_tpot_20261204_231656.json](file:///D:/experiment-tzh/triadic-gdn-inference/results/phase_ii/p3_tpot/p3_tpot_20261204_231656.json)） | 50/50 PASS，GPU 计时比值几何均值 **5.477×**（CI `[5.400, 5.559]`） | 旧协议下记录到的局部计时比值，保留用于审计透明度 | 因输出读取与状态对齐校验缺陷，**不构成**有效的 Graph replay 加速证据 |
| **E27 关闭轮 v1 / v2**<br>（[p3_graph_vs_eager_20261205_144546](file:///D:/experiment-tzh/triadic-gdn-inference/results/phase_ii/p3_tpot/p3_graph_vs_eager_20261205_144546/)；[p3_fixed_alignment_20261206_044935](file:///D:/experiment-tzh/triadic-gdn-inference/results/phase_ii/p3_tpot/p3_fixed_alignment_20261206_044935/)） | v1（修复输出读取）：5/5 FAIL（`logit_rel_l2` `0.192–0.555`）；v2（修复状态对齐，独立实例对比同一 decode 步）：5/5 FAIL（`logit_rel_l2` `0.444–1.633`） | 在当前 SM86 capture-safe 实现下，Graph replay 与 eager 基线在首步 decode 即存在系统性输出偏差（`GRAPH_REPLAY_CORRECTNESS_FAIL`） | 尚不足以断言 SM86 硬件上的 CUDA Graph 本身必然数值错误，亦未证实具体故障模块为 `flex_attention` |

因此，当前阶段并未推翻“主机调度开销限制 decode”的系统诊断，而是将 CUDA Graph 评估从单一计时比对推进至“先建立严格的状态等价与正确性闭环，再确认运行期收益”的验证阶段。

---

## 五、跨模型边界证据的保留与界定

在已有四组同架构族（GatedDeltaNet / Triadic GDN）checkpoint 的检验中，瓶颈结构呈现出明确的结构依赖性（[cross_model_replication_summary.json](file:///D:/experiment-tzh/triadic-gdn-inference/results/end_to_end/cross_model_replication_summary.json)）：

- `E4`（Triadic E=4）、`gdn340m`（GDN E=1）与 `Kestrel`（`irodkin/GDN-340M-Kestrel`，tied embeddings）均满足预注册复现标准（$D > 1.5$），被归类为 `CROSS_MODEL_REPLICATED`（3/4）。
- 1.3B 社区模型（`linear-moe-hub/Gated-Deltanet-1.3B`）虽通过正确性验收、NLL 门槛（`2.523 << 9.5`）及 LAMBADA 质量基线检查（$n=200$，准确率 `0.705`，`NON_FLOOR`；CPU-only 评测，未测跨模式差异），但在瓶颈复现探测中未达到 $D > 1.5$ 门槛：
  - `fused`：$D = 1.051$，`top2_kernel_share = 92.6%`（[opt_g1_replication_v2_1300m.json](file:///D:/experiment-tzh/triadic-gdn-inference/results/end_to_end/opt_g1_replication_v2_1300m.json)）
  - `two_pass`：$D = 1.039$，`top2_kernel_share = 92.4%`（[opt_g1_replication_v2_1300m_two_pass.json](file:///D:/experiment-tzh/triadic-gdn-inference/results/end_to_end/opt_g1_replication_v2_1300m_two_pass.json)）
  - `official`：$D = 0.997$，`top2_kernel_share = 92.1%`（[opt_g1_replication_v2_1300m_official.json](file:///D:/experiment-tzh/triadic-gdn-inference/results/end_to_end/opt_g1_replication_v2_1300m_official.json)）

这一反例说明，launch-bound 与权重流式占比并非固定常数，而是随模型规模与实际执行结构发生变化；不同 checkpoint 不能混为一谈，也不能假设单一运行期优化对所有 recurrent decode 模型均等有效。同时需明确，1.3B 的探测结果仅标定了瓶颈分布的适用边界，并不构成对任何新优化方案的验证。

---

## 六、目标贡献结构与下一阶段实验路线

### 6.1 拟建立的三部分贡献框架

围绕上述实证逻辑，后续工作拟按以下因果顺序组织贡献，而非并行堆砌孤立技巧：

1. **瓶颈量化归因（已有较强证据）**：通过预注册归因协议、Amdahl 分析、kernel census 与无插桩直测，定量解释算子级加速与端到端 TPOT 之间的落差，界定主机调度与权重流式访存两级约束。
2. **状态感知与正确性闭环的运行期执行（正在验证）**：针对 recurrent-state decode 设计固定地址状态管理与 graph-safe 执行路径，并将状态一致性、首步与长程 replay 数值等价性作为性能测量的前置门控。
3. **基于瓶颈的选择性执行优化（待实验支持）**：依据 E14 识别出的高启动频率短依赖链（conv/out-norm/gate）开展选择性融合，并在独立消融下区分 Graph replay 与算子链融合各自的边际贡献及交互效应。

### 6.2 近期实验优先级

建议下一阶段将 **Graph 正确性闭环与隔离定位** 和 **Direction B（短依赖链融合）静态与原型准备** 并行推进，避免研究进度被单一技术路径阻塞：

1. **建立最小化 Graph 正确性对照**：锁定同一 checkpoint、同一输入 token、同一 prefill 后状态以及同一 decode 步，先以小规模 smoke 排除状态偏移与异步读取污染。
2. **分支一——若正确性校验通过**：采用随机化 AB/BA 独立配对方案重新采集确认性 TPOT 样本；旧 E27 50-seed 数据仅保留作历史问题记录，不并入新确认性统计。
3. **分支二——若正确性校验仍失败**：执行受控隔离消融，逐项排查 state mutation 语义、capture-safe patch、attention kernel（禁用 `torch.compile` 或替换实现）、CUDA stream 行为及 replay 输出读取/同步时机，在实验证据确认前不预先归因于单一组件。
4. **并行推进 Direction B**：在不修改现有冻结资产的前提下，先完成候选短依赖链（conv 或 gate 链）的静态依赖分析、CPU/小规模正确性原型与寄存器/occupancy 风险评估，再依据五角色审批流程决定是否开展 GPU 配对测量。
5. **跨模型适用边界收口**：在完成上述验证后，对不同规模与结构（含 340M/E4 类 launch-bound 结构与 1.3B 类非 launch-bound 结构）分别报告优化收益、失效条件与适用边界，仅在出现新证据支持时再评估 Direction C（GEMV/权重量化）。

### 6.3 可成立的研究产出标准

本研究不预设必须获得某一固定倍数的端到端加速才算成功。只要在严格受控的测量闭环下做到以下几点，即可形成完整且可信的系统研究结论：（1）清晰区分 host-bound 与 GPU execution-bound 成本；（2）在正确性成立的条件下定量刻画 state-aware runtime 与 selective fusion 的独立收益及交互效应，或在 Graph replay 确实受限于特定 SM86 语义/驱动条件时给出经过隔离验证的失效边界；（3）在多个同族模型上解释优化有效与失效的结构性原因。

## Current snapshot (2026-12-08, NP)

- P3: idle rerun `p3_tpot_20261207_222007.json`, 5.395x [5.313, 5.482], 50/50 exact.
- P5: v4/v5 three-way, 1.035x/1.114x (v4) and 1.044x/1.115x (v5); conv-only 1.068x.
- P6-v4 confirmatory: `p6_full_v4_20261208_081043.json`, 4.838x decode TPOT [4.647, 5.024], gate SYSTEM_GATE_SUPPORTED, 50/50 graph-vs-eager correctness; five-role sign-off pending.
- Authorization frozen 2026-12-08T00:10:33Z; v4 launched 00:10:43Z; seeds 20263702-51; v1/v2/v3 exploratory only.
- Boundary: Phase I operator 1.809x and model 1.026-1.033x remain paired; P6 ratio is not composed with them.
