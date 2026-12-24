# 相关论文与代码调研报告（模块 6）

- 日期：2026-11-26
- 范围：按 `CORE-THINKING.md` 已锁定主线（Triadic GDN 的精确 fused recurrent decode）做**背景与 novelty 边界核查**，不新增第二条研究主线。
- 环境：仅 Windows 11；网络核查使用 MCP `chrome-devtools`（核心论文，快照存档 `triadic-gdn-inference/results/research/arxiv_2609_36529_mcp_snapshot.txt`）与 arXiv abs 页面抓取（其余 9 篇论文）；本地核查使用已 vendored 源码。

## 证据分级

| 档位 | 定义 | 本报告中的条目 |
|---|---|---|
| 已读全文 | 完整阅读方法/实验/附录 | **6**（2026-11-30 起：核心 1 + 相关 5，见 §6 与 `LITERATURE_FULLTEXT_NOTES.md`；此前为无） |
| 已核实元数据/摘要 | 标题、作者、年份/版本、摘要已逐条核对 | 核心论文 1 篇 + 相关工作 9 篇（见下表，合计 10 篇） |
| 仅有检索线索 | 仅索引/摘要词，未核实 | ReplaySSM、SketchSSM、Q-Delta、GDN-2 之外的部分 2026 索引条目 |

> 本档位划分沿用 `CORE-THINKING.md` §12：只有第一档可以支撑关键数学推导与创新性判断。本报告用于界定“不能重复做什么”，不用于声称本项目创新。

## 1. 核心论文（已核实元数据/摘要）

**Triadic Linear Attention: Three-Dimensional Recurrent States for Long-Context Sequence Modeling**，arXiv:2609.36529v1，2026-09-29。
- 通过 MCP `chrome-devtools` 打开 `https://arxiv.org/abs/2609.36529` 并读取页面快照：标题、作者（Oliver Sieberling, Bharat Runwal, David Jin, Ryan Chin, Rameswar Panda, Yoon Kim）、摘要与提交日期均已核对。
- 摘要确认：三Key/Value 外积写入**三阶张量状态**、用两个 Query 收缩读取；E 维 second key 以两个投影换取 E 倍状态容量；兼容 data-dependent forgetting、delta rule 与 chunkwise-parallel training；用于 Gated DeltaNet 与 scalar-gated linear attention 时改善长上下文语言建模和 recall。
- **边界**：这是架构来源；本项目不声称发明 Triadic Linear Attention，也不声称首次提出高阶线性注意力。

## 2. 相关工作（均已核实 arXiv abs 元数据/摘要）

| 工作 | arXiv | 核实要点 | 对本项目的影响 |
|---|---|---|---|
| Gated Delta Networks: Improving Mamba2 with Delta Rule | 2412.06464（ICLR 2025 camera ready） | gated memory erasure + delta rule，已有并行训练算法 | 普通 Delta Rule chunkwise 化不可作为创新 |
| DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products | 2502.10297（v7，NeurIPS 2025） | 每 token 多步 Householder 乘积，diagonal+rank-nh 状态转移 | 不新开 DeltaProduct 主线 |
| Kimi Linear: An Expressive, Efficient Attention Architecture | 2510.26692（v2） | KDA 细粒度门控、DPLR 特化 chunkwise、开源 KDA kernel 与 vLLM 实现；报告 1M 上下文 6× decode 吞吐 | 通道级衰减/KDA kernel 已存在，不可包装为本项目新方法 |
| Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention | 2605.22791（v2，NeurIPS 2026） | 通道级 erase gate 与 write gate 解耦；chunkwise WY 与门控反向；RULER NIAH 结果 | 更新规则创新属于该论文，本项目只做 decode 算子 |
| Kalman Delta Networks: Uncertainty-aware Associative Memory | 2609.07816（v2） | 显式跟踪 memory uncertainty，Kalman gain；对角/各向同性近似、关联扫描 | 数学上很有价值，但无合适 100M–500M HF checkpoint，不作为主线 |
| Don't Read Everything: A Curvature-Conditioned Query for Linear Attention | 2606.01294（v2，EMNLP 2026 camera ready） | 用 key covariance 在**读侧**收缩 query；可组合 GLA/GDN，测到 4K–20K 长度外推与 LongBench | 读侧 covariance kernel 已有 NLP 贡献，不重复包装 |
| Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity | 2607.07386（v2） | 稀疏寻址的大显式记忆扩展 Gated DeltaNet 状态；isoFLOP 下 recall 提升 | 稀疏状态寻址已有官方实现，不重复 |
| Kaczmarz Linear Attention | 2605.08587 | 在线回归目标推出 key-norm 归一化步长 β_t=η_t/(‖k_t‖²+ε)，不改状态形状/chunkwise/kernel；0.4B 上 PPL 8.09 vs GDN 8.50，32K decode 2.1× | 简单 key-norm scaling 不可当创新 |
| Higher-order Linear Attention | 2510.27258（v3） | 二阶情形恒定状态、流式恒等式、因果掩码变体、associative scan 的 chunk-parallel，概述三阶及以上扩展 | **直接冲突风险**：不能声称“首次高阶线性注意力/首次 chunk-parallel” |

## 3. 代码覆盖核查（本地 vendored 源码）

| 代码 | 核查结果 |
|---|---|
| `third_party/flash-linear-attention/fla/ops/triadic_gdn/` | 仅 `chunk.py`、`chunk_bwd.py`、`chunk_fwd.py`、`naive.py`、`__init__.py`；对 `fused_recurrent` 的 grep 计数为 **0** → 官方 FLA 有 chunkwise 前反向与 reference recurrence，**无优化 Triadic GDN recurrent decode kernel**。 |
| `third_party/cute-triadic-gdn/README.md:8` | 明确 “Hopper (H100, sm90) and Blackwell (sm100/sm103, tested on B300)”；SM86 不在支持列表 → 官方 CuTe kernel 无法作为本项目 SM86 性能基线。 |
| `third_party/TriadicLinearAttention/model.py` | 作者自定义 GPT/GPTConfig/CausalConv/TriadicGDN，模型卡无 `AutoModelForCausalLM` 支持；本项目已按作者代码加载并做 FLA SM86 回退。 |
| 本项目 `src/kernels/triadic_decode_fused.py` | 唯一新增算子：single-read fused recurrent decode；已在 E4 上验证算子 1.809× 与状态字节下降，但**模型级 TPOT 仅 1.03×，系统门槛 FAIL/NO-GO 未翻转**。 |

## 4. 结论（与主线一致）

1. 已核实 10 篇论文（核心 1 + 相关 9）的元数据与摘要；**仍未读全文**，因此不据此声称数学创新或 ACL-ready。
2. 最需要规避的重复共 9 类：普通 Delta Rule chunkwise（GDN 2025）、Householder 多步状态转移（DeltaProduct）、KDA 通道门控与 kernel（Kimi Linear）、erase/write 解耦（GDN-2）、状态不确定性/Kalman gain（KDN）、读侧 covariance（CCQ）、稀疏寻址状态（SDM）、key-norm 步长（KLA）、高阶状态与 associative scan（HLA）。
3. FLA 的 Triadic GDN 目录确实**没有**优化 fused recurrent decode；作者 CuTe kernel 只支持 SM90/SM100/103。这支撑了本项目“SM86 上 fused decode 算子”的问题定位，但**不支撑端到端加速或 NLP 贡献**。
4. 未核实的 ReplaySSM、SketchSSM、Q-Delta 等仅保留为索引线索，不进入任何方法或结论。

## 5. 流程状态

- 本模块为文档调研，不修改任何 kernel/实验代码；CA/EA/DA 对本模块 N/A（无代码、无实验）。
- 计划监督（Plan Supervisor）需核对：是否与 `CORE-THINKING.md` §6–§11 一致、是否新增第二条主线、是否违反 NO-GO；结论记录于 `reviews/plan_supervisor_init.md`。

## 6. 档位更新（2026-11-30）

- **已读全文 0 → 6**：核心论文 Triadic Linear Attention（2609.36529）+ 相关工作 GDN（2412.06464）、Kimi Linear（2510.26692）、Higher-order LA（2510.27258）、KLA（2605.08587）、GDN-2（2605.22791）。
- 全文笔记：`LITERATURE_FULLTEXT_NOTES.md`（逐条含公式级溯源、方法/实验要点、对本项目 novelty 边界的含义；阅读方式=MCP chrome-devtools snapshot + 全文提取，快照存档在 opencode temp）。
- 综合定位：训练侧 kernel 赛道已饱和（不参与）；decode 侧既有工作为长上下文 KV-cache 收益（Kimi@1M、KLA@32K）与 GDN-2 附录解码内核存在性；**本项目占据的空白=短上下文消费级 GPU decode 阶段归因**。
- 仍为摘要级（4 篇）：DeltaProduct、KDN、CCQ、SDM——不用于数学推导判断，沿用 §2 原有边界。
- 本节为只读调研更新，未改 kernel/实验/冻结产物；永久边界不变。

## 7. b-2 补读完成（2026-12-01）

- **已读全文 6 → 10**：DeltaProduct（2502.10297）、KDN（2609.07816）、CCQ（2606.01294）、SDM（2607.07386）四篇全文级补读（webfetch 全文存档），FT-7…FT-10 笔记见 `LITERATURE_FULLTEXT_NOTES.md`。
- 定位结论更新：训练侧 kernel 赛道含 Householder-乘积/Möbius 扫描/PKM 稀疏寻址后更加饱和；decode 侧多一类"读侧修正"（CCQ）；**10 篇全文复核后本项目独占空白（短上下文消费级 GPU decode 阶段归因）仍成立——10 篇中无一做该分析。**
- 相关工作表 10 篇全部升至第一档（已读全文）；摘要级仅剩索引线索（ReplaySSM/SketchSSM/Q-Delta 等，未核实条目）。
- 本节为只读调研更新，未改 kernel/实验/冻结产物；永久边界不变。
