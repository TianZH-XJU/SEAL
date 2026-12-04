# 最新核心思想（2026-11-26）：Triadic GDN 的精确融合递推 Decode

> 本文件记录**新的暂定主线**，取代此前 SEAL-CSA / GOAL vNext 的默认研究方向。
> 旧项目的全部文件与失败结论已归档于 `archive/GOAL-vNext-2026-11-26/`；
> 其整体比较结果见 `archive/GOAL-vNext-2026-11-26/results/FINAL_STATUS.md`：
> 工程交付合规，但硬件减负与 ≥10% 系统加速均 FAIL，研究目标未达成。
>
> **本方向不是最终定题。** 必须先确认数学结构、已有 kernel 覆盖范围与可测量的 NLP 收益。

---

## 1. 方向修正：明确放弃什么

- **不再把 Mamba-3 GCA-Scan 当作默认主线**。
- **不把“实现一个更快的 Chunk Scan”当作创新**。
- 不再围绕普通 SSM affine scan 做变体。
- 不把已有工作的简单包装当作贡献，尤其包括：
  - 普通 Delta Rule 的 Chunkwise 并行化（Gated Delta Networks, ICLR 2025）；
  - DeltaProduct（arXiv:2502.10297）的 Householder product 状态追踪；
  - Kimi Linear / KDA 的通道级衰减（arXiv:2510.26692）；
  - Gated DeltaNet-2 的 Erase/Write 解耦（arXiv:2605.22791）；
  - Kaczmarz Linear Attention 的 Key-Norm 步长（arXiv:2605.08587）；
  - Curvature-Conditioned Query / Query Covariance 修正（arXiv:2606.01294）；
  - “首次提出高阶线性注意力”的说法（Higher-order Linear Attention, arXiv:2510.27258 已存在）。
- **不声称发明 Triadic Linear Attention**：该架构、三阶状态、第二 Key/Query、Delta Rule 与 Chunkwise GPU Kernel 均由原论文给出。

## 2. 暂定唯一主线与研究问题

**Triadic GDN（Triadic Gated DeltaNet，三阶线性注意力）的精确融合递推算子与面向 GPU Decode 的 Triton Kernel。**

研究问题（暂定）：

> *Can we derive an exact fused recurrent operator for Triadic Gated DeltaNet that jointly performs state decay, delta correction, state update and readout, without materializing the joint key/query tensors, and efficiently maps the operation to GPUs without Hopper-class hardware?*

贡献边界：

- 是**新的精确 Decode 算法 + 旧架构（SM86，如 RTX 3050 Ti）上的 Kernel 实现**；
- 不是新模型架构，不是普通 scan 变体，不是“再做一个 Triton kernel”；
- 当前判断 **不是 ACL-ready**（见第 11 节）。

## 3. 为什么选择 Triadic GDN：数学结构

核心论文：*Triadic Linear Attention: Three-Dimensional Recurrent States for Long-Context Sequence Modeling*，arXiv:2609.36529（2026）。

- 作者训练代码：`OliverSieberling/TriadicLinearAttention`
- 作者 GPU Kernel：`OliverSieberling/cute-triadic-gdn`

与普通线性注意力的区别：

- 普通 Linear Attention 用矩阵状态：
  `S_t = S_{t-1} + k_t v_t^T`
- Triadic 引入第二组 Key/Query：`k'_t, q'_t ∈ R^E`，状态扩为三阶张量：
  `S_t ∈ R^{E × d_k × d_v}`
- 写入为三向外积 `k'_t ⊗ k_t ⊗ v_t`，读取用 `q'_t ⊗ q_t`。
- `E=1` 退化为普通 Gated DeltaNet；论文给出 `E=8` 仅增加约 1.2% 非 Embedding 参数，却把状态容量扩大 8 倍。
- 每个状态 Slice 有**独立衰减门控**；Delta 残差需联合两个 Key 轴；Read/Write 都存在可利用的张量结构；`E` 在模型容量与算子成本之间形成明确权衡。

> 证据状态见第 12 节：arXiv 编号与标题已通过 Metis 核验；全文系统性阅读尚未完成，不能把索引摘要当作已核实的论文结论。

## 4. 实验模型候选与核验要求

### 4.1 早前 Delta-rule / Gated DeltaNet 家族候选（仍需逐个核实）

- `linear-moe-hub/Gated-Deltanet-340M`
- `m-a-p/340M-20B-GatedDeltaNet-pure-baseline`
- `puigde/gated-deltanet-360M-15B-slimpajama`
- `Idiap/gated-deltanet-nsa-0.4B-10B`

规模约 340M–400M，适合算子与小规模语言模型验证；但必须逐个核实配置、权重文件、训练方式、许可证与是否为真正的纯架构，**不能只根据 HF 标签判断**。

### 4.2 Triadic GDN 主候选（作者发布）

| 模型 | 参数量 | E | 用途 |
|---|---:|---:|---|
| `OliverSieberling/triadic-gdn-e4-400m-64k` | 约 383M | 4 | **主模型** |
| `OliverSieberling/triadic-gdn-e2-400m-64k` | 约 381.9M | 2 | 低状态容量对照 |
| `OliverSieberling/triadic-gdn-e8-400m-64k` | 约 385.4M | 8 | 高状态容量压力测试 |

主模型配置（待本地复核）：24 层、`d_model=1024`、8 Head、`second_key_dim=4`、Head Dim=128、上下文 65536、Llama-2 Tokenizer、HF 权重约 1.53GB；论文报告 20B FineWeb-Edu Token 预训练 + 约 2B Token 做 64K 长上下文扩展，模型卡给出 WikiText / PG19 / Recall / NIAH 结果。

加载注意事项：

- **不是普通 Transformers `AutoModelForCausalLM` 模型**；必须用作者仓库的 `model.py`、`checkpoint.py` 与 `GPTConfig` 加载。不能假设 `AutoModel.from_pretrained()` 直接可用。
- 1.53GB 权重从大小看接近 FP32；部署可尝试 BF16，但**必须先验证与原始 FP32 checkpoint 的输出误差**，不能把精度转换视为无损。

## 5. 真实算子缺口

- 作者官方 Kernel `cute-triadic-gdn` 使用 NVIDIA CuTe DSL，**明确支持 Hopper（SM90/H100）与 Blackwell（SM100/SM103）**；其他 GPU 回退到 PyTorch Reference，而非同一套优化 Kernel。
- FLA（`fla-org/flash-linear-attention`）已有 `fla/ops/triadic_gdn/`，包含 `chunk.py`、`chunk_fwd.py`、`chunk_bwd.py`、`naive.py`；`naive.py` 中的 `naive_recurrent_triadic_gdn` 是递归模式的正确性参考。
- 但目前**没有与普通 GDN `fused_recurrent` 同等的优化 Triadic GDN Decode Kernel**。
- 具体缺口：**Triadic GDN 已有 H100/Blackwell 的高效 Chunkwise 路径，SM86 等旧架构上的优化 Decode 路径仍值得研究**。开发目标为 RTX 3050 Ti（SM86），H100/Blackwell 官方实现作为算法与结果参照。

## 6. 核心数学方法：Fused Triadic Recurrent Update

状态 `S ∈ R^{E × K × V}`；输入 `q,k ∈ R^K`，`q',k' ∈ R^E`，`v ∈ R^V`；每个 Slice 独立 Log Decay `g ∈ R^E`。

1. 衰减状态：`S̄_e = exp(g_e) · S_e`
2. Delta 残差：
   `δ_v = β · [ v_v − Σ_{e=1..E} Σ_{j=1..K} k'_e · k_j · S̄_{e,j,v} ]`
3. 状态更新：`S'_{e,j,v} = S̄_{e,j,v} + k'_e · k_j · δ_v`
4. 输出：`o_v = scale · Σ_{e,j} q'_e · q_j · S'_{e,j,v}`

把输出公式代入更新公式，得到可融合的精确形式：

`o_v = scale · [ Σ_{e,j} q'_e · q_j · exp(g_e) · S_{e,j,v} + (qᵀk) · (q'ᵀk') · δ_v ]`

融合机会：

- **不物化联合 Key** `κ = k' ⊗ k`，**不物化联合 Query** `ρ = q' ⊗ q`；
- 不需要“写回更新状态 → 再读状态算输出”的两遍访问；
- 单次状态读取中同时算两个必要收缩：
  `Σ_{e,j} k'_e k_j S̄_{e,j,v}` 与 `Σ_{e,j} q'_e q_j S̄_{e,j,v}`；
- 随后算残差、输出与最终状态，并一次性写回。

**这是精确代数重写，不是近似算法**；浮点运算顺序变化导致的数值差异必须单独测量，不能默认“严格逐位相同”。

## 7. Triton Kernel 设计（暂定）

- 名称：`triadic_fused_recurrent_decode`
- 状态布局：`[B, H, E, K, V]`
- 每个 CTA 负责：一个 Batch、一个 Head、一段 Value 维度 Tile；CTA 内完成读取全部 E 个 Slice、Key 维收缩、Delta 残差、输出计算、状态更新与写回。
- 优先尝试：`BLOCK_V=4/8/16`；E=2/4/8 静态编译特化；Key 维=128；FP32 Accumulation；BF16 与 FP32 状态存储分别测试。
- 重点问题：E 维度展开后的 Register Pressure、状态 Tile 寄存器占用、多 CTA 状态空间切分、小 Batch Decode 的 GPU Occupancy、FP32 累积与 BF16 状态存储的误差。
- **不能预设它比 FLA 快**。必须用 Nsight Compute 与 Triton Profiler 确认：HBM 是否瓶颈、是否 Register Spilling、CTA 过多是否引入调度开销、是否应改用 E 维循环而非完全展开。

## 8. 相关工作：不能重复做的方向

| 工作 | 已有贡献 | 本项目不应再做 |
|---|---|---|
| Gated Delta Networks（ICLR 2025） | Gated Delta Rule、在线回归解释、Chunkwise 并行 | 普通 Delta Rule Chunkwise 化 |
| DeltaProduct（2502.10297） | 多 Householder Product 状态追踪，FLA 已实现 | 新开 DeltaProduct 主线 |
| Kimi Linear（2510.26692） | KDA 通道级衰减，FLA 已实现 | 普通 KDA kernel 包装 |
| Gated DeltaNet-2（2605.22791） | Erase/Write 解耦（架构创新） | 包装成新 GDN kernel |
| Kalman Delta Networks（2609.07816） | 状态不确定性、Möbius Map 递归 | 无合适 100M–500M checkpoint，暂不作为主线 |
| Don't Read Everything / CCQ（2606.01294） | Key Covariance Query 修正，500M/1.3B 已测 | 简单 Query Covariance kernel |
| Sparse Delta Memory（2607.07386） | 稀疏寻址扩展线性 RNN 状态，已有官方 Triton/CUDA | 重复稀疏状态寻址 |
| Kaczmarz Linear Attention（2605.08587） | Key-Norm 归一化步长 | 简单 Key-Norm Scaling |
| Higher-order Linear Attention（2510.27258） | 高阶交互、流式状态、Chunkwise Associative Scan | 声称首次提出高阶线性注意力 |
| Triadic Linear Attention（2609.36529） | 三阶状态、第二 K/Q、Delta Rule、Chunkwise GPU Kernel；E=4 训练约 +15%、E=8 约 +30%，部分 Recall 仍落后 Transformer | 声称发明架构；贡献必须限定为新精确 Decode 算法与旧架构 Kernel |

> 2026 年索引中还有 ReplaySSM、SketchSSM、HLA、Q-Delta、Gated DeltaNet-2 等线索，涉及状态读写流量、低秩状态读取、query-conditioned chunk mixing 与状态更新规则。**当前只是检索线索，不是已核实论文结论**。

## 9. nano-vLLM 集成判断（修正此前表述）

此前“nano-vLLM 不能支持其他模型”的说法不准确。更准确：nano-vLLM 是可扩展推理框架，官方仓库目前主要提供 Qwen3 实现；这是现状而非架构限制。增加新模型实现、配置适配与状态管理后可以运行其他架构。

Triadic GDN 需要的框架扩展（不是简单改 Attention Backend）：

- `nanovllm/models/`：新增 `triadic_gdn.py`，实现 Embedding、RMSNorm、Triadic GDN Block、MLP、LM Head。
- `nanovllm/engine/model_runner.py`：去掉 Qwen3 硬编码，增加模型工厂 / Registry，按 HF Config 或自定义配置实例化。
- `nanovllm/config.py`：适配 `block_size`、`n_layer`、`n_embd`、`second_key_dim` 等。
- `nanovllm/engine/sequence.py`：每个请求维护独立 Recurrent State ID。
- `nanovllm/engine/scheduler.py`：Prefill / Decode / Finish / Abort / Preemption 时管理状态生命周期。
- 新增 `nanovllm/engine/recurrent_state_pool.py`：维护每请求、每层、每 Head 的三阶状态；**不能伪装成传统 KV Cache**。
- CUDA Graph：状态 Buffer 必须固定地址；Capture 时不能临时创建动态状态张量；Replay 时请求到状态的映射必须正确。

前向流程：Prefill 读 Prompt、初始化状态、分块递归并保留末状态；Decode 读当前 Token 与该请求状态、调用 `triadic_fused_recurrent_decode` 更新状态并生成下一 Token；Finish 释放状态。

## 10. Go / No-Go 关卡

1. **数学一致性**：融合公式与 `naive_recurrent_triadic_gdn` 数值一致（先 CPU/小形状，再 GPU；记录 ULP 级差异）。
2. **算子收益**：E=4、E=8 下 Triton Kernel 确实减少状态访存或 Decode Latency（对照 PyTorch Reference 与 FLA）。
3. **模型质量**：在真实 383M Triadic GDN checkpoint 上验证 WikiText、LAMBADA、PG19、RULER/NIAH 表现保持。
4. **公平对比**：相同模型、相同权重、相同精度、相同 Batch 与上下文长度，对比 PyTorch Reference、FLA、官方 CuTe Kernel（能运行的硬件上）与新 Kernel。

任何一关失败都不宣称方向成功；只有 Kernel 加速而无 NLP 方法或实质语言任务贡献时，应认真考虑 MLSys / ASPLOS / PPoPP，而不是硬投 ACL。

## 11. ACL 投稿风险

| 维度 | 评分（用户判断） |
|---|---:|
| 模型选择 | 5/5 |
| 数学可推导性 | 4/5 |
| Kernel 开发可行性 | 4/5 |
| 相对现有实现的差异 | 4/5 |
| ACL NLP 贡献 | **2.5/5** |

原因：Triadic GDN 架构已由 2026 年论文提出；若新公式只减少 Kernel Launch 与状态读写，仍偏系统优化；ACL 需要明确 NLP 价值，而不是只报告 RTX 3050 Ti 上快了多少。

## 12. 工具检索与证据分级（诚实记录）

证据分三档，只有第一档可支撑关键数学推导与创新性判断：

1. **已读全文**：6（2026-11-30 起；核心 1 + 相关 5，见 `LITERATURE_FULLTEXT_NOTES.md` 与文末 §12 追加；历史起点为 0）。
2. **已核实元数据 / 摘要**：arXiv:2609.36529 的编号与标题经 Metis Check 核验（报告 `MC-GXJT-651V-6KHV`），并于 2026-11-26 通过 MCP `chrome-devtools` 打开 arXiv abs 页面核实标题/作者/提交日期/摘要，快照存档 `triadic-gdn-inference/results/research/arxiv_2609_36529_mcp_snapshot.txt`；另有 9 篇相关工作的 arXiv abs 元数据/摘要经网络核查，逐条见 `RELATED_WORK.md`。HF checkpoint 配置与模型卡字段已初步查验。
3. **仅有检索线索**：ReplaySSM、SketchSSM、Q-Delta 等仍未完成元数据/摘要核验的 2026 索引条目。Gated DeltaNet-2、KDN、CCQ、SDM、KLA、HLA、DeltaProduct 已在 `RELATED_WORK.md` 中完成 arXiv abs 元数据/摘要核验，归入第 2 档；但仍全部**未读全文**。

工具状态：

- SciSpace：已检索并提取 Triadic Linear Attention、KDN、CCQ、SDM、KLA、DeltaProduct 等论文信息。
- Hugging Face Hub：已检索 Mamba / RWKV / GatedDeltaNet / RetNet / Griffin / Hawk / Titans 及 Triadic GDN E=2/4/8 checkpoint。
- CoChat：本轮接口调用报错，**结果未计入研究结论**，需重试。
- Undermind：用户记录免费额度已用完，工具提示约 2026-11-25 17:30 UTC 重置；截至本文件写入**未获得其深度综述结果**，需重新核实额度状态后补做全文审查。
- Metis Check：已核验 arXiv:2609.36529；**本月免费额度已用完**。

## 13. 后续流程要求

沿用已建立的强制流程，不因换方向而跳过：

- 每次代码工作后 smoke-test；
- 完成后由专门子智能体检查；
- 每次运行设计专门子智能体监视运行状况；
- 每次结果由专门子智能体分析；
- 每步启动独立子智能体检查是否按核心思想与计划执行、是否偏离主题、是否有遗漏；
- 完成完整环境测试；
- 全部工作完成后再让独立子智能体审核完成度与环境漏洞；
- 所有子智能体必须执行，不许跳过。

## 14. 下一步

若确认本主线，下一步围绕用户要求的 **9 个核心模块** 给出完整的实验与开发执行计划（数学推导与数值验证、算子、内核、精度、框架集成、模型加载、长上下文评测、公平对比、Go/No-Go 与投稿决策）。在此之前不启动新的代码改动。

**执行计划已落盘**：`DEV-EXECUTION-PLAN.md`（9 节完整开发执行计划，含固定执行顺序与 stop condition）。

---

**结论**：当前唯一暂定主线是 **Triadic GDN 的精确 Fused Recurrent Decode 算法与 SM86 Triton Kernel**；它不是最终定题，且未具备 ACL-ready 条件。旧 SEAL-CSA 方向已归档，不再作为默认路线。

## §12 档位更新（2026-11-30，追加，不改原文）

- 已读全文 **0 → 6**（核心 1 + 相关 5），公式级笔记见 `LITERATURE_FULLTEXT_NOTES.md`；第一档可支撑关键数学推导的论文清单由此扩容。其余 4 篇（DeltaProduct/KDN/CCQ/SDM）仍为摘要级。
