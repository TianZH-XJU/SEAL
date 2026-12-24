# Triadic GDN 精确融合 Recurrent Decode：完整实验与开发执行计划

> 本计划只围绕一个研究点：**针对 Triadic Gated DeltaNet，设计精确的单次状态读取（single-read）融合 recurrent decode 算法，并实现适用于 RTX 3050 Ti（SM86）的 Triton kernel。**
>
> 总路线：复现官方数学与参考实现 → 建立可验证 recurrent decode 基线 → 推导并实现单次状态读取融合算法 → SM86 算子优化 → 接入真实 383M Triadic GDN 模型 → 接入 nano-vLLM，视进展扩展 mini-SGLang → 用长上下文语言建模、检索与端到端推理判断论文贡献。
>
> **边界声明（从一开始明确）**：Triadic Linear Attention 架构已由原论文提出。本项目**不声称发明 Triadic GDN**，**不声称首次提出高阶线性注意力**。核心贡献是针对该架构的 recurrent decode：推导精确融合公式、减少状态读取与 kernel launch、验证真实长上下文推理收益。模型、数学形式与训练代码均来自原论文公开资料。
>
> **最终执行顺序不可改变**：FLA Reference → Two-pass Triton → Single-read Fused Triton → E4 kernel 优化 → E4 模型接入 → nano-vLLM → 长上下文实验 → 论文判断。
>
> **最关键停止条件**：如果新 kernel 未在 E4 上稳定优于合理的 Two-pass Triton baseline，或其性能提升无法传递到真实模型 TPOT，**停止投入 vLLM / SGLang 等框架适配**。先把唯一的数学与 kernel 贡献做扎实。

---

## 1. 数据集准备（总大小 < 5GB）

### 1.1 实验模型

- 主模型：`OliverSieberling/triadic-gdn-e4-400m-64k`
  - 383.0M 参数；24 层；隐藏维度 1024；8 Head；Head Dim 128；`second_key_dim=E=4`；最大上下文 65536；Llama-2 tokenizer。
  - 权重约 1.53GB，Hub 文件为 FP32 safetensors。
  - 配置含 `block_size=65536`、`n_layer=24`、`n_embd=1024`、`n_head=8`、`second_key_dim=4`。
- **主实验固定 E=4**，不要一开始把 E=2/E=8 也作为主模型。
- 状态容量对照：`OliverSieberling/triadic-gdn-e2-400m-64k`、`OliverSieberling/triadic-gdn-e8-400m-64k`。
  - E2/E8 先只用于 operator benchmark；主 kernel 稳定后再做模型级评测。
- checkpoint 需要作者自定义模型代码加载，**不是** `AutoModelForCausalLM.from_pretrained()`；官方方式是通过作者的 `model.py`、`GPT`、`GPTConfig` 与 safetensors 加载。

### 1.2 数据总量控制

- **不下载 FineWeb-Edu 全量**：本项目以推理 kernel 为主，不重新预训练 400M 模型。
- 评测数据：
  - `data/wikitext2/`：模型加载、loss、PPL、Reference vs Triton logits 对照。
  - `data/wikitext103/`：稳定语言建模评估，只保留评测 split。
  - `data/lambada/`：最后词预测，报告 accuracy 与 PPL。
  - `data/pg19_subset/`：streaming 只保留一组代表性书籍文本；按 token 长度分组至少 `<4K`、`4K–16K`、`16K–64K` 三组。
  - `data/ruler_generated/`：自生成 RULER/NIAH；至少 4K/16K/32K/64K；固定随机种子；保存生成脚本与数据清单。
- 实际存储目标约 2GB；5GB 限制针对数据集与评测数据，**不把模型 checkpoint 与数据混合计算**。

### 1.3 Tokenizer 固定

- 使用 Llama-2 tokenizer，不替换为 Llama-3/Qwen 等。
- 保存 tokenizer 来源、版本、revision。
- 保存预处理参数：tokenizer revision、BOS 是否添加、EOS 处理、长文本是否跨文档拼接、文档边界是否重置 recurrent state。
- 所有模型级对照必须使用相同 tokenizer 与相同 token 序列。

### 1.4 数据实验协议

- WikiText-2：第一次端到端验证，比较 Reference 与 Triton Kernel 的 logits。
- WikiText-103：报告 PPL，所有实验使用相同 token 数量。
- PG-19：按上下文长度分别报告 PPL，**不把短上下文与长上下文混成一个平均值**。
- RULER/NIAH：按 context length、needle 数量、needle 位置、任务类型分别测试。
- LAMBADA：报告 exact-match accuracy，同时记录推理延迟。

### 1.5 数据处理产物

- 保留原始文本与 tokenized 文件；记录每条样本长度、数据集哈希、随机种子、评测样本 ID。
- 建立 `dataset_manifest.json`，保证不同 kernel 版本使用完全相同的测试集。

---

## 2. 基线算子准备及其官方 GitHub

### 2.1 第一优先级：Triadic GDN Reference（正确性 oracle）

- 官方 FLA：`fla-org/flash-linear-attention`
- 重点阅读 `fla/ops/triadic_gdn/naive.py`、`chunk.py`、`chunk_fwd.py`、`chunk_bwd.py`。
- 核心参考函数 `naive_recurrent_triadic_gdn`：逐 token 递归更新，保留每个 token 更新后的状态与输出，支持 initial state 与返回 final state。
- **这是最重要的 correctness oracle**，所有新 kernel 必须与它对照；不自己重写一份参考公式后就开始优化。
- FLA 已包含 chunkwise 前反向，不重新发明 chunkwise prefill 算法。

### 2.2 第二优先级：Chunkwise Prefill

- 接口 `chunk_triadic_gdn`：支持 batch/seq/head/E、initial state、final state、按 chunk 并行、变长序列边界。
- 本项目不重写；只确认它在 RTX 3050 Ti 上正确运行。
- 最终推理框架：**Prefill 用 chunkwise，Decode 用本项目新 recurrent kernel**，把研究问题严格限定在 decode。

### 2.3 第三优先级：普通 GDN Fused Recurrent Kernel

- 阅读 FLA 中 Gated DeltaNet 与 GDN-2 的 recurrent 实现及对应 chunkwise forward。
- 学习 Triton launch 组织、状态读写、batch/head 映射、initial/final state 传参、不同 dtype 处理。
- **不能把普通 GDN kernel 加一个 E 维就当成 Triadic GDN**；三阶状态必须独立验证。

### 2.4 第四优先级：作者 CuTe Kernel

- `OliverSieberling/cute-triadic-gdn`：CuTe DSL，支持 Hopper SM90、Blackwell SM100/SM103；其他 GPU 走 PyTorch reference fallback；E 支持 1/2/4/8/12/16。
- SM86 不能直接作为性能基线。价值在于核对论文数学定义、输入输出 shape、tensor dtype、decay/beta/state update 顺序，以及未来 Hopper/Blackwell 移植参考。

### 2.5 第五优先级：Triton 开发基线

- `triton-lang/triton` 与 Windows fork `triton-lang/triton-windows`；Windows fork 明确给出 Ampere SM86 支持与 Windows 环境说明。
- PyTorch 与 Triton 版本必须匹配，不能只装两者最新版本。
- 本项目需自行实现：
  - `triadic_recurrent_two_pass.py`
  - `triadic_recurrent_fused.py`
  - `benchmark_triadic_decode.py`
  - `test_triadic_decode.py`

### 2.6 基线体系

| 角色 | 实现 |
|---|---|
| 正确性 | FLA `naive_recurrent_triadic_gdn` |
| Prefill | FLA `chunk_triadic_gdn` |
| Decode 性能 | 自己实现的 two-pass Triton kernel |
| 普通 GDN 对照 | FLA fused recurrent GDN |
| 架构参考 | 作者 `cute-triadic-gdn` |

- **不把 PyTorch Reference 与 Triton Kernel 的性能差异当作论文核心性能结论**；真正对照是同样在 Triton 上的、优化程度合理的 two-pass baseline。

---

## 3. 实验框架准备

### 3.1 Native Windows 与 WSL2 分层

- Native Windows 11：独立 Triton kernel 开发、operator microbenchmark、小尺寸随机 correctness，使用 `triton-windows`；不优先做完整 vLLM/SGLang 服务部署。
- WSL2 Ubuntu：完整模型运行、FLA prefill、nano-vLLM / mini-SGLang 接入、端到端 benchmark，使用 Linux PyTorch 与官方 Triton。
- 两侧复用相同 `.py` kernel 源文件；不把 Windows wheel 搬进 WSL2，也不反向复制 Linux Triton 环境。共用同一组测试数据、kernel API 与输入输出规范。

### 3.2 RTX 3050 Ti 硬件确认

- 确认 GPU 名称、Compute Capability、CUDA Driver、PyTorch CUDA 版本、显存总量、功耗与温度；预期 SM86。
- Windows/WSL2 两侧都检查：CUDA 可用、最小 Triton kernel 可编译、`torch.cuda.get_device_capability()` 符合预期、随机输入可在 CUDA 上运行。
- **最小 Triton kernel 未通过前不开始编写数百行 Triadic GDN kernel**。

### 3.3 vLLM + Triton

- 官方仅 Linux；Windows 需 WSL2。
- 作为主流 serving framework 的扩展目标，在 WSL2 尝试加载模型，研究 registry、ModelRunner、Scheduler、自定义模型扩展。
- 不能假设 vLLM 能直接加载 Triadic GDN；需实现模型结构、每层 recurrent state 管理、prefill/decode 分离、kernel 接入自定义 mixer。
- **暂不作为第一开发目标**。

### 3.4 SGLang + Triton

- 官方主要 Linux + NVIDIA GPU。
- 作为第二推理系统集成对象，研究模型注册、调度、缓存与 kernel 接入。
- 需自定义 Triadic GDN 模型、Recurrent State Pool、Recurrent Mixer、Prefill state 初始化、Decode state 更新、请求生命周期 state 分配回收。
- 不建议与 vLLM 同时开发同一套适配；先选其一。

### 3.5 nano-vLLM + Triton：首选集成框架

- 官方 `GeeeekExplorer/nano-vllm`：代码规模小、执行逻辑易追踪、有 Scheduler/Sequence/ModelRunner、CUDA Graph、Prefix Caching。
- Quick Start 主要展示 Qwen3 不代表不能扩展其他架构；可通过新增模型类、配置适配、Runner 模型工厂支持。
- 当前依赖含 `flash-attn`，优先 WSL2 Linux 安装；不要假定装 `triton-windows` 能解决全部依赖。
- 初期单卡单请求，关闭 Prefix Caching，避免 recurrent state 复用逻辑干扰基础正确性。

### 3.6 mini-SGLang + Triton：第二集成目标

- 官方 `sgl-project/mini-sglang`：Engine/Scheduler/Model/Cache/Server 分层清晰，适合研究 recurrent state 接入 continuous batching。
- 不等于纯 Triton 项目；依赖 FlashInfer、TVM-FFI、SGLang Kernel，集成难度高于独立 microbenchmark。
- 在 nano-vLLM 基本功能完成后再验证；重点 continuous batching 与状态生命周期。不作为第一目标。

### 3.7 环境优先级

1. Native Windows + `triton-windows`：只开发和优化 kernel。
2. WSL2 + PyTorch + FLA：加载真实模型，验证 prefill/decode。
3. WSL2 + nano-vLLM：接入新 kernel，跑通单请求。
4. WSL2 + mini-SGLang：验证批处理与生命周期。
5. WSL2 + vLLM / 完整 SGLang：必要时系统级扩展。

> **Triton Windows 是独立 kernel 开发环境，不是 vLLM / SGLang 的 Windows 兼容层。**

---

## 4. 跑通各个基线

### 阶段 A：最小 Triton kernel

- Windows/WSL2 各自创建环境，安装匹配版本的 Triton，编写向量加法、reduction、二维矩阵读写，检查 SM86 编译。
- 通过标准：两边均成功编译执行、数值正确、无随机 CUDA error。
- 版本兼容表需逐环境锁定，不用 `pip install -U` 结果判断。

### 阶段 B：FLA Reference

- 安装 FLA，运行 `naive_recurrent_triadic_gdn`。
- 输入：`q[B,T,H,K]`、`k[B,T,H,K]`、`v[B,T,H,V]`、`k2[B,T,H,E]`、`q2[B,T,H,E]`、`g[B,T,H,E]`、`beta[B,T,H]`。
- 参数组：
  1. B=1,T=1,H=8,K=128,V=128,E=4
  2. B=1,T=16,同上
  3. B=1,T=128,同上
- 再测 E=2/E=8；测试非零 initial state 与 final state；保存 golden reference。

### 阶段 C：Chunkwise Prefill

- 调用 FLA `chunk_triadic_gdn`，T=64/256/1024/4096，测试带 initial state 的连续 chunk。
- 比较 `naive_recurrent_triadic_gdn` 与 `chunk_triadic_gdn` 的输出与 final state。
- 检查 chunk 边界状态传递、sequence 结束状态、不同 chunk size 的数值偏差。
- FLA chunkwise 是已有 prefill 基线，其性能收益不归入新方法。

### 阶段 D：真实模型

- 下载 E4 checkpoint，CPU 加载并验证原始 FP32 checkpoint；CPU 转 FP16/BF16 后再上 GPU。
- **不先把全部 FP32 权重放到 4GB GPU 再转换**，避免显存峰值。
- 保存原始与转换后 checkpoint、config、dtype、转换脚本。
- 用 128–512 token 短序列推理：logits 有限、无 NaN/Inf、能产生下一 token、文档边界处理正确。
- 模型代码从作者仓库加载，不根据 HF 配置自行猜测结构。

### 阶段 E：两个 recurrent decode 基线

- PyTorch Reference：FLA `naive_recurrent_triadic_gdn`，用于 correctness。
- Two-pass Triton：kernel1 读取 decayed state、key contraction、residual、写 scratch `delta`；kernel2 再读 state、施加相同 decay、更新 state、算 output、写回。目标是合理的未融合公平基线，不是故意做差。
- Single-read Fused Triton：同一次 state 读取算 key contraction 与 query contraction，算 residual、output、更新 state，一次写回。
- 真实模型集成前，三条路径在相同随机输入下逐 token 对照。

### 阶段 F：nano-vLLM

- 先不改 Scheduler；确认原始版本可运行其原本支持的模型。
- 确认 ModelRunner 可加载自定义模型、Sequence 可携带自定义状态 ID、Scheduler 可识别 decode、CUDA Graph 不在动态 state pointer 下出错。
- 初期单请求，最后再增加多请求并发。

### 阶段 G：mini-SGLang / vLLM / SGLang

- mini-SGLang：先跑原生示例，再替换模型执行逻辑，最后加入 recurrent state 生命周期。
- vLLM：先跑原生模型，再确认自定义注册，最后加入状态管理。
- SGLang：同样分层验证；模型加载未成功前不直接测 decode benchmark。
- 必须区分“框架无法适配模型”与“kernel 性能问题”，不把注册失败误判为 kernel 不支持。

---

## 5. 同等条件比较

### 5.1 比较对象

- Reference：FLA `naive_recurrent_triadic_gdn`（数值正确性）。
- Chunkwise：FLA `chunk_triadic_gdn`（prefill 性能与 chunk 边界）。
- Two-pass Triton：decode 性能基线。
- Single-read fused Triton：新方法。
- FLA 普通 GDN：E=1 普通 GDN 性能参考。
- CuTe Triadic GDN：其他 GPU 上的现有实现与 kernel 设计参照，不作为 SM86 直接性能对照。

### 5.2 Operator benchmark 统一条件

- 相同随机种子与相同 `q/k/v/q2/k2/g/beta/initial state`。
- 固定 K=128、V=128、H=8；E=2/4/8；B=1/2/4（4GB 下 B=4 不稳定则记为硬件限制，不牺牲正确性）。
- dtype 一致；初始正确性：Q/K/V 为 FP16 或 BF16，q2/k2/g/beta 为 FP32，state 为 FP32；先做 FP32 state 性能，再考虑低精度 state。

### 5.3 Kernel 指标

- 每 token decode latency（us/token）、p50/p90/p95、kernel launch 数、每 token state 读/写字节、有效带宽、显存、每 CTA 寄存器、register spilling、occupancy、不同 E / batch 的 latency 曲线。

### 5.4 State memory traffic 重点

- E4 每层状态 `[H,E,K,V]`：`8×4×128×128=524288` 元素；FP32 约 2MiB/层；24 层约 48MiB/sequence。
- Two-pass：至少两次 state 读取 + 一次写入；Fused：一次读取 + 一次写入。
- Fused 仍需写回状态；本方法**不是消除 state update，而是消除重复 state read**。实际收益必须由 GPU benchmark 测得，不能只靠理论流量推断。

### 5.5 端到端统一条件

- 相同 checkpoint、tokenizer、prompt、生成长度、dtype、batch、CUDA Graph 设置、采样参数、prompt 长度。
- Prompt 长度：512、2K、4K、8K、16K、32K、64K。
- 显存不足时先缩短 prefill chunk，再降 batch；**不悄悄缩短实际上下文长度**。

### 5.6 端到端指标

- TTFT、TPOT、decode latency、prefill latency、output tokens/s、end-to-end latency、GPU peak memory、单请求与多请求性能。
- 观察：是否只改善 operator latency，是否改善真实 TPOT，kernel launch 或模型其他层是否成为瓶颈导致端到端收益很小。

### 5.7 数值正确性比较

- 比较每个 token 的 output、每个 token 更新后的 state、最后 token 的 final state、整个模型 logits。
- 对照：Reference vs Two-pass、Reference vs Fused、Two-pass vs Fused。
- 报告 MaxAE、MAE、相对误差、cosine similarity、logits KL divergence。
- 不同 reduction 顺序下不要求 bitwise equality；但必须证明偏差不随上下文长度明显积累。

### 5.8 消融

- E=2/4/8；`BLOCK_V=4/8/16`；`num_warps=4/8`；state dtype FP32/FP16/BF16；Two-pass vs Single-read fused；CUDA Graph 开/关；decode batch=1/2/4。
- 不一次性暴力搜索；先优化 E4，再检查 E2/E8 泛化。

### 5.9 模型质量

- WikiText-2/103 PPL；PG-19 按长度分组 PPL；LAMBADA exact-match；RULER/NIAH retrieval accuracy 按长度分组。
- 理想状态是保持原模型质量；低精度 state 误差必须单独分析，不能归因于数学融合算法。
- 增加 teacher-forcing logits 对照，避免 greedy decoding 一个 token 分歧导致后续文本完全不同。

---

## 6. 参考的 GitHub 与论文

- **核心论文**：Triadic Linear Attention, arXiv:2609.36529。必须掌握 triadic state、second K/Q、per-slice forgetting、Delta Rule、chunkwise-parallel、E=1 与普通 GDN 关系。论文三阶状态 `S_t=S_{t-1}+k_t⊗k'_t⊗v_t`，读 `o_t=S_t×₁q_t×₂q'_t`。**作为架构来源引用，不作为自己的方法贡献**。
- **作者训练实现**：`OliverSieberling/TriadicLinearAttention`，阅读 `model.py`、`checkpoint.py`、`config/`、`train.py`，了解真实层结构、Q/K/V 与 second K/Q 投影、短卷积、gate/beta、权重加载。不能仅凭算子 shape 自行拼模型。
- **CuTe kernel**：`OliverSieberling/cute-triadic-gdn`，理解 `gdn_joint_call` 接口、state 逻辑布局、`q/k/v/k2/q2/g/beta` dtype、`conv_split_act_call`、output/final state 语义。借鉴接口，不直接把 CuTe 改成 Triton。
- **FLA Triadic GDN**：`fla-org/flash-linear-attention`，阅读 `naive.py`/`chunk.py`/`chunk_fwd.py`/`chunk_bwd.py`，确认更新顺序、decay 广播、residual 计算、final state shape、output scale。核心数学验证来源。
- **Gated Delta Networks**：理解 Delta Rule、gate、recurrent update、chunkwise training，避免把普通 GDN 已有优化误称为 Triadic GDN 新方法。
- **其他相关工作**：Higher-order Linear Attention（2510.27258）、DeltaProduct（2502.10297）、Kimi Linear（2510.26692）、Gated DeltaNet-2（2605.22791）仅用于 related work 与背景，不扩展成第二条方法路线。

### 6.7 本项目真正的数学贡献（精确恒等变换）

定义 decay 后状态 `S̄_{e,j,v}=exp(g_e)S_{e,j,v}`；key contraction `c^k_v=Σ_{e,j}k'_e k_j S̄_{e,j,v}`；residual `δ_v=β(v_v−c^k_v)`；状态更新 `S'_{e,j,v}=S̄_{e,j,v}+k'_e k_j δ_v`；按更新后状态读取 `o_v=scale·Σ_{e,j}q'_e q_j S'_{e,j,v}`。

代入更新后：

`o_v = scale·[ Σ_{e,j}q'_e q_j S̄_{e,j,v} + δ_v·Σ_{e,j}q'_e q_j k'_e k_j ]`

第二项分离：`Σ_{e,j}q'_e q_j k'_e k_j = (qᵀk)(q'ᵀk')`，因此：

`o_v = scale·[ Σ_{e,j}q'_e q_j S̄_{e,j,v} + (qᵀk)(q'ᵀk')δ_v ]`

含义：不显式构造 joint key `κ=k'⊗k` 或 joint query `ρ=q'⊗q`；不把更新后 state 写回再重读；同一轮 state 读取同时得到 key/query contraction，再算 residual/output，一次写回。**这是对已有 recurrent update 的精确代数重排，不是新注意力架构或训练目标。**

### 6.8 ACL 适配风险

- 仅有 Triton kernel speedup、仅有 RTX 3050 Ti microbenchmark，不足以证明 NLP 价值。
- 论文问题可围绕：三阶 recurrent state 在自回归 decode 中能否通过精确代数重排降低状态读取开销；能否在低资源 GPU 上保持输出与状态一致；能否改善长上下文 latency–quality Pareto frontier。
- 仍偏系统/算子贡献；若只有 kernel latency 与 tokens/s，没有足够 NLP 任务分析，应重新评估 ACL 主会适配性，不承诺投稿成功。

---

## 7. 方法先后顺序与阶段门槛

1. **环境与模型复现**：Windows Triton → WSL2 Triton → 下载 E4 → 作者模型代码 → Reference → Chunkwise Prefill → 短序列生成。输出 `environment_manifest.json`、`model_manifest.json`、`dataset_manifest.json`、Reference 输出。
2. **公平 Decode Baseline**：Two-pass Triton，对照 Reference，验证 output 与 final state，记录 latency 与 state traffic。输出 `baseline_two_pass.py`、`test_two_pass.py`、`benchmark_two_pass.py`。
3. **Single-read Fused Kernel**：实现两个 contraction、residual、更新后 output、state update，对照 Reference 与 Two-pass。输出 `triadic_decode_fused.py`、`test_fused_correctness.py`、`benchmark_fused.py`。
4. **SM86 算子优化**：E4 主目标，调 `BLOCK_V`/`num_warps`/布局，分析 register/occupancy/spilling，FP32 vs 低精度 state，最后测 E2/E8。输出最优配置、性能图、profiling 记录、误差报告。
5. **完整模型集成**：修改作者模型 recurrent path；Prefill 用 FLA chunkwise，Decode 用新 kernel；正确管理卷积 state；对照原始模型输出。输出 `triadic_gdn_model_fused.py`、`model_logits_comparison.json`、`model_latency.json`。
6. **推理框架集成**：首选 nano-vLLM，先 batch=1，再多请求，最后 CUDA Graph；必要时 mini-SGLang；vLLM/完整 SGLang 在 kernel 稳定后再说。输出模型适配、Recurrent State Pool、Scheduler 生命周期、单请求与并发 benchmark。
7. **模型与论文实验**：WikiText、PG-19、LAMBADA、RULER/NIAH、operator ablation、model ablation、end-to-end latency，确定主图/主表/消融表。

**阶段门槛**

- 数学：新算法 output 与 final state 与 Reference 一致到预定浮点容差。
- 性能：E4 上稳定优于 Two-pass Triton；内部 go/no-go 目标建议 **≥1.2× decode kernel speedup**（不是预先保证的结果）。
- 系统：改善必须传递到真实模型 TPOT；operator 快很多但 TPOT 不变时分析瓶颈是否转移。
- NLP：不导致明显 PPL、retrieval accuracy 或 logits 质量下降。
- 核心门槛未通过时不再堆 framework integration。

---

## 8. 方法如何加入

### 8.1 项目目录

```
triadic-gdn-inference/
├── configs/{model_e4.yaml,benchmark.yaml}
├── data/{wikitext2,wikitext103,pg19_subset,lambada,ruler_generated}/
├── checkpoints/{original,converted}/
├── src/
│   ├── reference/fla_reference.py
│   ├── kernels/{triadic_decode_two_pass.py,triadic_decode_fused.py}
│   ├── models/triadic_gdn_model.py
│   ├── benchmarks/{benchmark_operator.py,benchmark_model.py,benchmark_long_context.py}
│   └── serving/{recurrent_state_pool.py,model_adapter.py}
├── tests/{test_reference.py,test_two_pass.py,test_fused.py,test_state_continuity.py,test_model_logits.py}
├── scripts/{download_model.py,convert_weights.py,prepare_datasets.py,run_benchmarks.py}
└── results/{correctness,microbench,end_to_end,figures}/
```

### 8.2 统一 Recurrent Decode API

- 接口不与具体模型类紧耦合；接收 `q,k,v,q2,k2,g,beta,state,scale`，返回 `output` 与更新后的 `state`。
- Shape：`q[B,H,K]`、`k[B,H,K]`、`v[B,H,V]`、`q2[B,H,E]`、`k2[B,H,E]`、`g[B,H,E]`、`beta[B,H]`、`state[B,H,E,K,V]`。
- Decode 每次只处理一个 token；`scale` 与 FLA Reference 定义一致。

### 8.3 Two-pass Triton

- kernel1：per-slice decay、key 方向 contraction、residual、scratch `delta`。
- kernel2：重读 state、相同 decay、更新 state、算 output、写回。
- 必须先正确，是最重要的 performance baseline。

### 8.4 Single-read Fused Triton

- 每 CTA 负责一个 batch、一个 head、一个 Value Tile；逻辑状态 `[E,K,V]`，把 `E×K` 映射为联合 reduction 轴。
- 对每个 Value Tile 同时算 key contraction 与 query contraction；`δ_v=β(v_v−c^k_v)`；`o_v=scale[c^q_v+(qᵀk)(q'ᵀk')δ_v]`；`S'_{e,j,v}=exp(g_e)S_{e,j,v}+k'_e k_j δ_v`；写回 output 与 state。
- 不产生 joint key/query 中间 tensor，不把 state update 与 output 读取拆成两个 kernel。

### 8.5 Tile 设计

- 固定 K=128、V=128、E=4；`E×K` 为 reduction 轴，V 为连续访问轴。
- 初始 `BLOCK_V=4`、`num_warps=4`；随后试 `BLOCK_V=8/16`、`num_warps=8`。
- 不预设 BLOCK_V 越大越快；E=8 时 `E×K=1024`，大 tile 易带来寄存器压力；用 profiler 看 register/local memory/spilling/occupancy。出现 spilling 优先减小 tile 或重组 reduction，而不是盲目加 `num_warps`。

### 8.6 精度

- 初始：Q/K/V FP16 或 BF16；q2/k2/g/beta FP32；accumulation FP32；persistent state FP32。
- 优先 FP32 state：状态跨 token 递归，低精度误差可能累积；E4 全模型 FP32 state 约 48MiB/sequence，在 4GB 上通常比权重小得多。
- 完成 FP32 后再测 BF16 state；若 BF16 有速度收益，必须给出长上下文误差与模型质量变化；不把低精度 state 混入主算法实验。

### 8.7 Prefill / Decode 衔接

- Prefill 用 FLA `chunk_triadic_gdn` 处理 prompt 并返回最终 recurrent state；Decode 用新 kernel 每 token 更新。
- 两者必须共享同一 state 语义。
- **短卷积状态**：官方 q/k/v/k2/q2 路径含 causal depthwise convolution，有历史输入依赖；decode 不能只维护三阶 state，必须把 prompt 结束时的卷积尾部状态传给 decode。
- **文档边界**：新文档是否重置 state、独立请求是否独立 state、长 prompt 分块是否连续传递。

### 8.8 nano-vLLM 集成

- 新增 `nanovllm/models/triadic_gdn.py`；模型选择改为注册表或 factory；Config Adapter 读取 `n_layer/n_embd/n_head/second_key_dim/block_size`。
- Sequence 增加 `recurrent_state_id` 与卷积状态 ID；新增 State Pool：每请求一份状态、每层一份、请求结束回收。
- Scheduler：Prefill 分配、Prefill 后保留 final state、Decode 复用、finish/abort 释放、preemption 决定保存/迁移/重算。
- ModelRunner：Prefill chunkwise、Decode fused kernel、为 CUDA Graph 预分配静态 state buffer。
- 先单请求，再多请求，最后 Prefix Caching；Prefix Caching 必须缓存 recurrent state 与卷积状态，不能拿 KV block cache 代替。

### 8.9 mini-SGLang 集成

- 迁移 nano-vLLM 经验，适配 `minisgl.models/engine/scheduler/core`，增加模型执行类、recurrent state pool、request/batch 状态、scheduler 生命周期，Engine 在 prefill/decode 选择不同路径。
- 研究重点：continuous batching 下每请求状态独立、请求进出 batch 时状态映射、调度变化时是否串线。不作为第一目标。

### 8.10 CUDA Graph

- 先关闭 CUDA Graph，确保 eager 下状态更新正确；再建静态输入 buffer、预分配 state memory、固定 batch shape 与 state pointer、按 batch size 分桶，最后 capture/replay。
- 不在 Graph 中动态创建 state tensor，不在 replay 中改变已 capture 的 state pointer。
- CUDA Graph 解决 launch overhead，不属于第二条数学方法。

---

## 9. 不顺利的处理方法

### 9.1 Windows Triton 无法编译
检查 SM86 识别、PyTorch/Triton 版本匹配、是否同时装官方 `triton` 与 `triton-windows`、CUDA Driver、Python 环境混用；运行最小向量加法。若仍有问题，先在 WSL2 用官方 Triton 开发。不让环境问题阻止数学与算法验证。

### 9.2 Reference 与新 kernel 数值不一致
检查更新顺序（decay → residual → state update → output）、`g` 是 log decay 而非 multiplier、`exp(g)` 广播轴、k2/q2 的 E 维、q/k 缩放位置、scale 是否重复、final state 是否真的更新；用非零 initial state；T=1→2→16；**T=1 正确前不允许性能优化**。

### 9.3 Fused output 正确但 final state 错误
单独对照 `δ_v=β(v_v−c^k_v)` 与 `S'_{e,j,v}=exp(g_e)S_{e,j,v}+k'_e k_j δ_v`；检查 state stride、CTA 是否覆盖所有 E/K/V、是否有 CTA 写同一地址、batch/head offset、尾部 Value Tile mask。

### 9.4 Fused 正确但不如 Two-pass 快
检查 register spilling、E×K reduction 压力；减小 `BLOCK_V`，试不同 `num_warps`；检查 state 连续性与 V 是否连续访问；检查每 CTA 状态元素是否过多、q/k/q2/k2 是否重复加载、`exp(g)` 是否重复计算、是否受 launch latency 限制、不同 E 瓶颈是否不同；无 profiling 证据时不随意加 shared memory 或复杂 warp primitive。

### 9.5 只提升 operator latency，不提升 TPOT
检查 linear projection、MLP、normalization、short convolution、Triton launch overhead、CUDA Graph 是否关闭、层间同步。若 recurrent state read 不是主瓶颈，不应继续在无关 tile 参数上花时间。

### 9.6 4GB 显存不足
降 batch、权重用 FP16/BF16、保持 FP32 recurrent state、chunked prefill、减小 chunk size、缩短 prompt 验证，最后扩到 32K/64K。不用量化模型（增加混淆变量）；先在原始精度得到可信对比。

### 9.7 长上下文数值误差
不只检查最后 token；保存每个 chunk 的 final state，检查误差是否逐 chunk 累积；检查 decay 指数是否过大/过小、gate 是否异常、低精度 state 影响；FP32 与低精度 state 单独评估；报告误差随长度变化曲线而非单个短序列结果。

### 9.8 Prefill + Decode 拼接不一致
检查 prefill final state、decode 起始 state、chunk 边界、causal convolution buffer、文档是否重置 state、position/mask、不同 batch 是否共享错误 state pointer；用“短 prompt + 连续若干 decode token”测试。

### 9.9 nano-vLLM 不能直接加载模型
不因此认定 nano-vLLM 不能扩展；检查模型工厂、Config Adapter、权重映射、ModelRunner、Scheduler 状态管理；先 eager 单请求，再逐步恢复 CUDA Graph 与并发；若问题在模型接入而非 kernel，可先在独立 runner 验证。

### 9.10 vLLM / SGLang 适配成本过高
暂停扩展，回到 nano-vLLM，保留 standalone kernel benchmark，把 vLLM/SGLang 放入未来工作。一个正确、性能明确、真实模型验证过的实现，比四个只做到加载的框架适配更有价值。

### 9.11 论文贡献不足
若只有“比 PyTorch Reference 快”“比未优化 baseline 快”“RTX 3050 Ti tokens/s 提升”，不足以支撑 ACL 主会。需确保对比合理优化 baseline、输出与 state 正确、长上下文任务无退化、模型级 TPOT 稳定收益、不同 E 下行为可解释、不是特定硬件偶然优化。若本质上是 GPU kernel 与 serving 优化，考虑 MLSys/ASPLOS/PPoPP；不为 ACL 临时叠加无关 pruning/routing/新架构。

### 9.12 最终交付物

- 数学：完整 fused recurrent decode 推导 + 对照 FLA reference 的正确性证明与实验。
- Kernel：Two-pass baseline、Single-read fused kernel、SM86 性能测试、不同 E 性能曲线。
- Model：E4 真实模型适配、Prefill/Decode 状态衔接、长上下文质量评估。
- Framework：nano-vLLM 集成、Recurrent State Pool、单请求与批处理测试。
- Experiments：operator benchmark、end-to-end benchmark、PPL/retrieval evaluation、精度与性能消融。
- Paper：方法图、kernel 数据流图、数学推导、主实验表、消融表、长上下文质量表。

---

**最终提醒**：关键停止条件是 E4 上是否稳定优于合理 Two-pass Triton baseline，以及收益是否传递到真实模型 TPOT。先把唯一数学与 kernel 贡献做扎实，再扩大实验范围。
