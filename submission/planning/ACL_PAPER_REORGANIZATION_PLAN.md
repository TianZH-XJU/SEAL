# ACL 2027 论文重组计划与逐项写作清单

**用途**：作者写作操作手册；不包含可直接提交的论文正文。作者负责最终叙述、公式与措辞，本文只定义主张、证据映射、章节骨架、图表规划、引用策略和投稿前检查。

**审计基线**：仓库 TianZH-XJU/SEAL，main HEAD = 421dc6eb641596623c819db9efcc65f252f4b6ef。ACL 包标签 v2.4-acl-package 指向较早的 package commit a28af3c81088029c779158928d1f88eff2b115ff；标签比当前 main 少两个提交。两个提交加入 E36 真实文本请求实验和相应文档更新，没有替换 v2.4 PDF 文件。本文计划基于当前 main HEAD，但不更改现有提交、标签或 PDF。

**写作约束**：只规划，不代写论文段落；不覆盖现有论文、PDF、历史结果或 manifest。新稿保留可核验的正向结果，同时明确结果适用范围。不得把 E36 的单提示 exploratory 测量包装成服务端通用请求基准，也不得把“Graph 对 fused-conv eager 的 50/50 一致”写成“Graph 对 baseline 的 50/50 一致”。

---

## 0. 决策摘要

### 0.1 推荐论文定位

- **论文类型**：系统/运行时方法改进（method / systems co-design），而不是新的线性注意力架构论文。
- **核心场景**：batch-1 自回归生成中的 Gated DeltaNet 类模型。每个 token 都要更新每层 recurrent state 和 short-convolution history；这些 state 的内容变化，但形状与生命周期相对固定。
- **核心问题**：常规 eager decode 将多层 stateful update 拆成大量重复调度；CUDA Graph replay 要求输入、输出、state/workspace 的地址与捕获语义稳定。如何在不改变模型递推语义的前提下，把 recurrent state 生命周期、设备端 token 输入、局部算子链和 graph replay 组织成稳定的 decode runtime？
- **中心观察**：跨 token 变化的是 state 数值，而不是 state 结构或存储容量。将 state 和卷积历史放进固定地址 arena，使用设备端静态 token buffer，并原位更新 state，就能把 recurrent decode 变成可 replay 的固定执行图；短卷积路径可以独立作为可消融的局部优化。
- **候选方法简称**：StateArena Replay（仅作为写作内部简称，最终命名由作者决定）。
- **建议标题方向**：强调 graph-safe recurrent decode runtime，而不是“新 GDN”或“新 attention”。例如 Graph-Safe Runtime Co-Design for Recurrent Linear-Attention Decoding。标题等最终 novelty audit 后定稿。
- **建议主结果**：GDN-340M v6 decode TPOT 2.621× [2.594, 2.650]；Kestrel WP7 decode TPOT 2.782× [2.748, 2.817]。这是两个独立 checkpoint 的单独结果，不可合并成一个更大的总加速比。
- **建议次结果**：相对四臂 A0 baseline，fused recurrent eager 约 1.056×/1.059×，加 fused short-conv eager 约 1.126×/1.127×，graph-fused-conv 达到 2.621×/2.782×。Graph 相对 A2 fused-conv eager 的独立增量约为 2.328×/2.468×。
- **明确不做的主张**：不是新 Triadic/GDN 递推算法；不是所有 linear-attention 模型通用；不是多 GPU / 多架构普适；不是 prefill 加速；不是质量无损或语言建模能力提升；不把 E4 4.774×、Phase I 1.809× 与这两个 D=256 结果相乘或合并。

### 0.2 是否已达到 ACL 实验成果水平

从实验资产组织、冻结协议、50-seed 配对统计、独立 full-state 检查、跨 checkpoint 重复、manifest 和角色审计来看，这是一套可以支撑 ACL 2027 高质量系统论文的实验基础。但“ACL 级实验包”不等于“论文已达到 ACL 接收标准”。当前最主要的审稿风险已不只是性能数据，而是：
1. 运行时贡献与最接近的 graph-bound recurrent state 工作之间的差异必须说清；
2. baseline/token 一致性边界必须准确；
3. E36 是单文本、单次 cell 的 exploratory 观察，且 request 计时边界不完整；
4. 两模型都在同一 GPU、同一 D=256 family，不能泛化到所有 linear attention 或不同 GPU；
5. 当前证据没有端到端质量非劣性结论。

建议把主论文写成“窄范围、强证据、可解释的 positive systems result”，而非追求未经支持的普适性措辞。

---

## 1. 关键实验审计结论与写作边界

### 1.1 正向、可以作为主结果的证据

| 证据 | GDN-340M v6 | Kestrel WP7 | 可支持的陈述 |
|---|---:|---:|---|
| Graph + fused short-conv vs A0 two-pass eager，几何平均配对比 | **2.621× [2.594, 2.650]** | **2.782× [2.748, 2.817]** | 两个独立 D=256 checkpoint 的 batch-1 decode TPOT 加速 |
| 同一批种子的 conventional median 敏感性 | 2.605× [2.564, 2.641] | 2.745× [2.704, 2.806] | 主要统计量稳健性敏感性，不替代 primary geomean |
| fused recurrent eager vs A0 | 1.056× | 1.059× | recurrent kernel 路径本身的增益 |
| fused recurrent + fused short-conv eager vs A0 | 1.126× | 1.127× | short-conv 路径进一步贡献 |
| Graph + fused short-conv vs fused-conv eager A2 | 约 2.328× | 约 2.468× | Graph execution 的独立对照效果；不是把全部 2.62×/2.78× 都归因于 graph |
| Graph vs fused-conv eager correctness | 50/50 | 50/50 | 指定优化路径与数值对照路径在 50 个 confirmatory seeds 上一致 |
| 独立 full-state 检查 | 5/5 | 5/5 | 5 个额外 seed、steps 1/2/4/8/16、24 层 logits/S/conv-history 全状态 SHA 一致、最大 rel-L2=0 |
| 健康与地址稳定 | 200/200 arm rows | 200/200 arm rows | pointer-stable、logits finite、all steps finite |
| 显存峰值 | 约 1,658 MiB | 约 1,658 MiB | 指定单 GPU 测量下的峰值，不代表任意 GPU 或其他 batch |

统计口径必须统一写为：每个 seed 对每个 arm 的 16 个 step wall-time 先排序，使用第 9 个值（16 个值的 upper median）作为该 seed 的 TPOT 统计量；随后对 50 个配对 seed ratio 取几何平均，并做 10,000 次 bootstrap 95% 区间。不要把它写成 arithmetic mean、常规偶数样本 median 或 tokens/s。

### 1.2 必须准确披露的 correctness 区别

- 两份 confirmatory 报告中的 **50/50** 指 graph_fused_conv 对 fused_conv_eager 的 token、state-chain 和 first-logit SHA 一致。
- 两份结果都各有 **1/50 seed** 在 baseline_two_pass / fused_eager 与 graph/fused-conv 路径之间出现 token 分歧。GDN-340M 对应 seed 20266841；Kestrel 对应 seed 20266448。不要写“所有四个 arm 50/50 完全一致”。
- 50-seed 的 state_chain 是每层 state/conv 的摘要 digest，不是每个 seed 的完整 tensor SHA。完整 tensor equality 来自独立 n=5 full-state artifact。
- Full-state 5/5 与 50/50 不是同一个检验，必须分别报告。
- FLA oracle parity 是预检查中的短样本语义对照（GDN 与 Kestrel 各有自己的短样本结果），不要将其写为 50-seed 全流程外部 reference 等价。
- 这些结果证明 graph 路径与 fused-conv eager 路径在指定检查上等价；不等于对原始模型所有精度路径、所有输入、所有长度或模型质量做了证明。

### 1.3 E36 真实文本请求证据的等级和敏感性

E36 使用同一个 PAPER_DRAFT.md 文本来源，经各 checkpoint tokenizer 生成 L=128/512/1024 的 prompt；每个模型、每个长度、每个 N cell 只有一次测量。它是 exploratory case study，不是 50-seed confirmatory，不是 held-out request corpus，也没有跨 prompt 的置信区间。

| 模型 / Prompt | N=16 报告值 | N=16 加回 tensor_ms 的敏感性 | N=128 报告值 | N=128 加回 tensor_ms 的敏感性 |
|---|---:|---:|---:|---:|
| GDN-340M / 128 | 1.059× | 1.052× | 1.386× | 1.349× |
| GDN-340M / 512 | 1.017× | 1.017× | 1.119× | 1.115× |
| GDN-340M / 1024 | 1.007× | 1.007× | 1.056× | 1.055× |
| Kestrel / 128 | 1.058× | 1.045× | 1.377× | 1.307× |
| Kestrel / 512 | 1.015× | 1.014× | 1.112× | 1.109× |
| Kestrel / 1024 | 1.008× | 1.008× | 1.059× | 1.058× |

敏感性列由 E36 原始 JSON 的 eager_request_ms、graph_request_ms 和 tensor_ms 直接重算。E36 脚本的 request 汇总使用 tokenizer_ms + prefill_ms + decode_ms，但把记录在 JSON 中的 tensor_ms（约 577–1,294 ms）排除在 request 与 cold 汇总之外；cold 汇总还包含 model load 与 graph capture，但仍不含 tensor staging 和 tokenizer load。不要隐藏这个计时边界。

建议处理：
- 主文把 E36 标作 **exploratory single-text request case study**，将每个 prompt 长度的结果完整列入小表，明确 n=1/cell、没有 CI、同一文本来源。
- 同一段可以报告计时定义和敏感性，但不把 E36 作为 headline claim 或 confirmatory system gate。
- 若投稿前有资源补充，优先把 E36 重新做成有多个真实文本 prompt、多个重复、冷热拆分且每个组件都进入时间账本的请求测试；这属于额外实验，不是本计划中已完成的证据。
- 若不补测，E36 只能用来展示“decode 层的收益在 request 层会被较长 prefill 时间稀释”的探索性现象，不能写成总体服务性能规律。

### 1.4 版本、标签、时间与 provenance

- 当前 main HEAD 为 421dc6e...；v2.4-acl-package 指向较早的 package commit a28af3c...，两者相差两个 docs/E36 commits。PDF blobs 在当前 main 与标签树下相同；E36 不在已打标签的 PDF 中。
- Run ID 中的 20261209_03xxxx 使用机器本地 UTC+8 时间。Kestrel freeze sidecar 给出的 UTC 时间为 2026-12-08T19:48:35.895Z，对应本地 03:48:35；不是在当前巴黎日期之后才运行。今后在论文 artefact table 中统一用 ISO-8601 UTC，同时可在括号内给本地时区。
- CA/EA/DA/RM/NP 的 review 文件包含最终 sign/addendum，但存在“结果 pin”“PDF build pin”“文档最终 pin”略有区别的历史过程。引用角色签核时必须引用报告明确记载的 pin，不能简写成“全部在同一 commit 签字”。
- Manifest 审计记录：GDN manifest 29/29，Kestrel manifest 21/21。写作时引用 manifest 的当前冻结版本和 SHA；不要只写 PASS 数字。
- PDF package 审计报告给出的 main PDF：7 页、173,524 B；supplementary：2 页、83,328 B。SHA256 分别为 22ACA0E4519F01BB78246EECC1FF83C1EF81F1BBD30A1A3B4C626BD9FCA075D5 和 1CF67CD652E105136973A319828F8FF35D81A34E95FD8EF598444CC987BE5A78。本次通过 Git tree 核对了文件存在、大小和 blob identity；没有下载 PDF 原始字节重新计算 SHA256。最终稿重新编译后必须从实际 PDF bytes 复算。
- Responsible NLP checklist 文件目前是 OpenReview 表单答案草稿；它自身明确仍有用户动作：将答案转入 OpenReview、完成作者 profiles、登记 service contributor。不要把“文件已存在”描述成“OpenReview 流程全部完成”。

---

## 2. 正文总结构与格式约束

按作者指定，正文只保留以下六个编号主章节，章节内部不再使用 subsection/subsubsection 或多级标题：

1. **1 Introduction**
2. **2 Related Work**
3. **3 Methods**
4. **4 Experiment**
   - 在同一个章节中用段首 run-in label 表达 Dataset.、Baseline.、Experiment Design.，不要创建 4.1/4.2/4.3 的 LaTeX 层级标题。
5. **5 Results and Analysis**
6. **6 Conclusion**

此外 ACL 2027/ARR 要求必须有独立的 Limitations section，放在 Conclusion 之后、References 之前；不计入长文内容页数，且不能在该 section 新增实验、图表或分析。它是模板/投稿政策要求，不是额外的常规编号章节。正文顺序最终为：

1 Introduction → 2 Related Work → 3 Methods → 4 Experiment → 5 Results and Analysis → 6 Conclusion → Limitations → References

ACL 2027 long paper 正文上限 8 页（references 与 appendices 不计）；建议新稿控制在 7–8 页内容内，至少留半页缓冲给浮动图表。现有 v2.4 的 7 页 PDF 是旧稿，并不自动保证新稿的章节布局仍合规。

### 2.1 长度预算建议（8 页正文）

| 章节 | 目标长度 | 要完成的工作 |
|---|---:|---|
| 1 Introduction | 0.9–1.1 页 | 场景、具体 gap、观察、方法一览、三项贡献与 headline result |
| 2 Related Work | 0.8–1.0 页 | 架构/算法、GPU inference、graph/state 生命周期、最接近工作差异 |
| 3 Methods | 1.4–1.6 页 | state arena、static input、in-place update、short-conv、graph capture/replay |
| 4 Experiment | 0.8–1.0 页 | 模型/数据、硬件/软件、baseline、协议、统计 |
| 5 Results and Analysis | 2.0–2.3 页 | 四臂拆解、双 checkpoint、correctness/full state、request case study |
| 6 Conclusion | 0.25–0.35 页 | 总结已证明结论，不扩展范围 |
| 图表/公式占用预留 | 0.5–0.8 页 | Figure 1/2 + 2–3 tables 的浮动空间 |
| **正文合计** | **不超过 8 页** | 以最终 ACL review PDF 的实际页数为准 |

如果 8 页空间不足，优先压缩泛化背景与重复实现细节，不得删掉最近相关工作的差异、统计定义、baseline、correctness 边界或 E36 计时说明。详细 manifest、seed 清单、文件哈希、环境快照、额外敏感性表和完整请求日志放 supplementary/artifact package；评审理解新颖性和主结论所需内容必须在主文中。

---

## 3. 故事线设计：从场景到方法

### 3.1 推荐的唯一主问题

**在 batch-1 Gated DeltaNet 类 recurrent decoder 中，怎样在保留每 token 状态更新语义的同时，消除重复 eager launch 路径并安全使用 CUDA Graph replay？**

避免将论文问题扩展为“如何让所有线性注意力都更快”“如何重新设计 GDN 算法”或“如何同时加速 prefill 与 decode”。这三种说法超出当前证据。

### 3.2 引言中必须建立的因果链

1. **具体工作负载**：Gated DeltaNet 及类似 linear/recurrent attention 模型在 autoregressive decode 中逐 token 更新 recurrent state；batch-1 latency 对重复 kernel execution、主机调度与状态存储方式敏感。
2. **已有方法的进展**：线性注意力、SSM/DeltaNet/GDN 改变了序列计算与状态更新的算法形式；FlashAttention/FlashDecoding、Triton、FlashInfer 和 LLM serving systems 优化了 GPU 内核、内存访问、调度与请求服务。
3. **未解决的交叉问题**：当 decode 每一步都会改变 recurrent state 与短卷积历史时，固定图回放不能简单依靠普通的动态 tensor 传参；state 地址、输入 buffer 和更新方式必须服从 graph capture/replay 的生命周期约束。
4. **诊断观察**：每层 state tensor 的结构在 token 间不变，改变的是内容；短卷积依赖也是局部、固定容量状态。
5. **设计推导**：固定地址 arena + 静态设备端 token buffer + 原位状态写入，形成 graph-safe state lifecycle；再把短卷积路径作为独立组件融合/替换；最后对固定 decode step capture 并 replay。
6. **实验证据**：同一协议、四个 execution arms、两个独立 D=256 checkpoint、50 paired seeds、单独 full-state verification；报告 decode TPOT 并把真实文本 request case study 定位为 exploratory。
7. **论文立场**：这是面向 recurrent linear-attention decoder 的系统/运行时 co-design，证明在指定模型与 GPU 上可以获得可重复的 decode latency reduction。

### 3.3 Novelty 防线：最接近工作要正面比较

绝不能声称“首次将 recurrent state 放进 CUDA Graph”。最直接的先行工作之一 **Execution-State Capsules** 已讨论 KV、recurrent 与 convolution state 的 graph-bound static buffers 和 state restore。相关工作中必须主动提到它。

建议以“目标、运行时、操作、硬件、指标”的可核验差异比较：

| 工作 | 已解决的问题 | 本文需要明确的不同点 |
|---|---|---|
| PyGraph | PyTorch CUDA Graph eligibility、地址/参数与动态图处理 | 不等同于此处的多层 GDN state/conv-history 原位更新及 batch-1 TPOT 验证 |
| FlashInfer | graph-safe attention workspace、固定容量 metadata 与高效 attention serving | 主要面向 KV/cache-attention scheduling；本文对象是 recurrent S/conv state lifecycle |
| Execution-State Capsules | 将 KV/recurrent/conv execution state 纳入 graph-bound buffers，并关注 checkpoint/restore/fork | 本文评估的是 GDN recurrent decoder 的 steady-state token TPOT、局部 conv path 与 cross-checkpoint decode correctness；不是 state snapshot/restore 任务。不要忽略这篇工作可能对新颖性构成的压力 |
| MPK / FlashFormer / ClusterFusion / Ada-MK | persistent mega-kernel、whole-model low-batch kernel、cluster-level fusion 或 DAG-driven optimization | 运行时机制、GPU generation、实现复杂度和模型类型不同；不得将其硬件性能直接移植到 SM86 |
| DeltaLog / ReplaySSM | 改变 recurrent state representation/materialization 或缓存更新日志 | 本文保持 dense recurrence 与原模型状态语义，不做 deferred state materialization |
| SARATHI / DistServe / Splitwise | prefill/decode scheduling、disaggregation、chunked prefill 的服务优化 | 重点是 serving phase scheduling；本文主贡献是单请求 decode 内部的 stateful execution runtime |

**Novelty gate**：作者至少要完整阅读 Execution-State Capsules、PyGraph、FlashInfer、MPK、FlashFormer、DeltaLog、ReplaySSM 的最终版本/当前版本，并把最近的 3–5 篇逐项填入一张“我们做了什么 / 他们做了什么 / 哪个测量或约束不相同”的内部矩阵。只用摘要做差异声明是不够的。

---

## 4. 各章节详细规划与逐段检查表

## 1 Introduction

建议 5 段，不要再分小节。

- [ ] **段 1：场景**。从 batch-1 autoregressive decode 的 per-token latency 切入，介绍 GDN 类递推模型每步需更新各层 recurrent state。不要从泛泛的“LLM 规模持续增长”起笔。
- [ ] **段 2：已有进展**。只选择直接推动问题的线性递推架构与 GPU inference/runtime 工作。每类都点名至少 1–2 篇具体工作，并准确说明解决了什么。
- [ ] **段 3：具体 gap**。清楚说明 recurrent state 的变化方式与 CUDA Graph 的固定地址约束之间的工程张力；讲清楚为什么简单 graph capture 或仅融合一个 kernel 不能自动解决状态生命周期问题。
- [ ] **段 4：问题观察和方案**。写“state 的结构/容量不变、内容逐 token 变化”这一观察；由此引出 StaticStateArena、static token buffer、in-place update、fused short-conv 与 CUDA Graph replay。不要写成未经证明的数学定理。
- [ ] **段 5：证据和贡献**。报告两个模型各自的 decode TPOT 结果，不合并；概括四臂 ablation、50-seed correctness 与 5-seed full-state 检查。贡献控制在三项：graph-safe state runtime、可分解的局部执行优化、严格的跨 checkpoint decode evaluation。

引言不要放 E36 的细节、所有 seed、manifest hash、设备计时实现细节或 prefill limitation 的长篇解释。E36 结果放 Results，局限放 Limitations。

## 2 Related Work

建议 4 个连续自然段，不创建内部标题。

- [ ] **线性递推与 state-space 架构**：Transformer、linear attention / fast-weight、RetNet、GLA、Mamba、DeltaNet、Gated Delta Networks、Kimi Linear。重点是模型递推结构和 decode 状态，不写成架构综述。
- [ ] **面向序列计算的 GPU algorithms/kernels**：FlashAttention 家族、FlashDecoding++、FlashRNN、Tiled Flash Linear Attention、Triton、MARLIN。区分 training/chunkwise/prefill 和 autoregressive recurrent decode；不要把训练算法等同于 decode runtime。
- [ ] **LLM inference runtime 与 graph execution**：Orca、PagedAttention、SARATHI、DistServe、SGLang、FlashInfer、PyGraph、TASO/TVM。说明已有工作中哪些解决请求调度、KV cache、graph、编译、kernel fusion。
- [ ] **stateful graph execution 和 recurrent-state alternatives**：Execution-State Capsules、MPK、FlashFormer、ClusterFusion、DeltaLog、ReplaySSM。重点与最接近工作逐项对比目标、state lifecycle、硬件和 evaluation metric。

引用纪律：
- [ ] 优先引用正式发表版本；若有 peer-reviewed 版本，勿只引用旧 arXiv 预印本。
- [ ] 2026 年预印本在 BibTeX 与正文中明确标为 arXiv/preprint，不暗示已经经过 peer review。
- [ ] 不将 reference catalog 里的 60 篇全部塞入 related work。主文使用 25–35 篇足够，依照“支持某个具体主张”选文献。
- [ ] 对最接近工作给出具体机制差异，而不使用“prior work does not consider X”这种缺少证据的绝对话。

## 3 Methods

建议 4–5 个长段落 + 必要的一个系统图，不创建子章节。

- [ ] **Task/preliminaries**：定义模型、batch=1 decode step、每层 S 与 conv-history state、输入 token、输出 logits。递推方程必须直接从所用 Triadic/GDN implementation 或原始论文确认后再填；这里不能凭模型名称推测公式。
- [ ] **StaticStateArena**：说明每层 recurrent state 与 short-conv history 如何分配固定容量 buffer；列出实际维度、dtype、层数、data_ptr/address invariants。写清楚哪些 tensor 只初始化一次、哪些值每 token 更新。
- [ ] **Static input and in-place mutation**：说明下一 token 如何写入 device token buffer；如何避免在 replay 内创建新 tensor 或重新绑定 S/conv-history；说明每步 state update 的顺序、读写别名和边界。
- [ ] **Selective short-convolution path**：说明 fused short-conv 在 A2/A3 中替换什么路径、保存什么状态、为何保持原数学依赖。不要把多个 kernels 的串联描述成一个 mega-kernel，除非代码确实单 kernel。
- [ ] **CUDA Graph capture/replay**：说明 warmup、capture、静态地址、replay、输出读取和 synchronization 的边界；明确 graph 只包住 decode step，不把 canonical prefill 说成 graph 优化的一部分。
- [ ] **Shared canonical prefill**：所有 arms 从同一个 canonical prefill cache 开始，并把 state 克隆到各自 arena。解释它是公平的初始化方法和对照隔离，不是本文提议的 prefill 加速方法。
- [ ] **Correctness contract**：将 graph-fused-conv eager 作为优化路径对照；50-seed summary digest 及 first-logit/token equality；独立 5-seed full-state SHA、steps 1/2/4/8/16；pointer-stability 与 finite checks。
- [ ] **复杂度/资源**：state arena 的内存随 layer/head/state size 的占用；实际测量峰值显存约 1,658 MiB。公式和数值从实际 tensor shape/dtype 计算，不要写没有 profile 支撑的内存带宽或 launch-cost 断言。

## 4 Experiment

本节只保留一个 Experiment 标题。里面用粗体段首 label，不要用 subsection 层级标题。

**Dataset.**
- [ ] 把模型 checkpoint 和 tokenizer 当作实验对象定义：GDN-340M 与 Kestrel，分别提供 checkpoint/config/tokenizer SHA、参数量、24 layers、H=4、D=256、E=1、C=3072、conv_size=4、vocab=32k、tied-embedding 配置。
- [ ] 说明两个 checkpoint 是同一 GDN family 下的两个独立权重/checkpoint，不是两个完全不同的架构家族。
- [ ] 给 confirmatory prompt/token 输入来源与 seed 的精确定义。不能把随机 seed 说成真实自然语言测试集，也不能把 E36 单一 PAPER_DRAFT.md 说成代表性数据集。
- [ ] 对 E36 明确其为同一真实文本来源下的 exploratory prompt-length sweep；token lengths 128/512/1024；generation lengths 16/128；每 cell 单次。
- [ ] 如果作者能补充独立真实文本 corpus，另行记录其许可证、文本来源、过滤规则、prompt 长度分布和 held-out 选择方法；否则不要声称有“真实请求 benchmark dataset”。

**Baseline.**
- [ ] A0：baseline_two_pass，two-pass recurrent reference + eager Torch execution。
- [ ] A1：fused recurrent path + eager execution。
- [ ] A2：fused recurrent + fused short-conv + eager execution。
- [ ] A3：fused recurrent + fused short-conv + CUDA Graph replay。
- [ ] 四个 arm 使用相同模型、canonical prefill state、token、精度、static token input policy、decode length、warmup 和 seed；只改变目标 runtime path。
- [ ] FLA reference 用作语义/短样本 oracle，不作为 decode speed baseline，除非另有同等 precision、tokenizer、prefill、state 和 timing boundary 的可比完整实现。
- [ ] 若补外部 baseline，必须在同一个 GDN model adapter 上跑可比 runtime；不要用 Transformer-only vLLM 或 FlashAttention 数字直接当作速度对照。

**Experiment Design.**
- [ ] Hardware: 单张 NVIDIA RTX 3050 Ti Laptop GPU，4 GB，SM86；补全 GPU driver/CUDA/PyTorch/Triton/Windows 版本与 clocks/power 状态。若系统/driver 信息未在 manifest 中，作者要从环境日志补齐。
- [ ] Protocol: aligned 127-token prefill + 128th prompt token as first decode input；16 greedy decode steps；最后一个生成 token 不再 feed 回去。
- [ ] Warmup：每 arm 6 个 pre-timed steps；其中 3 base + 3 additional for graph capture/eager warmup；static token input buffer；randomized arm order；same canonical cache reload。
- [ ] Confirmatory sample: 每模型 50 unique seeds；记录两模型各自的 seed range；不得 pool 两模型。
- [ ] Full-state sample: 每模型另 5 seeds；检查 steps 1/2/4/8/16，24 layers 的 logits、S、conv-history SHA/rel-L2。
- [ ] Health sample: 50×4=200 arm rows，pointer stability、finite logits、all-steps finite、exit codes、peak memory；报告无 OOM 或异常中止。
- [ ] Primary metric: per-seed decode TPOT statistic 的 paired ratio geomean；说明 step time 是 upper median (9th sorted of 16)，不是 mean。
- [ ] Statistics: 10,000 paired bootstrap resamples，95% percentile CI；同时报告 conventional median sensitivity，不能拿 median sensitivity 替换已注册 primary metric。
- [ ] Report absolute TPOT (ms/token) 及 per-arm wall time as well as ratios. 若 raw artifact 已有绝对 latency，把它放 supplementary table；主文给出 ratio 和至少一项绝对量纲。
- [ ] Warm steady-state decode、request-level latency、cold-start capture/model-load 分开；不要用 warm decode TPOT 代替 full request latency。
- [ ] E36 request script 把 tensor_ms 与 tokenizer_load_ms 单列但不加入 warm request/cold 汇总。论文要么把这一边界明确写出并同时报告敏感性，要么补测完整 accounting 后再称“end-to-end request latency”。
- [ ] No quality claim: 这里的 exact token/state checks 是 runtime path equivalence，不是与原模型高层语言质量相同的非劣性测试。

## 5 Results and Analysis

建议 5 个自然段，所有结果段以结论开头，之后再指向 Table/Figure。

- [ ] **主结果段**：分开报告 GDN-340M 2.621× [2.594,2.650] 与 Kestrel 2.782× [2.748,2.817]。用“decode TPOT”而不是“end-to-end throughput”。报告 50 seeds 与各自 CI。
- [ ] **组件拆解段**：按 A0→A1→A2→A3 报告 recurrent fusion、short-conv、Graph 的增量。A3/A2 是 graph-vs-fusedconv 比较；2.621×/2.782× 是 A3 相对 A0 的总差异，不能把它全部归因于 graph。
- [ ] **正确性与状态段**：单独说明 graph vs fused-conv eager 的 50/50；明确 baseline/fused eager 各有 1/50 seed 与 graph path token 分歧；另报 full-state 独立 5/5 与 max rel-L2=0。解释 50-seed state-chain 是摘要 digest，full-tensor equality 来自 n=5。
- [ ] **跨 checkpoint 段**：说明两组 independently pinned checkpoint、独立 seeds、独立 initial state 与 Kestrel tied-embedding mapping。结论限定为同一个 D=256 GDN family 中的两个 checkpoint。
- [ ] **E36 真实文本 case-study 段**：如实列出 L/N 请求数据与单次 measurement 的边界；不要用“1.386× request speedup”单独当摘要 headline；对 L=1024/N=16 的约 1.007× 结果也要保留。
- [ ] **分析结尾**：解释为什么 per-token decode 的显著改善不会等比例传导到 request latency；可引用 E36 的 prompt/prefill/decode 时间分解，但不要声称已经优化 prefill。
- [ ] 结果中不重复讲相同数字；abstract/introduction、Table 2、Conclusion 的主结果要完全一致。

## 6 Conclusion

- [ ] 只总结已验证的系统发现：固定地址 recurrent state arena、静态输入、原位 state update 与 graph replay 组合后，在两个指定 D=256 checkpoint 的 batch-1 decode 中取得稳定 TPOT 改善。
- [ ] 回答引言的单一问题，并重申 A0/A3 与 n/CI。
- [ ] 不把 conclusion 写成展望列表；不引入 E4、Phase I、其他模型、其他 GPU 或未知质量结论。
- [ ] 不使用“universal”“all linear attention”“state-of-the-art”或“lossless quality”之类没有证据支持的措辞。

## Limitations（ACL 必需的独立 section）

这里仅陈述研究局限，不加新表、新实验、新方法推导或新的分析图。建议内容必须包含：
- 当前方法加速的是 decoder 的 token-by-token execution，**没有加速 prefill**；当前 D=256 canonical stepwise FP32 prefill 仍占请求延迟的重要部分，尤其在长 prompt、短 generation 场景。
- 当前 confirmatory 只覆盖两个同 family、D=256 checkpoint，单张 RTX 3050 Ti Laptop GPU，batch=1、16 decode token、指定精度/实现。
- E36 是 single-text exploratory measurement，n=1/cell、没有 prompt-level CI，且当前 request/cold 汇总排除了 tensor staging 与 tokenizer loading。
- 当前 exactness 结论针对 Graph 与 fused-conv eager 路径及有限 full-state seeds；未建立与原始模型的广泛质量非劣性。
- 未来可研究面向 SM86 的 D=256 chunkwise/tiling prefill、优化后的 state initialization，以及涵盖多文本、多长度和多 GPU 的端到端评测。未来工作只点到为止，Limitations 不展开新方法方案。

---

## 5. 图表与补充材料规划

每个 figure/table 只承载一个主张；caption 第一行直接写 takeaway。结果图必须来自原始数据，不得手动画出没有数据支撑的曲线。

### 主文图表

| ID | 位置 | 内容 | 支撑主张 | 资料状态 |
|---|---|---|---|---|
| Figure 1 | Introduction / Methods | eager decode state lifecycle vs fixed-address arena + graph replay 的概念对照 | 固定 state lifecycle 是 graph-safe recurrent decode 的关键机制 | 可先绘制方法示意，但必须与代码数据流一致 |
| Figure 2 | Methods | arena、static token buffer、in-place state update、short-conv、capture/replay 的一张 overview | 方法由可识别的组件组成 | 需要作者确认最终命名/读写依赖 |
| Figure 3 | Results | 两模型四臂 speedup 图，附 per-seed paired points/CI | A0→A3 的收益稳定，且可拆分归因 | 由 50-seed raw JSON 重绘 |
| Table 1 | Experiment | 模型/checkpoint/hardware/software/protocol | 实验可复现性 | 从两个 manifest 与 protocol 填充 |
| Table 2 | Results | A0/A1/A2/A3 的 paired TPOT speedup 与 CI/median sensitivity | 组件消融与双 checkpoint 主结果 | 由原始 50-seed JSON 重算 |
| Table 3 | Results | 50/50 correctness、5/5 full-state、200/200 health/pointer、peak VRAM | 正确性与运行健康 | 从 gate 与原始 artifacts 生成 |
| Table 4 或 Figure 4 | Results 或 Supplement | E36 L=128/512/1024 × N=16/128 request latency decomposition | decode gain 在 request 层的表现 | exploratory，标注 n=1/cell 和计时边界；正文空间不足时放 supplement，但主文保留核心解释 |

### Supplementary 必备清单

- [ ] 完整 D=256 protocols、freeze sidecars、seed lists、arm order。
- [ ] 每个 arm 的绝对 TPOT 与 per-seed ratio；bootstrap 脚本/seed/统计量说明。
- [ ] Full-state 每个 seed、每个 step、每层 tensor equality 与 SHA/rel-L2。
- [ ] Gate JSON、两份 manifest（GDN 29/29、Kestrel 21/21）、checkpoint/config/tokenizer hashes。
- [ ] E36 六组 raw JSON、计时公式和 tensor_ms sensitivity。
- [ ] Environment/software versions、driver/CUDA/toolchain、GPU memory/clock/temperature notes。
- [ ] Responsible NLP checklist 以最终新稿 section/figure/table 位置更新。

---

## 6. 60 篇文献的引用策略

完整 60 篇目录见同目录 ACL_60_REFERENCE_CATALOG.md，BibTeX 在 acl_60_references.bib。推荐把它们作为候选文献池，不是要求 60 篇全部引用。

### 优先级 A：主文必须精读并优先选用（约 18–22 篇）
- 模型/递推基础：Transformer、Linear Transformers as Fast Weight Programmers、GLA、Mamba、SSM/Duality、DeltaNet、Gated Delta Networks、RetNet。
- 算法/kernel：FlashAttention/2/3、FlashDecoding++、FlashRNN、Tiled Flash Linear Attention、Triton。
- graph/runtime 与 state：PyGraph、FlashInfer、Execution-State Capsules、MPK、FlashFormer、DeltaLog、ReplaySSM。
- serving / prefill 边界：Orca、PagedAttention、SARATHI、DistServe、Splitwise。
- benchmarking / reproducibility：Experimental Standards、Show Your Work、Reproducible Evaluation、MLPerf Inference。

### 优先级 B：按叙事需要补充（约 10–15 篇）
Performers、Random Feature Attention、Lightning Attention-2、Samba、xLSTM、SGLang、Punica、PowerInfer、FlexGen、Speculative Decoding/Medusa/EAGLE、MARLIN、TVM、TASO、Stream-K。

### 优先级 C：对比与新近风险扫描（约 8–12 篇）
Kimi Linear、Ada-MK、Execution-State Capsules、Memory-Bound but Not Bandwidth-Limited、DeltaLog、ReplaySSM、近期 CUDA Graph/mega-kernel/pre-fill papers。2026 预印本必须核对投稿前最新版本、作者、venue 和审稿状态。

### 引用使用规则

- [ ] 每一条引用必须支持紧邻的技术事实或差异判断。
- [ ] 不以高 citation count 代替相关性；不在 Introduction 堆引用。
- [ ] 不把 2026 年未审稿预印本写成公认标准或 peer-reviewed prior work。
- [ ] 对最新直接竞争工作做一次投稿前刷新搜索，截止到投稿前一周。
- [ ] DOI/venue 有冲突时优先出版社/会议 proceedings 的正式 citation；BibTeX 是候选元数据，作者提交前逐项校对。

---

## 7. 正向叙事与 claim calibration

| 想表达的正向点 | 可写到什么程度 | 不允许升级成 |
|---|---|---|
| 两个 checkpoint 的 2.621× / 2.782× TPOT | 指定 D=256 GDN family、batch=1、RTX 3050 Ti、16-step greedy decode | 对所有 LLM、所有 GDN、所有 GPU 的普遍加速 |
| CUDA Graph 路径明显优于 eager fused-conv | A3 vs A2 的对照支持 Graph execution 对该 runtime 有很大贡献 | “2.7× 全部来自 CUDA Graph” |
| 50/50 correctness | Graph vs fused-conv eager 的 token/state-chain/first-logit 一致 | 四个 arm 全相同或 baseline 50/50 |
| Full-state 5/5 | 独立 n=5、steps1/2/4/8/16 的全状态 exact | n=50 full-tensor equality |
| 跨 checkpoint 复现 | 两个独立同 family D=256 checkpoint 结果都超过 gate | cross-architecture 或 all-linear-attention generalization |
| E36 请求结果 | 单文本 exploratory case study 中的 warm/cold request latency 变化 | 代表性生产流量、可靠总体请求 speedup 或显著性检验 |
| 显存约 1.66 GiB | 指定两 checkpoint/运行配置下观察到的 peak allocation | 任意序列长度/batch/GPU 的固定内存需求 |

---

## 8. 最终写作工作流

### Phase A：作者填证据卡（先写事实，不写论文句子）

- [ ] 每个 claim 一行：claim ID、具体表述、证据文件、JSON 路径、seed 数、CI、scope、限制。
- [ ] 由作者确定主方法命名和一张最终 state lifecycle 图。
- [ ] 将 60 篇参考分成“必引、可能引用、仅用于 novelty scan”，避免引用堆砌。
- [ ] 对 Execution-State Capsules/MPK/PyGraph/FlashInfer/DeltaLog/ReplaySSM 完成逐篇全文核验并写差异矩阵。
- [ ] 冻结主张列表后再写每段首句（每段只传达一个信息）。

### Phase B：作者完成六节初稿

- [ ] Abstract：单段、约 150–200 words，Setting → Gap → Method → Result；只放一至两个 headline numbers；E36 不作为 headline。
- [ ] Introduction：按 5 段计划组织，不要写综述式大段背景。
- [ ] Related Work：必须包含最接近 work 的 direct comparison，而不是把引用都移到 Supplement。
- [ ] Methods：逐组件写“为什么需要 → 机制 → 保证的性质”；所有方程来自实现或原始论文。
- [ ] Experiment：只写一份清楚的 protocol definition；baseline 和 TPOT 定义不能散落在结果段反复解释。
- [ ] Results：先 claim 后证据；完整四臂消融、双 checkpoint、correctness/full-state、E36 exploratory。
- [ ] Conclusion：只复述已经证明的范围。
- [ ] Limitations：按上节要求，放在 References 前，仅写局限。

### Phase C：独立校对与投稿包检查

- [ ] 每一个数字都从 raw JSON 重新生成；主文、表、图、abstract、conclusion 完全一致。
- [ ] 50-seed 的统计脚本使用相同 upper-median 口径；额外附 conventional median sensitivity。
- [ ] seed divergence 明确写清，不使用“all-arm bit-exact”。
- [ ] 用正式会议版/最新版本更新 60 篇中的作者、页码、venue、DOI。
- [ ] 检查匿名，包括仓库 URL、内部盘符、Windows 路径、作者姓名、commit metadata。
- [ ] ACL review 模板开启 review mode，line numbers 显示；限制页数时不把 Limitations/References 算入正文限制。
- [ ] Limitations 在 Conclusion 之后、References 之前；内容只讨论局限，不加新实验/分析。
- [ ] 重新编译 PDF；检查 unresolved citations/references、overfull boxes、字体嵌入、实际 PDF 页数和 hash。
- [ ] 更新 Responsible NLP checklist；AI 使用披露、model/license、prompt/source text、计算预算与环境字段都与最终稿一致。
- [ ] 不要在公开版本泄露私有 repo branch、作者身份、内部 drive 路径或非匿名审稿链接。

---

## 9. 需要作者最后确认/补齐的事实

这些项目不阻止先写骨架，但在稿件冻结前必须完成：

1. GDN-340M 与 Kestrel 的模型卡/正式 checkpoint provenance、作者/机构与许可的最终引用格式。
2. 两个 WP5 protocol 的完整硬件驱动、操作系统、CUDA runtime、GPU clock/power 状态是否足以复现；若没有，补充环境记录。
3. confirmatory prompt/token 序列的来源、长度、随机化方式与 seed 的语义定义。
4. Graph/capture 与 eager 的计时边界、同步点、是否含 argmax().item()、是否包含 static token write；绝对 TPOT 必须能由原始记录重现。
5. 50/50 state-chain 摘要字段定义和 full-state tensor 检查的精确对照路径。
6. E36 tensor_ms 排除是否是有意的 one-time CUDA context startup；若是，需在代码/文档中解释并提供严格 warm-request/cold-process 分界；若不是，重新计时。
7. 当前新稿是否会在主文保留 E36。建议保留为 exploratory request case study，而不是主 headline。
8. 对 Execution-State Capsules 的全文与最新状态完成 novelty review；如其发表版本与当前 arXiv 不同，应以最终版本更新差异表。
9. 最终 ACL 周期、ARR 规则、reviewer/service contributor 与 OpenReview 操作再做一轮政策核验。

---

## 10. 本计划依据与可追溯入口

- 当前提交：https://github.com/TianZH-XJU/SEAL/commit/421dc6eb641596623c819db9efcc65f252f4b6ef
- ACL 包标签：https://github.com/TianZH-XJU/SEAL/tree/v2.4-acl-package
- E32：submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md
- E34：submission/artifacts/E34_KESTREL_RUNTIME_EVIDENCE.md
- E36：submission/artifacts/E36_REAL_REQUEST_EVIDENCE.md
- Package audit：reviews/package_audit_v2.4_20261209.md
- Responsible NLP checklist：submission/artifacts/RESPONSIBLE_NLP_CHECKLIST.md
- 60-paper catalog：submission/planning/ACL_60_REFERENCE_CATALOG.md
- Writing skill：https://github.com/gulucaptain/Best-Paper-Writing-Skill
- Prior full-text reviewed related-work notes：https://app.undermind.ai/projects/c21494e2-979c-4751-a907-f9ada0cf17f6?path=%2Fphase2_literature%2Frelated_work_notes.md

**最终判断**：这项工作适合组织成一篇 scope 清晰、实验链条强、结论积极但不过度外推的 ACL 2027 efficient NLP systems paper。接收与否仍取决于 novelty positioning、主文表达、baseline 可比性和最终审稿；五角色 SIGN 与 manifest PASS 只能证明约定范围内的证据链完整，不能替代 ACL reviewer 对创新性与重要性的判断。
