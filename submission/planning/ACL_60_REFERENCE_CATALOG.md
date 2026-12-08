# ACL 2027 Related-Work Reference Catalog — 60 Papers

本目录恰好包含 **60 篇候选文献**，作为论文写作与 novelty audit 的文献池；不是要求把 60 篇全部引用进正文。建议主文选用约 25–35 篇，其余用于扩展阅读和投稿前检索。条目通过 Undermind 的文献检索/metadata lookup 核对；作者列表以 et al. 表示的条目请用正式 proceedings 最终核对。2025/2026 arXiv 预印本须检查投稿前是否已有正式版本。BibTeX 对应文件：acl_60_references.bib。

## A. Transformer、linear attention、recurrent/SSM 架构（16 篇）

1. **[Vas17]** Ashish Vaswani et al. *Attention Is All You Need*. NeurIPS, 2017, pp. 5998–6008. DOI: https://doi.org/10.48550/arXiv.1706.03762. Transformer/self-attention 基础。建议：Introduction / Related Work。
2. **[Sch21]** Imanol Schlag, Kazuki Irie, Jürgen Schmidhuber. *Linear Transformers Are Secretly Fast Weight Programmers*. ICML, 2021, pp. 9355–9366. URL: https://arxiv.org/abs/2102.11174. Linear attention 与 fast-weight/recurrent interpretation。建议：Related Work。
3. **[Pen21]** Hao Peng et al. *Random Feature Attention*. 2021. DOI: https://doi.org/10.48550/arXiv.2103.02143. Kernel/random-feature linear attention。建议：Related Work。
4. **[Cho20]** Krzysztof Choromanski et al. *Rethinking Attention with Performers*. 2020. DOI: https://doi.org/10.48550/arXiv.2009.14794. FAVOR+/random feature attention。建议：Related Work。
5. **[Sun23]** Yutao Sun et al. *Retentive Network: A Successor to Transformer for Large Language Models*. 2023. URL: https://arxiv.org/abs/2307.08621. Recurrent/parallel/recurrent retention model。建议：Related Work。
6. **[Yan23b]** Songlin Yang et al. *Gated Linear Attention Transformers with Hardware-Efficient Training*. 2023. DOI: https://doi.org/10.48550/arXiv.2312.06635. GLA 架构与 hardware-efficient training。建议：Introduction / Related Work。
7. **[Gu23]** Albert Gu and Tri Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. 2023. URL: https://arxiv.org/abs/2312.00752. Selective SSM 与 recurrent inference。建议：Related Work。
8. **[Dao24]** Tri Dao and Albert Gu. *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*. 2024. URL: https://arxiv.org/abs/2405.21060. SSM/attention duality 与算法。建议：Related Work。
9. **[Yan24b]** Songlin Yang et al. *Parallelizing Linear Transformers with the Delta Rule over Sequence Length*. 2024. DOI: https://doi.org/10.48550/arXiv.2406.06484. Delta Rule 的并行化与 chunkwise 算法。建议：Related Work。
10. **[Yan24e]** Song-Lin Yang, Jan Kautz, Ali Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule*. 2024. DOI: https://doi.org/10.48550/arXiv.2412.06464. 本文模型族最直接的架构背景之一。建议：Introduction / Related Work。
11. **[Zha25f]** Yu Zhang et al. *Kimi Linear: An Expressive, Efficient Attention Architecture*. 2025. DOI: https://doi.org/10.48550/arXiv.2510.26692. 新近 linear attention 架构对照；核对最新版本。建议：Related Work / novelty scan。
12. **[Qin23]** Zhen Qin et al. *TransNormerLLM: A Faster and Better Large Language Model with Improved TransNormer*. 2023. URL: https://arxiv.org/abs/2307.14995. 高效 linear Transformer 架构背景。建议：Related Work。
13. **[Aro24c]** Simran Arora et al. *Simple Linear Attention Language Models Balance the Recall-Throughput Tradeoff*. ICML, 2024. URL: https://www.semanticscholar.org/paper/a38b4b0c28669ce19e8dcc38e37002c40c9d97a9. Linear attention 的 recall/throughput 权衡。建议：Related Work。
14. **[Qin24]** Zhen Qin et al. *Lightning Attention-2: A Free Lunch for Handling Unlimited Sequence Lengths in Large Language Models*. 2024. DOI: https://doi.org/10.48550/arXiv.2401.04658. Linear attention 长序列算法与 kernel。建议：Related Work。
15. **[Ren24]** Liliang Ren et al. *Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling*. 2024. DOI: https://doi.org/10.48550/arXiv.2406.07522. Hybrid recurrent/attention architecture。建议：Related Work。
16. **[Aue24]** Andreas Auer et al. *xLSTM: Extended Long Short-Term Memory*. NeurIPS 37, 2024. DOI: https://doi.org/10.52202/079017-3417. Recurrent sequence model 背景。建议：Related Work。

## B. GPU algorithms、kernel fusion 与 recurrent kernels（11 篇）

17. **[Dao22]** Tri Dao et al. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. 2022. arXiv:2205.14135. URL: https://arxiv.org/abs/2205.14135. IO-aware tiling 与 kernel design 背景。建议：Related Work。
18. **[Dao23]** Tri Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. 2023. DOI: https://doi.org/10.48550/arXiv.2307.08691. GPU parallelism 与 work partitioning。建议：Related Work。
19. **[Sha24]** Jay Shah et al. *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*. 2024. DOI: https://doi.org/10.48550/arXiv.2407.08608. 现代 GPU asynchronous/low-precision kernels。建议：Related Work。
20. **[Hon23]** Ke Hong et al. *FlashDecoding++: Faster Large Language Model Inference on GPUs*. 2023. DOI: https://doi.org/10.48550/arXiv.2311.01282. 低延迟 decoding kernels。建议：Related Work。
21. **[Bec25]** Maximilian Beck et al. *Tiled Flash Linear Attention: More Efficient Linear RNN and xLSTM Kernels*. 2025. DOI: https://doi.org/10.48550/arXiv.2503.14376. Recurrent/linear RNN kernel。建议：Related Work / novelty scan。
22. **[Pop24]** Korbinian Pöppel, Maximilian Beck, Sepp Hochreiter. *FlashRNN: I/O-Aware Optimization of Traditional RNNs on Modern Hardware*. 2024 preprint / ICLR-era work. URL: https://arxiv.org/abs/2412.07752. Recurrent state kernel optimization。建议：Related Work。
23. **[Til19]** Phil Tillet, Hsiang-Tsung Kung, David Cox. *Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*. 2019. DOI: https://doi.org/10.1145/3315508.3329973. Triton kernel development/compiler 背景。建议：Methods / Related Work。
24. **[Hsu24]** Pin-Lun Hsu et al. *Liger Kernel: Efficient Triton Kernels for LLM Training*. 2024. DOI: https://doi.org/10.48550/arXiv.2410.10989. Triton kernel engineering 相关工作；任务主要是 training。建议：Related Work。
25. **[Osa23]** Muhammad Osama et al. *Stream-K: Work-Centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU*. PPoPP, 2023. DOI: https://doi.org/10.1145/3572848.3577479. GPU work scheduling 和 tiled execution。建议：Related Work。
26. **[Fra24]** Elias Frantar et al. *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*. PPoPP-era proceedings metadata. DOI: https://doi.org/10.1145/3710848.3710871. 低比特 autoregressive kernel/weight layout 背景；不是本文精度路径。建议：Related Work。
27. **[Mil18]** Maxim Milakov and N. Gimelshein. *Online Normalizer Calculation for Softmax*. 2018. DOI: https://doi.org/10.48550/arXiv.1805.02867. 在线归一化与 kernel fusion 的早期相关技术。建议：Related Work（仅当方法说明确需要）。

## C. LLM serving、prefill/decode、batching 与 decoding systems（16 篇）

28. **[Kwo23]** Woosuk Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP, 2023. DOI: https://doi.org/10.1145/3600006.3613165. KV-cache memory management。建议：Related Work。
29. **[Yu22]** Gyeong-In Yu et al. *Orca: A Distributed Serving System for Transformer-Based Generative Models*. OSDI, 2022, pp. 521–538. URL: https://www.semanticscholar.org/paper/9d7a75601e0e50dd68d40cfb8ef0e891dad797a6. Iteration-level serving scheduler。建议：Related Work。
30. **[Agr23]** Amey Agrawal et al. *SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills*. 2023. DOI: https://doi.org/10.48550/arXiv.2308.16369. Chunked prefill/decode scheduling。建议：Related Work / Limitations。
31. **[Zho24b]** Yin-Min Zhong et al. *DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized Large Language Model Serving*. OSDI, 2024. DOI: https://doi.org/10.48550/arXiv.2401.09670. Prefill/decode disaggregation。建议：Related Work / Limitations。
32. **[Pat23]** Parth Patel et al. *Splitwise: Efficient Generative LLM Inference Using Phase Splitting*. ISCA, 2024. DOI: https://doi.org/10.1109/ISCA59077.2024.00019. Prefill/decode phase splitting。建议：Related Work / Limitations。
33. **[Zhe23b]** Lianmin Zheng et al. *SGLang: Efficient Execution of Structured Language Model Programs*. NeurIPS, 2024. DOI: https://doi.org/10.52202/079017-2000. Serving runtime 与 structured generation。建议：Related Work。
34. **[Che23d]** Lequn Chen et al. *Punica: Multi-Tenant LoRA Serving*. 2023. DOI: https://doi.org/10.48550/arXiv.2310.18547. Multi-tenant serving context。建议：Related Work（如需）。
35. **[She23]** Ying Sheng et al. *High-Throughput Generative Inference of Large Language Models with a Single GPU*. ICML, 2023. DOI: https://doi.org/10.48550/arXiv.2303.06865. 即 FlexGen，用于 single-GPU inference/throughput 背景。建议：Related Work。
36. **[Son23]** Yi-Xin Song et al. *PowerInfer: Fast Large Language Model Serving with a Consumer-Grade GPU*. SOSP, 2024. DOI: https://doi.org/10.1145/3694715.3695964. Consumer GPU LLM serving。建议：Related Work。
37. **[Hol24]** Connor Holmes et al. *DeepSpeed-FastGen: High-Throughput Text Generation for LLMs via MII and DeepSpeed-Inference*. 2024. DOI: https://doi.org/10.48550/arXiv.2401.08671. Serving throughput and dynamic batching。建议：Related Work。
38. **[Lev22]** Yaniv Leviathan, Matan Kalman, Yossi Matias. *Fast Inference from Transformers via Speculative Decoding*. ICML, 2023 proceedings. DOI: https://doi.org/10.48550/arXiv.2211.17192. Decoding acceleration 的另一条路线。建议：Related Work。
39. **[Che23e]** Charlie Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling*. 2023. DOI: https://doi.org/10.48550/arXiv.2302.01318. Speculative sampling。建议：Related Work。
40. **[Mia23]** Xu-Peng Miao et al. *SpecInfer: Accelerating Large Language Model Serving with Tree-Based Speculative Inference and Verification*. ASPLOS, 2024. DOI: https://doi.org/10.1145/3620666.3651335. Tree-based speculative decoding。建议：Related Work。
41. **[Cai24b]** Tianle Cai et al. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*. ICML, 2024. DOI: https://doi.org/10.48550/arXiv.2401.10774. Multi-token decoding proposal。建议：Related Work。
42. **[Li24l]** Yuhui Li et al. *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*. ICML, 2024. DOI: https://doi.org/10.48550/arXiv.2401.15077. Feature-level speculative decoding。建议：Related Work。
43. **[Li24m]** Yuhui Li et al. *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees*. EMNLP, 2024. DOI: https://doi.org/10.48550/arXiv.2406.16858. Dynamic draft-tree decoding。建议：Related Work。
44. **[Qin24]** Zhen Qin et al. *Lightning Attention-2: A Free Lunch for Handling Unlimited Sequence Lengths in Large Language Models*. 2024. DOI: https://doi.org/10.48550/arXiv.2401.04658. 用于 sequence-length scaling；此项同时属于 architecture/kernel 交叉类，可按叙事选择引用。

## D. CUDA Graph、runtime、mega-kernel 与 recurrent state lifecycle（10 篇，novelty 重点）

45. **[Gho25]** Abhishek Ghosh et al. *PyGraph: Robust Compiler Support for CUDA Graphs in PyTorch*. 2025. DOI: https://doi.org/10.48550/arXiv.2503.19779. Graph capture 地址/参数约束直接相关。建议：Related Work。
46. **[Ye25b]** Zihao Ye et al. *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*. 2025. DOI: https://doi.org/10.48550/arXiv.2501.01005. Graph-friendly attention workspace 与 inference engine。建议：Related Work。
47. **[Zhe23d]** Bojian Zheng et al. *Grape: Practical and Efficient Graph-Based Executions for Dynamic Deep Neural Networks on GPUs*. MICRO, 2023. DOI: https://doi.org/10.1145/3613424.3614248. Dynamic GPU graph execution。建议：Related Work。
48. **[Che25d]** Xin-Hao Cheng et al. *MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs*. OSDI, 2025. URL: https://arxiv.org/abs/2512.22219. Persistent task-graph/mega-kernel execution；检查最终 OSDI proceedings 版本。建议：Related Work / novelty scan。
49. **[Nru25]** Aniruddha Nrusimha et al. *FlashFormer: Whole-Model Kernels for Efficient Low-Batch Inference*. 2025. DOI: https://doi.org/10.48550/arXiv.2505.22758. Low-batch whole-model kernel 对照。建议：Related Work。
50. **[Don26b]** Wenxin Dong et al. *Ada-MK: Adaptive MegaKernel Optimization via Automated DAG-Based Search for LLM Inference*. 2026 preprint. DOI: https://doi.org/10.48550/arXiv.2605.11581. 新近 mega-kernel 工作；投稿前核验状态。建议：novelty scan。
51. **[Su26d]** Liangkuan Su. *Execution-State Capsules: Graph-Bound Execution-State Checkpoint and Restore for Low-Latency, Small-Batch, On-Device Physical-AI Serving*. 2026 preprint. DOI: https://doi.org/10.48550/arXiv.2606.20537. **最接近的 stateful graph work 之一，必须全文审阅与正面比较。** 建议：Related Work / novelty gate。
52. **[Che26af]** J. Chen. *Memory-Bound but Not Bandwidth-Limited: The Physical AI Inference Gap in Batch-1 LLM Decode*. 2026 preprint. DOI: https://doi.org/10.48550/arXiv.2605.30571. Batch-1 decode bottleneck 对硬件和模型结构敏感。建议：Related Work / claim boundary。
53. **[Lin26d]** Jun-Qing Lin et al. *DeltaLog: Deferred Materialization of Recurrent States for Linear Attention Decoding*. 2026 preprint. DOI: https://doi.org/10.48550/arXiv.2608.15533. Recurrent state representation/materialization；必须比较。建议：Related Work / novelty scan。
54. **[Lio26]** Ze-Wei Liou et al. *ReplaySSM: Cache SSM Inputs, Not State*. 2026 preprint. URL: https://arxiv.org/abs/2610.13778. State reuse/replay 新近路线，核验最新版本。建议：Related Work / novelty scan。

## E. 编译、内存算法、实验报告与可复现性（6 篇）

55. **[Che18e]** Tianqi Chen et al. *TVM: An Automated End-to-End Optimizing Compiler for Deep Learning*. OSDI, 2018. URL: https://arxiv.org/abs/1802.04799. Compiler/runtime auto optimization 背景。建议：Related Work。
56. **[Rab21]** Michael Rabe and Charles Staats. *Self-Attention Does Not Need O(n²) Memory*. 2021. URL: https://arxiv.org/abs/2112.05682. Attention memory algorithm；若涉及 IO/memory 分析再引用。
57. **[Jia19b]** Zhihao Jia et al. *TASO: Optimizing Deep Learning Computation with Automatic Generation of Graph Substitutions*. SOSP, 2019. DOI: https://doi.org/10.1145/3341301.3359630. Graph-level optimization 与 equivalence。建议：Related Work。
58. **[Ulm22]** Dennis Ulmer et al. *Experimental Standards for Deep Learning in Natural Language Processing Research*. Findings of EMNLP, 2022. DOI: https://doi.org/10.18653/v1/2022.findings-emnlp.196. 实验报告、统计与 NLP reproducibility。建议：Experiment。
59. **[Dod19]** Jesse Dodge et al. *Show Your Work: Improved Reporting of Experimental Results*. EMNLP, 2019, pp. 2185–2194. DOI: https://doi.org/10.18653/v1/D19-1224. 透明报告和实验可核验性。建议：Experiment。
60. **[Bid24]** Stella Biderman et al. *Lessons from the Trenches on Reproducible Evaluation of Language Models*. 2024. DOI: https://doi.org/10.48550/arXiv.2405.14782. LLM evaluation reproducibility。建议：Experiment。

## 使用建议

**优先精读（约 23 篇）**：Yan23b, Gu23, Dao24, Yan24b, Yan24e, Sch21, Sun23, Bec25, Pop24, Dao22, Dao23, Hon23, Ye25b, Gho25, Su26d, Che25d, Nru25, Lin26d, Lio26, Agr23, Zho24b, Ulm22, Dod19。

**Related Work 可选扩展**：Vas17, Pen21, Cho20, Zha25f, Qin23, Aro24c, Ren24, Aue24, Sha24, Kwo23, Yu22, Pat23, Zhe23b, Son23, She23, Fra24, Hol24, Deh21, Che18e, Jia19b, Til19, Hsu24, Osa23, Mil18, Rab21。

**投稿前刷新搜索**：Ada-MK、Execution-State Capsules、DeltaLog、ReplaySSM、FlashInfer、PyGraph，以及所有 2026 预印本。检查它们在投稿前是否已有正式版本，若已发表则引用正式版本。60 篇是候选池，不是 citation quota。
