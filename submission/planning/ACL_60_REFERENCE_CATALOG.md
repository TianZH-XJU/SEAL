# ACL 2027 Related-Work Reference Catalog (60 papers)

本目录是写作候选池，不是要求将 60 篇全部塞进论文。建议正文引用约 25–35 篇，其余用于扩展 related work 和 novelty scan。条目通过 Undermind 文献检索/metadata lookup 核对；其中 DOI、arXiv 和 venue 字段应在最终稿提交前再对照出版社/会议 proceedings。2026 年工作属于新近预印本候选，除非已核验正式发表状态，否则正文需标记为 preprint。

## A. Transformer、linear attention、recurrent/SSM 架构

1. **[Vas17]** Ashish Vaswani et al. *Attention Is All You Need*. NeurIPS, 2017, pp. 5998–6008. DOI: https://doi.org/10.48550/arXiv.1706.03762. 用于定义 Transformer/self-attention 的起点。建议：Introduction / Related Work。
2. **[Sch21]** Imanol Schlag, Kazuki Irie, Jürgen Schmidhuber. *Linear Transformers Are Secretly Fast Weight Programmers*. ICML, 2021, pp. 9355–9366. URL: https://arxiv.org/abs/2102.11174. 用于 linear attention 与 fast-weight/recurrent interpretation。建议：Related Work。
3. **[Pen21]** Hao Peng et al. *Random Feature Attention*. 2021. DOI: https://doi.org/10.48550/arXiv.2103.02143. 用于 kernel/random-feature linear attention。建议：Related Work。
4. **[Cho20]** Krzysztof Choromanski et al. *Rethinking Attention with Performers*. 2020. DOI: https://doi.org/10.48550/arXiv.2009.14794. 用于 FAVOR+/random feature attention。建议：Related Work。
5. **[Sun23]** Yutao Sun et al. *Retentive Network: A Successor to Transformer for Large Language Models*. 2023. URL: https://arxiv.org/abs/2307.08621. 用于 recurrent/parallel/recurrent retention model。建议：Related Work。
6. **[Yan23b]** Songlin Yang et al. *Gated Linear Attention Transformers with Hardware-Efficient Training*. 2023. DOI: https://doi.org/10.48550/arXiv.2312.06635. 用于 GLA 架构与 hardware-efficient training。建议：Introduction / Related Work。
7. **[Gu23]** Albert Gu and Tri Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. 2023. URL: https://arxiv.org/abs/2312.00752. 用于 selective SSM 与 recurrent inference。建议：Related Work。
8. **[Dao24]** Tri Dao and Albert Gu. *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*. 2024. URL: https://arxiv.org/abs/2405.21060. 用于 SSM/attention duality 与算法。建议：Related Work。
9. **[Yan24b]** Songlin Yang et al. *Parallelizing Linear Transformers with the Delta Rule over Sequence Length*. 2024. DOI: https://doi.org/10.48550/arXiv.2406.06484. 用于 Delta Rule 的并行化与 chunkwise 算法。建议：Related Work。
10. **[Yan24e]** Song-Lin Yang, Jan Kautz, Ali Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule*. 2024. DOI: https://doi.org/10.48550/arXiv.2412.06464. 本文模型族最直接的架构背景之一。建议：Introduction / Related Work。
11. **[Zha25f]** Yu Zhang et al. *Kimi Linear: An Expressive, Efficient Attention Architecture*. 2025. DOI: https://doi.org/10.48550/arXiv.2510.26692. 用于新近 linear attention 架构对照；核对最新版本。建议：Related Work / novelty scan。
12. **[Qin23]** Zhen Qin et al. *TransNormerLLM: A Faster and Better Large Language Model with Improved TransNormer*. 2023. URL: https://arxiv.org/abs/2307.14995. 用于高效 linear Transformer 架构背景。建议：Related Work。
13. **[Aro24c]** Simran Arora et al. *Simple Linear Attention Language Models Balance the Recall-Throughput Tradeoff*. ICML, 2024. URL: https://www.semanticscholar.org/paper/a38b4b0c28669ce19e8dcc38e37002c40c9d97a9. 用于 linear attention 的 recall/throughput 权衡。建议：Related Work。
14. **[Qin24]** Zhen Qin et al. *Lightning Attention-2: A Free Lunch for Handling Unlimited Sequence Lengths in Large Language Models*. 2024. DOI: https://doi.org/10.48550/arXiv.2401.04658. 用于 linear attention 的长序列算法与 kernel。建议：Related Work。
15. **[Ren24]** Liliang Ren et al. *Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling*. 2024. DOI: https://doi.org/10.48550/arXiv.2406.07522. 用于 hybrid recurrent/attention architecture。建议：Related Work。
16. **[Aue24]** Andreas Auer et al. *xLSTM: Extended Long Short-Term Memory*. NeurIPS 37, 2024. DOI: https://doi.org/10.52202/079017-3417. 用于 recurrent sequence model 背景。建议：Related Work。
17. **[Meh22]** Albert Mehta et al. *Long Range Language Modeling via Gated State Spaces*. 2022. DOI: https://doi.org/10.48550/arXiv.2206.13947. 用于 gated state-space models。建议：Related Work。

## B. GPU algorithms、kernel fusion 与 recurrent kernels

18. **[Dao22]** Tri Dao et al. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. 2022. arXiv:2205.14135. URL: https://arxiv.org/abs/2205.14135. 用于 IO-aware tiling 与 kernel design 背景。建议：Related Work。
19. **[Dao23]** Tri Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. 2023. DOI: https://doi.org/10.48550/arXiv.2307.08691. 用于 GPU parallelism 与 work partitioning。建议：Related Work。
20. **[Sha24]** Jay Shah et al. *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*. 2024. DOI: https://doi.org/10.48550/arXiv.2407.08608. 用于现代 GPU asynchronous/low-precision kernels。建议：Related Work。
21. **[Hon23]** Ke Hong et al. *FlashDecoding++: Faster Large Language Model Inference on GPUs*. 2023. DOI: https://doi.org/10.48550/arXiv.2311.01282. 用于低延迟 decoding kernels。建议：Related Work。
22. **[Bec25]** Maximilian Beck et al. *Tiled Flash Linear Attention: More Efficient Linear RNN and xLSTM Kernels*. 2025. DOI: https://doi.org/10.48550/arXiv.2503.14376. 与 recurrent/linear RNN kernel 直接相关。建议：Related Work / novelty scan。
23. **[Pop24]** Korbinian Pöppel, Maximilian Beck, Sepp Hochreiter. *FlashRNN: I/O-Aware Optimization of Traditional RNNs on Modern Hardware*. ICLR, 2025 version of 2024 preprint. URL: https://arxiv.org/abs/2412.07752. 用于 recurrent state kernel optimization。建议：Related Work。
24. **[Til19]** Phil Tillet, Hsiang-Tsung Kung, David Cox. *Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*. 2019. DOI: https://doi.org/10.1145/3315508.3329973. 用于 Triton kernel development/compiler 背景。建议：Methods / Related Work。
25. **[Hsu24]** Pin-Lun Hsu et al. *Liger Kernel: Efficient Triton Kernels for LLM Training*. 2024. DOI: https://doi.org/10.48550/arXiv.2410.10989. 用于 Triton kernel engineering 相关工作；注意论文任务主要是 training。建议：Related Work。
26. **[Osa23]** Muhammad Osama et al. *Stream-K: Work-Centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU*. PPoPP, 2023. DOI: https://doi.org/10.1145/3572848.3577479. 用于 GPU work scheduling 和 tiled execution。建议：Related Work。
27. **[Fra24]** Elias Frantar et al. *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*. PPoPP, 2025 proceedings metadata. DOI: https://doi.org/10.1145/3710848.3710871. 用于低比特 autoregressive kernel/weight layout 背景；不是本方法的精度路径。建议：Related Work。
28. **[Mil18]** Maxim Milakov and N. Gimelshein. *Online Normalizer Calculation for Softmax*. 2018. DOI: https://doi.org/10.48550/arXiv.1805.02867. 用于在线归一化与 kernel fusion 的早期相关技术。建议：Related Work（仅当方法说明确实需要）。

## C. LLM serving、prefill/decode、batching 与 decoding systems

29. **[Yu22]** Gyeong-In Yu et al. *Orca: A Distributed Serving System for Transformer-Based Generative Models*. OSDI, 2022, pp. 521–538. URL: https://www.semanticscholar.org/paper/9d7a75601e0e50dd68d40cfb8ef0e891dad797a6. 用于 iteration-level serving scheduler。建议：Related Work。
30. **[Kwo23]** Woosuk Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP, 2023. DOI: https://doi.org/10.1145/3600006.3613165. 用于 KV-cache memory management。建议：Related Work。
31. **[Agr23]** Amey Agrawal et al. *SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills*. 2023. DOI: https://doi.org/10.48550/arXiv.2308.16369. 用于 chunked prefill/decode scheduling。建议：Related Work / Limitations。
32. **[Zho24b]** Yin-Min Zhong et al. *DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized Large Language Model Serving*. OSDI, 2024. DOI: https://doi.org/10.48550/arXiv.2401.09670. 用于 prefill/decode disaggregation。建议：Related Work / Limitations。
33. **[Pat23]** Parth Patel et al. *Splitwise: Efficient Generative LLM Inference Using Phase Splitting*. ISCA, 2024. DOI: https://doi.org/10.1109/ISCA59077.2024.00019. 用于 prefill/decode phase splitting。建议：Related Work / Limitations。
34. **[Zhe23b]** Lianmin Zheng et al. *SGLang: Efficient Execution of Structured Language Model Programs*. NeurIPS, 2024. DOI: https://doi.org/10.52202/079017-2000. 用于 serving runtime 与 structured generation。建议：Related Work。
35. **[Che23d]** Lequn Chen et al. *Punica: Multi-Tenant LoRA Serving*. 2023. DOI: https://doi.org/10.48550/arXiv.2310.18547. 用于 multi-tenant serving context。建议：Related Work（如需）。
36. **[She23]** Ying Sheng et al. *High-Throughput Generative Inference of Large Language Models with a Single GPU*. ICML, 2023. DOI: https://doi.org/10.48550/arXiv.2303.06865. 即 FlexGen，用于 single-GPU inference/throughput 背景。建议：Related Work。
37. **[Son23]** Yi-Xin Song et al. *PowerInfer: Fast Large Language Model Serving with a Consumer-Grade GPU*. SOSP, 2024. DOI: https://doi.org/10.1145/3694715.3695964. 用于 consumer GPU LLM serving。建议：Related Work。
38. **[Hol24]** Connor Holmes et al. *DeepSpeed-FastGen: High-Throughput Text Generation for LLMs via MII and DeepSpeed-Inference*. 2024. DOI: https://doi.org/10.48550/arXiv.2401.08671. 用于 serving throughput and dynamic batching。建议：Related Work。
39. **[Lev22]** Yaniv Leviathan, Matan Kalman, Yossi Matias. *Fast Inference from Transformers via Speculative Decoding*. ICML, 2023 proceedings. DOI: https://doi.org/10.48550/arXiv.2211.17192. 用于 decoding acceleration 的另一条路线。建议：Related Work。
40. **[Che23e]** Charlie Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling*. 2023. DOI: https://doi.org/10.48550/arXiv.2302.01318. 用于 speculative sampling。建议：Related Work。
41. **[Mia23]** Xu-Peng Miao et al. *SpecInfer: Accelerating Large Language Model Serving with Tree-Based Speculative Inference and Verification*. ASPLOS, 2024. DOI: https://doi.org/10.1145/3620666.3651335. 用于 tree-based speculative decoding。建议：Related Work。
42. **[Cai24b]** Tianle Cai et al. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*. ICML, 2024. DOI: https://doi.org/10.48550/arXiv.2401.10774. 用于 multi-token decoding proposal。建议：Related Work。
43. **[Li24l]** Yuhui Li et al. *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*. ICML, 2024. DOI: https://doi.org/10.48550/arXiv.2401.15077. 用于 feature-level speculative decoding。建议：Related Work。
44. **[Li24m]** Yuhui Li et al. *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees*. EMNLP, 2024. DOI: https://doi.org/10.48550/arXiv.2406.16858. 用于 dynamic draft-tree decoding。建议：Related Work。

## D. CUDA Graph、runtime、mega-kernel 与 recurrent state lifecycle（最需核实）

45. **[Gho25]** Abhishek Ghosh et al. *PyGraph: Robust Compiler Support for CUDA Graphs in PyTorch*. 2025. DOI: https://doi.org/10.48550/arXiv.2503.19779. 对 graph capture 地址/参数约束直接相关。建议：Related Work。
46. **[Ye25b]** Zihao Ye et al. *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*. 2025. DOI: https://doi.org/10.48550/arXiv.2501.01005. 用于 graph-friendly attention workspace 与 inference engine。建议：Related Work。
47. **[Zhe23d]** Bojian Zheng et al. *Grape: Practical and Efficient Graph-Based Executions for Dynamic Deep Neural Networks on GPUs*. MICRO, 2023. DOI: https://doi.org/10.1145/3613424.3614248. 用于 dynamic GPU graph execution。建议：Related Work。
48. **[Che25d]** Xin-Hao Cheng et al. *MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs*. OSDI, 2025. URL: https://arxiv.org/abs/2512.22219. 用于 persistent task-graph/mega-kernel execution；检查最终 OSDI proceedings 版本。建议：Related Work / novelty scan。
49. **[Nru25]** Aniruddha Nrusimha et al. *FlashFormer: Whole-Model Kernels for Efficient Low-Batch Inference*. 2025. DOI: https://doi.org/10.48550/arXiv.2505.22758. 用于低 batch whole-model kernel 对照。建议：Related Work。
50. **[Don26b]** Wenxin Dong et al. *Ada-MK: Adaptive MegaKernel Optimization via Automated DAG-Based Search for LLM Inference*. 2026 preprint. DOI: https://doi.org/10.48550/arXiv.2605.11581. 新近 mega-kernel 工作；投稿前核验状态。建议：novelty scan。
51. **[Su26d]** Liangkuan Su. *Execution-State Capsules: Graph-Bound Execution-State Checkpoint and Restore for Low-Latency, Small-Batch, On-Device Physical-AI Serving*. 2026 preprint. DOI: https://doi.org/10.48550/arXiv.2606.20537. **最接近的 stateful graph work 之一，必须全文审阅与正面比较。** 建议：Related Work / novelty gate。
52. **[Che26af]** J. Chen. *Memory-Bound but Not Bandwidth-Limited: The Physical AI Inference Gap in Batch-1 LLM Decode*. 2026 preprint. DOI: https://doi.org/10.48550/arXiv.2605.30571. 用于说明 batch-1 decode bottleneck 对硬件和模型结构敏感。建议：Related Work / claim boundary。
53. **[Lin26d]** Jun-Qing Lin, Jing-Wei Sun, Guang-Zhong Sun. *DeltaLog: Deferred Materialization of Recurrent States for Linear Attention Decoding*. 2026 preprint. DOI: https://doi.org/10.48550/arXiv.2608.15533. 与 recurrent state representation/materialization 相关，必须比较。建议：Related Work / novelty scan。
54. **[Lio26]** Ze-Wei Liou et al. *ReplaySSM: Cache SSM Inputs, Not State*. 2026 preprint. URL: https://arxiv.org/abs/2610.13778. 与 state reuse/replay 的新近路线相关，核验最新版本。建议：Related Work / novelty scan。

## E. 编译、内存算法、实验报告与可复现性

55. **[Che18e]** Tianqi Chen et al. *TVM: An Automated End-to-End Optimizing Compiler for Deep Learning*. OSDI, 2018. URL: https://arxiv.org/abs/1802.04799. 用于 compiler/runtime auto optimization 背景。建议：Related Work。
56. **[Rab21]** Michael Rabe and Charles Staats. *Self-Attention Does Not Need O(n²) Memory*. 2021. URL: https://arxiv.org/abs/2112.05682. 用于 attention memory algorithm 背景，若涉及 IO/memory 分析再引用。
57. **[Jia19b]** Zhihao Jia et al. *TASO: Optimizing Deep Learning Computation with Automatic Generation of Graph Substitutions*. SOSP, 2019. DOI: https://doi.org/10.1145/3341301.3359630. 用于 graph-level optimization 与 equivalence。建议：Related Work。
58. **[Ulm22]** Dennis Ulmer et al. *Experimental Standards for Deep Learning in Natural Language Processing Research*. Findings of EMNLP, 2022. DOI: https://doi.org/10.18653/v1/2022.findings-emnlp.196. 用于实验报告、统计与 NLP reproducibility。建议：Experiment。
59. **[Dod19]** Jesse Dodge et al. *Show Your Work: Improved Reporting of Experimental Results*. EMNLP, 2019, pp. 2185–2194. DOI: https://doi.org/10.18653/v1/D19-1224. 用于透明报告和实验可核验性。建议：Experiment。
60. **[Bid24]** Stella Biderman et al. *Lessons from the Trenches on Reproducible Evaluation of Language Models*. 2024. DOI: https://doi.org/10.48550/arXiv.2405.14782. 用于 LLM evaluation reproducibility。建议：Experiment。
61. **[Red19]** David Reddi et al. *MLPerf Inference Benchmark*. ISCA, 2020. DOI: https://doi.org/10.1109/ISCA45697.2020.00045. 用于推理 benchmark 口径与系统计时。建议：Experiment。
62. **[Deh21]** Mostafa Dehghani et al. *The Efficiency Misnomer*. 2021. DOI: https://doi.org/10.48550/arXiv.2110.12894. 用于提醒不要混用 FLOPs/吞吐/实际 wall-clock efficiency。建议：Experiment / Discussion。
63. **[Qin?]** （保留为检索替代项，不计入 60 篇主目录）如需进一步补 benchmark paper，需单独核验出版社与作者列表后再加入。

> **目录校正说明**：上面按主题列出 60 个正式编号条目应为 60 项。为避免将检索中的额外相邻工作误计入核心参考池，建议使用以下唯一 BibTeX keys 列表作为权威的 60 条清单：Vas17, Sch21, Pen21, Cho20, Sun23, Yan23b, Gu23, Dao24, Yan24b, Yan24e, Zha25f, Qin23, Aro24c, Qin24, Bec25, Pop24, Ren24, Aue24, Dao22, Dao23, Sha24, Hon23, Ye25b, Kwo23, Yu22, Agr23, Zho24b, Pat23, Zhe23b, Che23d, She23, Son23, Mia23, Cai24b, Li24l, Li24m, Lev22, Che23e, Gho25, Zhe23d, Che25d, Nru25, Don26b, Su26d, Che26af, Lin26d, Lio26, Fra24, Hol24, Deh21, Ulm22, Til19, Che18e, Rab21, Mil18, Jia19b, Bid24, Dod19, Hsu24, Osa23. 以上是完整 60 条；目录正文中若出现额外的 [Meh22]/[Red19] 条目，请作为可选补充而不要复制进 60 条 BibTeX 池。 

## 建议优先级

**优先精读（20 篇左右）**：Yan23b, Gu23, Dao24, Yan24b, Yan24e, Sch21, Sun23, Bec25, Pop24, Dao22, Dao23, Hon23, Ye25b, Gho25, Su26d, Che25d, Nru25, Lin26d, Lio26, Agr23, Zho24b, Ulm22, Dod19。

**Related Work 可选扩展**：Vas17, Pen21, Cho20, Zha25f, Qin23, Qin24, Ren24, Aue24, Sha24, Kwo23, Yu22, Pat23, Zhe23b, Son23, She23, Fra24, Hol24, Deh21, Che18e, Jia19b。

**投稿前刷新搜索**：Ada-MK、Execution-State Capsules、DeltaLog、ReplaySSM、FlashInfer、PyGraph，以及所有 2026 预印本。检查它们在投稿前是否已有正式版本，若已发表则引用正式版本。
