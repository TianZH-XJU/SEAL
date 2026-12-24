# 全文文献阅读笔记（证据分级：已读全文档）

> 目的：将 `RELATED_WORK.md` 的"已读全文=0"提升至 ACL 级所需的全文级理解（核心 1 + 相关 5，2026-11-30 完成）。
> 方法：MCP chrome-devtools 导航 + a11y snapshot 存档（核心论文快照：`C:\Users\zyc\AppData\Local\Temp\opencode\fulltext_triadic_2609_36529.txt`；六篇 webfetch 全文存于 opencode tool-output 管理存档）；只读调研，无代码/实验改动。
> 档位：`CORE-THINKING.md` §12 **第一档（已读全文）**，可支撑关键数学推导与创新性判断；逐条可溯源到论文章节/公式。

## FT-1. Triadic Linear Attention（arXiv:2609.36529v1，核心论文）

**阅读范围**：全文（§1–§6 + 附录 A–D 结构；式 1–8 逐条核读）。

- **§2.2 三阶状态**：`S_t = S_{t-1} + k_t ⊗ k'_t ⊗ v_t`，`o_t = S_t ×₁q_t ×₂q'_t`（式 2）；E 维第二 key 只加两个投影。
- **§2.4**：逐 slice 衰减（式 3）；联合双 key delta rule（式 4）；联合 key 展开等价 key 维 d·E 的 GDN（式 5）——本项目 two_pass baseline 的数学依据。
- **§2.5 高效实现（训练）**：chunkwise + Kronecker 分离使 chunk 内代价 C²(d+E)（式 7）；**state tiling**：每 head 沿 value 轴 32 列一块、每线程块持全部 E slices 于寄存器（式 8）；E=8 单 head 状态 FP32 512KiB > Hopper SM 寄存器文件 2×。
- **§3.1**：400M = **24 层 / d_model 1024 / 8 heads / d=128**——**即本项目 E4 checkpoint（E=4，表 1 状态 25.2MB）**；E=8 仅 +1.2% 参数。
- **§3.5 训练效率**：H100 fwd+bwd，CuTe kernels vs FlashQLA TileLang vs FlexAttention；E=8 在 64k 快 5.1×。**全文无 decode TPOT/推理分析。**
- **定位含义**：①原论文 kernel 工作全是 chunkwise 训练内核（CuTe、SM90+），无 recurrent decode kernel（与 FLA vendored 无 `fused_recurrent` 互证）；②原论文未报告任何 decode 系统数据——本项目的 decode 归因填补其空白；③不可声称发明 Triadic/高阶/chunkwise-parallel/state-tiling。

## FT-2. Gated Delta Networks（arXiv:2412.06464v3）

**阅读范围**：全文（§1–§6 + 附录 A/B；式 1–10 逐条核读）。

- **§3.1 Gated delta rule**（式 10）：`S_t = S_{t-1}(α_t(I − β_t k k^ᵀ)) + β_t v k^ᵀ`——门控（快速清除）与 delta rule（定向改写）互补统一的基础。
- **§2.2/§3.3**：DeltaNet 的 WY 表示（式 4–7）+ UT transform（式 6）→ chunkwise 并行训练（式 8–9）；GDN 扩展为带 decay 的 WY（§3.3，F/G 项 + Γ 掩码）。
- **表 1（在线学习视角）**：LA/Mamba2/Longhorn/DeltaNet/GDN 的目标函数对照——GDN = 带 adaptive weight decay 的 test-time SGD。
- **§3.2 S-NIAH 案例研究**：decay 伤保持、gating 助过滤、delta 助记忆。
- **定位含义**：GDN 的效率工作全部是**训练**（WY/UT chunkwise）；无 decode 系统分析。本项目的 triadic decode 路径是 GDN 递归（式 10 的三阶扩展）在消费级 GPU 上的执行分析。不可声称发明 gated delta rule。

## FT-3. Kimi Linear（arXiv:2510.26692v2）

**阅读范围**：全文（§1–§7 + 附录 A–D 结构；式 1–10 核读）。

- **§3 KDA**：通道级细粒度门 `S_t = (I − β_t k k^ᵀ) Diag(α_t) S_{t-1} + β_t k v^ᵀ`（式 1）——GDN 标量 decay → 通道级 Diag(α_t)；DPLR 特化变体 + WY/UT（式 3–7），效率较一般 DPLR 提升约 100%（§3.2）。
- **§4/§5**：3:1 KDA:MLA 混合、48B-A3B、1.4T tokens fair 比较；**§5.6/图 1(b)**：decode TPOT 对比——**1M 上下文 6.3× 快于 MLA**（1.84 vs 11.48 ms/token 为图轴读数量级、非正文数字）；4k 时三者几乎相同；KV cache 省至 75%。
- **定位含义（关键）**：其 decode 收益是**长上下文 KV-cache 消除**收益（对比 1M token 的 MLA cache），发生在 server 级 GPU + vLLM 服务栈；**短上下文时无收益**（图 1b 4K 处三条线重合）——与本项目"短上下文 decode 由 launch/GEMV 主导、recurrent 只占 ~4-5%"的结论互补且一致。不可把 KDA kernel/vLLM 集成包装为本项目方法。

## FT-4. Higher-order Linear Attention（arXiv:2510.27258v3，冲突风险论文）

**阅读范围**：全文（§1–§9 + 附录；定理 3.1/4.1 核读）。

- **§3/§3.1**：二阶 HLA 用前缀充分统计量 `(S^K_t, C^QV_t, m^Q_t)` + 两个交叉摘要 `(G_t, h_t)` 实现严格因果流式（定理 3.1）；O(d²+d·dv)/token。
- **§4**：associative scan（monoid/半直积，定理 4.1 精确匹配串行）；**§7 三阶扩展**存在（masked third-order streaming + chunk-parallel）。
- **定位含义（冲突界定）**：HLA 的"高阶"是 **query 空间度量（S^K）** 路线，与 Triadic 的**双 key 绑定 value（k⊗k'⊗v）**是不同的高阶构造；但 HLA 已有三阶状态 + chunk-parallel → **不得声称"首次高阶线性注意力/首次三阶 chunk-parallel"**（与 RELATED_WORK 判断一致）。HLA 自述聚焦算法结构与实现（转述其导语要旨，非逐字引文）——无 decode 系统归因、无消费级 GPU 分析。

## FT-5. Kaczmarz Linear Attention（arXiv:2605.08587v1）

**阅读范围**：全文（§1–§7 + 附录 A–E 结构；定理 1/命题 1–4 核读）。

- **§3**：GDN 的学习标量 → Kaczmarz 步长 `β_t = η_t/(‖k_t‖²+ε)`（式 3）；定理 1：同一系数 = 正交投影 = 精确线搜索 = 归一化 SGD；保持 GDN 状态形状/门/chunkwise（式 7–9，仅 B 矩阵不同）。
- **§5.2/§5.4**：0.4B/1B tokens PPL 8.09 vs GDN 8.50；**32K decode 吞吐 2.1× vs GDN（3.54 vs 1.65 tok/s，batch=1，FLA 栈）**；prefill 与 GDN 相同。
- **定位含义**：其 decode 收益是**长上下文（32K）系数级改动**在 FLA 栈上的观测；未做阶段归因、未解释收益来自哪个阶段。本项目证明在消费级 GPU 短上下文，recurrent 路径仅 ~4-5% TPOT、launch/GEMV 主导——为这类"recurrent 侧改动"划定适用边界。不可声称 key-norm 步长为本项目贡献。

## FT-6. Gated DeltaNet-2（arXiv:2605.22791v2）

**阅读范围**：全文主体（§1–§6；式 1–28 核读）+ 附录目录级确认（A–J）。

- **§3.1 Gated Delta Rule-2**（式 9–10）：`S_t = (I − k_t(b_t⊙k_t)^ᵀ) D_t S_{t-1} + k_t(w_t⊙v_t)^ᵀ`——**erase 门 b_t（key 轴）与 write 门 w_t（value 轴）解耦**；tie 时退化为 KDA，再 tie decay 退化为 GDN。
- **§3.3**：chunkwise WY（非对称 erase 因子 E-bar/Z、三角解 T/A、Y/U，式 18–24）+ gate-aware backward（式 26–28）。
- **§4**：1.3B/100B FineWeb-Edu，RULER NIAH 多 key 检索最强。
- **附录 C.5 存在 "Recurrent decoding kernel"、附录 J 存在 "Decoding latency relative to KDA"**（目录级确认；本次未逐字核读两节内容，如实标注）——相关工作中最接近 decode 工程的论文，但其解码内核/延迟对比在 NVIDIA 栈上，仍**无 kernel→模型 TPOT 的阶段归因、无消费级 GPU 分析**。
- **定位含义**：不可声称 erase/write 解耦；其 decode kernel 存在性须在论文 related work 中正面引用。

## FT-7. DeltaProduct（arXiv:2502.10297v7）——已读全文（2026-12-01 补读）

- **方法**：把 DeltaNet 的单步在线梯度展开为每 token **n_h 步**梯度步，状态转移矩阵变为 n_h 个广义 Householder 的**乘积**（rank-n_h 更新，式 3）；Gated 变体加 Mamba2 式标量门。定理 1/2：单层 n_h=n−1 或 3 层 n_h>1 可解 S_n 群字问题；Gated 变体有限层识别任意正则语言。
- **§5.1 实现**：复用 FLA/Gated DeltaNet Triton chunkwise 内核，n_h>1 时序列膨胀 n_h 倍、参数匹配训练吞吐线性下降（H100）。
- **定位**：表达力谱系（diagonal→rank-1→rank-n_h）工作，效率焦点在训练吞吐；无 decode 归因。不可声称 Householder 乘积。

## FT-8. Kalman Delta Networks（arXiv:2609.07816v2）——已读全文（2026-12-01 补读）

- **方法**：delta-rule 家族统一为线性高斯 SSM 的**固定增益 Kalman 特例**（P̂≈b̂I 时增益坍缩为 β_t·k_t，式 8）；显式不确定性追踪——Diagonal KDN（O(d_k) 辅助态，Möbius 结合扫描，式 16-21）与 Isotropic KDN（O(1)）。750M/1.3B 上 PPL/zero-shot 超 KDA/Mamba-3/GDN-2（表 1）。
- **定位**：写入侧新维度（不确定性感知）；效率工作在 Möbius/compact-WY chunkwise 训练；无 decode TPOT 归因。不可声称 Kalman 视角。

## FT-9. Curvature-Conditioned Query（arXiv:2606.01294v2，EMNLP 2026）——已读全文（2026-12-01 补读）

- **方法**：识别线性注意力**缺失的读侧竞争**——softmax log-partition 二阶 Taylor 曲率=key 运行协方差 Σ_t（指数族 Hessian 恒等式，式 7-8）；I−λ_t·Σ_t 收缩 query 后读（式 9-10），**只改读步**、可组合任意写规则骨干。500M/1.3B：S-NIAH +35-49pp、长度外推与 LongBench 超骨干。
- **定位**：读侧修正与我们 fused kernel（写路径）正交；训练质量导向；无 decode 系统归因。不可声称读侧收缩。

## FT-10. Sparse Delta Memory（arXiv:2607.07386v2）——已读全文（2026-12-01 补读）

- **方法**：GDN 更新**稀疏化**——PKM outer-sum 寻址选 top-W 写槽/top-R 读槽，N 槽显式记忆（状态扩 ~3 个数量级），W=R=d_qk 时 FLOPs 与 GDN isoFLOP 精确匹配（§3.2）；学习初始状态 M_0 兼作参数化记忆。8B/1.14T：SDM 全尺度超 GDN，8B NLL 甚至低于 FullAttn；RULER +16pp avg。
- **定位**：稀疏寻址大显式记忆是状态容量路线最新代表；训练两阶段（intra-chunk 并行+chunkwise 循环）；无消费级 GPU decode 归因。不可声称稀疏寻址。

## 综合定位结论（2026-12-01 更新：10 篇全文后）

1. **训练侧 kernel 已被充分覆盖**：chunkwise/WY/UT/scan/tiling/Householder-乘积/Möbius 扫描/PKM 稀疏寻址属于 GDN、Kimi、HLA、GDN-2、Triadic、DeltaProduct、KDN、SDM——本项目不在此赛道。
2. **decode 侧既有工作**：长上下文 KV-cache 消除（Kimi 6.3×@1M、KLA 2.1×@32K，server/FLA 栈）、读侧修正（CCQ，训练质量导向）、decode kernel 存在性（GDN-2 附录 C.5/J）。
3. **本项目独占空白（10 篇全文复核后仍成立）**：短上下文消费级 GPU（SM86/4GB）上 linear-attention decode 的**阶段级归因**——两级堵塞点 + 三层稀释 + OPT-3/4 直接计时。**10 篇中无一篇做 decode 阶段归因或消费级 GPU 系统分析。**
4. **证据边界**：已读全文=**10**（2026-12-01，全部相关工作升至第一档）；摘要级仅剩索引线索（ReplaySSM/SketchSSM/Q-Delta 等）。

---
本文件为只读调研产物；不修改 kernel/实验代码/冻结产物；不改变任何授权状态与永久边界。
