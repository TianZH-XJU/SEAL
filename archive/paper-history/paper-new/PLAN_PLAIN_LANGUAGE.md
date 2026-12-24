# 新论文人话版计划（ACL 2027）

**一句话**：这篇论文不讲“我们发明了新的 GDN”，而是讲“我们怎样把 GDN 类模型的逐 token decode 变成一个地址固定、可被 CUDA Graph 安全 replay 的运行时”，并在两个真实 D=256 checkpoint 上把 decode TPOT 做到 2.62× 和 2.78×。

**基线**：`main` HEAD `421dc6e`；ACL 包标签 `v2.4-acl-package` 比 main 少两个 E36/docs 提交。新稿放在 `paper-new/`，不动旧论文和旧 PDF。

---

## 1. 这篇论文到底主张什么

### 可以主张

1. 在 batch=1、16-token greedy decode、RTX 3050 Ti 4GB、D=256 GDN 家族上，固定地址 state arena + 静态 token buffer + 原位 state 更新 + fused short-conv + CUDA Graph replay，使 decode TPOT 相对 A0 two-pass eager 达到：
   - GDN-340M：**2.621× [2.594, 2.650]**，50 seeds
   - Kestrel：**2.782× [2.748, 2.817]**，50 seeds
2. 贡献可以拆开：A1 fused recurrent 约 1.06×；A2 再加 fused short-conv 约 1.13×；A3/A2 的 graph 增量约 2.33×/2.47×。
3. Graph 路径与 fused-conv eager 在 50/50 个 seed 上 token、state-chain 摘要、first-logit SHA 一致；另有 5/5 full-state 全 tensor 检查。
4. 两个 checkpoint 是独立 pin 的同一 D=256 GDN family 权重，结果分别报告，不合并。

### 不能主张

- 不是新的线性注意力/GDN 递推算法。
- 不是所有 linear-attention 模型通用，不是跨架构。
- 不是多 GPU、batch>1、服务端吞吐。
- 不是 prefill 加速。
- 不是质量无损或语言建模能力提升。
- 不把 E4 4.774×、Phase I 1.809× 和这两个结果相乘/合并。
- 不把 E36 的单文本 n=1/cell 请求测试写成“真实生产流量”或 headline。

---

## 2. 为什么这个故事成立

**场景**：自回归 decode 每生成一个 token，每一层都要更新 recurrent state S 和 short-conv history。地址会变、tensor 会重新绑定，eager 路径因此充满重复 launch。

**观察**：token 之间变的是 state 的**数值**，不是 state 的**形状/容量**。所以可以把 S 和 conv history 放进固定地址 arena，token 写进固定 device buffer，state 原位更新，于是整个 decode step 可以 capture 成一张 CUDA Graph 并反复 replay。

**方法不是魔法**：它不是“把 recurrent state 塞进 Graph”这个首创口号。最接近的 Execution-State Capsules 已经讨论 graph-bound state 和 checkpoint/restore；PyGraph 讨论 PyTorch graph eligibility；FlashInfer 讨论 attention workspace。本文的差异是：**GDN recurrent decoder 的 steady-state batch-1 decode TPOT**，针对 dense S/conv 原位更新，不做 snapshot/restore，不改 state 表示，并在两个独立 D=256 checkpoint 上做 exact correctness + 50-seed 统计。

---

## 3. 六节怎么写

### 1 Introduction（5 段）

1. 从 batch-1 decode 的具体延迟问题切入：每 token 更新 S 和 conv history，重复 launch 是主要工程开销。
2. 已有进展：线性递推架构（DeltaNet/GDN/GLA/Mamba/RetNet）改变了状态更新；GPU kernel（FlashAttention/FlashDecoding/FlashRNN/Tiled FLA/Triton）和 serving runtime（PagedAttention/Orca/SGLang/FlashInfer）分别优化 kernel 和请求调度。
3. 具体 gap：CUDA Graph 需要固定地址；eager decode 每步重新绑定 state/logits/token tensor；只 capture 或只融合一个 kernel 不能自动解决 state lifecycle。
4. 观察 + 方案：state 结构不变、数值变；StaticStateArena、static token buffer、in-place update、fused short-conv、graph replay；canonical prefill 只是公平初始化，不是本文的 prefill 加速。
5. 证据 + 三项贡献：两个 checkpoint 的 2.621×/2.782×；四臂拆解；50/50 + full-state 5/5。贡献写成：graph-safe state runtime、可分解的局部执行优化、跨 checkpoint 的严格 decode 评测。

### 2 Related Work（4 段，不要小节）

1. 线性递推/SSM 架构：Transformer、linear attention/fast weight、RetNet、GLA、Mamba、DeltaNet、Gated DeltaNet、Kimi Linear。重点写 decode state。
2. GPU 算法/kernel：FlashAttention 1/2/3、FlashDecoding++、FlashRNN、Tiled FLA、Triton、MARLIN。区分 training/chunkwise/prefill 和 recurrent decode。
3. LLM runtime/graph：Orca、PagedAttention、SARATHI、DistServe、Splitwise、SGLang、FlashInfer、PyGraph、TVM/TASO。说明它们解决请求调度、KV、graph、编译、fusion 中的哪一层。
4. 最接近的 stateful graph / state alternatives：Execution-State Capsules、MPK、FlashFormer、Ada-MK、DeltaLog、ReplaySSM。逐项写“目标/状态生命周期/硬件/指标”差异，不能只说“prior work does not consider X”。

### 3 Methods（4–5 段 + 一张图）

1. Task/preliminaries：模型、batch=1 decode step、每层 S 形状 `[1,4,1,256,256]`（约 1 MiB/layer）、conv history `[1,3,3072]`、输入 token、输出 logits。递推语义来自实际 GDN/Triadic 实现，不凭名字猜公式。
2. StaticStateArena：24 层固定 buffer；总 state 约 25 MiB；`data_ptr`/address invariant；哪些 tensor 只初始化一次、哪些每 token 原位更新。
3. Static input + in-place mutation：固定 device token buffer；`fill_` 写入；decode step 内不新建/重绑 S/conv；说明 conv 读写历史和 S 更新的顺序/别名边界。
4. Fused short-conv：替换 Torch 多 kernel conv 链，保留同一 history 数学依赖；不说成 mega-kernel。
5. CUDA Graph capture/replay：3 warmup + capture；graph 只包 decode step；argmax 和 host token 更新在 graph 外；canonical cache reload；correctness contract（A2 eager 为对照、50-seed digest、5-seed full-state、pointer/finite）；资源（arena ~25 MiB，峰值 ~1,658 MiB）。

### 4 Experiment（一个标题，段首粗体 label）

- **Dataset.** GDN-340M/Kestrel：380.68M params，24L，H=4，D=256，E=1，C=3072，conv=4，vocab=32k；GDN untied，Kestrel tied；checkpoint/config/tokenizer SHA。Confirmatory prompt 是固定 seed 从 vocab 采样的 128-token 序列，**不是自然语言测试集**。
- **Baseline.** A0 two-pass eager；A1 fused recurrent eager；A2 fused recurrent + fused short-conv eager；A3 A2 + CUDA Graph。四臂同模型、同 canonical prefill、同 token/精度/长度/warmup/seed；FLA 只做短样本 oracle，不做速度 baseline。
- **Experiment Design.** 单张 RTX 3050 Ti 4GB SM86；PyTorch 2.14.1+cu130、Triton 3.9.0；127 prefill + 128th token first + 16 decode；6 warms；50 seeds/model；5 full-state seeds；统计：每 seed 16 个 step 时间排序取第 9 个（upper median），50 个配对比值取几何平均，10k bootstrap 95% CI；同时报 conventional median sensitivity；200/200 health/pointer；E36 单文本 exploratory，n=1/cell，tensor_ms 边界要写清。

### 5 Results and Analysis（5 段）

1. 主结果：GDN 2.621× [2.594,2.650]；Kestrel 2.782× [2.748,2.817]；绝对 TPOT 约 9.93 vs 25.92 ms/token（GDN）、9.94 vs 27.28（Kestrel）；median sensitivity 2.605×/2.745×。只叫 decode TPOT，不叫 throughput/end-to-end。
2. 组件拆解：A1 1.056×/1.059×；A2 1.126×/1.127×；A3/A2 2.328×/2.468×；A3/A0 才是 2.621×/2.782×。不要把全部归因于 Graph。
3. 正确性：graph vs fused-conv 50/50；baseline/fused eager 各有 1/50 token 分歧（GDN seed 20266841，Kestrel seed 20266448）；full-state 5/5、max rel-L2 0；50-seed state-chain 是摘要 digest，不是全 tensor；200/200 health；峰值 1,658 MiB。
4. 跨 checkpoint：独立 pin、独立 seed、独立初始 state；Kestrel tied-embedding mapping；只限定同 family 两个 D=256 checkpoint。
5. E36：完整小表 L=128/512/1024 × N=16/128；报告值 1.007–1.386×，加回 tensor_ms 后 1.007–1.349×；n=1/cell、无 CI、同一文本来源；解释 prefill 4.2–34.1 s 稀释 decode 收益；不声称优化 prefill。

### 6 Conclusion

只总结：固定地址 arena + 静态输入 + 原位 state + graph replay，在两个指定 D=256 checkpoint 的 batch-1 decode 中取得稳定 TPOT 改善；重申 50 seeds/CI；不引入 E4、Phase I、其他模型/GPU/质量结论。

### Limitations（ACL 必需）

- 只加速 decode，不加速 prefill；D=256 stepwise FP32 prefill 仍占请求延迟主要部分。
- 两个同 family D=256 checkpoint、单张 4GB GPU、batch=1、16 token、指定精度/实现。
- E36 单文本、n=1/cell、无 prompt-level CI；request/cold 汇总排除了 tensor staging/tokenizer loading。
- exactness 只针对 Graph vs fused-conv eager 和有限 full-state seeds；没有广泛质量非劣性。
- 未来：SM86 的 D=256 chunkwise/tiling prefill、优化 state 初始化、多文本/多长度/多 GPU 端到端评测。只点到为止，不展开新方法。

---

## 4. 数字速查

| 项目 | GDN-340M | Kestrel |
|---|---:|---:|
| A0 ms/token（seed median） | 25.92 | 27.28 |
| A1 speedup | 1.056 | 1.059 |
| A2 speedup | 1.126 | 1.127 |
| A3 speedup | **2.621 [2.594,2.650]** | **2.782 [2.748,2.817]** |
| A3/A2 | 2.328 [2.306,2.351] | 2.468 [2.443,2.495] |
| A3 conventional median | 2.605 [2.564,2.641] | 2.745 [2.704,2.806] |
| correctness | 50/50 graph vs A2; 1/50 baseline divergence | 50/50; 1/50 |
| full-state | 5/5, rel-L2 0 | 5/5, rel-L2 0 |
| health | 200/200 | 200/200 |
| peak VRAM | 1,658 MiB | 1,658 MiB |

**E36 请求（reported / tensor_ms sensitivity）**

| L | N=16 GDN | N=16 Kestrel | N=128 GDN | N=128 Kestrel |
|---|---:|---:|---:|---:|
| 128 | 1.059 / 1.052 | 1.058 / 1.045 | 1.386 / 1.349 | 1.377 / 1.307 |
| 512 | 1.017 / 1.017 | 1.015 / 1.014 | 1.119 / 1.115 | 1.112 / 1.109 |
| 1024 | 1.007 / 1.007 | 1.008 / 1.008 | 1.056 / 1.055 | 1.059 / 1.058 |

---

## 5. 写作顺序（不要先写句子）

1. 先填 claim-evidence 卡：每个数字对应 JSON、seed、CI、scope。
2. 定标题/方法名/Figure 1 的 state lifecycle。
3. 先写 Methods 的机制，再写 Results 的主张，再写 Intro/Abstract。
4. 用 bestpaper-writing 的 `check_draft.py` 检查 abstract/intro；ERROR 必须修，WARN 逐条解释。
5. 编译 ACL review PDF；检查页数（≤8 内容）、引用、overfull、字体、匿名。
6. 最后写 Limitations，确保没有新增结果/方法。

---

## 6. 投稿前必须确认

- GDN/Kestrel 模型卡、许可证、作者/机构引用格式。
- 两个 protocol 的驱动/CUDA/时钟/power 信息是否足够复现。
- confirmatory prompt 的 seed 语义、长度、随机化方式。
- graph/eager 计时边界、同步点、是否含 argmax/static token write。
- 50/50 state-chain 摘要定义与 full-state tensor 对照路径。
- E36 tensor_ms 是否有意排除；若是 one-time CUDA context startup，要写清 warm/cold 边界。
- Execution-State Capsules 等最近工作全文核对，投稿前一周刷新搜索。
- ACL 2027/ARR 页面、Limitations、匿名、Responsible NLP checklist 规则再核验。
