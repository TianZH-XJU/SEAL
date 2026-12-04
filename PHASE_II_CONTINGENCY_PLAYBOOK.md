# SEAL Phase II 执行决策树与全结果预案

> 状态：**执行计划补充稿，待审阅；不构成 GPU 实验授权。**
> 对应主计划：`PHASE_II_PLAN.md`
> 研究平台：RTX 3050 Ti Laptop GPU，4 GB，SM86；Windows 11；PyTorch 2.14.1+cu130；triton-windows。
> 版本基线：由 `main` 的 `ae7afc86cc30759e5cbb83225460da13680e1419` 分支而来。
>
> 本文件的作用不是重复方向论证，而是把每一个实验结果映射到唯一、可审计的下一步。所有阈值必须在对应实验第一次正式计时前冻结；不得看过结果后挑阈值。

---

## 0. 本计划要回答什么

Phase I 已经回答了两个问题：

1. **为什么单算子收益没有兑现？** E6 fused recurrent kernel 的 p50 是 56.32 μs，two-pass 是 101.89 μs，算子级约 1.809×；但 E4 模型级 TPOT 只观察到约 1.03×，T4 配对确认分析也没有支持 1.2× 系统门槛。
2. **剩余时间花在哪里？** E13/E14/E15 的归因指向 host launch/dispatch 与 GPU GEMV/GEMM 两类主成本。host launch/dispatch 的估计下界约 45–52% TPOT；模型每步约 1,347 个 kernel；GEMV/GEMM 家族约占 GPU kernel execution 的 75–78%。

**口径红线：** 75–78% 是 GPU kernel execution 的占比，不是 TPOT 占比，也不等同于已经证明 DRAM bandwidth-bound。E16 的双分支端点敏感，不能把整个 GPU 路径贴上单一 memory-bound 标签。两组百分比来自不同分母，不可相加。

因此 Phase II 不再优化 recurrent kernel 本身，而按顺序检验三层：

- **A — Runtime control plane：** 固定状态和输入输出地址，减少 CPU 每步提交/调度开销。
- **B — Kernel execution graph：** 选择一条短 kernel chain 融合，减少 launch node 与中间张量物化。
- **C — Data movement / compute：** 在有更强证据时，改造 batch-1 GEMV 的权重布局、加载和低比特执行。

三条路线不是同时下注。先 A；A 的结果决定 B 是否必要；C 必须同时满足性能归因与质量前置条件。

## 1. 全局执行规则

### 1.1 授权与职责

本文件只授权规划、只读核查和文档准备。**任何 GPU Smoke、正式性能测量、kernel 修改、模型数值路径修改都必须另有明确授权包。**

每次代码变更或实验都必须完成闭环：

1. CA Code Auditor：只读检查 diff、指针/生命周期、数学语义、资源风险；
2. 执行者运行 smoke（审计智能体不代替执行者运行）；
3. EA Experiment Results Auditor：审查 smoke 原始日志、exit code、correctness；
4. 获批后运行正式实验；RM Runtime & Experiment Monitor 记录 PID、START/END、exit code、温度/功耗/显存/异常；
5. EA 审查正式结果及其统计；
6. DA Mainline Deviation Auditor：检查结果是否偏离预注册假设、是否扩大 claim；
7. 记录下一步、更新任务状态与证据索引。

四个审计子智能体均为**审计角色，不是代码实现者或实验执行者**。缺少任一应有环节，结果不得标记 DONE。若某轮没有代码变更或 GPU 实验，应在报告中写 N/A 和理由，不得补造审计动作。

### 1.2 实验安全与停止

- 不得为“持续推进”绕过平台、操作系统、GPU 温度/显存保护或既有冻结项。
- 单个 GPU 任务异常时先安全终止该任务；主线转向静态审计、分析和文档，不盲目重复。
- 确定性错误先修根因；同一错误最多两轮有证据的修正尝试。第二次仍失败则关闭该分支并进入下一个已定义分支。
- OOM、capture failure、correctness fail、性能负收益均是有效结果，必须保留原始产物；不得删除或覆盖。
- 若当前无获批任务且无可推进的只读工作，状态写 BLOCKED，不以空循环伪装进展。

### 1.3 样本、基线与测量口径

P3、P4、P6 的正式 TPOT 结果采用独立 paired blocks：

- 固定 checkpoint、tokenizer、prompt/context 长度、dtype、batch、GPU、驱动和软件版本。
- 每个 block 的各比较臂从相同 prefill state snapshot 起跑；不同 block 使用新的 prompt/sequence seed。
- block 内 AB/BA 次序随机化并记录；每次重置 recurrent state 与 convolution history。
- 目标样本数 n≥50 个独立 paired blocks；不使用 E7 的相关 n=5，也不复用 T4 的 n=50。
- primary metric：每 token TPOT；报告 paired log-speedup 的几何均值与 95% bootstrap CI（10,000 resamples）。
- 所有 outlier 保留；另报预先定义的 sensitivity analysis，不得因结果不好删样本。
- 正式 timing 不开启 profiler。Profiler 只做独立描述性采集，不把 kernel self-time 直接等同于 TPOT。
- 分开记录 CPU wall、graph replay/launch、输入复制、输出同步、GPU event time、每步 kernel 数和显存流量。不同分母绝不混算。
- capture/compile/warmup 冷启动成本与 steady-state TPOT 分开报告；不得把 capture 成本隐藏，也不得把它混入每 token steady-state 结果。

## 2. 统一决策指标与判定

对每个 paired block，定义 speedup = baseline TPOT / candidate TPOT，数值越大越快。主分析在 log(speedup) 上配对，报告几何均值和 95% CI。

P3/P6 的主系统门槛固定为 **1.2×**。对结果使用以下互斥标签：

| 条件（95% CI） | 标签 | 解释 | 唯一下一步 |
|---|---|---|---|
| CI 下界 > 1.2 | `SYSTEM_GATE_SUPPORTED` | 系统门槛获统计支持 | 进入独立复验 P6；B 除非有独立动机否则不做 |
| CI 下界 > 1.0，CI 上界 < 1.2 | `POSITIVE_BELOW_GATE` | 有正收益，但不达 1.2× | 报告真实收益；按剩余瓶颈决定是否进入 B |
| CI 下界 > 1.0，CI 上界 ≥ 1.2 | `POSITIVE_GATE_UNRESOLVED` | 证据支持正收益，但无法裁决是否达 1.2× | 按预注册方案使用独立新样本做一次精度复验；不改阈值 |
| CI 包含 1.0 | `INCONCLUSIVE` | 不能区分收益与噪声 | 查测量稳定性；仅当存在预先列明的污染证据时重做，否则转向 B/停止 |
| CI 上界 < 1.0 | `REGRESSION` | 新路径有统计意义的退化 | 回退到上一稳定路径；定位 CPU copy、同步、GPU 排队或 kernel regression |
| capture/执行不满足正确性或生命周期 | `FEASIBILITY_FAIL` | 不是性能负结果，而是不可用 | 记录失败原因，执行有界修复；到上限后关闭该实现 |

如采用固定 n=50 作为主分析，则必须在第一次正式 timing 前冻结是否允许 n=100 精度复验，以及触发条件。**不能看到 n=50 的点估计后再临时决定是否扩样。**

Amdahl 条件估计只用于规划，不作为预期承诺。若 host dispatch 占总 TPOT 的比例为 h，Graph 消除其中 r 的比例，则：

\[
S=\frac{1}{1-hr}
\]

以 h=0.45–0.52 估算，达到 1.2× 需 hr≥0.1667，即 r 至少约 32.1–37.0%。这里的 r 是被 Graph 真正消除的 host-side 时间比例，**不是被 graph capture 覆盖的 kernel 数比例**。输入 memcpy、输出同步、Python sampling、EOS 判断和未捕获路径都可能留在关键路径。

## 3. P0 — 证据与文档冻结（不需要 GPU）

### 目标

先保证 Phase I 的结论、原始产物、论文叙事和公开 artifact 一致；避免在证据口径不统一时启动 Phase II。

### 具体任务

1. 建立 E6–E23 claim-to-artifact 索引：每条论文 claim 指向原始 JSON/log、run_id、checkpoint/tokenizer hash、代码 commit、直接捕获的 exit code、审计报告和可下载位置。
2. 将 `ARTIFACT_PACKAGE.md`、`EXPERIMENT_LOG.md`、`RESEARCH_STATUS.md`、`TASK_LOG.md`、`PAPER_DRAFT.md` 与 `PHASE_II_PLAN.md` 统一到一套事实源；历史信息保留为历史记录，不能简单覆盖。
3. 把 E22 与 E23 的证据层级写清：目前它们主要是 checkpoint 兼容性/正确性证据，不应在缺少 E14 类 kernel census 与 OPT-3 类直接 host 归因时声称它们都复制了完整两级瓶颈。
4. 将 E13 recurrent 4.0–4.3% TPOT、E14 GEMV/GEMM 75–78% GPU execution、E15 host launch direct timing 分开呈现，明确各自分母。
5. 把 E16 写成 dual-branch、endpoint-sensitive、n=2、无 CI；不保留“整体系统已经被证明 memory-bound”的说法。
6. 将 E17 1.2× not supported、E18/E21 quality non-inferiority not proven、E22 NLL non-floor but no GPU path parity、E23 correctness-only 等限制保留在摘要和限制章节。
7. 核查 artifact 可公开访问性：Git 中有索引不代表所有原始数据可供外部审稿人下载。对大文件采用 release/external archive，并在仓库中记录 hash、许可、下载说明。

### P0 结果分支

| 结果 | 后续 |
|---|---|
| 原始产物、hash、audit、论文 claim 全部匹配 | 冻结证据版本，进入 P1 |
| 有产物但缺审计/exit/hash | 标记 `EVIDENCE_GAP`；只读回溯，无法补证的 claim 降级或删除 |
| 论文 claim 超出实验证据 | 立即收窄 claim；不为保留原措辞而补造数据 |
| 大文件不便公开 | 建立外部归档与 hash 校验；若无法合法公开则披露限制 |
| 文件之间相互冲突且无法裁定 | 标记 `SOURCE_CONFLICT`，暂停依赖该 claim 的实验，指定单一权威事实源后再继续 |

**P0 通过标准：** 关键 claim 可追溯、artifact 可核验、限制如实披露。P0 不要求所有历史缺口都能补齐；无法补齐的缺口必须体现在论文边界中。

## 4. P1 — Direction A 的静态状态运行时设计（CPU-only）

### 4.1 设计目标

让 graph capture/replay 生命周期合法，而不是先修改 kernel 数学。当前 E20 P2 的失败原因是 bridge 每步 rebinding state tensor pointer；它证明当前路径不满足 capture/replay 的地址生命周期条件，不证明 CUDA Graph 本身不可用。

### 4.2 固定地址缓冲区

启动时一次性分配：

- 每层 recurrent state buffer；
- 每层 convolution history buffer；
- 固定 token/embedding 输入 buffer；
- 固定 hidden-state ping-pong buffers；
- 固定 logits/output buffer；
- graph workspace / 临时 scratch；
- 必要的采样输入输出 buffer（第一版可留在 graph 外）。

Prefill 正常执行，完成后将最终 recurrent state 和 convolution history 写入 graph-owned arena。Decode graph 只负责单 token step。每次 replay 前更新固定 token buffer 的内容，而不是替换 token tensor 对象或 device pointer。

状态更新优先使用经代码审计确认安全的原位更新。如果 kernel 必须分离读/写以避免跨 CTA 读写竞争，则在初始化时分配两组固定 state arena，并捕获 A→B 与 B→A 两个 graph executable，按 token 奇偶交替；不要在 replay 期间临时替换 graph kernel argument 指针。

第一版将 sampling、EOS、变长 shape 和 Python 控制流放在 graph 外。若 host 读取 logits 造成显著同步，再把 GPU sampling 当作单独假设测试，不与第一轮 graph feasibility 混合。

### 4.3 P1 交付物与静态审计

- 每层 buffer offset/shape/dtype/stride 表；
- 所有 graph-visible tensor 的创建点、持有者和释放时点；
- 所有 kernel 的 input/output pointer 清单；
- prefill → static arena 的状态复制和数值不变量；
- 原位写或 A/B graph ping-pong 的数据竞争说明；
- graph break / 动态 shape / CPU scalar / allocation / 同步 memcpy 清单；
- 采样与 EOS 的图外边界；
- 显存预算：模型权重、state、conv history、workspace、capture pool、临时峰值分别列出，保留安全余量，不按“理论上刚好 4GB”设计；
- 失败回滚：保留 eager bridge 作为 reference path，不删除也不覆盖。

P1 必须通过 CA 和 EA 的设计审查后，才可提出 P2 GPU smoke 授权包。

## 5. P2 — Graph feasibility smoke（需要单独 GPU 授权）

### 5.1 最小矩阵

先只做单一固定 decode shape 和当前 E4 模型，避免一次引入多 checkpoint、多 shape、多 precision。

1. eager fused reference；
2. fixed-state graph capture；
3. 200-step graph replay；
4. 相同 prefill state、相同 token sequence 下的 eager-vs-graph 对照。

Correctness smoke 和性能测量分开。正确性 smoke 检查 full-vocabulary logits、每层 state、conv history、finite 状态和逐 token 轨迹；正式 timing 不在每步做 hash 或 D2H 读取，以免监控本身污染延迟。

### 5.2 P2 判据

必须同时满足：

- OS 层直接捕获 exit code=0、PID、START/END；
- 所有 graph 输入/输出/state/workspace pointer 在 graph 生命周期内稳定；
- 至少 200 次 replay，不发生非法地址、崩溃、非法同步或 graph corruption；
- state shape 与层数保持一致，所有 state 和 logits finite；
- 与同初始状态的 eager fused 比较，logit full-vocab rel-L2 不超过授权包冻结的阈值（主计划当前草案为 1e-3）；同时明确分母定义、dtype、位置和计算公式；
- step 0、step 200 的 state/logit sidecar 与 hash 可复核；
- greedy token 轨迹相同；如采用采样，则固定随机状态并清晰分离 RNG 状态的图内/图外管理；
- 显存峰值未越界，运行后 GPU 无残留异常。

P2 只回答“graph path 是否正确、可重放”，不回答“是否更快”。

### 5.3 P2 全结果预案

| P2 结果 | 判定 | 下一步 |
|---|---|---|
| 完整 graph capture + 200 replay 全通过 | `P2_CAPTURE_FEASIBLE` | 冻结 P3 授权包；进入性能 intervention |
| 只有一部分 layer/chain 可捕获 | `P2_PARTIAL_CAPTURE` | 计算 capture coverage 与关键路径；评估按 layer-block 捕获/图外执行；若覆盖不足或边界开销大则关闭 A |
| capture 因 pointer rebinding 失败 | `P2_POINTER_LIFETIME_FAIL` | 只修复 buffer ownership/arena 设计；最多两轮有针对性的审计修正 |
| capture 因动态控制流/CPU scalar/同步 copy 失败 | `P2_UNSUPPORTED_OP` | 把动态部分移到图外，保留固定单 token step；仍失败则尝试更窄的固定子图，不削弱正确性标准 |
| capture 因 OOM 失败 | `P2_CAPTURE_OOM` | 检查 graph pool 与重复 workspace；释放非必要临时缓存；评估 layer-block 子图；仍超显存则关闭该 capture scope，不申请越界内存 |
| graph 可 replay，但 logits/state drift | `P2_CORRECTNESS_FAIL` | 立即停止 timing；检查 pre/post-update 次序、conv history、buffer reuse、stream dependency；修复后重新走完整 smoke |
| graph 可运行但 host input/output copy 很重 | `P2_HOST_COPY_DOMINATES` | 先量化 memcpy、D2H sync、sampling 各自成本；只提出独立的 GPU staging/sampling 假设，不直接塞进已通过版本 |
| 确定性 Windows/Triton/runtime 限制且两轮修复无效 | `P2_CAPTURE_INFEASIBLE` | 关闭 A 当前实现；转 P4/B 或受控的 eager host-dispatch 降低研究，不无限重试 |

若 graph 部分捕获，必须报告覆盖了多少个 kernel nodes、多少个关键依赖段、是否把最昂贵的 Python/dispatch 路径纳入。不能用“graph API 返回成功”代替“主路径已被 graph 化”。

## 6. P3 — Direction A 性能干预（需要单独 GPU 授权）

### 6.1 比较臂

最低必要比较：

- Eager + 原 fused recurrent 路径；
- Graph + 相同 fused recurrent 路径。

若需拆分 Graph 与 recurrent fused 的交互，可增加 2×2 矩阵：

- eager/two-pass；
- eager/fused；
- graph/two-pass；
- graph/fused。

不得在同一比较中再混入 small-kernel fusion、量化、不同 checkpoint 或改变精度，否则无法归因。

### 6.2 必测指标

- primary：TPOT（相同长度、相同数据、相同 warmup 与计时边界）；
- CPU wall / host dispatch gap；
- graph replay 本身耗时；
- token input H2D copy 与 logits D2H/同步；
- GPU event elapsed；
- kernels per step（描述性，不替代 TPOT）；
- graph capture coverage、graph memory pool、peak allocated/reserved；
- GPU clocks/temperature/power，防止热漂移解释成方法收益。

### 6.3 P3 全结果预案

| P3 结果 | 下一步 |
|---|---|
| `SYSTEM_GATE_SUPPORTED` | 不急着做 B/C；直接进入 P6 独立验证。若资源允许，只做少量解释性 profiling，不改性能路径 |
| `POSITIVE_BELOW_GATE` | 若剩余 short-kernel chain 仍满足 B 门槛，进入 P4；论文报告 A 的真实收益而非包装成达标 |
| `POSITIVE_GATE_UNRESOLVED` | 按预注册精度复验规则增加独立 block；不得沿用同一 batch 或只挑有利区间 |
| `INCONCLUSIVE` | 先查 clock/thermal、随机化、state reset、copy/sync、采样独立性；若没有可证实污染，作为 inconclusive 记录并转 P4 或停止 |
| `REGRESSION` | 回退 eager；定位 replay overhead、copy/sync、graph node 固定调度、cache/workspace；只允许一个有明确机制的修复试验，然后重新授权 |
| graph 覆盖高但 launch time 下降、TPOT 不变 | 说明 GPU execution 或图外同步主导；保持 A 为负结果，转 P4；不要把 CPU launch 降低写成系统加速 |
| graph capture 成功但 graph replay 本身更慢 | 记录 graph runtime overhead；若固定 topology/更新成本无法抵消，则关闭 A |
| 只有短 context 正收益、长 context 无收益 | 按 context 分层报告；检查权重/GEMV 占比上升是否掩盖收益；不能只报告 L128 |
| 模式对照出现状态轨迹不一致 | 统计作废；回到 P2 correctness，不能用时延结果补救 |

若 P3 不能达到 1.2×，这不自动证明整个系统不可能达到门槛；它只否定“当前 Graph runtime 单项干预足够”这一假设。

## 7. P4 — Direction B：Selective Small-Kernel Chain Fusion（条件分支）

### 7.1 进入条件

满足下列之一，且 A 已结束或已被证明不足：

- P2 graph infeasible，A 当前方案关闭；
- P3 是正收益但未达 1.2×；
- P3 inconclusive/negative，经审计确认 residual small-kernel bottleneck 仍存在。

此外，必须在同一 in-situ workload 中确认候选链仍有意义。当前 E14 给出的短 kernel 候选家族包括 short convolution、output norm/projection、gate projection；历史汇总约 936 个 kernel nodes/step，但这只是候选清单，必须复核当前 trace 和源码依赖。

### 7.2 只融合一条链

顺序建议：

1. 画出 producer-consumer DAG，标明每个中间 tensor 的 size、lifetime、消费者和读写 bytes；
2. 找到可在同一 CTA 或安全 tile ownership 内完成的相邻操作；
3. 优先试短的 pointwise/normalization/activation/epilogue 链；
4. 大 GEMV/GEMM 先保持独立，避免把小 kernel 融合成 mega-kernel 后损失 occupancy；
5. 每次只改一条 chain，完成独立 correctness + microbench，再做 in-model TPOT。

Fusion 优先减少真实 launch boundaries 和中间 global memory materialization；不是“融合数量最多者获胜”。

### 7.3 B 的全结果预案

| B 结果 | 下一步 |
|---|---|
| 单链 microbench 更快、端到端 TPOT 也改善且 correctness pass | 保留该链；重新冻结 artifact；若累计达 1.2×则进入 P6 |
| microbench 更快，但 TPOT 无可测变化 | 保留为 operator-level finding，不继续堆 fusion；转向 C 的诊断门或停止 |
| TPOT 改善，但 p95/稳定性恶化 | 检查资源争用/时钟/尾部；若预注册稳定性门不过则回退 |
| registers/spills 增加、occupancy 明显下降 | 立即回退；尝试缩小 tile 或更窄边界一次；仍失败就关闭该链 |
| 中间值跨 CTA，必须引入复杂 global sync | 不做该融合边界；选择下一条具备局部依赖的 chain |
| logit/state parity 失败 | 立即 abort，定位 operation order 和 reduction precision；不计时 |
| 一条链失败 | 不意味着全部 fusion 失败；只允许按候选排名尝试下一条，最大两条新边界，不盲目 sweep |
| A 已达到系统门槛 | B 不作为“锦上添花”默认启动；除非能回答独立研究问题并有预算/授权 |

## 8. P5 — Direction C：GEMV / Weight-Streaming（最后且有质量前置）

### 8.1 C 不是“直接量化”

先重新证明实际 GEMV 家族的限制类型。E16 的两分支结果端点敏感，不能作为全部模型的 memory-bound 判定。C0 必须在实际 model shapes、真实权重和同一测量边界下重新测：

- per-family GEMV/GEMM latency、bytes、effective bandwidth；
- 权重能否留在 L2、重复读取/缓存情形；
- kernel launch + host dispatch 与 GPU execution 分开；
- occupancy、register、SMEM、tensor-core 使用、dequant instruction overhead（可获取则记录）；
- isolated microbench 与 in-situ trace 的一致性。

### 8.2 C1–C4 顺序

- **C1 Weight layout/packing：** 先不改变数值精度，比较 baseline layout 与按 warp/vector read pattern 重排的布局。
- **C2 Fused dequant + GEMV：** 若进入低比特路径，解包/反量化尽量在寄存器或 tile 内完成，避免“反量化到整块 FP16 → 再 GEMV”的中间张量往返。
- **C3 Load/compute pipeline：** 只有在 sm86 指令、共享内存和寄存器预算允许时才测试 asynchronous staging/double-buffer；按资源可承受范围做有限配置，不盲目照搬 H100。
- **C4 Quantization：** 最后才做 W8A16/W4A16 等权重精度试验；每个量化格式必须有独立 calibration/packing manifest 和质量 gate。

### 8.3 C 的质量前置

E22 的 NLL=2.52 和小样本 accuracy=0.705 只能说明所评估 checkpoint 不是 floor；不能证明 GPU fused 与 GPU two-pass 的模型质量非劣性。C4 前必须在同一可用 checkpoint、同一 GPU 执行路径、同一输入和 state 初始化上完成 fused/two-pass 的 logits、generation、NLL/任务质量配对比较。若无有效质量比较，C4 不启动。

### 8.4 C 的全结果预案

| C0/C1/C2/C3/C4 结果 | 下一步 |
|---|---|
| C0 支持 memory-traffic limited，layout 可改善有效访问 | 只做 C1；比较 kernel 和 TPOT，再决定 C2 |
| C0 更像 compute/occupancy-limited | 不量化；先做 mapping、tile、warp 与并行度诊断 |
| C0 更像 launch/dispatch limited | 不继续 GEMV 微优化；回看 A/B 或结束该 branch |
| C1 只有 kernel 时间变好，TPOT 不变 | 记录局部收益无法传递；最多一次 in-situ 归因，之后停止该 layout 线 |
| C2 解包成本吞掉带宽收益 | 回退量化 GEMV；保留低比特压缩作为显存而非速度结果，或停止 |
| C2 提速但质量门失败 | 不得作为推理速度方案；回退 BF16 权重，记录质量–速度 Pareto |
| C3 pipeline 增加寄存器/SMEM、造成 occupancy 下降 | 立即停止该 pipeline 配置；最多试一次更浅 staging |
| C4 模型质量通过且 TPOT CI 通过 | 进入 P6；同时报告模型质量和系统 speedup |
| checkpoint 质量 floor / 无法完成 GPU parity | C4 阻塞；转用已验证的 non-floor checkpoint，或只保留 C0–C3 算子研究 |
| 4GB OOM | 记录真实可部署边界；降低 workspace/更换更小模型仅可作为新预注册任务；不偷偷 offload 后与原配置混比 |

C 不作为 A/B 失败后的自动救火方案。若 C0 不能明确定位瓶颈，停止 C，而不是因为“量化有潜在收益”就继续做。

## 9. P6 — 独立系统复验与最终收口

进入条件：A 或 A+B 或 A+B+C 至少有一条稳定、正确、可重复的候选路径。

P6 采用新的独立 paired blocks；不得复用开发 smoke、P3 开发样本或 T4 样本。比较至少包括：

- 原 eager fused（冻结基线）；
- 最终候选 runtime；
- 如研究问题需要，原 eager two-pass 作为 secondary baseline。

保持相同 checkpoint、prompt、prefill state、sampling 和计时边界。报告 TPOT 的 paired geometric mean + 95% CI；另报 memory、kernel count、CPU/GPU 分解。若 candidate 与 eager 之间存在任何精度差异，重新执行适用的模型质量 gate。

### P6 出口

- `SYSTEM_GATE_SUPPORTED`：可写系统级 1.2× 结论，但只限实测模型、硬件、context 和环境。
- `POSITIVE_BELOW_GATE`：报告真实正收益和未达 1.2×；论文贡献重点放在机制归因，不夸大。
- `INCONCLUSIVE`：明确未能裁决；不能宣称有效或无效。
- `REGRESSION`：回退；报告失败的 runtime/kernel path 和代价。
- `FEASIBILITY_FAIL`：报告平台/生命周期约束；不把实现失败泛化成技术本身失败。

## 10. 全部主路线不成功时的继续研究方案

如果 A、B、C 都没有带来系统收益，项目仍有可交付的研究结论，但应改写研究目标，而不是继续无上限优化：

1. 归档完整负结果：哪些 graph invariant 无法满足、哪些 host-side costs 没被消除、哪些 fusion 因资源而失败、哪些量化路径被反量化开销抵消。
2. 将论文主线收窄为“operator-level speedup 为什么不传递到真实 decode，以及在低端 SM86/4GB 上 runtime、kernel topology 和 weight path 的实测边界”。
3. 只在证据支持的模型和硬件范围内作结论；未做 cross-GPU 复现就不声称普遍适用于 consumer GPUs。
4. 若要补强 generality，先做只读文献与公开 trace 对比，或申请第二平台复验；不要把缺乏第二平台说成已泛化。
5. 若没有新的可证伪假设或可用资源，则正式停止 GPU 优化，转向论文收口、artifact release、外部复核与限制说明。不得用随机搜索掩盖主线已无可行假设。

### 可选后续方向 D（不进入本轮主线）

DeltaLog 类 deferred state materialization 通过“dense base + bounded update log + periodic merge”改变 recurrent state 的物理表示，目标主要是摊销 dense state writes。它与 CUDA Graph orthogonal，可以结合，但不是 Graph 的替代实现，也不是当前 A 的一部分。仅当后续 profile 明确显示 recurrent state dense write 是剩余关键成本、并且现有 recurrent Amdahl 上限允许该路径产生有意义的 TPOT 收益时，才单独立项。当前文献的 H200/RTX4090 kernel 结果和 batch64–256 serving 结果不得外推到 batch-1 SM86。

## 11. 相关工作与本项目边界

### A：Graph capture / state lifetime

- PyGraph 说明 graph capture 的参数地址、外部输入复制和 host scalar 有真实约束；pointer indirection 也不意味着悬空指针安全，且有更新成本。它没有证明任意 recurrent in-place state 都能自动 capture。[[Gho25]](https://doi.org/10.48550/arXiv.2503.19779)
- Grape 研究 dynamic DNN 的 graphed execution、aliasing 与控制流转换，适合作为 graph input / dynamic-graph 设计参照，但不是 Triadic GDN recurrent-state 证据。[[Zhe23d]](https://doi.org/10.1145/3613424.3614248)
- FlashInfer 将固定 kernel configuration 与每步 scheduler metadata 内容更新分离，并使用稳定 workspace；可借鉴“固定地址 + 动态内容”，但它处理的是 paged KV cache，不是 recurrent state。[[Ye25b]](https://doi.org/10.48550/arXiv.2501.01005)
- Memory-Bound but Not Bandwidth-Limited 在 H100 与 L4 上测到不同 Graph收益：H100 约 1.259×（n=10 sessions），L4 约 1.028×（n=3）。这说明同样的 graph intervention 会因硬件瓶颈构成而不同，不能把其 speedup 当作 RTX 3050 Ti 预测。[[Che26af]](https://doi.org/10.48550/arXiv.2605.30571)

### B：Fusion / persistent execution

- MPK 使用 SM-level task graph 与持久化 mega-kernel，降低 launch 边界并跨 task pipeline；但它依赖 CUDA/Linux 和数据中心 GPU，调度 SM 在 3050 Ti 这样的小 GPU 上可能占用过多资源。[[Che25d]](https://arxiv.org/abs/2512.22219)
- FlashFormer 是 Hopper 上的 whole-model decode kernel，证明低 batch 下较大融合范围有潜力，同时也展示 shared-memory、同步和静态 schedule 的限制；不能据此直接复制其 whole-model fusion 到 SM86。[[Nru25]](https://doi.org/10.48550/arXiv.2505.22758)
- Event Tensor 将 tile dependencies 与 event scheduling 显式化，适合启发后续 task DAG 设计；其 B200/TVM 实现不是 Windows/Triton/SM86 的可直接移植结果。[[Jin26e]](https://doi.org/10.48550/arXiv.2604.13327)

### C：GEMV / weight-only quantization

- MARLIN 的 INT4/FP16 kernel 使用 offline packing、Ampere async loading 和多阶段 pipeline，是权重流式布局与 fused dequant-GEMM 的重要先例；但其评估硬件与 tile workload 不能代表 RTX 3050 Ti 的 M=1 GEMV。[[Fra24]](https://doi.org/10.1145/3710848.3710871)
- FLUTE 研究 LUT-quantized GEMM 与定制 packed weight format，适合作为 lookup/dequant 路径的对比。[[Guo24b]](https://doi.org/10.48550/arXiv.2407.10960)
- De-Quantization Penalties on Prosumer GPUs 提醒低比特表示不保证低延迟：dequantization 与执行路径开销可能抵消流量下降。该文 PDF 当前不可用，引用前需复核全文。[[Kha26d]](https://doi.org/10.1109/LCA.2026.3659512)

### State representation follow-up

- DeltaLog 通过延迟物化 recurrent state、周期性 merge 摊销 dense writes，并在其 serving prototype 中配合 phase-specific graph capture；这是独立的 state-representation 路线，不是只改变 launch scheduling。其 batch 与硬件环境与本项目不同。[[Lin26d]](https://doi.org/10.48550/arXiv.2608.15533)

**文献边界：** 上述列出的关键论文已通过全文提取做过机制级核查，但 2025–2026 部分成果仍可能是预印本或刚发表论文。正式投稿前需逐一核对最终 venue、版本、artifact 和基准细节；不能把 SciSpace/Undermind 收录状态当成同行评审证明。

## 12. 时间顺序与阶段出口

以下是工作量估计，不是交付承诺，也不代表任何阶段已经启动。

| 阶段 | 主要工作 | GPU | 退出状态 |
|---|---|---|---|
| P0 | claim/artifact freeze 与文档统一 | 否 | `P0_FROZEN` / `EVIDENCE_GAP` |
| P1 | static-state arena、pointer map、graph lifecycle 设计与审计 | 否 | `P1_DESIGN_PASS` / `P1_BLOCKED` |
| P2 | 固定 shape capture + 200 replay correctness smoke | 是，需授权 | `P2_CAPTURE_FEASIBLE` / `PARTIAL` / `INFEASIBLE` |
| P3 | Eager-vs-Graph paired TPOT intervention | 是，需授权 | `SYSTEM_GATE_SUPPORTED` / `POSITIVE_BELOW_GATE` / `INCONCLUSIVE` / `REGRESSION` |
| P4 | 一次一个 small-kernel chain fusion | 是，需授权 | `B_GAIN` / `B_NO_TRANSFER` / `B_ABORT` |
| P5 | GEMV diagnostic + gated layout/quant path | 是，需授权 | `C_SUPPORTED` / `C_NOT_SUPPORTED` / `C_QUALITY_BLOCKED` |
| P6 | 新样本独立系统复验、论文和 artifact 收口 | 是，需授权 | 最终五类出口之一 |

若某阶段出现 BLOCKED，下一步是消除明确阻塞或转向无需该依赖的工作；不得把 BLOCKED 伪装为正在执行。

## 13. 最终主张边界

本项目要证明的不是“所有消费级 GPU 都应使用 CUDA Graph”，也不是“低比特权重必然更快”。真正可检验的论文问题是：

**在 4GB SM86、Windows/Triton、batch-1 recurrent decode 的具体环境中，算子级优化为何难以转化为 TPOT 改善；通过可验证的 runtime、kernel topology 与权重访问干预，实际可以移除多少成本，哪些干预在何种条件下失败？**

任何结果——成功、无收益、退化、capture 不可行、质量阻塞或 OOM——都必须对应一个明确出口，并按证据范围写入论文。
