# 代码审计智能体（角色 A）初始化报告

- 角色：Code Auditor，**只读**。不修改任何源码、数据、配置、日志；唯一允许新建/写入的文件就是本报告。
- 审计依据：`CORE-THINKING.md`（尤其 §6 数学、§7 kernel、§9 框架、§10 Go/No-Go、§12 证据分级、§13 强制流程）、`DEV-EXECUTION-PLAN.md`（尤其 §2 基线、§5 同等条件、§6.7 精确恒等、§7 阶段门槛与停止条件、§8 API/tile/精度/衔接/集成、§9 不顺利处理）。
- 环境基线（审计时）：HEAD `94302a85e2615886ea13f5e4c57e9f480fdd65a9`，无新代码；Windows 11 / RTX3050Ti SM86 / torch2.14.1+cu130 / triton(-windows)3.9 / FLA 未安装。
- 工作树未跟踪文件：`DECISIONS.md`、`EXPERIMENT_LOG.md`、`PROJECT_STATUS.md`、`TASK_LOG.md`（本审计不改动它们）。

---

## 1. 代码审计检查表（主线：Triadic GDN single-read fused recurrent decode）

审计对象：`src/reference/`、`src/kernels/triadic_decode_two_pass.py`、`src/kernels/triadic_decode_fused.py`、`tests/`、`benchmarks/`，以及后续模型/框架接入代码。每项结论均须给出**证据路径 + 行号**，不接受“目测正确”。

### 1.1 数学实现（对应 §6、§6.7）

| # | 检查项 | 必须通过的条件 | 失败典型 |
|---|---|---|---|
| M1 | 融合恒等式 | 代码实现的输出等价于 `o_v = scale·[ c^q_v + (q·k)(q2·k2)·δ_v ]`，其中 `δ_v=β(v_v−c^k_v)`、`S̄=exp(g_e)S`、`c^k_v=Σ_{e,j}k2_e k_j S̄_{e,j,v}`、`c^q_v=Σ_{e,j}q2_e q_j S̄_{e,j,v}` | 把第一项写成基于更新后 `S'` 的读取（重复计入第二项）；漏掉第二项；把第二项写成 `Σ_{e,j}q2_e q_j k2_e k_j` 的逐元素积而非两个内积相乘 |
| M2 | 因子分解正确性 | `(q·k)(q2·k2)` = `(Σ_j q_j k_j)·(Σ_e q2_e k2_e)`，K 轴与 E 轴分别 reduction 后相乘；不得在联合 `E×K` 轴上做单一点积 | 把 q2 当 K 维、把 q 当 E 维；把 `E×K` reshape 成单一维后点积（因 q/q2 不成外积关系会错） |
| M3 | 参考一致性来源 | 每一步更新顺序、scale、gate 语义均以 FLA `fla/ops/triadic_gdn/naive.py` 源码为唯一 oracle；代码/测试注释中标注对应源码行 | 自己重写参考公式再自证；仅凭 HF 标签或论文摘要推断 |
| M4 | beta 语义 | `beta[B,H]` 原样使用（若 FLA 内部对 beta 做 sigmoid/激活，必须只在 oracle 指定的位置做一次） | 二次 sigmoid；把 beta 广播到 E/K 维 |
| M5 | gate 语义 | 确认 FLA 中 `g` 是 log decay 直接取 `exp(g)`，还是 `g=-exp(g)` 之类二次变换；代码与该确认一致，且 `g=0` 时退化为恒等 | 二次 exp；把 g 当成 multiplicative 老 gate；符号反了导致增长而非衰减 |
| M6 | scale | `scale` 与 FLA 定义一致且**只作用一次**；不得既缩放 q/k 又乘 scale；不得作用于 q2/k2、δ 或 state | 双重 scale；scale 用在 residual 前导致 δ 与输出不一致 |
| M7 | E=1 退化 | E=1 路径数值等价于普通 Gated DeltaNet 的 fused recurrent（若实现该测试） | 把 E=1 当成特殊分支硬编码出不同公式 |
| M8 | 非近似声明 | 代码路径中不得出现近似/截断（如 low-rank joint key、top-k 稀疏化）却宣称精确 | 借“融合”之名改变数学 |

### 1.2 state 更新顺序与写回

| # | 检查项 | 必须通过的条件 |
|---|---|---|
| S1 | 顺序 | 严格 `decay(S̄) → c^k/c^q 两次收缩 → δ → output → S' 写回`；`S'` 用 `S̄`，不得用原 `S` 或已污染的 `S` |
| S2 | 先读后写 | 同一 CTA 内所有 state load 必须在任何 state store 之前完成；`tl.load` 的结果在寄存器中保留两个 contraction，不允许“写一半读一半” |
| S3 | final state 真实写回 | 输出正确但 final state 必须逐元素对照 oracle；不得只更新输出缓冲 |
| S4 | 原地更新安全 | 若 state 原地更新，验证不会在 decode 步之间被复用覆盖；单 token 串行 decode 下无并发写同一地址 |
| S5 | T 递进 | `T=1 → 2 → 16` 逐步对齐；**T=1 未对齐不做任何性能优化**；用非零 initial state 测试 |
| S6 | 递推链 | 连续 N 个 decode token 的每步 state 与输出均与 naive 逐步对照，不能只测最后一步 |

### 1.3 decay 广播

| # | 检查项 | 必须通过的条件 |
|---|---|---|
| D1 | 轴 | `g[B,H,E]` 按 E 切片广播到 `[K,V]`，exp(g_e) 每 (B,H,E) 计算一次；不得广播到 K/V 或把 g 当 `[B,H,K]` |
| D2 | 不重复 decay | two-pass 的 kernel2 若读原始 state 必须自行施加一次 decay；若读 scratch 中已 decayed state 不得再 decay。Fused 只 decay 一次 |
| D3 | 数值稳定 | 极端 g（大负/0/正）exp 不溢出；FP32 累加；记录 g 分布，确认无异常门控 |
| D4 | 计算次数 | `exp(g)` 不在 V tile 内对每个元素重复算；确认编译器未把 per-e exp 提到重复 load |

### 1.4 q/k/q2/k2 的 E 维与 shape（§8.2）

| # | 检查项 | 必须通过的条件 |
|---|---|---|
| E1 | API shape | `q,k[B,H,K]`；`v[B,H,V]`；`q2,k2,g[B,H,E]`；`beta[B,H]`；`state[B,H,E,K,V]`；返回 `output[B,H,V]` 与更新后 state |
| E2 | 轴向 | state 索引 `S[e,j,v]`：E 为 slice，K 为 key 维，V 为 value 连续维；`k2/q2` 只沿 E 收缩，`k/q` 只沿 K 收缩 |
| E3 | E 特化 | E=2/4/8 静态编译；不允许 E 与 K/V 混淆；E=8 时 `E×K=1024` 的 reduction 必须显式测试 |
| E4 | 加载复用 | q/k/q2/k2 每 CTA 加载一次并驻留寄存器；确认没有每个 V tile 重复从全局内存加载（profiler 核对） |
| E5 | second_key_dim | 不得假设 `second_key_dim == head_dim`；从 config 读取，且 `sigmoid/激活` 位置与 FLA 一致 |

### 1.5 register / spilling / tile（§7、§8.5）

| # | 检查项 | 必须通过的条件 |
|---|---|---|
| R1 | 每 CTA 状态元素 | 估算 `E×K×BLOCK_V`：E=4,K=128,BLOCK_V=16 → 8192 元素 = 32KiB FP32；4 warps(128线程)约 64 regs/线程仅 state，加中间量后极可能 spilling；E=8 约 128 regs/线程。审计报告必须列出该估算与实测寄存器数 |
| R2 | profiler 证据 | 提供 ncu / Triton profiler 的 registers/thread、local memory(spill)、occupancy、HBM 带宽；无证据不得声称“无 spilling” |
| R3 | 调参纪律 | 出现 spilling 优先减小 `BLOCK_V` 或把 E 改为循环，而非盲目加 `num_warps`；记录 `BLOCK_V=4/8/16`、`num_warps=4/8` 曲线 |
| R4 | contraction 累加 | `c^k`、`c^q` 均为 FP32 累加；检查 `tl.sum` 的轴与 dtype promotion |

### 1.6 mask（§9.3、§9.8）

| # | 检查项 | 必须通过的条件 |
|---|---|---|
| K1 | V 尾块 | `load/store` 对 V 尾 tile 使用 mask；V=128 且 BLOCK_V=4/8/16 整除时仍要写通用 mask，不得靠“恰好整除” |
| K2 | state 写回 mask | `S'` 写回与 `output` 写回同一 mask，避免把 0 写入合法 state 或遗漏尾部 |
| K3 | E/K 静态轴 | E/K 静态特化时无需 mask；若动态则必须 mask，且不能越界读到相邻 (B,H) 的 state |
| K4 | 无污染 | mask 不使已被其他 CTA 拥有的地址被写 0 |

### 1.7 并发 / CTA state 冲突（§7、§8.4、§9.3）

| # | 检查项 | 必须通过的条件 |
|---|---|---|
| C1 | CTA 归属 | 每个 CTA = 一个 (B,H,V-tile)，独占该 tile 的完整 `[E,K]`；不得把 E 或 K 切给不同 CTA 后再要求跨 CTA reduction（会破坏 `(q·k)(q2·k2)` 分解） |
| C2 | 地址唯一 | 静态分析 `state_ptr + ...` 的 offset：任意两个 CTA 不得写同一 `S[e,j,v]`；batch/head offset 正确 |
| C3 | 无原子需求 | 正确实现不应需要 atomic；若出现 atomic，必须解释来源并验证确定性 |
| C4 | 跨步时序 | decode 每 token 单次 kernel launch 串行；多请求/多 batch 时每请求 state buffer 独立，不得共享指针 |
| C5 | CUDA Graph | Graph 中 state 指针固定、replay 不改指针；先 eager 正确再开 Graph（§8.10） |

### 1.8 dtype 与 FP32 state（§8.6、§9.6）

| # | 检查项 | 必须通过的条件 |
|---|---|---|
| P1 | 初始配置 | Q/K/V = FP16 或 BF16；q2/k2/g/beta = FP32；累加 = FP32；state = FP32 |
| P2 | 混合精度提升 | FP16/BF16 的 k 与 FP32 S 相乘时显式 promotion 到 FP32；不得先截断 state 再乘 |
| P3 | BF16 state 单独实验 | BF16 state 不得混入主算法实验；若测，必须给长上下文误差与模型质量变化，且 FP32/BF16 报告分开 |
| P4 | checkpoint 转换 | FP32→BF16/FP16 的转换误差必须测量，不能视为无损（§4.2） |
| P5 | 误差指标 | 报告 MaxAE/MAE/相对误差/cosine/KL；不同 reduction 顺序不要求 bitwise 相等，但必须证明误差不随上下文长度明显积累 |

### 1.9 prefill / decode 状态衔接（§8.7、§9.8）

| # | 检查项 | 必须通过的条件 |
|---|---|---|
| L1 | state 语义一致 | Prefill 用 FLA `chunk_triadic_gdn` 的 final state 直接作为 decode 初始 state，layout `[B,H,E,K,V]`、dtype 一致 |
| L2 | 卷积尾部 | q/k/v/k2/q2 路径含 causal depthwise conv，decode 必须携带 prompt 结束时的卷积 buffer，不能只传三阶 state |
| L3 | 文档/请求边界 | 文档切换是否 reset state；不同请求 state 独立；长 prompt 分块连续传递 state |
| L4 | position/mask | decode 的 position id、causal mask 与 prefill 连续，不能重从第 0 位 |
| L5 | 拼接测试 | “短 prompt + 连续若干 decode token”端到端对照 naive，覆盖 chunk 边界与 conv 尾部 |

### 1.10 two-pass baseline 与 fused 的区分（§2.6、§4-E、§5.7、§8.3/8.4）

| # | 检查项 | 必须通过的条件 |
|---|---|---|
| T1 | two-pass 结构 | kernel1：decay、key contraction、scratch `delta`；kernel2：重读 state、同样 decay、更新 state、算 output、写回。两次 state read + 一次 write |
| T2 | fused 结构 | 单次 state read 同时得 `c^k`/`c^q`，算 δ、output、更新 state、一次 write；**不得**写回 state 再重读算 output |
| T3 | 标签/日志 | benchmark 与结果文件中路径标签不得互换；代码注释明确哪条是 baseline、哪条是新方法 |
| T4 | 公平性 | two-pass 必须合理优化，不得故意做差；对照性能结论是 **fused vs two-pass（均 Triton）**，而非 fused vs PyTorch Reference |
| T5 | 流量声明 | 不得宣称“消除 state update”；只宣称“消除重复 state read”。state traffic 按 §5.4 计算 |
| T6 | 门槛 | 性能 go/no-go 为 E4 上稳定优于 two-pass，建议 ≥1.2×；未达则判 FAIL 并停止框架集成（§7） |

---

## 2. 判定标准（通过 / 需修改 / 阻止合并）

判定分三层，先正确性后性能后系统；**正确性是硬门槛**。

### 2.1 通过（PASS）

- 所有 M/S/D/E/P/L/T 项均无 BLOCK 级问题；
- T=1 及 T=1→2→16 的 output 与 final state 与 FLA naive 对齐到预定容差（FP32 state 建议 MaxAE ≤ 1e-4、相对误差 ≤ 1e-3、cosine ≥ 0.9999；BF16 state 单列阈值——**阈值需主会话确认后锁定**）；
- 有非零 initial state、E=2/4/8、尾部 mask、CTA 地址唯一性证据；
- two-pass 与 fused 路径可区分、对照公平、profiling 证据齐全；
- 若提交性能/系统结论：E4 fused 稳定优于 two-pass（建议 ≥1.2×）且证据为 ncu/Triton profiler；端到端需有 TPOT 数据。
- 给出可复现命令、随机种子、manifest、证据路径。

### 2.2 需修改（NEEDS_CHANGES）

- 核心数学恒等式正确，但存在实现瑕疵：尾部 mask 缺口、state offset 错误、exp(g) 重复/广播轴细微错误、q2/k2 加载重复、dtype 未显式 promotion、缺少卷积尾部传递、缺少 profiler/对照实验记录、benchmark 标签混淆、缺少 E=8 或长上下文误差曲线等；
- 判定为“修复后可复审”，合并冻结，主会话修正后重新触发审计；
- 不因为“看起来更快”而降级此项。

### 2.3 阻止合并（BLOCK）

任一出现即 BLOCK：

1. **无 FLA oracle 对照**，或自写参考公式自证；
2. 融合公式错误：第二项缺失/重复、用 `S'` 算第一项、联合轴点积错误、scale 重复或缺失、gate 二次 exp、beta 二次激活；
3. final state 未写回或与 state 更新顺序错误（先写后读污染）；
4. E/K 轴混淆、`E×K` reduction 被切到不同 CTA 导致必须跨 CTA 归约；
5. CTA 写地址冲突/多请求共享 state 指针；
6. fused 实际是“写回再重读”的伪融合，或 two-pass/fused 标签互换导致虚假加速结论；
7. 性能结论建立在 fused vs PyTorch Reference；
8. 长上下文误差随长度明显积累且未定位，或 BF16 state 混入主算法实验；
9. 在无 perf 证据情况下声称“无 spilling/更快”；
10. 违反阶段门槛（T=1 未对齐即优化、E4 未胜 two-pass 即推进框架集成）。

判定输出格式固定：`范围 / 证据路径 / 逐项表格(通过|需修改|阻止) / 总体结论 / 必改清单 / 复审触发条件`。

---

## 3. 没有 FLA oracle 前是否允许写 kernel

**结论：不允许编写 Triadic GDN 的 two-pass / fused kernel，也不允许启动任何性能基准或优化。唯一允许的 kernel 是阶段 A 的最小 Triton 验证 kernel（vector add / reduction / 2D 读写，用于确认 SM86 编译链）。**

理由：

1. `DEV-EXECUTION-PLAN.md` §7 固定顺序：环境复现 → FLA Reference/Chunkwise → checkpoint → two-pass → fused；`§2.1` 明确 `naive_recurrent_triadic_gdn` 是“最重要的 correctness oracle”，`§2.6` 明确“不自己重写参考公式后就开始优化”。
2. `DEV-EXECUTION-PLAN.md` §9.2：`T=1 正确前不允许性能优化`；数学门槛要求与 Reference 一致到预定浮点容差——没有 oracle 无法判定 2.1/2.3 中任何一项。
3. `DECISIONS.md` 第 8 行：`未安装 FLA 前不开始性能基准`。
4. 本主线核心风险恰在 decay 广播轴、E/K 维、scale 位置、更新顺序（§9.2/§9.3）；没有 golden 就只能靠“自证”，会直接触发 BLOCK 条件 1/2。
5. 硬件/环境已具备（SM86 已确认、最小 Triton kernel 可先跑），所以不存在“用无 oracle 写 kernel 来解锁环境”的正当理由；环境解锁与环境验证是两个不同阶段。

允许的前置工作仅限：安装/核验 FLA、写 oracle 加载与 golden 生成脚手架（不写 triadic kernel 数学）、最小 Triton 冒烟 kernel、文档/manifest。FLA 安装成功并产出 `T=1` golden 后，才解锁 two-pass；two-pass 对齐后才解锁 fused。

---

## 4. 后续每次代码完成后的调用与落盘方式

1. **触发**：主会话在代码智能体交付后，把“本轮改动文件清单 + git diff/commit + 关联测试与 profiling/日志路径 + 本轮目标阶段”作为输入调用本审计智能体；未收到明确清单不动手。
2. **只读取证**：用 `read`/`grep`/`git diff|show` 等只读方式核对第 1 节检查表；不执行会写源码/数据的命令；不运行会产生新数据文件的实验（实验由主会话/运行监视角色执行并把产物交给我）。需要数值证据时以主会话提供的日志/JSON 为准，缺证据即按 2.2/2.3 处理。
3. **逐项判定**：对 M/S/D/E/R/K/C/P/L/T 每项写 `通过 / 需修改 / 阻止` + 证据路径与行号；缺 FLA 对照、缺 T=1 对齐、缺 final state 对照一律不低于 BLOCK。
4. **落盘（唯一文件）**：将结论**追加**到本报告末尾的新章节 `## 审计记录 #N（日期 / 阶段 / 范围）`，含：提交标识、证据清单、逐项表格、总体结论（PASS / NEEDS_CHANGES / BLOCK）、必改清单、复审触发条件。不新建其他报告文件，不改动源码/数据/manifest。
5. **回传与闭环**：在主会话回复中给出 6 行以内摘要（总体结论 + 1–3 个关键 BLOCK/必改项 + 文件路径）；由计划监督智能体据此决定是否允许进入下一阶段；`NEEDS_CHANGES`/`BLOCK` 修复后必须重新触发审计，不自动放行。
6. **全程留痕**：每次记录都保留 HEAD、日期、输入路径，便于最终交付时回溯“哪一版通过了哪一条门槛”；若出现偏离（例如先写 kernel 后补 oracle），在本报告偏离小节记录并判 BLOCK。

---

## 5. 当前状态（初始化，无代码可审）

- HEAD `94302a8` 无本主线新代码；按 2.3 不给出 PASS/FAIL 代码判定。
- 环境事实：FLA 未安装 → 按第 3 节，**当前禁止编写 triadic kernel 与性能基准**；仅允许最小 Triton 冒烟。
- 待主会话提交的首个可审对象：最小 Triton kernel（阶段 A，只审 SM86 编译与数值，不适用数学门槛），或 FLA oracle golden（阶段 B）。
- 审计记录：暂无（首次正式记录从 `#1` 开始追加）。
