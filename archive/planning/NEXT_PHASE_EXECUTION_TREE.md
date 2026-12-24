# SEAL 后续阶段完整执行树（OpenCode 自主执行版）

> 版本：1.0  
> 状态：**规划文档；不扩展任何既有实验授权**。  
> 基线：以当前 `main` 的 `RESEARCH_STATUS.md`、`PROJECT_STATUS.md`、`TASK_LOG.md`、`EXPERIMENT_LOG.md` 和 PS §43–§45 为准。  
> 目的：让 OpenCode 按任务依赖、证据门槛和结果分支自主推进；每一步都有输入、产物、停止条件、审计和下一步，不因瓶颈不明或收益不显著而无限循环。

---

## 0. 当前事实与授权边界

### 已完成
- Phase 0：`STRICT_CLOSED`。
- T1：Phase 1 审批包完成。
- T2：profile 工具最小改造、4 个逻辑测试、L128/S4 fused/two_pass 两次 GPU Smoke 完成；CA #21–#23 PASS、EA SIGN_OFF、DA PASS、RM N/A（短 Smoke）、PS §42 DONE。
- T3 审批包：`T3_APPROVAL_PACKET.md` 已提交；CA/EA/DA/RM 设计审查材料已形成。
- PS §43：**仅授权 Gate A**，L64/S2，fused 与 two_pass 各一次，验证七阶段标记和 correctness sidecar 的可用性。

### 尚未执行 / 未授权
- Gate A 尚未运行。
- 正式 T3：L128/L512 × fused/two_pass 的正式 profile 未获批、未运行。
- T4：独立配对 TPOT 未获批、未运行。
- 瓶颈定向优化：尚无已确认瓶颈，未授权、未实施。
- 优化后的独立 TPOT 复测：未授权、未运行。
- T5：最终研究收口未执行。

### 永久边界
- 算子级 1.809× 与模型 TPOT 约 1.03×必须并列；1.2×系统门槛仍 FAIL / NO-GO。
- E7 的 n=5 是同一 state 轨迹上的相关样本，不是独立重复。
- E2/E8 保持 `PRE_GENERATED_FROZEN_UNUSED`；Stage7 `BLOCKED_BY_ENV`；Stage8 `CLOSED_NO_GO`。
- LAMBADA/RULER 未评测；模型质量非劣性未证明；全文阅读数为 0。
- 本文件是执行计划，不是对 Gate A 以外任何实验、kernel 修改、TPOT、质量评测、CUDA Graph 或框架集成的授权。

---

## 1. 总体流程图

```mermaid
flowchart TD
    A["T0 状态/基线核验"] --> B["T1 Gate A：L64/S2 阶段标记 Smoke（已授权）"]
    B --> C{"七阶段可识别？sidecar finite/state 正确？"}
    C -->|否| D["DIAGNOSTIC_INCONCLUSIVE：精确记录缺失项"]
    D --> D1["仅对可复现工具缺陷建最小修复任务"]
    D1 --> B
    C -->|是| E["T2 正式 T3 审批：CA diff + EA + PS + RM"]
    E --> F["T3 正式同协议 profile：L128/L512 × 两模式"]
    F --> G{"是否获得可解释阶段证据？"}
    G -->|否/冲突| H["DIAGNOSTIC_INCONCLUSIVE / NO_SINGLE_DOMINANT"]
    G -->|是| I["形成单一瓶颈假设与优化提案"]
    H --> J["T4 基线独立配对 TPOT（单独审批）"]
    I --> J
    J --> K{"基线 TPOT CI 对 1.2× 的判定"}
    K -->|下界 > 1.2×| L["POSITIVE_SYSTEM_EVIDENCE（限实测范围）"]
    K -->|上界 < 1.2×| M{"T3 是否有可干预瓶颈？"}
    K -->|跨越 1.2×| N["按预注册上限最多 50 对；否则 INCONCLUSIVE"]
    M -->|否| O["NEGATIVE_RESULT_MECHANISM_UNRESOLVED / NO_SINGLE_DOMINANT"]
    M -->|是| P["T5a 单一瓶颈优化提案 + 新审批"]
    P --> Q["T5b 最小实现 / kernel correctness / stage microbench"]
    Q --> R{"局部优化正确且命中目标阶段？"}
    R -->|否| S["回滚/停止；记录负结果，不堆参数"]
    R -->|是| T["T6 优化后独立配对 TPOT（新审批）"]
    T --> U{"优化后 95% CI"}
    U -->|下界 > 1.2×| V["有限范围 POSITIVE_SYSTEM_EVIDENCE"]
    U -->|上界 < 1.2×| W["NEGATIVE_RESULT_WITH_MECHANISM 或 UNRESOLVED"]
    U -->|跨越门槛| X["INCONCLUSIVE；达到样本上限停止"]
    L --> Y["T7 最终报告 / 归档"]
    N --> Y
    O --> Y
    S --> Y
    V --> Y
    W --> Y
    X --> Y
    H --> Y
```

**重要顺序**：先完成 T3 诊断，再做 T4 基线 TPOT 确认，然后才考虑针对瓶颈优化。这样优化前后有独立基线，不会把“发现瓶颈”和“优化后测得更快”混为一件事。

---

## 2. OpenCode 的总执行规则

OpenCode 可以自主完成每个已授权任务中的代码检查、文档、测试、分析、审计材料和有限 Smoke；但**不能自行扩大授权范围**。每个任务开始前必须读取本文件、对应 Issue、PS 最新章节和当前 HEAD，再写任务执行记录。

### 每个任务固定生命周期

1. **Plan Supervisor（PS）任务前检查**：核对依赖、当前授权、输入/输出、成本、停止条件；无授权则 BLOCK。
2. **Code Auditor（CA）预审**：代码改动清单、数学/state 不变量、测试和回滚方案。
3. **Experiment Auditor（EA）预审**：实验矩阵、样本单位、计量层级、阈值、随机化/配对规则。
4. **实施最小代码变更**：仅改该任务白名单文件；不顺手重构，不扩大目标。
5. **Smoke**：先最小输入；记录精确命令、环境、PID、日志、退出码、commit、输入 hash。
6. **CA Smoke 后复审**：审实际 diff、测试结果、Smoke 产物；发现越界立即 BLOCK。
7. **EA 签署**：确认 Smoke 结果和全量协议是否合格。
8. **PS 明确授权下一阶段**：没有书面 YES 不进入全量。
9. **RM 运行监视**：任何正式 GPU/profile/benchmark 必须启用；按批准阈值监视进程、日志、显存、OOM、超时、冻结 hash。
10. **执行与归档**：原始数据只追加不覆盖；每个 run 唯一 ID。
11. **DA 分析**：独立读取原始数据，报告异常、缺失、effect size 和不确定性；不得挑选有利配置。
12. **CA + PS 结果复核**：对代码、测量、统计和结论边界复核；关闭任务或创建有限修复任务。

五个角色必须逐任务留痕：CA、EA、DA、PS、RM。确实不适用时写 N/A 和理由；不能省略角色记录。若 OpenCode 无法提供每 15 分钟后台 RM agent，则必须明确记录能力限制，采用可验证的轮询/脚本监视；不得声称后台监控已经发生。

### 统一实验数据合同

每个结果文件至少包含：
- `schema_version`、`run_id`、UTC 时间、commit SHA、dirty 状态、环境指纹、checkpoint SHA256、tokenizer revision/hash。
- mode、context length、decode steps、batch、weight/state dtype、`TRITON_DEFAULT_FP_FUSION`、seed、prompt/token hash。
- mode order、reset/prefill 确认、PID、exit code、trace backend、instrumentation 状态。
- correctness：logits、每层 state、conv history 的 finite 与误差；snapshot 不得落入 timing 区间。
- 分层时间：CPU op、CUDA op、CUDA kernel、CUDA Event 区间、CPU wall-clock、launch count；禁止跨层相加。
- abort_reason、异常/重试记录、显存峰值口径。

重复运行必须使用唯一 `run_id` 文件名，原始数据不可覆盖。统计脚本必须能从原始 JSON/JSONL 完全重算摘要。

---

## 3. T1 — Gate A：阶段标记可用性 Smoke（当前唯一可执行实验）

**授权来源**：PS §43；仅 L64/S2，fused/two_pass 各一次。  
**Issue**：#3。  
**目标**：确认七个目标阶段是否可识别；不测性能、不推断瓶颈。

### 执行前
- 将 `T3_APPROVAL_PACKET.md` 与设计审查报告视为已提交基线；确认当前 HEAD 与文件 SHA。
- CA 审查 Gate A 实际 diff；若零代码变更，写明 CA N/A 理由。
- EA 对 L64/S2 两次 Smoke、sidecar 和停止条件签署。
- PS §43 已授权 Gate A，但仍必须遵守 §43.3 的实施前置。
- RM 对短 Smoke 可 N/A，但需登记 PID、命令、日志、显存和无残留进程的理由。

### 代码检查重点（来自 T2 现状）
- finite 必须覆盖 profile/correctness run 的最终 logits、每层 S、conv history，不可只检查 warmup logits。
- 生成真实 correctness sidecar；不能只返回 snapshot 后丢弃。
- Chrome trace 失败时，只有实际写出可解析的 structured events/阶段 JSON 才能标记 structured fallback；否则标 unavailable。
- 每个 run 使用唯一 ID，不能覆盖同 mode/context 的历史产物。
- 统一记录实际跨 run 顺序；单次 `[mode]` 不能冒充整体 mode order。
- 计量和 snapshot/序列化区间必须隔离。

### Gate A 验收
- fused 与 two_pass 各一次，L64/S2。
- trace 或 structured JSON 能识别 §3 的全部 7 个阶段；无法识别的必须逐项写 `unavailable`。
- correctness sidecar 存在，`finite=true`，`state_count=24`；snapshot 包含所有层的 S 与 conv history。
- 两次退出码为 0；无 OOM/timeout/Traceback；产物可解析。
- **通过**：仅表示可以申请正式 T3，不代表瓶颈已确认。
- **失败**：`DIAGNOSTIC_INCONCLUSIVE`。只允许创建一个最小 instrumentation 修复子任务；修复只针对缺失标签/sidecar/trace schema，不允许开始正式 profile。

---

## 4. T2 — 正式 T3：同协议模型阶段诊断（Gate A 通过后另行审批）

**Issue**：#3。当前未授权。

### 设计矩阵
- E4 固定 checkpoint、tokenizer、同 prompt/token。
- BF16 权重、FP32 recurrent state、batch=1、fp_fusion=0。
- L128、L512；fused、two_pass；decode S=8。
- 每个 mode/context 建议 3 次短 profile，仅检查阶段时间线可重复性；这些不是独立 TPOT 样本，不做 bootstrap。
- 每个采集前 reset state + 相同 prefill；profile run 与 correctness sidecar 分离。
- 固定交错顺序并记录；每次采集 run_id 唯一。

### 必须输出
- 两种模式的 Chrome trace 或 structured event JSON。
- 七阶段时间表：`qkv_projection`、`short_convolution`、`gate_projection`、`recurrent_kernel`、`output_norm_projection`、`residual_mlp_rmsnorm`、`host_dispatch_launch_gap`。
- CPU op、CUDA op、CUDA kernel、CUDA Event、CPU wall-clock、launch count 分层报告。
- instrumentation overhead 单列；不能把 profiler 结果直接当正式 TPOT。
- correctness sidecar：末位置完整词表 logits、每层 S、每层 conv history。
- `unavailable`/`aggregate`/`unknown` 保留，不插补、不猜测。
- recurrent 模型占比保持 `UNCONFIRMED`，除非 7 个阶段均可识别、同协议、两模式配对测量且口径可复核。

### 结果分类
- `DIAGNOSTIC_COMPLETE_WITH_MECHANISM)：阶段证据可重复、能解释差异。
- `DIAGNOSTIC_NO_SINGLE_DOMINANT_STAGE)：多个阶段分散，没有单一主导项。
- `DIAGNOSTIC_INCONCLUSIVE)：标记缺失、测量冲突、instrumentation overhead 扭曲排序或 correctness 失败。

T3 只诊断，不宣称 speedup、TPOT 改善或系统门槛翻转。T3 完成后必须 CA/DA/PS 复核，再决定是否批准 T4。

---

## 5. T3 后的瓶颈决策树（核心新增分支）

T3 不应只写“瓶颈在哪”，还要回答“该瓶颈是否可被 SEAL 的单一、可证伪优化改变”。**只有明确证据支持的分支才可提交优化提案。**

### Branch A — recurrent_kernel 是主要可优化项

触发条件：
- recurrent 阶段标签可识别，且其区间时间在重复采集中稳定；
- fused 与 two_pass 的 recurrent 阶段差异方向一致；
- state snapshot correctness 通过；
- 不是把 CUDA kernel self time、CPU op time 和整个 decode wall time 混为一谈。

下一步：
1. T4 先完成优化前的独立配对 TPOT 基线。
2. 建立单一 kernel 假设：例如寄存器压力、occupancy、memory transaction、warp mapping、load/store 指令或 launch 行为中的一个。
3. 先做静态/编译产物检查和小规模 microbench；只改变一个因素。
4. 每个候选先 correctness Smoke，再 CA；EA/PS 单独批准后才跑性能实验。
5. 若没有机制证据支持某个参数，不允许盲目 tile sweep。

### Branch B — QKV / gate projection / GEMV / MLP 主导

下一步不是继续调 recurrent kernel，而是针对已定位的 projection/MLP 路径形成独立假设：
- 确认具体线性层形状、dtype、stride、权重布局、调用次数、kernel launch 数。
- 分清 GEMV、GEMM、PyTorch op 与实际 CUDA kernel；不能把 `aten::mm` 直接当成某个 kernel。
- 检查是否有重复投影、布局转换、临时张量、无效同步或多余拷贝。
- 可提出的候选：权重预打包/布局优化、等价的矩阵向量执行路径、相邻 pointwise 操作融合；每项都要有单独假设和 correctness contract。
- 不得未经单独审批替换精度、改变模型结构、改用量化或引入新的库后声称等价。

### Branch C — short convolution / norm / output projection 主导

下一步：
- 确认 stage 时间与 kernel count 是否一致，检查是否由多个小 kernel 和中间张量构成。
- 评估相邻 pointwise/reshape/normalization 操作是否有安全融合空间。
- 若是大矩阵乘法主导，转 Branch B；若是 host launch gap 主导，转 Branch D。
- 每个优化仅能针对一个明确 stage，不能把多个改动捆绑后无法归因。

### Branch D — host dispatch / launch gap 主导

下一步：
- 先证明 CPU wall-clock 与 CUDA Event 区间差异稳定，排除异步同步位置错误和 profiler 插桩偏差。
- 检查 Python dispatch、重复对象创建、动态分支、同步点和 launch 数。
- 可以提出减少 Python 开销、复用预分配对象或减少 launch 的方案。
- CUDA Graph 当前不在授权内；如认为必须尝试，单独建提案、单独做正确性与动态 state 生命周期审查，等待新批准。

### Branch E — 没有单一瓶颈 / profile 结果冲突

- 不做优化。
- 只允许一项有明确问题定义的补充诊断；例如某阶段被 profiler 合并、某个 stage range 覆盖重叠、异步时间线不一致。
- 若一次有界补充诊断仍无法解释，结案为 `DIAGNOSTIC_INCONCLUSIVE` 或 `DIAGNOSTIC_NO_SINGLE_DOMINANT_STAGE`。
- 不得把“继续 profile”变成无上限任务。

---

## 6. T4 — 优化前独立配对 TPOT 基线（T3 后单独审批）

**Issue**：#4。当前未授权。

### 测量单位
一个独立 paired block：fused 与 two_pass 两个 arm 各自 reset state、重新 prefill，再对同一 token 序列 decode。AB/BA 随机化并记录 seed；两个 arm 不共享 recurrent state 轨迹。

### 主矩阵（沿用 T4 审批包）
- L128/L512，S16/S32，batch=1。
- 每主配置 30 个独立 paired blocks。
- 95% CI 跨越 1.2×且满足预注册精度条件时，最多扩至 50 对；达到上限停止。
- 3–5 对 Smoke 只验证 harness，不纳入正式统计。
- 主指标：paired log(speedup) 分析、geometric mean speedup 与 bootstrap 95% CI；另报 median paired speedup、paired difference、所有原始点。
- CUDA Event 与 CPU wall-clock 分开报告；不以 p95/p99 作 n=30 主结论。
- 多配置不得事后挑最好的一格；须预先声明主配置与多重比较处理。

### 判定
- CI 下界 >1.2×：在该实测范围支持系统门槛。
- CI 上界 <1.2×：确认该配置未达门槛。
- CI 跨门槛：按预注册上限扩样，之后 `INCONCLUSIVE`。
- correctness/state continuity 系统性失败：停止并回 CA，不允许静默丢弃失败样本。

---

## 7. T5 — 瓶颈定向优化（条件分支，必须新审批）

**这是新增阶段，不是自动授权。** 只有 T3 有明确可干预机制，且 T4 优化前基线已完成/结论足够明确，才可启动。

### T5a：优化提案
每次只选择一个瓶颈。提案必须包含：
- 观测事实、原始 trace/run IDs、目标 stage、当前占比和不确定性。
- 可证伪假设：若机制为真，哪个可观测指标应如何变化。
- 具体代码白名单、数学/state 不变量、潜在数值误差、回滚点。
- microbench、correctness、模型阶段 timing、最终 TPOT 的分层验收。
- 预计成本、GPU 时间、显存、abort 条件。
- 与已有 two_pass baseline 的公平比较方法。

### T5b：最小实现与局部验证
- 先建优化分支，不直接改动已归档的基线结果。
- 一次只改一个机制因素；每个候选最多做一个小 Smoke + 一个正式批准的局部实验。
- Kernel correctness：与 FLA oracle / two_pass 的输出与 final state 对照；finite、state、conv history 均检查。
- 性能 microbench：原始样本、编译配置、寄存器/occupancy/spill 信息、memory transaction 或可用的替代指标。
- 若目标 stage 没有改善、出现 correctness 回归、显存超过阈值或发生 spill/occupancy 恶化导致总时间变差，立即停止/回滚。
- 局部 microbench 加速不等于模型 TPOT 提升；不得提前写正向系统结论。

### 优化次数上限
- 首轮只允许一个选定 bottleneck、一个主优化假设。
- 首轮失败后，最多允许再提交一个不同机制的优化提案；必须说明首轮为何失败以及新证据为何支持第二个假设。
- 最多两轮。两轮后仍未改善目标 stage 或模型 TPOT，停止优化分支，结案为负面/机制未解结果，不继续堆 tile 或做无穷 sweep。

---

## 8. T6 — 优化后独立配对 TPOT 复测（仅优化局部验收通过后）

这是新的实验任务，不能复用 T4 原始样本，也不能把优化前后同一 state 轨迹的连续计时当作独立重复。

- 与 T4 同样的独立 paired-block 协议、prompt/token hash、reset/prefill、AB/BA 随机化。
- 优化前后使用同一主矩阵；保存代码 commit、kernel config、environment fingerprint。
- 主要对比：优化版本 fused vs 原始 two_pass baseline；次要对比：优化后 fused vs 优化前 fused。
- 对多重比较和优化选择偏差作披露；不能只报告被选中的最好配置。
- 仍以预注册 1.2×门槛判定；局部 kernel 加速不能替代模型级 CI。

结果分支：
- CI 下界 >1.2×：仅对已测模型/context/硬件支持有限正向系统证据。
- CI 上界 <1.2×：模型门槛未达到；结合 stage 变化报告机制结果。
- CI 跨门槛：达到最大样本数后 `INCONCLUSIVE`。
- 如果 stage 变快但 TPOT 不变：这是关键负面证据，分析收益被其他阶段/固定开销稀释的边界，不再自动开启第三轮优化。

---

## 9. 结果总决策树

| 证据状态 | 研究处置 | 后续 |
|---|---|---|
| Gate A 阶段标记不可用 | `DIAGNOSTIC_INCONCLUSIVE` | 最小工具修复一次；仍失败则停止 |
| T3 阶段可用且有明确主导机制 | `DIAGNOSTIC_COMPLETE_WITH_MECHANISM` | T4 基线；之后可申请单瓶颈优化 |
| T3 无单一主导项 | `DIAGNOSTIC_NO_SINGLE_DOMINANT_STAGE` | 不优化；T4 可独立判断系统收益 |
| T3 与 T4 冲突 | `INCONCLUSIVE` | 只允许一个有界复核假设 |
| T4 CI 下界 >1.2× | `POSITIVE_SYSTEM_EVIDENCE` | 限定 claim；是否优化不是必需 |
| T4 CI 上界 <1.2×且 T3 机制明确 | `NEGATIVE_RESULT_WITH_MECHANISM` 候选 | 申请 T5 优化；若优化无效则形成更强负面证据 |
| T4 CI 上界 <1.2×且机制不明 | `NEGATIVE_RESULT_MECHANISM_UNRESOLVED` | 停止盲目优化，报告限制 |
| T4/T6 CI 跨越 1.2×且到上限 | `INCONCLUSIVE` | 停止扩样 |
| 优化局部指标提升但 TPOT 无提升 | `NEGATIVE_RESULT_WITH_MECHANISM` 候选 | 记录收益传递边界；不启动无限优化 |
| 优化引起 correctness 回归 | 优化分支 BLOCK/回滚 | 保留失败证据，不做性能 claim |

---

## 10. 最终 T7 — 研究收口与报告

**Issue**：#5（需同步纳入 T5/T6 条件分支）。

必须同时呈现：
- operator 1.809×；
- E7 模型 TPOT 约 1.03×（真实运行、但 n=5 相关样本，统计强度不足）；
- T3 profile 证据等级；
- T4 优化前独立配对 TPOT CI；
- 如执行优化，T5 的局部 microbench 与 T6 优化后 TPOT CI；
- 所有失败、异常、回滚、unavailable 阶段和环境限制。

最终出口仅四类：
- `POSITIVE_SYSTEM_EVIDENCE`
- `NEGATIVE_RESULT_WITH_MECHANISM`
- `NEGATIVE_RESULT_MECHANISM_UNRESOLVED`
- `INCONCLUSIVE`

质量非劣性、跨模型/跨硬件泛化、serving/framework 收益仍是独立研究问题；没有新审批和数据不得写成已完成。

---

## 11. 当前任务清单（按实际依赖）

| 顺序 | 任务 | 状态 | 授权 |
|---|---|---|---|
| 1 | T2 工具与 Smoke | DONE | PS §42 |
| 2 | T3 Gate A L64/S2 | READY TO EXECUTE AFTER CA/EA PRECHECK | PS §43，仅此项 |
| 3 | T3 正式 profile | BLOCKED | Gate A + 新 CA/EA/PS |
| 4 | T4 优化前配对 TPOT | BLOCKED | T3 完成 + Smoke + CA/EA/PS |
| 5 | T5 瓶颈优化提案 | CONDITIONAL PLANNING | T3 机制明确 + T4 基线 |
| 6 | T5 实施/局部实验 | BLOCKED | 新 CA/EA/PS 授权 |
| 7 | T6 优化后 paired TPOT | BLOCKED | 局部验证通过 + 新 CA/EA/PS |
| 8 | T7 最终研究收口 | NOT STARTED | 有效 T3/T4；若优化则含 T5/T6 |

### OpenCode 首个启动任务

**只处理 T3 Gate A 的实施前检查和已授权 Smoke，不要提前做正式 T3。**

具体顺序：
1. 核对当前 main HEAD、dirty 状态、审批包 SHA 和工作树。
2. 读取 PS §43、T3_APPROVAL_PACKET §1/§3/§6/§8/§9、CA/EA 设计审查。
3. 对 T2 profile 工具做 CA 预审：修复或明确记录 finite/snapshot/fallback/run-id/mode-order 的必要缺口；改动只能限 Gate A 所需工具文件。
4. 先跑纯逻辑测试；CA 审实际 diff PASS。
5. EA 对 Gate A 命令和阈值 SIGN_OFF；PS 核实 §43 授权仍有效。
6. 执行 L64/S2 fused/two_pass 各一次 Smoke；RM 可 N/A 但必须留理由和资源记录。
7. CA 审 Smoke 后 diff/产物；DA 检查 sidecar/schema；EA SIGN_OFF；PS 再裁定。
8. 若 Gate A 通过，停止并提交正式 T3 申请；**不得在同一轮自动接着跑 L128/L512 profile**。
9. 若 Gate A 失败，最多创建一个最小修复任务；修复后只重跑受影响 Smoke。仍失败则 `DIAGNOSTIC_INCONCLUSIVE` 收口。

**当前唯一可以立即推进的实验仍是 Gate A。瓶颈优化阶段已经纳入完整计划树，但必须等 T3 找到可干预机制、T4 建立独立基线并重新审批后才能实施。**
