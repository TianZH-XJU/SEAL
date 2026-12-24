# T5a 瓶颈定向优化提案骨架（CONDITIONAL PLANNING / NOT AUTHORIZED）

> 状态：**骨架，未授权**。前置：正式 T3 有明确可干预机制 + T4 优化前基线完成 + 新 PS YES。
> 规则：每次只选一个瓶颈；一次只改一个机制因素；最多两轮，第二轮必须解释首轮失败并给出新证据；不得盲目 tile sweep。

## 1. 提案必填字段（每次一份）

- 观测事实、原始 trace/run_id、目标 stage、当前占比与不确定性。
- 可证伪假设：若机制为真，哪个可观测指标应如何变化（方向 + 幅度 + 反证条件）。
- 代码白名单、数学/state 不变量、潜在数值误差、回滚点（git commit / 分支）。
- 分层验收：microbench → correctness → 模型阶段 timing → 最终 TPOT。
- 成本、GPU 时间、显存、abort 条件、与 two_pass baseline 的公平比较。

## 2. 分支对照（来自执行树 §5）

| 分支 | 触发证据 | 允许方向 | 禁止 |
|---|---|---|---|
| A recurrent_kernel | 标签稳定、两模式差异方向一致、correctness 过、不混层级 | 单一假设：寄存器压力/occupancy/memory transaction/warp mapping/load-store/launch 之一；先静态编译产物与小 microbench | 无机制证据的 tile sweep |
| B QKV/gate/GEMV/MLP 主导 | 线性层阶段稳定主导 | 形状/dtype/stride/权重布局/调用次数/kernel launch 核对；权重预打包、等价矩阵向量路径、相邻 pointwise 融合 | 未经审批改精度/结构/量化/新库并称等价 |
| C conv/norm/output projection | 小 kernel 多、中间张量多 | 确认 stage 与 kernel count 一致；评估安全融合；大 GEMM 转 B，host gap 转 D | 捆绑多个改动无法归因 |
| D host dispatch/launch gap | CPU wall 与 CUDA Event 差异稳定 | 先排除同步点/插桩偏差；减 Python dispatch、复用预分配对象、减 launch | CUDA Graph 需单独提案与审批 |
| E 无单一瓶颈/冲突 | 不复现或阶段冲突 | 最多一次有界补充诊断 | 不做优化；`INCONCLUSIVE`/`NO_SINGLE_DOMINANT_STAGE` 收口 |

## 3. T5b 实施约束

- 先建优化分支，不改已归档基线结果；一次只改一个因素；每候选最多一个小 Smoke + 一个正式批准的局部实验。
- Kernel correctness 对 FLA oracle / two_pass：输出、final state、finite、state、conv history 全检查。
- 性能 microbench 保留原始样本、编译配置、寄存器/occupancy/spill、memory transaction 或替代指标。
- 目标 stage 未改善、correctness 回归、显存超阈、spill/occupancy 恶化导致总时间变差 → 立即停止/回滚。
- 局部 microbench 加速 ≠ 模型 TPOT 提升；不得提前写正向系统结论。

## 4. 轮次上限与收口

- 首轮：一个 bottleneck、一个主假设。失败后最多再提交一个不同机制提案，说明首轮为何失败、新证据为何支持第二假设。
- 两轮后仍未改善目标 stage 或模型 TPOT：停止优化分支，结案为负面/机制未解结果，不继续堆 tile。
- 局部通过后仍须新审批才能进 T6 优化后独立 paired TPOT；T6 不复用 T4 样本。

## 5. 永久边界

算子 1.809× 与模型 1.03× 并列；系统 FAIL/NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结；LAMBADA/RULER 未评测；质量非劣未证；已读全文=0。本骨架不授权任何优化实施。
