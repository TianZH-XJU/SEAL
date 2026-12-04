# Profiling 指导检索笔记（只读 / 不授权新实验）

> 日期：2026-11-27（UTC+08:00）。检索方式：MCP chrome-devtools 导航至 PyTorch 官方文档并取 a11y snapshot。
> 目的：在正式 T3 仍 BLOCKED 期间，核对 Gate A 阶段标记实现是否符合官方语义；**不修改代码、不运行 GPU、不改变授权状态**。

## 1. 检索到的官方说明

- 页面：`https://docs.pytorch.org/docs/2.15/generated/torch.autograd.profiler.record_function.html`（PyTorch 2.15 文档，2026-11-27 访问）。
- 关键原文：`torch.autograd.profiler.record_function` 是 "Context manager/function decorator that adds a label to a code block/function when running autograd profiler. **Label will only appear if CPU activity tracing is enabled.**"
- 页面：`https://docs.pytorch.org/docs/2.15/profiler.html`：
  - `ProfilerActivity.CPU` / `ProfilerActivity.CUDA` 为可选活动；`export_chrome_trace()` 导出 Chrome JSON，"If kineto is enabled, only last cycle in schedule is exported"。
  - `key_averages()` / `self_cpu_time_total()` 为聚合入口；2.15 `profiler.html` 原文："Enabling shape and stack tracing results in additional overhead. When record_shapes=True is specified, profiler will temporarily hold references to the tensors; that may further prevent certain optimizations that depend on the reference count and introduce extra tensor copies."（该句原文直接对应 `record_shapes` / `with_stack`；`profile_memory` 为另一开关，同样会增加采集开销，但不在该句逐字范围内）。
  - 旧版 autograd profiler 文档另有 "Enabling memory profiling or source attribution incurs additional profiler overhead" 的表述，但不属于 2.15 `profiler.html`，不得混引。
  - 大 trace 的 post-processing 可用 timeout 截断并返回部分结果。

## 2. 对 Gate A 实现的核对（无变更）

| 官方要求 | Gate A 实现 | 判定 |
|---|---|---|
| 标签仅在 CPU activity 开启时出现 | `profile(activities=[CPU, CUDA])` | 符合；解释了为何 6 个 `record_function` 标签均能识别 |
| 标签来自代码块/函数包裹 | 桥接中 `with _mark(stage):` 只读包裹 | 符合；不改 state 写入顺序/kernel 数学 |
| `export_chrome_trace` 仅在 kineto schedule 末周期导出 | Gate A 用单次 `profile()` 上下文（非 schedule 多周期），trace 7.46/7.54 MB | 符合；无多周期截断问题 |
| memory/source attribution 增加 overhead | Gate A 未开启 `profile_memory`/`with_stack`；`instrumentation_overhead_us=null` 明示未单独测 | 符合；不得把 cpu_wall 当 TPOT |
| 聚合入口 `key_averages()` | `stage_table` 由 `prof.key_averages()` 按标签聚合，count=96 | 符合 |

## 3. 对正式 T3 的非阻断提示（待审批时纳入）

1. 保持 `ProfilerActivity.CPU` 开启，否则阶段标签不会出现（这是 Gate A 已通过的前提）。
2. 正式 T3 若使用 `schedule` 多周期，注意 Chrome trace 只导出最后一周期；建议仍用单周期 `profile()` 或显式记录周期号。
3. 不要开启 `profile_memory`/`with_stack` 后把额外 overhead 混入阶段时间；须单列 `instrumentation_overhead_us`。
4. 大 trace 解析超时会导致部分结果；analyzer 须标记 `trace_truncated` 而非当作完整数据。
5. 以上均为**设计提示**，不构成对正式 T3 的执行授权；正式 T3 仍需 PS YES + CA/EA/RM 完整签署。

## 4. 边界

本笔记不改变 Gate A `DONE_GATE_A_PASS`、正式 T3 `BLOCKED_PENDING_PS_YES`、系统 FAIL/NO-GO、1.809× 与 1.03× 并列、Stage7/8、E2/E8 冻结、质量非劣未证、LAMBADA/RULER 未评测、已读全文=0 的任何状态。Gate A 每模式 n=1，是阶段标记可用性检查，**非独立 TPOT 样本**；本笔记不产生任何性能或瓶颈结论。
