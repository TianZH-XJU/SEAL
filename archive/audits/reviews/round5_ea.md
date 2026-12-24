# Round 5 — Experiment Results Auditor（EA）审计报告（3/4，CA → RM → EA → DA 串行，只读）

- 角色/顺序：SEAL 主循环 EA；在 CA PASS（`reviews/round5_ca.md`，误引修正后复审 PASS）、RM PASS（`reviews/round5_rm.md`）之后、DA 之前完成。本报告为唯一允许写入。
- 只读声明：仅用 `glob`/`read`/`grep`/只读 `webfetch` 审阅；**未改源码/数据/台账/checkpoint/其他报告，未运行 GPU/benchmark，未启动任何实验**。写入仅本报告一个文件。
- 审计对象：`PROFILING_GUIDANCE_NOTES.md`（未跟踪新文件），作为**外部指导证据**审阅，非本轮实验结果。
- 审计时刻：2026-11-27（UTC+08:00）；工作目录 `D:\experiment-tzh`；HEAD `04fec2c0c6a5ccf296ad27c3a7ecabe470cfd981`（与 R5 CA/RM 一致）；工作树未跟踪仅该笔记 + `round5_ca.md` + `round5_rm.md`。

## 1. 来源可追溯与逐字原文（审计点 1）— PASS

- 笔记 L3/L8/L10 载明检索方式为 MCP chrome-devtools 导航至 PyTorch 2.15 官方页并取 a11y snapshot，访问日期 2026-11-27；URL 明确：`.../docs/2.15/generated/torch.autograd.profiler.record_function.html` 与 `.../docs/2.15/profiler.html`。来源可追溯、版本锁定 2.15（独立 webfetch 显示 profiler.html "Last Updated On: Sep 04, 2026"，非滚动 stable 页）。
- **逐字核验**：本次独立 webfetch 两页全文，确认笔记中三处直引均为逐字原文：
  1. L9 `"Context manager/function decorator that adds a label to a code block/function when running autograd profiler. Label will only appear if CPU activity tracing is enabled."` — 与 record_function 页完全一致。
  2. L11 `"If kineto is enabled, only last cycle in schedule is exported"` — 与 profiler.html `export_chrome_trace` 段完全一致。
  3. L12（修正后）`"Enabling shape and stack tracing results in additional overhead. When record_shapes=True is specified, profiler will temporarily hold references to the tensors; that may further prevent certain optimizations that depend on the reference count and introduce extra tensor copies."` — 与 profiler.html Note 段完全一致。
- **误引闭环**：CA 所指第 12 行误引（旧 autograd 句 + 错配 2.15 出处）已修正为上述 2.15 原文；新增 L13 明示旧 autograd profiler 的 `"Enabling memory profiling or source attribution incurs additional profiler overhead"` 不属于 2.15 `profiler.html`、"不得混引"。误引与出处错配均已消除，且与本次独立检索一致（2.15 profiler.html 全文确不含该旧句）。PASS。

## 2. 指导 ↔ Gate A 实现映射（审计点 2）— PASS

逐项对照源码与原始产物（`profile_model_decode.py`、`triadic_gdn_decode.py`、`gateA_*_meta.json`、trace 文件）：

- **record_function 需 CPU activity**：官方语义 ↔ Gate A `with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:`（单次上下文，profile_model_decode.py 计时段），CPU 已开启；`triadic_gdn_decode.py` 中 6 处 `with _mark(...)`（qkv/short_conv/gate/recurrent/output_norm/residual_mlp）+ `_stage_table` 派生 `host_dispatch_launch_gap` = 7 标签。产物 meta `stage_status=available`、`missing_stages=[]`、6×`ok` + 1 `derived`。L20 映射属实。`_mark` 定义为 `record_function(stage)`／`nullcontext()`（L53），只读包裹，不改 state 写入顺序或 kernel 数学，L21 映射属实。
- **key_averages 聚合**：`_stage_table` 经 `prof.key_averages()` 聚合、`self_cpu_time_total`/`self_device_time_total` 取 metric；产物各阶段 `count=96`。L24 映射属实。
- **export_chrome_trace 仅 schedule 末周期**：Gate A 用单次 `profile()` 上下文、无 `schedule` 多周期，故无末周期截断问题；实测 trace `7461560`/`7542196` B ≈ 7.46/7.54 MB。L22 映射属实。
- **overhead 来源**：Gate A `profile()` 仅传 `activities`，未开 `profile_memory`/`with_stack`；meta `instrumentation_overhead_us=null` + `overhead_note="not measured separately; profiler overhead is inside cpu_wall_us; profile is NOT TPOT"`，派生 gap note 亦标 "not TPOT"。L23 映射属实，且未把 cpu_wall 当 TPOT。

## 3. 只读设计提示 / 非 T3 授权 / 外部文档非实验数据（审计点 3）— PASS

- 标题即「只读 / 不授权新实验」；L4 明示「不修改代码、不运行 GPU、不改变授权状态」；§3 五条结尾（L32）明示「均为设计提示，不构成对正式 T3 的执行授权；正式 T3 仍需 PS YES + CA/EA/RM 完整签署」。
- 外部文档仅作**官方语义核对参照**：全文无性能、瓶颈、TPOT、speedup、CI 或系统门槛结论；未据 trace/gap 推断瓶颈，未把 PyTorch 文档当作本轮实验数据。笔记未新增任何实验产物（无 trace/benchmark/质量日志），Gate A 产物 mtime/内容未被触碰（与 RM §1/§3 一致）。PASS。

## 4. 永久边界（审计点 4）— PASS

- §4（L34–36）以「本笔记不改变……的任何状态」作总括，并逐项列举：`DONE_GATE_A_PASS`、正式 T3 `BLOCKED_PENDING_PS_YES`、系统 FAIL/NO-GO、1.809× 与 1.03× 并列、Stage7/8、E2/E8 冻结、质量非劣未证、LAMBADA/RULER 未评测、已读全文=0。与 CA/RM 记录及 checkpoint/台账一致，未翻案 NO-GO。
- **n=1 非独立 Gate A 样本性质**：枚举项未单列「n=1/非独立」字样，但（a）总括「任何状态」覆盖该性质；（b）笔记通篇将 Gate A 定位为阶段标记可用性检查，引用 `instrumentation_overhead_us=null`、单次 `profile()`，未声称独立样本或 n>1；（c）原始 meta `purpose=stage_marker_availability`、`independent=false` 与既有 EA/DA 报告完整保留。故该性质未被削弱或推翻。属非阻塞措辞粒度观察，非缺口。

## 5. 正式 T3 五条提示可执行且不越权（审计点 5）— PASS

1. 保持 `ProfilerActivity.CPU` 开启 — 可执行，符合官方语义与 Gate A 已验证前提。
2. `schedule` 多周期注意仅末周期导出；建议单周期 `profile()` 或显式记周期号 — 可执行，与官方原文一致。
3. 不把 `profile_memory`/`with_stack` 额外 overhead 混入阶段时间；须单列 `instrumentation_overhead_us` — 可执行，与 `DATA_CONTRACT_FIELDS.md`/`FORMAL_T3_APPROVAL_REQUEST.md` 既有字段契约一致。
4. 大 trace 解析超时返部分结果；analyzer 须标记 `trace_truncated` 而非当作完整数据 — 可执行，与官方 `post_processing_timeout_s` 语义一致；属设计标记建议（CA 已判非官方强制），不构成运行许可。
5. 明言以上均为设计提示、不构成授权，正式 T3 仍需 PS YES + CA/EA/RM 签署 — 越权闸门明确关闭。

五条均为待审批时纳入的设计层提示，未启用正式 T3、未放宽 RM 前置（直接捕获 `exit=`、N/A 禁沿用、abort 阈值、`exit=NOT_CAPTURED` 缺口不得沿用）。PASS。

## 6. 非阻塞观察（不影响结论）

- L12 括号将 `profile_memory` 与 `with_stack` 并列为该直引开销来源；严格说该 2.15 原文只讲 shape/stack tracing（`record_shapes`/`with_stack`），未含 `profile_memory`。但此为非直引的解释性指认，且 L13 已明确排除把旧 "memory profiling overhead" 句混入 2.15，核心结论（两开关均未开、overhead 未单测、cpu_wall≠TPOT）有产物支撑，不构成误读。CA 复审亦作同判。
- 笔记未显式逐字写出「n=1 非独立」（见 §4），由总括条款与原始产物保留，建议后续若再修订可补该字样，但非本次必需改动。

## 结论

**EVIDENCE_ADMISSIBLE_READONLY** — `PROFILING_GUIDANCE_NOTES.md` 作为外部指导证据可采信且仅限只读用途：来源可追溯、三处直引逐字准确、误引已闭环且明示不得混引旧 autograd 页（审计点 1 PASS）；与 Gate A 实现的五项映射均经源码/产物核实属实（审计点 2 PASS）；为只读设计提示、不构成正式 T3 授权、未把外部文档当实验数据、无性能/瓶颈/TPOT 结论（审计点 3 PASS）；永久边界含 n=1 非独立性质均保留（审计点 4 PASS）；正式 T3 五条提示可执行且未越权（审计点 5 PASS）。无 CHANGES_REQUIRED，仅两条非阻塞观察。允许按序进入 DA。本报告不授权任何 GPU 运行、样本采集或状态变更。报告路径：`reviews/round5_ea.md`。
