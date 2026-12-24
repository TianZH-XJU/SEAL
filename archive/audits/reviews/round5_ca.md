# Round 5 CA 审计（1/4，串行首位）— 只读

- 对象：`PROFILING_GUIDANCE_NOTES.md`（未跟踪新文件）；HEAD `04fec2c0c6a5ccf296ad27c3a7ecabe470cfd981`，local/remote 一致、dirty 仅该笔记、0/0；无 `formal_*` 产物。未改源码/数据/其他报告，未跑 GPU。
- 方法：只读 `git status`/`git diff`、源码与 Gate A 产物核对；用 MCP chrome-devtools + webfetch 复核 PyTorch 2.15 官方文档原文。

## 逐项核对

1. **官方语义 ↔ Gate A 实现**
   - `record_function` 原文逐字匹配官方页（uid `Context manager/function decorator… Label will only appear if CPU activity tracing is enabled.`）；Gate A `profile(activities=[CPU, CUDA])`（`profile_model_decode.py` L182）开启 CPU，6 个 `with _mark(...)`（`triadic_gdn_decode.py` L132/134/147/149/172/193）+ 1 个派生 `host_dispatch_launch_gap` = 7 标签，与产物 `6×ok + 1 derived` 一致。PASS。
   - `export_chrome_trace` 原文逐字匹配（`…only last cycle in schedule is exported`）；Gate A 用单次 `profile()` 上下文、无 `schedule` 多周期，trace `7461560/7542196` B ≈ 7.46/7.54 MB，无截断问题。PASS。
   - `key_averages()` 为聚合入口、`self_cpu_time_total` 为 metric，均属实；`_stage_table` L126/129 经 `prof.key_averages()` 聚合，产物 `count=96`。PASS。
   - trace 解析超时返回部分结果（`post_processing_timeout_s`：官方原文逐字匹配）。作为设计提示提出 `trace_truncated` 标记属建议，非官方强制。PASS。
   - **发现一处引用错误（CHANGES_REQUIRED）**：笔记第 12 行以引号直引 `"Enabling memory profiling or source attribution incurs additional profiler overhead"` 并把出处写为 `https://docs.pytorch.org/docs/2.15/profiler.html`。该页全文（a11y snapshot + webfetch 双向核验）**不含此句**；该页实际原文为 `"Enabling shape and stack tracing results in additional overhead."`，且 `profile_memory`/`with_stack` 的参数释义分别是 track tensor memory allocation/deallocation、record source information (file and line number)。所引句子实际来自旧版 `torch.autograd.profiler.profile` 源码 docstring（legacy），并非所引 2.15 `profiler.html`。语义方向（memory/source 增加 overhead）虽不假，但属于**误引+把 overhead 过度外推到 memory profiling**，且以直引形式呈现，构成官方语义误读。需改为逐字引用该页真实原文，并相应说明参数释义；或明确标注为转述并改注真实出处。此修正为纯文档修订，不改变任何状态/授权/边界。

2. **只读 / 不授权声明**：标题及 L4、L25–35 明示「只读 / 不运行 GPU / 不修改代码 / 不改变授权状态」「均为设计提示，不构成正式 T3 执行授权；仍需 PS YES + CA/EA/RM 完整签署」，并逐条列出不改变的永久边界（Gate A PASS、正式 T3 BLOCKED、FAIL/NO-GO、1.809×/1.03× 并列、Stage7/8、E2/E8、质量非劣未证、LAMBADA/RULER、已读全文=0）。PASS。

3. **工作树 / HEAD**：HEAD 与预期一致；唯一未跟踪文件为该笔记；`git diff`/`git diff --cached` 均为空。Gate A 白名单 4 文件改动已提交于基线之后的 commit，工作树无 kernel/state/模型/冻结产物改动，无 `formal_*` 文件。PASS。

4. **台账 / checkpoint 指针**：`SEAL_48H_LEDGER.md` L27/36 与 `checkpoints/seal_48h_checkpoint.json` L32/38 均保持 `BLOCKED_PENDING_PS_YES`，`current_round=4`；笔记未写入任何台账，也未把「设计提示/检索」标记为进度或 DONE。无「规划当进度」。PASS。

5. **越界 / 伪造 / 覆盖原始产物**：笔记未修改或覆盖任何原始产物，`gateA_*.trace/meta/sidecar/summary`、checkpoint、台账均未触碰；未新增授权、未伪造签署或状态。除第 1 项引文准确性外，无越界隐患。PASS。

## 结论

**CHANGES_REQUIRED**（仅 1 项、文档级）：修正 `PROFILING_GUIDANCE_NOTES.md` 第 12 行的直引与出处——改用 PyTorch 2.15 `profiler.html` 的真实原文（shape/stack tracing overhead）并补 `profile_memory`/`with_stack` 参数释义，或标注为转述并改注真实出处。修正不涉及源码、GPU、授权或永久边界；不改台账/checkpoint。修毕即可进入 RM → EA → DA 串行审计。

## 复审闭环（Round 5 CA 复核，只读）

- 第 12 行现为 2.15 `profiler.html` 原文逐字一致："Enabling shape and stack tracing results in additional overhead. When record_shapes=True is specified, profiler will temporarily hold references to the tensors; that may further prevent certain optimizations that depend on the reference count and introduce extra tensor copies."（与 chrome-devtools a11y snapshot + webfetch 全文双向一致）。
- 新增第 13 行明示旧 autograd profiler 的 "Enabling memory profiling or source attribution incurs additional profiler overhead" 不属于 2.15 `profiler.html`、不得混引；误引与出处错配已消除。第 12 行括号中 `profile_memory`/`with_stack` 为开销来源的说明属非直引的合理指认，不构成新的误读。
- HEAD 仍 `04fec2c…`，dirty 仅笔记 + 本报告；其余内容、Gate A 核对表、只读/不授权声明、边界段均未变；无 GPU、无源码/台账/checkpoint/授权改动、无 `formal_*`。

**复审结论：PASS**（唯一 CHANGES_REQUIRED 已闭环，可交付 RM → EA → DA 串行审计）。
