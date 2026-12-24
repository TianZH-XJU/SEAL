# CA 实际 diff 审计 — T3 Gate A（只读）

- 审查对象：基线 `c8c645ead4ec98d94be1a0826250f62c5380b1d1` 起 4 文件 diff（+491/-77）；未跟踪的 `reviews/gate_a_execution_record.md` 为执行记录，非代码，未改动。
- 方法：纯只读 `git diff` / 源码核对；未运行 GPU；复核 `python -m pytest -q tests/test_profile_tool.py` = **9 passed**（52.00s）。
- 授权边界核对：改动恰为 T3_APPROVAL_PACKET §10 白名单 4 文件；无 kernel/state 语义、无框架/E2E8/CUDA Graph、无 benchmark/bootstrap。PASS。

## 六项预审缺口逐项判定

1. **finite 覆盖（PASS）** — `profile_model_decode.py` L192-201 独立 correctness run（reset→prefill→S 步，无 profiler、计时区间外）；L281-305 sidecar：`all_finite` 初值取 `corr_logits`（L283，末位置最终 logits），循环 `corr_snap` 对每层 `S`/`conv_hist` 做 `tensor_audit` 并 AND（L285-289），L305 `meta["finite"]=all_finite`。非 gate_a 仍用 warmup logits（L245、L273）属 T2 兼容。对比端 `analyze_profile.py` L100-106 同时校验 fused/two_pass 的 logits 与每层 S/conv_hist。不是只查 warmup。

2. **sidecar 落盘且可比（PASS）** — L338-342 明确写 `gateA_{run_id}_sidecar.json`；L300 `final_logits = corr_logits.float().cpu().flatten().tolist()` 为末位置完整词表向量；两次运行同 seed/token/prompt（L164-166、L167 token_hash、L258 seed）。`analyze_profile.py` L74-123 `compare_sidecars` 校验 mode 对、长度、state_count=24、5% 阈值。T2 丢弃 snapshot 的问题已消除。

3. **trace fallback（PASS）** — L99-117 `_write_events` 实际写可解析 JSON；L221-243：Chrome 失败后先 `_write_events` 成功才标 `active="torch_structured"` 并记 `events_path`（L228-231），连 events 写入也失败则标 `active="unavailable"`（L232-234）；structured 分支同理（L235-243）。非仅改 backend 字段。注意：`trace_status` 默认参数 L59 保留 `error→torch_structured`（T2 兼容，测试 L28-30 依赖），但真实执行路径全部显式传 `active`/`events_path`，不构成伪造风险。

4. **唯一 run_id（PASS）** — L327-330 `run_id = {mode}_L{length}_S{steps}_{UTC秒}`；L217-219、L338-342、L340-342 所有 Gate A 产物 stem 均含 run_id；`analyze_profile.py` L40 以 `gateA_*_meta.json` 聚合，历史产物不被覆盖。轻微提示：时间戳为秒级且 `--run-id` 可复用，同 mode 同秒重跑理论上会撞名；Gate A 的 fused/two_pass 前缀不同，不受影响，建议 EA 显式给唯一 `--run-id`。

5. **mode_order（PASS）** — L322 `--mode-order`、L331 `split(",")` 解析；L253 写入 meta manifest、L350 stdout 输出；`analyze_profile.py` L47 逐行回读。未提供时退化为 `[mode]`（L331），工具如实记录，不冒充全局。流程提示：EA 签署命令须传 `--mode-order fused,two_pass`，否则各 meta 仍只会是单元素列表；schema 未设“显式/默认”来源标记。

6. **显存峰值口径（PASS）** — L175 `load_peak_mb` 在 `reset_peak_memory_stats()`（L176）之前读取；L190 `profile_peak_mb` 在 profile 区间结束、reset 之后读取；L276-278 以 `peak_memory_mb_load` / `peak_memory_mb_profile` + note 分列，L355-356 stdout 同步。口径清晰。

## 设计残留核对

- 7 个 canonical 标签与包 §3（L44/L46）逐字一致：`triadic_gdn_decode.py` L36-44、`analyze_profile.py` L10-13、测试 L38-45；为 `short_convolution`（非 `short_conv`）；`host_dispatch_launch_gap` 为派生量（L135-142，符合 §3 L49）。PASS。
- `record_function` 只读：`_mark` L53-57 默认 `nullcontext`；L132-175 包裹的操作与原码逐句相同，state 写入 L170-171、conv 历史、qk 归一化、kernel 调用参数（L159-169）均未变；install L193-194 MLP 包裹不改语义。PASS。
- 默认无参 T2 兼容：`normalize_args` L46-52、`trace_status` L55-63、非 gate_a 文件名 L343-346；标记默认关闭（测试 L47-53）。`profile_mode` 返回 4 元组仅 main L334 调用，仓库无外部调用者。PASS。
- `stage_status` 不伪造：L208 仅在 `missing` 为空时为 `available`；非 gate_a 标记关闭 → `unavailable`（测试 L28-30）。PASS。
- `instrumentation_overhead_us` 不编造：L269-270 置 `None` 并注明未单独测量。PASS。
- `rel_logits` 分母=two_pass：`analyze_profile.py` L86、L113（`reference_denominator` 明示 NOT FLA）。PASS。
- Gate A 样本不与正式 T3 混用：`gateA_` 前缀（L217/L339）与 T2 `profile_`（L344）分离；analyzer 分别 glob（L40 vs L144）。PASS。
- 无 speedup/TPOT/瓶颈宣称：note 字段 L220、L269-270、`analyze_profile.py` L69-70/L122 均为否定式；包 §0 L13 一致。`cpu_wall_us`/`cuda_event_us` 为原始实测值，未换算 TPOT。PASS。

## 越界/伪造风险

未发现越界或伪造。唯一潜在歧义为 `trace_status` 默认参数的 `error→torch_structured`（T2 helper，真实路径不触发）及上述 run_id 秒级精度；二者均不阻塞 Gate A Smoke。阶段是否真正在 Chrome/events 中可识别仍须由 Gate A Smoke 实测确认（本审计仅验证代码逻辑与测试，未跑 GPU）。

## 结论

**DIFF PASS（允许跑 Gate A Smoke）**。前提：EA 签署命令时传 `--mode-order fused,two_pass` 并使用唯一 `--run-id`，且 Smoke 后由 EA/DA 依包 §1/§6 复核 7 阶段可识别、sidecar、`finite=true`、`state_count=24`、`rel_logits<=5%`。
