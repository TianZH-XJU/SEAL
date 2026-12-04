# R1 CA 审计 — Gate A 执行前就绪（48h 循环 Round 1 第 1/4 审计，只读）

- 基线实核：`git rev-parse HEAD`=`c8c645ead4ec98d94be1a0826250f62c5380b1d1`，`ls-remote origin main` 同 SHA，`rev-list --left-right --count HEAD...origin/main`=0/0。
- 工作树实核：仅 §10 四工具文件 modified + `reviews/plan_supervisor_init.md` 新增 §46 章节 + 3 份未跟踪记录/台账/checkpoint；未跟踪中无源码/kernel/冻结产物。
- 方法：纯只读 `git diff` / 源码逐行核对 + 冻结 hash 实核 + CPU-only 逻辑测试重跑（`python -m pytest -q tests/test_profile_tool.py` = **9 passed in 54.91s**）；**未运行 GPU、未改任何文件**，本报告为唯一写入。
- 冻结 hash 实核一致：`T3_APPROVAL_PACKET.md`=`0CFD4850…D2A`、`NEXT_PHASE_EXECUTION_TREE.md`=`A54EC0D5…DEE`、`model.safetensors`=`295ECD66…9D5`。

## 1. 代码变更白名单 — PASS
实际 diff 恰为 T3 包 §10 四文件：`scripts/profile_model_decode.py`、`src/models/triadic_gdn_decode.py`、`scripts/analyze_profile.py`、`tests/test_profile_tool.py`；`reviews/plan_supervisor_init.md` §46 为文档、非代码。逐行比对 `decode_forward`：原操作全部原样保留，仅外包 `with _mark(...)`；state 写入 `st["S"]=S.detach()` / `st["conv_hist"]=hist[:,1:,:].detach().clone()` 顺序与内容不变，conv 历史切片、qk `normalize`、kernel 调用参数（scale / block_v=16|8 / num_warps=8|4）逐字未变；`install` 中 MLP 仅包一层 no-op 标记。无 kernel、math、state 语义、模型结构、冻结产物改动。

## 2. 调用链与阶段标记 — PASS
- 只读且默认关闭：`_STAGE_MARKERS={"enabled":False}`，`_mark()` 默认返回 `nullcontext()`；仅 `profile_mode(gate_a=True)` 调 `enable_stage_markers(True)`，无参/T2 路径零标记；`record_function` 不改变被包裹语句语义。
- 7 个 canonical 标签与包 §3 L44/L46 逐字一致：`qkv_projection`/`short_convolution`/`gate_projection`/`recurrent_kernel`/`output_norm_projection`/`residual_mlp_rmsnorm`/`host_dispatch_launch_gap`（末位）；`short_convolution` 非 `short_conv`；桥接端 6 个 record_function + profiler 端 1 个派生量。
- host gap 派生而非伪造：`_stage_table` 由真实 `cpu_wall_us - cuda_event_us` 计算，`value_us=max(0.0,gap)`、`host_gap_clamped=(gap<0)`，符合 §3 L49；未命中标签一律 `status="unavailable"` 并入 `missing`，`stage_status` 仅在 missing 为空时为 `available`。

## 3. 数值稳定性与正确性 — PASS
- 独立 correctness run 位于 profiled/timed 区间之外（`cuda_end.synchronize()` 之后、`with profile(...)` 之外）：`reset_states()`→`_hidden`→S 步→`get_state_snapshot()`，无 profiler；`decode_step` 返回 `lm_head(x)` 即末位置 `[B,vocab]` logits。
- finite 覆盖完整：`final_logits=corr_logits.float().cpu().flatten().tolist()`（末位置完整词表）；`all_finite` 由 `torch.isfinite(corr_logits).all()` 起，逐层对 `S`/`conv_hist` 的 `tensor_audit`（shape/dtype/finite/absmax/sha256）做 AND；gate_a 下 `meta["finite"]=all_finite`。
- rel_logits 分母为 two_pass：`compare_sidecars` 取 `lf=fused.final_logits`、`lt=two_pass.final_logits`，`denom=max(abs(x) for x in lt)`，`reference_denominator` 明示“two_pass final-position full-vocab logits (NOT FLA reference)”；阈值 5%，双端 `state_count==24`，逐层 S/conv finite 与 S shape match。

## 4. 测试覆盖与回滚 — PASS
9 项测试独立重跑全过，覆盖新增契约：mode/normalize（gate_a→(64,2)）、trace 三态 fallback（chrome/structured/unavailable + events_path）、7 标签 canonical 与 `short_conv` 排除、标记默认关闭/可切换、`tensor_audit` 有限性、sidecar 比较通过与大偏差拒绝。回滚：去掉 `--gate-a` 即回默认无标记 T2 行为；`gateA_{run_id}` 前缀与 T2 `profile_*` 分离，analyzer glob 分离；执行前实核 `results/end_to_end/` 无 `gateA_*` 与 `phase1_correctness_state_snapshot.json`，原始产物不覆盖。

## 5. 风险 — 无阻塞项
未发现越界、伪造、覆盖原始产物或把 Gate A 当正式实验的隐患（note/purpose/schema 均标注 stage-marker smoke，`instrumentation_overhead_us=None` 明示未测，trace 仅在 `_write_events` 真实写盘成功后才标 `torch_structured`）。非阻塞观察：(a) `trace_status` 默认参数仍保留 `error→torch_structured`（T2 兼容，真实执行路径均显式传 `active`/`events_path`）；(b) 默认 run_id 为秒级时间戳，EA 已显式传唯一 `fused_r1`/`two_pass_r1` 规避；(c) `tokenizer_revision` 为硬编码常量，Gate A 使用合成 token，属记录项而非实际 tokenizer 校验；(d) `compare_sidecars` 输出路径固定，仅为派生分析文件、不覆盖原始产物。建议 EA 保持唯一 run_id，Smoke 后依包 §1/§6 复核 7 阶段可识别性、sidecar、`finite=true`、`state_count=24`、`rel_logits<=5%`。

## 结论
**PASS（允许 Gate A Smoke）**。本审计仅验证执行前代码/逻辑与证据一致性；7 阶段是否真正在 Chrome/events 中可识别须由 Smoke 实测确认，跑后按 R2 由 CA 产物复审 + DA sidecar/schema 检查 + EA SIGN_OFF + PS 再裁定。
