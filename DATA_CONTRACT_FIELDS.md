# 统一实验数据合同字段清单（逐字版 / 规划）

> 状态：**规划字段定义，未授权任何新实验**。来源：`NEXT_PHASE_EXECUTION_TREE.md` §2、`T3_APPROVAL_PACKET.md` §6–§9、Gate A 实测经验。
> 适用：Gate A（已用）、正式 T3、T4、T6。所有字段必须从原始 JSON/JSONL 可完全重算摘要；原始数据只追加不覆盖，每次唯一 `run_id`。

## 1. 顶层标识

| 字段 | 类型 | 来源/说明 |
|---|---|---|
| `schema_version` | str | 结果 schema 版本 |
| `run_id` | str | 每次采集唯一，文件名含之，禁止覆盖 |
| `created_utc` | str ISO8601 | UTC 时间 |
| `baseline_commit` | str | `git rev-parse HEAD` |
| `git_dirty` | bool/int | 工作树状态 |
| `environment_fingerprint` | object | OS、python、torch、CUDA、GPU、驱动 |
| `checkpoint_sha256` | str | E4 checkpoint SHA256 |
| `tokenizer_revision` | str | pinned `d02ad6cb…` |
| `token_hash` | str | prompt/token 序列哈希 |

## 2. 运行配置

`mode`（fused/two_pass/reference）、`context_length`、`decode_steps`、`batch`、`weight_dtype`（BF16）、`state_dtype`（FP32）、`fp_fusion`（必须 `"0"`）、`seed`、`prompt_hash`、`mode_order`（整体顺序，由 orchestrator manifest 写入，非单次 `[mode]`）、`reset_prefill_confirmed`、`kernel_config`（fused bv16/w8、two_pass 8/4）、`pid`、`exit_code`（**必须直接捕获**，不得写 NOT_CAPTURED）、`trace_backend`、`instrumentation_status`、`abort_reason`。

## 3. 计量（禁止跨层相加）

| 层 | 字段 |
|---|---|
| CPU op-level | `self_cpu_time_total` |
| CUDA op-level | `aten::*` self CUDA |
| CUDA kernel-level | kernel name / self CUDA |
| 区间级 | `cpu_wall_us`、`cuda_event_us`、`stage_table` |
| launch | `launch_count` |
| overhead | `instrumentation_overhead_us`（未测则 `null` + `overhead_note`） |

派生量：`host_dispatch_launch_gap = max(0, cpu_wall_us − cuda_event_us)`，负值写 `host_gap_clamped=true`。

## 4. correctness（与计时隔离）

`final_logits`（末位置完整词表向量）、`logits_finite`、每层 `S` 的 `{shape, dtype, finite, absmax, sha256}`、每层 `conv_hist` 同结构、`state_count`（24）、`all_finite`、`rel_logits = max_abs(fused−two_pass)/max_abs(two_pass)`、`rel_threshold`（0.05）、`correctness_pass`。snapshot 必须来自独立 correctness run 且在计时区间外。

## 5. 显存与资源

`peak_memory_mb_load`（reset 前）、`peak_memory_mb_profile`（reset 后）、`peak_memory_note`、`gpu_temperature`、`gpu_power`、`gpu_util`；阈值显存 >3600 MiB 中止；RM 日志 `START <mode> L<L> run=<k> pid=<pid> <iso8601>` / `END ... exit=<n> ...`（UTF-8）。

## 6. 阶段表

7 标签固定：`qkv_projection`、`short_convolution`、`gate_projection`、`recurrent_kernel`、`output_norm_projection`、`residual_mlp_rmsnorm`、`host_dispatch_launch_gap`。无法拆分写 `status="unavailable"`，保留 aggregate/unknown，不插补、不猜测。

## 7. Gate A 缺口转为硬要求

- `exit_code` 必须直捕；Gate A 的 `NOT_CAPTURED` 仅作历史缺口记录，不得沿用。
- START/END 实时时间戳必须写入日志，不得事后由产物 mtime 推导充当观测值。
- Chrome 导出失败时只有在 `structured events JSON` 实际写出后才可标 `trace_backend="torch_structured"`，否则 `unavailable`。

## 8. opt3_* 字段登记（2026-12-01 追加）

OPT-3 产物 `opt3_<run_id>.json`：`schema_version=opt3_launch_gap_v1`、`baseline_commit`、`checkpoint_sha256_prefix`、`mode/length/run_id/smoke`、`seed=20261126`、`fp_fusion`（loader 硬断言 "0"）、`token_hash`、`k_list`、`blocks`（每块 k/regime/step_walls_us 或 block_wall_us+a_step_us/end_state_sha256 仅记录）、`a_step_us_mean_by_k`、`s_step_us_mean_by_k`、`as_ratio_descriptive_k16`（仅描述）、**`a_step_k16_us`（裁定档）**、`g_ub_us`+`g_ub_source`（E14 CUPTI 上界）、**`d_ratio_k16`（联合判别量）**、`verdict_joint`（三分支端点 1.5/0.8 预注册）、`k_spread_pct`/`k_saturation_stable_lt5pct`（描述性）、`final_logits_finite`、`state_count`、`final_state_sha256`（跨 run determinism_check 用）、`correctness_rel_logits="N/A+理由"`。聚合按 `smoke:true` 过滤；n=1/config 非独立无 CI。

## 9. opt4_* 字段登记（2026-12-01 追加）

`opt4_<run_id>.json`：`schema_version=opt4_gemv_microbench_v1`、`baseline_commit`、`fp_fusion="0"`（硬断言）、`smoke`、`n_reps`、`warmup_reps=20`、`weight_source`（真实 checkpoint F32→BF16 路径声明）、`isolated_not_in_situ=true`、`families[]`（family/in/out_features/bias/calls_per_step/bytes_per_call/wall_us_per_call 裁定/event_us_per_call 描述/gb_s_wall/util_vs_spec/per_family_verdict）、`aggregate_gb_s`、**`aggregate_util_vs_spec`（唯一裁定输入）**、**`aggregate_verdict`（三分支 0.60/0.30）**、`per_step_weight_stream_us`、`sanity_anchor_per_step_le_g_ub`（四 config pass/FAIL）、`spec_note`（192 vendor 未实测）、`memcpy_d2d_reference`（D2D copy 载荷，H2D 禁）、`correctness_rel_logits="N/A"`。聚合过滤 `smoke:true`；n=2 无 CI。
