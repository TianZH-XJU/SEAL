# 运行监视报告 —— T2 GPU Smoke（RM: N/A）

- **角色**：运行监视智能体（RM），全程只读；本报告为唯一新建文件，未改源码/数据/日志/其他报告。
- **对象**：Phase 1 T2 Smoke，`fused` 与 `two_pass` 各一次，L=128、S=4、batch=1、`TRITON_DEFAULT_FP_FUSION=0`（stage JSON `fp_fusion="0"`）。
- **基线/提交**：HEAD `7fcba5c65f7aee09ae7068782db3cbf926443f8f`，与两份 stage JSON 的 `baseline_commit` 一致。
- **判定**：**RM = N/A** —— 按 Phase 1 审批包 §12「短 Smoke 若确无长跑可标 N/A 并写明理由」。本轮为短 Smoke（合计约 29 s，远低于单 profile 10 min / 总 30 min 阈值），无长跑实体，故告警流程不适用；不是漏监。但按要求登记 PID/日志、显存与进程检查，结果均正常。

## 1. 运行登记（事后取证）

| 模式 | 日志 | 日志创建→末写 | 墙钟 | 进程标识（Kineto USDT 行 `PID:TID`） | 产物 |
|---|---|---|---:|---|---|
| fused | `results/t2_smoke_fused.log`（1,870 B，UTF-16LE） | 03:46:12 → 03:46:28 | **16 s** | `18120:20428`（推定 python PID:TID） | `profile_fused_L128.trace.json`、`profile_fused_L128_stages.json`、`profile_fused_L128.txt` |
| two_pass | `results/t2_smoke_two_pass.log`（1,876 B，UTF-16LE） | 03:47:11 → 03:47:24 | **13 s** | `16016:29476`（推定 python PID:TID） | `profile_two_pass_L128.trace.json`、`profile_two_pass_L128_stages.json`、`profile_two_pass_L128.txt` |

合计 03:46:12 → 03:47:26（含 `t2_smoke_analyze.log` / `profile_t2_summary.json`）约 **74 s**，其中 GPU 运行约 29 s，**<3 min**。

两份日志内 JSON 与 `profile_t2_summary.json`（n=2）一致：`mode` 正确、`length=128`、`steps=4`、`smoke=true`、`finite=true`、`state_count=24`、`trace_backend="chrome"`、`stage_status="unavailable (stage ranges belong to T3, not authorized here)"`；两份 stage JSON 的 `abort_reason=null`、`trace.active="chrome"`、`trace.error=null`、`instrumented=true`、`snapshot_tensors=24`。用户给定两次均 `exit=0`，产物完整且无 abort，与该结论一致。

## 2. 请求核对项

| 核对项 | 结论 | 取证 |
|---|---|---|
| 无残留进程 | **PASS** | `python / pytest / benchmark / nvidia-smi` 进程 0 命中；GPU **9 MiB / 4096 MiB、util 0%**、44 °C、6.53 W |
| 无 OOM / Traceback | **PASS** | 两份日志三路解码（UTF-16LE 含 BOM + 偏移 0/1 + UTF-8）扫描：`TRACEBACK=0`、`CUDA OUT OF MEMORY=0`、`OUTOFMEMORY=0`；唯一 `NativeCommandError` 各 1 命中系 PowerShell 对 Kineto USDT `profiler_start` stderr 的包装（见 §3） |
| 显存 | **PASS** | 两份 stage JSON `peak_memory_mb=1029.786`（≈1.0 GB，远低于 3600 MiB 警戒）；运行后 GPU 回落至 9 MiB |
| 原始与冻结文件未动 | **PASS** | 原始 `decode_check_L128_S16.json`（`C5C60D13…BDCB52` / 03-26 03:43:59）、`decode_check_L512_S16.json`（`2BE1CC7C…760A3D` / 03-26 03:45:30）、两份 `*_corrected.json`、`e7_recomputed_stats.json` 哈希与 mtime 全部保持；冻结 10 项（checkpoint / microbench 四项 / 三 manifest / golden / decode 脚本）逐项未变 |
| 日志增长 | **PASS** | `e7_formal.log` 仍 9,358 B / 11-26 03:45:32；本轮新增 Smoke 日志各约 1.9 KB，末次写入 03:47:26，之后无新结果文件 |

## 3. 信息项 / 协议缺口（非告警）

1. **Kineto USDT 为信息项**：每份日志开头的 `USDT:… SyncActivityProfilerHandler.cpp:39] profiler_start` / `:46] profiler_stop` 被 PowerShell 以 `NativeCommandError` 包装，属 Torch Kineto 的正常 profiler 启停提示，不是 Python 异常、不是 CUDA OOM、不是非零退出；判读时不得按异常上报。
2. **日志缺 `exit=` 与显式 PID 标记**：两份 Smoke 日志无 START/END/exit 行，PID 只能从 Kineto 行推定。退出码 0 由主会话给定并以产物完整性佐证；建议 T3 正式矩阵按审批包 §12 统一写入 `L/mode/PID/exit/时间戳`，避免事后推定。
3. **`stage_status=unavailable` 属预期**：阶段区间属 T3 授权范围，T2 未授权，不得据此推断瓶颈；`top_events` 仅为 profiler 原始事件表，不构成 speedup / bootstrap / 瓶颈结论。`profile_t2_summary.json` 已注明 `no speedup, bootstrap or bottleneck claim`。
4. 工作树含 T2 预期代码改动（`profile_model_decode.py`、`triadic_gdn_decode.py` modified，新增 `analyze_profile.py`、`test_profile_tool.py` 与 profile 产物 untracked），不涉及冻结项。

## 4. 结论

**RM = N/A（短 Smoke，无长跑）**；两项运行均 `finite=true`、`state_count=24`、chrome trace 可用，无残留进程、无 OOM/Traceback、显存峰值约 1.03 GB、原始与冻结文件未动。无告警触发，无需中止。T3 正式 4+4 矩阵必须按审批包 §12 启用完整 RM 监视，不得沿用 N/A。历史 E3–E9 长跑 RM 报告结论仍有效，本轮未改动。
