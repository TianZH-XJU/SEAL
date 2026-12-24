# 实验审计 — T2 Smoke 完成签署（Phase 1 T2）

- 角色：Experiment Auditor（角色 B）；只读；本文件为唯一写入，不改源码/数据/台账。
- 依据：`PHASE1_APPROVAL_PACKET.md` §7（Smoke 命令/禁止性能结论）、§13（EA 审 Smoke 命令/样本规模/单位与计时隔离/RM 阈值）、PS §41.3（Smoke 后 EA SIGN_OFF + PS 再签字才允许讨论 T3）、CA #22 PASS（基线 `7fcba5c6…`）。
- 性质：T2 Smoke 已完成（GPU 连通性/工具烟测），不是全量实验；本签字仅确认 Smoke 完成，不授权任何后续阶段。

## 1. 证据核对

| 证据 | 判定 |
|---|---|
| 逻辑烟测 | PASS——`results/t2_logic_smoke_r2.log`：`4 passed in 1.84s`（mode 选择、smoke、fallback、analyzer 四项，覆盖 CA #22 新增 `validate_mode` 用例）。 |
| `--mode fused` Smoke | PASS——`results/t2_smoke_fused.log`：`exit=0`、`finite=true`、`state_count=24`、`trace_backend=chrome`、`smoke=true`、`length=128`、`steps=4`、`stage_status="unavailable (stage ranges belong to T3, not authorized here)"`。 |
| `--mode two_pass` Smoke | PASS——`results/t2_smoke_two_pass.log`：同上全部字段通过；日志中 Kineto `profiler_start/stop` 经 PowerShell 标 `NativeCommandError` 属 stderr 包装噪声，非 Traceback/失败。 |
| analyzer | PASS——`results/t2_smoke_analyze.log`：`n=2`，两行 `fp_fusion="0"`、`instrumented=true`、`trace_backend=chrome`、`finite=true`、`state_count=24`、`stage_status=unavailable`、`note="T2 smoke only: no speedup, bootstrap or bottleneck claim"`；**无 speedup/bootstrap/bottleneck 字段**。 |
| 范围边界 | PASS——profile run 与非 instrument timing 未混写；`stage_table` 空、阶段计时明确留给 T3；无 kernel/math/state 语义改动（CA #22 实核 kernel hash 未变）；无 benchmark/TPOT/质量全量产物。 |

## 2. 实验风险评估

- **无全量实验风险**：L=128/S=4、batch=1、两模式各一次，仅验证工具连通、`--mode` 生效、trace/JSON、snapshot 与输出有限性；无 speedup、无 bootstrap、无瓶颈判定。
- **无越界**：未进入 T3 阶段计时（`stage_status=unavailable` 且注明属 T3），未改 bridge/kernel/模型，未解禁 E2/E8，未启框架/CUDA Graph；NO-GO、系统 FAIL、算子 1.809× 与模型 1.03× 并列等永久边界未动。
- **残留风险（须在后续阶段控制）**：analyzer 的 `top_event=aten::mm` 只是描述性事件名，**不得被解读为瓶颈结论**；`n=2` 非独立样本，不得用于任何统计推断；correctness sidecar（logits/S/conv_hist 三方对照）与阶段标签属 T3，尚未实施；`stage_status=unavailable` 必须保留，不得在 T2 产物上补写阶段数值。

## 3. RM 适用性

**RM=N/A（T2 Smoke 适用）**：每次 Smoke 约 1–2 秒、无长跑/超时/OOM/显存峰值风险；按 CA #22 与 PS §41.3，短 Smoke 可 N/A，但须写明理由并登记命令/日志（本审计确认 `results/t2_smoke_fused.log`/`t2_smoke_two_pass.log`/`t2_logic_smoke_r2.log` 即为日志，命令见审批包 §7）。T3 起必须重新审批并启用 RM（每 profile>10 min、总>30 min、非零退出/OOM/非有限/state≠24 即中止）。

## 4. 决定

**SIGN_OFF — T2 Smoke 完成。** 证据满足审批包 §7 与 CA #22 条件，RM=N/A 成立；本报告不授权 T3 最小矩阵、T4/T5、任何 benchmark/TPOT/质量全量、bootstrap/CI、kernel/数学/state 改动或框架/E2E8/CUDA Graph。**明确不授权 T3/T4/T5**；T3 须经 PS 重新审批、CA diff 复审、EA 再签与 RM 启用后方可讨论。Issue #1 的后续状态由 PS 依 §41.5 决定；永久边界持续不变。
