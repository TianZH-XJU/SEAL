# T3 执行审批包（GitHub Issue #3：fused/two-pass 同协议模型瓶颈诊断）

> 状态：**PLANNING ONLY / NOT AUTHORIZED**。本包只定义范围、协议、门控与审计表。
> 未修改 profile 工具/bridge/kernel，未运行 GPU profile，不产生性能结论。
> 基线：`71335e5f9e898459385cfe8beb050bc4b2e8c50b`（local/remote 一致、dirty=0、ahead/behind 0 0）。
> 日期：2026-11-27（UTC+08:00）。

## 0. 唯一研究问题与结论边界

**E4 模型 decode 中，fused 与 two-pass 的阶段时间分布是否存在可解释差异？**

- 不预设 recurrent / MLP / projection / conv / norm / host dispatch 为瓶颈。
- T3 只做**瓶颈诊断**；不得从 profile 数据宣称 speedup、TPOT 改善或系统门槛翻转。
- 输出只能是：`DIAGNOSTIC_COMPLETE_WITH_MECHANISM`、`DIAGNOSTIC_NO_SINGLE_DOMINANT_STAGE` 或 `DIAGNOSTIC_INCONCLUSIVE`。
- 系统结论保持 FAIL / NO-GO；Stage7=`BLOCKED_BY_ENV`；Stage8=`CLOSED_NO_GO`；E2/E8 冻结。
- **recurrent 模型占比保持 UNCONFIRMED**：旧版 2.3%/4.0% 已撤销，24 层外推 0.88%/1.54% 仅为待确认估算。只有 T3 同协议实测（同 checkpoint/token/dtype/steps、fused 与 two_pass 成对、7 个 stage 区间可识别）才允许更新该占比；若阶段为 `unavailable`/`aggregate`/`unknown`，维持 UNCONFIRMED，不得宣称瓶颈。

## 1. T2 暴露的第一道准入检查（Gate A）

- T2 Smoke 已证明 Chrome trace 导出可用（`trace_backend=chrome`），但 `stage_status=unavailable`，**没有证据证明阶段级标记可用**。
- **Gate A（获批后第一步，但仍需单独 Smoke 授权）**：有规模上限的阶段标记可用性检查，建议 `L=64, S=2`，fused/two_pass 各一次。
- 通过条件：trace 或 structured JSON 中能识别第 3 节所有目标阶段的区间/事件名，correctness sidecar 生成，`finite=true`、`state_count=24`。
- 未通过：结束为 `DIAGNOSTIC_INCONCLUSIVE`，精确记录缺失阶段；或另开需单独审批的最小 instrumentation 任务。**不得因为 trace 文件存在就宣称阶段诊断成功。**

## 2. 固定对照合同

| 项 | 固定值 |
|---|---|
| checkpoint | E4，SHA `295ECD66…BDC1CB9BDF9D5` |
| tokenizer | pinned Llama-2 tokenizer revision `d02ad6cb9dd2c2296a6332199fa2fdca5938fef0`，与 E8/E9 一致 |
| dtype | BF16 权重、FP32 recurrent state |
| batch | 1 |
| env | `TRITON_DEFAULT_FP_FUSION=0` |
| prompt/token | 同一 pinned token 序列、同一 prefill 协议 |
| mode | fused(bv16/w8) vs two_pass(8/4) |
| 长度 | L128、L512 |
| decode steps | 建议 S=8（profile 区段），warmup 区段与 profile 区段分离 |
| 重置 | 每次采集前 `reset_states()` + 重新 prefill；不复用 state 轨迹 |
| 采集次数 | 每 mode/L 建议 3 次短采集，仅观察 trace 稳定性，**不是独立 TPOT 样本、不做 bootstrap** |
| 顺序 | L128 fused→two_pass；L512 two_pass→fused，写入 `mode_order` |

## 3. 观察阶段（固定标签）

`qkv_projection` / `short_convolution` / `gate_projection` / `recurrent_kernel` / `output_norm_projection` / `residual_mlp_rmsnorm` / `host_dispatch_launch_gap`

固定使用上述 7 个标签（`short_convolution` 不再写作 `short_conv`）；trace 与 events JSON 中的阶段名必须与此一致。

- 无法稳定拆分的阶段写 `status="unavailable"`，保留 aggregate/unknown，不硬拆、不猜测。
- `host_dispatch_launch_gap` 为派生量：`max(0, cpu_wall_us - cuda_event_us)`，负值时 `host_gap_clamped=true`。

## 4. 计量层级（禁止相加）

| 层级 | 字段 | 说明 |
|---|---|---|
| CPU op-level | `self_cpu_time_total` | PyTorch 高层算子 |
| CUDA op-level | `aten::*` self CUDA | 与 kernel-level 可能重叠 |
| CUDA kernel-level | kernel name / self CUDA | GEMV/GEMM/自定义 kernel 分列 |
| 区间级 | CPU wall + CUDA Event | 第 3 节阶段区间 |
| launch | kernel launch count | 单独记录 |

**不同层级百分比不得相加**；op-level 与 kernel-level 分开成表；CUDA kernel self time 不等于端到端 wall-clock。instrumentation overhead 必须单列。

## 5. Trace 与回退

1. 首选 Chrome trace：`phase1_profile_<mode>.trace.json`。
2. 不可用 → Torch Profiler structured event JSON + 表格，标 `trace_backend="torch_structured"`。
3. 再不可用 → 显式 stage ranges + CPU/CUDA Event，标 `profiling_fidelity="degraded"`。
4. Nsight Systems 不可用 → 标 `nsight="unavailable"`，不阻塞，不伪造 GPU timeline。

## 6. Correctness sidecar（与计时隔离）

- 独立 correctness run：保存最后位置 logits、每层最终 `S`、每层 `conv_hist`。
- snapshot 获取/序列化不得落入计时或 profile 区间。
- 比较对象仅 fused vs two_pass（FLA reference 只作 E7 既有 correctness oracle，不加入 T3 profile 三方性能对照）：`finite` 对 logits/S/conv_hist 同时成立，`state_count=24`，`rel_logits = max_abs(logits_fused − logits_two_pass) / max_abs(logits_two_pass)`，超 5% 即中止；logits 取最后位置完整词表向量。
- Gate A 的 correctness sidecar 规模限制为 `L=64, S=2`，不与正式 T3（L128/L512、S=8）样本混用。
- 输出：`phase1_correctness_state_snapshot.json`。

## 7. 输出路径

- `results/end_to_end/phase1_profile_fused.trace.json` / `..._two_pass.trace.json`（或 fallback）
- `results/end_to_end/phase1_profile_events.json`
- `results/end_to_end/phase1_profile_summary.md`
- `results/end_to_end/phase1_correctness_state_snapshot.json`
- `results/end_to_end/phase1_profile_metadata.json`（含 baseline commit、config、mode_order、fp_fusion、trace_backend、fidelity、`instrumentation_overhead_us`、`independent=false`）

输出统一使用 `phase1_*` 前缀，与 Issue #3 交付命名一致；Gate A 与正式 T3 文件用 `gateA_` / `formal_` 子前缀区分，不混用。

## 8. 中止 / 回退条件

- Gate A 未过 → `DIAGNOSTIC_INCONCLUSIVE`。
- 非零退出、Traceback、CUDA OOM、非有限 logits/state、`state_count!=24`、`rel_logits>5%` → 中止并保存现场。
- trace 与 fallback 均丢失 → 中止。
- 冻结文件 hash 变化 → 中止。
- 4GB 显存压力 → 缩小采集规模，不改模型 dtype/state 语义；仍失败则中止。
- 阶段归因矛盾或不可重复 → `DIAGNOSTIC_INCONCLUSIVE`，不强行归因。

## 9. RM 阈值（本包仅计划）

- 登记编排 PID + 每模式子 PID；统一 UTF-8 日志 `results/end_to_end/phase1_profile_rm.log`，格式 `START <mode> L<L> run=<k> pid=<pid> <iso8601 UTC+08:00>` / `END <mode> L<L> run=<k> exit=<n> <iso8601 UTC+08:00>`，用 `run` 区分最多 12 次采集。
- 总窗口定义：从当日 Gate A/正式 T3 第一次 START 到最后一次 END（UTC+08:00）；单次采集 > 10 min、总窗口 > 40 min → 中止。
- 告警：非零退出、CUDA OOM、非有限 logits/state、`state_count!=24`、`rel_logits>5%`、trace 与 fallback 均丢失、冻结 hash 变化、显存 > 3600 MiB → 立即报告并中止；前四项若在 RM 无法直接判读，则由 EA/DA 在 sidecar/JSON 中判读并立即移交 RM 中止。
- Kineto `USDT profiler_start/stop` 引起的 PowerShell `NativeCommandError` 仅为信息项，不算失败；T3 日志须显式写 `exit=` 与 `pid=`（不再依赖推定 PID）。
- Gate A Smoke 若确无长跑可 RM=N/A 并写明理由；T3 正式采集必须启用 RM。

## 10. 代码改动清单（本包不实施）

| 文件 | 预期改动 |
|---|---|
| `scripts/profile_model_decode.py` | 阶段区间标记为可识别事件；`--profile` 与 `--stage-check` 分离；完整 metadata/fidelity/overhead 输出 |
| `src/models/triadic_gdn_decode.py` | 仅在必要时暴露只读阶段计时钩子；不改 state 语义、不改 kernel 数学 |
| `scripts/analyze_profile.py` | 读取 events，输出 CPU op / CUDA kernel 两层表与 stage 表；`unavailable` 保留 |
| `tests/test_profile_tool.py` | 阶段标签枚举、fallback flag、schema 字段单测 |

任何实际 diff 须先经 CA 审计 PASS；若完全不改代码，CA 须记录 N/A 理由。

## 11. 五角色审批清单

| 角色 | 审什么 | 通过证据 | 拒绝后返修 |
|---|---|---|---|
| PS | 范围、Gate A、计量口径、冻结边界 | 明确 YES/NO | NO → 保持 NOT AUTHORIZED |
| CA | 实际 diff（或 N/A 理由）、Smoke 后复审 | PASS | 修代码并重跑 Gate A Smoke |
| EA | Gate A Smoke、矩阵、trace/ correctness、资源风险 | SIGN_OFF | 改协议后重审 |
| DA | 两层统计表、stage 表、inconclusive 标记、无 speedup | PASS | 修分析/标记后复审 |
| RM | PID/日志/OOM/timeout（正式采集必须启用） | PASS 或 N/A+理由 | 中止并保存现场 |

## 12. PS 决定栏

- 决定：`PENDING_PS_REVIEW`
- 若 YES：仅授权 Gate A Smoke（L64/S2）；正式 T3 采集须在 Gate A 通过后由 CA/EA/PS 再次签署并启用 RM。
- 若 NO：Issue #3 保持 OPEN、`NOT_AUTHORIZED`，不反复空转。

## 13. 明确禁止

本包不实施 instrumentation、不运行 Gate A/正式 profile、不改 bridge/kernel、不做 benchmark/TPOT/质量评测、不做 bootstrap CI、不解禁 E2/E8、不启动框架或 CUDA Graph。`37 passed` 为历史归档记录，远端无 CI status 可独立验证。算子 1.809× 与模型 1.03× 仍并列；系统 FAIL / NO-GO 不变。
