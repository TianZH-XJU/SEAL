# Phase 1 重新审批包（T1 / GitHub Issue #1）

> 状态：**PLANNING ONLY**。本文档只定义实验协议、证据合同与可执行门槛。
> **未实施 `--mode`、未修改 `profile_model_decode.py`、未改 bridge/kernel、未运行 Smoke/GPU/benchmark。**
> 基线：`b4271a9f2ca06143adab973292ed165359d99f17`（local/remote 一致、dirty=0、ahead/behind 0 0）。
> 日期：2026-11-27（UTC+08:00）。

## 0. 唯一研究问题

**是什么机制使单算子 fused recurrent decode 的 1.809× 收益，在真实 E4 Triadic GDN 模型 decode 中只表现为约 1.03× TPOT 差异？**

- 不预设瓶颈来源（recurrent / MLP / projection / conv / norm / host dispatch 全部待测）。
- 不追求本阶段翻转 NO-GO，不新增 kernel 优化假设，不做 CUDA Graph。
- Phase 1 只产出**可解释的阶段级时间线与同条件 correctness 对照**；是否进入 Phase 2 由 PS 依据本阶段证据另行决定。

## 1. 已知基线（来自 E7，禁止改写）

| 项 | 值 |
|---|---|
| checkpoint | Qwen/OliverSieberling triadic-gdn-e4-400m-64k，SHA `295ECD66…BDC1CB9BDF9D5` |
| config | E4 / 24 层 / n_embd 1024 / 8 head / block_size 65536 |
| dtype | BF16 权重、FP32 recurrent state、`TRITON_DEFAULT_FP_FUSION=0`、batch=1 |
| E7 TPOT p50 | L128 fused 153.691、two_pass 158.710、reference 196.112 ms/token |
| E7 TPOT p50 | L512 fused 154.265、two_pass 158.335、reference 194.025 ms/token |
| speedup | 1.032653× / 1.026383×（two_pass/fused）；p90 方向不一致；n=5 非独立 |
| 系统门槛 | 1.2× **FAIL / NO-GO** |

## 2. 公平对照合同（Phase 1 必须满足）

- 同一 E4 checkpoint、同一 tokenizer（pinned `d02ad6cb…`）、同一 prompt/token 序列、BF16、FP32 state、fp_fusion=0、batch=1。
- 每个 profile 单元都执行 `reset_states()` → 相同 prefill → 相同 decode token 序列。
- 只比较 **fused(bv16/w8)** 与 **two_pass(8/4)**；FLA reference **只作 correctness oracle，不进入性能对照**。
- profile run（带 instrumentation）与非 instrumentation timing 明确分开，产物写不同文件、不同标签。
- 模式顺序按第 8 节**固定交错**：`L128: fused,two_pass`、`L512: two_pass,fused`；该顺序写入 JSON 的 `mode_order` 字段。不使用 seed 随机化顺序（避免与预注册矩阵冲突）。

## 3. Profile 范围与阶段标签

每个 Transformer block 需打上以下可识别区间（命名固定，写入 JSON）：

`qkv_projection` / `short_conv` / `gate_projection` / `recurrent_kernel` / `output_norm_projection` / `residual_mlp_rmsnorm` / `host_dispatch_launch_gap`

- `host_dispatch_launch_gap`：派生量，公式 `max(0, cpu_wall_us - cuda_event_us)`；负值按 0 处理并在 JSON 标 `host_gap_clamped=true`。`stage_status="derived"`，不伪造为一个 kernel。
- 若某阶段无法可靠拆分，写 `stage_status="unavailable"` 并保留 aggregate/unknown，**不得猜测数值**。

## 4. 计量层级（禁止相加）

| 层级 | 指标 | 说明 |
|---|---|---|
| CPU op-level | PyTorch profiler op table | `self_cpu_time_total`、call count |
| CUDA op-level | `aten::*` self CUDA | 与 kernel-level 事件可能重叠 |
| CUDA kernel-level | kernel name / self CUDA time | GEMV/GEMM/自定义 kernel 分开 |
| 区间级 | CPU wall-clock + CUDA Event | 阶段区间独立计时 |
| launch | kernel launch 次数 | 与区间分开记录 |

**op-level 与 kernel-level 百分比不得相加**；不以单次聚合表直接认定瓶颈。

## 5. Trace 输出与回退

1. 首选：`torch.profiler.export_chrome_trace()` → `results/end_to_end/profile_<mode>_L<L>.trace.json`。
2. 若 Windows 环境不支持：structured event JSON（profiler `key_averages` + events 导出）+ Markdown 表，标记 `trace_backend="torch_structured"`。
3. 若 trace exporter 失败：保留带阶段标签的聚合时间 JSON，缺失项标 `unavailable`，**不阻塞整轮研究**。
4. Nsight Systems 若不可用：标 `nsight="unavailable"`，不作为 blocker；不声称已完成 Nsight 分析。

## 6. Correctness sidecar（与计时隔离）

- 独立 correctness run（不写入 profile 计时区间）：保存最后位置 logits、每层最终 `S`、每层 `conv_hist`。
- fused 与 two_pass 分别保存；**比较对象固定为 fused 对 two_pass**：`rel_logits = max_abs(logits_fused - logits_two_pass) / max(abs(logits_two_pass))`，`conv_hist_max_abs` 为两种模式最后一层的逐元素最大绝对差；`S_max_abs` 同理按层聚合。
- `state_count=24`；`finite=true` 需对 logits/S/conv_hist 同时成立。snapshot 获取过程不得落入计时区间。
- 中止条件：非有限值、state 数 != 24、logits 相对误差 > 5%（沿用 E7 阈值）。

## 7. Smoke 最小规模（Phase 1 code+Smoke 获批后才可执行）

- prompt `L=128`，decode `S=4`，batch=1，mode=fused 与 two_pass 各一次。
- 只验证：工具连通、`--mode` 生效、trace/JSON 生成、state/conv snapshot 与输出有限性。
- **Smoke 不产生性能结论**，不计算 speedup，不做 bootstrap。
- Smoke 命令草案（获批后）：
  ```
  cd D:\experiment-tzh
  $env:TRITON_DEFAULT_FP_FUSION='0'
  python triadic-gdn-inference\scripts\profile_model_decode.py --mode fused --length 128 --steps 4 --smoke
  python triadic-gdn-inference\scripts\profile_model_decode.py --mode two_pass --length 128 --steps 4 --smoke
  ```

## 8. Phase 1 最小矩阵（获批 + Smoke 通过后）

| 维度 | 值 |
|---|---|
| 长度 | L128、L512 |
| 模式 | fused(bv16/w8)、two_pass(8/4) |
| decode steps | 统一 S=16（profile 与 correctness 分开跑） |
| 交错顺序 | L128: fused→two_pass；L512: two_pass→fused |
| batch | 1 |
| 输出 | trace/structured JSON、阶段区间表、correctness sidecar |

## 9. 失败回退与中止条件

- Chrome trace 不可用 → Torch Profiler structured JSON → 带标签聚合 JSON（逐级降级，标 `unavailable`）。
- 逐层 hook 不可用 → 显式 `stage range` + CPU/CUDA Event；仍不可用则保留 aggregate/unknown。
- Nsight 不可用 → 标 unavailable，不阻塞。
- 4GB OOM → 缩小 Smoke（`L=64`, `S=2`），不改模型 dtype/state 语义；仍 OOM 则 STOP。
- 中止：非零退出、Traceback、非有限 logits/state、state 数≠24、correctness >5%、trace 与 fallback 均丢失、OOM/timeout、冻结 hash 变化。

## 10. 预计代码改动清单（本包不实施）

| 文件 | 预期改动 |
|---|---|
| `scripts/profile_model_decode.py` | 新增 `--mode fused|two_pass`；`set_mode(args.mode)`；每模式独立 `reset_states()`+prefill；trace 导出与回退；阶段区间记录 |
| `src/models/triadic_gdn_decode.py` | 仅新增只读 `get_state_snapshot()` 访问器（如必需）；不改数学、不改 state 语义 |
| 新脚本 `scripts/analyze_profile.py` | 读 structured JSON，输出阶段级表、CPU/CUDA 分层、correctness 差异 |
| 测试 | `tests/test_profile_tool.py`（mode 选择、snapshot 只读、fallback flag、无 GPU 的纯逻辑单测） |

## 11. 输出路径与 JSON schema（预定）

- `results/end_to_end/profile_<mode>_L<L>.trace.json`（或 structured）
- `results/end_to_end/profile_<mode>_L<L>_stages.json`
- `results/end_to_end/profile_correctness_<mode>_L<L>.json`
- `results/end_to_end/profile_summary.json`

最小 schema 字段：`baseline_commit`、`mode`、`length`、`steps`、`batch`、`fp_fusion`、`instrumented=true`、`mode_order`、`trace_backend`、`stage_table[{stage,cpu_wall_us,cuda_event_us,kernel_launch_count,status}]`，其中 `status` 枚举 `{ok, derived, unavailable}`；`correctness[{finite,state_count,max_abs_logits,rel_logits,s_max_abs,conv_hist_max_abs}]`；`peak_memory_mb`、`abort_reason`。

**DA 合同**：Phase 1 只输出描述性阶段表与 correctness 差异。E7 的 n=5 连续样本与 `int(frac*n)-1` 自定义 p90/p95 **不得当作稳健尾延迟或跨方法横比**；配对 bootstrap CI / 显著性检验 / 置信区间只在 Phase 2 独立配对实验中进行。

## 12. RM 阈值（本包仅计划；届时启用）

- 运行输入：编排 PID + 每模式子 PID；统一日志路径 `results/end_to_end/profile_rm.log`，行格式 `START <mode> L<L> <iso8601>` / `END <mode> L<L> exit=<n> <iso8601>`；每模式产物 JSON 必须有 `finite`、`state_count`、`peak_memory_mb`。
- profile 单元定义：一次 `--mode <m> --length <L>` 的完整运行；总窗口=当日 Phase 1 所有 profile 单元之和。
- 告警/中止阈值：单元墙钟 > 10 min、总 > 30 min、非零退出、CUDA OOM、Traceback、`finite=false`、`state_count!=24`、correctness 相对误差 > 5%、trace 与 fallback 全部丢失、冻结 hash 变化、`peak_memory_mb>3600` → 立即报告并中止；缺失项标 `unavailable` 而非猜测。
- 短 Smoke 若确无长跑可标 N/A 并写明理由；T3 正式 4+4 矩阵必须启用 RM。

## 13. CA / EA / DA / RM / PS 审批清单

| 角色 | 审什么 | 通过证据 | 拒绝后返修 |
|---|---|---|---|
| CA | 实际 diff、mode 分支、state snapshot 只读、trace fallback、无 kernel/math 改动 | CA 报告 PASS + smoke 后复审 | 修代码并重跑 Smoke |
| EA | Smoke 命令、样本规模、单位/计时隔离、RM 阈值、无性能结论 | SIGN_OFF | 改协议后重审 |
| DA | 阶段表、correctness sidecar、op/kernel 分层、unavailable 标记 | PASS | 修分析脚本/标记后复审 |
| RM | 进程/日志/OOM/timeout（短 Smoke 可 N/A） | PASS 或 N/A+理由 | 中止并保存现场 |
| PS | 是否授权 code+Smoke；是否进入 T3；冻结边界 | 明确 YES/NO 签字 | NO 则 issue 关闭为 PLAN_READY_NOT_AUTHORIZED |

## 14. 明确禁止

本包不实施 `--mode`、不改 `profile_model_decode.py`、不改 bridge/kernel、不运行 Smoke/profile/benchmark/TPOT/质量评测；不解禁 E2/E8；不启动 vLLM/SGLang/nano-vLLM；不做 CUDA Graph。Stage7=`BLOCKED_BY_ENV`、Stage8=`CLOSED_NO_GO`、系统 FAIL/NO-GO 均不变。`37 passed` 是历史归档记录，远端无 CI status 可独立验证。

## 15. PS 决定栏（由 Plan Supervisor 填写）

- 决定：`PENDING_PS_REVIEW`
- 若 YES：授权范围仅限 Phase 1 code+Smoke（T2），不含 T3/T4/T5。
- 若 NO：Issue #1 关闭为 `PLAN_READY_NOT_AUTHORIZED`，不得反复空转。
