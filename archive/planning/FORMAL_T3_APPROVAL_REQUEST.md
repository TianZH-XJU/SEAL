# 正式 T3 审批申请（PLANNING ONLY / NOT AUTHORIZED）

> 状态：**仅申请，不得执行**。Gate A 已通过（工具链就绪），但正式 T3 需要新的 CA 实际 diff 审查 + EA 协议签署 + PS 明确 YES + RM 完整启用。
> 基线：HEAD `c8c645ead4ec98d94be1a0826250f62c5380b1d1`；Gate A 产物见 `SEAL_48H_LEDGER.md` §2.1。
> 日期：2026-11-27（UTC+08:00）。主计划：`NEXT_PHASE_EXECUTION_TREE.md` §4。

## 1. Gate A 结论与本申请边界

- Gate A：两模式 `stage_status=available`、`missing_stages=[]`、7 标签全识别（6×`ok` count=96 + `host_dispatch_launch_gap` 为真实派生）、`finite=true`、`state_count=24`、`rel_logits=0.0`、`correctness_pass=true`；R1/R2 四审计按序 CA→RM→EA→DA 通过。
- **Gate A 通过只说明阶段标记工具链可用**，不说明瓶颈在哪、不说明 fused 更快、不是正式 T3、不是 TPOT 样本。
- 已知记录缺口：orchestrator 误写路径导致子进程 exit code 未直接捕获；不得沿用 N/A，正式采集须完整 RM 并显式写 `pid=`/`exit=`。

## 2. 唯一研究问题

E4 模型 decode 中，fused 与 two-pass 的**阶段时间分布是否存在可解释差异**？输出只能是 `DIAGNOSTIC_COMPLETE_WITH_MECHANISM`、`DIAGNOSTIC_NO_SINGLE_DOMINANT_STAGE`、`DIAGNOSTIC_INCONCLUSIVE`。禁止 speedup / TPOT 改善 / 系统门槛翻转宣称。

## 3. 固定对照矩阵

| 项 | 固定值 |
|---|---|
| checkpoint / tokenizer | E4 SHA `295ECD66…BDC1CB9BDF9D5` / pinned `d02ad6cb…` |
| dtype / batch / env | BF16 权重、FP32 recurrent state / 1 / `TRITON_DEFAULT_FP_FUSION=0` |
| prompt / token / seed | 同一 pinned token 序列、同一 prefill 协议、seed=20261126、token_hash 可追溯 |
| mode | fused(bv16/w8) vs two_pass(8/4) |
| 长度 / steps | L128、L512 / S=8（profile 区段），warmup 与 profile 分离 |
| 采集 | 每 mode/L 3 次短采集，仅检查时间线可重复性；**非独立 TPOT 样本、无 bootstrap/CI/均值** |
| 顺序 | L128 fused→two_pass；L512 two_pass→fused，由 orchestrator manifest 记录整体 `mode_order` |
| 重置 | 每次 `reset_states()` + 重新 prefill，不复用 state 轨迹 |
| run_id | 每次唯一（如 `formal_L128_fused_r1`），文件不覆盖 |

## 4. 阶段与计量

- 7 标签：`qkv_projection`、`short_convolution`、`gate_projection`、`recurrent_kernel`、`output_norm_projection`、`residual_mlp_rmsnorm`、`host_dispatch_launch_gap`（派生 `max(0, cpu_wall_us−cuda_event_us)`，负值标 `host_gap_clamped`）。
- 五层分表：CPU op-level、CUDA op-level、CUDA kernel-level、区间级（CPU wall + CUDA Event）、launch count。**百分比禁止跨层相加**；kernel self time ≠ wall-clock；`instrumentation_overhead_us` 单列（未测则 `null` 并说明）。
- trace：Chrome 优先；失败则**实际写出** structured events JSON 才标 `torch_structured`，否则 `unavailable`；再退化为显式 stage ranges + CPU/CUDA Event 并标 `profiling_fidelity=degraded`；Nsight=`unavailable`，不伪造 GPU timeline。
- **来自 PyTorch 2.15 官方文档的只读指导（`PROFILING_GUIDANCE_NOTES.md`）**：① 必须保持 `ProfilerActivity.CPU`，否则 `record_function` 阶段标签不出现（Gate A 已据此通过）；② 若改用 `schedule` 多周期，`export_chrome_trace()` 仅导出最后一周期，须记录周期号或保持单周期 `profile()`；③ 不开启 `profile_memory`/`with_stack`，其额外 overhead 须单列而非混入阶段时间；④ 大 trace 解析超时会返回部分结果，analyzer 须标 `trace_truncated`，不得当完整数据；⑤ 以上均为设计提示，不改变本文件的 NOT AUTHORIZED 状态。

## 5. correctness sidecar（与计时隔离）

- 独立 correctness run（无 profiler、计时区间外）：末位置完整词表 logits、每层最终 S、每层 conv_hist。
- `finite` 对 logits/S/conv_hist 同时成立，`state_count=24`，`rel_logits=max_abs(fused−two_pass)/max_abs(two_pass)`，>5% 中止；FLA reference 仅作 E7 既有 oracle，不进 T3 三方性能对照。
- recurrent 模型占比保持 `UNCONFIRMED`；只有 7 阶段可识别、同协议、成对测量且口径可复核才可更新。

## 6. 完整 RM（N/A 禁止沿用）

- 编排 PID + 每采集子 PID；UTF-8 日志 `results/end_to_end/phase1_profile_rm.log`，`START <mode> L<L> run=<k> pid=<pid> <iso8601>` / `END ... exit=<n> ...`，显式写 `exit=` 与 `pid=`。
- 单次 >10 min、总窗口 >40 min、非零退出、OOM、非有限、state≠24、rel_logits>5%、trace 与 fallback 双丢、冻结 hash 变化、显存 >3600 MiB → 报告并中止。
- Kineto USDT 引起的 PowerShell `NativeCommandError` 为信息项；但脚本退出码必须直接捕获（修 Gate A 的 `NOT_CAPTURED` 缺陷）。
- 采集后核对 trace 是否 `trace_truncated`；若被截断，不得据此做阶段时间比较，须记为 `DIAGNOSTIC_INCONCLUSIVE` 并按协议重采。

## 7. 输出与审计

- `results/end_to_end/formal_*`（trace/events/meta/sidecar/summary/manifest/rm.log），与 `gateA_*` 分离。
- 每结果含 schema_version、run_id、UTC、commit、dirty、checkpoint/tokenizer hash、mode/context/steps、fp_fusion、mode_order、trace backend/fidelity、overhead、`independent=false`。
- 生命周期：PS 任务前检查 → CA 预审 → EA 预审 → 最小实现 → 纯逻辑测试 → CA diff PASS → EA SIGN_OFF → PS YES → RM 启用 → 执行 → DA 结果审计 → CA+PS 收口。

## 8. 明确禁止

本申请不授权执行 L128/L512 profile、T4/T5/T6、benchmark/TPOT/质量/bootstrap、kernel/state/模型数学改动、框架/E2E8/CUDA Graph 解禁；不改变系统 FAIL/NO-GO、Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 冻结、1.809× 与 1.03× 并列、LAMBADA/RULER 未评测、已读全文=0。
