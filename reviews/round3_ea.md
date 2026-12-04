# Round 3 — Experiment Results Auditor（EA）审计报告（3/4，CA → RM → EA → DA 串行，只读）

- 角色/顺序：SEAL 主循环 EA；在 CA PASS（`reviews/round3_ca.md`）与 RM PASS（`reviews/round3_rm.md`）之后、DA 之前完成。本报告为 EA 唯一允许写入。
- 对象/性质：`FORMAL_T3_APPROVAL_REQUEST.md`（标题 `PLANNING ONLY / NOT AUTHORIZED`），审的是**未来正式 T3 的实验设计**，不是执行授权。
- 只读声明：仅用 `git status`、`Get-ChildItem`、`Get-Content`/`read`、`grep`；**未改源码/数据/其他报告，未运行 GPU 或任何 benchmark**。
- 审计时刻：2026-11-27（UTC+08:00）；HEAD=`c8c645ead4ec98d94be1a0826250f62c5380b1d1`（与 CA/RM/台账/checkpoint 一致）。
- 原则：设计合格 ≠ 已授权；一切结论以文档明文 + 权威源（执行树 §2/§4/§6、T3 包、Gate A 实测）交叉推导，不采信间接承诺、不把规划当执行。

## 逐项审查（对应 7 项授权审计点）

### 1. 样本单位与独立性 — PASS
- §3 采集行明文：每 mode/L 3 次短采集「仅检查时间线可重复性；**非独立 TPOT 样本、无 bootstrap/CI/均值**」；§7 每结果含 `independent=false`。无 p95/均值当 TPOT 的口径。
- 与 T4 区分：§8 明令禁止 T4/T5/T6；§2 禁止 speedup/TPOT 宣称。执行树 §6 T4 为「每主配置 30 个独立 paired blocks + bootstrap 95% CI」，两者在**统计单位**上本质不同（诊断性 3 次重复 vs 独立 paired-block 推断）。区分成立。
- 非阻塞提示：§3 可加一行直白对照（「3 次仅为时间线观察，绝非 T4 的 30 paired blocks」），使边界零歧义；当前语义已覆盖。

### 2. 同协议与配对 — PASS
- §3 固定矩阵逐项齐备且与权威源一致：E4 checkpoint SHA `295ECD66…BDC1CB9BDF9D5` / pinned tokenizer `d02ad6cb…`；BF16 权重 + FP32 recurrent state；batch=1；`TRITON_DEFAULT_FP_FUSION=0`；同一 pinned token 序列/同一 prefill、seed=20261126、token_hash 可追溯；mode fused(bv16/w8) vs two_pass(8/4)；L128/L512、S=8、warmup 与 profile 分离。
- 交错：§3「L128 fused→two_pass；L512 two_pass→fused，由 orchestrator manifest 记录整体 `mode_order`」，与执行树 §4、T3 包 §2 一致（避免单次 `[mode]` 冒充整体顺序）。
- 每次 `reset_states()`+重新 prefill、不复用 state 轨迹（§3 重置行）；run_id 唯一如 `formal_L128_fused_r1`、文件不覆盖（§3 run_id 行、§7）。
- 快照与计时隔离：§5 独立 correctness run「无 profiler、计时区间外」，与 Gate A 实测（sidecar 晚于 meta、计时区间在 profiler 退出后）口径一致。

### 3. 数据合同 — PASS（字段可复核）
- §7 明文每结果含 schema_version、run_id、UTC、commit、dirty、checkpoint/tokenizer hash、mode/context/steps、fp_fusion、mode_order、trace backend/fidelity、overhead、`independent=false`；§6 补 PID/exit、START/END、abort 条件与 3600 MiB 显存阈值；§5 补 correctness；§4 补五层分层时间。
- 与执行树 §2「统一实验数据合同」（schema/run_id/UTC/commit/dirty/环境指纹/hash/mode/context/steps/dtype/fp_fusion/seed/token hash/mode_order/reset+prefill/PID/exit/trace backend/instrumentation/correctness/分层时间/**abort_reason/异常重试记录/显存峰值口径**）逐项对照：实质齐备，`exit=`/`pid=` 在 §6 显式、中止条件在 §6 显式、显存口径在 §6 显式。
- 非阻塞提示：§7 的「每结果含」枚举未逐字列出 `abort_reason`、`显存峰值口径`、异常/重试记录字段名（分散在 §6）。建议正式实现时以执行树 §2 为准，把这些字段名写进 meta schema 供 DA 逐字核验；属措辞/记账层面，不改变合同完整性。

### 4. 计量与结论边界 — PASS
- 五层分表（CPU op / CUDA op / CUDA kernel / 区间级 CPU wall+CUDA Event / launch count）且「百分比禁止跨层相加」「kernel self time ≠ wall-clock」（§4），与 T3 包 §4、执行树 §4 一致。
- `instrumentation_overhead_us` 单列，未测则 `null` 并说明（§4、§7），与 Gate A 实测 `null` 口径一致。
- 7 标签含派生 `host_dispatch_launch_gap = max(0, cpu_wall_us−cuda_event_us)`、负值标 `host_gap_clamped`（§4），与 T3 包 §3 一致；`short_convolution` 命名固定，无 `short_conv` 漂移。
- 输出仅三种 `DIAGNOSTIC_*` 出口（§2）；禁止 speedup / TPOT 改善 / 系统门槛翻转（§2、§8）；recurrent 占比保持 `UNCONFIRMED`（§5），与执行树 §2/§4、T3 包 §0 一致。

### 5. 完整 RM — PASS（前置条款齐备，本轮未启用）
- §6：编排 PID + 每采集子 PID；UTF-8 日志 START/END 格式显式写 `pid=`/`exit=`；N/A 禁止沿用（§6 标题、§1 缺口段）。与 RM 报告 §6、PS §47.3、T3 包 §9 一致。
- 中止条件齐备：单次 >10 min、总窗口 >40 min、非零退出、OOM、非有限、state≠24、rel_logits>5%、trace 与 fallback 双丢、冻结 hash 变化、显存 >3600 MiB → 报告并中止（§6 第 46 行）。
- Kineto USDT 引起的 PowerShell `NativeCommandError` 仅为信息项，但脚本退出码必须直接捕获（§6 第 47 行）。

### 6. Gate A `exit=NOT_CAPTURED` 缺口 — PASS（已转为正式直捕要求，未被当作已满足）
- §1 第 11 行如实记为「已知记录缺口：orchestrator 误写路径致 exit 未直接捕获；不得沿用 N/A，正式采集须完整 RM 并显式写 `pid=`/`exit=`」；§6 第 47 行要求「修 Gate A 的 `NOT_CAPTURED` 缺陷」。
- 未升格为「直接观测 exit=0」、未回填伪造值；Gate A manifest/rm.log/checkpoint 原样保留 `NOT_CAPTURED`（CA §4、RM §3/结论独立复核一致）。缺口转化为前置修复项，设计上未被当作已满足 ✓。

### 7. 永久边界 — PASS
- §8 明确保持且不加改动：算子 **1.809×** 与模型 **1.03×** 并列、系统 FAIL/NO-GO、Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2E8 冻结、质量非劣未证、LAMBADA/RULER 未评测、已读全文=0。与执行树 §0、T3 包 §0/§13、台账 §4、checkpoint（system_gate=FAIL_NO_GO / operator_speedup=1.809 / model_tpot_l128=1.032653 / stage7/8 / e2_e8=FROZEN）逐项一致。

## 授权状态与未执行核验
- 文档标题与 §1/§8 通篇 PLANNING ONLY / NOT AUTHORIZED / 仅申请不得执行；§53 生命周期规定须 `PS YES` 后才 RM 启用。当前 `formal_t3=NOT_AUTHORIZED`、`formal_t3_approval=BLOCKED`（checkpoint），PS 尚未 YES → **仍未授权**。
- 独立只读核验：全仓递归 `formal_*.json` 零命中，`triadic-gdn-inference/results/end_to_end/` 无 `formal_*` 产物；无新 GPU 采集。设计未被执行。

## 非阻塞观察（不影响结论）
1. §3 可补一行明确对照「3 次非独立重复 ≠ T4 的 30 paired blocks」（边界语义已覆盖）。
2. §7 meta schema 建议逐字列出 `abort_reason` / 显存峰值口径 / 异常重试记录字段名，便于 DA 按执行树 §2 逐字复核（§6 已实质覆盖）。
以上为措辞/记账层面，不改变安全属性、授权边界或证据真实性，不构成 `CHANGES_REQUIRED`。

## 结论

**DESIGN_READY_PENDING_PS** — 作为未来正式 T3 的实验设计，`FORMAL_T3_APPROVAL_REQUEST.md` 合格：样本单位/独立性（3 次仅时间线观察、`independent=false`、禁 bootstrap/CI/均值/p95）、同协议与配对、数据合同、五层计量与结论边界、完整 RM 前置、`exit=NOT_CAPTURED`→直捕要求、永久边界均齐备且可复核。但文档明文 **NOT AUTHORIZED**，须经 PS 明确 YES（并按生命周期 CA 预审 → EA 预审 → 最小实现 → CA diff PASS → EA SIGN_OFF → PS YES → RM 启用）后方可执行；本审计不构成执行授权，亦不产生 speedup/TPOT/瓶颈结论。报告路径：`reviews/round3_ea.md`。
