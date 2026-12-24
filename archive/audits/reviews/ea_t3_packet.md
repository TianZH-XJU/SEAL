# 实验审计 — T3 审批包协议审查（设计评审，非实施授权）

- 角色：Experiment Auditor（角色 B）；只读；本文件为唯一写入，不改 `T3_APPROVAL_PACKET.md` 或其他文件。
- 对象：`D:\experiment-tzh\T3_APPROVAL_PACKET.md`（`PLANNING ONLY / NOT AUTHORIZED`，基线 `71335e5f9e898459385cfe8beb050bc4b2e8c50b`，日期 2026-11-27）。
- 性质：PLANNING ONLY——未实施 instrumentation、未跑 Gate A/正式 profile、未改 bridge/kernel；本审查只评协议，不产生性能或瓶颈结论。

## 1. 协议逐项核对

| 核对项 | 判定 | 证据/说明 |
|---|---|---|
| Gate A（第一准入） | PASS | §1 明确 T2 只有 `trace_backend=chrome` 而 `stage_status=unavailable`，无阶段标记证据；Gate A 为获批后第一步、仍须单独 Smoke 授权，建议 L=64/S=2、fused/two_pass 各一次；通过条件=全部目标阶段可识别 + correctness sidecar 生成 + finite + state_count=24；未过则 `DIAGNOSTIC_INCONCLUSIVE`，不得因 trace 文件存在宣称阶段诊断成功。 |
| 同输入 / profile 范围 / 计时口径 | PASS | §2 固定 E4 SHA `295ECD66…`、BF16 权重/FP32 state、batch=1、`fp_fusion=0`、同一 pinned token 序列与 prefill 协议、fused(bv16/w8) vs two_pass(8/4)、L128/L512、S=8 且 warmup 区段与 profile 区段分离、每次采集 `reset_states()`+重新 prefill、不复用 state 轨迹。 |
| 交错顺序 | PASS | §2 固定 L128 fused→two_pass、L512 two_pass→fused，并写入 `mode_order`。 |
| 3 次采集非独立 TPOT | PASS | §2 明确每 mode/L 建议 3 次短采集，仅观察 trace 稳定性，**不是独立 TPOT 样本、不做 bootstrap**；§0/§13 禁止 speedup 与 TPOT 改善宣称。 |
| 计量层级不相加 | PASS | §4 分 CPU op-level / CUDA op-level / CUDA kernel-level / 区间级 / launch，明令不同层级百分比不得相加、两层分表、kernel self time≠wall-clock、instrumentation overhead 单列。 |
| trace 回退 | PASS | §5 Chrome trace → Torch structured（`trace_backend="torch_structured"`）→ 显式 stage ranges + CPU/CUDA Event（`profiling_fidelity="degraded"`）→ Nsight unavailable 不阻塞；§8 trace 与 fallback 均丢失即中止。 |
| correctness sidecar | PASS（口径须披露） | §6 独立 run、snapshot 不入计时区间，保存末位置 logits/每层 S/每层 conv_hist，fused vs two_pass 比较，`rel_logits=max_abs_diff/max_abs(two_pass logits)`，>5% 中止，输出独立 JSON。分母为 two_pass 而非 FLA reference，须在产物中写明。 |
| 中止条件 | PASS | §8：Gate A 未过、非零退出/Traceback/OOM/非有限/state≠24/rel_logits>5%、trace 与 fallback 均丢失、冻结 hash 变化、显存压力缩小后仍失败、归因矛盾或不可重复 → `DIAGNOSTIC_INCONCLUSIVE` 或中止。 |
| RM 阈值 | PASS | §9 编排 PID + 每模式子 PID、统一日志 START/END/exit、单次>10 min/总>40 min/非零退出/OOM/非有限/state≠24/显存>3600 MiB 中止；Gate A 短跑可 N/A 写理由，正式采集必须 RM。 |
| 边界 | PASS | §0/§13 不宣称 speedup/TPOT/系统翻转，输出仅三种 DIAGNOSTIC_*；NO-GO、Stage7/8、E2/E8 冻结、无框架/CUDA Graph；`37 passed` 标为历史归档。 |

## 2. 残留设计风险（实施前须澄清，不改变 DESIGN COMPLETE 判定）

1. **阶段标签命名漂移**：T2/Phase 1 包 §3 用 `short_conv`，本包 §3 用 `short_convolution`；须统一 canonical 枚举，否则 Gate A 事件名匹配会误判缺失。
2. **pinned tokenizer revision 未显式**：§2 只写“pinned token 序列”，建议写明 `d02ad6cb…` 与数据集 manifest 来源以便追溯。
3. **correctness 分母**：`rel_logits` 除以 two_pass logits 需与 E7 `rel_max` 口径区别标注；FLA reference 仍为唯一 correctness oracle，若本阶段不做三方对照须显式说明“仅两模式差分”。
4. **3 次采集字段**：建议 metadata 写 `independent=false` / `purpose="trace_stability_only"`，防止下游把 3 次当独立样本计算均值/置信区间。
5. **Gate A 的 correctness 规模**：§1 只说 sidecar 生成，须明确按 L64/S2 执行，避免 Gate A 意外扩大为正式采集。
6. **输出前缀**：§7 使用 `phase1_profile_*`，与 Issue #3/T3 命名不一致；建议统一为 `t3_profile_*` 或在 metadata 注明 alias，便于产物检索。

## 3. 适用实验风险（当前 PLANNING ONLY）

无 GPU 运行、无显存/长跑/超时/OOM 事件、未改 kernel/模型/冻结产物、未产生性能或瓶颈结论；未来风险由 §8 中止条件与 §9 RM 阈值控制。RM 当前=N/A（无进程/PID/实验），Gate A 短跑可 N/A 但须写理由，正式 T3 采集必须启用 RM。

## 4. 决定

**DESIGN COMPLETE（设计评审通过；授权状态 N/A）。** 上述六项须在实际 diff/Code+Gate A 审批前澄清并由 CA/PS 确认。**明确不授权完整 T3 profile、Gate A Smoke、GPU 运行、benchmark/TPOT/质量评测、bootstrap/CI、kernel/模型改动、E2/E8 或框架解禁**；须经 PS §12 明确 YES（仅 Gate A Smoke）、CA diff PASS、Gate A 通过、EA 再签与 RM 启用后，才另行讨论正式采集。永久边界不变：算子 1.809× 与模型 1.03× 并列、系统 FAIL/NO-GO、Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 冻结、LAMBADA/RULER 未评测、已读全文=0、不宣称 NLP/系统贡献。

## 5. 六项澄清复审（2026-11-27；只读追加）
1. **阶段标签**已闭环：§3 固定 7 标签并明写 `short_convolution` 不再写作 `short_conv`，要求 trace/events 阶段名一致。
2. **tokenizer**已闭环：§2 显式 pinned `d02ad6cb9dd2c2296a6332199fa2fdca5938fef0`，与 E8/E9 一致。
3. **correctness 口径**已闭环：§6 明确仅 fused vs two_pass，FLA reference 只作 E7 既有 oracle 不进 T3 profile 对照；`rel_logits=max_abs(diff)/max_abs(two_pass)`，logits 取最后位置**完整词表向量**。
4. **非独立采集标记**已闭环：§7 metadata 增 `independent=false`（并含 `instrumentation_overhead_us`）。
5. **Gate A sidecar 规模**已闭环：§6 限 L64/S2，明确不与正式 L128/L512 S=8 样本混用。
6. **输出前缀**已闭环：§7 统一 `phase1_*`，并以 `gateA_`/`formal_` 子前缀区分，不混用。
附加改进：§0 新增 recurrent 模型占比 `UNCONFIRMED`（旧 2.3%/4.0% 撤销、24 层外推 0.88%/1.54% 仅待确认估算），只有 T3 同协议实测可更新；§9 RM 日志补 UTF-8、`run=<k>`、显式 `exit=`/`pid=`、总窗口定义与 Kineto `NativeCommandError` 非失败说明。
**复审结论：DESIGN COMPLETE 条件满足（EA 授权仍 N/A，仅设计）。** 六项已闭环，无剩余设计阻断项；仍未授权 Gate A/完整 T3 profile、GPU 运行、benchmark/TPOT/质量评测、bootstrap/CI、kernel/模型改动或 E2/E8/框架解禁；须 PS §12 YES（仅 Gate A Smoke）、CA diff PASS、Gate A 通过、EA 再签与 RM 启用后方可推进正式采集；永久边界与上述 `UNCONFIRMED` 口径持续不变。
