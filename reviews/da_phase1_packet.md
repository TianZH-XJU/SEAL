# 数据分析合同审查 — PHASE1_APPROVAL_PACKET.md（设计审查，PLANNING ONLY）

> 角色 C（Data Analyst），**只读声明**：未修改任何源码、配置、数据、日志或其他报告；仅新建本报告 `reviews/da_phase1_packet.md`。
> 审查对象：`PHASE1_APPROVAL_PACKET.md`（T1 / GitHub Issue #1，PLANNING ONLY）。
> 性质：**设计审查**；无新实验、无 GPU 运行、无结果产物，因此**实施性 DA 分析 = N/A**。本审查只判断合同能否支撑 Phase 1 的 DA 交付。

---

## 0. 结论：**REQUEST_CHANGES（合同文字补齐，不授权实施）**

合同主体结构合格：阶段级 schema、correctness sidecar 与计时隔离、op/kernel 分层不相加、`unavailable` 标记、failure/abort 均已写明；但用户指定的两项统计边界**未在合同中显式落条**，须补齐后复审。本审查不构成对 Phase 1 code+Smoke 的授权（PS 决定栏仍 `PENDING_PS_REVIEW`）。

---

## 1. 已满足项（PASS）

| 合同项 | 证据 | 判定 |
|---|---|---|
| 阶段级 JSON schema | §11：`profile_<mode>_L<L>_stages.json` 最小字段 `baseline_commit / mode / length / steps / batch / fp_fusion / trace_backend / stage_table[{stage,cpu_wall_us,cuda_event_us,kernel_launch_count,status}] / correctness[...] / abort_reason` | PASS |
| correctness sidecar 与计时隔离 | §6：独立 correctness run、不写入 profile 计时区间；末位置 logits / 每层最终 `S` / 每层 `conv_hist`；fused 与 two_pass 分别保存，比较 MaxAE/相对误差；snapshot 获取不落入计时区间；§11 schema 含 `max_abs_logits / rel_logits / state_count / conv_hist_max_abs` | PASS |
| op-level / kernel-level 分层不相加 | §4 四层表（CPU op / CUDA op / CUDA kernel / 区间级）＋ launch 单列；明确“op-level 与 kernel-level 百分比不得相加，不以单次聚合表直接认定瓶颈”；§4 与历史 107.52% 教训一致 | PASS |
| `unavailable` 标记 | §3：无法拆分则 `stage_status="unavailable"` 并保留 aggregate/unknown、不得猜数；§5 trace/Nsight 回退标 `unavailable`；§9 逐级降级；schema `stage_table[].status` 承接 | PASS |
| failure / abort | §9 中止条件（非零退出、Traceback、非有限 logits/state、state≠24、correctness>5%、trace 与 fallback 均丢失、OOM/timeout、冻结 hash 变化）；§11 `abort_reason`；§12 RM 阈值 | PASS |
| PLANNING ONLY | 文首与 §14 明确未实施 `--mode`、未改脚本/bridge/kernel、未运行 Smoke/GPU/benchmark；PS 决定栏 `PENDING_PS_REVIEW`；不改变 NO-GO/冻结边界 | PASS |

---

## 2. 必须补齐的合同项（REQUEST_CHANGES）

### R1 — 显式禁止把 n=5 与 p90/p95 当作稳健尾延迟
- 现状：§1 仅记“p90 方向不一致；n=5 非独立”，是**历史事实描述**，不是 DA 分析合同中的禁止性条款；§13 DA 行只列“阶段表、correctness sidecar、op/kernel 分层、unavailable 标记”。
- 风险：Phase 1 的 S=16、profile 单元可能仍是小样本；若分析脚本输出 p90/p95 并被写成“尾延迟改善/退化”，将重复 E7 的误用（自定义顺序统计量 `int(frac*n)-1`，n=5 时 p90=p95=第 4 值，非 nearest-rank，不可横比）。
- 要求：在 §13 DA 行或新增“DA 统计边界”条中明写：**E7 的 n=5 与 `int(frac*n)-1` p90/p95 仅为描述性历史量，不得作为稳健尾延迟、不得跨方法横比、不得用于 Phase 1 结论**；Phase 1 阶段级结果以区间级 CPU/CUDA 时间与样本数为描述量，不另造尾延迟宣称。

### R2 — 明确配对 bootstrap CI 仅在 Phase 2
- 现状：§7 仅写“Smoke 不产生性能结论，不计算 speedup，不做 bootstrap”；§1/§14 说 Phase 2 由 PS 另行决定，但**没有**把“配对 bootstrap CI”指定为 Phase 2 动作。
- 风险：Phase 1 的 `--mode` 交错配对（§2/§8）会被误读为已具备做配对 CI 的授权与样本量；DA 可能在 Phase 1 输出置信区间或显著性宣称。
- 要求：明写 **Phase 1 不做配对 bootstrap/置信区间/显著性检验**；配对 bootstrap CI（固定 seed、配对样本、重复次数、阈值与 PS 审批）属 Phase 2 候选，须在 Phase 2 获批后再定义与执行；Phase 1 只输出描述性阶段表与 correctness 差异。

---

## 3. 非阻塞建议（不构成本次 REQUEST_CHANGES）

- §3 的 `host_dispatch_launch_gap` 标为 derived，但 §11 `stage_table[].status` 未枚举取值；建议实施时明确 `status ∈ {ok, derived, unavailable}` 并在 schema 注释中固定，避免把 derived 误写成实测 kernel。
- §6 要求“每层最终 S / 每层 conv_hist”，而 §11 correctness 字段为聚合 `conv_hist_max_abs`；建议 sidecar 同时保留逐层数组或明确聚合口径，便于 DA 复核 state 连续性。

---

## 4. 一句话总判定

**REQUEST_CHANGES（设计审查）：阶段级 schema、correctness sidecar/计时隔离、op/kernel 不相加、unavailable 与 failure/abort 均 PASS；但须补两条 DA 合同文字——禁止把 n=5 与自定义 p90/p95 当稳健尾延迟、配对 bootstrap CI 仅 Phase 2 才做。实施性 DA 分析 N/A（PLANNING ONLY，无新结果），本审查不授权 Phase 1 code+Smoke，NO-GO 与全部冻结边界不变。**
