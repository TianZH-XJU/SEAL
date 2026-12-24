# 数据分析合同审查 — T3_APPROVAL_PACKET.md（设计审查，PLANNING ONLY）

> 角色 C（Data Analyst），**只读声明**：未修改任何源码、配置、数据、日志或其他报告；仅新建本报告 `reviews/da_t3_packet.md`。
> 审查对象：`T3_APPROVAL_PACKET.md`（Issue #3，PLANNING ONLY / NOT AUTHORIZED）。
> 性质：**设计审查**；无 GPU profile、无事件表、无 correctness 结果，因此**实施性 DA 分析 = N/A**。仅判断合同是否满足 DA 交付条件。

---

## 0. 结论：**REQUEST_CHANGES（合同文字补齐，不授权实施）**

合同已满足 6 项检查；缺失第 7 项——**未显式声明 recurrent 占比仍为 UNCONFIRMED，除非 T3 同协议实测**。须补文字后再由 PS 授权；本审查不构成对 Gate A Smoke 或正式 T3 采集的授权（PS 决定栏 `PENDING_PS_REVIEW`）。

---

## 1. 已满足项（PASS）

| 检查项 | 证据 | 判定 |
|---|---|---|
| CPU op / CUDA kernel 两层分表不相加 | §4 五层表（CPU op-level、CUDA op-level、CUDA kernel-level、区间级、launch），明写“不同层级百分比不得相加；op-level 与 kernel-level 分开成表；kernel self time ≠ 端到端 wall-clock；instrumentation overhead 单列”；§10 `analyze_profile.py` 输出两层表与 stage 表 | PASS |
| stage 表 unavailable / aggregate / unknown 保留 | §3“无法稳定拆分的阶段写 `status='unavailable'`，保留 aggregate/unknown，不硬拆、不猜测”；§8“阶段归因矛盾或不可重复 → DIAGNOSTIC_INCONCLUSIVE，不强行归因” | PASS |
| derived host gap 公式 | §3 明确 `host_dispatch_launch_gap = max(0, cpu_wall_us − cuda_event_us)`，负值时 `host_gap_clamped=true`；属派生量而非 kernel | PASS |
| correctness sidecar 与 rel_logits 阈值 | §6：独立 correctness run、snapshot/序列化不落入计时区间；保存末位置 logits、每层最终 S、每层 conv_hist；fused vs two_pass 三者 `finite` 且 `state_count=24`；`rel_logits = max_abs_diff / max_abs(two_pass logits)`，>5% 中止；输出 `phase1_correctness_state_snapshot.json`；§8 同样列为止中条件 | PASS |
| DIAGNOSTIC_* 三种出口 | §0 固定三种：`DIAGNOSTIC_COMPLETE_WITH_MECHANISM`、`DIAGNOSTIC_NO_SINGLE_DOMINANT_STAGE`、`DIAGNOSTIC_INCONCLUSIVE`；§1 Gate A 未过与 §8 矛盾/不可重复均收敛到 INCONCLUSIVE | PASS |
| n=3 不作独立 TPOT/bootstrap/质量贡献 | §2 明写“每 mode/L 建议 3 次短采集，仅观察 trace 稳定性，**不是独立 TPOT 样本、不做 bootstrap**”；§0“T3 只做瓶颈诊断，不得从 profile 数据宣称 speedup、TPOT 改善或系统门槛翻转”；§13“不做 benchmark/TPOT/质量评测、不做 bootstrap CI”；§13 末尾算子 1.809× 与模型 1.03× 仍并列、FAIL/NO-GO 不变 | PASS |

---

## 2. 必须补齐（REQUEST_CHANGES）

### R1 — recurrent 占比边界未写入合同
- 现状：全文无 `UNCONFIRMED` 字样，也无 `0.88%/1.54%`、`2.3%/4.0%` 的撤销声明；仅在 §0/§12/§3 写“不预设某阶段为瓶颈”“观察 `recurrent_kernel`”“归因矛盾 → INCONCLUSIVE”。
- 风险：E7 已撤销旧 2.3%/4.0%，24 层粗估 0.88%/1.54% 仅为待确认估算；若 T3 合同不写明，DA 实施时可能把阶段表中的 `recurrent_kernel` self time 直接换算成“模型 recurrent 占比”，重蹈旧结论覆辙。
- 要求：在 §0 结论边界或 §11 DA 行明写：**“recurrent 模型占比保持 UNCONFIRMED；旧 2.3%/4.0% 已撤销，24 层粗估 fused≈0.88%/two-pass≈1.54% 仅待确认；只有 T3 同协议（同 checkpoint/token/dtype/steps、fused 与 two_pass 成对、stage 区间实测）的 `recurrent_kernel` 占比才能更新该结论；否则一律保留 UNCONFIRMED，不宣称瓶颈。”** 并与 §3 的 `unavailable`/aggregate/unknown 保留规则衔接。

---

## 3. 非阻塞建议（不构成 REQUEST_CHANGES）

- §4 虽要求 op/kernel 分层，但 `phase1_profile_events.json` / `phase1_profile_metadata.json` 未给出 `instrumentation_overhead_us` 的具体字段路径；实施时建议在 metadata schema 中固定该字段，便于 DA 单列扣除与复核。
- §6 的 `rel_logits` 未规定 logits 取“最后位置全部词表”还是 argmax/top-k；建议在 sidecar schema 中固定张量切片口径，避免 fused/two_pass 比较口径漂移。

---

## 4. 一句话总判定

**REQUEST_CHANGES（设计审查）：CPU op/CUDA kernel 两层分表且不相加、stage unavailable/aggregate/unknown 保留、derived host gap `max(0, cpu_wall_us−cuda_event_us)`、correctness sidecar 与 `rel_logits>5%` 中止、三种 DIAGNOSTIC_* 出口、n=3 非独立 TPOT/bootstrap/质量贡献——6 项 PASS；但须补“recurrent 占比保持 UNCONFIRMED，除非 T3 同协议成对实测”的合同文字。实施性 DA 分析 N/A（PLANNING ONLY）；本审查不授权 Gate A/正式采集，NO-GO、E2/E8、Stage7/8 与全部永久边界不变。**

---

## 5. R1 闭环复审（只读）

| 项 | 原要求 | 当前证据 | 判定 |
|---|---|---|---|
| R1 recurrent 占比边界 | 必须在合同中写明 UNCONFIRMED、撤销旧值、仅 T3 同协议实测可更新 | §0 新增：“**recurrent 模型占比保持 UNCONFIRMED**：旧版 2.3%/4.0% 已撤销，24 层外推 0.88%/1.54% 仅为待确认估算。只有 T3 同协议实测（同 checkpoint/token/dtype/steps、fused 与 two_pass 成对、7 个 stage 区间可识别）才允许更新该占比；若阶段为 `unavailable`/`aggregate`/`unknown`，维持 UNCONFIRMED，不得宣称瓶颈。” | **已闭环** |

附带审阅（原非阻塞建议亦被采纳，均 PASS）：
- §6 明确比较对象仅 fused vs two_pass，FLA reference 仅为 E7 既有 correctness oracle、不进 T3 三方性能对照；`rel_logits` 分母为 `max_abs(logits_two_pass)`，logits 取最后位置完整词表向量；>5% 中止；Gate A 的 sidecar 限制 `L=64,S=2` 且不与正式样本混用。
- §7 `phase1_profile_metadata.json` 增 `instrumentation_overhead_us` 与 `independent=false`；输出统一 `phase1_*` 前缀，Gate A / 正式 T3 用 `gateA_` / `formal_` 子前缀区分，不混用。
- 未引入新数值结论或解禁：§0/§13 仍写明系统 FAIL/NO-GO、Stage7/8、E2/E8 冻结，n=3 非独立样本、无 bootstrap、无质量评测。

**复审结论：PASS（R1 已闭环，无 REQUEST CHANGES）。** 实施性 DA 分析仍为 N/A（PLANNING ONLY）；本复审不授权 Gate A Smoke 或正式 T3 采集，须由 PS 按 §12 另行决定。
