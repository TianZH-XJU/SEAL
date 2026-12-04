# CA 设计审查 — T3_APPROVAL_PACKET（PLANNING ONLY）

- 日期：2026-11-27；角色 Code Auditor（只读）。本任务**禁止实施代码、禁止跑 GPU**，仅审设计文档。
- 基线：`T3_APPROVAL_PACKET.md:5` 声明 `71335e5f9e898459385cfe8beb050bc4b2e8c50b`；实测 `git rev-parse HEAD` 一致。工作树只有未跟踪的 `T3_APPROVAL_PACKET.md`，无源码/数据改动；本文件为唯一写入。
- **实施授权判定：N/A / PENDING_DESIGN_REVIEW。本报告不构成 PASS 实施授权，不代表 CA 已签实际 diff 或 Gate A Smoke。**

## 1. 重点核对

| # | 核对项 | 判定 | 证据 |
|---|---|---|---|
| 1 | §10 文件清单是否仅为 profile 工具 / 只读阶段钩子 / 分析脚本 / 测试，未改 kernel/math/state 语义 | **设计通过** | `T3_APPROVAL_PACKET.md:96-105` 四项：`scripts/profile_model_decode.py`（阶段区间标记、`--profile`/`--stage-check` 分离、metadata/fidelity/overhead）、`src/models/triadic_gdn_decode.py`“仅在必要时暴露只读阶段计时钩子；不改 state 语义、不改 kernel 数学”、新改 `scripts/analyze_profile.py`（两层表与 stage 表、`unavailable` 保留）、`tests/test_profile_tool.py`（阶段标签枚举、fallback flag、schema 字段单测）。无 `src/kernels/*`、无 FLA/参考公式、无 checkpoint/model 结构改动；`:105` 明确实际 diff 须先经 CA 审计 PASS，若完全不改代码 CA 须记 N/A 理由；`:123-125` 再次禁止改 bridge/kernel（只读钩子为例外且限定只读） |
| 2 | Gate A 是否为第一准入 | **设计通过** | §1:17-22：T2 已证 Chrome trace 可用但 `stage_status=unavailable`，**无证据证明阶段标记可用**；Gate A 为获批后第一步（仍需单独 Smoke 授权），规模上限 `L=64,S=2`，fused/two_pass 各一次；通过条件为能识别 §3 全部目标阶段区间/事件名、correctness sidecar 生成、`finite=true`、`state_count=24`；未通过则 `DIAGNOSTIC_INCONCLUSIVE` 或另开需审批的最小 instrumentation 任务，且明确“不得因 trace 文件存在就宣称阶段诊断成功”。§12:119-121：若 YES 仅授权 Gate A Smoke(L64/S2)，正式 T3 采集须 Gate A 通过后由 CA/EA/PS 再次签署并启用 RM |
| 3 | 无实际代码改动、无 GPU | **通过** | 包 `:3-4` 明示 PLANNING ONLY / NOT AUTHORIZED、未修改工具/bridge/kernel、未运行 GPU profile；`git status` 仅 `?? T3_APPROVAL_PACKET.md`，HEAD 与声明基线一致；无新 profile trace/事件产物、无新 benchmark/质量结果 |
| 4 | 计量/回退/中止合同可执行性（设计层） | **设计可执行** | §3:42-46 固定七阶段标签，无法拆分写 `status="unavailable"` 不猜测，`host_dispatch_launch_gap=max(0,cpu_wall_us-cuda_event_us)` 且负值标 `host_gap_clamped`；§4:47-57 五层分别成表、**不同层级百分比不得相加**、instrumentation overhead 单列；§5:59-64 三级 trace 回退 + Nsight unavailable 不阻塞；§8:81-88 中止/回退含 Gate A 未过、非零退出、OOM、非有限、state≠24、rel_logits>5%、trace+fallback 丢失、冻结 hash 变化；§9:90-94 RM 阈值与 Gate A 可 N/A 但正式采集必须启用；§6:66-71 correctness sidecar 与计时隔离、fused vs two_pass 的 `rel_logits` 公式与 5% 阈值 |
| 5 | 结论边界与冻结项 | **设计通过** | §0:8-15 只输出三种诊断标签，禁止从 profile 宣称 speedup/TPOT 改善/系统翻转；系统 FAIL/NO-GO、Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 冻结均保留；§13:123-125 禁止 benchmark/TPOT/质量、bootstrap CI、框架/CUDA Graph；`37 passed` 仅历史本地记录、远端无 CI 可验证 |

## 2. 非阻断设计提示（实施/复审时需核）

1. 阶段钩子必须是**只读计时包裹**，不得改变 `prefill_forward`/`decode_forward` 的 state 写入顺序、conv 历史与 q/k 归一化；实施 diff 中若出现 state 语义变化，CA 直接判 BLOCK。
2. `--profile` 与 `--stage-check` 分离后，默认无参数行为应与 T2 一致（仅工具连通）；`stage_status` 不得在 Gate A 之前被伪造为 ok。
3. `instrumentation overhead` 需在产物中单列（§4:57），并确认 snapshot 获取/序列化不落入计时或 profile 区间（§6:69）。
4. `rel_logits` 的分母与 fused/two_pass 比较对象固定（§6:70），FLA reference 仍只作正确性 oracle、不进入性能对照。
5. Gate A 的 L64/S2 与正式 T3 的 L128/L512、S 建议 8 不同，报告须区分“阶段标记可用性检查”与“正式阶段分布采集”，不得混用样本或宣称 3 次短采集为独立 TPOT 样本（§2:37）。

## 3. 结论

**DESIGN REVIEW PASS（设计可接受）；实施授权判定 = N/A / PENDING_DESIGN_REVIEW。**

- 五项核对全部通过：§10 改动面限定且声明不改 kernel/math/state；Gate A 为明确第一准入并带可证伪的失败出口；当前无代码改动/无 GPU；计量、回退、中止与 RM 阈值可落盘验证；结论边界与冻结项未松动。
- 本审查**不授权实施**：未改代码、未跑 Gate A/正式 profile，CA 实施性签字保持 N/A/PENDING_DESIGN_REVIEW，须待 PS §12 明确 YES、实际 diff 与 Gate A Smoke 产物到位后按 §11:112 复审。
- 授权边界（若 PS 签 YES）：仅 Gate A Smoke（L64/S2，fused/two_pass 各一次）；正式 T3 采集、T4/T5、benchmark/TPOT/质量、bootstrap CI、kernel/state 语义改动、框架/E2E8/CUDA Graph 仍禁止。
- 下次触发：PS 决定、实际 diff、Gate A Smoke 日志与 correctness sidecar；若 diff 越出 §10 清单或出现性能/系统加速宣称，判 BLOCK。
