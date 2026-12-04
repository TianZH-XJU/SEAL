# SEAL 48 小时自主连续执行阶段报告

> 生成：2026-11-27（UTC+08:00）。主计划：`NEXT_PHASE_EXECUTION_TREE.md`。
> 本轮主要提交：`89f9f87f56cfdfbd291f6786855143bf0b1cf375`；报告写入时 HEAD `a2cca957c1456926b41e5bfc967ec6c375ec3d00`（local/remote 一致，dirty=0，0/0）。
> 诚实声明：48 小时是**窗口上限**，本轮实际连续执行约 35 分钟；不声称跑满 48 小时，不声称可绕过平台强制终止。所有未获授权阶段均未执行。

## 1. 启动核验

- HEAD `c8c645ead4ec98d94be1a0826250f62c5380b1d1`，remote 同 SHA，ahead/behind 0/0。
- 审批包 SHA256 `0CFD4850…B2D2A`、执行树 SHA256 `A54EC0D5…E9C0DEE`。
- 历史：T2 DONE；Gate A 曾获授权但未运行 → 核实为 `AUTHORIZED_NOT_RUN`，未误写为已执行。
- 建立持久状态：`SEAL_48H_LEDGER.md`、`checkpoints/seal_48h_checkpoint.json`、`logs/48h/`、唯一 run_id 方案、恢复流程。

## 2. 实现的 6 项 Gate A 预审缺口（仅工具白名单 4 文件）

| 缺口 | 修复 |
|---|---|
| finite 只看 warmup logits | 独立 correctness run（无 profiler、计时区间外），覆盖末位置完整词表 logits + 24 层 S/conv_hist |
| snapshot 被丢弃 | 落盘 `gateA_<run_id>_sidecar.json`，fused/two_pass 可比 |
| fallback 只改 backend 字段 | Chrome 失败时必须实际写出 structured events JSON 才标 `torch_structured`，否则 `unavailable` |
| 产物无 run_id | 新增 `--run-id`，全部 Gate A 产物含之，不覆盖历史 |
| mode_order 单次 `[mode]` | 新增 `--mode-order` 由 orchestrator/manifest 记录整体顺序 |
| 显存口径不明 | `peak_memory_mb_load`（reset 前）与 `peak_memory_mb_profile`（reset 后）分列 |

另加 7 个 canonical 标签的**只读** `record_function` 阶段钩子（默认关闭，不改 state 写入顺序/conv 历史/kernel 数学）。纯逻辑测试：新增 5 项，合计 **9 passed**。

## 3. 四审计轮次（严格 CA → RM → EA → DA，逐轮留痕）

| 轮 | 范围 | CA | RM | EA | DA |
|---|---|---|---|---|---|
| R1 | Gate A 执行前就绪 | PASS `round1_ca.md` | 条件 PASS `round1_rm.md` | SIGN_OFF `round1_ea.md` | CONTINUE `round1_da.md` |
| R2 | Gate A Smoke 后复审 | PASS `round2_ca.md` | PASS `round2_rm.md` | GATE_A_PASS `round2_ea.md` | CONTINUE `round2_da.md` |
| R3 | 正式 T3 审批材料准备（只读） | PASS `round3_ca.md` | PASS `round3_rm.md` | DESIGN_READY_PENDING_PS `round3_ea.md` | BLOCKED `round3_da.md` |
| R4 | 只读规划文档与收尾 | PASS `round4_ca.md` | PASS `round4_rm.md` | T4/T5a DESIGN_READY_PENDING_PS `round4_ea.md` | BLOCKED `round4_da.md` |

治理签署：PS §46 `AUTHORIZATION_STILL_VALID`（执行前）、PS §47 `GATE_A_PASS`（跑后复签）。

## 4. 唯一已执行实验：Gate A（L64/S2，fused/two_pass 各一次）

| 项 | fused_r1 | two_pass_r1 |
|---|---|---|
| PID / 墙钟 | 23416 / 105.7 s | 32752 / 107.0 s |
| L / S / batch / fp_fusion | 64 / 2 / 1 / 0 | 同左 |
| mode_order | fused,two_pass | 同左 |
| stage_status | `available` | `available` |
| 7 阶段 | 6×`ok`（count=96）+ host gap `derived` | 同左 |
| trace | chrome（7.46 MB） | chrome（7.54 MB） |
| finite / state_count | true / 24 | true / 24 |
| peak load / profile | 1028.77 / 820.32 MiB | 同左 |
| token_hash / seed / commit | 1b98cc02… / 20261126 / c8c645e | 同左 |

- correctness：`rel_logits=0.0`（阈值 0.05，分母 two_pass 末位置完整词表）、24 层 S/conv_hist 全 finite 且 shape 匹配、`correctness_pass=true`。
- 产物：`triadic-gdn-inference/results/end_to_end/gateA_*`（trace/meta/sidecar）、`gateA_summary.json`、`phase1_correctness_state_snapshot.json`、`phase1_profile_rm.log`、`gateA_manifest.json`、`logs/48h/gateA_*.{out,err}.log`。
- 结论：**工具链阶段标记可用**。不是正式 T3、不是瓶颈结论、不是 TPOT 样本；不做 speedup/CI/bootstrap。

## 5. 失败、缺口与回滚

- **orchestrator 路径错误**：RM 日志/manifest 误写 `$root\results\end_to_end`（应为 `$wd\results\end_to_end`），导致子进程 exit code 未直接捕获、START/END 由产物 mtime 恢复。已按产物 mtime + 秒表记录在 RM log/manifest，明确 `exit=NOT_CAPTURED`；R2 RM/EA 判**非阻塞**，不升格为直接观测 exit=0，**不得沿用到正式实验**（正式 T3 必须直捕 exit、N/A 禁沿用）。
- 无 OOM、Traceback、非有限、state≠24、rel_logits>5%、冻结 hash 变化；GPU 回落 9 MiB/4096、45–50°C、6–7 W；无 SEAL 残留进程（曾见 `D:\ccar-lab` python，非本实验且已退出）。
- 回滚方案：阶段标记仅 `if gate_a` 开启，默认 T2 行为不变；产物前缀 `gateA_`/`formal_` 分离，原始 E7 与冻结产物未覆盖。

## 6. 规划成果（DONE_PREP / DESIGN_READY_PENDING_PS，均未授权执行）

- `FORMAL_T3_APPROVAL_REQUEST.md`：L128/L512×两模式、S=8、3 次非独立采集、7 标签、五层不相加、correctness sidecar、完整 RM、abort 条件。
- `DATA_CONTRACT_FIELDS.md`：统一字段清单，含 `exit_code` 直捕硬要求。
- `T4_PAIRED_TPOT_PROTOCOL_DRAFT.md`：30 paired blocks、AB/BA、CI 跨门槛≤50、Smoke 3–5 对不入统计、paired log + bootstrap CI。
- `T5A_OPTIMIZATION_PROPOSAL_SKELETON.md`：分支 A–E、一次一因素、可证伪假设、最多两轮、局部≠TPOT。

## 7. 未采取的分支及原因

- 正式 T3 profile：PS 未 YES（`FORMAL_T3_APPROVAL_REQUEST.md` 仅待批）→ BLOCKED_PENDING_PS_YES。
- T4/T5b/T6：依赖 T3 机制证据 + 独立基线 + 新审批 → NOT_AUTHORIZED / BLOCKED。
- 瓶颈优化（recurrent/GEMV/conv/host）：Gate A 只证明标记可用，**无瓶颈证据**；按执行树分支 E 不做优化。
- benchmark/TPOT/质量/bootstrap、kernel/state/框架/E2E8/CUDA Graph：未授权，未执行。

## 8. 永久边界（全部保持）

算子 **1.809×** 与模型 L128 **1.032653×** / L512 **1.026383×** 分开并列；系统门槛 FAIL / NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结；模型质量非劣未证；LAMBADA/RULER 未评测；已读全文=0；无 NLP/系统贡献宣称。

## 9. 最终状态与阻塞依赖

- `gate_a = DONE_GATE_A_PASS`；R1–R4 四审计按序闭环；`formal_t3 = BLOCKED_PENDING_PS_YES`；`t4/t5b/t6 = NOT_AUTHORIZED`。
- **阻塞依赖**：正式 T3 需要 PS 明确 YES（及新 CA diff、EA 签署、完整 RM）；T4/T5b/T6 还需后续逐阶段审批。此依赖只能由用户/PS 决策提供，主进程无法自行授权。
- 按 R3/R4 DA 裁定：候选任务已穷尽，无满足前置且不需新决策的工作；明确上报 BLOCKED 并停止空转，不 CLOSE、不 BRANCH、不伪造进度。
- **恢复点**：不重跑 Gate A；若获 PS YES，从 `FORMAL_T3_APPROVAL_REQUEST.md` §7 的"PS 任务前检查 → CA 预审"重启，完整重走 R5 CA→RM(完整启用)→EA→DA；下游各阶段重新审批。

## 10. 证据索引

`SEAL_48H_LEDGER.md`、`checkpoints/seal_48h_checkpoint.json`、`reviews/round{1,2,3,4}_*.md`、`reviews/ca_gate_a_diff.md`、`reviews/ea_gate_a_signoff.md`、`reviews/plan_supervisor_init.md` §46–§47、`triadic-gdn-inference/results/end_to_end/gateA_*`、`triadic-gdn-inference/results/end_to_end/phase1_correctness_state_snapshot.json`、`logs/48h/`、Issue #3 评论 `issuecomment-7205094065`。
