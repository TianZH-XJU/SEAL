# CA 设计审查 — PHASE1_APPROVAL_PACKET（PLANNING ONLY）

- 日期：2026-11-27；角色 Code Auditor（只读）。本任务**禁止实施代码、禁止跑 GPU**，仅审设计文档。
- 基线：`PHASE1_APPROVAL_PACKET.md` 声明 `b4271a9f2ca06143adab973292ed165359d99f17`；实测 `git rev-parse HEAD` 一致。工作树只有未跟踪的 `PHASE1_APPROVAL_PACKET.md` 与其他角色报告，无源码/数据被修改；本文件为唯一写入。
- **实施性判定：N/A / PENDING_DESIGN_REVIEW。本报告不构成 PASS 实施授权，不代表 CA 已签代码 diff 或 smoke 复审。**

## 1. 四项重点核对

| # | 核对项 | 判定 | 证据 |
|---|---|---|---|
| 1 | §10 文件清单是否限定在 profile 工具 / 只读 snapshot accessor / 分析脚本 / 测试，未触碰 kernel/math/state 语义 | **设计通过** | `PHASE1_APPROVAL_PACKET.md:103-110` 仅四项：`scripts/profile_model_decode.py` 加 `--mode`/`set_mode`/trace 回退/阶段区间；`src/models/triadic_gdn_decode.py` “仅新增只读 `get_state_snapshot()` 访问器（如必需）；不改数学、不改 state 语义”；新 `scripts/analyze_profile.py`；`tests/test_profile_tool.py`。无 `src/kernels/*`、无 FLA/参考实现、无 model 权重/state 更新路径改动。§14:142 再次明确不改 bridge/kernel（上句“只读访问器”是 bridge 的唯一例外且限定只读）、不运行实验、不解禁 E2/E8、不做框架/CUDA Graph |
| 2 | §7 Smoke 命令与 §8 矩阵是否只验证工具连通、无性能结论 | **设计通过** | §7:73-75 明确 L=128/S=4/batch=1、每模式一次，只验证“工具连通、`--mode` 生效、trace/JSON 生成、state/conv snapshot 与输出有限性”，且 **Smoke 不产生性能结论、不算 speedup、不做 bootstrap**；:76-82 命令只带 `--mode/--length/--steps/--smoke`，无 benchmark 参数。§8:84-93 的最小矩阵（L128/L512、fused/two_pass、S16、交错顺序、batch=1）是获批且 Smoke 通过后的**取证协议**，不是结论；§11:121 进一步规定 Phase 1 只出描述性阶段表与 correctness 差异，E7 的 n=5 自定义分位数不得当稳健尾延迟，bootstrap/CI 留到 Phase 2 |
| 3 | §5 trace 回退、§9 中止条件是否可执行 | **设计可执行（需实施时用产物字段验证）** | §5:59-62 三级回退：Chrome trace → torch structured JSON（`trace_backend="torch_structured"`）→ 带阶段标签聚合 JSON（`unavailable`）；Nsight 不可用标 unavailable 且不声称已分析。§9:97-101 对应降级路径、逐层 hook 不可用时显式 stage range + CPU/CUDA Event、4GB OOM 先缩 Smoke(L=64,S=2) 仍 OOM 则 STOP，并列出非零退出/Traceback/非有限/state≠24/correctness>5%/trace 与 fallback 全丢失/OOM/timeout/冻结 hash 变化为中止项。§11:119 的 `trace_backend`、`stage.status∈{ok,derived,unavailable}`、`abort_reason` 与 §12:127 的 RM 阈值（墙钟/OOM/peak>3600MB/冻结 hash）提供可落盘判据；§3:42-43 对 `host_dispatch_launch_gap` 的派生公式与 `stage_status="derived"`／不可拆分时 `unavailable` 有防猜测约束 |
| 4 | CA 通过标准是否明确（实际 diff + smoke 后复审） | **设计明确** | §13:134 CA 行：审“实际 diff、mode 分支、state snapshot 只读、trace fallback、无 kernel/math 改动”，通过证据为“CA 报告 PASS + smoke 后复审”；拒绝后“修代码并重跑 Smoke”。与本报告角色定位一致：本阶段只有设计审查，实际 PASS 必须等代码 diff 与 smoke 产物齐备后另行出具 |

## 2. 设计层面的非阻断提示（实施/复审时需核）

1. §3:38-40 的七个阶段名需在实际 `model.py`/bridge 调用链上逐一映射到可打点的边界；若无法拆分，按 §3:43 写 `stage_status="unavailable"` 并保留 aggregate，不得臆造数值。
2. §10:108 的 snapshot 访问器“如必需”须在 diff 中证明只读（不改 `S`、`conv_hist`、`_STATE`），并确认 snapshot 获取不落入计时区间（§6:68）；否则应删除该改动。
3. `--mode` 新增不得改变现有无参数 `profile_model_decode.py` 的默认行为；`reset_states()` 与 prefill 须每模式独立（§2:31），交错顺序写入 `mode_order`（§2:34）。
4. trace fallback 的三种状态必须由代码实际产生且被 `tests/test_profile_tool.py` 覆盖（mode 选择、snapshot 只读、fallback flag、无 GPU 纯逻辑），不能只在文档声明。
5. correctness 比较对象固定 fused vs two_pass（§6:67），FLA naive 仅作 oracle 不进性能对照（§2:32）；`state_count=24`、`finite` 对 logits/S/conv_hist 同时成立（§6:68）。
6. `37 passed` 是本地归档记录、远端无 CI status 可独立验证（§14:142），实施后不得写成 CI 通过。

## 3. 结论

**DESIGN REVIEW PASS（设计可接受）；实施授权判定 = N/A / PENDING_DESIGN_REVIEW。**

- 四项设计核对全部通过：代码改动面被限定在工具/只读访问器/分析/测试，未触及 kernel/math/state 语义；Smoke 与矩阵只验证连通与取证协议、无性能结论；trace 回退与中止条件有可落盘判据；CA 通过标准明确为“实际 diff + smoke 后复审”。
- 本审查**不授权实施**：未改代码、未跑 GPU、未生成 smoke 产物，CA 实施性签字保持 N/A/PENDING_DESIGN_REVIEW，须待实际 diff 与 smoke 日志/JSON 到位后按 §13:134 复审。
- 永久边界不变：Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、系统 FAIL/NO-GO、E2/E8 `PRE_GENERATED_FROZEN_UNUSED`；禁止框架集成、CUDA Graph、把 Phase 1 描述性结果写成系统/NLP 贡献。
- 下次触发：PS §15 明确 YES 授权 T2（code+Smoke）后，提交实际 diff、smoke 命令与产物；若改动触到 kernel/math/state 更新语义或 smoke 中出现 speedup/CI 宣称，CA 直接判 BLOCK。