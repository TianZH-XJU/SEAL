# Gate A 任务执行记录（NEXT_PHASE_EXECUTION_TREE.md §2 / 首个启动任务）

- 日期：2026-11-27（UTC+08:00）
- 任务：T3 Gate A — L64/S2 阶段标记可用性 Smoke（PS §43 唯一授权实验）
- 授权：PS §43 YES，仅限 Gate A；正式 T3/T4/T5、TPOT/质量/bootstrap、kernel/state 语义改动、框架/E2E8/CUDA Graph 仍 BLOCKED
- 基线：`c8c645ead4ec98d94be1a0826250f62c5380b1d1`（local/remote 一致、dirty=0、ahead/behind 0 0）
- 审批包 SHA256：`0CFD485054A57B1CD565D12ED63CAC554B062B21FCD124394BC0D0D3531B2D2A`
- 执行树 SHA256：`A54EC0D52A063E2A1E5CF6B444EFFB5950A69B7E1DA780ED79DE4E9C0DECCDEE`

## 已完成的启动步骤

### 步骤 1 — 基线核验
- `git rev-parse HEAD` = `c8c645e…`，`git ls-remote origin refs/heads/main` 同 SHA，`rev-list --left-right --count origin/main...HEAD` = `0 0`，工作树 dirty=0。
- 已读取 `NEXT_PHASE_EXECUTION_TREE.md`、`reviews/plan_supervisor_init.md` §43/§44/§45、`T3_APPROVAL_PACKET.md`、`reviews/ca_t3_packet.md`、`reviews/ea_t3_packet.md`。

### 步骤 2 — 授权与合同确认
- PS §43.2：YES 仅 Gate A（L64/S2、fused/two_pass 各一次）。
- PS §43.3 实施前置：包已提交固定基线（525c578）；CA 设计 PASS、EA 设计 COMPLETE；**实际 diff 须 CA 审计 PASS 后才可跑 Gate A**。
- PS §43.3：Gate A 通过条件按包 §1（7 阶段可识别、sidecar、finite=true、state_count=24）；短跑 RM 可 N/A+理由；跑后 EA SIGN_OFF + PS 再签。
- 设计审查残留提示已确认：阶段钩子只读、不改 state 写入顺序；默认无参数行为与 T2 一致；`stage_status` 不得在 Gate A 之前伪造为 ok；`rel_logits` 分母为 two_pass；Gate A 样本不与正式 T3 混用。

## 待执行步骤（严格按序，不跳跃）

- [x] 步骤 3：修复 6 项缺口（finite/snapshot/fallback/run-id/mode-order/显存口径）+ 只读阶段标记；改动仅限 §10 白名单 4 个工具文件。
  - `triadic_gdn_decode.py`：新增 7 标签 `STAGE_LABELS`、`enable_stage_markers()`、只读 `record_function` 包裹；默认关闭，state 写入顺序/conv 历史/kernel 数学未改。
  - `profile_model_decode.py`：新增 `--gate-a`（L64/S2）、`--run-id`、`--mode-order`；独立 correctness run（无 profiler、计时区间外）落盘 sidecar；完整 finite 覆盖 logits/每层 S/conv_hist；Chrome 失败才实际写 events JSON 才标 structured，否则 unavailable；load peak 与 reset 后 profile peak 分列。
  - `analyze_profile.py`：新增 `summarize_gate_a`（阶段可识别性）与 `compare_sidecars`（rel_logits 分母=two_pass，5% 阈值），保留 T2 路径。
  - `test_profile_tool.py`：保留 4 项 T2 测试，新增 5 项 Gate A 逻辑测试。
- [x] 步骤 4（测试部分）：`python -m pytest -q tests/test_profile_tool.py` → **9 passed in 24.77s**（纯逻辑，无 GPU）。
- [ ] 步骤 4（CA 部分）：CA 审实际 diff PASS 中（报告 `reviews/ca_gate_a_diff.md`）。
- [ ] 步骤 5：EA 签署 Gate A 命令与阈值；PS 核实 §43 仍有效。
- [ ] 步骤 6：执行 L64/S2 fused/two_pass 各一次 Smoke；RM=N/A+资源记录。
- [ ] 步骤 7：CA 审产物、DA 检查 sidecar/schema、EA SIGN_OFF、PS 裁定。
- [ ] 步骤 8：若通过，停止并提交正式 T3 申请；**不自动跑 L128/L512**。
- [ ] 步骤 9：若失败，最多一个最小修复任务后重跑受影响 Smoke；仍失败则 `DIAGNOSTIC_INCONCLUSIVE`。
