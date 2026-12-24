# Round 3 — Code Auditor（CA）审计报告（1/4，按 CA→RM→EA→DA 串行）

- 角色：SEAL 主循环 CA；本轮范围：Gate A 后只读审批材料一致性审计。
- 结论：**PASS**（材料一致，可继续 R3 RM/EA/DA）。
- 日期：2026-11-27（UTC+08:00）。报告唯一写入：`reviews/round3_ca.md`；未改源码/数据/其他报告，未运行 GPU。

## 1. HEAD 与工作树

- `git rev-parse HEAD` = `c8c645ead4ec98d94be1a0826250f62c5380b1d1`，与台账/checkpoint/审批申请基线一致；无新增文档提交。
- `git status` 实际源码改动恰为 Gate A 白名单 4 文件：
  - `triadic-gdn-inference/scripts/analyze_profile.py`
  - `triadic-gdn-inference/scripts/profile_model_decode.py`
  - `triadic-gdn-inference/src/models/triadic_gdn_decode.py`
  - `triadic-gdn-inference/tests/test_profile_tool.py`
- 另 `reviews/plan_supervisor_init.md` 新增 §46/§47（PS 授权有效性与 Gate A 裁定，纯文档）；其余为 R1/R2 审计与 Gate A 产物的未跟踪文件。**无 kernel/state/模型数学/冻结产物改动**。
- diff 实审：`triadic_gdn_decode.py` 仅新增 `STAGE_LABELS` / `_STAGE_MARKERS` / `enable_stage_markers` / `_mark`，用 `record_function` 只读区间**包裹原有运算**（qn/kn/vn 归一化、`triadic_decode_fused/two_pass` 调用、`st["S"]`/`st["conv_hist"]` 写入顺序、o_norm/o_proj、mlp 残差均未变值）；marker 默认关闭。符合“不改 state 语义、不改 kernel 数学”。
- `results/end_to_end/formal_*` 不存在：未运行正式 T3/T4/T5/T6。

## 2. 审批材料与执行树 §4 / T3 审批包 / Gate A 实测一致性

逐项核对 `FORMAL_T3_APPROVAL_REQUEST.md`：

| 核对项 | 位置 | 与权威源一致性 |
|---|---|---|
| L128 / L512、S=8、warmup 分离 | §3 表、§3 长度/steps | 与执行树 §4、T3 包 §2 一致 ✓ |
| 每 mode/L 3 次短采集、非独立、无 bootstrap/CI/均值 | §3 采集行 | 一致 ✓ |
| mode_order（L128 fused→two_pass；L512 two_pass→fused，manifest 记录整体） | §3 顺序行 | 与 T3 包 §2、执行树 §4 一致 ✓ |
| run_id 唯一、文件不覆盖 | §3 run_id 行、§7 | 一致 ✓ |
| 7 标签（含 `host_dispatch_launch_gap` 派生、clamp） | §4 | 与 T3 包 §3、执行树 §4 一致 ✓ |
| 五层分表、百分比禁止跨层相加、kernel self≠wall | §4 | 与 T3 包 §4 一致 ✓ |
| `instrumentation_overhead_us` 单列（未测 `null`） | §4、§7 | 与 Gate A `null` 实测及 T3 包 §4 一致 ✓ |
| trace 回退链（chrome→实际写出 structured→degraded；Nsight unavailable 不伪造） | §4 | 与 T3 包 §5 一致 ✓ |
| correctness sidecar：末位置完整词表、每层 S/conv_hist、`rel_logits=max_abs(fused−two_pass)/max_abs(two_pass)`、>5% 中止、FLA 不入性能对照 | §5 | 与 T3 包 §6 一致；实测 `phase1_correctness_state_snapshot.json` 分母为 `two_pass final-position full-vocab logits`，`rel_logits=0.0`、`state_count=24`、`finite_ok=true` ✓ |
| 完整 RM：START/END 显式 `pid=`/`exit=`、N/A 不沿用、超时/显存/中止条件 | §6、§1 缺口段 | 与 T3 包 §9、PS §47.3 一致 ✓ |
| 阶段/计量/输出 `formal_*` 与 `gateA_*` 分离、`independent=false` | §7 | 一致 ✓ |

Gate A 实测证据核对：`gateA_summary.json` 两模式 `stage_status=available`、`missing_stages=[]`、7 标签 6×`ok` count=96 + host gap `derived`、`trace_backend=chrome`、`finite=true`、`state_count=24`、`instrumentation_overhead_us=null`、`independent=false`；`gateA_fused_r1_meta.json` checkpoint SHA `295ecd…d5`、tokenizer `d02ad6cb…`、token_hash `1b98cc02…`、seed 20261126、`fp_fusion=0`、baseline `c8c645e`；与台账 §2.1、PS §47 完全吻合，无夸大。

## 3. 授权边界与永久边界

- 文档标题与 §1/§8 明确 **PLANNING ONLY / NOT AUTHORIZED / 仅申请不得执行**；§8 逐项禁止 L128/L512 profile、T4/T5/T6、benchmark/TPOT/质量/bootstrap、kernel/state/模型数学改动、框架/E2E8/CUDA Graph 解禁。未授权任何 GPU 采集；本轮无 GPU 运行。
- §8 明确保持：系统 FAIL/NO-GO、算子 **1.809×** 与模型 **1.03×** 并列、Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 冻结、质量非劣未证、LAMBADA/RULER 未评测、已读全文=0。与执行树 §0、T3 包 §0、台账 §4、PS §47.4 一致 ✓。
- §2 研究问题仅为阶段分布可解释性，三类诊断出口；禁止 speedup/TPOT/门槛翻转宣称；recurrent 占比维持 `UNCONFIRMED` ✓。

## 4. exit=NOT_CAPTURED 缺口

- 审批申请 §1 第 3 条与 §6 第 47 行如实记录 orchestrator 误写 base path 致子进程 exit 未直接捕获，要求正式 RM 修复并直接写 `pid=`/`exit=`，不沿用 N/A。
- 台账 §2.1 末条、checkpoint `failed_attempts`、`gateA_manifest.json`（`exit=NOT_CAPTURED`）、`phase1_profile_rm.log`（`exit=NOT_CAPTURED`，mtime 恢复并标注）均原样披露；**未升格为“直接观测 exit=0”、未回填伪造值、未删除失败记录** ✓。
- 正式 RM 明确要求直捕 exit、N/A 不沿用（PS §47.3、T3 包 §9）✓。

## 5. 越界 / 伪造 / 覆盖 / 规划当执行风险

- 未发现越界：改动限白名单 4 文件 + PS 文档；无新增 kernel/state/模型/冻结产物改动。
- 未发现伪造：trace 仅实际写出才标 `torch_structured`；overhead `null`；缺失阶段保留 `unavailable`；sidecar 来自独立 correctness run（计时区间外）。
- 未发现覆盖：唯一 run_id、`gateA_`/`formal_` 前缀分离，原始产物未改写。
- 未发现把规划当执行：文档通篇 NOT AUTHORIZED，无 `formal_*` 产物，checkpoint `current_phase=ROUND3_READONLY_AUDITS`、`formal_t3=NOT_AUTHORIZED`。

## 6. 非阻塞观察（不影响 PASS，供主进程后续台账整理参考）

1. `checkpoints/seal_48h_checkpoint.json` 的 `task_status.gate_a_post_review="PENDING"` 与台账 R2「Gate A Smoke 后复审=DONE」及 PS §47 `GATE_A_PASS` 存在字面时序差；可理解为 R3 复审在进行中，建议下一轮同步为已完成以免歧义。
2. 同 checkpoint 的 `dirty_expected_files` 未列入新建的 `FORMAL_T3_APPROVAL_REQUEST.md`（以及 R1/R2 未跟踪报告）；属记账遗漏，非越权或伪造。
3. `FORMAL_T3_APPROVAL_REQUEST.md` §8 以枚举方式禁止具体实验，语义已覆盖“不得执行任何 GPU 采集”；如需零歧义可补一句概括性禁语。

以上均为措辞/记账层面，未改变安全属性、授权边界或证据真实性，不构成 `CHANGES_REQUIRED`。

## 7. 结论

**PASS** — `FORMAL_T3_APPROVAL_REQUEST.md` 与 `NEXT_PHASE_EXECUTION_TREE.md` §4、`T3_APPROVAL_PACKET.md`、Gate A 实测证据及 PS §47 一致；PLANNING ONLY / NOT AUTHORIZED 与永久边界保持；`exit=NOT_CAPTURED` 如实记录且不升格，正式 RM 要求直捕 exit；工作树无越界改动。可继续 R3 RM → EA → DA 串行审计。
