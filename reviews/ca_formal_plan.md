# CA 方案审查（A 步）— 正式 T3 归因矩阵（FORMAL_T3_RUN_PLAN.md）

- 审查对象：`FORMAL_T3_RUN_PLAN.md`（项目所有者 2026-11-30 授权；PS 复签以 §48 记录，进行中）。
- 方法：纯只读核对计划文本与现行代码/合同/台账（`scripts/profile_model_decode.py`、`scripts/analyze_profile.py`、`tests/test_profile_tool.py`、`src/models/triadic_gdn_decode.py`、`FORMAL_T3_APPROVAL_REQUEST.md`、`DATA_CONTRACT_FIELDS.md`、`T3_APPROVAL_PACKET.md`、`reviews/plan_supervisor_init.md` §47、`reviews/ca_gate_a_diff.md`、`results/end_to_end/phase1_profile_rm.log`、`checkpoints/original/config.json`）。未运行 GPU，未改任何源码/数据/其他报告；本报告为唯一写入。

## 六项审查要点判定

1. **白名单与只读标记路径 — PASS**。改动恰为 3 文件（计划 §1 L10–14），无 kernel/模型/state 语义/冻结产物改动（L16 与 §6 L49–51 一致）。`--formal` 声明复用只读阶段标记：现行 `triadic_gdn_decode.py` L48–57 `enable_stage_markers`/`_mark` 默认关（CA Gate A diff PASS 已核），`profile_model_decode.py` L162–163 仅 gate_a 时开——formal 须扩为 `if gate_a or formal`，属白名单文件内的增量分支；diff 审查须核对默认关不变、`record_function` 包裹仍只读（state 写入顺序/conv_hist/kernel 数学未动）。
2. **回滚 — PASS**。三处改动均为"新增"，不触碰 `normalize_args` 既有 gate_a/smoke 钳制分支与默认参数路径；无 `--formal` 时行为与已验证路径一致（diff 审查须逐条核对 additive-only）。前缀分离：`formal_` vs `gateA_`（L217/L339）vs `profile_`（L344），analyzer 各自 glob（`analyze_profile.py` L40/L144）互不误吸；12 个 run_id 唯一、现有目录无 `formal_*` 冲突。
3. **边界与数值稳定性 — PASS**。S=8 时 warmup=`min(2,steps)`=2 步与 8 步 profile 区分离（L172–184）；correctness run 复用 gate_a 独立分支（无 profiler、计时区间外，L192–201）；`rel_logits` 分母=two_pass、5% 阈值（`analyze_profile.py` L86–87/L108 保留）；`state_count=24` 实核（`config.json` `n_layer=24`，Gate A 实测 24）；finite 覆盖末位置 logits+每层 S/conv_hist（sidecar L281–305 + `compare_sidecars` L100–106）。
4. **编排修复 — PASS（附必修 2/3）**。`Start-Process -PassThru` → 无参 `WaitForExit()` → `$p.Refresh()` → 读 `$p.ExitCode` 是 Windows PowerShell 直捕 exit 的正确充分模式（PassThru 返回带真实句柄的 `Process`；`Refresh()` 清缓存重读 OS 状态），足以闭合 Gate A `NOT_CAPTURED` 缺口（PS §47.4 明令不得沿用）。12 次 run_id 唯一（§2 L20–25）；RM 日志 START/END/PID/exit/UTC 格式与 `DATA_CONTRACT_FIELDS.md` §5、审批申请 §6 一致。注意：超时击杀路径 `ExitCode` 为非零（-1），须如实写 `END ... exit=<n>`，不得省略。
5. **分析口径 — PASS（附必修 4）**。stage 占比以 6 个 record_function 的 device-time 和为分母（§4.2 L40），`host_dispatch_launch_gap` 为派生量不入分母——正确；不用 wall-clock 当 TPOT、不跨层级相加（L40 与审批申请 §4 L34 一致）；Amdahl 用实测 recurrent 占比并与 E7 观测 1.032653×/1.026383×（`reviews/data_analyst_e7.md` L36）对照、明示证据等级（§4.4 L42）。
6. **越界/伪造 — PASS**。缺失 stage 保留 `unavailable` 不插补（§1 L13、§6 L50）；12 次采集显式声明非独立样本、不做 bootstrap/CI（§2 L27、§6 L50）；出口仅 `DIAGNOSTIC_*` 三种（§4.5 L43）；无 speedup/TPOT/门槛翻转宣称（§1 L13、§6 L49）；固定协议（E4/tokenizer `d02ad6cb…`/BF16+FP32 state/batch=1/fp_fusion=0/seed=20261126/每 run 重置+重新 prefill）与 `T3_APPROVAL_PACKET.md` §2（L36–40）逐项一致，mode_order 按 L128 fused→two_pass、L512 two_pass→fused 正确。

## 必修项（改计划文本即可，均不动代码、不跑 GPU）

1. **`summarize_formal` 聚合范围与命名钉死**。`smoke_formal_r0` 也走 `--formal`，其产物将落在 `formal_*` 命名域；若 `summarize_formal` 按 `formal_*` glob 聚合，S=2 样本会混入 (fused, L128) 的"3 次采集"均值/稳定性。须写明排除机制（按 12 个声明 run_id 清单、或 `steps==8`/`purpose` 过滤），并钉死 stem 命名二选一：run_id 含 `formal_` 时 stem 直接用 run_id，或 stem=`formal_{短 run_id}`——避免 `formal_formal_L128_fused_r1` 双前缀（纯逻辑测试"前缀分离"须据此可断言）。
2. **abort 条件补回「冻结 hash 变化」**。`FORMAL_T3_APPROVAL_REQUEST.md` §6 L47 与 round3/round4 RM 复核均把"冻结 hash 变化"列入中止条件；计划 §3 L34 的阈值清单遗漏此项，构成 RM 前置削弱（PS §47.3.2 前置要求完整 RM 不得削弱）。须补回（含 E2/E8 冻结产物与 Gate A 原始产物 hash 前后比对）。
3. **RM 日志追加写**。`results/end_to_end/phase1_profile_rm.log` 现存 Gate A 原始记录（含 `exit=NOT_CAPTURED`，PS §47 证据清单引用），计划 §3 L33 复用同一路径但未声明写入模式；orchestrator 若以截断模式打开即覆盖 Gate A 原始产物，违反计划 §6 自身禁令与 `DATA_CONTRACT_FIELDS.md` §4"只追加不覆盖"。须明确 UTF-8 追加不截断，或另立 `formal_t3_rm.log` 并在合同登记。
4. **Amdahl 方向标注修正**。§4.4 L42 "预测 fused/two_pass device 总量比 ≈ 1/(r/1.809+(1−r))" 标签与公式互为倒数：`1/(r/1.809+(1−r))` 是**two_pass/fused 加速比**（≥1，与 E7 1.032653×/1.026383× 同向可比），而字面"fused/two_pass 总量比"= `r/1.809+(1−r)`（<1）。须改写为"预测 two_pass/fused（加速）比 = 1/(r/1.809+(1−r))"或等价表述，防止实现/EA 对照方向反转。

## 非必修提示（实现与 CA diff 审查时核对）

- `--formal` 分支须 additive：无 `--formal` 时 `normalize_args`/stem/marker/purpose 路径与已验证行为逐条一致；markers 仅 gate_a/formal 开、默认关。
- correctness run 复用 gate_a 独立分支（计时外、无 profiler），sidecar `final_logits` 为末位置完整词表；`instrumentation_overhead_us` 维持 null+note 不编造。
- `rel_logits>5%` 中止判定的配对时机（建议 fused r1 ↔ two_pass r1 或逐对）应在 EA 签署命令时写明——顺序上 two_pass 在 fused 之后，配对须跨 run。
- meta 建议用独立 `schema_version`（如 `formal_t3_v1`），与 `gate_a_v1` 区分（非阻塞，glob+purpose 已可区分）。
- 超时（>10 min）击杀路径的 END 行仍须写 `exit=<非零>`，不得留空或写 NOT_CAPTURED。

## 结论

**PLAN CHANGES REQUIRED** — 计划的授权范围、只读标记复用、回滚、边界条件、直捕 exit 模式与分析口径框架全部合格；但上述必修 1–4 项（聚合排除 Smoke+命名钉死、补回冻结 hash 中止条件、RM 日志追加写、Amdahl 方向标注）须先行修订计划文本后再进入实现。均为纯文档级修订，不动代码、不跑 GPU；修毕可直接交 CA 复核后放行实现。

---

## 复审（B 步）— 4 项必修闭环判定（2026-11-30，只读，未跑 GPU）

对象：修订版 `FORMAL_T3_RUN_PLAN.md`（§2/§3/§4 就地更新；其余内容未动，与本 CA A 步核对范围一致）。逐项判定：

1. **必修1 — 未完全闭环（残留矛盾）**。已闭合部分：§2 L28 stem=`formal_<run_id>`、run_id 禁以 `formal_` 开头（12 个矩阵 run_id `L128_fused_r1..r3` 等均合规、唯一、与 `gateA_`/`profile_` 分离）；§2 行 0 `smoke_r0` + `smoke:true` + 不进任何聚合；§2 L29 `summarize_formal` 钉死排除 `smoke==true` 且仅聚合 r1–r3（排除改为字段制，不依赖 run_id 拼写，比原方案更稳）。**残留：§3 L39 仍写旧 run_id `smoke_formal_r0`**，与 §2 行 0（`smoke_r0`）及 §2 L28 示例（`formal_smoke_r0_meta.json`）直接矛盾——EA 签署 Smoke 命令、RM 日志 `run=` 字段与产物名将偏离 §2 矩阵权威清单，须一行同步为 `smoke_r0`。
2. **必修2 — 闭环 ✓**。§3 L38 阈值补回「冻结文件 hash 变化」，与 `FORMAL_T3_APPROVAL_REQUEST.md` §6 / round3/round4 RM 前置一致，不再削弱。
3. **必修3 — 闭环 ✓**。§3 L37 声明 append-only、明示现存 Gate A 原始 `NOT_CAPTURED` 记录属原始产物、禁止截断/覆盖。（非阻塞：该行括号未闭合，纯排版，可顺手修。）
4. **必修4 — 闭环 ✓**。§4 L46 方向写死为「fused 相对 two_pass 的 device 总量加速比 = two_pass 总时间 ÷ fused 总时间，>1 表示 fused 更快，与 E7 口径同向」= `1/(r/1.809+(1−r))`，并附「不得把该比值写成 two_pass/fused 延迟比」禁令；标签与公式不再互为倒数，与 E7 1.032653×/1.026383× 同向可比。

非阻塞提示：`smoke:true` 的写入机制（`--formal` 工具内新增相应标记参数）须落在白名单 3 文件内并在纯逻辑测试覆盖（白名单按文件计，不越界）；实现/diff 审查沿用 A 步核对清单（markers 仅 gate_a/formal 开、默认关；correctness 计时外；`instrumentation_overhead_us` 维持 null+note；超时击杀路径 END 仍写 `exit=<非零>`）。

## 复审结论

**PLAN CHANGES REQUIRED（仅剩 1 项）** — 必修2/3/4 全部闭环；必修1 的机制与命名规则已钉死，唯 §3 L39 残留旧 `smoke_formal_r0` 与 §2 行 0 `smoke_r0` 矛盾，一行同步（以 §2 矩阵为准）即可闭环。该行修订后无需重走完整 A 步，CA 快速确认即可放行实现。

---

## 终审（C 步）— 最后 1 处必修闭环判定（2026-11-30，只读，未跑 GPU）

- **闭环确认**：§3 L39 已改为 "run_id `smoke_r0`"，与 §2 行 0（`smoke_r0`）及 §2 L28 示例（`formal_smoke_r0_meta.json`）逐字一致，Smoke run_id 唯一权威来源恢复为 §2 矩阵；§3 L37 括号已闭合（排版非阻塞项一并清除）。
- **四项必修全部闭环**：①聚合范围与命名（stem=`formal_<run_id>`、run_id 禁 `formal_` 前缀、`smoke:true` 字段制排除、仅聚合 r1–r3）②冻结文件 hash 变化补回中止条件 ③RM 日志 append-only ④Amdahl 方向写死（two_pass÷fused、>1=fused 更快、与 E7 同向、禁写延迟比）。
- **实施要求登记**："`smoke:true` 写入机制须留白名单文件内并加测试"（`profile_model_decode.py` 增加 smoke 字段 + 纯逻辑测试断言，仍属 §1 三文件白名单）与 A 步核对清单（markers 仅 gate_a/formal 开且默认关、无 `--formal` 行为与已验证路径一致、correctness 计时外、`rel_logits` 分母 two_pass/5%、state_count=24、finite 覆盖 logits/每层 S/conv_hist、`instrumentation_overhead_us` null+note、超时击杀 END 写 `exit=<非零>`）一并转为 **CA 实际 diff 审查的核对项**。
- 永久边界确认：本 PASS 仅授权按 §5 审计闭环实施正式 T3 归因矩阵（12 次 + smoke），不构成 speedup/TPOT/系统门槛翻转/瓶颈结论，不解禁 E2/E8/框架/CUDA Graph。

## 终审结论

**PLAN PASS（允许实施）** — `FORMAL_T3_RUN_PLAN.md` 四项必修全部闭环，方案与授权范围、只读标记路径、回滚、边界条件、直捕 exit 编排、分析口径、防伪造边界全部合格；后续按 §5 闭环执行：实现+逻辑测试 → CA 实际 diff（对照本报告核对清单）→ EA 签署 → Smoke → 全矩阵。
