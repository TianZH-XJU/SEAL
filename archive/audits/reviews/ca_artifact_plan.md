# CA 方案审计 — Artifact 打包计划（`ARTIFACT_PACKAGING_PLAN.md`）

- 角色/顺序：SEAL 主循环 Code Auditor（CA）。日期：2026-12-01（UTC+08:00）。
- 对象：`ARTIFACT_PACKAGING_PLAN.md`（唯一 untracked 工作树对象，`git status` 实核仅此一件）；拟新增 `ARTIFACT_PACKAGE.md`、`triadic-gdn-inference/results/ENVIRONMENT_FINGERPRINT.json`、`triadic-gdn-inference/results/DATA_TABLE_INDEX.json`、`triadic-gdn-inference/scripts/artifact_index.py` + 测试。
- 方法：纯只读取证（read/grep/glob/`git status/rev-parse`/`Get-Content`/`Get-ChildItem`）。未运行 GPU、未改源码/数据/其他报告；唯一写入 = 本文件。基线 `git rev-parse HEAD` = `10864fe894a8154b53cb39c2bba6f07f41c09e81`（OPT-4 收口提交之后，与评审者指示的"最后两项之一"位置一致）。
- 结论（先行）：**PLAN PASS**，附 4 项必修（实现/编写期闭环，均不构成方案返工）。

---

## 1. copy-only 性质 — PASS（实测核验）

- **目标文件零冲突**：全仓递归实列 `ARTIFACT_PACKAGE.md` / `ENVIRONMENT_FINGERPRINT.json` / `DATA_TABLE_INDEX.json` / `artifact_index.py` **均不存在**（`Get-ChildItem -Recurse -Include` 0 命中）；`triadic-gdn-inference/results/` 根目录现有文件全部为 `*.log`，无任何根级 JSON → 两个新 JSON 为纯新增，不覆盖任何 `results/` 既有产物 ✓。
- **冻结清单不触碰**：`logs/48h/frozen_before_opt3_full21.txt`（21 项）与 `frozen_before_opt4_full22.txt`（+`e14_kernel_census.json`，SHA256 `EEC5B7ED…` 与 PS §52 预登记逐字一致）逐项核对，均不含计划新增路径；`results/manifests/environment_manifest.json` 亦不在冻结清单，但红线"不覆盖任何 results/ 文件"使"另建新指纹文件"而非改既有 manifest 成为正确选择 ✓。
- **零重跑**：执行步骤仅 ①环境指纹实采（版本/driver 只读查询）②索引脚本（glob + JSON 元数据抽取，读既有产物）③文档编写 ④五角色审计——无任何实验/benchmark/质量评测重跑 ✓。索引脚本性质与 E14 先例 `analyze_formal_traces.py` 同构（stdlib 解析既有 JSON → 唯一新输出文件）。
- **计划表内计数逐项实核全中**：`e14_kernel_census.json` 4 config ✓；`opt3_*.json` 恰 **9** 份 ✓；`opt4_*.json` 恰 **3** 份 ✓；Gate A `2+1`（fused_r1 + two_pass_r1 trace + `gateA_summary.json`）✓；formal **12+1**（`formal_*_meta.json` 恰 13，含 `formal_smoke_r0b`）✓；correctness snapshot **3 处** = `phase1_correctness_state_snapshot.json` + `decode_check_L128/L512_S16_corrected.json`（`*correct*.json` 实列恰 3）✓。机器可读性锚实核：四类产物均含 `schema_version`（`e14_kernel_census_v1`/`opt3_launch_gap_v1`/`opt4_gemv_microbench_v1`/`gate_a_summary_v1`）与裁决字段（`verdict_joint`/`per_family_verdict` 等）✓。

## 2. 新脚本白名单与既有模式一致性 — PASS

- `scripts/` 现有 21 项实列**无** `artifact_index.py`，确为新增 ✓。近三次闭环（E14→`analyze_formal_traces.py`、OPT-3→`launch_gap_probe.py`、OPT-4→`gemv_microbench.py`）均采用"新增 1 个 scripts/ 文件 + `tests/test_profile_tool.py` 纯追加 + 五角色链"模式；本计划"新脚本 + 测试"与之同构 ✓。
- 残留（并入必修①）：计划只写"+ 测试"未钉死测试文件路径。按先例应显式白名单化：**`triadic-gdn-inference/tests/test_profile_tool.py` 纯追加**（首选，E14/OPT-3/OPT-4 三连先例），否则单独点名新建测试文件；不得留开放式"测试"措辞供执行期漂移。
- 索引脚本红线建议（并入必修②，先例= `gemv_microbench.py` 拒覆盖 + `analyze_formal_traces.py` 唯一写路径）：唯一写路径 = `DATA_TABLE_INDEX.json`，目标已存在则拒覆盖退出（非零 exit）；全树只读 glob，不复制数据本体（与计划"只读索引不复制数据"一致 ✓）。

## 3. ENVIRONMENT_FINGERPRINT 纯读与脱敏 — PASS（附必修③）

- 先例锚：`scripts/create_env_manifest.py` → `results/manifests/environment_manifest.json`（2026-11-25 实采），字段 = OS/python/torch/CUDA/GPU 名/capability/triton/fp_fusion/git_head/fla_commit，**无用户名、无绝对路径、无 hostname、无环境变量整包 dump**——计划所述采集面（torch/CUDA 驱动/GPU 名/TRITON/fp_fusion）不超出该先例 ✓。
- 必修③（脱敏与口径三条）：
  1. **显式脱敏条款落文**：只采集枚举字段；禁录绝对路径（含 `C:\Users\*`、仓库盘符外路径）、用户名、hostname、HOME/USERPROFILE 及任何非枚举环境变量；
  2. **与既有 manifest 的关系写明**：新指纹为 2026-12-01 现时快照，`ARTIFACT_PACKAGE.md` 须并列引用 `results/manifests/environment_manifest.json` 并声明两者异同（torch/triton/CUDA/GPU 应逐值一致，差异如实标注），避免仓内出现两份无互指的环境记录；
  3. **"无 GPU"措辞限定**：`torch.cuda`/`nvidia-smi` 取 GPU 名与驱动属**驱动/环境查询**（先例 `create_env_manifest.py` 与 RM 各轮 `nvidia-smi` 只读判定均已在链），不跑任何 kernel/benchmark；计划头部"无 GPU"应改写为"无 GPU 实验/计算，仅驱动与环境只读查询"，避免与实采动作自相矛盾被后续审计扣分。

## 4. 复现命令序列与实际执行一致性 — PASS（附必修④-Gate A 口径）

计划序列 `逻辑测试→Gate A→正式 T3→E14 census→OPT-3→OPT-4→分析脚本` 六段**全部为已实际执行且留痕**的命令，逐段锚点实核：

| 段 | 实际命令（已执行） | 留痕 |
|---|---|---|
| 逻辑测试 | `python -m pytest -q tests/test_profile_tool.py`（9→22→25 passed 随链演进） | `reviews/gate_a_execution_record.md:29`、`ca_opt3_diff.md`（22 passed 复跑）、`ca_opt4_diff.md`（25 passed） |
| Gate A | `scripts/profile_model_decode.py --gate-a --run-id fused_r1/two_pass_r1`（L64/S2） | `logs/48h/gateA_*.out.log`、`gateA_summary.out.log`、`gateA_compare.out.log`、SEAL_48H_LEDGER §2.1 |
| 正式 T3 | `profile_model_decode.py --formal` 12 runs + `formal_smoke_r0b` + `analyze_profile.py summarize_formal` | `logs/48h/formal_*.out.log`、`formal_t3_analyze.log`、`formal_cmp_L128/L512.log`、EXPERIMENT_LOG E13 |
| E14 census | `scripts/analyze_formal_traces.py`（~2.8s、exit=0、解析 8 份 r1/r2 trace、r3 统一排除） | `logs/48h/e14_census.log`、`e14_kernel_census.json`、EXPERIMENT_LOG E14 |
| OPT-3 | `scripts/launch_gap_probe.py` 9 次 + `--compare-final-hash` 4 对 determinism | `logs/48h/opt3_*.out.log`、9 份 `opt3_*.json` |
| OPT-4 | `scripts/gemv_microbench.py` 3 次（smoke + r1/r2 full） | `logs/48h/opt4_*.out.log`、3 份 `opt4_*.json` |

- 预期输出与已裁定值一致：formal/OPT-3/OPT-4 exit=0 直捕、finite、`state_count=24`、`LAUNCH_BOUND_CONFIRMED_JOINT` 8/8、OPT-4 双分支（r1 SUB_ROOFLINE 0.5683 / r2 MEMORY_BOUND 0.6253）均取自 EA/DA 已裁定口径 ✓；依赖顺序（E14 解析 formal trace → 须后置于正式 T3）成立 ✓。
- **必修④（如实口径，防伪造风险）**：Gate A 的 exit code 为 **`NOT_CAPTURED`**（orchestrator 路径写错，按 mtime+时长恢复并如实登记，R2 RM/EA 判不影响结论；SEAL_48H_LEDGER §2.1 明文）。`ARTIFACT_PACKAGE.md` 的"预期输出核对点"**不得对 Gate A 套写 exit=0**，须逐段复述已裁定记录（Gate A = exit NOT_CAPTURED + finite/state=24 + rel_logits=0.0 + correctness_pass=true）；且"分析脚本"在史实上按段交错（gateA_compare/summary、formal_t3_analyze、formal_cmp），应按段随各命令并列、不得虚构单一收尾步骤。每条命令须附其 log/JSON 证据指针（"全部引用既有文件路径与已裁定数值"已承诺 ✓，按此落实即可）。

## 5. 审计链索引覆盖 — PASS（附必修⑤：枚举与不对称如实行）

- 要求覆盖的各轮**在盘报告全部存在**（本节实列逐一核实）：
  - **R1-R5**：`reviews/round{1..5}_{ca,rm,ea,da}.md` 四角色×5 全存在（另有 round6 = ACL 差距文档轮，评审清单未列，建议收录或明注排除——它产出的 `ACL_PAPER_GAP_ANALYSIS.md` 正是本打包要闭合的差距表载体）；
  - **Gate A**：`ca_gate_a_diff.md`、`ea_gate_a_signoff.md`、`gate_a_execution_record.md` + R1/R2 四审计 + PS §46/§47；
  - **正式 T3**：`ca_formal_plan/diff/post.md`、`ea_formal_signoff/smoke/results.md`、`rm_formal_post.md`、`da_formal_verdict.md`、`plan_next_steps.md` + PS §48/§49；
  - **E14**：`ca_e14_plan/diff.md`、`ea_e14_results.md`、`rm_e14.md`、`da_e14_verdict.md`、`plan_e14_closure.md` + PS §50；
  - **OPT-3**：`ca_opt3_plan/diff.md`、`ea_opt3_signoff/smoke/results.md`、`da_opt3_verdict.md`、`plan_opt3_closure.md` + PS §51；
  - **OPT-4**：`ca_opt4_plan/diff.md`、`ea_opt4_signoff/results.md`、`da_opt4_verdict.md`、`plan_opt4_closure.md` + PS §52；
  - **文献**：`ca/rm/ea_literature.md`、`da_literature_verdict.md`，Plan 角色 = `plan_paper_draft.md`（台账 §7 口径）；
  - **论文草稿**：`ca/rm/ea_paper_draft.md`、`da_paper_draft_verdict.md`、`plan_paper_v03.md`（+`plan_paper_draft.md`）；
  - **PS §41-§52**：`plan_supervisor_init.md` 章节实列 §41（Phase 1 授权）→ §52（OPT-4 授权）连续齐全 ✓。
- **必修⑤**：计划仅写"per-阶段五角色报告路径表"未枚举阶段。须落文钉死两件事——
  1. **枚举全覆盖清单**（上列 R1-R5、Gate A、正式 T3、E14、OPT-3、OPT-4、文献、论文草稿、PS §41-§52；round6 收录或明注排除）；
  2. **不对称行如实呈现，禁造齐整假象**：OPT-3/OPT-4 **无独立 `rm_opt3.md`/`rm_opt4.md`**——RM 证据 = `results/end_to_end/phase1_profile_rm.log` opt3/opt4 段（9/9、3/3 直捕 exit=0、冻结 21//22）+ 台账 §9/§10 审计行；OPT-4 **无独立 EA smoke 报告**（链 = SIGN_OFF → `OPT4_VERDICT_STAND`）；文献轮 Plan 角色 = `plan_paper_draft.md`。表格对应单元格写实际证据指针或"N/A+理由"，不得虚构统一五文件行。

## 6. 越界/伪造风险评估 — LOW

- 红线声明完备：不改冻结 22 项、不覆盖 `results/`、无 speedup/门槛宣称、单模型/单 GPU 局限保持、OPT-1/2 旁挂 ✓（与 `checkpoints/seal_48h_checkpoint.json` 永久边界及 PS §52.2 永久边界条款一致）。
- 计划表内 6 组计数与命令序列全部经实测核实为真（§1/§4），无虚构命令、无虚构数值。
- 三个执行期钉子（防走样）：①`ARTIFACT_PACKAGE.md` 中一切计数/数值**由 `DATA_TABLE_INDEX.json` 生成或与之逐值核对**，不得手抄漂移；②索引脚本拒覆盖 + 唯一写路径（§2）；③Gate A exit 口径如实（§4 必修④）。

## 必修清单（执行前落文/执行期闭环）

1. **测试文件白名单点名**：`triadic-gdn-inference/tests/test_profile_tool.py` 纯追加（或显式点名的新测试文件），消除"+ 测试"开放式措辞。
2. **索引脚本写路径钉死**：唯一写 = `DATA_TABLE_INDEX.json`，已存在即拒覆盖非零退出；全树只读 glob、不复制数据本体。
3. **指纹脱敏三条**：枚举字段-only（禁绝对路径/用户名/hostname/非枚举环境变量）+ 与 `results/manifests/environment_manifest.json` 并列互指（异同如实标注）+ "无 GPU"改写为"无 GPU 实验/计算，仅驱动与环境只读查询"。
4. **Gate A 如实口径 + 审计链枚举**：Gate A 复现核对点写 `exit=NOT_CAPTURED`（恢复与裁定过程如实），分析命令按段并列；审计链表枚举 §5 全清单，OPT-3/4 的 RM 行与 OPT-4 的 EA smoke 行按实际证据指针/N/A+理由如实呈现（含 round6 收录或明注排除）。

## 结论

**PLAN PASS** — copy-only 性质、白名单模式、复现序列、计数与审计链覆盖经实测全部成立；4 项必修为实现/编写期可闭环的规格补丁，不构成方案返工。落文闭环后按计划 §2 步骤执行（全 CPU、零重跑、零覆盖），跑后走五角色 diff/结果审计。
