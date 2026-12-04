# EA 执行前签署 — 正式 T3 归因矩阵（12 次 + Smoke）

- 角色/性质：SEAL 主循环 Experiment Results Auditor（EA）。**执行前签署（授权执行）**，非事后结果判定；实测门槛须在执行后由 EA/RM/DA 复核，本签署不替代事后判定。
- 只读声明：本轮仅用只读核对（read/grep/glob/git 只读命令）+ 一次纯逻辑测试复跑 `python -m pytest -q tests/test_profile_tool.py`（CPU-only，无 GPU、不改源码/数据/其他报告）；**唯一写入即本文件**。
- 授权链实核：用户 P0（2026-11-30「严禁等审批」）→ PS §48.1 **FORMAL_T3_AUTHORIZED**（`reviews/plan_supervisor_init.md` L1101 实读，§48.2 边界/§48.3 强制前置/§48.4 exit 直捕/§48.5 永久边界逐条在位）→ CA 方案 A/B/C 步 **PLAN PASS**（`reviews/ca_formal_plan.md`，四项必修全部闭环）→ CA 实际 diff **DIFF PASS**（`reviews/ca_formal_diff.md`，白名单 3 文件 additive）→ 逻辑测试 **13 passed，本 EA 亲测复现 13 passed in 21.75s**（与 CA 报告 21.59s 一致；pycache 已被 .gitignore 覆盖，零树污染）。
- 基线实核：HEAD=`3b7c54f107586d6cbfaccdf5e41712167661305b`；dirty 集与 CA diff 报告一致（白名单 3 文件 modified + 台账/PS 记录 2 处 modified + 未跟踪计划/审查文件）；`results/end_to_end/` 现存**零 `formal_*` 产物**（EA 实查目录 28 项），12 个 run_id 与 Gate A/T2 产物命名域互斥、不覆盖。

## 1. 拟执行逐项核对（任务清单 → 代码/计划/合同证据）

| 核对项 | 证据与判定 |
|---|---|
| 样本性质（3 次=稳定性非独立、无 bootstrap/CI） | **PASS**。`summarize_formal` 仅 mean/min/max/`spread_pct`（analyze L162–168），summary note 明示「NOT independent TPOT samples; no bootstrap/CI/speedup claim」（L207–210）；meta `independent:false`（profile L293）、`purpose=formal_t3_diagnostic`（L294–295）；seed=20261126 代码内固定（L184）→ 同 L 各 run 同 prompt/tokens，r1–r3 为同输入重复，与「非独立」声明自洽；计划 §2 L31/§6、§48.3.3 同口径。 |
| 同协议固定 | **PASS**。E4 checkpoint（meta `checkpoint_sha256` 实算落盘）、tokenizer `d02ad6cb…`（meta `tokenizer_revision`）、BF16 权重/FP32 state（bridge；Gate A 已验）、batch=1、`TRITON_DEFAULT_FP_FUSION=0` 由 `load_model` L106–107 强制校验（未设即 RuntimeError=非零退出，不会静默污染）、每 run 独立进程 + `reset_states()` + 重新 prefill（L180/L190–191/L216–221，correctness run 计时外重置再 prefill）。 |
| run_id / 顺序 / 前缀 | **PASS**。smoke=`smoke_r0`（计划 §2 行 0 权威；CA diff 非阻塞观察 1 的拼写分歧由本签署钉死：**以 §2 矩阵 `smoke_r0` 为准**，§48.3.1 中 `smoke_formal_r0` 为陈旧引用，RM 日志 `run=` 须写 `smoke_r0`）；1–3 `L128_fused_r1..r3` → 4–6 `L128_two_pass_r1..r3` → 7–9 `L512_two_pass_r1..r3` → 10–12 `L512_fused_r1..r3` 与计划 §2 及 T3_APPROVAL_PACKET §2 顺序（L128 fused→two_pass；L512 two_pass→fused）逐项一致；12 个 run_id 均不以 `formal_` 开头（`build_stem` L61–67 拒绝双前缀，测试 L117–126 断言）；`--mode-order` 按 L 全序列（L128=`fused,two_pass`，L512=`two_pass,fused`）写入各 meta。 |
| `--formal` 语义与 smoke 命令 | **PASS**。`normalize_args` formal 分支不钳制 L/S（L58；测试 L110 断言 (512,8) 保持）；`--formal --smoke-run --length 128 --steps 2` → (128,2) 原样生效，meta/sidecar 落 `"smoke": true`（L274/L317）；**注意命令用 `--smoke-run` 而非 `--smoke`**（`--smoke --formal` 互斥直接报错，L52–53；测试 L111–112）——任务命令正确。 |
| exit 直捕 | **PASS（附条件 C3）**。`Start-Process -PassThru` → `WaitForExit()` → `$p.Refresh()` → `$p.ExitCode` 与 §48.4、DATA_CONTRACT_FIELDS L22/L51（「必须直接捕获，不得写 NOT_CAPTURED」）、Gate A 缺口处置一致；NOT_CAPTURED 禁沿用。 |
| RM 阈值 | **PASS**。单次 >10 min、总窗口 >40 min、显存 >3600 MiB、非零退出、OOM、Traceback、非有限、state≠24、rel_logits>5%、trace 双丢、冻结 hash 变化 → 中止并保存现场：与计划 §3 L38、§48.3.2、checkpoint `abort_conditions` 逐项一致。总窗口钉死为 **run 1 START → run 12 END**（smoke 不计入 40 min 窗口，但受单次 >10 min 约束；依 `reviews/rm_t3_packet.md` §3-c 定义）。 |
| Amdahl 方向契约 | **PASS**。`amdahl_predicted(r)=1/(r/1.809+(1−r))`（analyze L18–26），r=**two_pass** recurrent share，输出键名 `amdahl_predicted_fused_speedup`，>1=fused 更快，与 E7 1.032653/1.026383（`e7_recomputed_stats.json` 逐位、checkpoint `permanent_boundary` 同值）同向；docstring 明令禁倒数；测试 L129–136 断言 r=1→1.809、r=0→1.0、单调、域校验；计划 §4 L46 方向写死与 CA diff 第 4 项三方一致。 |
| smoke 不入聚合 | **PASS**。字段制排除 `if d.get("smoke"): continue`（analyze L146–147，不依赖 run_id 拼写）；meta `smoke:true`（profile L274）；测试 L139–156 用含 `smoke_r0` 的玩具数据断言 `n_runs==2` 且不入 `run_ids`；`formal_t3_summary.json` 为新名不覆盖任何既有产物；smoke sidecar 亦不得进入 correctness compare（沿 Gate A「sidecar 规模不混用」规则）。 |
| 出口仅 DIAGNOSTIC_* | **PASS**。三种出口（计划 §4.5 / §48.3.3）；`summarize_formal` 输出为数据产物（schema `formal_t3_summary_v1`），判定性出口只能是 `DIAGNOSTIC_COMPLETE_WITH_MECHANISM` / `DIAGNOSTIC_NO_SINGLE_DOMINANT_STAGE` / `DIAGNOSTIC_INCONCLUSIVE`。 |
| 无 speedup/TPOT/门槛翻转宣称 | **PASS**。代码注释/summary note/计划 §1 L13/§6 全一致；`instrumentation_overhead_us` 维持 null+note（L291–292）不编造；缺失 stage 保持 `unavailable` 不插补（analyze L162–163/L177）。 |
| 永久边界不变 | **PASS**。§48.5 逐项：1.809× 与 1.03×（1.032653/1.026383）并列、系统 FAIL/NO-GO、Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 冻结、质量非劣未证、LAMBADA/RULER 未评测、已读全文=0；T3 任一出口不得翻转任何一项。 |
| T4/T5/T6 不在本授权 | **PASS**。§48.2.2：T4 paired TPOT、T5/T6、benchmark/TPOT/质量全量重跑、bootstrap/CI、kernel/state 数学、框架/E2E8/CUDA Graph 均须单独审批；T3 出口为 INCONCLUSIVE / NO_SINGLE_DOMINANT_STAGE 时下一步计划须先落盘重新审批，不得自动扩围。 |

## 2. 两项关键强制条件（K1/K2，缺一不得开跑）

- **K1（`--compare` 输出重定向，防覆盖 Gate A 原始产物）**：`analyze_profile.py` `--compare` 分支硬编码写 `args.root/phase1_correctness_state_snapshot.json`（L223–224），默认 root=`results/end_to_end`。EA 实查该文件为 **Gate A 原始 correctness 产物**（fused_r1/two_pass_r1、rel_logits=0.0、`gate_a_correctness_v1`）——若以默认 root 跑正式 compare 将**直接覆盖它**，违反计划 §6「不得覆盖 Gate A/E7 原始产物」与 T3 包 §6/§7 命名分离，并触发「冻结 hash 变化」中止条件，属自我矛盾执行。**钉死**：两 config 的 compare 必须分别以 `--root results/end_to_end/formal_cmp_L128` 与 `--root results/end_to_end/formal_cmp_L512` 指向全新子目录（目录级 `formal_` 分离、互不覆盖、不动任何既有文件；代码零改动，属 EA 签署命令权限内）。**以默认 root 调用 `--compare` 一律禁止。**
- **K2（§48.2.3 固定基线提交）**：EA 实查 `FORMAL_T3_RUN_PLAN.md` 仍为**未跟踪**状态，而 §48.2.3 要求「计划与本裁定提交固定基线后执行」（CA diff 非阻塞观察 4 亦登记「提交动作在流程内」）。**钉死**：Smoke 开跑前完成提交——至少计划文件 + §48 复签/台账授权登记（建议连同白名单 3 文件一并提交，使各 meta `baseline_commit` 精确指向被执行代码）；执行记录登记提交后 HEAD 与 dirty 清单；全部 13 个 meta 的 `baseline_commit` 必须一致。

## 3. 其余执行条件（C1–C8，须执行方满足，不改动命令语义）

- **C1**：每个 python 子进程启动前显式 `$env:TRITON_DEFAULT_FP_FUSION='0'`（脚本 L106–107 自带校验，未设即失败，不得以任何方式绕过）。
- **C2**：所有 stdout 重定向 UTF-8（`Out-File -Encoding utf8`/`Tee-Object`，防 PowerShell 5.1 默认 UTF-16）；RM 日志 `results/end_to_end/phase1_profile_rm.log` **追加写、禁止截断/覆盖**（现存 Gate A `NOT_CAPTURED` 原始记录属原始产物，原样保留）；格式 `START <mode> L<L> run=<run_id> pid=<pid> <iso8601>` / `END ... exit=<n> ...`，`run=` 用唯一 run_id。
- **C3**：**全部 16 条命令**（smoke + 12 矩阵 + 1×`--formal` + 2×`--compare`）均以 Start-Process -PassThru → WaitForExit() → Refresh() → 直捕 ExitCode；超时（>10 min）击杀路径 END 行仍写实际非零 exit（如 -1），禁 NOT_CAPTURED/留空；任一 run exit 未直捕即按阈值中止保存现场。
- **C4**：correctness 配对与时机钉死（沿 CA 方案非必修提示 3 的「EA 签署命令时写明」）：**fused_r1 ↔ two_pass_r1 逐 config 跨 run 配对**；L128 于 run 6 后立即执行 compare，L512 于 run 10 后（two_pass_r1=run 7、fused_r1=run 10 齐后）立即执行；`rel_logits>5%` 或 `correctness_pass=false` → 立即中止保存现场；分母=two_pass 末位置完整词表 logits、5% 阈值、`state_count==24`（`compare_sidecars` 逻辑 CA 签署零改动）。
- **C5**：Smoke 门槛照任务清单逐项判定：exit=0（直捕）、`stage_status=available`、`missing_stages=[]`、`finite=true`、`state_count=24`、trace **实际存在且可解析**（chrome→`formal_smoke_r0.trace.json`；structured 回退→`formal_smoke_r0_events.json` 且 `trace.events_path` 指向它；`active=unavailable` 或双丢即中止）、`peak_memory_mb_profile<3600 MiB`（load/profile 分列不混算）、无 OOM/Traceback。任一未过 → 修复后**从 CA 重新开始**（不得就地重跑同 run_id）。
- **C6**：smoke→矩阵硬门（§48.3.1 次序门）：矩阵第 1 run 启动前须 smoke 过 C5 门槛 **且完成 EA Smoke 复审**（循环内 EA 动作，非用户审批）；不得倒序、不得沿用 Gate A 签字、不得代签。
- **C7**：冻结 hash 前后比对：开跑前快照并跑后复比——R6 RM §4 八项（`T3_APPROVAL_PACKET.md`、`NEXT_PHASE_EXECUTION_TREE.md`、`model.safetensors`、`e7_recomputed_stats.json`、`two_pass_frozen_E3.json`、`fused_bv16_w8_profile.json`、`decode_check_L128_S16.json`、`decode_check_L512_S16.json`）+ Gate A 12 项（9×`gateA_*`+`gateA_manifest.json`+`phase1_correctness_state_snapshot.json`）；**`phase1_profile_rm.log` 以「Gate A 原始记录字节前缀完整保留 + 无截断」替代全文件 hash**（追加写按设计变更，不得误判为冻结破坏）。任一变化 → 中止保存现场。
- **C8**：跑后元数据一致性核对：13 个 meta 的 `seed=20261126`、`fp_fusion="0"`、`checkpoint_sha256`、`baseline_commit` 全等；同 L 各 run `token_hash` 全等；`mode_order` 与 L 匹配；GPU 开跑前空闲核验（nvidia-smi）与跑后无残留进程核查；`prompt_hash`/`reset_prefill_confirmed` 无独立字段——以同 seed 确定性 + 代码内 reset+prefill 为据，在执行记录中说明（沿 Gate A 签署 C3 口径）。

## 4. 已知非阻塞事项（登记，不构成 CHANGES_REQUIRED）

1. CA diff 非阻塞观察 2：`_write_events` fallback 载荷 `SCHEMA_VERSION=gate_a_v1` 与常量 note 未随 formal 分化——仅在 chrome 导出失败降级时出现在 `formal_*_events.json`，主产物 purpose/formal 字段已正确区分；主路径用 chrome，如发生降级须在执行记录披露 schema 复用。
2. CA diff 非阻塞观察 3：checkpoint `logic_tests:"9 passed"` 为 Gate A 时点值，13 的更新随本轮台账刷新补记（流程内动作）。
3. Kineto USDT 引起的 PowerShell `NativeCommandError` 为信息项不算失败（T3 包 §9），但 exit 仍须直捕。
4. `analyze_profile.py --formal` 的聚合 glob 为 `formal_*_meta.json` 非递归，K1 的 `formal_cmp_*` 子目录不会被吸入聚合（EA 复核 glob 语义）。

## 5. 授权边界（永久有效）

本签署仅授权：smoke_r0 + §2 十二次矩阵（`--formal` 路径）+ `--formal` 聚合分析与逐 config `--compare` correctness 判定（CPU 层），且以上述 K1/K2/C1–C8 为硬性条件。**明确不授权**：T4 paired TPOT、T5/T6 优化与复测、benchmark/TPOT/质量评测、bootstrap/CI、kernel/模型/state 数学改动、框架/E2E8/CUDA Graph 解禁、系统门槛翻转；修复性重跑须重回 CA→EA 链；永久边界（§48.5）不变。本签署不构成任何 speedup/瓶颈/TPOT 结论。

## 6. 结论

**SIGN_OFF（执行前签署，附 K1/K2 + C1–C8 强制条件）** — 授权链完整（P0 + §48.1 + CA PLAN PASS + CA DIFF PASS + 13 passed 亲测复现）；拟执行与计划 §2/§3/§4、T3_APPROVAL_PACKET §2/§6/§8/§9、数据合同逐项吻合；样本性质/同协议/run_id 顺序/exit 直捕/RM 阈值/Amdahl 方向/smoke 排除/DIAGNOSTIC 出口/无 speedup 宣称/永久边界/T4-T6 排除全部 PASS；两项关键缺口（`--compare` 默认 root 将覆盖 Gate A 原始 correctness 产物、§48.2.3 基线提交未完成）已由 K1/K2 在命令/流程层钉死，无需代码改动、无需重走 CA。执行后实测门槛由 EA/RM/DA 复核判定。
