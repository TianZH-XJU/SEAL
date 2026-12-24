# CA 实际 diff 审查（C 步）— 正式 T3 `--formal` 代码路径

- 审查对象：HEAD `3b7c54f` 起的工作树 diff（`git diff`）。工具改动恰为白名单 3 文件：`triadic-gdn-inference/scripts/profile_model_decode.py`、`triadic-gdn-inference/scripts/analyze_profile.py`、`triadic-gdn-inference/tests/test_profile_tool.py`；另 2 处改动为 §48.2.1 明文允许的台账/PS 记录（`checkpoints/seal_48h_checkpoint.json` 授权登记、`reviews/plan_supervisor_init.md` §48 复签），非代码。
- 方法：只读核对 diff 与现行全文、`FORMAL_T3_RUN_PLAN.md`（修订版）、`reviews/ca_formal_plan.md` A/B/C 步核对清单、`src/models/triadic_gdn_decode.py` 标记路径、`results/end_to_end/` 现存产物。未运行 GPU；仅复核纯逻辑测试 `python -m pytest -q tests/test_profile_tool.py` = **13 passed（21.59s，本 CA 亲测复现）**，pycache 已被 `.gitignore:2` 覆盖，零树污染。本报告为唯一写入。

## 六项必核判定

1. **白名单 — PASS**。工具/代码改动仅上述 3 文件（`git status` 全量核对）；`src/`（kernel/模型/bridge）、`third_party/`、`results/`（含 E2/E8 冻结产物与 Gate A/T2 原始产物）、`checkpoints/original/` 零改动；`triadic_gdn_decode.py` 标记路径原样（L45 `_STAGE_MARKERS={"enabled":False}`、L48–56 仅 enabled 时 `record_function`）。默认无参路径逐行等价：`normalize_args(128,16,False)`→(128,16)、markers 关、purpose=`tool_connectivity`、stem=`profile_{mode}_L{length}`、落盘 `profile_*_stages.json`、analyzer 默认 glob 不变。唯二差异为纯增量元数据（meta/stdout 新增 `"formal":false,"smoke":false` 两键，系 CA 终审要求的 smoke 字段机制的必然副作用）与下述第 5 项的互斥收紧；测量语义与 T2 完全一致。
2. **`--formal` 语义 — PASS**。`normalize_args` formal 分支直落 `return length, steps`（L58），不钳制 L/S（测试 L110 断言 (512,8) 保持）；warmup=`min(2,steps)` 2 步在 `with profile(...)` 计时区外（L190–196 vs L198–210，Gate A 已验证代码原样复用）；correctness run 在 `cuda_end.synchronize()` 之后、无 profiler、重置 state+重新 prefill（L212–221，`if instrumented`）；markers 仅 `instrumented = gate_a or formal` 时开（L179–183），默认关。`--formal --smoke-run --run-id smoke_r0 --length 128 --steps 2` 即计划行 0：meta/sidecar 均落 `"smoke": true`（L274/L317）。
3. **run_id/前缀/排除 — PASS**。`build_stem`（L61–70）：formal 时 run_id 必填且禁 `formal_` 前缀（防 `formal_formal_*`），stem=`formal_{run_id}`；gate_a→`gateA_*`、默认→`profile_*` 与旧路径逐字一致。`results/end_to_end/` 现存零 `formal_*` 文件（本 CA 实查 27 个文件名），12 个矩阵 run_id 与 Gate A/T2 产物命名域互斥、不覆盖。`summarize_formal` 以**字段制** `if d.get("smoke"): continue`（analyze L146–147）钉死排除 smoke 行，不依赖 run_id 拼写；测试 L147–153 用 3 行玩具数据（含 `smoke_r0`）断言 `n_runs==2` 且 smoke 行不入 `run_ids`。
4. **analyze 口径 — PASS**。无 bootstrap/CI（全文无此类代码；r1–r3 仅 mean/min/max/`spread_pct` 稳定性）；share 分母=六个 record_function stage 的 `mean_device_us` 之和（L149 `six` 排除 host gap，L169 total），`host_dispatch_launch_gap` 保持 `status:"derived"`、只报 `mean_gap_us`、不入分母不相加；无跨层级/跨 (mode,L) 相加（`stage_device_ratio_two_pass_over_fused` 为同 L 同 stage 逐项比值）。`amdahl_predicted(r)=1/(r/1.809+(1−r))`（L18–26）：two_pass/fused 方向、>1=fused 更快、docstring 明令禁倒数，与修订版计划 §4 L46 逐字同式同向；`E7_OBSERVED={"128":1.032653,"512":1.026383}` 仅作对照常量输出（L193），direction_note 写死同向约定；测试 L129–136 断言 r=1→1.809、r=0→1.0、单调、域校验。`summarize/summarize_gate_a/compare_sidecars`（含 rel_logits 以 two_pass 为分母、5% 阈值、state_count==24）零改动。输出 `formal_t3_summary.json` 为新名，不覆盖任何原始产物；glob `formal_*_meta.json` 不会吸入 `gateA_*`/`profile_*`/summary 自身。
5. **回滚 — PASS**。全部改动为新增分支/新增默认参数，`--formal`/`--smoke-run` 不传即走已验证路径（CLI 默认、`--smoke`、`--gate-a` 三条已签路径逐行等价）；无模块级全局开关、无环境变量、无新 import。唯一非纯增量点：`normalize_args` 新增互斥校验使从未使用过的 `--smoke --gate-a` 组合从旧「gate_a 静默胜出 (64,2)」改为报错（L52–53）——属任务规格明令的互斥校验（smoke/gate_a/formal），且该组合在任何已签协议中不存在，判定合格；非阻塞提示：该分支无显式测试断言。
6. **伪造/越界/独立性 — PASS**。缺失 stage 保持 `unavailable` 不插补（analyze L162–163、L177）；`instrumentation_overhead_us` 维持 null+note（L291–292）；`independent:false`（L293）+ summary note 明示「3 次重复仅时间线稳定性、非独立 TPOT 样本、不做 bootstrap/CI/speedup 宣称」；Amdahl 值显式标 `predicted`、E7 值显式标 `observed`，无任何实测数值伪造路径；`purpose=formal_t3_diagnostic`（L294–295）限定诊断出口；不触碰 speedup/TPOT/系统门槛翻转语义。

## CA 方案 C 步核对清单闭环对照

markers 仅 gate_a/formal 开且默认关 ✓｜correctness 计时外 ✓｜rel_logits 分母 two_pass/5% ✓（未动）｜state_count=24 ✓（summarize_formal `state_count_all`+compare_sidecars）｜finite 覆盖末位置 logits+每层 S/conv_hist ✓（sidecar L306–329，meta.finite=all_finite）｜sidecar `final_logits` 末位置完整词表 ✓｜`smoke:true` 写入机制留白名单文件且加测试 ✓（L274/L317+测试 L139）｜超时击杀 END exit=非零：编排层约束（计划 §3），diff 无涉及 ✓｜必修1 命名/聚合钉死 ✓｜必修4 Amdahl 方向与代码/测试/计划三方一致 ✓。

## 非阻塞观察（不构成 CHANGES REQUIRED，登记供 EA/RM/PS 执行时处理）

1. **smoke run_id 拼写需在 EA 签署时钉死一个**：计划 §2（CA 终审裁定唯一权威）与测试用 `smoke_r0`（stem `formal_smoke_r0`）；PS §48.3.1 引用 `smoke_formal_r0`（stem `formal_smoke_formal_r0`）。两拼写均通过 build_stem 规则、均被 smoke:true 字段制排除，聚合完整性不受影响；但只能落一个 smoke 产物，RM 日志 `run=` 须与实签 run_id 一致，建议随后一行同步文档。
2. `_write_events` fallback 载荷中的常量 `note`（profile L240）与 `SCHEMA_VERSION=gate_a_v1`（L37）未随 formal 分化，仅在 chrome trace 导出失败降级或 `--trace-backend structured` 时出现在 `formal_*_events.json`；主产物 meta 的 purpose/formal 字段已正确区分。与 CA 方案 A 步已裁定非阻塞的 schema_version 复用同类，建议下次触碰时一行修正。
3. `checkpoints/seal_48h_checkpoint.json` 仍记 `logic_tests:"9 passed"`（Gate A 时点值），13 的更新随本 PASS 后的台账刷新补记即可。
4. PS §48.2.3 要求的固定基线提交尚未发生（计划文件为未跟踪态）；CA 本 diff 即以 HEAD 3b7c54f 为基线完成，提交动作在流程内，不阻塞本判定。
5. gate_a sidecar 增量携带 `"formal":false,"smoke":false` 两键（L317），additive 元数据，compare_sidecars 读取不受影响。

## 结论

**DIFF PASS（允许 smoke_formal_r0 与 12 次矩阵）** — 白名单 3 文件内 additive 实现，`--formal` 不钳制、计时区界清晰、前缀/排除规则与 CA 方案 A/B/C 步逐项吻合，分析口径（六 stage 分母、host gap 派生不入和、Amdahl 同向、无 bootstrap/CI）与修订版计划 §4 一致，13 项纯逻辑测试全过且可复现，回滚干净，无伪造/越界/伪独立样本路径。附带上列 5 项非阻塞观察交 EA 签署与 RM 监视时落实。本 PASS 仅授权 §2 十二次矩阵 + smoke 的归因诊断采集，不构成 speedup/TPOT/系统门槛翻转/瓶颈结论，不解禁 E2/E8/框架/CUDA Graph。
