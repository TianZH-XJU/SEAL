# R2 CA 审计 — Gate A Smoke 后复审（48h 循环 Round 2 第 1/4 审计，CA 先行，只读）

- 顺序与角色：CA → RM → EA → DA；本报告在 RM/EA/DA 之前完成，为唯一写入。
- 只读声明：仅用 `git status/diff/rev-parse`、`Get-FileHash`、`Get-Item`、源码/产物逐行读取；**未改源码/数据/其他报告，未运行 GPU 或任何 benchmark**。
- 审计时刻：2026-11-27（UTC+08:00），工作目录 `D:\experiment-tzh`。方法：跑后工作树实核 + 产物/meta/sidecar/trace/日志逐项比对 + 源码默认行为复核。

## 1. 跑后 diff 与白名单 — PASS

- `git rev-parse HEAD` = `c8c645ead4ec98d94be1a0826250f62c5380b1d1`，与 R1 基线及两份 meta/sidecar/manifest 的 `baseline_commit`/`head` 一致；无 staged 改动（`git diff --cached` 空）。
- `git diff --stat`：恰为 T3 包 §10（L105–112）四文件：
  - `triadic-gdn-inference/scripts/profile_model_decode.py`
  - `triadic-gdn-inference/src/models/triadic_gdn_decode.py`
  - `triadic-gdn-inference/scripts/analyze_profile.py`
  - `triadic-gdn-inference/tests/test_profile_tool.py`
  - 合计 510 insertions / 77 deletions；扣除 `reviews/plan_supervisor_init.md`（文档 +19）后为 491/77，与 R1 `round1_ca.md` / `ca_gate_a_diff.md` 完全一致 → **Gate A 执行后无新增源码改动/无代码漂移**。
- `reviews/plan_supervisor_init.md` 为文档；其余未跟踪项均为 Gate A 预期产物（`logs/48h/*`、`results/end_to_end/gateA_*`、`phase1_*`、`SEAL_48H_LEDGER.md`、`checkpoints/`、R1/R2 报告）。**无新增 kernel、state、模型权重或冻结产物改动**。
- 冻结 hash 跑后复核实核一致：`T3_APPROVAL_PACKET.md`=`0CFD4850…B2D2A`、`NEXT_PHASE_EXECUTION_TREE.md`=`A54EC0D5…E9C0DEE`、`checkpoints/original/model.safetensors`=`295ECD66…9D5`（`Get-FileHash` 全值匹配 R1）。

## 2. 实现与执行版本一致 — PASS

- `baseline_commit`=`c8c645e…`（meta×2、sidecar×2、manifest `head`）全部一致；`fp_fusion`=`"0"`（meta×2、sidecar×2、manifest）；源码 `profile_model_decode.py` L88–89 对 `TRITON_DEFAULT_FP_FUSION!=0` 直接 `RuntimeError`，故成功落盘即证明执行时为 0。
- `seed`=`20261126`、`token_hash`=`1b98cc02…cd046bc`、`length=64`/`steps=2`/`batch=1`、`mode_order=[fused,two_pass]`：`fused_r1` 与 `two_pass_r1` 两 meta 逐字段一致；两 sidecar 同源。
- 阶段标签 7 个：`stage_labels`、`stage_table`、`gateA_summary.json` 三处逐字一致且末位为 `host_dispatch_launch_gap`；6 个 `record_function` 阶段 `status=ok`、`count=96`，host gap `status=derived`（按 §3 无 count）；`stage_status=available`、`missing_stages=[]`、`all_stages_identifiable=true`。
- 无伪造：原始 Chrome trace（7,461,560 / 7,542,196 B，与台账 7.46/7.54 MB 吻合）中实见 `qkv_projection`/`short_convolution`/`gate_projection`/`recurrent_kernel`/`output_norm_projection`/`residual_mlp_rmsnorm` 的 `name` 事件；host gap 由 `cpu_wall_us−cuda_event_us` 派生（`value_us=233.22/229.96`，`host_gap_clamped=false`），非编造；analyzer exit=0/0 且 stdout=落盘文件逐项一致。
- `trace.active=chrome`、`requested=chrome`、`error=null`、`events_path=null`、`purpose=stage_marker_availability`、`independent=false`、`finite=true`、`state_count=24`、`snapshot_tensors=24`、`checkpoint_sha256=295ecd66…d5`；stdout 两跑均打印完整终态 JSON，与 meta 一致。

## 3. record_function 默认行为与回滚 — PASS

- `triadic_gdn_decode.py` L45 `_STAGE_MARKERS={"enabled":False}` 为源码默认；L53–57 `_mark()` 仅 enabled 时返回 `record_function`，否则 `nullcontext()`。
- 全仓 `enable_stage_markers` 命中仅 3 处：定义、`profile_model_decode.py` L162–163 的 `if gate_a:` 分支、`test_profile_tool.py` L58/60 成对 True/False。**无环境变量、配置文件或持久化开关**；标记为进程内字典，进程退出即消失，Gate A 后不存在遗留开启副作用。
- 未命中标签一律 `status="unavailable"` 并计入 `missing`（L143–150），`stage_status="available" if not missing else "unavailable"`（L208）；无 `--gate-a` → 标记关闭 → `stage_status=unavailable`，保持 T2 兼容（与 R1 测试及 `trace_status` 默认参数行为一致）。
- 回滚路径：`--gate-a` 缺省即 T2；产物前缀 `gateA_<run_id>` 与 T2 `profile_*` 分离（L217/L338–346），analyzer glob 分离；唯一 `run_id=fused_r1/two_pass_r1` 未复用。

## 4. 记录缺口影响 — N/A（对 CA 实现层结论无影响）

- 缺口如实存在：orchestrator 误写 base path，子进程 START/END 实时戳与 exit code 未直接捕获；`phase1_profile_rm.log`、`gateA_manifest.json`（`exit="NOT_CAPTURED"`）、checkpoint `failed_attempts` 均已披露，未回填伪造值。
- **N/A 理由**：CA 的五项判定（diff 白名单、版本/一致性、标记默认与回滚、无外推/覆盖）全部由 git 状态、冻结 hash、源码与最终产物推导，不依赖子进程 exit code 或实时时间戳；产物 meta/sidecar/trace/stdout 完整落盘本身即证明代码路径执行到 `main()` 末尾。
- 边界：exit=0 / PID / START–END / 显存 / 残留进程属 RM/EA 运行时门槛，**CA 不以“终态 JSON 已打印”“analyzer exit=0/0”等间接证据替代直接 exit 捕获，也不据此宣称 exit=0**；该缺口须由 R2 RM/EA 判读。

## 5. T3 外推 / 瓶颈-TPOT / 覆盖原始产物 — PASS（无隐患）

- 无正式 T3 化：`purpose=stage_marker_availability`、`independent=false`，summary/compare 与 meta note 明示 `NOT a TPOT/bottleneck measurement`、`No speedup, bootstrap or system-gate claim`；`phase1_correctness_state_snapshot.json` note 为 `no speedup/TPOT/bottleneck claim`。台账/检查点中正式 T3=`BLOCKED`/`NOT_AUTHORIZED`、T4 TPOT=`NOT_AUTHORIZED`，Gate A 未被晋升。
- 无外推：`cpu_wall_us`/`cuda_event_us` 仅为原始计量，host gap 明示含 profiler overhead 且 `not TPOT`；`instrumentation_overhead_us=null` + "not measured separately"；无 speedup、无 1.2×/1.809× 绑定、无跨模式性能结论、无 CI/bootstrap。
- 无覆盖：原始 T2 产物 mtime 均早于 Gate A（T2 为 11-27 03:46–03:47，Gate A 为 06:42–06:44），未被改写；`gateA_` 与 T2 `profile_*` 前缀/run_id 隔离，compare 输出为派生文件。
- sidecar/schema 数值细节（两层表、rel_logits 分母、inconclusive 标记）由 DA 复核，不在 CA 实现层结论内。

## 结论

**PASS（Gate A 实现层通过）**。跑后 diff 仍严格限于 §10 四文件，版本/参数/7 标签/count=96 一致且无伪造，record_function 默认关闭可回滚，记录缺口对实现层结论为 N/A（运行时门槛留 RM/EA），无 T3/TPOT/瓶颈外推或原始产物覆盖。本 PASS 仅覆盖代码实现层；阶段可识别性与数值正确性证据见产物，最终放行仍须 R2 RM → EA → DA 顺序裁定与 PS 再签。报告路径：`reviews/round2_ca.md`。
