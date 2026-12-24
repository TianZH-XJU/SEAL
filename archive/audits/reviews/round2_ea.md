# R2 EA 审计 — Gate A 原始结果独立结果审计（48h 循环 Round 2 第 3/4 审计，CA → RM → EA → DA，只读）

- 顺序与角色：CA PASS（`reviews/round2_ca.md`）→ RM PASS（`reviews/round2_rm.md`，记录缺口判非阻塞）→ **本报告 EA** → DA。本报告为 EA 唯一写入。
- 只读声明：仅用 `git status`、`Get-Content`/`ConvertFrom-Json`、`Select-String`、`Get-Item`、源码逐行读取。**未改源码/数据/其他报告，未运行 GPU 或任何 benchmark。**
- 审计时刻：2026-11-27（UTC+08:00），工作目录 `D:\experiment-tzh`；HEAD=`c8c645ead4ec98d94be1a0826250f62c5380b1d1`。
- 原则：不接受不可追溯数据；一切结论以落盘产物 + 可复核源码推导，不采信间接承诺，不回填缺失值。

## 1. 产物完整性 / meta schema — PASS

- 清单全部存在且 `ConvertFrom-Json` 解析通过：`gateA_fused_r1` 与 `gateA_two_pass_r1` 各含 `.trace.json`/`_meta.json`/`_sidecar.json`/`.txt`，另有 `gateA_summary.json`、`gateA_manifest.json`、`phase1_correctness_state_snapshot.json`，以及 `logs/48h/gateA_{fused_r1,two_pass_r1,summary,compare}.{out,err}.log`（4 err 文件全存在）。trace 为 23,029 / 23,269 个 traceEvents（约 7.46 / 7.54 MB），非截断空壳。
- 两份 meta 逐字段交叉一致且可追溯：`schema_version=gate_a_v1`、`run_id=fused_r1/two_pass_r1`（唯一、未复用）、`baseline_commit=c8c645ea…`（与 HEAD/CA/RM 基线一致）、`created_utc=2026-11-26T22:42:47/22:44:29+00:00`（UTC）、`checkpoint_sha256=295ecd66…d5`（与冻结权重一致）、`token_hash=1b98cc02…cd046bc`、`seed=20261126`、`mode_order=[fused,two_pass]`、`fp_fusion="0"`（meta×2/sidecar×2/manifest 全一致）。源码 `profile_model_decode.py` L88–89 对 `TRITON_DEFAULT_FP_FUSION!=0` 直接 `RuntimeError`，成功落盘即反证执行时为 0。
- manifest `head` 同为 `c8c645ea…`；`gateA_summary.json` 的 `n=2`，与两模式一一对应。

## 2. 阶段可识别性 — PASS

- 两模式各 `stage_labels` 7 个；`stage_table` 7 行：6 行 `status=ok` + `count=96`，1 行 `host_dispatch_launch_gap` 为 `status=derived`（按设计无 count）；`stage_status=available`、`missing_stages=[]`、`all_stages_identifiable=true`。三处（meta/stage_table、meta/stage_labels、summary）标签逐字一致且末位均为 host gap。
- 非伪造核验：直接解析两份原始 Chrome trace，`cat="user_annotation"` 的真实 `record_function` 事件各 **288** 条，6 个不同 stage 名全部实见：`qkv_projection`/`short_convolution`/`gate_projection`/`recurrent_kernel`/`output_norm_projection`/`residual_mlp_rmsnorm`（各 48 条）。meta 的 `count=96` 由 `profile_model_decode.py` L126–131 对 `prof.key_averages()` 真实事件按 key 聚合得出，非手工填写。
- 无 T2 遗留文本：两份 trace grep `"unavailable"|Traceback|OOM|out of memory` **零命中**；两份 out.log grep `"unavailable"`/stage_status unavailable **零命中**，终态 JSON 实打 `stage_status=available`。host gap 为 `cpu_wall_us−cuda_event_us` 派生（233.22 / 229.96 µs，`host_gap_clamped=false`，未触底），非编造。

## 3. correctness — PASS

- 两模式 meta `finite=true`、`state_count=24`、`snapshot_tensors=24`。
- 两份 sidecar：`source="independent_correctness_run (no profiler, outside timing)"`、`state_count=24`、`states` 实含 24 层（键 `"0"`…`"23"`）；每层 `S.finite=true`、`conv_hist.finite=true`，且 `logits_finite=true`、`all_finite=true`。shape 全模式一致：`S=[1,8,4,128,128]`（float32）、`conv_hist=[1,3,3136]`（bfloat16），跨模式 shape 比较 `SHAPES_MATCH_ACROSS_MODES=True`。
- 快照来源可追溯：`analyze_profile.py` L74–123 的 `compare_sidecars()` 仅以两份 sidecar 为输入（不读 trace），`denom=max(|logits_two_pass|)=8.375`（即 two_pass 末位置完整词表 logits，`reference_denominator` 明示 NOT FLA reference），`rel_logits=max_abs_diff/denom=0.0/8.375=0.0`，阈值 `rel_threshold=0.05`。`finite_ok=true`、`state_count_ok=true`（24）、24 层逐行全 true → `correctness_pass=true`。
- `phase1_correctness_state_snapshot.json` 与 `logs/48h/gateA_compare.out.log` 解析后**结构化完全相等**（仅差 2 字节尾随换行），即快照确由 compare 分析器落盘，非另造。
- 快照来自独立 correctness run 且在计时区间外：源码 `profile_model_decode.py` L178–189 为 cuda_event/cpu_wall 计时区间（profiler 在 L185–186 退出并同步），L192–201 的独立 correctness forward（无 profiler）在其**之后**执行，sidecar `created_utc`（22:42:54 / 22:44:41）晚于各自 meta（22:42:47 / 22:44:29）。snapshot 未污染计时。

## 4. 计时边界与样本性质 — PASS

- 口径明示：`cpu_wall_us`（1,034,906.8 / 1,926,948.1 µs，含 profiler overhead）与 `cuda_event_us`（1,034,673.6 / 1,926,718.1 µs，cuda Event 计时），host gap 为二者之差，meta L79 注释 `derived; cpu_wall_us includes profiler overhead, not TPOT`，未冒充 TPOT。
- `instrumentation_overhead_us=null` 且 `overhead_note="not measured separately; profiler overhead is inside cpu_wall_us; profile is NOT TPOT"`——**显式声明未单独测**，非隐匿或补零。
- 样本性质：`n=2`（每模式各 1 次），`independent=false`、`purpose="stage_marker_availability"`；summary/meta/snapshot 的 note 一致声明 `NOT a TPOT/bottleneck measurement`、`No speedup, bootstrap or system-gate claim`、`no speedup/TPOT/bottleneck claim`。产物内**无** bootstrap/CI、无 speedup、无 1.809×/1.03× 绑定、无跨模式性能或瓶颈结论（针对 trace 数值子串的宽泛 grep 命中均为时间戳/dur 数字，非文本宣称）。
- 本 profile **不得**当作正式 T3 或瓶颈证据；正式 T3 门槛在 checkpoints 仍为 `BLOCKED`/`NOT_AUTHORIZED`。

## 5. 回退与异常 / exit 缺口判读 — PASS（缺口非阻塞，不升格）

- `trace.requested="chrome"`、`active="chrome"`、`error=null`、`events_path=null`，并记 `nsight="unavailable (not attempted)"`。chrome 成功故无 structured events 文件属**预期且自洽**，不是缺失证据；未尝试 nsight 不构成回退失败。
- 4 份 err.log 合计异常扫描（Traceback/OutOfMemory/out of memory/OOM/NativeCommandError/Killed/Exception/Error）**零命中**；两运行 err.log 仅各 2 行 USDT kineto `profiler_start`/`profiler_stop`（正常提示）。summary/compare 的 err.log 为空。
- **exit code 未直接捕获（`NOT_CAPTURED`）判为非阻塞，不影响结果可信度，但不得升格为“直接观测 exit=0”**：(a) 两份 stdout 均打印到 `main()` 末尾的完整终态 JSON（finite=true/state=24/stage_status=available/peak 值）；(b) 两份 trace 完整落盘且可解析；(c) meta/sidecar 的 UTC、commit、hash、seed 自洽；(d) 两个 analyzer `exit=0/0`、stderr 空、stdout 与落盘 summary/snapshot 一致。证据链闭合指向成功完成，但 EA 与 RM 一致，**不声称直接捕获子进程 exit=0**，缺口须在原样披露（manifest `logging_gap`、RM 日志、checkpoint `failed_attempts`）。该缺口为可观测性缺陷，不得沿用到正式 T3/T4/T5（须先修复 orchestrator 路径使 exit 直捕 + 完整 RM）。

## 6. 结论边界 — PASS（未越界）

Gate A 通过仅表示**工具链阶段标记可用性**就绪，可据此申请正式 T3；不改变任何既有系统级裁定。复核 checkpoint 现状仍未变：`system_gate=FAIL_NO_GO`、`operator_speedup=1.809`、`model_tpot_l128=1.032653`（1.809× 与 1.03× 并列陈述不变）、`stage7=BLOCKED_BY_ENV`、`stage8=CLOSED_NO_GO`、`e2_e8=FROZEN`、LAMBADA/RULER 未评测、`formal_t3=BLOCKED`/`NOT_AUTHORIZED`、T4 TPOT=`NOT_AUTHORIZED`。本报告未把 smoke 晋升为正式 T3，未产出 speedup/TPOT/瓶颈结论，未覆盖原始产物。

## 结论

**GATE_A_PASS**（工具链就绪，仅可申请正式 T3）。

依据：产物/meta schema 完整且 commit/UTC/hash/seed/mode_order/fp_fusion 逐项可追溯；两模式各 7 标签、6×ok(count=96)+host gap derived，原始 Chrome trace 实见 6 类 record_function 事件、无伪造/T2 unavailable 残留；correctness 全链路 PASS（finite=true、state=24、24 层 S/conv finite 且 shape 匹配、rel_logits=0.0<0.05、分母=two_pass 末位置完整词表、snapshot 来自独立 run 且在计时外）；计时口径与 null overhead 明示、n=1/非独立/无 bootstrap/CI/speedup 宣称；chrome 成功故无 structured events 属正常，err 仅 USDT 提示，exit=NOT_CAPTURED 判非阻塞且不升格为直接观测 exit=0。系统 FAIL/NO-GO、1.809× 与 1.03× 并列、Stage7/8、E2E8 冻结、LAMBADA/RULER 未评测均不变。结果仅证明阶段标记可用，放行正式 T3 仍须后续 DA 与 PS 再签、完整 RM 与路径修复。报告路径：`reviews/round2_ea.md`。
