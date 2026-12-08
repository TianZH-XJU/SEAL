> **NP UPDATE 2026-12-09 (Phase III GDN-340M v6)**: WP5 v6 quiet confirmatory on the real D=256 GDN-340M checkpoint: **2.621x decode TPOT [2.594, 2.650]**, median 2.605x [2.564, 2.641], 50/50 graph-vs-fused-conv correctness, full-state 5/5, gate candidate `SYSTEM_GATE_SUPPORTED`; five-role SIGN (CA/EA/DA/RM/NP). Evidence: `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`, `phase_iii_gdn340m_manifest_v4.json`. **No paper claim yet**: GDN-340M WP6 v2 full matrix is complete (exploratory); Kestrel WP7 WP0–WP5 is a gate candidate at **2.782x [2.748, 2.817]**, five-role review pending; Kestrel WP6 pending. Paper integration needs the Kestrel five-role sign and a Phase III red-line amendment. Do not compose with E4 4.774x or Phase I 1.809x.

> **NP UPDATE 2026-12-08 (P6-v4/v5)**: Sections 7.5-15 are historical; see section 16 for current P2-P6 status. E27 graph-FAIL is retracted by E28.

﻿# SEAL 项目进展、研究思路、实验结果与潜在贡献（最新状态指导）

> 更新时间�?026-12-05（UTC+08:00�?
> 仓库：`TianZH-XJU/SEAL` main；HEAD 以当�?GitHub main ref 为准，不沿用历史快照 SHA；本文件为状态说明，代码/实验基线须在每个任务启动前重新核验�?
> 本文是对此前"核心思想 + 实验结果 + GitHub 任务台账"�?*最新状态映�?*；与旧文�?�?Issue 描述冲突时以 `PROJECT_STATUS.md`、`TASK_LOG.md`、`EXPERIMENT_LOG.md`、`FINAL_REPORT.md`、`AUDIT_CLOSURE.md` 为事实源�?
> **Git 历史清理�?026-12-05�?*：大文件（~1.4 GB）已从仓库历史中移除；当�?HEAD `8639bc0` 为清理后的干净根提交。本文件头部基线提交 `2c1bf77` 在清理前；当前工作基线为 `8639bc0`�?
> 永久边界：Stage7=`BLOCKED_BY_ENV`，Stage8=`CLOSED_NO_GO`，E2/E8 golden=`PRE_GENERATED_FROZEN_UNUSED`，已读全�?6�?026-11-30 起详 `LITERATURE_FULLTEXT_NOTES.md`，此前为 0）；系统门槛 FAIL / NO-GO。本文不授权新实验�?

## 总体判断

**SEAL 已有一个可复核�?GPU kernel 优化原型，但尚未证明它能带来显著的模型级性能收益�?*

目前最值得研究的现象是�?

> Triadic Gated DeltaNet �?recurrent decode 算子通过单次状态读取和融合更新，相对合�?two-pass Triton baseline 得到�?**1.809×** 算子级加速；但传递到真实 E4 模型 decode TPOT 后只剩约 **1.03×**�?

这既是性能优化问题，也是“局部算子优化为什么无法转化为模型级收益”的系统研究问题�?*不得把它直接写成系统加速成功�?*

## 1. 研究对象与问�?

### 背景

线性注意力把历史压缩成固定 recurrent state；Triadic Linear Attention 将其扩展为三阶张量状态，通过第二 key/query 维提高状态容量。项�?*不重新设计该架构**，只研究�?GPU decode 执行效率�?

目标模型：E4 Triadic GDN，约 383M 参数�?4 层�? heads、head dim 128�?4K context；硬�?RTX 3050 Ti Laptop�?GB、SM86�?

### 核心工程问题

每个 decode token 需执行 state decay、delta correction、state update、query readout。若拆成多个 kernel，会导致全局内存往返和多次 launch�?

**能否把这些步骤融合成一�?Triton kernel，减�?recurrent state 的全局内存往返与 launch，同时保持数学正确？**

答案是工程上已实现：`Single-Read Fused Triadic GDN Recurrent Decode`�?

## 2. 灵感来源

1. Gated DeltaNet / Delta Rule �?recurrent kernel 融合思想；Triadic 三阶状态不能照搬普通二�?GDN�?
2. GPU kernel fusion 的数据复用：避免中间结果物化、避�?joint key/query 显式构造、state 一次读一次写�?
3. 现有实现的硬件空缺：作�?CuTe kernel 仅支�?SM90/SM100/103；FLA �?chunkwise �?reference，但本项目聚焦的 decode 路径在本�?vendored `fla/ops/triadic_gdn/` 中无 `fused_recurrent`。因此选择 SM86 消费�?GPU 上的 fused decode�?

## 3. 已实现方�?

**Single-read fused recurrent decode**：在一�?Triton kernel 中完�?state read �?decay �?delta residual �?output contraction �?state update �?state write�?

约束�?

- 数学 oracle：FLA `naive_recurrent_triadic_gdn`�?
- 数据流：避免 joint key/query 物化，减�?state 重复 global memory 往返�?
- 执行：一�?launch；state 单次读取、单次写回（当前 kernel 的已验证属性）�?
- 不声称发�?Triadic Linear Attention �?Delta Rule�?

## 4. 正确性、数值稳定性与质量边界

| 维度 | 当前证据 | 结论 |
|---|---|---|
| 数学正确�?| 12 �?E4 golden，fused �?two-pass 输出/final state 逐位一致；�?FLA golden 误差�?FP16/BF16 舍入范围 | 有初步验�?|
| 数值稳定�?| finite 检查、state_count=24 | 有限范围通过 |
| 模型质量非劣 | WikiText-2 小样�?teacher-forcing：三模式 NLL 极差�?0.018%、relative_to_oracle�?.993；LAMBADA/RULER EM 因协议问题判“未评测�?| **未正式证明非�?* |

严谨说法�?*实现了以 reference correctness 为约束的融合优化，获得有限的数值与质量保持信号；尚未完成正式模型质量非劣性证明�?* kernel correctness 与模型质量非劣性不是一回事�?

## 5. 已完成的实验

### 5.1 算子级正确性与性能（完成）

- oracle：FLA naive recurrent；baseline：合�?two-pass Triton；new：single-read fused�?
- 结果：fused p50 56.320µs，two-pass 101.888µs�?*1.809×**；state �?�?6MiB�?MiB；launch 2�?�? spills�?
- 证据：`triadic-gdn-inference/results/microbench/`、`reviews/data_analyst_e4.md`、`reviews/data_analyst_e6.md`�?
- **算子级结果，不等于模型级 TPOT 加速�?*
- **基线区分**：`two_pass.json` 是冻�?E3 基线（p50=97.28 µs，早于正�?T3 收集）；`two_pass_rerun.json` 是当前规范基线（p50=101.888 µs，E6 正式测量）。以下所�?1.809× 计算均基�?`two_pass_rerun.json`�?

### 5.2 真实 E4 模型 TPOT（完成测量，统计强度不足�?

修正分母�?6 �?decode token）后�?GPU 实测�?

| Context | fused | two-pass | reference | speedup(two/fused) |
|---|---:|---:|---:|---:|
| L128 | 153.691 ms/token | 158.710 | 196.112 | **1.032653×** |
| L512 | 154.265 ms/token | 158.335 | 194.025 | **1.026383×** |

- 确实测到小幅收益，但远低�?1.2× 系统门槛�?
- E7 每模�?n=5 来自同一 recurrent state 轨迹，模式顺序固定，无独立配�?bootstrap CI�?
- 这是**实测观察，不是稳健统计加速证�?*�?
- 证据：`results/end_to_end/decode_check_L*_S16.json`、`e7_recomputed_stats.json`、`EXPERIMENT_LOG.md` E7�?

### 5.3 Profiler 与瓶颈分析（初步，不足归因）

历史单次 fused-only profiler�?

| 层级 | 项目 | self CUDA |
|---|---|---:|
| PyTorch op | `aten::mm` | 54.85% |
| CUDA kernel | cuBLAS GEMV | 35.03% |
| CUDA kernel | CUTLASS GEMM | 11.15% |
| CUDA kernel | fused recurrent | 6.49% |

不同层级**不可相加**；没�?fused/two-pass 同协议阶段时间线；不能据此断言 MLP/projection/host 为瓶颈。证据：`model_decode_profile.txt/.json`、`FINAL_REPORT.md`�?

### 5.4 质量与长上下文（有限完成�?

WikiText-2 小样本保持性通过�?*G3 全量已执行（LAMBADA 5153 全量�?.0448/0.0448/0.0450，CI [-0.06,0.0]pp；RULER 1K/2K/4K：全模式 0/50 地板）→ 受控检查仅见地板平行，非劣性未�?*；PG-19 仅少量书籍；无独�?W103 质量证据。不得包装成 NLP 质量成功�?

### 5.5 T2 工具验证（完成）

- `--mode fused|two_pass`、只�?state snapshot、Chrome trace + structured fallback、`abort_reason`/`mode_order`、纯 JSON analyzer�? 个单测通过�?
- GPU Smoke：L=128、S=4、两模式 exit=0、finite=true、state_count=24、`trace_backend=chrome`�?*`stage_status=unavailable`**�?
- 重要：trace 导出成功**不等�?*阶段标记可用；这�?T3 第一道准入检查的原因�?

### 5.6 E17–E23 附加实验（完成）

#### E17：T4 正式配对统计（n=50，GATE_12X_NOT_SUPPORTED�?

- r2 confirmatory：L128 n=50 geo=1.0856 CI [1.0255, 1.1577]；L512 n=50 geo=1.0249 CI [0.9779, 1.0823]�?
- �?`GATE_12X_NOT_SUPPORTED`�?.2× 门槛均未获统计支持；r1 并报 1.1399/1.0333 INCONCLUSIVE�?
- �?speedup 宣称：CI 均含 1.0；证�?`t4_paired_analysis_r2_n50.json`（L128）、`t4_paired_analysis_r2_L512_n50.json`（L512）�?
- 冻结 21/21、determinism 4/4�? 个重复采集均 exit=0�?

#### E18：G3 质量矩阵（floor parity�?

- LAMBADA 5153 全量：三模式 accuracy 0.0448/0.0448/0.0450，CI [-0.06, 0.0] pp——全模式地板平行�?/50 �?RULER 1K/2K/4K）�?
- 质量非劣�?*未证�?*：受控检查仅见地板平行，不能推出非劣�?
- 证据：`g1b_quality_eval_repro5.json`（n=200 子集 acc=0.705，全�?5153 地板）�?

#### E19：G1 340M 同架构族复现（CROSS_MODEL_REPLICATED�?

- 340M + Kestrel（tied embeddings）均 PASS：fused≈two_pass�?.76�?.81e-6，模式间差异 <0.05e-6�?
- 同架构族定义：GatedDeltaNet/Triadic GDN 家族四个 checkpoint�?40M 原始�?40M Kestrel 等）�?
- 不声称跨架构泛化；术语统一�?"same-architecture-family case study"�?
- 证据：`g1b_cross_model_340m_cpu.json`、`g1b_cross_model_340m_kestrel_cpu.json`�?

#### E20：G5 插件与替换（全部诚实负面�?

- P3 NO_EFFECT（插件切换无收益）、P1 GUARDRAIL_FAIL（guard 触发）、P2 CAPTURE_INFEASIBLE（抓包不可行）�?
- 三个诚实负面共同支撑协议完整性声明�?
- 证据：`submission/artifacts/E6_EVIDENCE.md`、相�?experiment log�?

#### E21：G1Q NLL 地板门槛（ABORT_FLOOR�?

- WikiText-2 teacher-forcing NLL：fused≈two_pass�?.52 << 9.5（门槛）�?
- 三模�?NLL 极差�?0.018%；`relative_to_oracle�?.993`�?
- 结论：NLL 地板门槛通过（ABORT_FLOOR 未触发），但 NLL 通过**不等�?*模型质量非劣性证明�?
- 证据：`nll_gate_g1b_official_cpu.json`�?

#### E22：G1B 1.3B 社区 checkpoint 接受�?

- 1.3B 社区 checkpoint（linear-moe-hub/Gated-Deltanet-1.3B）fused/two_pass �?PASS�?
- 这是本项目的**主要结果载体**；所有模型级 TPOT、质量、profiler 数据均来自此 checkpoint�?
- 证据：`g1b_accept_final_twopass_20261202T0521/`（runner 机器路径待确认）�?

#### E23：Kestrel tied embeddings

- Kestrel（irodkin/GDN-340M-Kestrel）使�?tied embeddings；与 340M 原始相比注意力计算流程一致�?
- fused/two_pass 结果 2.81e-6，与 340M 原始 2.76e-6 差异 <2%�?
- tied embeddings 不影�?kernel 正确性验证�?
- 证据：`g1b_cross_model_340m_kestrel_cpu.json`�?

### 5.7 OPT-3 �?OPT-4 增强实验（CLOSED�?

#### OPT-3：Launch-gap 无插桩直测（LAUNCH_BOUND_CONFIRMED_JOINT�?

- CLOSED=`OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`
- host launch/dispatch �?5.0�?2.2% 下界获得**无插桩直接计�?+ E14 联合裁定**双重支撑�?
  - 8/8 采集 LAUNCH_BOUND_CONFIRMED_JOINT；D=1.864�?.110
  - 直测精确区间 47.39�?3.64% 并列引用
- 证据形态升级（无插桩直测加�?E14 profiler 证据链）；数值区间不升级�?
- K 稳定�?未获确认"�?E7 �?OUT-LOW（fused L128 �?.70%/�?.54%）如实披露；冻结 21/21、determinism 4/4�?

#### OPT-4：双分支 GEMV 权重流直测（SUB_ROOFLINE 0.568 / MEMORY_BOUND 0.625�?

- CLOSED=`OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE`
- r1=0.5683 SUB_ROOFLINE / r2=0.6253 MEMORY_BOUND 并报
- 单一强标�?*不做**：跨越由 gate_up �?family 1.67× 漂移驱动；反事实 0.5996/0.5913 �?<0.60
- �?family（lm_head/qkv/gate_up r2）近 D2D 拷贝隐含总流量量级（89.4�?9.5 GB/s 载荷�?×�?79≈spec 93%）；�?family 远离 roofline
- isolated 每步权重�?6.3�?.3% of A/step（乐观下�?�?in-situ），佐证 in-situ 读数被非执行因素主导
- 冻结 22/22；四项披露如实（smoke 复审追溯性说明、拒覆盖预检�?.55%/10.03% 双口径、gate_up 漂移）�?

## 6. 为什�?1.809× 只变�?1.03×？—�?*已实测归因（2026-11-30，正�?T3，E13�?*

不再是假设：正式 T3 归因矩阵（L128/L512 × fused/two_pass × S=8 × 3 次非独立采集�?2/12 exit=0、correctness �?config pass、冻�?21/21 未变）给�?*三层稀�?+ 绝对锚点**机制�?

1. **kernel 层不复现**�?.809× 是隔�?microbench 的算子级结果；模型内 in-situ 命名核比�?0.77-1.34× 符号不稳，两模式核均比隔离慢 2-3×（内存布局/launch 节奏不同）�?
2. **占比极小**：recurrent 命名核仅�?two_pass TPOT �?**4.0-4.3%**（in-window 5.2-5.7%）；recurrent stage �?span 占比虽为 18.6-20.8%（n=3、对均匀时钟缩放稳健），但该 span �?host-launch 节奏主导（GPU 忙碌率仅 ~10%），mode-independent 张量准备占绝大部分�?
3. **Amdahl 绝对锚点（最强证据）**�?.809× 全额兑现下模型级上限 **1.018-1.026×**；核无限加速上�?**1.041-1.060×**——两带包�?E7 实测 1.026-1.033×。阶段级 fused 优势�?raw ~1.06-1.09×、conv 归一化上�?~1.15×，远小于 1.809×�?

**含义**：recurrent kernel 无论怎样优化，模型级上限 ~1.04-1.06× < 1.2× 门槛 �?**T5 recurrent 优化分支科学上不可行**；主�?decode 的是 mode-independent 阶段（short_convolution 25.6-26.0%、output_norm_projection 22.7-23.8%、gate 15.4-16.1%、MLP 13.0-13.6%）。confound 披露与口径红线见 `EXPERIMENT_LOG.md` E13 �?`reviews/ea_formal_results.md`�?2 次采集非独立、无 bootstrap/CI、profile wall �?TPOT、给区间不给点值、r3 核时�?CUPTI 污染标注）�?

| 假设（旧�?| 状态（2026-11-30 更新�?|
|---|---|
| recurrent 占比�?| **已实测确�?*：核执行 ~4-5.7% TPOT、span ~19-21%（双口径�?|
| MLP/GEMV/projection 主导 | **已实测确�?*：mode-independent 阶段合计 ~80% span |
| fusion 的寄存器/occupancy 限制 | 仍未单独验证（因 T5 已判不可行，不再必要�?|
| host dispatch/launch gap | span 层面已证主导（GPU 忙碌�?~10%）；host gap 绝对值小�?44-349us/窗） |
| E7 噪声/顺序效应 | 仍存在（p90 �?1.0），但被绝对锚点带覆�?|

## 7. 当前任务状态（�?GitHub 对齐�?

| 阶段 | 状�?|
|---|---|
| Phase 0 审计与基�?| DONE，STRICT_CLOSED |
| T1 Phase 1 审批�?| DONE；Issue #1 �?`T2_DONE / PHASE1_T2_COMPLETE` 关闭（PS §42�?|
| T2 profile 工具�?Smoke | DONE，Issue #2 已关�?|
| T3 审批�?+ Gate A | DONE；Gate A PASS（PS §47），Issue #3 曾为 `GATE_A_AUTHORIZED` |
| **T3 正式归因矩阵** | **DONE�?026-11-30）：`DIAGNOSTIC_COMPLETE_WITH_MECHANISM`**；用�?P0 + PS §48 授权；E13；CA×3/RM/EA/DA/Plan 五角色闭环；Issue #3 应更新为 `T3_DONE_DIAGNOSTIC_COMPLETE_WITH_MECHANISM` 并关�?|
| T4 独立配对 TPOT | **STAT_DONE�?026-12-01）：r2 confirmatory L128 n=50 geo 1.0856 CI [1.0255,1.1577]、L512 n=50 geo 1.0249 CI [0.9779,1.0823] —�?�?`GATE_12X_NOT_SUPPORTED`�?.2× 未获支持；非 speedup 宣称；r1 并报 1.1399/1.0333 INCONCLUSIVE�?* |
| T5 recurrent 优化分支 | **SCIENTIFICALLY_INFEASIBLE**（上�?1.04-1.06× < 1.2× 门槛；Issues #7/#8/#9 相关 recurrent 方向应标注） |
| T7 研究收口 | READY_TO_DRAFT（`NEGATIVE_RESULT_WITH_MECHANISM` 候选；材料齐备�?|
| E17 T4 配对统计 n=50 | DONE；双 `GATE_12X_NOT_SUPPORTED`（L128 geo=1.0856 CI [1.0255,1.1577]；L512 geo=1.0249 CI [0.9779,1.0823]�?|
| E18 G3 质量矩阵 | DONE；全�?LAMBADA 5153 地板平行，非劣性未�?|
| E19 G1 340M 同架构族 | DONE；CROSS_MODEL_REPLICATED�?40M + Kestrel�? checkpoint 家族�?|
| E20 G5 插件与替�?| DONE；P3 NO_EFFECT / P1 GUARDRAIL_FAIL / P2 CAPTURE_INFEASIBLE |
| E21 G1Q NLL 地板门槛 | DONE；ABORT_FLOOR 未触发（NLL�?.52 << 9.5�?|
| E22 G1B 1.3B 社区 checkpoint | DONE；接受度 PASS |
| E23 Kestrel tied embeddings | DONE；fused/two_pass 2.81e-6，tied embeddings 不影响正确�?|
| OPT-3 Launch-gap 直测 | CLOSED=`OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`；D=1.864�?.110 |
| OPT-4 双分�?GEMV | CLOSED=`OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE`；SUB_ROOFLINE 0.568 / MEMORY_BOUND 0.625，不做单一强标�?|

管理同步�?026-11-30 更新）：正式 T3 已执行完毕；本轮新增 `FORMAL_T3_RUN_PLAN.md`、E13、`reviews/{ca_formal_plan,ca_formal_diff,ca_formal_post,rm_formal_post,ea_formal_signoff,ea_formal_smoke,ea_formal_results,da_formal_verdict,plan_next_steps}.md`；Issue #3 待以 `T3_DONE_DIAGNOSTIC_COMPLETE_WITH_MECHANISM` 关闭�?7/#8/#9 �?recurrent 方向标注 infeasible�?

## 7.5 Phase II 状态（2026-12-05�?

| 阶段 | 状�?| 说明 |
|------|------|------|
| **P1 Static-State 设计** | **DONE�?026-12-05�?* | CA CONDITIONAL PASS �?EA SIGN_OFF �?DA APPROVED�?/6 CPU tests PASS；`StaticStateArena` 设计完成 |
| P2 Graph Capture Smoke | PENDING | 需新授权包（CA/EA/DA/RM/PS）；P1 完成后可启动 |
| P3 Launch-Overhead | COMPLETE (verified local speedup) | E28: two protocol bugs fixed (decode-step misalignment; arena conv_hist FP32->BF16); isolation C0-C4 all exact; 50/50 seeds PASS, geo 5.395x CI [5.313, 5.482], logit rel-L2=0, state exact; `TPOT_SPEEDUP_LOCAL_ONLY` in T9 |
| P4 Small-Kernel Fusion | COMPLETE | `fused_conv_update.py`; kernel 2.93x, 18/18 correct, conv-only decode 1.068x (P5 v5); 144 fewer launches/step |
| P5/P6 Independent Validation | COMPLETE (gate supported) | P5 three-arm 1.044/1.115x; P6 v4 end-to-end graph 4.838x [4.647,5.024] median decode TPOT, gate SYSTEM_GATE_SUPPORTED (CI lower>1.2, graph==eager 50/50); `PHASE_II_P6_AUTHORIZATION.md` |

**P1 交付�?*�?
- `src/models/static_state_arena.py`：固定地址 state arena，in-place 更新
- `tests/test_static_state_arena.py`�? �?CPU tests，全�?PASS
- `docs/P1_static_state_design.md`：设计文档（memory layout、pointer stability proof、fallback spec�?
- `audit/{ca_p1_design.md,ea_p1_tests.md,da_p1_design.md}`：审计工作文�?
- `reviews/{ca_p1_design.md,ea_p1_tests.md,da_p1_design.md}`：最终签署报�?

**P1 关键发现**�?
- 当前 `triadic_gdn_decode.py` 每步 rebind `st["S"]` �?`st["conv_hist"]`，使 CUDA Graph replay 不合�?
- `StaticStateArena` 通过 pre-allocate + in-place update 消除 rebinding
- Pointer stability �?200 �?empirical test 验证
- Memory budget �?dict-based state 完全相等

**下一�?*：P2 CUDA Graph Capture Feasibility Smoke（需新授权）

## 8. 潜在贡献层次

1. **已技术贡�?*：面�?Triadic GDN recurrent decode �?single-read fused Triton kernel，SM86 上相�?two-pass 1.809×，reference correctness 对齐�? spills�?
2. **潜在系统研究贡献**：局部算子加速向模型 decode 性能的传递边界；�?T3 证明 recurrent 占比�?其他阶段主导，可形成有证据的系统结论�?
3. **潜在负面结果贡献**：若算子加速真实、独立配对确认模型收益有限、机制明确、排除了正确�?测量错误、给出适用边界，则可形成“Local kernel acceleration does not necessarily translate into model-level decode acceleration”。若机制未解，只能称机制未解的负面结果�?

四种出口：机制明确且收益有限 / 机制未解且收益有�?/ INCONCLUSIVE / 有限范围内正向系统证据�?*不预先决定必须正向�?*

## 9. 下一步（最新指导）

1. **不继续堆 tile 参数，不重跑 benchmark，不优化 kernel�?*
2. 只执行已授权�?**Gate A**：L=64、S=2、fused/two_pass，检�?7 个阶段标签是否可识别；不通过�?`DIAGNOSTIC_INCONCLUSIVE`�?
3. Gate A 通过后，另行审批正式 T3；再依结果决定是否提�?T4 独立配对方案�?
4. Issue #2 已关闭为 T2 DONE；Epic #6 已同步完整执行树；新�?#7�?9 条件优化任务�?
5. 所有后续实验须�?Smoke �?CA �?EA �?PS �?RM �?全量 �?DA �?CA/PS，任何审计不可省略�?

## 10. 最终判�?

> **永久边界（截�?2026-12-05 不变�?*：Stage7=`BLOCKED_BY_ENV`；Stage8=`CLOSED_NO_GO`；E2/E8 golden=`PRE_GENERATED_FROZEN_UNUSED`（未使用，不纳入结果）；系统门槛 FAIL / NO-GO�?.03× < 1.2×）；模型质量非劣�?*未正式证�?*（受控检查仅见地板平行）；已读全�?6�?
> Git 历史清理�?026-12-05）：大文件约 1.4 GB 从仓库历史中移除；HEAD `8639bc0` 为清理后干净根提交。本文件基线提交 `2c1bf77` 在清理前；当前工作基�?`8639bc0`�?

- Kernel engineering�?*已有明确成果**�?
- Model-level performance�?*尚未成功**，实测约 1.03×，门�?1.2× FAIL / NO-GO�?
- Scientific explanation�?*最重要工作已完�?*（T3 正式归因矩阵 + E14 真实堵塞点裁定），形成有证据的系统结论�?
- 一句话�?*SEAL 已有一个有效的算子优化方法�?.809× 算子级），但无足够证据证明系统优化成功（1.03× 模型级）；T3/E13/E14 已解释收益损失机制（recurrent 占比极小 + mode-independent 阶段主导），T5 recurrent 分支科学上不可行�?*

## 参考依�?

- Triadic Linear Attention: arXiv:2609.36529�?
- FLA Triadic GDN 实现：`third_party/flash-linear-attention/fla/ops/triadic_gdn/`（chunk/naive，无 fused_recurrent）�?
- 作�?CuTe implementation：仅 SM90/SM100/103�?
- 项目内部证据：`FINAL_REPORT.md`、`AUDIT_CLOSURE.md`、`PHASE1_APPROVAL_PACKET.md`、`T3_APPROVAL_PACKET.md`、`reviews/`、`results/end_to_end/`�?


## 11. 后续执行树与本轮状态修订（2026-11-27�?

- 完整依赖/结果分支/瓶颈优化计划�?`NEXT_PHASE_EXECUTION_TREE.md`（planning-only，不扩展实验授权）�?
- 计划文档提交：`feb77c4e870d695eadab3e95a2a8e4ce74180be0`；本状态修订随后提交�?
- Gate A 是当前唯一已授权的实验（PS §43）；执行前仍须按 §43.3 完成 CA diff 审查、EA SIGN_OFF，并核实 PS 授权有效�?
- Gate A 通过后也不能自动开始正�?T3；必须由 PS 重新签署正式 T3。T4、优化实施和优化�?TPOT 分别走新审批�?
- T3/T4 之后若有证据支持可干预瓶颈，最多两轮、一次一个机制的优化分支，任务为 Issues #7�?9；局部加速不能替代模�?TPOT CI�?
- 更正说明：PS §45.3 中“RESEARCH_STATUS.md 仍为未跟踪文件”的记录已过时；该文件已在提�?`e50f91039e4bf29b8fff45b8b7307cc488daea10` 中纳入版本控制。此处仅修正文档状态，不覆写历史审计记录或 PS 决策�?

## 12. 真实堵塞点已裁定�?026-11-30，E14，追加节�?

- **wall �?*：host launch/dispatch �?TPOT �?5.0-52.2%（下界；原始 kernel-sum/TPOT=0.4782-0.5503 落预注册中分�?`MIXED_GPU_LAUNCH`；CUPTI 膨胀使真�?launch 份额可能更高）；kernel-window busy 11.8-13.1%；~1,347-1,371 kernels/step（三条小核链 936/step：conv/output_norm/gate，median 8.7-11.7µs）�?
- **GPU 计算�?*：GEMV/GEMM 权重流家�?75.0-77.6% exec（MLP 42.5-45.2% 最�?+ qkv 14.7-15.9% + o/gate 16.5-17.8%）；top kernel = BF16 gemv2T + CUTLASS GEMM；recurrent_kernel �?9.9-11.5%（与 E13 TPOT 4.0-4.3% 口径自洽）�?
- **roofline**�?66.1MB/token ÷192GB/s�?.99ms vs TPOT 153.7-158.3ms �?gap 38.5-39.8×�?
- **H1-H8 终裁**：H1/H7 PARTIAL、H2-H6/H8 CONFIRMED（附 EA §F 六项修正全文�?E14）；H1/H2/H3 计数预测被证伪均如实记录�?
- **任务状态更�?*：T3 归因=已闭环（E13）；真实堵塞�?已裁定（E14）；**T7 升级为起草含两级堵塞点的 `NEGATIVE_RESULT_WITH_MECHANISM`**；OPT-3（launch-gap 无插桩直测）/OPT-4（GEMV 权重�?microbench）为增强非必需、旁挂新五角色闭环�?
- 红线：census≠TPOT/CI；原始值为 GPU 上界/launch 下界；profile wall≠TPOT；无 speedup/门槛宣称；永久边界全部不变�?

## 13. 文献档位更新�?026-11-30�?

- 已读全文 **0 �?6**（核�?1 + 相关 5），全文笔记 `LITERATURE_FULLTEXT_NOTES.md`、档位更新记�?`RELATED_WORK.md` §6�?
- ACL 差距维度 #8（文献深度）�?�?�?◐（6 篇全文级；剩�?4 篇摘要级按需补读）�?
- 永久边界不变�?

## 14. OPT-3 直测升级�?026-12-01�?

- 论文主结果升级：host launch/dispatch �?5.0-52.2% 下界获得**无插桩直接计�?+ E14 联合裁定**支撑�?/8 LAUNCH_BOUND_CONFIRMED_JOINT、D=1.864-2.110、直测精确区�?47.39-53.64% 并列引用）；证据形态升级、数值不升级�?
- OPT-3 CLOSED=`OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`；OPT-4（GEMV microbench）为下一新五角色闭环�?
- K 稳定�?未获确认"�?E7 �?OUT-LOW（fused L128 �?.70%/�?.54%）如实披露；冻结 21/21、determinism 4/4�?
- 永久边界不变�?

## 15. OPT-4 双分支直测（2026-12-01�?

- OPT-4 CLOSED=`OPT4_DONE_DUAL_BRANCH_ENDPOINT_SENSITIVE`：r1 0.5683 SUB_ROOFLINE / r2 0.6253 MEMORY_BOUND 并报，跨越由 gate_up �?family 1.67× 漂移驱动、反事实 0.5996/0.5913 �?<0.60、不做单一强标签�?
- �?family（lm_head/qkv/gate_up r2）近 D2D 拷贝隐含总流量量级（89.4-89.5GB/s 载荷�?×�?79≈spec 93%）；�?family 远离 roofline。isolated 每步权重�?6.3-8.3% of A/step（乐观下界≠in-situ），佐证 in-situ 读数被非执行因素主导；mlp 反差备忘 closed (partially explained)�?
- 冻结 22/22；四项披露如实（smoke 复审追溯性说明、拒覆盖预检�?.55%/10.03% 双口径、gate_up 漂移）�?
- 下一主线：artifact 打包（纯 CPU）→ ACL 差距再闭合；永久边界不变�?



## 16. P6-v4/v5 status update (2026-12-08, NP)

**Scope**: supersedes the Phase II rows in section 7.5; the body above is historical.

| Stage | Status | Evidence |
|---|---|---|
| P1 Static-State | DONE (2026-12-05) | CA/EA/DA; 6/6 CPU tests |
| P2 Graph Capture | DONE (2026-12-04) | p2_full_20261204_205406.json, 3/3 PASS |
| P3 Launch-Overhead | DONE (idle rerun) | p3_tpot_20261207_222007.json, 5.395x [5.313, 5.482], 50/50 exact |
| P4 Small-Kernel Fusion | KERNEL DONE; n=50 pending | 18/18, 2.93x kernel, 1-seed smoke 1.088x |
| P5 Three-way | DONE (v4/v5) | 1.035x/1.114x (v4), 1.044x/1.115x (v5); conv 1.068x |
| P6 End-to-End | **v5 ACTIVE; five-role SIGN** | p6_full_v5_20261208_224416.json, **4.774x [4.603, 4.940]**, full-state 5/5, gate SYSTEM_GATE_SUPPORTED, correctness 50/50; v4 4.838x historical for its legacy protocol |

**P6 details**: v5 is the protocol-corrected active result (127-token prefill + 128th prompt token as first decode input; seeds 20264302-51; `p6_full_v5_20261208_224416.json`, `p6_full_state_v5_20261208_224939.json`, `p6_v5_manifest_v2.json`, `p6_v5_provenance_v2.json`; CA/EA/DA/RM/NP SIGN; paper updated). v4 authorization frozen 2026-12-08T00:10:33Z; v4 launched 00:10:43Z; seeds 20263702-51; graph vs fused-conv 4.5105x [4.3434, 4.6743]; v1/v2/v3 exploratory only; gate derivation `p6_gate_derivation_v4b_20261208_082040.json`; manifest `e28_run_manifest.json` n=19.

**Open**: v4/v5 closed; five-role v5 signatures complete; paper activated. Residual: cross-model runtime (blocked, not infeasible) and low-severity evidence-metadata hygiene.

**Boundary**: Phase I operator 1.809x and model 1.026-1.033x remain paired; P6 ratio is not composed with them.


## 17. E30 status (2026-12-08, exploratory closure)

**Scope**: exploratory cross-model checks and INT8 weight-only Direction C. Five-role SIGN (CA/EA/DA/RM/NP); no paper claim.

| Check | Result |
|---|---|
| Fused conv kernel, synthetic C=3072/D=256 | 2.91x, rel-L2 0 |
| Adapter session fused vs two-pass, n=6 | GDN-340M 1.079x [1.028, 1.130] (t-CI lower 1.006, borderline); Kestrel 1.039x [0.990, 1.077] (not significant) |
| Graph capture on adapter path | not implemented (unpinned token tensor; state rebind needs arena port) |
| INT8 GEMV, block_n=16, 3 reps | lm_head 1.75x [1.71, 1.88]; others median 0.75-1.22x (run range 0.67-1.62) |
| Corrected NLL, 1024 tokens | +0.00068 nats [-0.00293, +0.00420] (supporting only) |
| Pre-registered logit-drift gate | 0.00556 > 1e-3 -> **Direction C STOPPED** (`PHASE_II_PLAN.md:76`) |

**Evidence**: `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md`; `results/manifests/e30_run_manifest.json` (24 entries) + `e30_provenance.json` v6 + `e30_artifact_status_20261208.json`; five group audits `reviews/group_audit_*_20261208.md`; role reviews `{ca,ea,da,rm,np}_direction_c_20261208.md`.

**Boundary**: Direction C is closed as an honest negative; the arena port is deferred/not authorized. No model-level INT8, quality-preserving, cross-model graph, or 1.45x x 4.84x composition claim.
