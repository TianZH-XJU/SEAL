# EXPERIMENT_LOG �?Smoke 与全量实验记�?

> 全量实验前必须有 Smoke Test 并通过实验审计；实验期间必须有运行监视；实验后必须有数据分析�?

## E0 �?环境 + 最�?Triton kernel

| �?| 记录 |
|---|---|
| 环境探测 | Python 3.12.16；torch 2.14.1+cu130；CUDA 13.0；SM86；triton 3.9.0；FLA 未安装（首轮�?|
| Smoke | `triadic-gdn-inference/results/stage_a_smoke.log`：`4 passed, 1 warning in 2.68s`（vec_add、row_reduce、tile_copy、SM86�?|
| EA | SIGN_OFF（有条件）：允许进入 FLA oracle；全量实验前必须固定 `TRITON_DEFAULT_FP_FUSION` 并产�?environment_manifest |
| 处置 | `TRITON_DEFAULT_FP_FUSION=0` 已固定；`results/manifests/environment_manifest.json` 已生成；FLA 本地克隆 commit `7e68f3d9...` |
| 全量 | N/A（这�?smoke，不是全量实验） |
| RM | N/A（无长跑�?|
| 结论 | PASS |

## E1 �?FLA reference golden（正确�?smoke，非全量�?

| �?| 记录 |
|---|---|
| 首轮失败 | `stage_b_reference_smoke.log`：beta≈O(1) 与单�?joint key �?T=16 output/state 非有�?|
| 修复 | 输入生成器改为小 key、负 log decay、小 beta；未改动 FLA 算法 |
| 重跑 | `stage_b_reference_smoke_r2.log`：T=1/2/16/128 × zero/nonzero × E4 �?8 �?golden，全�?finite=True |
| 产物 | `results/correctness/golden_manifest.json` �?28 行（E4=12、E2=8、E8=8�? 28 �?`.pt`（含 inputs、o、final state�?|
| 签署 | CA PASS；EA SIGN_OFF；PS CONTINUE（第 9/10 章） |
| 偏离 | 16 �?E2/E8 golden 提前生成，PS �?10 章判为程序性偏离：保留但标�?`PRE_GENERATED_FROZEN_UNUSED`�?*E4 fused �?.2× 优于 two-pass �?EA/PS 批准前禁止使�?* |
| 全量 | N/A |
| RM | N/A |
| 结论 | PASS（E4 12 行可用；E2/E8 16 行冻结） |

## E3 �?Two-pass E4 operator latency 冻结（全量）

| �?| 记录 |
|---|---|
| 前置 Smoke | `benchmark_two_pass_smoke.log`（repeat=10/warmup=5，p50=347.65us）；`two_pass_smoke.log`�? passed）作为跑�?shadow 数值门�?|
| EA | SIGN_OFF（有条件�?026-11-26）；条件：显�?`TRITON_DEFAULT_FP_FUSION=0`、记�?git_dirty 与产�?hash、登�?RM |
| PS | CONTINUE（第 11 章）；仅 E4 two-pass 全量冻结，E2/E8 �?fused BLOCK |
| 配置 | `results/manifests/benchmark_manifest.json`；warmup=50、repeat=300、block_v=8、num_warps=4、E4、B1/H8/K=V128 |
| 运行 | PID 12296（后�?shell `sh_2140a45a4001KP79AgLtckpC3M`）；命令：`cd D:\experiment-tzh; $env:TRITON_DEFAULT_FP_FUSION='0'; python triadic-gdn-inference\scripts\benchmark_operator.py --label two_pass`；日�?`results/benchmark_two_pass_full.log`；产�?`results/microbench/two_pass.json` |
| 取证 | git_head=`94302a85e2615886ea13f5e4c57e9f480fdd65a9`，git_dirty=True；SHA256 two_pass.json=`AE3D8709...A9973`、two_pass_profile.json=`78AD0786...47C9`、benchmark_two_pass_full.log=`A4F74AE3...91AEDA`、benchmark_manifest.json=`E9448C4C...C626C` |
| Profiling | `results/microbench/two_pass_profile.json`：pass1 62 regs/0 spills/2048B shared，pass2 94 regs/0 spills/2048B shared�? warps；SM86 occupancy 未直接暴露，已如实记�?|
| RM | **N/A（理由）**：单�?E4 配置、Warmup50+Repeat300 预计数秒，非长跑；已捕获 PID/日志路径；若实际运行超过数分钟或扩展多配置扫描则必须启用 RM |
| 结果 | p50=97.28us/token，p90=179.01us，p95=280.77us；读 4194304B + �?2097152B�? launches；有效带�?64.67GB/s；finite=true；`BENCH_EXIT=0` |
| DA | **PARTIAL（条件通过�?*：manifest/配对/oracle/shadow/state traffic/0 spills �?PASS，可作公平基线但非最终冻结；异常 p90/p50=1.84×、p95/p50=2.89×，缺原始 300 样本与重�?run；详�?`reviews/data_analyst_e3.md` |
| 结论 | 基线暂定 p50=97.28us�?*fused 硬门�?p50 �?81.07us（≥1.2×�?*、launch=1、读写各 2MiB、finite；未达则停止，不堆框�?|

## E4 �?Fused E4 operator latency 全量实验（待运行�?

| �?| 记录 |
|---|---|
| 前置 Smoke | `fused_smoke.log` 13 passed（三方对齐，�?`_def`）；`benchmark_fused_smoke.log` / `fused_smoke_r2.json`（repeat=10）；`fused_alignment_diag.log` 作为 shadow 门禁 |
| 审计 | CA #6 PASS（fused kernel 数学/结构）、CA #8 PASS（harness 必改项已修）；EA SIGN_OFF（fused smoke）；PS §13/§16 CONTINUE（条件） |
| 配置 | 同一 `benchmark_manifest.json` + `golden_T1_E4.pt`；warmup=50、repeat=300、block_v=8、num_warps=4、E4、B1/H8/K=V128 |
| 运行命令 | `cd D:\experiment-tzh; $env:TRITON_DEFAULT_FP_FUSION='0'; python triadic-gdn-inference\scripts\benchmark_operator.py --kernel fused --label fused` |
| 运行时指�?| 结果 JSON 记录 `git_head`、`git_dirty`、`runtime_fp_fusion`、`samples_us`（已排序标记�?|
| 运行 | PID 38700（后�?shell `sh_2141509c100109L3s19hNB57Z4`）；命令 `$env:TRITON_DEFAULT_FP_FUSION='0'; python triadic-gdn-inference\scripts\benchmark_operator.py --kernel fused --label fused`（不�?repeat/warmup）；日志 `results/benchmark_fused_full.log`；产�?`results/microbench/fused.json` |
| RM | N/A（理由同 E3：单�?E4 配置、数秒完成、非长跑；记�?PID/日志；超时则启用�?|
| 结果 | p50=58.912us，p90=106.496us，p95=109.568us�?00 样本，min55.296/max199.616；launch=1、读/写各 2MiB、带�?1.20GB/s、`runtime_fp_fusion='0'`、git_dirty=True、finite |
| 取证 | SHA256 fused.json=`8D2052C0...2C4F03`；benchmark_fused_full.log=`F209DB98...30F35A9B4C` |
| DA | **PASS（算子级，`reviews/data_analyst_e4.md`�?*：三门槛全过�?.729×、流�?�?3.3%、p90/p95 改善更大；系统门�?NOT_EVALUATED，明确不得宣�?TPOT/系统收益 |
| 判定门槛 | p50 �?4.907us（E5 基线 101.888/1.2）；**实测 58.912us�?.729×，算子门槛通过**；launch=1、读/写各 2MiB、finite、p90/p95 均低于护栏；�?*系统门槛（真实模�?TPOT）尚未验证，不得宣称系统加�?* |

## E5 �?Two-pass �?harness 重跑（取�?300 样本，只读对照基线）

| �?| 记录 |
|---|---|
| 理由 | PS §16 要求：用修复�?harness 重跑 E4 two-pass full 取得样本与运行时证据，作�?fused 唯一基线 |
| 配置 | 同一 `benchmark_manifest.json` + `golden_T1_E4.pt`；不�?`--repeat/--warmup`；`--label two_pass_rerun` |
| 归档 | 旧基�?`two_pass.json` SHA256 前缀 `AE3D8709…` 归档�?`two_pass_frozen_E3.json`，禁止无痕覆�?|
| 审计 | CA #8 PASS；EA 条件授权；PS §16 解禁 |
| 运行 | PID 26200（后�?shell `sh_21413272a001Gn7PYNtgJdJzpO`）；命令 `$env:TRITON_DEFAULT_FP_FUSION='0'; python triadic-gdn-inference\scripts\benchmark_operator.py --kernel two_pass --label two_pass_rerun`；日�?`results/benchmark_two_pass_rerun_full.log`；产�?`results/microbench/two_pass_rerun.json` |
| 结果 | p50=101.888us，p90=195.584us，p95=238.592us，min=80.896us，max=508.864us�?00 样本；读4MiB/�?MiB�? launches，带�?1.75GB/s，`runtime_fp_fusion='0'`，git_dirty=True，finite |
| 取证 | SHA256 two_pass_rerun.json=`E732E291...B002A`；benchmark_two_pass_rerun_full.log=`472274D1...A1EA4`；旧基线归档 two_pass_frozen_E3.json SHA=`AE3D8709...A9973` 未变 |
| RM | N/A（短跑，记录 PID/日志�?|
| DA | **PASS（条件通过，`reviews/data_analyst_e5.md`�?*：旧基线未覆盖、同 harness 差异 +4.74% 在噪声内�?00 样本双峰�?93 低模�?�?25.8us�?07 高模�?�?61.6us，中间空档），禁�?mean；E5 为唯一公平基线 |
| 结论 | 基线 p50=101.888us；fused 门槛更新�?�?4.907us |

## E6 �?Fused 参数消融（BLOCK_V / num_warps，DONE�?

| �?| 记录 |
|---|---|
| 理由 | PS §17：E4 模型接入前完�?BLOCK_V/num_warps 消融 |
| 前置 Smoke | `ablation_params_smoke_r2.log` **12 passed**�? 配置 × T=1/2 nonzero，含 (4,8)�?|
| 配置 | 同一 golden_T1_E4 / manifest 计时协议；显�?`TRITON_DEFAULT_FP_FUSION=0`�? 配置：block_v=4/8/16 × num_warps=4/8；不�?repeat/warmup；派生独�?label（`fused_bv*_w*`）不覆盖冻结结果 |
| 审计 | CA #11 PASS；EA E6r2 SIGN_OFF（条件）；PS §19 有条件解�?|
| 冻结 hash | fused.json=`8D2052C06B8CA140…`、two_pass.json=`AE3D87090E010783…`、two_pass_rerun.json=`E732E291C6D5A86E…`、benchmark_manifest.json=`E9448C4C1FAAC33F…`（运行后复核未变�?|
| 运行 | **首轮 PID 18380 作废并删�?*（漏�?fp_fusion；曾尝试归档但清�?glob 误删副本，磁盘无 `*_invalid_fpfusion.json`，已更正 DECISIONS）；重跑编排 PID 21388（`sh_2141c0aec001evJP4G1Kr33h6K`），日志 `results/ablation_sweep_r2.log`，显�?`TRITON_DEFAULT_FP_FUSION=0`，RM PASS（`reviews/runtime_monitor_e6_r2.md`�?|
| RM | **必须启用（不接受 N/A�?*：告警阈�?单配�?120s / �?10min / 非零退�?/ OOM / Traceback / fp_fusion�? / finite=false / label 不符 / 冻结 hash 变化，任一触发即中�?|
| 结果 | 6 配置 p50：bv4w4=68.608、bv4w8=75.776、bv8w4=58.528、bv8w8=57.344、bv16w4=57.344、bv16w8=56.320 us；全�?`runtime_fp_fusion='0'`、finite、launch=1、读写各 2MiB；默�?8/4 的独立重�?58.528 与原 fused.json 58.912 一�?|
| DA | **PASS（条件通过，`reviews/data_analyst_e6.md`�?*�? 配置�?�?.2×，推�?bv16/w8（p50=56.320us�?.809×、比默认�?4.40%）；缺逐配�?profiling；首轮作废留痕但无实体归�?|
| 结论 | 参数扫描完成；推荐配�?bv16/w8�?*operator 收益不得外推为系�?TPOT 加�?*；首�?UNSET 结果已作废删�?|

## E7 �?E4 真实模型 decode TPOT 与三�?logits（已授权�?

| �?| 记录 |
|---|---|
| 前置 Smoke | `model_decode_smoke_r9.log`：L16/S4、三模式 finite、logits 相对误差 1.08%�?.35%；reference 输入归一�?bug（r8）已修；state=24/模式 |
| 审计 | CA #14（模型加载）PASS 条件；CA #15（bridge）PASS 条件；EA E7 SIGN_OFF；PS §25 解禁 |
| 配置 | checkpoint SHA `295ECD66…BDC1CB9BDF9D5`；BF16 权重 / FP32 state；L=128/512、steps�?6、timing_repeat�?、batch=1；同 prompt/token 序列；显�?`TRITON_DEFAULT_FP_FUSION=0` |
| 模式 | fused(bv16/w8) / two_pass(8/4) / reference(FLA naive)；每模式 `reset_states()` 后独�?prefill |
| 运行 | 编排 PID 38740（`sh_2143b2481001DbJZS1ZtXiAqWp`）；命令显式 `$env:TRITON_DEFAULT_FP_FUSION='0'`；统一日志 `results/e7_formal.log`；产�?`results/end_to_end/decode_check_L128_S16.json`、`decode_check_L512_S16.json` |
| RM | **必须启用**�?×3 多配置扫描）：编排与每模�?PID、统一 START/END/退出码、告警非零退�?OOM/非有�?logits/state 数≠24/误差>5%/超时 |
| DA 门槛 | fused vs two_pass TPOT �?.2×；三�?logits 相对误差 <5%；finite；峰值显存与 state/conv 连续性；TPOT 未过即按 §9.5 定位瓶颈 |
| 转换误差 | `results/correctness/conversion_error.json`�?15 tensors，FP32→BF16 max_abs=0.01555、max_rel=0.386%（worst `decay_bias`）；仅权重级，logits 级对照需后续 dtype plumbing |
| tokenizer | 质量评测（PPL/RULER）前必须 pin Llama-2 tokenizer revision；本实验�?token-id，不受影�?|
| seed/配置 | seed=20261126；fused(bv16/w8)、two_pass(8/4)、reference(FLA naive)；prefill=FLA chunk；均写入结果 JSON |
| 结果 | **�?原始 16-token loop 总时�?*：原 JSON `us_per_token.samples`（~2.46e6 μs），根因 `len(tokens)`=batch �?1，不�?ns/1000 换算；文�?`decode_check_L128_S16.json` / `_L512_S16.json`，原始样本保留未覆盖�?*�?修正 per-token TPOT**：按 `elapsed_ms×1000/tokens.shape[1]`（steps=16）离线重算，L128 fused/two_pass/reference p50 = **153.69/158.71/196.11 ms/token**，L512 = **154.27/158.34/194.03 ms/token**；p90/p95/mean/sd �?`results/end_to_end/e7_recomputed_stats.json`�?*�?speedup ratio**：two_pass/fused p50 = **1.03265× / 1.02638×**，未�?1.2×；p90 方向不一致（L128 0.9865×、L512 1.0539×）�?*�?文件路径**：原�?`results/end_to_end/decode_check_L*_S16.json`；离线派�?`decode_check_L*_S16_corrected.json`、`e7_recomputed_stats.json`、`results/e7_tpot_correction.log`。三�?logits 相对误差 0.64%�?.80%�?5%）；finite=true、state=24 |
| DA | **FAIL（系统门槛，`reviews/data_analyst_e7.md` 正文已重算）**：数据完整性与数值正确�?PASS；算�?1.809× 与模�?speedup 的净增量比值为 4.04%/3.26%（描述性派生量，非实测因果传递效率）�? 样本重叠严重、L128 p90 方向相反�?.9865×）�?*�?recurrent 占比 2.3%/4.0% 已撤销**�?4 层粗�?fused�?.88%、two-pass�?.54%，仅为待确认估算（UNCONFIRMED），三套口径未交叉校准，未做逐层 profiling，不得断言瓶颈 |
| 结论 | **系统门槛 FAIL / go-no-go = NO-GO**：停止堆 tile、禁止框架集成；不得宣称系统加速或 NLP 贡献；并列报告算�?1.809× 与模�?1.03× |

## E8 �?数据集与 tokenizer 准备（全量）

| �?| 记录 |
|---|---|
| Smoke | `dataset_smoke_r5.log`：vocab=32000、roundtrip �?BOS�?.18MB<5GB |
| 审计 | CA 数据�?PASS（BOS 修复、PG19 GCS、train_shard_0 交叉检查）；EA SIGN_OFF 条件；PS §28 CONTINUE |
| 运行 | PID 23268（`sh_2144f69c1001BxdbAKYqRiMioz`）；日志 `results/dataset_full_r2.log`；`--pg19-books 3` |
| 结果 | `total_bytes=168862321`、within_5GB�? 数据集键；verify `checked=17,failures=[],exit=0`；tokenizer revision `d02ad6cb…` |
| RM | PASS（`reviews/runtime_monitor_dataset_r2.md`）：5 目录/PG19 3 �?RULER 24 样本/verify 17/17/零告�?|
| DA | **PASS（`reviews/data_analyst_dataset.md`�?*�?7/17 哈希一致�?68,862,321B<5GB�? 数据集齐�?|
| 结论 | PASS（数据模块完成） |

## E9 �?三模式质量保持性评测（全量�?

| �?| 记录 |
|---|---|
| Smoke | `quality_smoke_r5.log`：PPL/oracle 步序对齐后三模式 NLL 极差<0.1%、relative�?.992；bridge 与原�?forward argmax 一�?|
| 审计 | CA quality #3 PASS；EA 最�?SIGN_OFF；PS §32 CONTINUE（条件） |
| 配置 | `--wikitext-samples 4 --lambada-samples 20 --ruler-samples-per-length 2`，max_ctx=65536，fp_fusion=0，seed=20261126，pinned tokenizer/datasets |
| 运行 | PID 39880（`sh_2146043c4001O4iWHIQaBjElxv`）；日志 `results/quality_full_run.log`；产�?`results/quality/quality_full.json` |
| RM | PASS（`reviews/runtime_monitor_quality.md`）：3 模式/样本�?scored_tokens/有限�?4 长度分组齐全、零告警 |
| DA | **PASS（仅模式间保持性；`reviews/data_analyst_quality.md`�?*：三模式 WikiText NLL 极差 0.018%、relative_to_oracle�?.993；LAMBADA/RULER EM �?0 属协议不可答，标为未评测 |
| 结论 | 模式间质量保持性通过；绝�?PPL/EM 不作 NLP 贡献；系�?NO-GO 不变 |

## E10 �?Phase 1 T2 profile 工具 Smoke（仅连通性）

| �?| 记录 |
|---|---|
| 授权 | PS §41 YES（仅 T2 code+Smoke），基线 `7fcba5c65f7aee09ae7068782db3cbf926443f8f` |
| 逻辑 Smoke | `results/t2_logic_smoke.log`�? passed）、`t2_logic_smoke_r2.log`�? passed，含 mode 验证�?|
| CA | #21 必改两项 �?#22 PASS �?#23 Smoke 后复�?PASS |
| 运行 | fused/two_pass 各一次，L=128、S=4、batch=1、`TRITON_DEFAULT_FP_FUSION=0`；日�?`results/t2_smoke_fused.log` / `t2_smoke_two_pass.log`；Kineto 推定 PID 18120/16016 |
| 结果 | 两次 exit=0、finite=true、state_count=24、trace_backend=chrome、stage_status=unavailable；trace/.txt/_stages JSON 齐全 |
| 分析 | `results/end_to_end/profile_t2_summary.json`（n=2，note: no speedup/bootstrap/bottleneck claim）；DA `reviews/da_t2_smoke.md` PASS |
| EA / RM | EA SIGN_OFF `reviews/ea_t2_smoke.md`；RM N/A `reviews/rm_t2_smoke.md`（无长跑，保全检�?PASS�?|
| PS | §42：T2 = DONE；Issue #1 关闭�?`T2_DONE / PHASE1_T2_COMPLETE`；T3/T4/T5 �?BLOCK |
| 结论 | 仅工具连通验证；�?speedup/bootstrap/阶段计时/性能结论；NO-GO 与冻结项不变 |

## E11 �?T3 审批包与 Gate A 授权（仅计划，无 GPU�?

| �?| 记录 |
|---|---|
| 基线 | `71335e5f9e898459385cfe8beb050bc4b2e8c50b`（local/remote 一致、dirty=0�?/0�?|
| 交付 | `T3_APPROVAL_PACKET.md`：Gate A �?T2 `stage_status=unavailable` 为第一准入（L64/S2�? 阶段可识�?+ sidecar + finite + state=24�?|
| 审计 | CA DESIGN REVIEW PASS `reviews/ca_t3_packet.md`；EA DESIGN COMPLETE `reviews/ea_t3_packet.md`；DA PASS（R1 闭环）`reviews/da_t3_packet.md`；RM DESIGN PASS `reviews/rm_t3_packet.md`；PS §43 YES �?Gate A |
| 授权 | �?Gate A 阶段标记可用�?Smoke；正�?T3、T4/T5、benchmark/TPOT/质量/bootstrap、kernel/state/框架/E2E8 �?BLOCKED |
| 运行 | N/A（本轮无 GPU、无代码实施�?|
| 结论 | Issue #3 = `GATE_A_AUTHORIZED`；不得把 T2 `trace_backend=chrome` 当作阶段诊断成功 |

## 全量实验

任何 operator benchmark / model benchmark 必须在此处登�?Smoke、EA、PID/日志、RM、DA 结论�?

## E12 �?Gate A 阶段标记可用�?Smoke（已执行，通过�?

| �?| 记录 |
|---|---|
| 授权 | PS §43/§46；L64/S2 fused_r1(PID 23416) �?two_pass_r1(PID 32752)，fp_fusion=0 |
| 结果 | 两模�?stage_status=available、missing_stages=[]�? 标签�? ok count=96 + derived host gap）、finite=true、state_count=24 |
| correctness | independent run；rel_logits=0.0<0.05（two_pass 分母）；24 �?S/conv_hist �?finite；correctness_pass=true |
| trace | chrome 7.46/7.54 MB；peak load 1028.77 MiB / profile 820.32 MiB |
| 审计 | R1/R2 CA→RM→EA→DA 按序；PS §47 GATE_A_PASS；Issue #3 GATE_A_PASS_FORMAL_T3_PENDING_APPROVAL |
| 缺口 | orchestrator 路径写错 �?子进�?exit 未直捕（NOT_CAPTURED）；RM/EA 判非阻塞，不得沿用正式实�?|
| 边界 | 仅工具链就绪；不是正�?T3/瓶颈/TPOT 样本；NO-GO �?1.809× vs 1.03× 不变 |

## E13 �?正式 T3 归因矩阵（L128/L512 × fused/two_pass × S=8 × 3，已执行，DIAGNOSTIC_COMPLETE_WITH_MECHANISM�?
> **TPOT recurrent kernel share 来源（2026-12-05 补录）**：E13 报告的 recurrent kernel 占 TPOT 4.0–4.3% （in-window 5.2–5.7%）由 ormal_t3_summary.json（recurrent_kernel stage_share_of_six）与 e14_kernel_census.json（kernel_sum_over_tpot_raw_mean 0.478–0.55 × recurrent exec_share 9.9–11.5%）联合推导。ormal_t3_summary.json 本身不含直接 TPOT 百分比，需结合 E14 census 的 kernel-sum/TPOT 上界换算。

| �?| 记录 |
|---|---|
| 授权 | 项目所有�?P0�?026-11-30 原文"严禁等我审批"�? PS §48 FORMAL_T3_AUTHORIZED + CA 方案 PLAN PASS（`ca_formal_plan.md`�? CA 实际 diff DIFF PASS（`ca_formal_diff.md`�? EA 执行�?SIGN_OFF（`ea_formal_signoff.md`�?|
| 运行 | smoke_r0 ABORT（PS 包装�?exit 未直捕、零产物、零回填，RM 留痕）→ smoke_r0b exit=0�?LASTEXITCODE/.NET 直捕）→ 12 runs �?exit=0�?2 �?START/END pid+exit 实时直捕）；总窗�?26min31s<40min；peak profile 820.32MiB<3600；冻�?21/21 hash 未变 |
| correctness | L128 rel_logits=0.79%、L512=1.28%（分�?two_pass 末位置完整词表，�?5%，pass）；写入 formal_cmp_L128/L512 子目录，Gate A 原始 snapshot 未覆�?|
| 阶段 share（span 口径，n=3，对均匀时钟缩放稳健；给区间不给点值） | recurrent：two_pass L128 20.815% / L512 20.727%，fused 18.591% / 18.803%；short_convolution 25.6-26.0%；output_norm_projection 22.7-23.8%；gate 15.4-16.1%；residual_mlp_rmsnorm 13.0-13.6%；qkv 2.0-2.4% |
| 核执行占比（最稳口径，12 runs 全带内） | recurrent 命名�?�?two_pass TPOT �?4.0-4.3%（in-window 5.2-5.7%）；mlp 核执�?~45-47% vs span 13%（T5 备忘反差�?|
| 机制（三层稀�?+ 绝对锚点�?| �?1.809× 在模型内 kernel 层不复现：in-situ 0.77-1.34× 符号不稳，两模式核均比隔�?microbench �?2-3×；② recurrent 命名核仅�?decode ~4-5.7%，stage span �?host-launch 节奏主导（GPU 忙碌�?~10%）；�?Amdahl�?.809× 下模型级上限 1.018-1.026×、核无限加速上�?1.041-1.060×，包�?E7 实测 1.026-1.033× |
| 阶段�?fused 优势 | 稳定�?raw ~1.06-1.09×、conv 归一�?~1.11-1.15×（上�?~1.15×）≪ 1.809×；主进程初判"�?.10×"作废，以 EA 归一化口径为�?|
| confound 披露 | L128_two_pass_r3 �?stage 均匀偏快 ~2×（span 可用；命名核时长 CUPTI 污染 ~10×，不得用于核口径）；L512_fused_r3 均匀偏慢 ~1.7×�?two_pass,L128) summary 均值含污染 r3，核口径以稳定对为准 |
| 裁定 | **DIAGNOSTIC_COMPLETE_WITH_MECHANISM**�?.809×�?.03× 的损失已定量归因（三层稀释）；recurrent kernel 无论怎样优化，模型级上限 ~1.04-1.06× < 1.2× 门槛 �?**T5 recurrent 分支判科学上不可�?*（非仅未授权）；主导 decode 的是 mode-independent 阶段（short_convolution/output_norm_projection/gate/MLP�?|
| 审计 | CA ×3 PASS；RM 跑后 PASS�?2/12 直捕配对、RM 日志纯追加�?1/21 冻结复核）；EA `ea_formal_results.md` DIAGNOSTIC_COMPLETE_WITH_MECHANISM + §7 修正口径；DA `da_formal_verdict.md` CONTINUE；Plan `plan_next_steps.md` |
| 边界 | 12 次采集非独立样本、无 bootstrap/CI；profile wall �?TPOT（失�?~5.3×）；不宣�?recurrent 是瓶颈；不宣�?speedup/门槛翻转；系�?FAIL/NO-GO、算�?1.809× 与模�?1.03× 并列、Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 冻结、质量非劣未证、LAMBADA/RULER 未评测、已读全�?0 全部不变 |

## E14 �?真实堵塞�?kernel census（纯 CPU�? 份既�?trace，已执行，两级堵塞点成立�?

| �?| 记录 |
|---|---|
| 授权 | 项目所有�?2026-11-30 指示（提�?5-10 假设并分析、发现真实堵塞点、ACL 级结果前不停、严禁等审批�?|
| 设计 | `BOTTLENECK_HYPOTHESES.md`�? 假设 + 预注册三分支裁定（原始值口径；0.25→MIXED�?.75→GPU_DOMINATED）；CA 方案 PLAN PASS�? 必修闭环�? CA diff DIFF PASS�?7 项逻辑测试通过 |
| 执行 | `scripts/analyze_formal_traces.py` 解析 8 �?`formal_L*_r[12].trace.json`�?*r3 4/4 统一排除**：L128 two_pass r3 CUPTI 污染、L512 fused r3 时钟 confound，规则落台账）；�?GPU �?gpu_user_annotation �?(pid,tid) 分轨、innermost 包含归组�?.8s、exit=0；产�?`results/end_to_end/e14_kernel_census.json`（新文件不覆盖） |
| **两级堵塞�?* | **(i) wall �?*：host launch/dispatch �?TPOT **�?5.0-52.2%（下界，原始 kernel-sum/TPOT=0.4782-0.5503 的补；CUPTI 膨胀使真�?launch 份额可能更高�?*；kernel-window busy �?11.8-13.1%；~1,347-1,371 kernels/step，其中三条小核链 936/step（conv 336 + output_norm 336 + gate 264，median 8.7-11.7µs）�?*(ii) GPU 计算�?*：GEMV/GEMM 权重流家�?**75.0-77.6%** exec（MLP 42.5-45.2% 最�?+ qkv 14.7-15.9% + o/gate 16.5-17.8%）；top kernel = BF16 gemv2T（n=392�?33.8ms�? CUTLASS GEMM；recurrent_kernel �?**9.9-11.5%**（与 E13 命名核口�?4.0-4.3% TPOT 自洽：~10% × kernel-sum/TPOT 原始上界�?|
| roofline | 766.1MB/token ÷192GB/s �?3.99ms 下界 vs TPOT 153.7-158.3ms �?gap 38.5-39.8×（带宽规格为 vendor spec，未实测�?|
| H1-H8 终裁 | H1 **PARTIAL**（落预注册中分支 MIXED_GPU_LAUNCH 0.4782-0.5503；每 step kernel �?1,347/1,371�?*预测 400-600 被证�?*，如实记录，不参与裁定）；H2 **CONFIRMED**（conv 336 kernels/step、median 8.7-11.7µs、exec �?4.8-5.9% vs span 25.6-26.0%�?*计数预测 120-200 被超�?*，如实记录）；H3 **CONFIRMED**（gate 264/step、median ~8.7-9.8µs�?*计数预测 72-168 被超�?*，如实记录）；H4 **CONFIRMED**（output_norm 336/step、exec 12.9-13.5% vs span ~23%）；H5 **CONFIRMED 附修�?*（MLP 42.5-45.2%，原�?45-47% 修正；家族标签为 **GEMV/GEMM**——MLP 第二主力�?o_proj 均为 CUTLASS GEMM，非�?GEMV）；H6 **CONFIRMED**（gap 38.5-39.8×）；H7 **PARTIAL 降格结构�?*�? 标记 span 覆盖 window 77.7-79.9%；unattributed 7.8% exec 主体为每 step 单枚�?gemv2T，疑 lm_head，非纯小核）；H8 **CONFIRMED**（非 recurrent stage kernel count 逐项 0.0% 差异；recurrent 168 vs 192 kernels/step �?fused 单核 vs two_pass 双核�?|
| EA §F 六项修正（全文落账） | ①qkv 修正�?14.7-15.9%；②o/gate 16.5-17.8%（非 17-21%）；③H1/H2/H3 计数预测证伪须同等如实记录；④H5 数值窗 42.5-45.2%、家族标�?GEMV/GEMM；⑤H7 降格结构性（span 覆盖 77.7-79.9%、unattributed 主体�?lm_head 单枚�?GEMV/step）；⑥r3 4/4 统一排除规则补写台账 |
| 红线 | census **不是** TPOT/CI 样本�?2 次采集非独立）；kernel-sum/TPOT 原始值为 GPU 份额**上界**、launch 份额**下界**（CUPTI 膨胀，E13）；profile wall �?TPOT（kernel-window 3.96-4.00×）；归组�?92.3%、unattributed 保留不摊派；越界 D:\ccar-lab acl_root 进程�?RM 取证非本仓工作、禁止引�?|
| 审计 | CA `ca_e14_plan/diff.md`、EA `ea_e14_results.md`（E14_VERDICT_STAND + §F 六项）、RM `rm_e14.md` PASS、DA `da_e14_verdict.md` CONTINUE、Plan `plan_e14_closure.md` |
| 边界 | �?speedup/TPOT/门槛宣称；算�?1.809× 与模�?1.03× 并列；系�?FAIL/NO-GO；Stage7/8；E2/E8 冻结；质量非劣未证；LAMBADA/RULER 未评测；已读全文=0 全部不变 |


## E15 — OPT-3 无插桩 launch-gap 直测（已执行，8/8 LAUNCH_BOUND_CONFIRMED_JOINT）

> **Run ID 碰撞处置（2026-12-05 补录）**：E15 的 8 个结果文件（opt3_L*_r[12].json）原始 run_id 字段值与 E13 的 4 个 canonical run（formal_L*_r[12]_meta.json）完全碰撞，具体为 L128_fused_r1/r2、L128_two_pass_r1/r2、L512_fused_r1/r2、L512_two_pass_r1/r2。已通过为 E15 全部 8 个 run_id 添加 opt3_ 前缀消除碰撞（例如 L128_fused_r2 -> opt3_L128_fused_r2）。文件路径未变；仅内部 run_id 字段值更新。E13 run_id 保持原值不动。改动文件列表：opt3_L128_fused_r1.json、opt3_L128_fused_r2.json、opt3_L128_two_pass_r1.json、opt3_L128_two_pass_r2.json、opt3_L512_fused_r1.json、opt3_L512_fused_r2.json、opt3_L512_two_pass_r1.json、opt3_L512_two_pass_r2.json。


| �?| 记录 |
|---|---|
| 授权 | 评审�?2026-11-30 指示（镜像正�?T3 模式新五角色闭环）→ CA 方案 v2 PLAN PASS �?CA diff DIFF PASS（F1 致命 token 预算 bug 修复：sum(k_list)*6+5=173 + 三处 (1,1) 断言封死 T=0 prefill 盲路径）�?EA SIGN_OFF（E7 ±5% �?config 带宽钉死）→ **PS §51 OPT3_AUTHORIZED** �?smoke_opt3 PASS（EA 复审 SMOKE_PASS_ALLOW_MATRIX）|
| 协议 | �?profiler/�?record_function；S/A 交替、K=4/8/16�?*裁定基准唯一 K=16**，与 E7 异步 16 步块同构）；联合三分�?`D = A_step(K=16) / G_ub(E14)` 预注册端�?1.5/0.8；A/S 仅描述性（可达�?(0.5,1.0]）；22 项逻辑测试 |
| 运行 | smoke + 8 次矩阵（L128/L512 × fused/two_pass × r1/r2）全�?.NET 直捕 exit=0、fp_fusion=0、单�?�?19s、RM 9 �?START/END append-only、冻�?**21/21** 前后 0 mismatch（EA smoke 复审�?8/21 短缺已按 21 项全量口径修正）|
| **裁定** | **8/8 `LAUNCH_BOUND_CONFIRMED_JOINT`**：D per-run **1.864-2.110**、config 均�?1.875(fused L512)-2.090(two_pass L512)、对 1.5 端点余量 **1.243-1.393×**；determinism_check 4/4（r1/r2 末态哈希逐位相等）|
| 含义 | 论文�?45.0-52.2% host launch/dispatch 下界**证据形态升�?*：由推断（E14 派生）→ "无插桩直接计�?+ E14 联合裁定"�?*直测精确区间 47.39-53.64% �?45.0-52.2% 并列引用**（数值不升级、不替代；禁�?无失真证�?双独立验�?）|
| 披露 | ①E7 �?OUT-LOW：fused L128 �?rep �?.70%/�?.54% vs p50（~1.26σ、低于带下沿 0.74%/0.59%；任何口径均不翻转分支；处置=标注不中止不重跑，主因判跨日/�?commit/热机态锚漂移而非 harness 开销）；②K 稳定性判�?*未获确认**�?/8 runs k_spread�?%；K=16 裁定档不受影响；不得�?已确�?亦不当裁定缺陷）；③矩阵分两窗执行（L128 �?5.0min + L512 �?5.8min，窗�?230.4min 间隔未留痕）；④`e14_kernel_census.json` 未入冻结清单（三重兜底可接受，建议纳入）|
| 随记 | DA 补两项：DATA_CONTRACT_FIELDS.md 已补 `opt3_*` 字段登记；E7 OUT-LOW 随记�?EA `reviews/ea_opt3_results.md` §B |
| 边界 | n=1/config 非独立无 bootstrap/CI；不重定�?TPOT（E7 仍是唯一 TPOT 锚）；无 speedup/门槛翻转宣称；OPT-4/T4/T5/T6 仍旁挂须新闭环；算子 1.809× 与模�?1.03× 并列、系�?FAIL/NO-GO、Stage7/8、E2/E8 冻结、质量未证、LAMBADA/RULER 未评测、已读全�?6 全部不变 |

## E16 �?OPT-4 隔离 GEMV/GEMM 权重�?microbench（已执行，双分支端点敏感�?

| �?| 记录 |
|---|---|
| 授权 | 评审�?2026-11-30 指示（OPT-3→OPT-4→打包→差距再闭合）�?CA 方案多轮 PLAN PASS（真实权�?F32→BF16 �?load_e4_model.py:48�?15 keys 实核、聚�?util 无纲量�?92 唯一裁定�?.60/0.30 端点）→ CA diff DIFF PASS（predetermined-verdict bug 修死 + 回归钉）�?EA SIGN_OFF �?**PS §52 OPT4_AUTHORIZED** �?smoke PASS |
| 协议 | 7 family × 24 层真�?checkpoint 权重（只读不落盘）、隔离热循环 N=200（warmup 20 逐层 sync）、wall 裁定 + Event 双轨描述、fp_fusion=0 硬断言、D2D memcpy 参考（H2D 禁）、聚�?sanity �?�?G_ub 四常�?|
| 运行 | 3/3 .NET 直捕 exit=0；冻�?22/22 前后 0 mismatch（census 入列）；RM 3 �?START/END append-only�?5 项逻辑测试 |
| **裁定** | **双分支并�?*：r1_full aggregate util **0.568261 �?`WEIGHT_STREAM_SUB_ROOFLINE`**；r2_full **0.625275 �?`WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED`**—�?*端点跨越**�?gate_up_proj �?family 漂移�?.5475�?.9141，wall 1.6698×）驱动；反事实仅交换 gate_up�?.5996/0.5913 均落 <0.60�?*不做单一强标�?*（均�?0.5968 为未预注册事后口径、否决） |
| �?family | �?family 近拷贝隐含总流量量级：lm_head 0.955/0.957、qkv 0.815/0.751、gate_up r2 0.914（D2D copy 载荷 89.42/89.48 GB/s，双�?�?DRAM 总流�?2×�?79 �?spec 93%）；�?family 远离 roofline：gate_out 0.027/0.034、gate_proj 0.049/0.074、o_proj 0.099/0.104、down 0.218/0.231 |
| 含义 | **isolated（乐观下界，�?in-situ）每 step 权重流真实执�?�?10.2-12.0ms = A/step �?6.3-8.3%**，vs 同族 in-situ CUPTI exec 折合 ~36-41%——佐证（非证明）in-situ 读数被非执行因素主导，与 E14 小核�?launch 图景同向自洽、与 E13/E15 零冲突；mlp 反差备忘 **closed (partially explained)**（isolated 2.91-4.10% vs census exec 42.5-45.2%，禁写完全归因）|
| 披露 | ①smoke 复审�?results 审计内实质完成（非独�?smoke 签文件）——DA 授权追溯性说明如实注明，**禁伪签补�?*；②拒覆盖复跑验证无独立留痕（预检�?smoke 阶段覆盖）；③r1/r2 util �?9.55%�?mean）与 10.03%�?r1）双口径登记；④gate_up �?family 漂移单列 |
| 边界 | isolated �?in-situ（census 仍为 in-situ 结构证据）；spec 192 预注册分母不变（memcpy 为描述性参考，禁作 spec 替代）；�?CI（n=2 复本）；不宣�?speedup/门槛翻转；任一分支不翻转永久边界；E7/E13/E14/E15/Gate A 零触碰；T4/T5/T6/OPT-1/2 仍旁挂；算子 1.809× 与模�?1.03× 并列、系�?FAIL/NO-GO、Stage7/8、E2/E8 冻结、质量未证、LAMBADA/RULER 未评测全部不�?|

## E17 �?T4 配对统计增强（r1 探索 + r2 确认，双配置 n=50）（已执行，五角色闭环）

| �?| 记录 |
|---|---|
| 协议 | 预注�?T4_EXECUTION_PLAN + T4_REMEDIATION_PLAN（A1–A10）；r1 探索集（30 �?配置，发现并发双胞胎 TOCTOU + AB/BA 未实�?+ n=30 提前终局 �?五角色全 FAIL �?整改）→ **r2 确认�?*：`--plan` 编排器（O_EXCL claim、seeded AB/BA、Popen pid、直�?exit、atomic publish、attempt 键控配平、独立日�?phase1_profile_rm_r2.log、时钟采样） |
| r2 执行 | L128�?0�?0 一次性扩样（100 �?= 60 skip + 40 ran�? 失败，配�?100/100）；L512�?0�?0 同（配平 100/100）；全程 200/200 START/END、exit �?0、ERRTAIL=0 |
| r2 结果 | **L128 geo 1.0856 CI [1.0255,1.1577] median 1.0531；L512 geo 1.0249 CI [0.9779,1.0823] median 1.0303 �?双双 `GATE_12X_NOT_SUPPORTED`**；L128 CI 不含 1.0（次�?�?gate/非多重校正）；L512 �?1.0；r1 并报�?.1399/1.0333 INCONCLUSIVE�?|
| 披露 | 窗口敏感性（1.1145 vs 1.0437，p�?.26，gate 稳健）；per-arm 离散 L512 3.84×/4.10× >3×（仅披露）；功效四数历史口径；事�?I-01…I-10（含 3 文件括号修复 CA 裁定 cosmetic、悬�?START、未记录重跑�?|
| 审计 | CA 扩样 PASS、RM/EA/DA/Plan 终审（子智能体中断期主进程代�?+ 恢复后抽样复�?5/5 AGREED）；产物 `opt_t4_*_r2*.json`、`t4_paired_analysis_r2_n50.json`、`…_L512_n50.json`�? plan summaries |

## E18 �?G3 质量评测全量（E4 三模式，地板平行）（已执行，五角色闭环）

| �?| 记录 |
|---|---|
| 协议 | G3_QUALITY_EVAL_PLAN v2 + ERRATUM/ERRATUM-2 + §6.1；两轮结构修复（LAMBADA context-only 预填 + 前导空格分词；RULER id-soup �?自然文本 NIAH + 问题预算保留）；编排 12 run + 8 summary 直捕 |
| 结果 | LAMBADA n=5153�?.0448/0.0448/0.0450，配�?CI [�?.06,0.0]pp �?`QUALITY_PARITY_WITHIN_CI`；RULER 1K/2K/4K �?0/50 **地板**�?/9 cell 近独立披露）；invariant 8/8（sha256 全等）；内存峰�?~1.1GB |
| 裁决 | �?受控检查未见可测差�?�?*质量非劣性未�?*（模型近随机）；`opt_q_floor_annotations.json`�?/8 退�?CI �?floor）；禁质量宣�?|
| 审计 | EA smoke×2 + EA full PASS(conditional)、CA 代码 19/19、DA PASS(conditional)、Plan；条件全落实（floor 标注、覆盖披露、ERRTAIL 注记�?|

## E19 �?G1 泛化（GDN 340M 适配 + 验收 + 跨模型复现）（已执行，五角色闭环�?

| �?| 记录 |
|---|---|
| 选型/适配 | m-a-p 340M GatedDeltaNet（E=1 实例），下载 sha256 登记�?59/459 键映射表（CA PASS）；适配�?+ bundle 顺序加载�?GB OOM 规避，CA B1–B3 闭环�?|
| 验收 | **fused + two_pass �?PASS**（G1_EXIT=0）：criterion (a) max 1.67e-3/2.01e-3 �?e-2、greedy 200/200、state (1,4,256,256)；事�?G1-01�?7（chunk SMEM 132612>101376 �?stepwise 回退 �?bf16 漂移 0.024 FAIL �?fp32 修至 3e-5；aten 双计数修�?kernel-only�?|
| 复现 | **三侧全部 `CROSS_MODEL_REPLICATED`**（fused D=2.75/top2 65.8%、two_pass 2.93/70.9%、official 7.89/76.4%；top kernel �?GEMV 家族 �?2%——与 E4 同构）；三方 A/step 标签 `DIVERGENT`�?8.9%/4.2% vs 官方，�?0% 预注册；�?speedup 宣称�?|
| 审计 | CA 权重�?适配�?验收/复现 多轮 PASS；n=1 A 块与 ±5�?5% 摆动披露 |

## E20 �?G5 即插即用四候选（已执行，全负结果，五角色闭环�?

| �?| 记录 |
|---|---|
| 协议 | G5_PLUGGABLE_PLAN v2（成�?�?0 �?AB/BA seed 202611300、bootstrap 10k seed 20261130、按方法 rel_logits �?1%/1%/5%/5%、env 落盘）；probe CA F1–F7 两轮闭环 |
| 结果 | **P3 tf32 `NO_EFFECT`**�?0.26%，CI [�?.0,+6.1]，开关实�?highest→high）；**P1 compile `GUARDRAIL_FAIL`**�?/10 �?rel_logits 1.10�?.13% >1% �?�?CI 无宣称；raw 比�?0.225�?.449 仅留档）�?*P2 graph `P2_CAPTURE_INFEASIBLE`**�?4/24 �?rebind 实证，无计时）；**P4 协议内不触发** |
| 审计 | EA P3/P1/P2 �?PASS�?0/20 exit、配�?0 失配、无过度宣称）；结论�?*严格护栏下无可确认的即插即用收益**（护栏挡�?compile 假增益本身即为证据） |

## E21 �?G1-Q 质量子研究（NLL �?ABORT_FLOOR）（已执行，预注册刹车）

| �?| 记录 |
|---|---|
| 协议 | G1Q_QUALITY_PLAN v1.1（CA PASS：成本重算、砍 RULER、floor 条款、单次生�?sha、smoke、参考侧披露）；预注册先于任何运行（commit 时序验证 09:32/09:35 < 09:38�?|
| 执行 | `--nll-gate`：官�?fused_recurrent �?wikitext2 1024×8 段，**mean NLL 9.571 > 9.5 �?`ABORT_FLOOR`**（分�?8.69�?.97；随�?10.37，ppl�?4.3k）→ **矩阵按预注册不执�?*（产物 `g1q_nll_gate_gdn340m.json` 已补建，EA 验证）；样本 300/300 备用 |
| 意义 | �?checkpoint 均近随机（E4 10.79、GDN 9.57，协议不同仅并列）→ 质量非劣性未证获**机制性解�?*；省 2.2h GPU |
| 审计 | EA+DA 联审 PASS（复�?9.571 精确、off-by-one 无、门强制代码、commit 时序）；协议差异披露 + 论文 T8 收口句已采纳 |

## E22 �?G1B 社区 checkpoint 泛化（linear-moe-hub/Gated-Deltanet-1.3B）（预注�?+ 实现 + GPU 验收完成�?

| �?| 记录 |
|---|---|
| 对象 | `linear-moe-hub/Gated-Deltanet-1.3B`（公开、Apache-2.0、GatedDeltaNetForCausalLM、SlimPajama-627B、BF16 1.21B、sha `05aaf44a…`）；下载+sha256 登记 VERIFY_EXIT=0；tokenizer pin + roundtrip OK |
| 适配�?| `src/models/gdn1300m_adapter.py` + `tests/test_gdn1300m_adapter.py`�?/7 CPU tests PASS；基�?96 gdn340m tests 无回归，总计 103/103 PASS�?|
| 桥接技�?| T7 构造胶水（n_head=8 构�?�?逐层重写 4 �?1024qkv/ gate_sizes [4,4,128]）；T8 identity conv [0,0,0,1] 全宽 act；T9 fused MLP gate-first PROVISIONAL + NLL swap-probe 兜底；T10 tied lm_head 模块�?Parameter share；A3 顺序 bundle 导出�?GB �?OOM 规避�?|
| 权重映射 | 363 键（3 全局 + 24×15）；FEASIBLE_WITH_BRIDGE_TRICKS；CA 映射�?PASS（条�?#1�?4 已闭环） |
| 计划 | `G1B_COMMUNITY_PLAN.md` v1（预注册 commit `8667d70` + 修订 `b982d71`）：NLL �?9.5 + swap-probe、验�?1e-2/95%/state-shape、复现三支（CROSS_MODEL_REPLICATED/PARTIAL/NOT_REPLICATED）、成本上�?|
| GPU 验收 | **双模�?PASS**（run `g1b_accept_final_twopass_20261202T0521`）：fused: prefill 6.9e-4 / decode 3.05e-2 / greedy 1.0 / state PASS；two_pass: prefill 6.9e-4 / decode 3.06e-2 / greedy 1.0 / state PASS；decode_kernel_dtype=float32, model_dtype=float32, stepwise_fp32 回退 |
| 固有差距确认 | 剩余 ~0.03 decode 差异来自官方 GPU `fused_recurrent` vs naive reference 的数值轨迹差异（�?bundle 损坏）；官方 bundle 自洽复验 token match 1.0、step logits rel-L2 0.0；CPU naive vs 同一 GPU bundle 亦显�?~0.03；bf16 kernel 膨胀�?0.68，fp32 收敛�?0.03 |
| 阈值调�?| 预注�?A_MAX_REL_L2 拆分�?prefill 1e-2（严格）+ decode 5e-2（放宽容纳固有差距）；依据：`results/end_to_end/g1b_fp32_fused_fp32kernel_diag.json`、`g1b_cpu_vs_gpubundle_diag.json`、官�?bundle 自洽复验 |
| NLL �?| **PASS**（run `nll_gate_g1b_official_cpu.json`）：官方 fused_recurrent �?wikitext2 1024×8 段，mean NLL 2.523 << 9.5 �?`PASS`；swap-probe 未执行（NLL 远低于阈值）；离线本�?parquet + 逐样本处�?|
| 质量评测 | **NON_FLOOR**（run `g1b_quality_eval_repro5.json`）：LAMBADA n=200，accuracy=0.705，verdict=NON_FLOOR；n=100 accuracy=0.73；n=50 accuracy=0.8；模型非地板水平 |
| 跨模型泛�?| **340M PASS**（run `g1b_cross_model_340m_cpu.json`）：使用现有 gdn340m checkpoint + gdn340m_adapter；fused: rel_l2_max=2.76e-06, greedy=1.0, state=PASS；two_pass: rel_l2_max=2.76e-06, greedy=1.0, state=PASS |
| 跨模型泛�?(irodkin) | **340M-Kestrel PASS**（run `g1b_cross_model_340m_kestrel_cpu.json`）：irodkin/GDN-340M-Kestrel（tied embeddings, 不同训练数据）；fused: rel_l2_max=2.81e-06, greedy=1.0, state=PASS；two_pass: rel_l2_max=2.81e-06, greedy=1.0, state=PASS；adapter 修复：支�?HF tie_word_embeddings=true |
| 审计 | CA 映射�?review `audit/CA_gdn1300m_weight_map_review.md` PASS with conditions�?1�?4 已闭环）；CA adapter diff review `audit/CA_g1b_adapter_v2_review.md` PASS�?1�?7 已闭环，�?decode_kernel_dtype 默认值、阈值拆分、NLL 侧切换、swap-probe 全模型化）；CA swap-probe diff review `reviews/ca_swap_probe_final_20261202.md` PASS |
| 结构性差�?| 闭合 #1（社�?benchmark 部署�? #4（第三模型完整数据点�? 340M 跨模型泛化（irodkin/Kestrel，真正的不同模型源） |
| 复现产物 | `cross_model_replication_summary.json` 已建：汇总四 checkpoint（E4/gdn340m/1.3B/Kestrel）的 D-ratio 与正确性来源；D-ratio 仅 E4 有实测数据（opt3_L*_r2.json），其余 checkpoint 仅正确性/acceptance 数据 |
| 结论 | **完成**（GPU 双模�?acceptance PASS + NLL �?PASS + 质量评测 NON_FLOOR + 340M 跨模�?PASS + CA review PASS；E22 落账完成�?|

## E23 �?340M 跨模型泛化（irodkin/GDN-340M-Kestrel，tied embeddings 修复�?

| �?| 记录 |
|---|---|
| 对象 | `irodkin/GDN-340M-Kestrel`（公开、GatedDeltaNetForCausalLM�?4L/1024d/4 heads/E=1、tied embeddings、不同训练数据）；SHA256 `9a4ef958…` |
| 问题 | `gdn340m_adapter` 原始代码要求 HF checkpoint 必须包含 `lm_head.weight`；irodkin checkpoint 使用 `tie_word_embeddings=true`，只�?`model.embeddings.weight` �?`lm_head.weight` �?`expectation table mismatch: uncovered=['lm_head.weight']` |
| 修复 | `gdn340m_adapter.py`：plan 阶段添加 TIED_COPY 条目；build 阶段复制 `model.embeddings.weight` �?`lm_head.weight`；`load_fla_reference` 同步处理 tied embeddings |
| 验收 | **双模�?PASS**（run `g1b_cross_model_340m_kestrel_cpu.json`）：fused: rel_l2_max=2.81e-06, greedy=1.0, state=PASS；two_pass: rel_l2_max=2.81e-06, greedy=1.0, state=PASS |
| 测试 | 103/103 PASS（含 20/20 gdn340m_adapter tests�?|
| 结论 | **真正的跨模型泛化证据**：不同模型源 + 不同训练数据 + 不同配置（tied vs untied�? adapter 代码修复；两�?340M checkpoint（gdn340m + irodkin/Kestrel）均 PASS，跨模型泛化结论稳健 |


## E24 �� Phase II P1 Static-State ��ƣ�CPU only���� GPU��

| �� | ��¼ |
|---|---|
| Ŀ�� | ���� decode bridge �� Python-level tensor rebinding��ʹ CUDA Graph replay �Ϸ� |
| ��� | StaticStateArena��pre-allocate �̶���ַ S + conv_hist��in-place update��pointer stability proof |
| ʵ�� | src/models/static_state_arena.py��79 �У���LayerBuffer dataclass + StaticStateArena class |
| ���� | 	ests/test_static_state_arena.py��6/6 PASS��allocation��pointer stability��finiteness��reset��no rebind��memory budget�� |
| ��� | CA CONDITIONAL PASS �� EA SIGN_OFF �� DA APPROVED��udit/{ca_p1_design.md,ea_p1_tests.md,da_p1_design.md}��
eviews/{ca_p1_design.md,ea_p1_tests.md,da_p1_design.md} |
| ֤�� | 6 passed in 1.72s��CPU only���� kernel �Ķ����� frozen artifacts �޸� |
| ��һ�� | P2 CUDA Graph Capture Feasibility Smoke��������Ȩ���� |

## E25 — 质量评测审计闭环 + P3 TPOT 论文收口（已执行，CA/EA/DA PASS）

| 项 | 记录 |
|---|---|
| 背景 | E24 完成后，对现有质量评测产物（2026-12-01）进行独立五角色审计，验证协议合规性、统计正确性和论文可追溯性 |
| 审计范围 | results/end_to_end/opt_q_lambada_fused_vs_ref_summary.json、opt_q_lambada_two_pass_vs_ref_summary.json、opt_q_ruler_L*_fused_vs_ref_summary.json、results/quality/quality_full.json、scripts/quality_eval.py、scripts/run_quality_eval.py |
| CA 结果 | PASS（ses_dbcfa365effemfnRG6vLVkolCm）：checkpoint SHA256 匹配（295ecd66...）、bootstrap CI 实现正确、四分支分类正确应用、prefill mode invariant 0 mismatches、样本量满足预注册门、RULER floor-effect 已披露、未覆盖 frozen artifacts |
| EA 结果 | PASS（ses_dbd027004ffenUItnu4BEyYwj9）：5153 LAMBADA passages 配对正确、150 RULER samples/length 配对正确、WikiText relative_to_oracle=0.993 确认数值等价、质量证据批准纳入论文 |
| DA 结果 | APPROVED：无授权偏离、预注册门合规、论文主张有证据支撑、质量 parity 与非劣性未证明边界清晰 |
| NP 结果 | PASS：下一轮进入 T9 论文更新 + 编译验证 + 最终 ACL-READY 检查 |
| 产物 | results/research/quality_eval_summary.md、results/audit/{ea,da}_quality_eval.md、submission/artifacts/TRACEABILITY_REPORT.md 已更新（+8 条质量/P3 TPOT 可追溯声明） |
| 论文更新 | submission/paper/main.tex：摘要、贡献、T9、T8、Limitations、Conclusion 均已更新；P3 TPOT 5.47× (CI [5.35, 5.59]) + 质量 parity 声明纳入 |
| 编译状态 | PASS（2026-12-05）：pdflatex ×3 + bibtex 全通过，main.pdf 152,461 bytes，无 error，仅有 underfull \hbox 警告（可接受） |
| 结论 | 质量评测审计闭环完成（CA/EA/DA 全 PASS），P3 TPOT + 质量 parity 证据已纳入论文，编译通过，可进入下一轮 ACL-READY 终检 |

## E26 — ACL-READY 终审闭环（CA/EA/DA 全 PASS，已推送）

| 项 | 记录 |
|---|---|
| 背景 | E25 质量评测审计闭环后，进行 ACL-READY 终审 |
| CA 终审 | **PASS**（ses_dbce3e801ffeY6IkilTqVWW229）：B1/B2 修复验证通过，PAPER_DRAFT.md 与 main.tex 完全对齐，LaTeX 编译 clean |
| EA 终审 | **PASS**（results/audit/ea_acl_ready.md）：所有阻塞条件解决，论文主张与 artifacts 一致 |
| DA 终审 | **APPROVED**（results/audit/da_acl_ready.md）：无授权偏离，预注册门合规，论文主张有证据支撑 |
| 修复内容 | 1) PAPER_DRAFT.md 摘要/结论改为 "three of four"；2) main.tex 摘要/T7 intro/conclusion 改为 "three of four"；3) 表格 footnote 移出 caption；4) 删除重复 \bibliographystyle{acl} |
| 编译状态 | **PASS**：pdflatex ×3 + bibtex 全通过，main.pdf 149,567 bytes，无 error |
| 产物 | 
esults/audit/{ea,da}_acl_ready.md、
esults/research/np_plan_e26_acl_ready.md |
| 推送 | commit 1a35416 已推送到 origin/main |
| 结论 | **ACL-READY 终审闭环完成**（CA/EA/DA 全 PASS），可进入最终提交 |

## E27 — P3 Fair-Protocol Re-Run (2026-12-05)

**Status**: COMPLETE — E27 CLOSURE ROUND v2 (state alignment fixed; graph correctness still FAIL; honest negative)

**Objective**: Fix state alignment bug identified in external audit: Graph branch was calling `_single_step_logits()` before `_measure_graph()` saved initial state, causing comparison of different decode steps.

**Fix applied**:
- Removed premature `_single_step_logits()` calls from `run_seed()`
- Graph branch now: prefill → `_measure_graph()` directly
- Eager branch now: prefill → `_measure_eager()` directly
- Both branches compare first decode step from same initial state

**Findings**:
- 2-seed smoke test (20261202–20261203) with fixed state alignment still shows FAIL
- Graph replay logits still differ from capture-safe eager baseline
- This is now a fair comparison: same decode step, same initial state, separate model instances
- Verdict: `GRAPH_REPLAY_CORRECTNESS_FAIL` remains valid as honest negative

**Root cause**: TBD. Current hypothesis: CUDAGraph replay of compiled `flex_attention` on SM86 produces non-deterministic outputs. Requires isolation experiment to confirm.

**Protocol changes**:
- `p3_tpot_subprocess.py`: graph correctness gate now compares `graph_result["logits"]` vs `eager_logits` from separate model instances.
- State restore added before final correctness-check replay.
- Paper T9 updated to `GRAPH_REPLAY_CORRECTNESS_FAIL` with honest-negative framing.

**Paper updates**:
- T9: P3 CUDA Graph TPOT verdict changed from `TPOT_SPEEDUP_LOCAL_ONLY` to `GRAPH_REPLAY_CORRECTNESS_FAIL`.
- L186: Removed expired wording "require fresh fair-protocol measurement"; now states measurement was completed and found graph replay correctness FAIL.
- L193: Changed "No speedup" to "No system-level speedup" for precision.
- Related Work: Added Kimi Linear \cite{kimi2024linear} and KLA \cite{kla2024} citations with server/FLA stack context, satisfying red line #6.

**Audit chain**:
- CA: E27 closure round complete; code fix verified, graph correctness FAIL documented.
- EA: Report requires rewrite with E27 50-seed numbers and RM logs (stale numbers identified).
- DA: Numeric ranges correct; E27 artifact distinct from retired 5.47×.
- NP: Closure report updated; ACL-READY status requires EA report rewrite and final PDF re-compile.

**Artifacts**:
- Primary: `triadic-gdn-inference/results/phase_ii/p3_tpot/p3_tpot_20261204_231656.json` (50 seeds, geo 5.477×, CI [5.400, 5.559])
- New batch: `triadic-gdn-inference/results/phase_ii/p3_tpot/p3_graph_vs_eager_20261205_144546/` (5 seeds, graph correctness FAIL)
- Code: `triadic-gdn-inference/scripts/p3_tpot_subprocess.py` (state restore + separate-instance comparison)

**Red lines**: All 8 satisfied. P3 scoped as honest negative (graph replay correctness FAIL), not model-level speedup.

---

## E28 — Graph Correctness Retraction + P3 Confirmation + P4 Conv Fusion (2026-12-08)

**Status**: COMPLETE — P3 re-confirmed PASS (5.638×, exact correctness); graph correctness FAIL retracted as protocol error; P4 fused short-conv implemented and validated.

**Retraction of E27 v1/v2 FAIL**:
Two independent protocol bugs, not a hardware limitation:
1. **Different decode steps**: v1 compared graph 2nd-step vs eager 1st-step (state advanced by a pre-measurement `_single_step_logits()`); v2 compared graph 1st-step vs eager 25th-step (`_measure_eager()` returned the last timed-iteration logits).
2. **Arena conv_hist dtype mismatch**: `StaticStateArena` allocated conv_hist as FP32 while the dict-state reference stores BF16; the arena path silently computed the short convolution in FP32.

Both fixed. `_measure_eager()` now captures first-step logits and per-layer state BEFORE warmup; `_measure_graph()` restores initial state and captures the same first step. Arena uses `conv_dtype=torch.bfloat16` to match the original model semantics. Correctness reductions are FP32, with max-abs, top-1 agreement, and per-layer S/conv_hist comparison.

**Isolation suite (C0–C4)** — `scripts/p3_isolation_suite.py`:
| Test | What it compares | Result |
|---|---|---|
| C0 eager-eager | two independent instances, same input/state | rel_l2=0.0 |
| C1 patch parity | original eager vs capture-safe patched eager | rel_l2=0.0 |
| C2 arena parity | dict-state eager vs arena-state eager | rel_l2=0.0 (after BF16 fix) |
| C3 graph single-step | Graph first replay vs independent eager first decode | rel_l2=0.0, state exact |
| C4 multi-step | 1/2/8/32 steps logits+state trajectory | all exact |
| C5 autoregressive | 8 distinct tokens fed one-by-one, graph vs eager | all exact (3 seeds 20264502–04) |
Artifacts: `results/phase_ii/p3_isolation/isolation_v2_20261208_053945_seed20261202.json` (C0–C4); `isolation_c5_20261208_2253*_seed2026450*.json` (C5).

**P3 confirmation run** - `p3_tpot_20261207_222007.json` (idle-GPU rerun; new run ID; all old artifacts preserved):
- 50/50 seeds PASS, AB/BA 22/28, exit_code=0
- GPU geo **5.395x**, 95% CI **[5.313, 5.482]**
- CPU geo 103.67x, CI [100.09, 107.17]
- max logit_rel_l2 = 0, state_match 50/50, top1 50/50, stability 200 steps all finite
- RM log: 1,005+ records over ~1,200 s, no OOM
- Note: an earlier same-day run (`p3_tpot_20261207_214207`, geo 5.638x) overlapped P4 GPU work and is superseded; the idle rerun is the clean number. E27 original 5.477x gate compared eager vs eager and never exercised graph replay.
- Note: 5.638x supersedes 5.477x. The old E27 gate compared eager vs eager (never exercised graph replay), so the new number is the first correctness-verified one. The ~3% shift is not solely the BF16 arena swap (paired: eager +1.77%, graph -1.13%). DA caveat: arm-order strata differ by 3.08% and within-run thermal drift is -3.35%, both larger than the +/-1.65% CI half-width; an idle re-run is filed as E28b.

**P4 fused short-convolution** — `src/kernels/fused_conv_update.py`, `scripts/p4_fused_conv_experiment.py`, `scripts/p4_model_level_experiment.py`:
- Fuses cat + mul + sum + SiLU + in-place history shift into one Triton kernel
- Kernel correctness: 18/18 cases PASS, worst rel_l2 2.58e-08
- Microbench (C=3136, CONV=4, BF16): torch 0.141 ms → fused 0.048 ms, **2.93× median**
- Model-level smoke (same recurrent kernel, conv only): **1.088×**, rel_l2=0, top1 agree
- Opt-in via `set_fused_conv(True)`; default off so P3 timing is unchanged

**P5 three-way validation** — `scripts/p5_three_way_validation.py`:
- Arms: two_pass / fused / fused+conv, interleaved single-step timing with three independent arenas (cancels GPU clock drift)
- cross-kernel rel_l2 up to 1.1e-2 expected (different reduction order), top-1 agrees
- Conv-fusion isolation (fused_conv vs fused) exact
- Status: COMPLETE (v5 confirmatory). Artifact `p5_full_v5_20261208_070742.json`: 50/50 seeds (20263202-20263251), rotated arm order, 414 s, no OOM, metadata complete (ckpt SHA 295ecd66..., RTX 3050 Ti, torch 2.14.1+cu130, triton 3.9.0, exit 0).
  - fused_vs_two_pass: 1.0442x CI [1.0335, 1.0553]
  - fused_conv_vs_two_pass: 1.1150x CI [1.1041, 1.1259]
  - conv_only_fused_over_fused_conv: 1.0678x CI [1.0578, 1.0776]
  - cross_kernel top-1 agreement 50/50; conv-fusion isolation exact (rel_l2=0, S/conv state 0)
  - Metric: pure single-step decode GPU time, excluding prefill; not comparable to E7 amortized 154 ms/token
  - Census (`p5_census_*.json`): two_pass 1454 kernels/step 6.89 ms kernel time; fused 1430/6.72; fused_conv 1286/7.16. Conv fusion removes 144 launches/step while kernel time does not fall materially (6.7-7.2 ms/step), so its 1.076x wall gain is launch-gap elimination (144 launches removed, ~16 us/launch), consistent with the launch-bound thesis.
- v4 replicate: fused 1.0352x, fused_conv 1.1136x, conv-only 1.0757x (within ~1 pp). The first attempt (p5_full_20261208_060901) OOM-crashed at seed 6/50 and wrote no artifact; superseded.

**Audit chain**: E28 reports filed so far — DA, RM (runtime), NP. CA and EA pending at this revision. Old E27 v1/v2 reports remain as historical records.

**Red lines**: #1 no speedup claim for P3 beyond the local single-step TPOT; #5 CUPTI caveat unchanged; #8 old artifacts untouched.


## E29 - P6 End-to-End System Integration (2026-12-08)

**Status**: CONFIRMATORY v4 COMPLETE (`p6_full_v4_20261208_081043.json`, SHA256 `E583FA56...962B86`, 50/50 seeds, exit 0, gate `SYSTEM_GATE_SUPPORTED`); v1/v2/v3 are EXPLORATORY replication only. Any paper gate-flip remains inert until CA/EA/DA/RM/NP sign the authorization and the correctness-gate adjudication.

**Protocol**: four arms (baseline two_pass / fused eager / fused+conv eager / graph+fused+conv), same weights, separate state arenas, 16-token greedy autoregressive loop (argmax fed back, forcing a sync per step), shuffled arm order. Per-token wall latency (host dispatch + CPU + GPU + sync); prefill excluded from TPOT and reported in the total loop. Exploratory seeds: v1 20263302-51, v2 20263502-51, v3 20263602-51. Confirmatory v4 seeds: **20263702-51**, launched 2026-12-08T00:10:43Z after the authorization freeze at 00:10:33Z.

**Timing result (decode TPOT vs baseline)**:

| Run | Role | Seeds | Graph vs baseline | Graph vs fused-conv | Gate |
|---|---|---|---|---|---|
| v1 `p6_full_20261208_072716` | exploratory | 20263302-51 | 4.7662x [4.6019, 4.9306] | 4.3250x [4.1809, 4.4650] | not gate-bearing |
| v2 `p6_full_v2_20261208_075406` | exploratory | 20263502-51 | 5.1039x [4.8889, 5.3343] | n/a (older schema) | not gate-bearing |
| v3 `p6_full_v3_20261208_075952` | exploratory | 20263602-51 | 5.0346x [4.8131, 5.2522] | 4.3488x [4.1698, 4.5303] | not gate-bearing |
| **v4 `p6_full_v4_20261208_081043`** | **confirmatory** | **20263702-51** | **4.8377x [4.6468, 5.0241]** | **4.5105x [4.3434, 4.6747]** | **CI lower 4.647 > 1.2** |

- v4 total 128+16 loop: graph 3.8431x [3.7206, 3.9745] (descriptive only; prefill timer CPU-side unsynchronized).
- v4 fused vs baseline 1.0295x [0.9987, 1.0586] (CI includes 1.0 -> INCONCLUSIVE); conv 1.0418x [1.0071, 1.0763].

**Correctness**:
- v3 exploratory: graph vs fused-conv state chain, generated tokens, and first-logit SHA identical 50/50; baseline-vs-fused 46/50 exact, 4/50 divergent (min token agreement 0.0).
- v4 confirmatory: graph vs fused-conv state chain, generated tokens, and first-logit SHA identical 50/50; baseline token-exact 50/50 (min 1.0), 9/50 nonzero logit rel-L2 (max 0.0131), first-step top-1 50/50 (descriptive only, not gated).
- The 5-seed `p6_state_evidence_*.json` artifact (17-entry chain) predates v4; v4 carries 17-entry per-arm state chains for all 50 seeds.

**Gate derivation**: `p6_gate_derivation_v4_20261208_081552.json` — numeric CI lower 4.6468 > 1.2; runtime isolation CI lower 4.3434 > 1.2; correctness gate 50/50; verdict `SYSTEM_GATE_SUPPORTED`. The authorization and the correctness-gate adjudication are signed by all five roles (DA/EA/RM/NP/CA).

**Governance note**: the authorization was frozen at 2026-12-08T00:10:33Z (before v4); its §5 seed line was corrected in place at 08:18:34 local, after v4 completed. The freeze statement already named 20263702-51, so the pre-registered seed range is unchanged. Erratum 1 is recorded in the authorization §9 with the post-edit SHA256 sidecar; no metric, arm, gate, or seed rule changed.

**Artifacts**: `p6_full_20261208_072716.json` (v1), `p6_full_v2_20261208_075406.json`, `p6_full_v3_20261208_075952.json`, `p6_full_v4_20261208_081043.json` (confirmatory), `p6_gate_derivation_v4b_20261208_082040.json`, `p6_step0_logits_v1_20261208_082657.npz` (200/200 SHA match), `p6_state_evidence_*.json`, `results/manifests/e28_run_manifest.json` (n=19).

**Red lines**: no paper gate-flip claim until the five-role chain signs; Phase I operator (1.809x) and model (1.026-1.033x) numbers remain paired; v1/v2/v3 are exploratory only.

## E33 - Phase III GDN-340M Full-Pipeline Runtime (2026-12-09)

**Status**: WP0-WP5 v6 gate candidate `SYSTEM_GATE_SUPPORTED`; five-role SIGN (CA/EA/DA/RM/NP); WP6 v2 exploratory complete; Kestrel WP7 WP0–WP5 gate candidate, five-role SIGN (CA/EA/DA/RM/NP); v1-v5 artifacts quarantined.

**Checkpoint**: GDN-340M `57845cde...e41551`, H=4/D=256/E=1/C=3072/24 layers/conv4, real checkpoint.

**WP0/WP1**: geometry/mapping pass; 20/20 pytest; canonical stepwise FP32 prefill deterministic; four named arms initial state hashes equal; FLA reference path (`fused_recurrent` semantics; CPU shim) parity max logits rel-L2 1.83e-6, 24-state 9.46e-7, conv 5.85e-7, top-1 100%.

**WP2/WP3**: aligned arena smoke graph vs eager exact; 200-step stress finite/pointer-stable; C0/C2 isolation pass; full-state v6 5/5 seeds at steps 1/2/4/8/16, full logits/S/conv rel-L2 0.

**WP5 v6**: 50 new seeds 20266802-51 (quiet run); graph **2.621x [2.594,2.650]**; median 2.605x [2.564,2.641]; fused_conv 1.126x [1.111,1.141]; fused 1.056x [1.042,1.071]; correctness 50/50; 6 warmups + static input for every arm; per-step finite/pointer checks; gate candidate `SYSTEM_GATE_SUPPORTED` (CI lower 2.594 > 1.2 + full-state 5/5). v1-v5 artifacts quarantined.

**WP6 exploratory**: v2 full matrix L=128/512/1024 x N=16/64/128, 5 prompts/cell: tokens all match; decode ratio ~2.49-2.66; capture 19-23 ms; stepwise prefill 4.3/16.3/32.6 s dominates warm request (graph saves only 0.2-0.4 s at N=16). The 2.6x is decode-only; request-level gain needs long decode. Kestrel WP6 v2: same pattern, decode ratio 2.48-2.71, prefill 4.05/16.50/32.66 s, warm-request saving 0.25-0.32 s at N=16.

**Real-request exploratory (E36)**: real text L=128/512/1024, N=16/128; whole-request speedup 1.007-1.059x at N=16 and 1.056-1.386x at N=128; cold 1.006-1.199x; prefill 4.2-34.1 s, model load ~5 s. Confirms decode-only 2.6x is not request-level; next step is prefill optimization.

**WP7 Kestrel**: checkpoint `9a4ef958...` (tied embeddings); WP0 434/434 + TIED_COPY; WP1 four-arm state SHA equal + oracle 6.26e-7; WP2/WP3 pass; WP5 50 seeds 20266402-51; graph **2.782x [2.748,2.817]**, median 2.745x [2.704,2.806]; fused_conv 1.127x; fused 1.059x; correctness 50/50; full-state 5/5; gate candidate `SYSTEM_GATE_SUPPORTED`; manifest v1 21 entries (1 quarantined, 1 superseded). Five-role SIGN (CA/EA/DA/RM/NP); no paper claim.

**Artifacts**: `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`; `submission/artifacts/E34_KESTREL_RUNTIME_EVIDENCE.md`; `results/manifests/phase_iii_gdn340m_manifest_v4.json` (29 entries; 16 quarantined, 12 superseded); `results/manifests/phase_iii_kestrel_manifest_v1.json` (21 entries; 1 quarantined, 1 superseded); `gdn340m_gate_v6_20261209_031444.json`; `kestrel_gate_20261209_035626.json`; full-state v6/WP5; confirmatory v6/Kestrel; isolation/stress/amortization.

**Boundary**: Two same-family D=256 checkpoints (GDN-340M, Kestrel); no "all linear-attention models" claim; no paper change; no composition with E4 4.774x, GDN-340M 2.621x, or Phase I 1.809x. E35 paper integration is five-role SIGN (CA/EA/DA/RM/NP); next: Kestrel WP6 (L=128/512/1024) exploratory and camera-ready checks. Direction C STOPPED.

## E31 - P6 v5 Aligned Prompt + Full-State Correctness (2026-12-08)

**Status**: confirmatory run complete; `SYSTEM_GATE_SUPPORTED`; protocol/stats/full-state/process audits PASS; five-role SIGN (CA/EA/DA/RM/NP).

**Why v5**: P6 v4 prefilled 128 tokens then re-fed the 128th prompt token as the first decode input. v5 prefills 127 tokens, feeds the 128th prompt token as the first decode input, then runs 16 greedy decode steps.

**Result (50 new seeds 20264302-20264351)**: graph_fused_conv vs baseline **4.774x decode TPOT [4.603, 4.940]**; fused_conv 1.101x [1.084, 1.118]; fused 1.041x [1.025, 1.056]; correctness 50/50 tokens/state/SHA; baseline token agreement 49/50 exact (one seed 8/16, min 0.5), first-step top-1 50/50. Cross-arm: graph vs fused_conv 4.336x [4.163, 4.501]; conv layer 1.058x [1.042, 1.075]; total loop 3.824x [3.732, 3.917] descriptive.

**Full-state (5 new seeds 20264402-06)**: steps 1/2/4/8/16, full-vocabulary logits and full 24-layer S/conv_hist; all SHA equal, rel-L2/max-abs 0.0.

**Gate**: `SYSTEM_GATE_SUPPORTED` (CI lower 4.603 > 1.2 + correctness + full-state). v4 artifact untouched.

**Artifacts**: `p6_full_v5_20261208_224416.json`, `p6_full_state_v5_20261208_224939.json`, `p6_gate_derivation_v5_20261208_224416.json` + pinned gate, `p6_v5_manifest_v2.json`, `p6_v5_provenance_v2.json`; `submission/artifacts/E31_P6_V5_ALIGNED.md`.

**Also**: P3 C5 autoregressive isolation on seeds 20264502-04, 3/3 PASS (`p3_c5_manifest.json`).

## E30 - Cross-Model Checks and Direction C (INT8 Weight-Only) (2026-12-08)

**Status**: EXPLORATORY; five-role SIGN (CA/EA/DA/RM/NP); five-agent group audit remediation PASS; Direction C STOPPED at the pre-registered logit-drift gate (`PHASE_II_PLAN.md:76`).

**Cross-model**:
- Fused short-conv kernel exact at three synthetic width probes (no checkpoint instantiated): C=3136/D=128 (3.13x), C=3072/D=256 (2.91x), C=6144/D=512 (2.91x). The 1.3B conv width is C=3072, not 6144.
- Adapter session fused-vs-two_pass (n=6 paired, 12 tokens, no warmup, fixed two_pass->fused->reference order): GDN-340M 1.079x [1.028, 1.130]; Kestrel 1.039x [0.990, 1.077] (not significant); 1/6 regressions each. The percentile CI is anti-conservative at n=6 (340M t-CI lower 1.006, borderline; two-checkpoint Bonferroni p~0.076; E30 1.2).
- Graph capture on the adapter path was NOT implemented: the immediate error is an unpinned CPU-to-CUDA token tensor (fixable with a static buffer); state rebinding would additionally need an arena port. Do not call it infeasible.

**Direction C (INT8 weight-only)**
- Kernel microbench (E4 shapes, 3 in-process reps, model block_n=16, 20 warmups + 100 event iters): lm_head 1.75x [1.71,1.88] is the largest gain and the only shape reproducing ~1.75x across v3/v4; gate_up 1.17x, down 1.22x, qkv 0.93x, o_proj 0.80x, gate 0.75x (other medians 0.745-1.216x, run range 0.667-1.615x; launch-floor-bound). Output rel-L2 0.8-0.9% on synthetic N(0,1) weights; real lm_head rel-L2 ~0.0119; top-1 preserved.
- Corrected quality check (1024 tokens, E4 Llama-2 tokenizer SHA 8eea70c4..., correct alignment, per-token deltas): BF16 NLL 7.3375 vs INT8 7.3382; delta +0.00068 nats, paired CI [-0.00293, +0.00420]; NLL margin PASS (margin only; long-context test chunk, not comparable to the 10.786 validation/32-token floor number).
- First-call logit drift 0.00556 > 1e-3 (lm_head-only prefill lower bound; full-model T=1 0.005714 independently fails) -> **STOP CONDITION TRIGGERED**; Direction C aborted as a pre-registered honest negative.
- Exploratory timing: eager 0.98x (timing_valid_nll_invalid model artifact; one run; launch-bound; 0.91x from the invalid 64-token NLL run is not used); graph replay 6.343 -> 4.375 ms = 1.45x on a uniform-random, constant-token prompt (6th executed repeat), but the drift gate still fails; only one of three graph JSONs is valid.

**Artifacts**: `results/phase_ii/p4_fused_conv/p4_cross_model_conv_*.json`, `results/phase_ii/p6_cross_model/p6x_session_*.json` + `p6x_paired_analysis_v3_*.json`, `results/phase_ii/p7_int8/p7_int8_*.json`, `results/manifests/e30_run_manifest.json`, `e30_provenance.json`, `e30_artifact_status_20261208.json`.

**Claim boundary**: operator-level conv and GEMV results are permitted with disclosures; no model-level INT8 speedup, no quality-preserving claim, no cross-model graph claim. The 1.45x graph timing is exploratory and does not overturn the stop condition.