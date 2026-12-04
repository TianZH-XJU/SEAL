# ARTIFACT PACKAGE — SEAL 研究证据包（只读复现说明）

> 版本：1.0（2026-12-01，HEAD 见 `git rev-parse HEAD`）。本包为**copy-only 索引与说明**，不含数据本体（数据在 `triadic-gdn-inference/results/` 与 `results/` 原位）。
> 目标：任何审计者可按本说明在同类环境复核证据链。

## 1. 环境指纹

`triadic-gdn-inference/results/ENVIRONMENT_FINGERPRINT.json`（只读驱动查询实采）：Windows 11、Python 3.12.16、torch 2.14.1+cu130、RTX 3050 Ti Laptop GPU（SM 8.6、4095.5 MiB）。每次运行前显式设置 `TRITON_DEFAULT_FP_FUSION=0`（脚本内硬断言）。checkpoint/tokenizer 校验见 `results/manifests/model_manifest.json` 与 `results/correctness/conversion_error.json`（315 tensors F32→BF16 转换误差记录）。

## 2. 复现命令序列（全部有实跑留痕；Gate A 两次 exit 未直捕、已如实披露）

| 步 | 命令 | 预期核对 |
|---|---|---|
| 1 | `cd triadic-gdn-inference && python -m pytest -q tests/test_profile_tool.py` | 25 passed（纯逻辑、无 GPU） |
| 2 | Gate A ×2：`python -u scripts/profile_model_decode.py --gate-a --mode {fused,two_pass} --run-id {fused_r1,two_pass_r1} --mode-order fused,two_pass` | 两次 `finite=true`、`state_count=24`、`stage_status=available`、chrome trace 落盘；**exit=NOT_CAPTURED**（当时未直捕，见 `reviews/rm_t2_smoke.md` 与 E13 披露） |
| 3 | 正式 T3 ×12 + smoke ×1：`python -u scripts/profile_model_decode.py --formal --mode <m> --length {128,512} --steps 8 --run-id <id> --mode-order <seq>`（smoke 加 `--smoke-run --length 128 --steps 2`） | 全 exit=0 直捕、finite、state=24、trace 7.4-28.9MB |
| 4 | E14 census：`python -u scripts/analyze_formal_traces.py`（一次，CPU ~3s） | 4 config 聚合、归组率 ~92%、`e14_kernel_census.json` |
| 5 | OPT-3 ×9：`python -u scripts/launch_gap_probe.py --mode <m> --length <L> --run-id <id>`（smoke 加 `--smoke`） | 全 exit=0 直捕、finite、state=24；K=16 裁定档 D=1.864-2.110 |
| 6 | OPT-4 ×3：`python -u scripts/gemv_microbench.py --run-id <id>`（smoke 加 `--smoke`） | 全 exit=0 直捕、sanity 8/8 pass、双分支 0.5683/0.6253 |

分析脚本：`scripts/analyze_profile.py --gate-a|--formal|--compare <a> <b> --root <dir>`；`scripts/analyze_formal_traces.py`；`scripts/launch_gap_probe.py --compare-final-hash <a> <b>`；`scripts/artifact_index.py`。

## 3. 数据表索引

`triadic-gdn-inference/results/DATA_TABLE_INDEX.json`（机器可读；gateA 2、formal_t3 12、e14_census 1、opt3 9、opt4 3、correctness 3 处：根目录 1 + formal_cmp_L128/L512 子目录各 1）。

## 4. 审计链索引（per-阶段五角色报告，`reviews/`）

| 阶段 | CA | RM | EA | DA | Plan/PS |
|---|---|---|---|---|---|
| R1-R5 状态/规划轮 | round1-6_*.md | round1-6_*.md | round1-6_*.md | round1-6_*.md | plan_supervisor_init.md §41-§45 |
| Gate A | ca_gate_a_diff.md | rm_t2_smoke.md | ea_gate_a_smoke.md | round2_da.md | §47 |
| 正式 T3 | ca_formal_plan/diff/post.md | rm_formal_post.md | ea_formal_signoff/smoke/results.md | da_formal_verdict.md | plan_next_steps.md、§48-49 |
| E14 census | ca_e14_plan/diff.md | rm_e14.md | ea_e14_results.md | da_e14_verdict.md | plan_e14_closure.md、§50 |
| OPT-3 | ca_opt3_plan/diff.md | （RM 在 RM 日志 9 对 START/END，无独立报告） | ea_opt3_signoff/smoke/results.md | da_opt3_verdict.md | plan_opt3_closure.md、§51 |
| OPT-4 | ca_opt4_plan/diff.md | （RM 在 RM 日志 3 对 START/END，无独立报告） | ea_opt4_signoff.md + results.md（**smoke 复审在 results 审计内完成，无独立 smoke 签**——如实呈现） | da_opt4_verdict.md | plan_opt4_closure.md、§52 |
| 文献全文 | ca_literature.md | rm_literature.md | ea_literature.md | da_literature_verdict.md | plan_paper_draft.md |
| 论文草稿 | ca_paper_draft.md | rm_paper_draft.md | ea_paper_draft.md | da_paper_draft_verdict.md | plan_paper_v03.md |

## 5. 边界

只读包：不重跑任何实验、不覆盖任何产物；单模型（E4 Triadic GDN 400M）/单 GPU/质量未评测；算子 1.809× 与模型 1.032653×/1.026383× 并列、系统门槛 FAIL/NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 冻结；LAMBADA/RULER 未评测；已读全文=6。

## v1.1 追加（2026-12-01，E17–E21 产物族）

| 实验族 | 结果产物（`triadic-gdn-inference/results/end_to_end/`） | 审计链（`audit/`） |
|---|---|---|
| T4 配对统计（E17） | `opt_t4_{L128,L512}_block*_r2.json`（各 100）、`t4_paired_analysis_r2_n50.json`、`…_L512_n50.json`、4× `opt_t4_plan_*_log.json`、`phase1_profile_rm_r2.log` | CA/RM/EA/DA/Plan T4 终审多份 + 抽样复核 `MAINPROCESS_AUDIT_SAMPLE_REVIEW.md` |
| G3 质量（E18） | `opt_q_{lambada,ruler}_*_L*.json`（12 run）、8× `opt_q_*_vs_ref_summary.json`、`opt_q_floor_annotations.json`、`phase1_profile_g3.log` | `CA_g3_code_*`、`EA_g3_full_review`、`DA_g3_results_review`、`PLAN_g3_closeout_review` |
| G1 泛化（E19） | `opt_g1_acceptance_{fused,two_pass}.json`、`opt_g1_official_bundle_L512_g200.npz`、`opt_g1_replication_v2_{fused,two_pass,official}.json`、`opt_g1_replication_three_way.json`、`G1_INCIDENT_LOG.md` | `CA_gdn340m_*`、`CA_g1_acceptance_review`、`CA_g1_replication_*` |
| G5 即插即用（E20） | `opt_p_{tf32,compile,graph}*_pair*.json`（各 20）、3× `opt_p_*_analysis.json`、`opt_p_plan_*_log.json` | `EA_g5_p3/p1/p2_review`、`CA_g5_probe_*` |
| G1-Q 质量子研究（E21） | `opt_g1q_nll_gate.json`、`opt_g1q_samples.json`（矩阵按预注册门未跑） | `CA_g1q_plan_*`、`EA_DA_g1q_gate_review` |
| G1B 社区 checkpoint（E22） | `g1b_accept_*.json`（多 run）、`g1b_fp32_fused_*_diag.json`、`g1b_cpu_vs_gpubundle_diag.json`、`nll_gate_g1b_official_*.json`、`g1b_*_baseline.npz` | `CA_g1b_plan_review.md`、`CA_g1b_adapter_diff_review.md`、`CA_g1b_adapter_v2_review.md`（新建） |

**协议发布（论文 C1）**：预注册五角色协议的可复现入口 = 本表 + `EXPERIMENT_LOG.md` E17–E22 + `SEAL_48H_LEDGER.md` §13–13.5 + 各实验预注册计划（`T4_EXECUTION_PLAN.md`、`G3_QUALITY_EVAL_PLAN.md`、`PHASE_G_PLAN.md`、`G5_PLUGGABLE_PLAN.md`、`G1Q_QUALITY_PLAN.md`、`G1B_COMMUNITY_PLAN.md`）+ `audit/` 全链（52 份 + G1B 追加）。

**ACL 式可复现性清单（摘要）**：数据（LAMBADA `en_test.parquet` sha256 在 `results/manifests/dataset_manifest.json`；RULER 自然文本由脚本+seed 确定性构造；无受限数据）；模型（E4/GDN checkpoint sha256 登记；tokenizer `d02ad6cb…` pinned）；计算（RTX 3050 Ti 4GB、torch 2.14.1+cu130、`TRITON_DEFAULT_FP_FUSION=0` 硬断言，见 `results/ENVIRONMENT_FINGERPRINT.json`）；代码（全脚本入库，`tests/` 96 passed，退出码直捕、拒覆盖、append-only 日志）；人工评测（**无**——质量为自动指标且处于地板，如实声明）；随机性（全部 seed 预注册并记录于产物）。

## 6. 边界（v1.1 刷新，替代 §5 中过时表述）

**三模型**（E4 Triadic 383M + GDN 340M + G1B 1.3B，同族）/单 GPU/短上下文 batch-1；**质量 = 地板平行 + 门刹车（非劣性未证）**；算子 1.809× 与模型 1.032653×/1.026383× **并列**、系统门槛 FAIL/NO-GO 不变；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 冻结；**已读全文 = 10**；T4 双配置 n=50 `GATE_12X_NOT_SUPPORTED`（非 speedup 宣称）；G1B 验收阈值 prefill ≤1e-2、decode ≤5e-2（放宽容纳官方 kernel 固有差距 ~0.03）。

