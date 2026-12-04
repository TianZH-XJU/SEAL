# -*- coding: utf-8 -*-
"""Append v1.1 addendum to ARTIFACT_PACKAGE (new artifact families + checklist + boundary refresh)."""
import io

p = "ARTIFACT_PACKAGE.md"
s = io.open(p, encoding="utf-8").read()
if "## v1.1 追加（2026-12-01" in s:
    print("already present")
else:
    s = s.rstrip() + """

## v1.1 追加（2026-12-01，E17–E21 产物族）

| 实验族 | 结果产物（`triadic-gdn-inference/results/end_to_end/`） | 审计链（`audit/`） |
|---|---|---|
| T4 配对统计（E17） | `opt_t4_{L128,L512}_block*_r2.json`（各 100）、`t4_paired_analysis_r2_n50.json`、`…_L512_n50.json`、4× `opt_t4_plan_*_log.json`、`phase1_profile_rm_r2.log` | CA/RM/EA/DA/Plan T4 终审多份 + 抽样复核 `MAINPROCESS_AUDIT_SAMPLE_REVIEW.md` |
| G3 质量（E18） | `opt_q_{lambada,ruler}_*_L*.json`（12 run）、8× `opt_q_*_vs_ref_summary.json`、`opt_q_floor_annotations.json`、`phase1_profile_g3.log` | `CA_g3_code_*`、`EA_g3_full_review`、`DA_g3_results_review`、`PLAN_g3_closeout_review` |
| G1 泛化（E19） | `opt_g1_acceptance_{fused,two_pass}.json`、`opt_g1_official_bundle_L512_g200.npz`、`opt_g1_replication_v2_{fused,two_pass,official}.json`、`opt_g1_replication_three_way.json`、`G1_INCIDENT_LOG.md` | `CA_gdn340m_*`、`CA_g1_acceptance_review`、`CA_g1_replication_*` |
| G5 即插即用（E20） | `opt_p_{tf32,compile,graph}*_pair*.json`（各 20）、3× `opt_p_*_analysis.json`、`opt_p_plan_*_log.json` | `EA_g5_p3/p1/p2_review`、`CA_g5_probe_*` |
| G1-Q 质量子研究（E21） | `opt_g1q_nll_gate.json`、`opt_g1q_samples.json`（矩阵按预注册门未跑） | `CA_g1q_plan_*`、`EA_DA_g1q_gate_review` |

**协议发布（论文 C1）**：预注册五角色协议的可复现入口 = 本表 + `EXPERIMENT_LOG.md` E17–E21 + `SEAL_48H_LEDGER.md` §13–13.5 + 各实验预注册计划（`T4_EXECUTION_PLAN.md`、`G3_QUALITY_EVAL_PLAN.md`、`PHASE_G_PLAN.md`、`G5_PLUGGABLE_PLAN.md`、`G1Q_QUALITY_PLAN.md`）+ `audit/` 全链（52 份）。

**ACL 式可复现性清单（摘要）**：数据（LAMBADA `en_test.parquet` sha256 在 `results/manifests/dataset_manifest.json`；RULER 自然文本由脚本+seed 确定性构造；无受限数据）；模型（E4/GDN checkpoint sha256 登记；tokenizer `d02ad6cb…` pinned）；计算（RTX 3050 Ti 4GB、torch 2.14.1+cu130、`TRITON_DEFAULT_FP_FUSION=0` 硬断言，见 `results/ENVIRONMENT_FINGERPRINT.json`）；代码（全脚本入库，`tests/` 96 passed，退出码直捕、拒覆盖、append-only 日志）；人工评测（**无**——质量为自动指标且处于地板，如实声明）；随机性（全部 seed 预注册并记录于产物）。

## 6. 边界（v1.1 刷新，替代 §5 中过时表述）

**双模型**（E4 Triadic 383M + GDN 340M，同族）/单 GPU/短上下文 batch-1；**质量 = 地板平行 + 门刹车（非劣性未证）**；算子 1.809× 与模型 1.032653×/1.026383× **并列**、系统门槛 FAIL/NO-GO 不变；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 冻结；**已读全文 = 10**；T4 双配置 n=50 `GATE_12X_NOT_SUPPORTED`（非 speedup 宣称）。
"""
    io.open(p, "w", encoding="utf-8").write(s + "\n")
    print("v1.1 addendum appended")
