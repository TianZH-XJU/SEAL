# 实验审计决定 — Corrective commit（TPOT 单位修正）

- 角色：Experiment Auditor（角色 B），只读；本文件为唯一写入，不改源码/数据/台账。
- 审计基线：`427a84f24124530356b17715c6e716bd1efbce24`；当前 HEAD：`a134217baa5c2794d09d7b20e96a0980f2de4a53`（`git log` 实核，提交标题 "Corrective audit fixes: E7 TPOT units, GEMV/GEMM classification, ledger and evidence tiers"）。
- 审计对象范围：`check_model_decode.py` 的 TPOT 分母 `len(tokens)`→`tokens.shape[1]`（`per_token_us` helper）、离线重算 E7 JSON、报告/台账/证据分级修正；**未运行任何全量 GPU 实验、未重跑 benchmark、未改 kernel/模型/框架**。

## 1. 证据核对

| 证据 | 核对结果 |
|---|---|
| `results/e7_tpot_correction.log` | L128 reference/two_pass/fused=196.112/158.710/153.691 ms/token，`speedup=1.03265`；L512=194.025/158.335/154.265，`speedup=1.02638`；与审计 #16/DECISIONS 第 18 行的比值一致。 |
| `results/end_to_end/decode_check_L128_S16_corrected.json`、`..._L512_S16_corrected.json` | 含 `corrected_from`/`source_file`、原始 `total_loop_us_samples` 与 `recorded_p50_was_total_loop_us`、三模式 `us_per_token_samples`/`us_per_token_p50`/`ms_per_token_p50`、`root_cause`（分母取到 batch 维 1）、`formula`、`audit_baseline_commit`/`correction_commit`；原始 `decode_check_L*_S16.json` 仍在、未被覆盖（CA #18 实核 mtime/hash 未变）。 |
| `results/e7_helper_smoke.log` | 离线算术自检 `per_token_us(16000,16)=1000`、`per_token_us(16000,1)=16000`，明确无 GPU/模型实验；验证分母语义，不是新的验证实验。 |
| `results/final_pytest_r2.log` | `37 passed in 8.02s`（首轮 `final_pytest.log` 亦 37 passed），无回归。 |
| `reviews/code_audit_stage_a.md` #18 | PASS：分母修复、原始 JSON 保全、speedup 不变、未重跑 GPU、kernel hash 未变、NO-GO 未翻转；非阻断提示为 helper smoke 无独立落盘日志，建议结果 JSON 记 `steps`/分母/命令行。 |
| `reviews/plan_supervisor_init.md` §35/§36 | §35 CONTINUE（仅 corrective commit，禁止夹带新实验）；§36 逐项闭环、最终 CONTINUE 允许提交收口，§36.4 永久边界：不授权新实验/kernel/模型/框架，NO-GO 不翻转。 |

## 2. 风险评估（本轮“不运行全量实验”）

- **原始证据保全：低风险**。原始 E7 JSON 保留且 hash/mtime 未变；修正文件另存为 `*_corrected.json`，保留原始样本与根因，不销毁可追溯性。
- **三模式同分母：低风险**。reference/two_pass/fused 的每 token 延迟均由同一 16-token 循环总时间除以 16 得到；共同除数不改变比值，`speedup_fused_over_two_pass` 仍 1.03265×（L128）/1.02638×（L512），算术可复算（2,539,355.22/16=158.71ms；2,459,060.30/16=153.69ms）。
- **结论不变：低风险**。绝对延迟单位修正不改变系统门槛判定；仍远低于 ≥1.2×，DECISIONS 第 18 行 NO-GO、算子 1.809× 与模型 1.03× 并列均保持；不得把修正后的绝对延迟写成性能改善或 NLP/系统贡献。
- **无显存/长跑风险**。离线校正脚本仅 `json/statistics/pathlib`，无 `torch`/CUDA 调用；无 GPU 进程、无 64K 上下文、无 4GB 显存压力、无长跑或超时风险；pytest 为既有测试套件，非全量实验。
- **实验授权面：无新增**。本轮不构成 smoke 或全量实验，不产生新的正确性/性能结论，不解除任何冻结项（E2/E8、框架、tile 调参）。

## 3. RM 适用性

**RM=N/A（适用）**：本轮无 GPU 运行、无后台长期进程、无 OOM/超时/非有限数值风险，`e7_helper_smoke.log` 为离线算术自检、pytest 为回归测试，均不属需运行监视的实验；按 E0/E3 先例，非实验性离线修订可标 N/A 并写明理由。若未来任何 GPU 实验（含重跑 E7/质量评测），RM 必须按既定阈值重新启用。

## 4. 仍需注意的残留风险（非阻断，须在报告/台账口径中控制）

1. **单位字段混用风险**：`us_per_token_p50` 数值为微秒每 token（如 153691.27），而展示口径为 `ms_per_token_p50`（153.691）；报告须按 PS §35.3 使用 ms/token 并注明“离线重算自原始 16-token 循环样本，未重跑 GPU、原始 JSON 保留”，禁止把总量值与 per-token 值混写。
2. **不得误读为性能改善**：比值不变、系统门槛仍 FAIL；任何以修正值重算加速比或翻转 NO-GO 的表述判 BLOCK（CA #18 下次复审触发条件）。
3. **helper smoke 留痕缺口**：`per_token_us` 无独立结构化产物（仅日志），须保留 `e7_helper_smoke.log` 并在结果 JSON 中记录 `steps`/分母/命令行以便自证。
4. **台账同步**：PS §36.2 提示 TASK_LOG 最后一行的 PS 格需 post-commit 改为 PASS 并回填实际 HEAD `a134217`；本报告不代改，需主会话确认。
5. **冻结边界**：LAMBADA/RULER EM 未评测、“已读全文=无”、wikitext103 与 wikitext2 split 重复哈希、E2/E8 冻结、框架 BLOCKED_BY_ENV 均不得删除或淡化。

## 5. 审计决定

**SIGN_OFF — 仅批准本 corrective commit 的“不运行全量实验”决定。** 本轮为测量单位修正与离线证据保全，范围与 CA #18/PS §35–§36 一致，无新增实验风险，RM=N/A 成立；不授权任何新实验、kernel/模型改动、框架适配或冻结项解禁，NO-GO 结论不变。
