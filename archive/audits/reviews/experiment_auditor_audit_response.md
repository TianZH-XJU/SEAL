# 实验审计决定 — REQUEST CHANGES 统计口径修订轮

- 角色：Experiment Auditor（角色 B），只读；本文件为唯一写入，不改源码/数据/配置/台账。
- 基线：`362ed120fee5f746332e67e222b96bde81c332fc`（`git log` 实核，HEAD 即该提交）。
- 本轮范围：按 REQUEST CHANGES 仅做 P0/P1 文档与统计口径修正；新增离线脚本 `triadic-gdn-inference/scripts/recompute_e7_stats.py`，从保留的原始 E7 JSON 重算 p50/p90/p95/min/max/mean/sd、per-token 换算及派生比值，产物 `results/e7_stats_recompute.log` 与 `results/end_to_end/e7_recomputed_stats.json`；`pytest` 37 passed（`results/final_pytest_r2.log`）。
- 明确事实：**未运行任何 GPU 实验、未重跑任何全量 benchmark、未改 kernel/模型/框架**；原始 `decode_check_L*_S16.json` 未被覆盖（`git status` 仅显示文档修改 + 3 个新增离线产物）。

## 1. 证据核对

| 项 | 判定 |
|---|---|
| 离线性与范围 | PASS——`recompute_e7_stats.py` 仅 `json/statistics/pathlib`，从 E2E 原始 JSON 读取 `us_per_token.samples` 并按 `steps=16` 重算；无 `torch`/CUDA、无 GPU 进程、无 benchmark 调用。 |
| 原始证据保全 | PASS——原始 JSON 未进入 `git status` 修改列表；新产物另存，JSON 内 `source="raw E7 JSON preserved; no GPU rerun"`、记 `baseline_commit`、分母与单位规则。 |
| 数值一致性 | PASS——L128/L512 p50 per-token 换算为 fused 153.691/154.265、two_pass 158.710/158.335、reference 196.112/194.025 ms/token；`speedup_two_pass_over_fused`=1.0326526851682796 / 1.0263832374112531，与 `e7_tpot_correction.log`、sidecar、DA corrective 逐位一致。 |
| 回归 | PASS——`pytest` 37 passed，无测试回归。 |
| 结论边界 | PASS——NO-GO、算子 1.809× 与模型 1.03× 并列、系统门槛 FAIL 未被改动；新统计仅为描述性重算。 |

## 2. 实验风险评估（本轮“不运行全量实验”）

- **原始 JSON 未覆盖：低风险**。重算只读原始样本并写入新文件；可追溯链完整（原始数据 → sidecar → 本轮统计）。
- **无显存/长跑风险**。脚本纯离线，无 CUDA 上下文、无 4GB 显存压力、无 64K 上下文、无长跑或超时；无需 RM 守护。
- **无新性能结论**。p50/p90/p95/mean/sd 均为同一批原始样本的统计量重算，未引入新测量、新 seed、新 kernel 配置或新对照；`speedup` 不变，系统 FAIL 不变。
- **授权面无新增**。不产生新的正确性、性能或质量判定；不解锁 E2/E8、框架、tile 调参；不授权任何未来 GPU 实验。
- **NO-GO 不变**：远低于 1.2×，DECISIONS 第 18 行 NO-GO 与 FINAL_REPORT 结论保持。

## 3. RM 适用时标 N/A 的理由

**RM=N/A（适用）**：本轮无 GPU 运行、无后台长进程/PID、无 OOM/超时/非有限数值/样本数为 0 等实验风险，仅离线统计与 `pytest` 回归；按 E0/E3 先例，非实验性离线修订可标 N/A 并写明理由。未来任何 GPU 实验（重跑 E7、质量评测、benchmark）必须按既定阈值重新启用 RM。

## 4. 仍需如实披露的残留风险（非阻断）

1. **p90 方向不一致**：`p90_speedup_two_pass_over_fused` 在 L128 为 **0.9865**（fused 尾部反而慢），L512 为 1.0539；禁止只报 p50 而隐去 p90/p95，须并列披露，避免把模型级收益说成稳定。
2. **派生指标不得当新结论**：`transfer_rate`（L128 0.0404、L512 0.0326）是 `(speedup−1)/(1.809−1)` 的比值式描述统计，不是实测传递效率或 NLP/系统贡献；须标注为派生量，不得据此宣称“4% 收益传递”。
3. **分位数方法口径**：n=5 样本用 `int(frac*n)-1` 近邻秩，p90 与 p95 在该样本量下取同一序号；报告须说明方法与样本数，禁止与早期 300 样本分位数直接横比。
4. **单位字段**：`us_per_token_p50` 为微秒/token，`per_token_ms_p50` 为毫秒/token；报告按 ms/token 展示并注明“离线重算自原始样本、未重跑 GPU”，不得混写总量与 per-token。
5. **冻结边界**：LAMBADA/RULER EM 未评测、“已读全文=无”、wikitext103 与 wikitext2 split 重复、E2/E8 冻结、框架 BLOCKED_BY_ENV 均不得淡化或删除。

## 5. 审计决定

**SIGN_OFF — 仅批准本轮“不运行全量实验”的决定。** 本轮为统计口径与文档的离线修订，范围符合 REQUEST CHANGES，原始证据保全、无 GPU/显存/长跑风险、无新性能结论、NO-GO 不变，RM=N/A 成立；不授权任何新实验、kernel/模型改动、框架适配或冻结项解禁。
