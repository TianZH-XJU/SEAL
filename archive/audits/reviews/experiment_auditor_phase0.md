# 实验审计决定 — Phase 0（文档/测量口径清理）

- 角色：Experiment Auditor（角色 B），只读；本文件为唯一写入，不改源码/数据/配置/台账。
- 依据：`reviews/plan_supervisor_init.md` §39（Re-approval，Phase 0 文档/口径清理；基线 `7de49d37fbf4493814a0fde2b4a2a872252c7ba0`，local/remote 一致、工作树当时 clean）。
- 本轮事实：仅改文档与离线统计口径；未运行 GPU 实验、未重跑任何全量 benchmark；`recompute_e7_stats.py` 离线重跑（`results/e7_stats_recompute_r2.log`）；原始 `decode_check_L*_S16.json` 未覆盖；speedup 不变；`pytest 37 passed` 为历史归档记录（`results/final_pytest_r2.log`），非本轮新跑。
- 未改 kernel/模型/框架代码，未解禁 E2/E8，未改 NO-GO 或任何数值结论/判定，未改冻结产物 hash。

## 1. 证据核对

| 项 | 判定 |
|---|---|
| 授权范围 | PASS——改动限于 PS §39.3 允许的 `FINAL_REPORT.md`/`EXPERIMENT_LOG.md`/`AUDIT_CLOSURE.md`/`TASK_LOG.md`/`recompute_e7_stats.py` 及其 JSON 的口径文字；无越界文件。 |
| 离线重跑 | PASS——`e7_stats_recompute_r2.log` 仅打印 L128/L512 三模式 ms/token（153.691/158.710/196.112 与 154.265/158.335/194.025），与 `e7_tpot_correction.log`/sidecar/DA corrective 一致；脚本仍为纯 `json/statistics/pathlib`，无 CUDA/GPU。 |
| 原始证据保全 | PASS——`git status --short` 中原始 E7 JSON 与 `decode_check_L*_S16_corrected.json` 均未列为修改；仅 `e7_recomputed_stats.json` 与脚本按 §39.3 改口径文字；speedup 仍 1.0326526851682796 / 1.0263832374112531。 |
| 统计口径披露 | PASS——`transfer_rate`=0.0404/0.0326 明确为描述性派生量 `(speedup−1)/(1.809−1)`（非实测传递效率/贡献）；p90/p95 为自定义最近秩顺序统计量 `int(q·n)−1`（n=5 时相等），不与 300 样本或线性插值横比；p90 speedup L128=0.9865 / L512=1.0539 须并列披露。 |
| pytest | 历史记录——37 passed 为既有归档（`final_pytest_r2.log`），本轮未重跑，不得表述为本轮新验证。 |

## 2. 实验风险评估（本轮“不运行全量实验”）

- **无显存/长跑风险**：无 GPU 上下文、无 4GB 显存压力、无后台长进程/PID，无 OOM/超时/样本数为 0/非有限数值等实验事件。
- **无新性能结论**：所有数值均来自保留原始样本的描述性重算，未引入新测量、新 seed、新 kernel 配置或新对照；speedup 1.03265×/1.02638× 与系统门槛 FAIL 不变。
- **原始证据可追溯**：原始 JSON → sidecar → 离线统计链完整，口径文字修订不触碰原始样本与 hash。
- **授权面无新增**：本轮不构成 smoke 或全量实验，不产生新的正确性/性能/质量判定；Phase 1 仅候选，实施前必须重新走 Smoke → CA → EA → PS（并按实验类型启用 RM），本 SIGN_OFF 不授权任何 Phase 1 工作。

## 3. RM 适用时标 N/A 的理由

**RM=N/A（适用）**：本轮无 GPU 运行、无长期进程、无显存/超时/非有限风险，仅离线统计与文档口径修订（PS §39.3 明确本轮 RM=N/A）；`e7_stats_recompute_r2.log` 为离线产物。未来任何 GPU 实验（含 Phase 1 的任何实施）必须按既定阈值重新启用 RM。

## 4. 永久边界（不变，PS §39.5）

算子 1.809× 与模型 1.03× 并列；系统门槛 FAIL / Go-No-Go = NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结；LAMBADA/RULER EM 未评测；已读全文=0；不宣称 NLP 贡献或系统加速；框架、tile 调参、Windows 外启动继续 BLOCK。提交后仍需 PS post-commit 核对，本审计不代改文件。

## 5. 审计决定

**SIGN_OFF — 仅批准 Phase 0“不运行全量实验”的决定。** 本轮为文档/离线口径清理，范围符合 PS §39，原始证据保全、无显存/长跑/新性能结论、NO-GO 与全部永久边界不变，RM=N/A 成立；不授权任何 Phase 1 实验、kernel/模型改动、框架适配或冻结项解禁。
