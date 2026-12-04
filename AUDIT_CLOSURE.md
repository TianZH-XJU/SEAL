# Corrective Audit Closure Index（REQUEST CHANGES 应答终稿）

> 本文件仅为证据索引，不新增实验、不改 kernel/模型、不解禁冻结项。
> 用户审计基线链：`427a84f` → `a134217` → `34b4a32` → `362ed12` → `56ea93f` → `7de49d3`（本索引提交）；Phase 0 重新批准见 `reviews/plan_supervisor_init.md` §39。
> 日期：2026-11-26（UTC+08:00）；提交时间示例：2026-11-25 20:39 UTC = 2026-11-26 04:39 UTC+08:00。

## 1. P0 / P1 修正项逐条索引

| 审计要求 | 状态 | 证据位置 |
|---|---|---|
| E7 TPOT 分母：`len(tokens)`（batch=1）→ `tokens.shape[1]`=16 | DONE | `triadic-gdn-inference/scripts/check_model_decode.py`（`per_token_us`、`time_mode`）；CA #18 `reviews/code_audit_stage_a.md` |
| μs/token 单位规则与 ms/token 展示分离 | DONE | `triadic-gdn-inference/results/end_to_end/e7_recomputed_stats.json`：`unit_rule`；`e7_helper_smoke.log`：16000/16=1000 |
| 原始 JSON/samples 不被覆盖；离线 sidecar 注明公式/源文件/commit/steps/单位 | DONE | `decode_check_L128_S16.json`、`decode_check_L512_S16.json` 原样保留；`decode_check_L*_S16_corrected.json`、`e7_tpot_correction.log`；RM `runtime_monitor_audit_response.md` |
| DA 正文重算 p50/p90/p95/mean/sd 与派生比例 | DONE | `reviews/data_analyst_e7.md` §2 全表；`results/end_to_end/e7_recomputed_stats.json`；DA `data_analyst_audit_response.md` PASS |
| EXPERIMENT_LOG 区分原始 loop 总时延 / per-token / speedup / 文件路径 | DONE | `EXPERIMENT_LOG.md` E7「结果」行四段编号 |
| 撤销旧 recurrent 2.3%/4.0%，24 层估算标 UNCONFIRMED | DONE | `reviews/data_analyst_e7.md` §3；`EXPERIMENT_LOG.md` E7 DA 行；24×56.320µs=1.352ms→0.88%，24×101.888µs=2.445ms→1.54% |
| 三套口径未交叉校准，不断言 MLP/projection/host 瓶颈 | DONE | `reviews/data_analyst_e7.md` §3；`FINAL_REPORT.md` 瓶颈定位行 |
| Profiler 分离 op-level 与 kernel-level，不相加 | DONE | `FINAL_REPORT.md`：`aten::mm` 54.85% / cuBLAS GEMV 35.03% / CUTLASS GEMM 11.15% / fused 6.49%；107.52% 无物理意义 |
| ~1.07× 仅 GPU CUDA-time 条件估计，不作端到端 Amdahl 上限 | DONE | `FINAL_REPORT.md` 瓶颈定位行；CA corrective note `reviews/code_audit_stage_a.md` |
| 文献计数统一为 1+9=10；证据分级；已读全文=0 | DONE | `RELATED_WORK.md`、`PROJECT_STATUS.md` 模块 6 行、`CORE-THINKING.md` §12 |
| Stage 4 / 模块 6 / Stage 8 状态同步 | DONE | `PROJECT_STATUS.md`：Stage4 闭环、模块6 DONE、Stage8 `CLOSED_NO_GO — report archived; planned NLP evaluation incomplete` |
| 监督记录追加 Post-Commit Review 而不覆盖历史 | DONE | `reviews/plan_supervisor_init.md` §38（未覆写 §34/§36/§37） |
| TASK_LOG 补 E6–E9、模块 6、最终归档 | DONE | `TASK_LOG.md` 对应行 |

## 2. 五角色审计链（全部实际执行）

| 角色 | 报告 | 结论 |
|---|---|---|
| CA Code Auditor | `reviews/code_audit_stage_a.md` #18/#19 | PASS（TPOT 分母、离线重算、报告口径） |
| EA Experiment Auditor | `reviews/experiment_auditor_audit_response.md` | SIGN_OFF（本轮不运行全量实验） |
| DA Data Analyst | `reviews/data_analyst_audit_response.md` | PASS（含两项 REQUEST CHANGES 复查闭环） |
| RM Runtime Monitor | `reviews/runtime_monitor_audit_response.md` | N/A（无长跑，说明原因；保全检查 PASS） |
| PS Plan Supervisor | `reviews/plan_supervisor_init.md` §38 | **STRICT_CLOSURE** |

## 3. 复算关键数字（必须并列）

- 模型 TPOT p50：L128 fused/two-pass/reference = **153.691 / 158.710 / 196.112 ms/token**；L512 = **154.265 / 158.335 / 194.025 ms/token**
- speedup：L128 **1.032653×**、L512 **1.026383×**；p90/p95 为自定义顺序统计量 `int(frac*n)-1`（n=5 时 p90=p95=第4个值，**非 nearest-rank，不作可靠尾延迟结论**），p90 speedup 0.986528× / 1.053852×（方向不一致）
- 算子级 fused p50 56.320µs，**1.809×**；模型级约 1.03×；二者必须并列。
- 系统门槛 1.2× **FAIL**；NO-GO 不翻转。

## 4. 永久边界

Stage7 `BLOCKED_BY_ENV`；Stage8 `CLOSED_NO_GO`；E2/E8 `PRE_GENERATED_FROZEN_UNUSED`；LAMBADA/RULER 判“未评测”；已读全文 = 0；不宣称 NLP 或系统贡献。后续任何新实验（含 Phase 1 逐层 profiling）须重新审批并启用 RM。

## 5. 本地/远端核验

 corrective 终态提交 `56ea93f4e20d4574d6a10fae4768d1ccd3781eae`，索引提交 `7de49d37fbf4493814a0fde2b4a2a872252c7ba0`：两者均在 main；`pytest 37 passed` 是归档报告中的本地记录，当前远端提交无可见 CI status checks，不能由 GitHub 独立验证。最终 HEAD/clean/synced 以本地 `git rev-parse HEAD`、`git status --short`、`git ls-remote origin refs/heads/main` 与 `git rev-list --left-right --count` 的实际命令输出为准，不写入可能过期的硬编码快照。
