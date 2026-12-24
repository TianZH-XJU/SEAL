# 数据分析报告 — Phase 0 文档/口径清理复核（只读）

> 角色 C（Data Analyst），**只读声明**：未修改任何源码、配置、数据、日志或其他报告；仅新建本报告 `reviews/data_analyst_phase0.md`。
> 复核对象：`FINAL_REPORT.md` 第 8 行、`EXPERIMENT_LOG.md` E7 第 107–109 行、`reviews/data_analyst_e7.md` 第 36–38 行、`triadic-gdn-inference/scripts/recompute_e7_stats.py`、`results/end_to_end/e7_recomputed_stats.json`、`TASK_LOG.md` 第 22 行、`reviews/plan_supervisor_init.md` §38/§39、`AUDIT_CLOSURE.md`。

---

## 0. 结论：**PASS**

Phase 0 仅在授权范围内做了口径文字修订；全部关键数值未变，表述边界已按 §39.3 闭环，无 REQUEST CHANGES。

---

## 1. 传递率改为描述性派生量（PASS）

| 文件 | 当前表述 | 判定 |
|---|---|---|
| `FINAL_REPORT.md:8` | “算子与模型级 speedup 的净增量比值为 **4.04%/3.26%**；这是描述性派生量，**不是实测的因果收益传递效率**，不写进论文核心贡献” | PASS |
| `EXPERIMENT_LOG.md:108` | “算子 1.809× 与模型 speedup 的净增量比值为 4.04%/3.26%（描述性派生量，非实测因果传递效率）” | PASS |
| `reviews/data_analyst_e7.md:38` | “净增量比值 `(模型speedup−1)/(算子speedup−1)`：4.04%/3.26%。这是**描述性派生量，不是实测的因果收益传递效率**；不得据此断言‘算子收益有多少被传递’，也不写进论文核心贡献” | PASS |

三处均不再使用“收益传递率/传递效率”这类因果宣称，与 PS §38.3 第 2 条和 §39.3 授权一致。

---

## 2. p90/p95 自定义顺序统计量命名（PASS）

- `recompute_e7_stats.py:17-24` 函数 `custom_order_statistic` 明确注释：`int(frac*n)-1`，**NOT standard nearest-rank**；n=5 时 p90=p95 取第 4 个值；仅为复现历史数字，不作可靠尾延迟估计，禁止与其他分位数方法横比。
- `e7_recomputed_stats.json:6` 新增 `quantile_definition`：“custom order statistic int(frac*n)-1, NOT nearest-rank; n=5 -> p90=p95=4th sorted value; do not use as reliable tail latency”。DA 正文第 25 行也写明口径 `sorted[int(q*n)-1]`、n=5、单位 µs/token。
- `AUDIT_CLOSURE.md:38` 与 PS §38.3 第 3 条同步声明“非 nearest-rank、不与 300 样本或线性插值横比”。命名闭环，无残留“p90/p95 为可靠尾延迟”表述。

---

## 3. 数值未变（PASS）

- `e7_recomputed_stats.json`：`speedup_two_pass_over_fused` L128=**1.0326526851682796**、L512=**1.0263832374112531**；p90 speedup=0.9865281416928101 / 1.0538518285366774；transfer=0.0403617863637572 / 0.03261215996446619。
- `per_token_ms_p50`：L128 fused/two_pass/reference=**153.691/158.710/196.112 ms/token**；L512=**154.265/158.335/194.025 ms/token**。
- DA 只读从原始 `decode_check_L128/L512_S16.json` 的 samples ÷16 重算，分位数、min/max/mean/sd 与 JSON 逐字段一致；speedup、p90 方向与描述性比值均与 Phase 0 前相同。Phase 0 只改说明文字，未触及任何数值、原始 JSON、冻结 hash 或判定结论。
- 永久边界仍成立：算子 1.809× 与模型 ~1.03× 并列、系统门槛 FAIL / NO-GO、E2/E8 冻结、LAMBADA/RULER 未评测、已读全文=0、不宣称 NLP/系统贡献。

---

## 4. TASK_LOG / AUDIT_CLOSURE 与提交链（PASS）

- `TASK_LOG.md:22` 最终归档行 PS 格写“PASS §38 Post-Commit Audit Review（§39 Phase0 重新批准）”，状态 `CLOSED_NO_GO`；E6–E9、模块 6、最终归档行均在（第 17–22 行），与 PS §38.1“台账与边界闭环”一致。
- `plan_supervisor_init.md` §38 判定 **STRICT_CLOSURE**（不覆写 §34/§36/§37 历史），§39 为 Phase 0 **重新批准**：仅允许改 `FINAL_REPORT.md`、`EXPERIMENT_LOG.md`、`AUDIT_CLOSURE.md`、`TASK_LOG.md`、`recompute_e7_stats.py` 及 JSON 的口径文字；禁止改 kernel/模型/框架、解禁 E2/E8、改 NO-GO 或数值、跑 GPU/重跑 benchmark。本轮变更文件清单与该授权范围一致，未见越界。
- `AUDIT_CLOSURE.md:4` 基线链 `427a84f → a134217 → 34b4a32 → 362ed12 → 56ea93f → 7de49d3`；DA 实核当前 `git rev-parse HEAD = 7de49d37fbf4493814a0fde2b4a2a872252c7ba0`，`git ls-remote origin refs/heads/main` 为同一 SHA，`git rev-list --left-right --count HEAD...origin/main = 0 0`；工作树存在 Phase 0 未提交的口径修改（符合“本轮为纯文档/口径修订，提交后再核对”的授权状态）。
- `AUDIT_CLOSURE.md:48` 明确：“`pytest 37 passed` 是归档报告中的本地记录，当前远端提交无可见 CI status checks，不能由 GitHub 独立验证；HEAD/clean/synced 以实际命令输出为准，不写入可能过期的硬编码快照。”DA 复核仓库根 `.github` 目录不存在、无 workflow 文件，故“无 CI status checks”属实；`37 passed` 在多份本地审计报告中留痕但未虚报为远端 CI。表述诚实，PASS。

---

## 5. 一句话总判定

**PASS：Phase 0 的传递率已改为描述性派生量（FINAL_REPORT/EXPERIMENT_LOG/DA 正文三处一致），p90/p95 已在脚本与 JSON `quantile_definition` 命名为自定义顺序统计量 `int(frac*n)-1`（非 nearest-rank、不可横比），全部数值（speedup 1.032653/1.026383、p50 153.691/158.710/196.112 与 154.265/158.335/194.03 ms/token）未变；TASK_LOG §38/§39、AUDIT_CLOSURE 基线链与 pytest 本地记录/CI 说明均核对一致，NO-GO 与所有永久边界未动。**
