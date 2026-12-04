# 数据分析报告 — Phase 1 T2 Smoke（只读）

> 角色 C（Data Analyst），**只读声明**：未修改任何源码、配置、数据、日志或其他报告；仅新建本报告 `reviews/da_t2_smoke.md`。
> 对象：`results/t2_smoke_analyze.log` 与其结构化产物 `results/end_to_end/profile_t2_summary.json`（用户所称 `t2_smoke_analyze.json` 的实际落盘路径）、`results/end_to_end/profile_fused_L128_stages.json`、`profile_two_pass_L128_stages.json`、`results/t2_smoke_fused.log`、`t2_smoke_two_pass.log`。
> 性质：T2 Smoke 的 DA 的合同符合性审查；无性能结论、无速度比/显著性分析。

---

## 0. 结论：**PASS**

T2 Smoke 的分析脚本输出严格限定为连通性/元数据描述，阶段级空表与 `unavailable` 如实标记，Chrome trace 可用，原始 JSON 与冻结产物未改，NO-GO / E2/E8 / 所有永久边界不变。无 REQUEST CHANGES。

*路径说明*：仓库中不存在名为 `results/t2_smoke_analyze.json` 的文件；分析产物实际为 `results/end_to_end/profile_t2_summary.json`，且 `results/t2_smoke_analyze.log` 打印的是同一 JSON。内容已按实际路径完整复核；若审计引用必须逐字一致，建议更正引用或补一份同名副本，此为非阻塞命名提示。

---

## 1. 分析脚本仅描述连通性（PASS）

`profile_t2_summary.json` / `t2_smoke_analyze.log` 内容完全一致：`n=2`，两行字段仅含
`file / mode / length / steps / fp_fusion / instrumented / trace_backend / stage_status / finite / state_count / top_event`；
`note = "T2 smoke only: no speedup, bootstrap or bottleneck claim"`。

- 无 speedup、无 bootstrap/CI、无 p50/p90/p95、无耗时比值、无“瓶颈”“改善”“传递”等性能或因果表述。
- 两行均为 `mode=fused|two_pass`、`length=128`、`steps=4`、`fp_fusion='0'`、`instrumented=true`、`trace_backend='chrome'`、`stage_status='unavailable (stage ranges belong to T3, not authorized here)'`、`finite=true`、`state_count=24`、`top_event='aten::mm'`，与 `t2_smoke_fused.log` / `t2_smoke_two_pass.log` 的 smoke JSON 一致。
- 符合 T2 授权边界：只验证工具连通、`--mode` 生效、trace/JSON 生成、state/conv 快照与输出有限性；不做性能结论。

---

## 2. 阶段表空且 unavailable 如实（PASS）

两份 `profile_*_L128_stages.json`：`stage_table = []`、`stage_status = "unavailable (stage ranges belong to T3, not authorized here)"`、`abort_reason = null`、`instrumented = true`；未伪造阶段区间数值，符合 PHASE1_APPROVAL_PACKET §3/§5 的“不可拆分标 unavailable、不得猜数、不阻塞整轮”合同。

- `top_events[0].key = 'aten::mm'` 只作事件名记录，未被脚本升级为瓶颈结论。
- 两份文件均含 `baseline_commit`、`mode/mode_order`、`length/steps/batch`、`fp_fusion`、`trace` 等元数据，schema 字段与预定合同一致（correctness 结构化字段在 T2 smoke 阶段未产出，符合 §7“Smoke 只验证连通与有限性”）。

---

## 3. Chrome trace 可用（PASS）

- `trace.requested='chrome'`、`trace.active='chrome'`、`trace.error=null`、`trace.nsight='unavailable (not attempted)'`。
- 实际文件 `profile_fused_L128.trace.json`（14,653,727 B）与 `profile_two_pass_L128.trace.json`（14,807,746 B）存在且开头为 Chrome trace JSON（`schemaVersion: 1`、`deviceProperties` 指向 RTX 3050 Ti），确认未走 structured fallback，也未声称完成 Nsight。

---

## 4. 原始 JSON / 冻结 hash 未改（PASS）

DA 只读核对：`decode_check_L128_S16.json` SHA256=`C5C60D13…BDCB52`、`decode_check_L512_S16.json`=`2BE1CC7C…09760A3D`，`git status` 中均非 modified；冻结产物 `two_pass_frozen_E3.json`=`AE3D8709…A9973`、`fused.json`=`8D2052C0…2C4F03`、`two_pass_rerun.json`=`E732E291…B002A`、`benchmark_manifest.json`=`E9448C4C…C626C`，全部与此前记录逐字一致。本轮 git status 仅显示 T2 代码/审计文件与新增 trace/stage/smoke 产物，无数据或冻结 hash 变更。

NO-GO 未翻转：T2 smoke 产物不含任何解禁或收益宣称；`FINAL_REPORT.md`、`EXPERIMENT_LOG.md`、`DECISIONS.md` 本轮未改；E2/E8 仍 `PRE_GENERATED_FROZEN_UNUSED`，Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`，LAMBADA/RULER 未评测，全文阅读=0，不宣称 NLP/系统贡献。

---

## 5. 一句话总判定

**PASS：T2 smoke 分析仅输出 n=2 的连通性元数据（mode/fp_fusion/instrumented/trace_backend/finite/state_count/top_event），明确“no speedup, bootstrap or bottleneck claim”；两配置 `stage_table=[]` 且 `stage_status=unavailable` 如实、Chrome trace 生成成功且 nsight 标未尝试；原始 JSON 与冻结 hash 未变，NO-GO/E2E8 等永久边界不动。非阻塞提示：用户所指 `t2_smoke_analyze.json` 实际落盘为 `profile_t2_summary.json`（日志内容一致）。**
