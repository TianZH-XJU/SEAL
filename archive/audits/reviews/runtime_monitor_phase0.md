# 运行监视报告 —— Phase 0（RM: N/A）

- **角色**：运行监视智能体（RM），全程只读；本报告为唯一新建文件，未改源码/数据/日志/其他报告。
- **时间/基线**：2026-11-27；HEAD `7de49d37fbf4493814a0fde2b4a2a872252c7ba0`（`Add consolidated corrective audit closure index`），前序 `56ea93f`（审计应答闭环）、`362ed12`（基线快照）。
- **判定**：**N/A** —— Phase 0 不存在需要监视的长时运行实体，运行告警阈值流程不适用；不是漏监。

## 1. N/A 原因

| 事实 | 取证 |
|---|---|
| 无长跑 GPU 实验 | `results/e7_formal.log` 仍 9,358 B、mtime **2026-11-26 03:45:32**（E7 原轮结束时刻），跨日至 Phase 0 仍零增长；GPU **9 MiB / 4096 MiB、util 0%** |
| 无后台 benchmark | `Win32_Process` 检索 `python / pytest / benchmark / nvidia-smi`：0 命中；无新增 benchmark 日志；microbench 冻结结果 hash 未变 |
| 无模型/质量全量运行 | `quality_full_run.log`、`quality/quality_full.json` mtime 仍属 11-26 04:xx 前轮；本轮未启动模型加载/解码或质量评测 |
| 本轮实际工作 | ①离线重跑 `scripts/recompute_e7_stats.py`（CPU only，读保全的原始 JSON）；②文档写入：`AUDIT_CLOSURE.md`、`EXPERIMENT_LOG.md`、`FINAL_REPORT.md`、`TASK_LOG.md`、`reviews/data_analyst_e7.md`、`reviews/plan_supervisor_init.md` 文字修订 |

Phase 0 新增/重生成产物（均为派生、一次性、非长跑日志）：

| 文件 | 大小 | mtime | 性质 |
|---|---:|---|---|
| `results/e7_stats_recompute_r2.log` | 382 B | 2026-11-27 02:34:24 | 离线重算 stdout：L128/L512 各三模式 ms/token |
| `results/end_to_end/e7_recomputed_stats.json` | 5,190 B | 2026-11-27 02:34:24 | 由原 JSON 重新派生；SHA256 `5CB32741826956AF42C5F6A1862A70058E985B96B8990504A2B300D7F6B0C0EF` |

脚本自述 `source="raw E7 JSON preserved; no GPU rerun"`，`baseline_commit` 仍记为 `362ed120…`。

## 2. 请求核对的三项

| 核对项 | 结论 | 取证 |
|---|---|---|
| 无残留进程 | **PASS** | python / pytest / benchmark / nvidia-smi 进程 0 命中；GPU 9 MiB、util 0%；无孤儿编排 shell |
| 无日志增长 | **PASS** | `e7_formal.log` 9,358 B / 03:45:32 未变；本轮唯一新日志 382 B 且一次性写入；其余既有日志 mtime 均停留在 11-26；无单调增长文件 |
| 数据保全 | **PASS** | 原始 `decode_check_L128_S16.json`（2,246 B / 03:43:59 / `C5C60D13…BDCB52`）与 `decode_check_L512_S16.json`（2,256 B / 03:45:30 / `2BE1CC7C…760A3D`）逐字节未变；两份 `*_corrected.json` 未变；派生 `e7_recomputed_stats.json` 指向原文件而非覆盖；冻结项 10/10 未变（§3） |

## 3. 冻结项 hash（Phase 0 起止一致）

| 文件 | SHA256 |
|---|---|
| `checkpoints/original/model.safetensors` | `295ECD6605855B3BED9A6BE6291064003B6A74BF97C8FCA1B64BDC1CB9BDF9D5` |
| `microbench/fused.json` | `8D2052C06B8CA1405817B9963F47E3C5F341A7D74DCFF71BA128E72CBD2C4F03` |
| `microbench/two_pass.json` | `AE3D87090E0107830D5B650DF27338CDCD1944DF4B7DC0A0CD2CC8C8FA0A9973` |
| `microbench/two_pass_rerun.json` | `E732E291C6D5A86EB4E7498A9BBD2C372923CCBF2DF008E6694CC7EE7D7B002A` |
| `microbench/two_pass_frozen_E3.json` | `AE3D87090E0107830D5B650DF27338CDCD1944DF4B7DC0A0CD2CC8C8FA0A9973` |
| `manifests/benchmark_manifest.json` | `E9448C4C1FAAC33FD4953D49CCB11E90F497A6CBF83CBE396DDBC1AD3A8C626C` |
| `manifests/model_manifest.json` | `A3A4246999AFBD2EB66CB0BEE10C3F55F460803DA0CF9CD19966CF4CDBD12A79` |
| `manifests/environment_manifest.json` | `DBB3931BFBF1DD50653DEE65B63C223C59BEAF1277233191A5279BE67122CE79` |
| `correctness/golden_manifest.json` | `8EC8C05D014DD136106DA2622813A4A162D1B4EDE7DC77D32FF9C378FB87AA13` |
| `scripts/check_model_decode.py` | `635CA06C7B210A87AEAB620CDFD0722CB1052DD122355CD28A14A830396341FF` |

## 4. 信息项（非告警）

1. `e7_recomputed_stats.json` 在本轮被重新生成（hash `45E191DB…` → `5CB32741…`），属**派生统计**更新，非新实验、非原始测量；原始 JSON 未动。
2. 重跑的脚本明确把分位数实现改名为 `custom_order_statistic`，并声明 `int(frac*n)-1` **不是**标准 nearest-rank，n=5 时 p90=p95=第 4 大样本，不可作可靠尾部时延与其他方法混比。此为对 `runtime_monitor_audit_response.md` §4 第 2 条「最近秩」表述的订正（旧报告不改，以本条为准）。
3. 工作树处于 Phase 0 预期状态：6 个已跟踪文件 modified、1 个未跟踪日志；无未授权的外部写入迹象。

## 5. 结论

**RM = N/A**；三项核对全部 PASS，冻结项未动，未发现需上报或中止的风险。历史 E3–E9 长跑 RM 报告结论仍有效，Phase 0 未改动其内容（本轮仅新建本报告）。
