# 运行监视报告 —— 审计应答轮次（RM: N/A）

- **角色**：运行监视智能体（RM），只读；本报告为唯一新建文件，未改源码/数据/日志/其他报告。
- **基线**：`362ed120fee5f746332e67e222b96bde81c332fc`（`Archive verified HEAD and remote sync snapshot`），与提供的 `362ed120…` 一致；工作树含 3 个未跟踪的离线派生文件、4 个已跟踪文件的文字修订。
- **判定**：**N/A** —— 本轮不存在需要监视的长时运行实体，告警阈值流程不适用；不是漏监。

## 1. N/A 原因

| 事实 | 取证 |
|---|---|
| 无长时间 GPU 实验 | `results/e7_formal.log` 仍 9,358 B / mtime **03:45:32**（E7 原轮结束时刻），本轮零增长；GPU 9 MiB / 4096 MiB、util 0% |
| 无后台 benchmark | 无 benchmark 进程、无新增 benchmark 日志；microbench 冻结结果 hash 未变 |
| 无模型/质量全量运行 | `quality_full_run.log` / `quality/quality_full.json` 仍为 04:xx 前一轮产物（已有 `runtime_monitor_quality.md`），本轮未重跑 |
| 本轮实际工作 | ①离线 `scripts/recompute_e7_stats.py`（5:57:11 新建，读保全的原始 JSON、纯 CPU 统计，写 `e7_recomputed_stats.json`）；②pytest 37 passed 证据（`final_pytest.log` 7.02s、`final_pytest_r2.log` 8.02s，均为既有短测、本轮无新增长跑日志）；③子智能体审计/台账文字修订 |

05:40 后 `results/` 新增仅 3 个离线文件：`e7_stats_recompute.log`（382 B，05:57:21）、`end_to_end/e7_recomputed_stats.json`（5,036 B，05:57:21）、`scripts/recompute_e7_stats.py`（2,561 B，05:57:11）。脚本自述 `source="raw E7 JSON preserved; no GPU rerun"`，`baseline_commit` 与基线一致。

## 2. 请求核对的四项

| 核对项 | 结论 | 取证 |
|---|---|---|
| 无残留进程 | **PASS** | `Win32_Process` 检索 `python / pytest / benchmark / nvidia-smi`：0 命中；GPU 9 MiB、util 0% |
| 无日志增长 | **PASS** | `e7_formal.log` 9,358 B / 03:45:32 未变；本轮唯一新日志 382 B 且一次性写入；无心跳/单调增长文件 |
| 原始 JSON 未被覆盖 | **PASS** | `decode_check_L128_S16.json` 2,246 B / 03:43:59 / `C5C60D13…BDCB52`；`decode_check_L512_S16.json` 2,256 B / 03:45:30 / `2BE1CC7C…760A3D`，与 E7 及 corrective 报告登记值逐字节一致；重算写入独立 `e7_recomputed_stats.json` |
| 冻结项未动 | **PASS** | 10 项冻结文件 hash 与 corrective 轮基线逐项一致（§3）；`*_corrected.json` 亦未变 |

## 3. 冻结项 hash（本轮起止一致）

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

## 4. 信息项（非告警，交 DA 判读）

1. `e7_recomputed_stats.json` 与既有 `*_corrected.json` 均为**原始样本的派生统计**，非新测量；其 speedup 1.032653 / 1.026383 只反映单位换算后的同一批数据。
2. 分位数约定不同：RM 早前报告的 p90/p95 用线性插值（rank=q·(N−1)）；本轮脚本用最近秩 `int(q·N)−1`，在 N=5 时 p90 与 p95 同为第 4 大样本（例：L128 fused 161,137.543 us/tok）。结论差异来自约定与样本量，引用时须注明方法，不得混用。
3. L128 派生 p90 speedup = 0.9865（最近秩下 fused 尾部略高于 two_pass），属小样本尾部统计，不改变 p50 的 1.2× 门槛判定；建议 DA 结合方法与样本量说明，勿外推。
4. `scripts/check_model_decode.py` 与 `model_manifest.json` 相对 E7 运行时哈希不同，系 corrective（a134217）与 dataset（221bdc2）轮的有意变更，非本轮改动，详见 `runtime_monitor_corrective.md` §3。

## 5. 结论

**RM = N/A**；四项核对全部 PASS，冻结项未动，未发现需上报或中止的风险。历史 E3–E9 长跑 RM 报告（`runtime_monitor_e6_r2.md`、`runtime_monitor_e7.md`、`runtime_monitor_quality.md`、`runtime_monitor_dataset*.md`、`runtime_monitor_model_download.md` 等）结论仍有效，本轮未改动其内容（本轮仅新建本报告）。
