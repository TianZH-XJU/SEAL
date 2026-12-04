# 运行监视报告 —— corrective commit 轮次（RM: N/A）

- **角色**：运行监视智能体（RM），只读；本报告为唯一新建文件，未改源码/数据/日志/其他报告。
- **轮次**：corrective commit `a134217baa5c2794d09d7b20e96a0980f2de4a53`（2026-11-26 05:47:46 +08:00），标题 `Corrective audit fixes: E7 TPOT units, GEMV/GEMM classification, ledger and evidence tiers`。
- **判定**：**N/A（本轮无长跑对象，不触发运行监视告警流程）**。理由见 §1；这不是漏监，而是本轮不存在需监视的运行实体。

## 1. N/A 理由：本轮没有可监视的长时运行

| 事实 | 取证 |
|---|---|
| 未启动长时间 GPU 实验 | `results/e7_formal.log` 仍为 9,358 B、mtime **03:45:32**（E7 原轮结束时刻），全程无新增字节；05:40 之后 `results/` 下仅新增/改动 4 个文件，均为离线产物（见下表） |
| 无后台 benchmark | 未发现 benchmark 类进程；无新增 `benchmark_*.log`；microbench 冻结结果 hash 未变 |
| 无模型/质量全量运行 | `quality_full_run.log` / `quality/quality_full.json` mtime 属 **04:xx 前一轮**（已有独立 `runtime_monitor_quality.md`），本轮未重跑 |
| 本轮实际工作 | ①离线重算 `scripts/correct_e7_tpot.py`（读原 JSON → 写 `*_corrected.json`，不重新测量）；②helper smoke `per_token_us`：输出 `1000.0 16000.0`，日志 `e7_helper_smoke.log`（474 B，05:47:27）；③pytest 证据 `final_pytest.log`：37 passed in **7.02s**（另有 `final_pytest_r2.log` 37 passed in 8.02s，均非长跑）；④台账/报告文字与证据分级修订 |

05:40 之后 `results/` 内改动清单（全部短生命周期、非长跑日志）：

| 文件 | 大小 | mtime | 性质 |
|---|---:|---|---|
| `results/e7_tpot_correction.log` | 332 B | 05:43:17 | 离线重算 stdout：L128 speedup 1.03265、L512 1.02638 |
| `results/e7_helper_smoke.log` | 474 B | 05:47:27 | 纯算术 helper smoke（无 GPU） |
| `results/end_to_end/decode_check_L128_S16_corrected.json` | 2,446 B | 05:49:59 | 派生 JSON（由原 JSON 重算单位） |
| `results/end_to_end/decode_check_L512_S16_corrected.json` | 2,456 B | 05:49:59 | 派生 JSON（由原 JSON 重算单位） |

## 2. 请求核对的四项

| 核对项 | 结论 | 取证 |
|---|---|---|
| 无残留进程 | **PASS** | `Get-CimInstance Win32_Process` 检索 `python / pytest / benchmark / nvidia-smi`：0 命中；GPU **9 MiB / 4096 MiB、util 0%**、无占用 |
| 无长时间日志增长 | **PASS** | `e7_formal.log` 9,358 B、mtime 保持 03:45:32；本轮新增日志最大 474 B；无心跳式/单调增长文件 |
| 原 JSON 未被覆盖 | **PASS** | `decode_check_L128_S16.json` 仍 2,246 B / 03:43:59 / SHA256 `C5C60D13…BDCB52`；`decode_check_L512_S16.json` 仍 2,256 B / 03:45:30 / SHA256 `2BE1CC7C…760A3D`，与 E7 报告登记值逐字节一致；重算写入的是独立 `*_corrected.json` |
| 原始实验数据保全 | **PASS** | 两份 `*_corrected.json` 的 `total_loop_us_samples` 与对应原 JSON `us_per_token.samples` 逐样本一致（L128/L512 均 True），`corrected_from` 明确指向原文件；checkpoint、microbench 冻结结果、benchmark/golden manifest 未变 |

## 3. 风险 / 偏差（均为信息项，非告警；无需中止）

1. **派生产物不得冒充原始测量**：`*_corrected.json` 只是把同一批 16-token 样本由总循环微秒换算为 per-token 微秒（根因 `len(tokens)` 取到 batch 维 1），speedup 1.03265 / 1.02638 是对既有样本的**单位更正**，不是新实验、不是独立复测。DA/台账引用时须标注派生来源。
2. **源码在本轮被有意修改**：`scripts/check_model_decode.py` 由 E7 运行时的 `D913E727…CA2B6` 变为 `635CA06C…6341FF`（新增 `per_token_us()` 并改用 `tokens.shape[1]`）。这是 corrective commit 的修复内容，非运行期改码；但 E7 报告 §4 的「10/10 未变」仅描述 E7 当时快照，**当前树不再满足该脚本哈希**，后续长跑须重建基线。
3. **`model_manifest.json` 哈希变化不属于本轮**：E7 基线 `5CA881B2…ECE29` → 当前 `A3A42469…D12A79`，其最近变更提交为 `221bdc2`（dataset/tokenizer 轮，早于本轮）；本轮未触碰。同样应作为新基线对待。
4. **`runtime_monitor_e7.md` 被本轮改动 3 行**：经主会话指令更正 TPOT 比值方向（延迟比 0.968×/0.974× ⇒ speedup 1.033×/1.026×，「fused 略快但未达 1.2×」），已随 commit `a134217` 入库；原始样本、阈值 PASS 判定与 DA FAIL 理由未变。
5. 工作树仍有 6 个已跟踪文件处于 modified（台账/报告/派生 JSON），属 corrective round 预期状态；无未授权外部写入迹象。

## 4. 历史长跑 RM 报告有效性

E3–E9 各长跑的 RM 报告（含 `runtime_monitor_e6_r2.md`、`runtime_monitor_e7.md`、`runtime_monitor_quality.md`、`runtime_monitor_dataset*.md` 等）结论**仍然有效**：本轮未重跑任何长实验、未覆盖任何原始日志/结果，亦未撤销其告警判定。唯一文字改动是 §3 第 4 条所述的比值方向更正，属于表述订正而非证据重测。

## 5. 结论

**N/A（本轮无长跑可监视）**；四项请求核对全部 PASS，未发现需要上报或中止的风险。上述 §3 为证据分级/基线更新提示，交主会话与 DA 处置。
