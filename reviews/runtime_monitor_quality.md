# Runtime Monitor — 全量三模式质量保持性评测 (quality_full)

- 角色：RM（只读监视；本报告为唯一写入）
- 监视对象：编排 PID 39880（`sh_2146043c4001O4iWHIQaBjElxv`），python 子进程 PID 35580
- 日志：`D:\experiment-tzh\triadic-gdn-inference\results\quality_full_run.log`（6933 B；混合编码：START/END 为 UTF-8，python stdout 为 UTF-16LE）
- 产物：`D:\experiment-tzh\triadic-gdn-inference\results\quality\quality_full.json`（3384 B，mtime 2026-11-26 04:27:31.995 +08:00）
- 报告时间：2026-11-26 04:29 +08:00
- 运行区间：`START 04:23:03.2447871` → `END exit=0 04:27:34.3579389`，总墙钟 **4 分 31.1 秒**
- 最终结论：**通过（PASS）**——无告警触发，产物完整，资源已回落

---

## 1. 启动配置核对（只读，来自编排命令行与产物）

| 项 | 期望 | 实测 | 状态 |
|---|---|---|---|
| 编排命令 | `TRITON_DEFAULT_FP_FUSION='0'` + `run_quality_eval.py` | 完全一致 | PASS |
| `--wikitext-samples` | 4 | 4 | PASS |
| `--lambada-samples` | 20 | 20 | PASS |
| `--ruler-samples-per-length` | 2 | 2 | PASS |
| `--max-ctx` | 65536 | 脚本默认 65536，未覆盖；config `block_size=65536` | PASS |
| 模式 | fused / two_pass / reference | 产物 `modes` 三键齐全 | PASS |
| `fp_fusion` | 0 | 环境显式 0、脚本入口强校验、产物 `"fp_fusion": "0"` | PASS |
| seed | 20261126 | 产物 `"seed": 20261126` | PASS |
| checkpoint sha256 | manifest 值 | `295ecd66…bdf9d5`，与 model_manifest 一致 | PASS |
| tokenizer revision | `d02ad6cb…` | 产物与 dataset_manifest 一致 | PASS |
| manifest 哈希 | 全部匹配 | RM 独立复核 11/11（checkpoint + 4 tokenizer + wikitext2 + lambada + 4 RULER） | PASS |

> GPU：RTX 3050 Ti Laptop，4 GB；启动基线 1426 MiB → 结束后 9 MiB。64K 上下文为最高 OOM 风险点，本次未触发。

---

## 2. 告警阈值监视：全部未触发

| 告警阈值 | 状态 | 证据 |
|---|---|---|
| 非零退出 | 未触发 | 日志末行 `END exit=0 2026-11-26T04:27:34.3579389+08:00` |
| CUDA OOM（64K 最高风险） | 未触发 | 日志 `CUDA out of memory`/`OutOfMemoryError`/`OOM` 均 0 命中；RULER 4 组样本全部产出 |
| Traceback | 未触发 | 日志 `Traceback`/`Error` 均 0 命中 |
| NLL / PPL 非有限或 NaN | 未触发 | 日志 `nan`/`inf` 0 命中；Python `math.isfinite` 复核所有指标字段 NONFINITE=[] |
| 样本数为 0 | 未触发 | 三模式各 wt=4 / lambada=20 / RULER 每组 n=2 |
| manifest 哈希不符 | 未触发 | 预核验 11/11 匹配；`manifest_files_verified=4`（脚本内校验 tokenizer） |
| `fp_fusion` ≠ 0 | 未触发 | `"fp_fusion": "0"` |
| 单模式墙钟 > 20 min | 未触发（间接） | 脚本除最终 JSON 外无 stdout 进度，无法逐模式计时；但总墙钟仅 4m31s，构成单模式上界，故不可能触发 |
| 总墙钟 > 60 min | 未触发 | 4m31s ≪ 60min；超时守护（05:29）已删除 |

> 完成通知由后台等待器在编排退出瞬间推送；无轮询刷屏。

---

## 3. 完成后核对（6 项）

| # | 检查项 | 结果 | 说明 |
|---|---|---|---|
| 1 | JSON 三模式齐全 | PASS | `modes` = `fused, two_pass, reference`（3/3） |
| 2 | 每任务样本数 | PASS | 三模式一致：wikitext=4、lambada=20、RULER 每组 n=2（4 组共 8 样本） |
| 3 | scored_tokens / NLL-PPL 有限 | PASS | oracle 4 条 `scored_tokens` 全为 28；所有 NLL/PPL/exact/relative 字段 `math.isfinite` 全通过 |
| 4 | exact 与 relative_to_oracle 合理 | PASS | `relative_to_oracle`：fused 0.99309 / two_pass 0.99310 / reference 0.99292（窄带一致）；`lambada_exact_match`、`ruler_exact_match` 均为 0.0，落在 [0,1] 且三模式一致（属模型任务表现，非监视失败） |
| 5 | RULER 4 长度分组 | PASS | 三模式均含 `4096/16384/32768/65536`，每组 n=2、`exact=0.0` |
| 6 | 无残留进程 / 显存回落 | PASS | 编排 PID 39880 不存在；`run_quality_eval.py` python 残留 0；GPU 9 MiB（基线 1426 MiB） |

### 指标快照

| 模式 | wikitext NLL/tok | PPL | relative_to_oracle | lambada exact | ruler exact | RULER 分组 n |
|---|---|---|---|---|---|---|
| fused | 10.78621 | 48349.54 | 0.99309 | 0.0 | 0.0 | 2/2/2/2 |
| two_pass | 10.78628 | 48352.69 | 0.99310 | 0.0 | 0.0 | 2/2/2/2 |
| reference | 10.78437 | 48260.49 | 0.99292 | 0.0 | 0.0 | 2/2/2/2 |

oracle（原始模型前向）4 样本 NLL/tok 10.585–11.149、PPL 39527–69519、scored_tokens=28。

> 结论边界：三模式与 oracle 的 NLL 比值紧密聚集于 0.9929–0.9931，说明 fused 与 two_pass 相对 reference/原始前向路径**质量保持**；LAMBADA/RULER exact=0 是三模式共同的模型能力表现，不构成模式间质量退化。本结论仅覆盖质量保持性，不反转系统级 NO-GO。

---

## 4. 最终 6 行 PASS/FAIL

```
PASS  #1 JSON 三模式齐全（fused/two_pass/reference）
PASS  #2 每任务样本数（wikitext=4 / lambada=20 / RULER 每组=2，三模式一致）
PASS  #3 scored_tokens=28、NLL/PPL 全部有限非 NaN
PASS  #4 exact 在 [0,1]、relative_to_oracle 0.9929–0.9931 窄带一致
PASS  #5 RULER 4 长度分组齐全（4096/16384/32768/65536，每组 n=2）
PASS  #6 无残留进程、显存回落（9 MiB）
```
