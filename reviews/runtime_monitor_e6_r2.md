# 运行监视报告 #E6-R2 —— 消融扫描重跑（显式 `TRITON_DEFAULT_FP_FUSION=0`）

- **角色**：运行监视智能体（RM），全程只读；本报告为唯一写入文件，未改源码/数据/日志。
- **背景**：首轮扫描因命令漏设 `TRITON_DEFAULT_FP_FUSION=0`，6 份结果 `runtime_fp_fusion='UNSET'` 已作废；本报告监视显式 `=0` 的重跑。
- **编排**：PID 21388 / `sh_2141c0aec001evJP4G1Kr33h6K`；监视时进程已正常退出（无残留运行）。
- **统一日志**：`triadic-gdn-inference/results/ablation_sweep_r2.log`（96,270 B，末次写入 2026-11-26 03:08:47 +08:00）。
- **产物目录**：`triadic-gdn-inference/results/microbench/`；结果文件 `fused_bv*_w*.json`。
- **监视阈值**：单配置墙钟 >120s；总 >10min；非零退出；CUDA OOM / Traceback；`runtime_fp_fusion≠'0'`；`finite=false`；样本非有限；label 不符；冻结文件 hash 变化。任一触发须立即记录并报告。

---

## 1. 完成性：6/6 齐全

| 配置 | START (+08:00) | END exit | 墙钟 (s) | 结果文件 | created_utc | p50 (us) | fp_fusion | finite | 样本 | label |
|---|---|---|---|---|---|---:|---|---|---|---|
| bv=4  w=4 | 03:08:32.144 | 0 | 2.604 | `fused_bv4_w4.json` | 19:08:34Z | **68.608** | `0` | true | 300/300 有限 | OK |
| bv=4  w=8 | 03:08:34.749 | 0 | 2.572 | `fused_bv4_w8.json` | 19:08:36Z | **75.776** | `0` | true | 300/300 有限 | OK |
| bv=8  w=4 | 03:08:37.323 | 0 | 2.669 | `fused_bv8_w4.json` | 19:08:39Z | **58.528** | `0` | true | 300/300 有限 | OK |
| bv=8  w=8 | 03:08:39.995 | 0 | 2.672 | `fused_bv8_w8.json` | 19:08:42Z | **57.344** | `0` | true | 300/300 有限 | OK |
| bv=16 w=4 | 03:08:42.672 | 0 | 2.643 | `fused_bv16_w4.json` | 19:08:44Z | **57.344** | `0` | true | 300/300 有限 | OK |
| bv=16 w=8 | 03:08:45.316 | 0 | 2.556 | `fused_bv16_w8.json` | 19:08:47Z | **56.320** | `0` | true | 300/300 有限 | OK |

- START/END 配对：6/6，全部 `exit=0`；配置集合恰为 `{4,8,16} × {4,8}`。
- 日志内嵌 JSON：6 段，label 依次为 `fused_bv4_w4 / fused_bv4_w8 / fused_bv8_w4 / fused_bv8_w8 / fused_bv16_w4 / fused_bv16_w8`，与文件名及 JSON 内 `block_v`/`num_warps` 一致。
- 每份 JSON 的 `created_utc` 均落在本轮 START–END 区间内，确认是本次重跑新产物，非首轮残留。

## 2. EA/PS 阈值判定

| 检查项 | 阈值 | 实测 | 判定 |
|---|---|---|---|
| 单配置墙钟 | ≤120s | 最大 **2.672s**（bv=8,w=8） | PASS |
| 总墙钟（首 START→末 END） | ≤10min | **15.728s**（03:08:32.144→03:08:47.872） | PASS |
| 非零退出 | 0 | 6/6 `exit=0`；日志 `exit=[1-9]` 计数 0 | PASS |
| CUDA OOM / Traceback | 无 | ASCII 段与 UTF-16 段扫描均为 0 命中；无 `NativeCommandError` | PASS |
| `runtime_fp_fusion` | 必须 `'0'` | 6/6 文件为 `"0"`；日志内 `"0"` 计数 6、`"UNSET"` 计数 0；START 行均显式带 `fp_fusion=0` | PASS |
| `finite` | true | 6/6 `true`；日志 `finite:false` 计数 0 | PASS |
| 样本非有限 | 全部有限正值 | 每配置 300 样本，NaN/Inf/≤0 计数 0；`samples_sorted_ascending=true` | PASS |
| label 不符 | 无 | 6/6 与文件名、block_v/num_warps 一致 | PASS |
| 冻结文件 hash | 不变 | 4/4 前缀一致（见 §3） | PASS |

注：日志为 ASCII（START/END 标记）与 UTF-16LE（Python 输出）混合编码，已按字节级双解码扫描，避免编码导致的漏检；6 段 JSON 的 fp 值经 UTF-16LE 字节模式逐段核过。

## 3. 冻结文件 hash（SHA256，全程未变）

| 文件 | 实测 SHA256 | 预期前缀 | 结果 |
|---|---|---|---|
| `microbench/fused.json` | `8D2052C06B8CA1405817B9963F47E3C5F341A7D74DCFF71BA128E72CBD2C4F03` | `8D2052C0…` | 未变 |
| `microbench/two_pass.json` | `AE3D87090E0107830D5B650DF27338CDCD1944DF4B7DC0A0CD2CC8C8FA0A9973` | `AE3D8709…` | 未变 |
| `microbench/two_pass_rerun.json` | `E732E291C6D5A86EB4E7498A9BBD2C372923CCBF2DF008E6694CC7EE7D7B002A` | `E732E291…` | 未变 |
| `manifests/benchmark_manifest.json` | `E9448C4C1FAAC33FD4953D49CCB11E90F497A6CBF83CBE396DDBC1AD3A8C626C` | `E9448C4C…` | 未变 |

## 4. 异常记录

- **触发项**：本轮（R2）**无**。首轮的 `runtime_fp_fusion='UNSET'`  deviation 已由本次显式 `=0` 重跑修正：6/6 结果与 6/6 日志 JSON 均为 `"0"`，`UNSET` 计数 0。
- **信息项（非阈值）**：在工作区及临时目录未检索到 `*_invalid_fpfusion.json` 归档文件；首轮作废文件的归档由主会话处理，不影响本轮判定。
- **信息项（非阈值）**：6/6 结果记录 `HEAD=94302a85e2615886ea13f5e4c57e9f480fdd65a9`、`git_dirty=true`、同一 `benchmark_manifest.json`，与冻结基线 fingerprint 一致。
- **处置**：无需 kill；编排进程已自行正常退出。

## 5. 结论

**PASS** —— 6/6 配置齐全，全部 exit=0、`runtime_fp_fusion='0'`、`finite=true`、样本有限、label 一致；无 OOM/Traceback、无超时、冻结 hash 未变；首轮 FP-fusion 失效问题已修复。
