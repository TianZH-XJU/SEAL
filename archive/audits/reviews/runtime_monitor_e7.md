# 运行监视报告 #E7 —— 正式模型 decode TPOT 与三方 logits（2 长度 × 3 模式）

- **角色**：运行监视智能体（RM），全程只读；本报告为唯一写入文件，未改源码/数据/日志/产物。
- **监视对象**：编排 PID **38740**（`sh_2143b2481001DbJZS1ZtXiAqWp`）；L=128 子进程 PID **30548**、L=512 子进程由编排顺序拉起；两者均已正常退出，无残留。
- **统一日志**：`triadic-gdn-inference/results/e7_formal.log`（9,358 B，混合 ASCII START/END + UTF-16LE Python JSON，按 UTF-8 + UTF-16LE 双对齐三路解码核对）。
- **产物**：`results/end_to_end/decode_check_L128_S16.json`、`decode_check_L512_S16.json`，均确认本轮新生成（见 §3 `created_utc` 落在对应 START–END 窗口内）。
- **协议**：L=128/512；steps=16；timing_repeat=5（每模式 5 样本）；3 模式 fused / two_pass / reference；batch=1；seed=20261126；显式 `TRITON_DEFAULT_FP_FUSION=0`。
- **告警阈值**：非零退出 / CUDA OOM / Traceback / 非有限 logits / `state_count≠24` / 对数相对误差 >5% / 单长度 >10 min / 显存逼近 4GB / 冻结产物 hash 变化。
- **结论状态**：**COMPLETE — RM 告警阈值 0 触发（PASS）**；但 DA 性能门槛存在 FAIL 信号，见 §5。

## 1. START/END 配对、退出码与墙钟

| 长度 | START (+08:00) | END (+08:00) | exit | 墙钟 | 阈值 | 判定 |
|---|---|---|---|---:|---:|---|
| L=128 | 03:42:30.3116179 | 03:44:01.1450716 | 0 | **90.833 s** | ≤600 s | PASS |
| L=512 | 03:44:01.1487946 | 03:45:32.6311304 | 0 | **91.482 s** | ≤600 s | PASS |

全轮 03:42:30.3116 → 03:45:32.6311 = **182.32 s（3 min 02 s）**。START/END 2/2 配对，均 `exit=0`。编排与 python 进程退出后 `nvidia-smi` 回到 9 MiB / 4096 MiB、util 0%，无残留。

## 2. 告警阈值逐项判定

| 检查项 | 阈值 | 实测 | 判定 |
|---|---|---|---|
| 非零退出 | 0 | 2/2 `exit=0`；三路解码扫描 `exit=[1-9]` 0 命中 | PASS |
| CUDA OOM / Traceback | 无 | `TRACEBACK` / `CUDA OUT OF MEMORY` / `OUTOFMEMORY` / `RUNTIMEERROR` / `ASSERTIONERROR` / `NATIVECOMMANDERROR` / `FAILED` 全部 0 命中；唯一 `ERROR` 命中为 JSON 键 `logits_error`（良性） | PASS |
| 非有限 logits | `finite=true` | 2/2 产物 × 3 模式全部 `true`；30 个样本 NaN/Inf/≤0 计数 0 | PASS |
| `state_count_per_mode` | =24 | 2/2 产物均为 24 | PASS |
| logits 相对误差 | <5% | L128 最大 1.2953%；L512 最大 1.7964%（三方全列见 §3） | PASS |
| 单长度墙钟 | ≤10 min | 最大 91.482 s | PASS |
| 显存逼近 4GB | <3600 MiB 警戒 | 运行期采样 1166 MiB；产物 `peak_memory_mb`=1029.786 / 1035.886 MB；结束后 9 MiB | PASS |
| 冻结产物 hash | 不变 | 10/10 与初始基线逐字节一致（§4） | PASS |

**告警触发数：0；无需中止。**

## 3. 逐长度核对

### L=128（`decode_check_L128_S16.json`，2,246 B）

| 模式 | p50 (us/tok) | p90* (us/tok) | p95* (us/tok) | 样本数 |
|---|---:|---:|---:|---:|
| reference | 3,137,787.842 | 3,202,502.588 | 3,214,498.730 | 5/5 有限 |
| two_pass | 2,539,355.225 | 2,561,177.051 | 2,567,080.225 | 5/5 有限 |
| fused | 2,459,060.303 | 2,598,850.586 | 2,605,733.887 | 5/5 有限 |

\* p90/p95 为 RM 由 5 样本按线性插值（rank=q·(N−1)）现场派生；脚本仅落 `p50`，经复核 `p50` 与样本中位数完全一致。

- 三方误差（max / mean / relative_max）：fused vs reference = 0.156250 / 0.015585 / **1.2953%**；fused vs two_pass = 0.078125 / 0.011545 / **0.6443%**；two_pass vs reference = 0.140625 / 0.014037 / **1.1658%**。
- `finite` 三模式 true；`state_count_per_mode=24`；`seed=20261126`；`fp_fusion="0"`；`dtype="bfloat16"`；`steps=16`；`length=128`。
- `kernel_config`：fused bv16/w8、two_pass bv8/w4、reference `fla.naive_recurrent_triadic_gdn`、prefill `fla.chunk_triadic_gdn (SM86 fallback for author CuTE)` —— 与授权协议一致。
- `checkpoint_sha256=295ecd66…f9d5d5` 与基线一致；`peak_memory_mb=1029.786`；`created_utc=2026-11-25T19:43:55.992166Z`（=03:43:55.99 +08:00，在窗口内）。
- TPOT（p50 **延迟比**）：fused/two_pass = **0.9684×**（fused 延迟低 3.16% ⇒ speedup two_pass/fused = **1.0326×**）；two_pass/reference 延迟比 = 0.8093×；fused/reference 延迟比 = 0.7837×。

### L=512（`decode_check_L512_S16.json`，2,256 B）

| 模式 | p50 (us/tok) | p90* (us/tok) | p95* (us/tok) | 样本数 |
|---|---:|---:|---:|---:|
| reference | 3,104,406.494 | 3,127,608.984 | 3,131,809.619 | 5/5 有限 |
| two_pass | 2,533,367.920 | 2,658,881.982 | 2,674,074.902 | 5/5 有限 |
| fused | 2,468,247.559 | 2,492,432.422 | 2,496,655.420 | 5/5 有限 |

- 三方误差：fused vs reference = 0.125488 / 0.016802 / **1.2023%**；fused vs two_pass = 0.148438 / 0.019398 / **1.4222%**；two_pass vs reference = 0.187500 / 0.020007 / **1.7964%**。
- `finite` 三模式 true；`state_count_per_mode=24`；`seed=20261126`；`fp_fusion="0"`；`dtype="bfloat16"`；`steps=16`；`length=512`；`kernel_config` 同上，一致。
- `checkpoint_sha256` 一致；`peak_memory_mb=1035.886`；`created_utc=2026-11-25T19:45:27.875026Z`（=03:45:27.88 +08:00，在窗口内）。
- TPOT（p50 **延迟比**）：fused/two_pass = **0.9743×**（fused 延迟低 2.57% ⇒ speedup two_pass/fused = **1.0264×**）；two_pass/reference 延迟比 = 0.8161×；fused/reference 延迟比 = 0.7951×。

## 4. 冻结文件 hash 复核（起始 vs 完成，10/10 未变）

| 文件 | SHA256（起始=完成） | 结果 |
|---|---|---|
| `checkpoints/original/model.safetensors` | `295ECD6605855B3BED9A6BE6291064003B6A74BF97C8FCA1B64BDC1CB9BDF9D5` | 未变 |
| `microbench/fused.json` | `8D2052C06B8CA1405817B9963F47E3C5F341A7D74DCFF71BA128E72CBD2C4F03` | 未变 |
| `microbench/two_pass.json` | `AE3D87090E0107830D5B650DF27338CDCD1944DF4B7DC0A0CD2CC8C8FA0A9973` | 未变 |
| `microbench/two_pass_rerun.json` | `E732E291C6D5A86EB4E7498A9BBD2C372923CCBF2DF008E6694CC7EE7D7B002A` | 未变 |
| `microbench/two_pass_frozen_E3.json` | `AE3D87090E0107830D5B650DF27338CDCD1944DF4B7DC0A0CD2CC8C8FA0A9973` | 未变 |
| `manifests/benchmark_manifest.json` | `E9448C4C1FAAC33FD4953D49CCB11E90F497A6CBF83CBE396DDBC1AD3A8C626C` | 未变 |
| `manifests/model_manifest.json` | `5CA881B2F0A0896B88F62D6F6E5766CFA0F62AFD489FCA3CD10F07A66E1ECE29` | 未变 |
| `manifests/environment_manifest.json` | `DBB3931BFBF1DD50653DEE65B63C223C59BEAF1277233191A5279BE67122CE79` | 未变 |
| `correctness/golden_manifest.json` | `8EC8C05D014DD136106DA2622813A4A162D1B4EDE7DC77D32FF9C378FB87AA13` | 未变 |
| `scripts/check_model_decode.py` | `D913E727FF61192F4D0D66A05E17E664931D8D484BAA5593B8805F3F7C5CA2B6` | 未变（无运行期改码） |

`git HEAD=94302a85e2615886ea13f5e4c57e9f480fdd65a9`，`git status --porcelain` 计数 6，与起始快照一致。

本轮新产物 SHA256（供 DA/台账登记）：

| 产物 | SHA256 |
|---|---|
| `decode_check_L128_S16.json` | `C5C60D134D2C22641689C412BE38827395A2D99FE120B655C3A6156941BDCB52` |
| `decode_check_L512_S16.json` | `2BE1CC7C63EB2774C8FDECC6EBF1E9B61D5477EEB286380AC62656B209760A3D` |

## 5. 异常 / 信息项

- **RM 告警触发项：无。** 无需 kill，进程已自行正常退出。
- **DA 门槛 FAIL 信号（非 RM 告警阈值，须交 DA 裁决）**：EA/EXPERIMENT_LOG §E7 要求 `fused vs two_pass TPOT speedup ≥1.2×`；实测 p50 延迟比 L128 **0.9684×**、L512 **0.9743×**，即 fused 延迟比 two-pass 低 3.16% / 2.57%，对应 speedup（two_pass/fused）= **1.0326× / 1.0264×**（fused 略快，**无性能倒退**），但远低于 1.2× 门槛。故 FAIL 理由是**加速幅度不足**，而非性能退步。注意该计时为脚本 `time_mode()` 的 standalone 逐 token 步进（~2.5 ms/token，含 Python 循环与 launch 开销），非 serving TPOT；operator 级 fused 收益不能直接外推。
- **信息项（非阈值）**：现脚本 JSON 仅落 `p50`，未写 `p90/p95`；亦未写 `timing_repeat`、`git_head/git_dirty`、脚本 hash、PID/退出码等 EA 要求记录项（退出码仅在日志 END 行）。p90/p95 已由 RM 派生并标注来源，其余字段建议 DA/主会话在台账补齐。
- **信息项**：日志为混合编码（ASCII START/END + UTF-16LE JSON），已按三种解码逐段核对，未因编码漏检。

## 6. 结论

**RM 阈值判定：PASS** —— 2/2 长度齐全、exit=0、无 OOM/Traceback、logits 有限、state_count=24、三方相对误差最大 1.7964%（<5%）、单长度最长 91.5 s（<10 min）、显存峰值约 1.04 GB（远低于 4GB）、冻结 hash 10/10 未变、seed/kernel_config/fp_fusion 全部合规。

**研究/DA 结论不在 RM 权限内；但需明确提示：性能门槛 `fused/two_pass speedup ≥1.2×` 未达（实测 speedup 1.033× / 1.026×，fused 略快但幅度不足，非性能倒退），该实验不可作为 fused 端到端显著加速的证据。**

## Corrective note (post-commit)
TPOT 单位根因更正：len(tokens) 取 batch 维 1，记录值是 16-token 整段总微秒；按 token 数离线重算得约 153.7/158.7/196.1 ms/token（L128），比值 1.03265× 不变。RM 阈值结论与原始样本保留不变。
