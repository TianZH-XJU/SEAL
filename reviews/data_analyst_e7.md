# 数据分析报告 — E7 真实模型 decode TPOT 与三方 logits（全量，正文已按 corrective audit 重算）

> 角色 C（Data Analyst）。本文件为 **2026-11-26 corrective audit 后的权威版本**，取代此前含错误单位/错误 recurrent 占比的正文。原始实验 JSON 与 profiler 输出未被修改；所有数字可由 `results/end_to_end/e7_recomputed_stats.json` 独立复算。
> 审计基线：`362ed120fee5f746332e67e222b96bde81c332fc`（main，local/remote 已核验 0/0、clean）。
> 原始对象：`decode_check_L128_S16.json`、`decode_check_L512_S16.json`、`results/e7_formal.log`、`model_decode_profile.txt/.json`。

## 0. 最终结论

**DA 结论：系统门槛 FAIL；数据完整性与数值正确性 PASS；瓶颈归因 UNCONFIRMED（不是 PASS）。**

- fused vs two-pass 模型 TPOT speedup：L128 **1.03265×**、L512 **1.02638×**，均远低于 1.2×，NO-GO 不变。
- p90 方向不一致（L128 fused 反而慢 0.9865×，L512 fused 快 1.0539×），5 样本统计强度弱，1.03× p50 优势不稳健。
- 算子级 1.809× 与模型级 ~1.03× 必须并列；不得宣称系统加速或 NLP 贡献。
- **撤销**旧版“recurrent 占 decode 2.3%/4.0%”和“瓶颈在其余层/MLP”的残差推断；见第 3 节。

## 1. 单位根因与数据保全（PASS）

- 根因：`check_model_decode.py` 原用 `len(tokens)` 作分母，实际是 batch 维 `1`；计时循环执行 `tokens.shape[1]=16` 步。`elapsed_time(ms)*1000` 是正确 μs 换算，不是 ns 或 1000× 换算问题。
- 原始 JSON 的 `us_per_token.samples` 是 **16-token 整段总微秒**，不是 μs/token；原始文件未覆盖，哈希由 RM 记录。
- 离线修正：sidecar `decode_check_L128_S16_corrected.json`、`decode_check_L512_S16_corrected.json`；公式 `per_token_us = elapsed_ms*1000 / tokens.shape[1]`，`ms/token = us/1000`；含 source_file、baseline commit、steps=16、batch=1、单位说明。
- 全量统计重算：`results/end_to_end/e7_recomputed_stats.json`，由 `scripts/recompute_e7_stats.py` 从原始 samples 生成，无 GPU 运行。

## 2. p50/p90/p95/mean/sd 与比值（按 per-token 重算）

口径：p90/p95 = `sorted[int(q*n)-1]`，n=5；单位 **μs/token**，括号为 ms/token p50。

| 长度 | 模式 | p50 | p90 | p95 | min | max | mean ± sd |
|---|---|---:|---:|---:|---:|---:|---:|
| L128 | reference | 196111.74 (196.11) | 197907.14 | 197907.14 | 188891.77 | 201655.93 | 195404.86 ± 4922.98 |
| L128 | two_pass | 158709.70 (158.71) | 158966.72 | 158966.72 | 156211.08 | 160811.46 | 158665.95 ± 1637.32 |
| L128 | fused | 153691.27 (153.69) | 161137.54 | 161137.54 | 148443.27 | 163288.57 | 155009.12 ± 6955.56 |
| L512 | reference | 194025.41 (194.03) | 194687.94 | 194687.94 | 190438.02 | 196000.64 | 193271.84 ± 2361.83 |
| L512 | two_pass | 158335.50 (158.34) | 163331.45 | 163331.45 | 151803.65 | 168079.24 | 159252.61 ± 6547.53 |
| L512 | fused | 154265.47 (154.27) | 154985.21 | 154985.21 | 146386.89 | 156304.90 | 152993.31 ± 3879.38 |

- p50 speedup（two_pass/fused）：L128 **1.032653×**、L512 **1.026383×**。
- p90 speedup：L128 **0.986528×**（fused 更慢）、L512 **1.053852×**。方向不一致，统计上不稳健。
- 净增量比值 `(模型speedup−1)/(算子speedup−1)`：L128 **4.04%**、L512 **3.26%**。这是**描述性派生量，不是实测的因果收益传递效率**；不得据此断言“算子收益有多少被传递”，也不写进论文核心贡献。
- 三方 logits 相对误差：L128 fused/ref=1.295%、fused/2p=0.644%、2p/ref=1.166%；L512=1.202%/1.422%/1.796%，均 <5% 且 finite → **模型接入数值正确性 PASS**，系统门槛失败不是正确性 bug。

## 3. recurrent 占比：旧结论撤销，新估计未确认

**撤销**：旧版 `56.32/2459.06=2.29%`、`101.888/2539.36=4.01%` 使用错误分母（16-token loop 总微秒），且把单层算子时间直接当作 24 层模型总时间，双重错误，**不得再引用**。

**仅作待确认估算**（不是逐层实测）：模型有 24 层，若按单层 microbenchmark p50 粗估 `24×T_layer`：

| 模式 | 单层算子 p50 | 24 层估算 | 模型 TPOT p50 | 估算占比 |
|---|---:|---:|---:|---:|
| fused | 56.320 μs | 1.352 ms | 153.691 ms | ~0.88% |
| two_pass | 101.888 μs | 2.445 ms | 158.710 ms | ~1.54% |

这与 profiler 中 fused recurrent CUDA kernel 5.337 ms / 192 calls（8 token × 24 层）→ ≈0.667 ms/token 存在明显差异。项目目前有**三套未交叉校准的口径**：单层 kernel microbenchmark、模型 decode 的 CUDA profiler、模型级 CUDA Event TPOT。因此 recurrent 模型占比标记为 **UNCONFIRMED**，需要同协议逐层 profiling 与 fused/two-pass 对照才能定论；**不得断言 MLP、projection、host dispatch 中任何一个就是瓶颈**。

## 4. Profiler 层次分离（不得相加）

| 层次 | 项目 | Self CUDA |
|---|---|---:|
| PyTorch op-level | `aten::mm` | 54.85% |
| CUDA kernel-level | cuBLAS `gemv2T_kernel_val...` | 35.03% |
| CUDA kernel-level | CUTLASS wmma GEMM kernel | 11.15% |
| CUDA kernel-level | `_fused_recurrent_decode` | 6.49% |

- op-level 与 kernel-level 事件可能重叠统计，**四者相加 107.52% 无物理意义，不能作为瓶颈分解表**。
- 6.49% 只表示本次 profile 中 recurrent kernel 占 CUDA self-time 的比例；数据仅来自 **length=128、steps=8 的单次 torch.profiler**，无完整 Chrome trace、无逐层 timeline、未 profile two-pass。
- “完全消除 fused kernel 最多 ~1.07×”仅是 **GPU CUDA-time 层面的条件估计**（82.223/(82.223−5.337)），**不是已证实的端到端加速上限**。

## 5. 结论与边界

- 系统门槛 FAIL / NO-GO 不变；停止 tile 调参、禁止框架集成、E2/E8 继续冻结。
- 必须并列报告算子 1.809× 与模型 1.03×；小样本 WikiText 保持性不是 NLP 贡献；LAMBADA/RULER 判“未评测”。
- 下一步若获批准：同协议 fused/two-pass 逐层 profiling + 20–30 次独立配对测量；本轮不启动。

**一句话**：E7 的系统结论 FAIL 稳健（speedup ~1.03×），但旧版关于 recurrent 占比与瓶颈归因的数字全部撤销，改为 UNCONFIRMED；所有绝对延迟以 per-token 修正值为准。
