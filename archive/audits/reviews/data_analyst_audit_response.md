# 数据审计回应报告 — E7 正文重写后的独立复核（只读）

> 角色 C（Data Analyst），**只读声明**：未修改任何源码、配置、数据、日志或报告；仅新建本报告 `reviews/data_analyst_audit_response.md`。
> 复核对象：重写后的 `reviews/data_analyst_e7.md`、`results/end_to_end/e7_recomputed_stats.json`、原始 `decode_check_L128_S16.json` / `_L512_S16.json`、`FINAL_REPORT.md`、`EXPERIMENT_LOG.md` E7 行。
> 复核方式：从原始 samples 逐样本重算并与 DA 正文、`e7_recomputed_stats.json` 逐字段比对；对 profiler 表与台账逐条核对。

---

## 0. 结论：**REQUEST CHANGES（仅跨文档同步，不是数据错误）**

- 重写后的 DA 正文在 5 项复核点上**全部 PASS**：统计量与 `e7_recomputed_stats.json` 逐项一致、speedup/方向/传递率正确、旧 recurrent 占比已撤销且新估计标注待确认、profiler 层次与 Amdahl 边界正确、1.809× 与 1.03× 并列且 NO-GO 未翻转、LAMBADA/RULER 未评测。
- 但 **EXPERIMENT_LOG.md E7 的 DA 行（第 108 行）仍保留旧结论**：“瓶颈归因 PARTIAL（recurrent 仅占 decode 约 2.3%，其余层未逐层 profiler 定证）”，与重写正文“撤销 2.3%/4.0%、改为 UNCONFIRMED 与 0.88%/1.54% 待确认估算”直接冲突 → 需同步修正台账。
- 次要项：`FINAL_REPORT.md` 第 22 行“完全归零也最多 ~1.07×”未显式限定为**GPU CUDA-time 条件估计、非端到端上限**；建议补一句与 DA 正文第 65 行一致的表述。
- 上述均为表述/台账同步，不影响系统门槛 FAIL、NO-GO 与全部数值结论；DA 正文本身无需再改。

---

## 1. DA 正文统计量与 recomputed_stats 逐项一致（PASS）

DA 正文第 27–34 表的 6 行 × 7 项（p50/p90/p95/min/max/mean/sd，单位 µs/token，括号 ms/token p50）与 `e7_recomputed_stats.json` 的 `per_token_us` 字段**逐项吻合（四舍五入到 2 位小数一致）**；`per_token_ms_p50` 与 `p50_us/1000` 一致。

DA 与 JSON 的统计均由原始 samples 独立重算得到（DA 逐样本验证）：
- p50=`median(sorted(samples/16))`；p90/p95=`sorted[int(q*5)-1]`（第 4 个样本）；min/max 为排序端点；mean/sd 用样本统计量（stdev，n−1）。
- L128 fused：p50 153691.27、p90 161137.54、p95 161137.54、min 148443.27、max 163288.57、mean 155009.12±6955.56；L512 fused：154265.47 / 154985.21 / 154985.21 / 146386.89 / 156304.90 / 152993.31±3879.38。其余四行同样一致，无一处数值偏差。
- `total_16token_loop_us` 字段也等于原始 JSON 的 `us_per_token.samples`，原始文件未被覆盖。

---

## 2. speedup / p90 方向 / 传递率（PASS）

- p50 speedup（two_pass/fused）：L128 = 158709.7015/153691.2689 = **1.0326526851682796**（DA 写 1.032653，ledger 写 1.03265）；L512 = 158335.4950/154265.4724 = **1.0263832374112531**（DA 写 1.026383，ledger 写 1.02638）。
- p90 speedup：L128 = 158966.7206/161137.5427 = **0.9865281416928101**（fused 更慢）；L512 = 163331.4514/154985.2142 = **1.0538518285366774**（fused 更快）。**方向不一致**，与 DA 正文第 12/37 行一致。
- 传递率 `(speedup−1)/(1.809−1)`：L128 = **4.036% → 4.04%**、L512 = **3.261% → 3.26%**，与 DA 第 38 行、EXPERIMENT_LOG 第 108 行、FINAL_REPORT 第 8 行一致。
- 均远低于 1.2× 系统门槛 → 系统门槛 FAIL 稳健。

---

## 3. recurrent 旧结论撤销与新估计（PASS）

- DA 正文第 43 行明确撤销旧值 `56.32/2459.06=2.29%`、`101.888/2539.36=4.01%`，理由正确：分母用的是 16-token loop 总微秒，且把单层算子时间直接当作 24 层模型总时间，双重错误。
- DA 第 45–51 行的待确认估算独立复算：24×56.320µs = **1.352ms** / 153.691ms = **0.879%≈0.88%**；24×101.888µs = **2.445ms** / 158.710ms = **1.541%≈1.54%**。数值正确，且标为“仅作待确认估算、不是逐层实测”，结论标记 UNCONFIRMED。
- 三套未交叉校准口径的差异如实披露：profiler `5.337ms/192 calls = 27.80µs/call`，按 8 token ×24 层=192 calls 折算 **0.667ms/token**，与单层 microbenchmark 外推 1.352ms/token 差异明显 → 不支持任何一种占比定论；DA 未断言 MLP/projection/host 为瓶颈，边界正确。

---

## 4. Profiler 层次与 Amdahl 边界（PASS）

- DA 第 56–63 行把 `aten::mm` 54.85% 标为 PyTorch op-level、`gemv2T` 35.03% / CUTLASS wmma GEMM 11.15% / `_fused_recurrent_decode` 6.49% 标为 CUDA kernel-level，分类与 `model_decode_profile.txt` 原始表一致；**四者相加 107.52%**，DA 明确指出 op/kernel 事件重叠、相加无物理意义，正确。
- DA 第 64 行限定数据来自 `length=128, steps=8` 单次 torch.profiler、无完整 trace/逐层 timeline、未 profile two-pass，正确。
- DA 第 65 行 `82.223/(82.223−5.337)=1.0694≈1.07×` 明确为 **GPU CUDA-time 层面的条件估计，不是已证实端到端加速上限**，正确。

---

## 5. 结论边界与台账一致性（部分需修正）

- **并列报告**：DA 第 13 行与 FINAL_REPORT 第 7–8、45 行均并列算子 1.809× 与模型 ~1.03×，PASS。
- **NO-GO 不变**：DA 第 69 行、FINAL_REPORT 第 3/24/45 行、`DECISIONS.md` 第 18 行、`EXPERIMENT_LOG.md` 第 109 行一致，PASS。
- **LAMBADA/RULER 未评测**：DA 第 70 行、FINAL_REPORT 第 29 行一致，PASS。
- **需修正项**：`EXPERIMENT_LOG.md` 第 108 行仍写“瓶颈归因 PARTIAL（recurrent 仅占 decode 约 2.3%，其余层未逐层 profiler 定证）”，该表述已被 DA 正文第 43 行撤销。建议改为：“瓶颈归因 UNCONFIRMED；旧 2.3%/4.0% 已撤销；24 层粗估 fused 0.88%/two_pass 1.54% 仅待确认；profiler 层次不可相加，Amdahl 1.07× 仅为 GPU-time 条件估计（见 `reviews/data_analyst_e7.md`、`e7_recomputed_stats.json`）。”其余结论（FAIL、NO-GO、并列）保持不变。

---

## 6. 一句话总判定

**REQUEST CHANGES（仅文档同步）：DA 正文与 `e7_recomputed_stats.json` 的 p50/p90/p95/min/max/mean/sd、speedup 1.032653/1.026383、p90 方向相反、transfer 4.04%/3.26%、撤销 2.3%/4.0% 并给出待确认 0.88%/1.54%、profiler 107.52% 不可相加与 Amdahl 1.07× 的 GPU-time 条件边界、1.809× 与 1.03× 并列、NO-GO 不变、LAMBADA/RULER 未评测——全部 PASS；唯一需要修的是 EXPERIMENT_LOG.md E7 DA 行仍残留旧“recurrent≈2.3%/PARTIAL”表述，须改为 UNCONFIRMED 与新估算；FINAL_REPORT 的 1.07× 建议补“仅 GPU-time 条件估计”限定语。**

---

## 7. 复查闭环（2026-11-26，只读）

对上一节提出的两项 REQUEST CHANGES 逐条复查：

| 项 | 原问题 | 当前证据（DA 只读复核） | 判定 |
|---|---|---|---|
| R1 | `EXPERIMENT_LOG.md` E7 DA 行残留旧“recurrent≈2.3%/瓶颈 PARTIAL” | 第 108 行现写：“**旧 recurrent 占比 2.3%/4.0% 已撤销**；24 层粗估 fused≈0.88%、two-pass≈1.54%，仅为待确认估算（UNCONFIRMED），三套口径未交叉校准，未做逐层 profiling，不得断言瓶颈”；且保留 FAIL/NO-GO、4.04%/3.26%、p90 0.9865× 与并列报告要求 | **已闭环** |
| R2 | `FINAL_REPORT.md` 第 22 行“~1.07×”未限定为 GPU-time 条件估计 | 第 22 行现写：“‘归零最多 ~1.07×’仅为 GPU CUDA-time 条件估计，**不是已证实的端到端加速上限，也不得作为模型 wall-clock TPOT 的 Amdahl 界限**”；并同时写明 107.52% 不可相加、单次 L128/steps=8、无逐层 timeline、未 profile two-pass、不得断言 MLP/projection/host 瓶颈 | **已闭环** |

未引入新的数值冲突：系统门槛 FAIL、NO-GO、算子 1.809× 与模型 1.03× 并列、LAMBADA/RULER 未评测、全文阅读=0 均保持；本报告其余章节结论不变。

**复查结论：PASS（两项 REQUEST CHANGES 均已闭环，无需再改）。**
