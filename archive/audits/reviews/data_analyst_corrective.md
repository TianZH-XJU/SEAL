# 数据复核报告 — Corrective 修正后关键数字（只读）

> 角色 C（Data Analyst），**只读声明**：未修改任何源码、配置、数据、日志或报告；仅新建本报告 `reviews/data_analyst_corrective.md`。
> 复核对象：`results/end_to_end/decode_check_L128_S16.json` / `decode_check_L512_S16.json`（原始）、`decode_check_L*_S16_corrected.json`（sidecar）、`results/e7_tpot_correction.log`、`FINAL_REPORT.md`、`EXPERIMENT_LOG.md` E7、`DECISIONS.md` NO-GO、`results/end_to_end/model_decode_profile.txt/.json`、`CORE-THINKING.md` §12、`RELATED_WORK.md`、`PROJECT_STATUS.md`。
> 复核方式：对原始 JSON 与 sidecar 逐样本重算（不采信日志结论），对 profiler 原始表逐行核对百分比，对最终报告/台账逐条比对宣称。

---

## 0. 结论：**PASS**

corrective 修正后的全部关键数字、单位口径、归因分类与判定边界均与原始证据一致；未发现需要 REQUEST CHANGES 的数值错误或结论翻转。注意事项均为“必须如实披露的边界”，不是错误。

---

## 1. 原始 JSON ÷16 与单位口径（PASS）

- 原始 JSON 的 `us_per_token.samples` 是 **16-token decode 循环的总微秒数**（`check_model_decode.py` 用 `len(tokens)`=batch 维 1 作分母，实际循环 `tokens.shape[1]=16` 步）。**不是**“ns→µs 的 1000× 换算错误”；该旧解释已作废（`EXPERIMENT_LOG.md` E7、`reviews/data_analyst_e7.md` corrective note、`FINAL_REPORT.md` P0 说明一致）。
- DA 逐样本验证：`sidecar.total_loop_us_samples == original.samples`（6 组全 True）；`us_per_token_samples == total_loop_us_samples/16`（逐元素误差 <1e-9）；`us_per_token_p50 == median(us_per_token_samples)`；`ms_per_token_p50 == us_per_token_p50/1000`；`recorded_p50_was_total_loop_us == original.p50`。

| 长度 | 模式 | 原始 p50（16-token 总 µs） | ÷16 → µs/token | 显示值（**ms/token**） |
|---|---|---:|---:|---:|
| L128 | fused | 2,459,060.30 | 153,691.27 | **153.691** |
| L128 | two_pass | 2,539,355.22 | 158,709.70 | **158.710** |
| L128 | reference | 3,137,787.84 | 196,111.74 | **196.112** |
| L512 | fused | 2,468,247.56 | 154,265.47 | **154.265** |
| L512 | two_pass | 2,533,367.92 | 158,335.49 | **158.335** |
| L512 | reference | 3,104,406.49 | 194,025.41 | **194.025** |

**关键区分**：用户提问中的“153.691/158.710/196.112 us”数值正确，但单位是 **ms/token**（相应 µs/token 为 153691/158710/196112）；sidecar 的 `units` 字段与 `FINAL_REPORT.md` 均按 ms/token 显示，口径正确。`e7_tpot_correction.log` 给出 128 `{reference:196.112, two_pass:158.71, fused:153.691}`、512 `{194.025,158.335,154.265}`，与上表逐位一致。

---

## 2. speedup 独立重算（PASS）

- L128：158,709.70153808594 / 153,691.26892089844 = **1.0326526851682796** → sidecar 记录值逐位一致，`e7_tpot_correction.log` 记 1.03265，`FINAL_REPORT.md` 记 1.033×。
- L512：158,335.4949951172 / 154,265.47241210938 = **1.0263832374112531** → 同样逐位一致（1.02638 / 1.026×）。
- `speedup_reference_over_fused`：L128=196111.7401/153691.2689=**1.276010937311209**、L512=194025.4059/154265.4724=**1.2577370869189952**，与 sidecar 记录一致。
- 比值不受分母错误影响（三模式同分母），**均未达 1.2×，系统门槛 FAIL 不变**。

---

## 3. sidecar 元数据完整性（PASS）

两份 sidecar 均含且正确：
- `corrected_from` / `source_file`：分别指向 `decode_check_L128_S16.json` / `_L512_S16.json`；
- `steps:16`、`batch:1`；
- `root_cause`：“len(tokens) returned batch dimension 1, not token count 16”；
- `formula`：“per_token_us = elapsed_time_ms * 1000 / tokens.shape[1]; p50_us_per_token = median(samples_us)/1; ms_per_token = us_per_token/1000”；
- `units`：`raw_side`=16-token 整段总 µs（误标 us_per_token），`corrected`=µs/token，显示 ms/token；
- `audit_baseline_commit=427a84f24124530356b17715c6e716bd1efbce24`、`correction_commit=a134217baa5c2794d09d7b20e96a0980f2de4a53`，两者均存在于 `git log`（a134217 为 HEAD，427a84f 为其父提交）。
- 说明：当前工作树中两份 sidecar 相对 a134217 有未提交增补，正是上述 `source_file / commit / formula / units` 字段；DA 已按当前文件内容复核，字段齐全且数值一致。

---

## 4. Profiler 分类与百分比（PASS）

`results/end_to_end/model_decode_profile.txt` 原始表（Self CUDA 列，total=82.223ms）：

| 事件 | Self CUDA | 占比 | FINAL_REPORT 宣称 | 判定 |
|---|---:|---:|---:|---|
| `aten::mm` | 45.100ms | **54.85%** | 54.85% | PASS |
| `_Z17gemv2T_kernel_val...`（cuBLAS **GEMV**） | 28.800ms | **35.03%** | 35.03%，标为 cuBLAS GEMV | PASS（旧“GEMM 35.03%”已更正） |
| cutlass wmma tensorop bf16（**GEMM**） | 9.170ms | **11.15%** | 11.15%，标为 CUTLASS GEMM | PASS |
| `_fused_recurrent_decode` | 5.337ms | **6.49%** | 6.49%（5.337/82.223ms） | PASS |

- 归类复核：35.03% 对应 `gemv2T` 内核（GEMV），11.15% 对应 `cutlass_80_wmma_tensorop_bf16`（GEMM）；`code_audit_stage_a.md` corrective note 与 FINAL_REPORT 已同步更正，无残留错误宣称。
- 边界正确：该 profiler 仅来自 `model_decode_profile.json` 的 `length=128, steps=8, mode=fused, fp_fusion=0` 单次 torch.profiler；无逐层 timeline。归零上限 1/(1−0.0649)=**1.0694≈1.07×**，不能写成可达加速；不能断言 MLP 是实际瓶颈。FINAL_REPORT 已加此边界句。

---

## 5. 结论边界与台账一致性（PASS）

- **并列报告**：FINAL_REPORT 第 7–8 行并列“算子 p50 56.32µs / 1.809×”与“模型 TPOT 1.03265× / 1.02638×，传递约 4%”；第 45 行“判定边界”重申并列义务，无只报算子的表述。
- **NO-GO 未翻转**：FINAL_REPORT 标题/第 3 行/第 24 行/第 45 行均为 NO-GO；`DECISIONS.md` 第 18 行“Go/No-Go = NO-GO（系统级门槛）”；`EXPERIMENT_LOG.md` E7 结论“系统门槛 FAIL / go-no-go = NO-GO”。
- **LAMBADA/RULER 未评测**：FINAL_REPORT 第 29 行明确“EM 三模式全 0，因评分协议输入/标签错位且可能截断 needle，判为协议不可答/未评测，不得当质量等价或失败”；PROJECT_STATUS 记“LAMBADA/RULER 未评测”；无宣称质量等价。
- **全文阅读=0**：`CORE-THINKING.md` §12 第 1 档“已读全文：当前无”；`RELATED_WORK.md` 第 11 行“已读全文=无”、第 49 行“尚未读全文”；`PROJECT_STATUS.md` 模块 6 记“无全文阅读，不支撑创新宣称”；corrective commit 后仍一致。FINAL_REPORT 未单独复述该句，但仅声称 ACL 约 2.5/5、无 NLP 贡献，与“全文=0”不冲突；无报告声称已读全文。
- 其他边界仍成立：PG-19 未做分长度 PPL、wikitext103 与 w2 同文件、logits 级 BF16 转换误差未闭环、E2/E8 冻结、框架集成禁止——均未在 corrective 中被撤销。

---

## 6. 一句话总判定

**PASS：原始 ÷16 得 L128 153.691/158.710/196.112 ms/token、L512 154.265/158.335/194.025 ms/token（数值对、单位是 ms 非 µs），speedup 1.03265×/1.02638× 逐位一致；sidecar 元数据齐全、profiler GEMV 35.03%/GEMM 11.15%/aten::mm 54.85%/fused 6.49% 与原始一致；1.809× 与 1.03× 并列、NO-GO 未翻转、LAMBADA/RULER 未评测、全文阅读=0，均无错误。**
