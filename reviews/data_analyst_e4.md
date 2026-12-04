# 数据分析报告 — E4 Single-read Fused E4 operator latency 全量实验

> 角色 C（Data Analyst），**只读声明**：未修改任何源码、配置、数据或实验结果；仅新建本报告 `reviews/data_analyst_e4.md`。
> 分析对象：`results/microbench/fused.json`（含 `samples_us[300]`）、`results/microbench/fused_profile.json`、`results/benchmark_fused_full.log`、`results/microbench/two_pass_rerun.json`（E5 基线）、`EXPERIMENT_LOG.md` E4/E5；旁证 `results/fused_alignment_diag.log`、`results/fused_smoke.log`、`fused_smoke_r2.json`。
> 依据：`DEV-EXECUTION-PLAN.md` §5/§7/§9、`CORE-THINKING.md` §10、`reviews/data_analyst_e5.md` 判定口径、P1–P5 异常规则。

---

## 0. 最终结论

**DA 结论：PASS（算子级三门槛全部通过；系统门槛 NOT_EVALUATED，不得宣称系统/TPOT 收益）。**

**是否允许进入 E4 真实模型接入：允许**（按 `DEV-EXECUTION-PLAN.md` §7 第 5 步：修改作者模型 recurrent path、prefill 用 FLA chunkwise、decode 用 fused kernel，验证 prefill/decode state 衔接、短卷积尾部与 teacher-forcing logits，测真实 TPOT）。**在 TPOT 收益被实测确认前，不得进入 nano-vLLM / mini-SGLang / vLLM 框架集成**；E2/E8 golden 仍保持 `PRE_GENERATED_FROZEN_UNUSED`，需 EA/PS 另行批准才解锁。

---

## 1. 独立重算（不采信日志自带结论，全部复算）

| 项目 | 算式 | 结果 | 判定 |
|---|---|---|---|
| speedup | 101.88800096511841 / 58.91199968755245 | **1.729494865315977×** | ≥1.2×，远超门槛 |
| p50 硬门槛 | 101.88800096511841 / 1.2 | **84.906667470932us ≈ 84.91us**；实测 58.912us，余量 25.995us（30.6%） | PASS |
| p90 护栏 | 195.5839991569519 / 1.2 = 162.987us；实测 106.496us | 改善 **1.8365×** | PASS |
| p95 护栏 | 238.5919988155365 / 1.2 = 198.827us；实测 109.568us | 改善 **2.1776×** | PASS |
| state traffic | 6MiB（读4+写2） → 4MiB（读2+写2） | **−33.333%**；写字节不变，减少的是第二次 state read | PASS（符合“消除重复读而非消除 update”） |
| 有效带宽 | 4194304/(58.912e-6)/1e9 = 71.196 GB/s；基线 6291456/(101.888e-6)/1e9 = 61.749 GB/s | **+9.447 GB/s / +15.30%** | 与流量下降及 launch 减少方向一致 |
| 产物指纹 | `fused.json` SHA256=`8D2052C0…2C4F03`、`benchmark_fused_full.log`=`F209DB98…30F35A9B4C`，与 E4 记录前缀一致 | — | PASS |

配对条件复核：同一 `benchmark_manifest.json`、同一 `golden_T1_E4.pt`、warmup=50/repeat=300、E4/B1/H8/K=V128、dtype 与 block_v=8/num_warps=4 不变、`git_head=94302a85…`、`git_dirty=true`、`runtime_fp_fusion='0'`、samples 已排序、`finite=true` → 与 E5 基线**同 harness**，可直接对比。

---

## 2. 三门槛判定

### 2.1 数学门槛 — PASS
- `fused_alignment_diag.log` 中 E4 T=1/2/16/128 × zero/nonzero（含 `_def`）共 12 行，`fused_vs_2p` 的 output/state MaxAE/MAE **全部为 0**，即 fused 与 two-pass 在本实验输入下逐位一致；两者相对 FLA oracle 的偏差同量级（output MaxAE ≤2.38e-07、state MaxAE ≤1.86e-08）且**不随长度累积**。
- `fused_smoke.log` 13 passed；T=1 先行对齐满足 §9.2。
- 无低精度 state：manifest state 为 FP32，非 P4 混淆。

### 2.2 访存门槛 — PASS
- 实测读 2097152B（1×2MiB）+ 写 2097152B（1×2MiB）= 4MiB，与 §5.4 的 Fused 预期完全一致；two-pass 为 2 读 1 写 6MiB。
- 带宽 71.20 GB/s vs 61.75 GB/s（+15.3%），说明减少一次 state read 与一次 launch 后，单位字节吞吐也提升；但注意该“带宽”由 p50 反算，非 Nsight 硬件计数器独立测量，仅作一致性证据。

### 2.3 算子性能门槛 — PASS
- p50 58.912us ≤ 84.907us，**1.729×**；p90/p95 均低于护栏且改善幅度大于 p50；launch=1（two-pass=2）。
- profiling：96 regs、0 spills、2048B shared、4 warps；无寄存器溢出，性能收益不能用 spilling 解释。
- 遗留有限项：SM86 occupancy 仍未被 triton-windows 3.9 暴露（工具限制，如实记录，不阻塞本次判定）。

---

## 3. 分布与异常检查

- **fused 分布**：min=55.296us、p25 附近 56–58us、p50=58.912us、p75=84.96us、p90=106.496us、p95=109.568us、max=199.616us；主体集中在 55–65us，尾部有 84–110us 的第二簇与 5 个 >150us 的极端点。
- **双峰/高模态占比**：以用户指定阈值计，fused 样本中 **>85us 为 67/300 = 22.33%**；two-pass 样本中 **>161.6us 为 107/300 = 35.67%**。高模态发生率相对下降 **37.5%**，与“少一次 launch、少一次 state read 降低 host/调度暴露”一致；但两分布的分界阈值不同（fused 低模态 55–65us，two-pass 低模态 ~80–125us），该比例只作方向性证据，不做严格同阈值假设检验。
- **尾部分位数改善大于中位数**（p90 1.84×、p95 2.18× vs p50 1.73×）：可能有部分收益来自 launch 数减少带来的 host gap 缩短，属算子级真实优势，但**不是系统级收益证据**。
- **P1–P5 扫描**：无性能倒退（远优于基线）；无 NaN/Inf、无误差随长度累积（P2 否）；无低精度 state 混入（P4 否）；manifest/种子/dtype/输入/计时全配对（P5 否）；P3（kernel 正确但无 TPOT 收益）**当前无法判定**——本实验完全没有模型或 TPOT 数据，不能触发也不能排除。

---

## 4. 结论边界：算子收益 ≠ 系统收益

- 本次只测单 token、单 E4/B1 的 operator latency；**没有** TTFT、TPOT、tokens/s、端到端延迟、GPU peak memory、真实 checkpoint、长上下文数据。
- 因此只能表述为：“在 RTX 3050 Ti / SM86 / Windows 同 harness 下，E4 single-read fused recurrent decode 的 operator p50 较合理优化 two-pass Triton baseline 快 1.729×，state traffic 降 33.3%。”
- **不得**表述为：“模型推理快 1.729×”“TPOT 改善 1.729×”“系统加速”“ACL 级 NLP 贡献”。`CORE-THINKING.md` §11 的 ACL 风险仍成立。
- 下一步真实模型接入必须同时验证：prefill chunkwise 的 final state 与 decode 起始 state 一致、短卷积尾部状态传递、文档边界、teacher-forcing logits 与原始模型对齐；若 TPOT 无收益，按 §9.5 定位 linear projection/MLP/norm/launch overhead 等瓶颈，**不得继续堆 tile 参数或提前做框架适配**。

---

## 5. 一句话总判定

**E4 PASS：数学（fused_vs_2p 全 0）、访存（6→4MiB，−33.3%，带宽 +15.3%）、算子（p50 58.912us ≤84.907us，1.729×，launch=1，0 spills，p90/p95 护栏全过）三门槛通过；系统门槛 TPOT 未验证，禁止宣称系统收益；允许进入真实模型接入，TPOT 确认前禁止框架集成。**
