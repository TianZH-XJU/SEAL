# 数据分析报告 — E6 Fused 参数消融全量实验（BLOCK_V / num_warps）

> 角色 C（Data Analyst），**只读声明**：未修改任何源码、配置、数据或实验结果；仅新建本报告 `reviews/data_analyst_e6.md`。
> 分析对象：`results/microbench/fused_bv{4,8,16}_w{4,8}.json` 共 6 份、`fused.json`(8/4 默认)、`two_pass_rerun.json`(E5 基线)、`results/ablation_sweep_r2.log`、`ablation_params_smoke_r2.log`、`EXPERIMENT_LOG.md` E6、`DECISIONS.md` 偏离记录、`ablation_sweep.log`(首轮)。
> 依据：`DEV-EXECUTION-PLAN.md` §5.8/§7、`reviews/data_analyst_e5.md` / `data_analyst_e4.md`、P1–P5 异常规则。

---

## 0. 结论

**DA 结论：PASS（条件通过）。** 6 配置全部满足数值门禁、同 harness 指纹、state traffic 与 ≥1.2× 算子门槛；**推荐配置 BLOCK_V=16 / num_warps=8（p50=56.320us，1.809×）**，备选 `8/4`（尾部最稳）。两项 PARTIAL 待补：作废首轮的**归档文件实体未找到**（仅有文本痕迹）、**缺逐配置 profiling**。

**是否允许进入 E4 真实模型接入：允许**（E4 算子三门槛已过，E6 仅做 tile 参数消融、不改变算法；模型接入用于验证 TPOT）。系统 TPOT **仍未验证**，禁止外推系统收益或进入框架集成。

---

## 1. 六配置独立重算（p50/p90/p95、Δp50、速度比、分布）

基线：`fused.json` (8/4) p50=58.912us；E5 two-pass p50=101.888us；硬门槛 p50 ≤84.907us。

| 配置 | p50(us) | p90 | p95 | Δp50 vs 默认8/4 | vs two-pass | 带宽(GB/s) | >85us 样本 | >150us | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bv4/w4 | 68.608 | 73.728 | 78.048 | **+9.696 (+16.46%)** | 1.485× | 61.13 | 8/300 | 2 | 181.25 |
| bv4/w8 | 75.776 | 78.848 | 82.944 | **+16.864 (+28.63%)** | 1.345× | 55.35 | 10/300 | 0 | 145.18 |
| bv8/w4（默认重测） | 58.528 | 64.512 | 67.584 | −0.384 (−0.65%) | 1.741× | 71.66 | 3/300 | 1 | 191.49 |
| bv8/w8 | 57.344 | 62.496 | 71.680 | −1.568 (−2.66%) | 1.777× | 73.14 | 8/300 | 1 | 164.86 |
| bv16/w4 | 57.344 | 68.448 | 71.744 | −1.568 (−2.66%) | 1.777× | 73.14 | 6/300 | 2 | 167.78 |
| **bv16/w8（推荐）** | **56.320** | **59.392** | **61.664** | **−2.592 (−4.40%)** | **1.809×** | **74.47** | 6/300 | 3 | 203.78 |

- 全部 300 样本、`samples_sorted_ascending=true`、`runtime_fp_fusion='0'`、`git_head=94302a85…`、`git_dirty=true`、`finite=true`、launch=1、读/写各 2MiB；带宽与 p50 反算一致（例：4194304/(56.320e-6)/1e9=74.47GB/s）。
- **所有 6 配置均 ≥1.2×**（最差 bv4/w8 仍 1.345×），无 P1 性能倒退；无 P4（state 全 FP32）。
- 独立重测默认 8/4=58.528us 与原 `fused.json` 58.912us 差 0.384us（0.65%），证明 E4 冻结结果可复现；但原 E4 的 p90=106.496us/>85us 67 个与本次 8/4 的 p90=64.512us/>85us 仅 3 个差异巨大——**再次确认重尾来自 host/调度而非 kernel**，故跨运行只比较 p50，不以 p90 绝对值做门槛。
- 最优配置与次优差 1.024us（bv16/w8 vs bv8/w8、bv16/w4，约 1.8%），与 run-to-run 噪声同量级；bv16/w8 有 1 个 203.78us 极值但不进入 p95。推荐其为峰值配置，同时保留 8/4 作为低风险回退。

---

## 2. 正确性门禁

- `ablation_params_smoke_r2.log`：**12 passed**（6 配置 × T=1/2 nonzero），逐配置断言 `finite`、output MaxAE ≤5e-7、state MaxAE ≤3e-8（见 `tests/test_ablation_params.py`），覆盖全部 6 组，含 (4,8)。
- 首轮 smoke 曾失败，r2 为修复后重跑，日志留痕；预热与种子同 golden_T1_E4，无新算法/新精度。
- 结论：**所有配置数值正确性 PASS**，参数扫描不影响 fused 精确代数恒等变换。

---

## 3. 首轮作废留痕与冻结 hash

- 文本痕迹：`EXPERIMENT_LOG.md` E6 记“首轮 PID 18380 作废、漏设 fp_fusion、结果归档 `*_invalid_fpfusion.json`”；`DECISIONS.md` 记“6 份 runtime_fp_fusion='UNSET' 作废归档、显式 =0 重跑 6 配置、冻结 hash 未变”；首轮 `ablation_sweep.log` 开头确有 `TRITON_DEFAULT_FP_FUSION is unset` 警告。→ **作废决定有据可查**。
- **缺口（PARTIAL）**：对 `D:\experiment-tzh` 全树检索，**未找到任何 `*_invalid_fpfusion.json` 实体文件**（6 份归档文件不可见）。仅文本声明不足以逐份核验其内容/哈希；要求执行方补回归档文件或在 DECISIONS 中明确“仅逻辑作废、未保留实体”的处置说明。
- **冻结 hash 未变（PASS）**，DA 只读复核：`fused.json=8D2052C0…2C4F03`、`two_pass.json=AE3D8709…A9973`、`two_pass_rerun.json=E732E291…B002A`、`benchmark_manifest.json=E9448C4C…C626C`，与 E6 记录前缀完全一致；派生 label 未覆盖任何冻结产物。
- 首轮作废后重跑由 RM 监护（PID 21388，START/END/退出码、fp_fusion≠0/finite=false/hash 变化告警阈值），无超时/非零退出/OOM 记录；重跑日志 6 段 START 均标 `fp_fusion=0`。

---

## 4. 消融性质与结论边界

- **只是参数扫描，不是新算法**：6 份结果 `kernel` 字段均为 `fused`，仅 `block_v` / `num_warps` 不同；数学公式、state 读写语义（1 读 1 写 2MiB）、dtype（FP32 state）与 harness 全部不变；未测 E2/E8、未测低精度 state、未测 CUDA Graph。因此**不得把消融写成第二条方法贡献**。
- **缺逐配置 profiling（PARTIAL）**：仅有默认配置的 `fused_profile.json`（96 regs/0 spills/2048B shared）。bv16/w8 用 16×V tile + 8 warps，寄存器压力与 spilling 未被独立测量；推荐配置进入模型前建议补一次 profiling 确认 0 spills。
- **仍不能外推系统 TPOT**：E6 全部是单 token、B=1、E4 的 operator 数据，无 checkpoint、TTFT/TPOT/tokens/s/端到端/显存峰值。即便 bv16/w8 快 1.809×，也只能表述为“operator p50 快 1.809×”，**不能**说模型推理或 TPOT 快 1.809×；系统门槛必须在真实模型接入后单独验证，若 TPOT 无收益按 §9.5 定位瓶颈而非继续调 tile。

---

## 5. 一句话总判定

**E6 PASS（条件通过）：6 配置数值门禁全过、指纹一致、冻结 hash 未变、全部 ≥1.2×；推荐 bv16/w8（56.320us/1.809×），备选 8/4；首轮作废归档文件实体缺失与逐配置 profiling 缺失需补齐；仅参数扫描非新算法，TPOT 仍未验证，允许进入真实模型接入但禁止宣称系统收益或提前做框架集成。**
