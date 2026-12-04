# Triadic GDN Fused Decode — 最终实验报告（2026-11-26）

## 结论（NO-GO）

**算子级目标达成，系统级目标 FAIL。** 不得宣称端到端加速或 NLP 贡献。

- 单次状态读取融合算子在 E4/SM86 上 p50 **56.32 µs**，相对合理 Two-pass Triton baseline 101.89 µs 为 **1.809×**；state 读+写 6 MiB→4 MiB（−33.3%），launch 2→1。
- 真实 383M checkpoint 上，fused 相对 two-pass 的 TPOT speedup 仅 **1.03265×(L128) / 1.02638×(L512)**，远低于 1.2× 系统门槛。算子与模型级 speedup 的净增量比值为 **4.04% / 3.26%**；这是描述性派生量，**不是实测的因果收益传递效率**，不写进论文核心贡献。
- 因此按 `DEV-EXECUTION-PLAN.md` §9.5：**停止堆 tile，停止 nano-vLLM / SGLang / vLLM 框架适配**；E2/E8 模型级实验继续冻结。

## 关键证据

| 层 | 结果 | 证据 |
|---|---|---|
| 数学等效 | 12 个 E4 golden 三方对照；fused 与 two-pass output/final state 逐位一致；对 FLA golden 误差 ≤2.38e-7（稳定域） | `results/fused_smoke.log`、`fused_alignment_diag.log` |
| 算子正确性/收益 | p50 58.912µs(8/4)；消融 6 配置全 ≥1.2×；推荐 bv16/w8=56.320µs/1.809× | `results/microbench/fused.json`、`fused_bv*.json`、`reviews/data_analyst_e6.md` |
| 状态访存 | 读+写 6MiB→4MiB，理论 −33.3%，实测带宽 61.75→74.47GB/s；非 HBM profiler 直接测量 | `reviews/data_analyst_e4.md` |
| 真实模型加载 | 383.05M、FP32 checkpoint 1,532,214,360B、SHA `295ECD66…`；CPU→BF16；L128 logits finite，峰值 1030MB | `results/correctness/model_load_bfloat16_L128.json`、`model_manifest.json` |
| 模型桥接 | FLA chunkwise prefill → FP32 final state + 3-token 卷积历史 → T=1 fused/two-pass/reference decode；24 层 state 连续 | `src/models/triadic_gdn_decode.py`、`reviews/code_audit_stage_a.md` #15 |
| 模型正确性 | 三方 logits 相对误差 0.64%–1.80%（<5%）、全 finite、state=24 | `results/end_to_end/decode_check_L128_S16.json`、`_L512_S16.json` |
| 模型性能 | **P0 口径已修正**：E7 原 JSON 的 `us_per_token` 实为 16-token 整段总微秒（`len(tokens)` 取的是 batch=1）。按 token 数重算：L128 fused **153.69 ms/token**、two_pass 158.71、reference 196.11；L512 fused **154.27**、two_pass 158.34、reference 194.03 → speedup 仍为 **1.033×/1.026×**（三模式同分母，比值不变） | `results/end_to_end/decode_check_L128_S16_corrected.json`、`_L512_S16_corrected.json`、`results/e7_tpot_correction.log` |
| 瓶颈定位（层次不可相加） | PyTorch op-level：`aten::mm` 54.85%；CUDA kernel-level：cuBLAS GEMV 35.03%、CUTLASS GEMM 11.15%、`_fused_recurrent_decode` 6.49%（5.337/82.223ms）。**op-level 与 kernel-level 事件重叠，四项相加 107.52% 无物理意义，不能当瓶颈分解表**。6.49% 只是本次 profile 的 CUDA self-time 占比；“归零最多 ~1.07×”仅为 GPU CUDA-time 条件估计，**不是已证实的端到端加速上限，也不得作为模型 wall-clock TPOT 的 Amdahl 界限**。数据来自 **length=128、steps=8 的单次 torch.profiler**，无逐层 timeline、未 profile two-pass，不能断言 MLP/projection/host 是瓶颈 | `results/end_to_end/model_decode_profile.txt/.json` |

**P0 修正说明（corrective commit）**：E7 原始 JSON 中 `us_per_token` 的单位标注错误，根因是 `len(tokens)` 返回 batch 维（1）而非 token 数（16），所以记录值是整段 16-token 循环的总微秒数。该错误对三模式分母相同，**加速比 1.033×/1.026× 不变，系统门槛仍 FAIL/NO-GO**；绝对延迟应以 `decode_check_L*_S16_corrected.json` 为准（约 154 ms/token），不再引用旧的“2.46 s/token”说法。DA/RM 报告中把此问题解释为“1000× 换算错误”的表述已作废。

## 未完成 / 阻塞

- **系统加速 ≥10%**：FAIL（1.03×，且 5 样本重叠严重）。**2026-12-01 终局**：T4 正式配对统计双配置 n=50 `GATE_12X_NOT_SUPPORTED`（L128 1.0856 [1.0255,1.1577]、L512 1.0249 [0.9779,1.0823]）——1.2× 门槛未获支持，FAIL/NO-GO 不变（EXPERIMENT_LOG E17、ledger §13.2）。
- **质量评测**：tokenizer revision `d02ad6cb…` 与 5 组数据（168,862,321B<5GB）固定；三模式 WikiText-2 teacher-forcing NLL 极差 0.018% 仅作模式间保持信号（**非质量等价**）。**2026-12-01 增量**：G3 全量受控检查已执行——LAMBADA n=5153 三模式 0.0448/0.0448/0.0450、配对 CI [−0.06,0.0]pp 平行；RULER 自然文本 NIAH 全 0/50 地板（parity 不具信息量，如实披露）；**G1-Q 预注册 NLL 门（GDN 340M 官方路径 9.571>9.5）按规则刹车，矩阵未跑**。**质量非劣性仍未证，且已有机制解释：两 checkpoint 均近随机地板**（EXPERIMENT_LOG E18/E21、ledger §13.3/§13.5）。**不得据此宣称 NLP 贡献**。
- **框架集成**：未启动（用户要求仅 Windows；计划上限止于 standalone 模型接入，且系统门槛未过）。
- **E2/E8 模型级实验**：`PRE_GENERATED_FROZEN_UNUSED`，仍冻结。
- **ACL 适配性**：按 `CORE-THINKING.md` §11 仍为约 2.5/5；只有 kernel/系统优化，无 NLP 方法或任务贡献；更适合 MLSys / ASPLOS / PPoPP，不承诺 ACL。**2026-12-01 增量**：跨模型泛化（T7 `CROSS_MODEL_REPLICATED` ×3 侧）+ 正式配对统计（T6）+ 即插即用负结果（T9）补强通用性/严谨性叙事，但 NLP 贡献维度未变（PAPER_DRAFT v1.1）。

## 完成的研究交付

1. 精确代数重排（fused 公式）与可验证 decoding 路径；
2. E4 SM86 的 single-read Triton kernel 及 Two-pass 公平 baseline；
3. 6 配置 tile/warp 消融与 profiler（0 spilling、91 regs @ bv16/w8）；
4. 作者自定义 383M checkpoint 在 Windows 上的加载、BF16 转换与 FLA 回退；
5. prefill↔decode 状态与短卷积尾部衔接；
6. 完整强制审计链：Code Auditor / Experiment Auditor / Data Analyst / Plan Supervisor / Runtime Monitor，逐阶段落盘于 `reviews/`。

## 判定边界

算子级 1.809× 与模型级 1.03× 必须**并列报告**。本项目证明了精确融合与真实状态读取下降，并在 WikiText teacher-forcing NLL 上观测到三模式极差 0.018%（仅模式间保持性，非质量等价/非 NLP 贡献；LAMBADA/RULER 受评分协议与弱模型地板限制，G3 仅作受控受检）；但**没有证明端到端加速 ≥10%**，LAMBADA/RULER 因协议限制未形成可用质量证据。因此研究主线尚未达成，GOAL 仍为未完成，系统门槛 NO-GO 不变。
