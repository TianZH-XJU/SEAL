# T7 研究收口材料（NEGATIVE_RESULT_WITH_MECHANISM 候选，升级版草案）

> 状态：**收口材料草案（零 GPU）**。依据：E13（正式 T3 归因，`DIAGNOSTIC_COMPLETE_WITH_MECHANISM`）+ E14（真实堵塞点 census，`E14_VERDICT_STAND`）；五角色 + PS §48–§50 已闭环。
> 出口分类（执行树 §10 四选一）：**`NEGATIVE_RESULT_WITH_MECHANISM`**——机制明确的负面系统结果，为当前证据支持的最强出口。
> 本材料不宣称 speedup/TPOT 改善/系统门槛翻转；不构成论文完稿。

## 1. 研究问题与一句话回答

**问题**：Triadic GDN recurrent decode 的 single-read fused kernel 获得 ~1.809× 算子加速，为何真实 E4 模型 decode TPOT 只观察到 ~1.03×？模型 decode 的真实堵塞点是什么？

**回答（两级机制，全部实测）**：
1. **收益为何传不动**（E13，三层稀释 + Amdahl 锚点）：① 1.809× 在模型内 kernel 层不复现（in-situ 0.77-1.34× 符号不稳，两模式核均比隔离慢 2-3×）；② recurrent 命名核仅占 two_pass TPOT 4.0-4.3%（in-window 5.2-5.7%），其 stage span（18.6-20.8%）由 host-launch 节奏主导（GPU 忙碌 ~10%）；③ Amdahl 锚点：1.809× 全额兑现 → 模型级上限 1.018-1.026×，核无限加速 → 上限 1.041-1.060×——两带包住 E7 实测 1.026-1.033×。**recurrent kernel 无论怎样优化都到不了 1.2× 门槛。**
2. **真实堵塞点是什么**（E14，两级）：**(i) wall 级 = host launch/dispatch 占 TPOT ≥45.0-52.2%（下界；MIXED_GPU_LAUNCH 0.4782-0.5503；busy 11.8-13.1%；~1,347 kernels/step，三条小核链 936/step）；(ii) GPU 计算级 = GEMV/GEMM 权重流家族 75.0-77.6% exec（MLP 42.5-45.2% 最大、qkv 14.7-15.9%、o/gate 16.5-17.8%）；recurrent 仅 9.9-11.5%。roofline gap 38.5-39.8×（766.1MB/token ÷192GB/s≈3.99ms vs TPOT 153.7-158.3ms）。**

## 2. 完整证据链（按证据等级）

| 断言 | 证据 | 等级 |
|---|---|---|
| 算子级 1.809×（56.320 vs 101.888µs p50）、0 spills | `results/microbench/fused.json`、`two_pass.json`、`fused_bv16_w8_profile.json` | 已审计实测 |
| 模型级 1.032653×/1.026383×（n=5 同轨迹相关样本，p90 0.9865-1.0539） | `decode_check_L*_S16.json` + `e7_recomputed_stats.json` | 实测、统计弱 |
| 阶段标记工具链可用（7 标签） | Gate A（PS §47），`gateA_*` | 实测 |
| 三层稀释 + Amdahl 锚点 | E13：12 runs 全 exit=0 直捕、correctness 0.79%/1.28% pass、冻结 21/21 | 同协议实测（n=3/config 非独立） |
| 两级堵塞点 | E14：8 traces census、归组率 92.3%、H1-H8 终裁含计数证伪三留痕 | CPU 实测（原始值=GPU 上界/launch 下界） |
| 假设可证伪性 | `BOTTLENECK_HYPOTHESES.md` 预注册三分支 + 终裁节 | 预注册合规 |

## 3. H1-H8 终裁摘要（详见 E14 与终裁节）

H1 PARTIAL（落 MIXED 分支；计数预测 400-600 证伪→实测 1,347/1,371）；H2/H3/H4 CONFIRMED（三条小核链 936/step，median 8.7-11.7µs，计数预测均被超出、如实记录）；H5 CONFIRMED 附修正（MLP 42.5-45.2%，GEMV/GEMM 标签）；H6 CONFIRMED（gap 38.5-39.8×）；H7 PARTIAL 降格结构性（span 覆盖 77.7-79.9%，unattributed 疑 lm_head）；H8 CONFIRMED（非 recurrent stage 0.0% 差异）。

## 4. 贡献表述（供论文使用，边界内）

1. **工程**：SM86 上 Triadic GDN 的 single-read fused recurrent decode kernel，reference-correctness 对齐、算子级 1.809×。
2. **系统分析**：首次对该架构 decode 做同协议阶段归因 + kernel census，定量给出"局部算子加速为何不传递"的三层稀释机制与两级真实堵塞点（launch/GEMV-GEMM），证明 recurrent 路径优化在系统级被封顶（≤1.06×）。
3. **方法学**：预注册三分支裁定、原始值上/下界语义、CUPTI 污染披露、计数证伪留痕——可作为消费级 GPU 上 kernel→model 收益审计的可复用协议。

## 5. 局限（如实，论文 Limitations 素材）

单一模型（E4 383M）、单 GPU（RTX 3050 Ti 4GB SM86）、单 workload；E7 n=5 相关样本（无 CI）；T3 n=3/config 非独立（无 bootstrap）；profiler 失真（wall ~4×、CUPTI 核时长膨胀、r3 双重 confound 已排除）；质量非劣未证（LAMBADA/RULER 未评测）；带宽为 vendor spec 未实测；E14 为 kernel-window 口径非 serving TPOT。

## 6. OPT 处置表（均需新五角色闭环，当前全部未授权）

| OPT | 内容 | 判定 |
|---|---|---|
| OPT-1 | T4 30-block 独立配对 TPOT + bootstrap CI | 可选增强（结构性上界已证；提升论文统计强度） |
| OPT-2 | 第二模型规模/第二硬件泛化 | 论文增强（ACL 剩余硬缺口之一） |
| OPT-3 | launch-gap 无插桩直测（CUDA Event 手动区间，无 profiler） | 增强（验证 45-52% 下界的无失真版本） |
| OPT-4 | GEMV/GEMM 权重流 microbench（含 mlp 核执行 45% vs span 13% 反差复核） | 增强（细化 GPU 级堵塞点） |

## 7. 论文剩余路径（`ACL_PAPER_GAP_ANALYSIS.md` 对齐）

机制证据 ✅（E13+E14 双闭环）、理论量化 ✅、文献 ✅（已读全文=6，2026-11-30）；剩余：泛化（OPT-2）、写作（草稿 v0.1 已起 `PAPER_DRAFT.md`）、统计（OPT-1 可选）。估计 **4-8 周**（写作 + 泛化实验 + 按需补读 2-4 篇）。三句叙事骨架见 `ACL_PAPER_GAP_ANALYSIS.md` 统计口径段。

## 8. 永久边界（不可篡改）

算子 **1.809×** 与模型 **1.032653×/1.026383×** 分开并列；系统门槛 **FAIL / NO-GO**（1.2× 未达，且 recurrent 路径已证不可达）；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结；质量非劣未证；LAMBADA/RULER 未评测；已读全文=6（2026-11-30 起）；census ≠ TPOT/CI；无 speedup/门槛宣称。
