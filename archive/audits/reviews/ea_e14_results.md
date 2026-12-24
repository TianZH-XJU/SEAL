# EA 结果审计 — E14 kernel census：假设裁定与"真实堵塞点"宣布核验

- 审计对象：`results/end_to_end/e14_kernel_census.json`（8 traces，r1+r2，r3 全排除）+ 原始 trace 抽样重算；预注册依据 `BOTTLENECK_HYPOTHESES.md`（H1-H8、三分支、原始值口径）、`reviews/ca_e14_plan.md`（PLAN PASS，3 必修闭环）、`reviews/ca_e14_diff.md`（DIFF PASS）；交叉源 `e7_recomputed_stats.json`、`EXPERIMENT_LOG.md:176-190`（E13）。
- 审计方式：只读 + **纯 CPU 独立重算**（EA 自写归组逻辑：同 (pid,tid) 轨完整包含区间中取**最晚起点**者为锚，与脚本的 bisect 回溯实现相互独立）；未运行 GPU；除本报告外未写任何文件、未改任何源码/数据/报告。
- 日期：2026-11-30。EA 结论：**E14_VERDICT_STAND**（两级堵塞点成立），附 6 项记录性修正（§F，均为数值/标签/披露级，不翻转任何裁定分支）。

## A. census 数值可从原始 trace 重算 — PASS

抽样 `formal_L128_fused_r1` 与 `formal_L512_two_pass_r2`（一 fused 一 two_pass、跨 L128/L512）：

| 量 | L128_fused_r1（EA 重算 / census） | L512_two_pass_r2（EA 重算 / census） |
|---|---|---|
| kernels；/step | 10776 / 10776；1347.0 | 10968 / 10968；1371.0 |
| total_exec_us | 497813.825 / 497813.825（精确一致） | 698220.359 / 698220.359（精确一致） |
| busy(kernel-window) | 0.102264 / 0.102263 | 0.137964 / 0.137964 |
| unattributed count/exec/frac | 408 / 38914.214 / 0.078170（一致） | 408 / 55336.007 / 0.079253（一致） |
| 各 stage n/step、exec、share、median | 6/6 stage 全部逐项一致（如 mlp 168/25904.0µs/0.416284/15.152µs） | 6/6 全部一致（如 mlp 0.453685、qkv 0.160114/med 738.941µs） |
| ratio raw | 0.404882 = per_run_ratios[0] | 0.551221 = per_run_ratios[1] |
| top-3 kernel | gemv2T 392/233797.798、cutlass128x2 192/67467.971、cutlass-relu 192/38092.633（精确一致） | 365794.246 / 102612.413 / 56963.552（精确一致） |

- window_us 微差 ≤37µs（相对 7.6ppm）：census 用 max(ts)+max(dur)−min(ts)，EA 用 max(ts+dur)−min(ts)，口径差不对任何裁定量生效。
- **聚合完整性**：4 config 的 ratio/kernels-per-step/mlp share/attributed/busy/h1 分支全部由 traces 段逐项重算精确复现，无两层间手工篡改。
- **TPOT 分母**：脚本 153.691/158.710/154.265/158.335 vs `e7_recomputed_stats.json` p50（153.69127/158.70970/154.26547/158.33549）逐项匹配（3 位舍入，≤5e-6 相对）✓。
- **分支稳健性**：8 份 per-run ratio 全部落 (0.25,0.75)（min 0.3990、max 0.5867），距两界 ≥0.149/0.163 → MIXED 落地不依赖均值化；但 r1:r2 差可达 15.3pp（fused L128 0.4049 vs 0.5579）——CUPTI 膨胀幅度 run 间不稳，per_run_ratios 已如实逐 run 披露、无 CI（12 采集非独立边界沿用）✓。
- **归组率**：config 均值 92.30-92.44%（"92.3%" ✓）；unattributed exec per-trace **7.29-7.93%**、config 均值 7.56-7.70%（"7.8%" 为单 trace 上沿，台账建议写区间）。408=51/step，未摊派 ✓。

## B. H1-H8 逐项裁定 vs 预注册规则 — 全部一致，无事后放宽

| # | 预注册规则 | 实测 | EA 裁定审计 |
|---|---|---|---|
| H1 | 原始 kernel-sum/TPOT：<25%/[25,75)/≥75% 三分支 | 0.4782/0.4814/0.4845/0.5503 → **4/4 MIXED_GPU_LAUNCH** | 落中分支**如实**；分支系 E14 运行前补注册且时序已披露（doc:37）；未用折减值、未动阈值 ✓。计数预测 400-600 → 实测 1347/1371，**被证伪且如实记录、不参与裁定**（doc:15 预授权该处理）✓ |
| H2 | 小核链：median<50µs、exec≪span | 336/step，median 9.4-11.7µs，exec 4.1-6.9% vs span 25.6-26.0% | 结构**确认**；但计数预测 120-200 亦被超出（336）——须与 H1 同等如实记录（修正 3） |
| H3 | GEMV+elementwise 链：exec<span | 264/step，median 8.3-9.9µs，exec 3.3-4.8% vs span 15.4-16.1% | 结构**确认**；计数预测 72-168 被超出（264）——同上须记录 |
| H4 | 同 H3 模式、o_proj 单核较大 | 336/step，median 8.96-11.12µs，exec 12.4-13.5% vs span 22.7-23.8% | **确认**；注：o_proj 大核为 CUTLASS GEMM（38.1ms 族）非 GEMV（修正 4 标签） |
| H5 | MLP=最大 GPU 计算消费者，45-47%，exec:span ~3.5× | exec share **42.5-45.2%**（最大 stage，领先第二名 qkv ~27pp），span 13.0-13.6% → 反差 3.1-3.5× | 实质**确认**；数值窗 45-47% → 42.5-45.2% 须作为"复核后修正值"记录，不得沿用旧窗 |
| H6 | gap ~38× | 38.52/39.78/38.66/39.68（按模式分母） | **确认** ✓（766.1MB/192GB/s=3.990ms floor 复算通过；192GB/s 已注明厂商理论峰值） |
| H7 | 未标记区 wall 剩余 >10%（E14c 结构性） | census 工件仅含 exec 口径 unattributed 7.3-7.9% | **支持但不作"确认"级**：墙级 E14c 未落在工件内；EA 补充结构复核（见 §C-注） |
| H8 | 非 recurrent stage count/exec 差 <5% | count 差 **0.0%**；exec share 绝对差 0.46pp(L128)/1.47pp(L512)；recurrent 168 vs 192/step（fused 单核 vs two_pass 双核，符合预期） | **确认**（EA 同读 count+exec 两字段，未只读布尔，落实 CA diff §8.1 移交项）✓ |

## C. "两级堵塞点"宣布 — 成立（按下列口径与标签）

- **(i) wall 级（注册 MIXED 语义内）**：launch/dispatch 份额 = 1−原始比值 → **≥45.0-52.2%（下界，CUPTI 膨胀使真实 launch 份额可能更高）**；GPU kernel-window busy 仅 **11.8-13.1%**（config 均值；副口径仅描述，**必须标注 kernel-window 口径**，非 profile-wall——后者 ~7.6%）。小核病理：**~1,200 kernels/step <50µs**（EA 实测 1208-1212；三条注册链合计 936/step，median ~9-12µs）。宣布措辞须保持"混合机制 + 下界"语义，**不得**写 LAUNCH_BOUND_CONFIRMED（那是 <25% 专属）。
- **(ii) GPU 计算级（注册"exec 排序取最大 stage"）**：MLP 42.5-45.2% 为最大计算消费者；**GEMV/GEMM 权重流家族（mlp+qkv+o/gate）= 75.0-77.6% GPU exec**；recurrent 仅 9.9-11.5%。top kernel 家族跨 8 traces 全部第一：BF16 gemv2T（392/trace，233.8-380.6ms）+ 两枚 CUTLASS GEMM（67.5-102.6ms / 38.1-59.4ms）✓。EA 交叉定位：gemv2T 392 = qkv 192 + mlp-up 192 + 1/step 落 unattributed（疑 lm_head，~4.3-6.4ms/step，占 unattributed exec 88-92%）；mlp 第二主力与 o_proj 均为 CUTLASS GEMM → 家族标签应为 **"GEMV/GEMM 权重流"**，非纯 GEMV。
- **H7 结构性补充（EA 重算，非 census 工件）**：6 标记 GPU span 覆盖 kernel window **77.7-79.9%** → 标记外墙 ~20-23%（>10%，方向支持 H7；仅结构性判断，profiler 失真口径，禁止作精确值）。unattributed exec 桶由单枚大 gemv2T/step + 小 memcpy 构成，**不得**描述为纯小核。

## D. 与 E13 一致性 — 自洽

- E14 recurrent exec share 9.9-11.5% × GPU-sum/TPOT 0.478-0.550 ≈ TPOT 的 4.2-6.3%（**原始值=上界**）；E13 记录 named-kernel ≈ two_pass TPOT 4.0-4.3%（EA 由 census 复核：L128 两 run 均 4.26%、L512 4.37%）——**口径差可解释**（E14 为 stage 口径，含 144/step 非命名核；E13 为命名核口径），且 E14 原始值上界略高与 CUPTI 膨胀方向一致 → **无矛盾**。recurrent span（E13：fused 18.6-18.8% / two_pass 20.7-20.8%）≫ exec 亦复证 E13 机制②"stage span 由 host-launch 节奏主导"。
- span 口径全线衔接：conv 25.6-26.0%、o_norm 22.7-23.8%、gate 15.4-16.1%、mlp 13.0-13.6% 与 E14 exec 反差方向全部吻合 ✓。

## E. 红线核验 — PASS

1. 无 speedup/TPOT/门槛宣称（JSON note 自declare + 摘要未越界）✓；roofline 仅先验算术。
2. **profile wall ≠ TPOT** 已贯彻：kernel-window/step 608.5-632.6ms ≈ TPOT 的 3.96-4.00×（EA 重算），全 profile wall ~5.3×（E13 口径）；busy 为 window 口径且 JSON 同步披露 window_us ✓。
3. 12 次采集非独立、无 bootstrap/CI：n_runs=2/config、per_run_ratios 逐 run 披露、r1:r2 差如实可见 ✓。
4. r3 排除已披露（行为上 4/4 排除）；`excluded` 字段仅点名 2/4 份理由 → 见修正 6。
5. E14 全程 CPU-only、输出为纯新增文件、trace/meta 只读、unattributed 未摊派 ✓（EA 复核同样只读）。

## F. 记录性修正（6 项，落 EXPERIMENT_LOG/后续台账时执行；不翻转任何裁定）

1. **qkv 区间 14.7-15.9%**（two_pass L128 = 14.74%，低于宣称下沿 15.0%）。
2. **o/gate 16.5-17.8%**（宣称 "~17-21%" 上沿偏高 ~3pp）；家族合计 **75.0-77.6%**（"≈75%" 属保守方向可用）。
3. **H2 计数预测 120-200（实测 336）、H3 72-168（实测 264）被超出**——须与 H1 的 400-600 同等如实记录为"被检验的预测、已修正"，不得只记录 H1。
4. **H5 数值窗修正 45-47% → 42.5-45.2%**（实质主张不变）；MLP 双主力核 = 一枚 gemv2T GEMV + 一枚 CUTLASS GEMM、o_proj 为 CUTLASS GEMM → 家族标签 "GEMV/GEMM 权重流"。
5. **H7 降格为"结构性支持"**：census 工件未含 E14c 墙级核算；exec 口径 unattributed 7.3-7.9%（config 均值 7.6-7.7%），且桶内 exec 主体为单枚大 gemv2T/step（疑 lm_head），不得描述为纯小核；墙级数字（标记外 ~20-23%）须标注"EA 结构性重算、非 census 工件"。
6. **r3 统一排除规则补写**：4/4 全排除，2 份有已知 confound（L128 two_pass CUPTI ~10×、L512 fused 时钟 ~1.7×），另 2 份按对称规则一并排除。

## G. 永久边界（不变）

算子 1.809× 与模型 1.03× 并列；系统 FAIL/NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结；质量非劣未证；LAMBADA/RULER 未评测；已读全文=0；T4/T5/T6 未触碰；E14 零 GPU 采样、零 kernel/model 改动；计数预测记为"已修正"而非放宽；两级堵塞点为结构性归因，**不构成任何加速宣称**；后续任何优化实验（含 GPU microbench / CUDA Graph 类）另走五角色闭环。

## 结论

**E14_VERDICT_STAND**——两级堵塞点按注册口径成立：(i) wall 级混合机制，host launch/dispatch ≥45.0-52.2%（下界）、GPU busy ~12%（kernel-window 副口径）、~1,200 小核/step；(ii) GPU 计算级 GEMV/GEMM 权重流家族 75.0-77.6%（MLP 42.5-45.2% 最大）、recurrent 仅 9.9-11.5%。H1-H8 无一被事后放宽；§F 6 项为台账记录性修正，交由 DA/Plan 步落实，EA 在落账时复核。
