# 模型/算法真实堵塞点：假设登记与判别实验设计（已获项目所有者授权）

> 授权：项目所有者 2026-11-30 指示——"针对该模型和算法的堵塞点，自己提出 5-10 个假设并分析……发现真实堵塞点后，在得到 ACL 级别的结果之前不要停止……严禁等我审批"。
> 范围：假设提出 → 判别实验 → 真实堵塞点裁定 → T7 收口材料。**首轮判别全部为 CPU 只读分析**（复用正式 T3 已产出的 12 份 Chrome trace，每份 ~28MB、2.3 万事件，含 kernel 级事件与 record_function 阶段标记）；若需补充 GPU 实验，另行按五角色闭环申请执行（所有者已授权连续运行，但每次 GPU run 仍走 CA→RM→EA→DA→Plan）。
> 已确立的背景（E13）：recurrent kernel 仅占 TPOT ~4-5.7%，其优化上限 1.04-1.06×——它**不是**堵塞点。真正的问题：decode 的 154ms/token 到底堵在哪里。

## 0. 关键先验算术（roofline 差距）

E4 模型 383.05M 参数，BF16 权重 → 每 token decode 单次前向需读全部权重 ≈ **766 MB/token**。RTX 3050 Ti Laptop 显存带宽 ≈ 192 GB/s（GDDR6 128-bit）。带宽下界 ≈ **4.0 ms/token**。而 E7 实测 TPOT ≈ **153.7-154.3 ms/token**。**偏离 memory-bound roofline 约 38×**。这本身就排除了"任何单一 GPU 计算阶段是根本堵塞点"的强假设——除非 GPU 大部分时间根本没在算（launch-bound）。

## 1. 八个可证伪假设

| # | 假设 | 可证伪预测（若真则应观测到） | 判别证据来源 |
|---|---|---|---|
| H1 | **decode 是 host-launch/dispatch-bound**：wall 由每 token 数百个小核的 CPU 侧调度主导，GPU 大部分时间空闲 | 每 token kernel 总执行时长与 TPOT 之比（原始值口径）：**<25% → 强 launch-bound；25-75% → 混合（GPU 执行与调度各占可观）；≥75% → GPU 主导**。每 token kernel 数为描述性观测（预测 400-600，如实测更高则如实记录预测被修正，不参与裁定） | E14a kernel census（既有 trace） |
| H2 | **short_convolution 是小核链**：span 占比 25.6-26.0% 但由 broadcast-mul、sum、silu、split 等多个 elementwise 小核构成 | 该 stage 每 step kernel 数 ~120-200（24 层×5-8 个），单核中位时长 <50µs；其 kernel-exec 占比 ≪ span 占比 | E14a |
| H3 | **gate_projection 是 GEMV+elementwise 链**：gate_proj GEMV + softplus + sigmoid + 小切片 | kernel 数/step ~72-168，exec 占比 < span 占比 | E14a |
| H4 | **output_norm_projection 是归一化+GEMV 小核链**：o_norm（RMSNorm 变体）+ gate_out + o_proj | 同 H3 模式；o_proj GEMV 单核较大 | E14a |
| H5 | **MLP 是最大真实 GPU 计算消费者**：2816 维 FFN 的两次 GEMV 占 kernel-exec 45-47%，但 span 仅 13% | mlp 每 step 2×24 GEMV 为主力核；exec:span 反差 ~3.5× | E14a（EA 已有初值，本轮独立复核） |
| H6 | **整体远离带宽 roofline**：非 bandwidth/compute-bound，与 H1 同向 | 766MB/192GBps≈4ms vs TPOT 154ms → gap ~38×；trace kernel-sum 佐证 | E14b 纯算术 |
| H7 | **未标记区域（embedding、lm_head、残差加、Python 循环、非 stage aten op）占可观 wall** | 总 wall − 6 marker span − host gap 剩余 >10% | E14c |
| H8 | **堵塞点与 kernel 选择无关（mode-independent）**：fused/two_pass 在所有非 recurrent stage 的 kernel 数与时长一致 | 逐 stage fused vs two_pass kernel count/exec 差异 <5% | E14a 双模式对照 |

## 2. 判别实验（E14，CPU 只读）

- **E14a kernel census**：解析 `formal_L{128,512}_{fused,two_pass}_r{1,2}`（8 份 trace，**含 r2 复本以披露 run 间一致性**；r3 全部排除——L128 two_pass r3 CUPTI 污染、L512 fused r3 时钟 confound）。**阶段归组锚**：trace 内阶段标记事件为 `cat='user_annotation'`（CPU 侧）与 `cat='gpu_user_annotation'`（GPU 侧，各 192 条/8 步），**不是** `cpu_op`（后者仅含 aten:: 算子）；kernel 事件按 **pid/tid 分轨**归入时间上覆盖它的 gpu_user_annotation 区间，防双计；无法归组的 kernel 计入 `unattributed`，不硬拆（探针实测归组率 92.2%，E14 须自行复算并披露）。输出：每 stage 的 kernel 数/step、总 exec µs/step、单核中位/p90；全 trace kernel 总时长/step、**kernel-sum/TPOT 原始值**（主裁定口径）、profile-wall busy fraction（副口径，仅描述）、每 token kernel 总数、top-20 kernel 名录、fused vs two_pass 逐 stage 对照。输出 `results/end_to_end/e14_kernel_census.json`。
- **E14b roofline**：由 config（383,053,590 参数、BF16=766.1MB/token）+ 带宽 192GB/s + E7 TPOT（按模式标注分母）计算 gap ≈38.5×；写死数据来源，不引入未测参数。
- **E14c 未标记区核算**：window wall − 6 marker span − host gap，标注口径（profiler 失真 ~5.3×，故只作结构性判断不作精确值）。
- **口径预注册（不可事后改）**：H1 主裁定用 **原始 kernel-sum/TPOT**（不折减）；CUPTI 对核时长的膨胀（E13 已证存在）意味着该比值是 **GPU 份额的上界、launch 份额的下界**——若原始比值落入混合区，结论只能写"混合，且偏向 launch 的可能性无法排除"，不得写折减值来强行支持 H1。

## 3. 裁定规则（预先注册；含中间分支）

- **三分支裁定（原始 kernel-sum/TPOT）**：
  - `< 25%` → `LAUNCH_BOUND_CONFIRMED`：根本堵塞机制为 host 调度/launch；
  - `25% – 75%` → `MIXED_GPU_LAUNCH`：GPU 执行与 host 调度各占可观份额；**GPU 侧堵塞点按 exec 排序取最大 stage**（当前候选 MLP），launch 份额为 1−比值（下界，因原始值为上界）；同时明示 CUPTI 膨胀使真实 GPU 份额可能更低、即 launch 份额可能更高；
  - `≥ 75%` → `GPU_DOMINATED`：堵塞点为 GPU 内部，按 exec 排序，且需设计补充 GPU microbench（新闭环）。
- 注册时序披露：中间分支系 CA 只读可行性探针（数字不可引用为 E14 结果）提示比值可能落在原两分支之间后、**在 E14 正式测量前**补注册，分支为对称三分而非按结果定向。
- H2-H4 成立 = 对小核链结构的细化注脚；H5 成立 = "最大 GPU 计算消费者"注脚；H6/H7/H8 = 佐证；H8 双模式一致性阈值 <5%（非 recurrent stage）。
- **不做** speedup/TPOT/门槛宣称；不改 kernel/model；12 次采集与 E7 样本口径边界沿用 E13。

## 4. 五角色闭环安排

CA 方案审查 → 实现 `analyze_formal_traces.py`（新增纯 CPU 脚本）+ 逻辑测试 → CA diff → 运行 E14 → EA 结果审计 → RM（CPU-only 轮：确认无 GPU/资源风险）→ DA → Plan → E14 落 EXPERIMENT_LOG + RESEARCH_STATUS + 提交。

## 5. 边界

算子 1.809× 与模型 1.03× 并列；系统 FAIL/NO-GO；Stage7/8；E2/E8 冻结；质量非劣未证；LAMBADA/RULER 未评测；已读全文=0。本文档不宣称任何新加速。

## 终裁（2026-11-30，追加节；预注册原文未改动）

| # | 终裁 | 证据指针 |
|---|---|---|
| H1 | **PARTIAL**：落入预注册中分支 `MIXED_GPU_LAUNCH`（0.4782-0.5503）；launch 份额 ≥45.0-52.2% 为下界；kernel 数预测 400-600 证伪（实测 1,347/1,371 per step），如实记录 | `e14_kernel_census.json` configs.h1_branch |
| H2 | **CONFIRMED**：conv 336 kernels/step、median 8.7-11.7µs、exec 4.8-5.9% ≪ span 25.6-26.0%；计数预测 120-200 被超出 | 同上 stages.short_convolution |
| H3 | **CONFIRMED**：gate 264/step、median ~8.7-9.8µs、exec 3.6-4.3%；计数预测 72-168 被超出 | 同上 |
| H4 | **CONFIRMED**：output_norm 336/step、exec 12.9-13.5% vs span ~23% | 同上 |
| H5 | **CONFIRMED（附修正）**：MLP 42.5-45.2% 最大 GPU 计算消费者；家族标签 **GEMV/GEMM**（原窗 45-47% 修正） | 同上 + `reviews/ea_e14_results.md` §F④ |
| H6 | **CONFIRMED**：roofline gap 38.5-39.8× | 同上 configs.roofline |
| H7 | **PARTIAL 降格结构性**：6 标记 span 覆盖 window 77.7-79.9%；unattributed 7.8% exec 主体为单枚大 gemv2T/step（疑 lm_head） | `reviews/ea_e14_results.md` §F⑤ |
| H8 | **CONFIRMED**：非 recurrent stage kernel count 0.0% 差异；recurrent 168 vs 192（fused 单核 vs two_pass 双核） | e14 h8_mode_consistency |
