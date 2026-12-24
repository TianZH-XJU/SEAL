# DA 主线裁定 — E14 堵塞点假设判别轮（kernel census，纯 CPU）四角色复核后主线裁定

> 审计人：Mainline Deviation Auditor（DA）。日期：2026-11-30（UTC+08:00）。
> 对象：EA `reviews/ea_e14_results.md`（`E14_VERDICT_STAND` + §F 六项记录性修正）、CA 方案 `reviews/ca_e14_plan.md`（PLAN PASS，r2 复审闭环）、CA diff `reviews/ca_e14_diff.md`（DIFF PASS）、RM `reviews/rm_e14.md`（PASS）；`results/end_to_end/e14_kernel_census.json`、`BOTTLENECK_HYPOTHESES.md`（预注册）、`checkpoints/seal_48h_checkpoint.json`（尚无 E14 条目）、`EXPERIMENT_LOG.md`（末条 E13）、`reviews/plan_supervisor_init.md` §49（E13 已收口签）、`reviews/plan_next_steps.md`（OPT-1/OPT-2 先例）；git status（HEAD `8065314`，E14 链全为新增/untracked，唯一 tracked 改动 = 测试 +54 行纯追加）。
> 方法：只读 + **DA 独立抽验**（对 census JSON 4 config 聚合层自行重算 launch 下界/busy/kernels-per-step/家族 share/roofline，非转抄 EA）；未运行 GPU；**本文件为唯一写入**，未改源码/数据/其他报告。
> 职权边界：DA 不授权任何新实验；§1.2 对 GPU 后续的判定属裁定建议，执行须另行五角色闭环 + 既有授权纪律。

---

## 0. 裁定速览

**CONTINUE**（进入零 GPU 收口链：E14 落账 → 假设登记表终裁 → T7/ACL 升级，不开任何新实验）。两级堵塞点按 EA 修正口径**宣布成立**；EA §F 六项修正为落账**硬前置**；GPU 后续（launch-gap 直测、GEMV 权重流 microbench）判**增强非必需**，若做须完整五角色闭环。

---

## 1. 逐问题裁定

### 1.1 两级堵塞点可否宣布；EA 六项修正是否硬前置 — **可宣布；六项 = 硬前置**

- **DA 独立抽验**（census JSON 聚合层重算，4 config）：launch/dispatch 下界 = 1−raw 比值 → 51.9/52.2/45.0/51.6%（区间 **45.0–52.2%** ✓）；busy（kernel-window 口径）11.8/12.8/13.1/11.9% ✓；kernels/step 1347/1371 ✓（三条注册链 336+336+264=936/step ✓）；MLP 42.9/42.5/45.2/43.8%（**42.5–45.2%** ✓）；qkv 15.0/14.7/15.9/15.3%（**14.7–15.9%** ✓）；o/gate 17.8/17.8/16.5/16.9%（**16.5–17.8%** ✓）；家族合计 75.7/75.0/77.6/76.0%（**75.0–77.6%** ✓）；recurrent 10.6/11.5/9.9/11.3%（**9.9–11.5%** ✓）；roofline 38.5/39.8/38.7/39.7×（**38.5–39.8×** ✓）；`h1_branch=MIXED_GPU_LAUNCH` 且 `registered_rule` 原文含"CUPTI 上界"语义 ✓——与 EA §A/§C 及主循环宣称逐项一致。
- **裁定：可以宣布**，措辞锁定 EA 修正口径：(i) wall 级 = **混合机制 + 下界语义**（launch/dispatch ≥45.0–52.2%，CUPTI 膨胀使真实值可能更高；busy ~12% 必须带 "kernel-window" 口径标签，禁混写 profile-wall ~7.6%；~1,200 小核/step，EA 实测 1208-1212）；**禁写 `LAUNCH_BOUND_CONFIRMED`**（<25% 专属）。(ii) GPU 计算级 = **"GEMV/GEMM 权重流家族"** 75.0–77.6%（MLP 42.5–45.2% 为最大计算消费者）；禁用旧窗 45–47%、禁称"纯 GEMV"（第二主力与 o_proj 为 CUTLASS GEMM）。
- **EA §F 六项 = 落账硬前置**（先例：DA formal §1.4 对 EA §7 修正口径的同等处置）：任何 E14 收口文本（EXPERIMENT_LOG/RESEARCH_STATUS/假设登记表终裁/T7/ACL）未落六项即构成偏离。其中 **F③ 必须显式执行**：H2（120-200→336）、H3（72-168→264）计数预测证伪须与 H1（400-600→1347/1371）**同等如实记录**为"被检验的预测、已修正"，禁只记 H1。

### 1.2 主线下一步（"ACL 级别结果才许停"读法）— **(a) 零 GPU 收口链为主线；(b) GPU 后续判增强非必需**

- **机制证据链已闭环**：E13 三层稀释 + Amdahl 绝对锚点（回答"1.809×→1.03×"）+ E14 两级堵塞点（回答"154ms/token 堵在哪里"）。论文主叙事——"局部 kernel 加速不必然传递为模型级 decode 加速，传递边界可定量封顶；decode 由 mode-independent 的 wall 级 launch/混合机制 + GPU 级 GEMV/GEMM 权重流两级主导，recurrent 仅 9.9–11.5%（与 E13 TPOT 4-5.7% 自洽）"——**当前证据已足够支撑**，两级口径与 E13 span/exec 反差方向全部衔接（EA §D 复核 + DA 抽验一致）。
- **(b) 两项 GPU 候补判非必需**：launch-gap 无插桩直测只能把"下界"升级为点值（注册 MIXED 语义已诚实含"launch 可能更高"）；GEMV 权重流 microbench 只解答 in-situ 慢 2-3× 的成因归属（E13 已证存在该现象）。二者属 reviewer-proofing 增强，与既有 OPT-1（T4 paired TPOT）/OPT-2（mlp 反差 microbench）**同级旁挂**（登记为 OPT-3/OPT-4，须新闭环），不阻断收口。**"ACL 级结果"的剩余硬缺口在泛化性（#6）、全文文献（#8）、写作（#10）**（`ACL_PAPER_GAP_ANALYSIS.md` §2 口径），不在机制精度——故主线下一步 = (a)，其后转论文路径 CPU 工作（文献/图表/写作/artifact 打包），全部被"不要停"覆盖。
- **(a) 链 DA 排序**：① E14 落 `EXPERIMENT_LOG.md`（两级堵塞点 + EA §F 六项 + r3 统一排除规则）→ ② `RESEARCH_STATUS.md`（§5.3 补 E14、§6 假设表落定、§7 任务状态加 E14 行）→ ③ `BOTTLENECK_HYPOTHESES.md` 假设登记表**终裁追加节**（见下）→ ④ `ACL_PAPER_GAP_ANALYSIS.md` 再闭环（#2 机制证据补两级堵塞点强注、统计口径行更新）→ ⑤ checkpoint/PS 追加签/Issue 同步 + 提交固定基线 → ⑥ T7 收口材料升级为**含两级堵塞点的 `NEGATIVE_RESULT_WITH_MECHANISM` 候选**。
- **H1–H8 终裁标签**（按预注册规则，无一项被事后放宽）：H1 **PARTIAL**（4/4 落 MIXED 分支如实；强 launch-bound 判据未达；计数预测证伪已修正）；H2 **CONFIRMED**（结构：median 9.4-11.7µs、exec 4.1-6.9% ≪ span 25.6-26.0%；计数修正 336）；H3 **CONFIRMED**（264，计数修正）；H4 **CONFIRMED**（标签修正：o_proj 大核为 CUTLASS GEMM 非 GEMV）；H5 **CONFIRMED**（数值窗修正 45-47%→42.5-45.2%；家族标签 "GEMV/GEMM 权重流"）；H6 **CONFIRMED**（38.5-39.8×，带宽注明厂商理论峰值）；H7 **PARTIAL（降格结构性支持**：墙级标记外 ~20-23% 须标注"EA 结构性重算、非 census 工件"；unattributed 7.3-7.9% 的 exec 主体为单枚大 gemv2T/step 疑 lm_head，禁描述为纯小核）；H8 **CONFIRMED**（count 差 0.0%、exec 差 0.46pp/1.47pp <5%，EA 已同读 count+exec 两字段）。无假设整体 FALSIFIED；H1/H2/H3 的**计数预测**证伪须逐项留痕。

### 1.3 偏离检查 — **四项风险核验均无偏离**

1. **census 未被当 TPOT/speedup**：JSON note 自declare + EA §E.1/2 复核；busy 全部带 kernel-window 口径、window_us 同步披露；roofline 仅先验算术 ✓。
2. **CUPTI 上界语义在位**：EA §C 措辞锁定"下界/混合/可能更高"；无折减值参与裁定（CA diff §6 复核 + DA 读 `registered_rule` 原文）✓。
3. **H1 计数证伪未被掩盖**：EA §B 行内 + §F③ 如实记录"被证伪且不参与裁定"（doc:15 预授权），并扩至 H2/H3 ✓——落账时禁倒退为"预测正确"。
4. **外部 `D:\ccar-lab\acl_root` python 进程**：RM §1 已取证为外部工作区（ccar-lab ACL 论文、自declare CPU FP32、与本仓无路径/产物关联、GPU 零占用、"e14"系另库同名巧合）——**正确未计入本仓工作** ✓。补充禁止：本仓任何报告/台账/论文材料禁引用该工作区产物；后续监控见同名进程一律按外部处理。

### 1.4 授权边界 — **(a) 覆盖；(b) 不因"不要停"自动获得，须新闭环**

- 所有者 P0（2026-11-30，`BOTTLENECK_HYPOTHESES.md:3`）范围 = "假设提出 → 判别实验 → 真实堵塞点裁定 → T7 收口材料"，且"发现真实堵塞点后，在得到 ACL 级别的结果之前不要停止……严禁等我审批"。
- **(a) 收口链全覆盖**：E14 落账/登记表终裁/ACL 再闭环/台账/Issue/提交/T7 材料全部为零 GPU 文档步，属授权范围第 4 步的自然延伸（§49.3 同类流程内先例）；"不要停"同时覆盖其后论文路径的 CPU 工作（全文文献、图表、写作、artifact 打包）——这些不做完不停，符合所有者指令。
- **(b) GPU 后续不自动授权**：doc:4 明文"若需补充 GPU 实验，另行按五角色闭环申请执行"。本轮 DA 判两项 GPU 候补**非必需**；**即使未来任一角色判必需**，也必须走完整五角色链（CA 方案 → 实现/CA diff → 运行 → EA → RM → DA → Plan）+ GPU 前置条款（RM §6 待命项：exit 直捕、3600MiB 上限、预警/超时纪律），禁借"严禁等我审批"扩权（DA formal §1.2 先例重申）。

### 1.5 永久边界 + r3 台账补写 — **全部保持**

- 永久边界不变：算子 **1.809×** 与模型 **1.03×**（1.032653×/1.026383×）并列；系统门槛 FAIL/**NO-GO**；Stage7=`BLOCKED_BY_ENV`、Stage8=`CLOSED_NO_GO`；E2/E8 冻结（RM 本轮 21/21 SHA256 复核）；质量非劣未证；LAMBADA/RULER 未评测；已读全文=0；12 次采集非独立样本、无 bootstrap/CI；profile wall ≠ TPOT；**两级堵塞点为结构性归因，不构成任何加速宣称**。
- **r3 排除规则补写（EA §F⑥）**：E14 落账文本必须写明 r3 **4/4 全部排除**——2 份已知 confound（L128_two_pass_r3 CUPTI ~10×、L512_fused_r3 时钟 ~1.7×），另 2 份（L128_fused_r3、L512_two_pass_r3）按对称规则一并排除；同时补正 census JSON `excluded` 字段只点名 2/4 份理由的披露瑕疵。

---

## 2. 结论

**CONTINUE** — E14 四角色闭环（CA 方案 PASS / CA diff PASS / EA `E14_VERDICT_STAND` / RM PASS）+ DA 本裁定齐备，主线进入零 GPU 收口链。下一任务指针（按序，均明确到文件）：

1. **Plan 第五角色**出 E14 收口计划（新报告，沿用 `plan_*` 命名惯例，如 `reviews/plan_e14_closure.md`）；
2. 首个落账写入 = **`EXPERIMENT_LOG.md` 新增 E14 条目**（两级堵塞点口径 + EA §F 六项修正 + r3 统一排除规则）；
3. `RESEARCH_STATUS.md`（§5.3/§6/§7）与 `BOTTLENECK_HYPOTHESES.md`（**只许追加时戳标记的终裁节**，禁改预注册规则/预测原文）；
4. `ACL_PAPER_GAP_ANALYSIS.md` 再闭环 → `checkpoints/seal_48h_checkpoint.json`/PS 追加签/Issue 同步 → 提交固定基线 → T7 材料升级为含两级堵塞点的 `NEGATIVE_RESULT_WITH_MECHANISM` 候选。

**禁止清单**：① 任何 GPU 运行（launch-gap 无插桩直测、GEMV/GEMM microbench、T4/T5b/T6、CUDA Graph、质量评测）——须新五角色闭环；② 写 `LAUNCH_BOUND_CONFIRMED`、折减值、无口径标签的 busy、H7 墙级 ~20-23% 当 census 工件精确值；③ 用旧窗 45–47%、"纯 GEMV"、qkv "≥15.0"、o/gate "~17-21%"；④ 掩盖 H1/H2/H3 计数预测证伪或只记 H1；⑤ 把 census/12 采集当 TPOT/speedup/bootstrap/CI 样本；⑥ 修改 `BOTTLENECK_HYPOTHESES.md` 预注册原文（终裁只许追加节）；⑦ 把 `D:\ccar-lab\acl_root` 进程/产物当作本仓工作或引用；⑧ unattributed 摊派进 6 stage、把 unattributed 主体（疑 lm_head 单枚大 gemv2T）写成纯小核；⑨ 触碰冻结产物/Gate A/E13 原始数据/kernel/model/state、解禁 E2/E8/框架；⑩ 任何 speedup/门槛翻转/NLP 贡献宣称；DA 之外代行本裁定。

报告路径：`reviews/da_e14_verdict.md`。
