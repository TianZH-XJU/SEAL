# CA 审计报告 — PAPER_DRAFT.md v0.1（HEAD c2e9ecd）

> 审计人：Code Auditor（CA）。日期：2026-11-30。对象：`PAPER_DRAFT.md` v0.1（HEAD `c2e9ecd`，工作树干净，已核验）。
> 方法：只读取证。逐项对账源：`EXPERIMENT_LOG.md` E3–E14、`reviews/ea_formal_results.md`（E13 §7 修正口径）、`reviews/ea_e14_results.md`（终裁+§F 六修正）、`reviews/da_literature_verdict.md` §1.3 八条红线、`BOTTLENECK_HYPOTHESES.md`（预注册+终裁节）、`T7_CLOSURE_MATERIAL.md`、`reviews/plan_paper_draft.md`（Plan 规格）、`results/end_to_end/e14_kernel_census.json`、`e7_recomputed_stats.json`、`formal_t3_summary.json`、`DATA_CONTRACT_FIELDS.md`、`RELATED_WORK.md`、`LITERATURE_FULLTEXT_NOTES.md`、census JSON 逐 config 复算（ratio/kernels-per-step/busy/stage exec share/roofline）。
> 本文件为唯一写入；未改源码/数据/其他报告，未运行 GPU。

---

## 0. 结论速览

**CHANGES_REQUIRED**。草稿整体质量合格：~60 项数值逐项对账后除下列必修项外全部与裁定产物一致；无 speedup/门槛宣称；1.809× 与 1.03× 四处并列；无越界新数值/新实验。但存在 **11 项必修**：其中 3 项实质性（L71 机制段违 EA §7 必改与红线 #4/#5、r3 排除份数写错、1.027 应为 1.026），其余为红线强制披露缺失与 Plan 规格缺件。全部为定点编辑，无需重写。

---

## 1. 数值忠实逐项对账（抽全量核验）

### 1.1 一致项（PASS，源指针省略处均见 EXPERIMENT_LOG E13/E14 行）

| 草稿值 | 源 | 判定 |
|---|---|---|
| 1.809×（L8/14/20/22/27/65/83） | E6 bv16/w8 56.320µs vs E5 101.888µs | ✓ |
| 模型 1.032653×(L128)/1.026383×(L512)，n=5 相关披露（L22/47/77） | E7 + `e7_recomputed_stats.json`（1.0326526851/1.0263832374） | ✓ |
| p90 speedups 0.987-1.054 "straddle 1.0"（L77） | 0.9865281/1.0538518 → 三位舍入 0.987/1.054；E7"方向不一致" | ✓ |
| kernel 4.0-4.3% TPOT（L14/27/64/83） | E13"recurrent 命名核 ≈ two_pass TPOT 4.0-4.3%" | ✓ |
| Amdahl 1.018-1.026× / 1.041-1.060×（L14/27/65/75/83） | EA §2.5（named 1.018-1.019 ∪ in-window 1.024-1.026；named 1.041-1.044 ∪ in-window 1.055-1.060） | ✓（但派生口径不全，见必修 #2） |
| in-situ 0.77-1.34× 符号不稳、比隔离慢 2-3×（L63） | EA §2.4；E13 机制①（"2-3×"为 EA/E13 台账原词） | ✓ |
| launch ≥45.0-52.2% 下界、busy 11.8-13.1%、1,347/1,371 kernels/step、三链 936（336+336+264）、median 8.7-11.7µs（L55） | E14 台账+census JSON（busy 0.1176-0.1310；kps 1347/1371） | ✓ |
| GEMV/GEMM 75.0-77.6%；MLP 42.5-45.2%；qkv 14.7-15.9%；o/gate 16.5-17.8%；recurrent 9.9-11.5%（L56） | E14 + EA §F①②④ | ✓ |
| T3 双口径六阶段（L67：conv 25.6-26.0/4.8-5.9；onorm 22.7-23.8/12.9-13.5；gate 15.4-16.1/3.6-4.3；MLP 13.0-13.6/42.5-45.2；qkv 2.0-2.4/14.7-15.9；rec 18.6-20.8/9.9-11.5） | E13 span 表 + E14 exec（census JSON 复算吻合） | ✓ 全部 |
| roofline 766.1MB/token、3.99ms、gap 38.5-39.8×（L57） | E14（766.1MB=766,107,180B；JSON floor 3.9901ms；gap 38.52-39.78） | ✓（TPOT 区间张力见必修 #6） |
| H1-H8 终裁（L69：H1 PARTIAL/MIXED 0.4782-0.5503；400-600→1,347/1,371；H5 GEMV/GEMM 标签；H6；H7 PARTIAL-structural 77.7-79.9%；H8 0.0%） | `BOTTLENECK_HYPOTHESES.md` 终裁节 + E14（census JSON ratio 0.4782/0.4814/0.4845/0.5503） | ✓（H2/H3 计数证伪缺数字，见必修 #8） |
| 模型卡 24 层/1024/8 heads/d=128/E=4/FFN 2816 = 源论文 400M 配置（L47） | FT-1 §3.1（400M=24/1024/8/128 即 E4 checkpoint）+ BOTTLENECK H5"2816 维 FFN" | ✓ |
| FLA grep=0、CuTe SM90+、state 6→4MiB、launch 2→1、0 spills、oracle correctness（L18/20） | RELATED_WORK §3、ACL 差距 L15/L20 | ✓ |
| CUPTI 上界/下界语义、§3 六标签+host gap、sidecar（full-vocab logits/逐层 state hash/finite）、exit 直捕、innermost 归组、unattributed 不摊派（L41/43） | E13/E14、DATA_CONTRACT §4 | ✓ |
| Kimi 6.3×@1M（server/vLLM、4K 重合、KV-cache 消除非逐步计算、无阶段归因）；KLA 2.1×@32K（FLA 栈、系数级改动、无归因）（L33） | FT-3/FT-5 定位句 | ✓ |
| p50 56.3us vs 101.9us（L20） | 56.320/101.888 舍入 | ✓（建议补全精度，见建议 #2） |
| "likely lm_head"（L69）措辞留疑 | EA"疑 lm_head" | ✓ 诚实 |

### 1.2 不一致项（必修）

见 §2；每项均给出裁定产物原文依据。

---

## 2. 必修清单（11 项，行级定位）

1. **[实质] L71 机制段三处口径错误（违 DA 红线 #4/#5 与 EA §7 必改）**：
   - "(i) ~12% of its own stage's span" —— 12% 是**按 1.809× 假设反解的上界拟合值**，非实测；实测命名核占 stage span 仅 **5-11%**（EA §2.4：fused 5.2-8.5%、two_pass 6-11%）。EA §7-1 [必改]明令"把'核切片占 stage ~12%'改为'核仅占 stage span ~5-11%，span 差由发射节奏主导（12% 是反解上界）'"；E13 台账机制②同口径。
   - "(ii) ~20% of stage device time" —— ~20% 的唯一裁定来源是 **span 口径 18.6-20.8%**（wall-span），写成"device time"即"单引 span 当计算占比"，正是红线 #4 禁止项；recurrent 的 GPU exec 份额是 **9.9-11.5%**（E14）。
   - "(iii) ~4-5% of TPOT" —— 裁定值为双口径 **4.0-4.3%（named）/ 5.2-5.7%（in-window）**（E13 台账），"~4-5"截断了 5.7。
   - 整段应按 EA §7 修正版三层稀释重写（并顺带补 stage 级优势，见 #2）。
2. **[实质] DA 红线 #5 强制口径三缺**：(a) 全文无 **stage 级 fused 优势 raw 1.06-1.09× / conv 归一化 1.11-1.15×（上界 ~1.15×）**（E13 台账"阶段级 fused 优势"行、红线 #5"归一化上界 ~1.15×"）——T2 表也无此行；(b) 所有 Amdahl 推导点（L14/27/65/83）只引 named 4.0-4.3%，**缺 in-window 5.2-5.7%**，导致 1.026/1.060 带上沿从所述份额不可推导；(c) T2 缺"**被拒绝的朴素假设**"行（`formal_t3_summary.json` `amdahl_predicted_fused_speedup` = **1.1026/1.1022**，红线 #1 与 Plan T2 均要求其以此身份出现）。
3. **[实质] r3 排除份数写错（L47、L77）**：草稿"one CUPTI-contaminated, one clock-confounded"=2 份；裁定规则为 **r3 4/4 统一排除**——2 份具名 confound（L128 two_pass CUPTI ~10× 核时污染、L512 fused ~1.7× 时钟 confound）+ **另 2 份按对称规则一并排除**（E14 台账 L198；EA §F-6）。改为"all four r3 acquisitions excluded: two for disclosed confounds (CUPTI ~10× kernel-timing inflation; ~1.7× uniform clock slowdown), two by the pre-registered symmetric-exclusion rule"。
4. **[数值] "observed 1.027-1.033x"（L14、L65）→ 1.026-1.033×**：E7 L512=1.026383，三位舍入=1.026；EA §0、E13 台账、T7 §1 全部记作"1.026-1.033×"。"1.027"不匹配任何裁定文本。
5. **[数值] "Profiler wall ~4-5x"（L47、L77）匹配不上任一裁定值**：全 profile wall ≈ **5.34×** TPOT（EA §2.6；E13 台账"失真 ~5.3×"）；kernel-window ≈ **3.96-4.00×**（EA e14 §E-2）。"~4-5x"两头不靠且低估 wall 失真。两处均改为双口径并标 label。
6. **[结构+红线 #7] T5 roofline 表缺失（L57 现为 T1 内一行）**：Plan §2"必备图表清单"强制五表，T5 行含 **带宽 192GB/s=厂商理论峰值（未实测）**（census JSON `bandwidth_note` 原文"vendor spec; not measured"；红线 #7 强制）——该 caveat 目前全文**零出现**；且 T5 要求列全四个 TPOT p50 **153.69/154.27/158.34/158.71 ms**（`e7_recomputed_stats.json`），顺带消除 L57"TPOT 153.7-158.3 ms"与 gap 上沿 39.8（=158.71/3.99）的内部张力（该张力承袭自 E14 台账原文，但 Plan T5 规格即为其修正路径）。
7. **[红线 #7] L33 GDN-2 引用缺目录级确认 caveat**：FT-6 为**附录目录级确认**（LITERATURE_FULLTEXT_NOTES："目录级确认；本次未逐字核读两节内容，如实标注"）；红线 #7 明令"引用其结论须先补读两节全文"或在局限披露。在 L33 或 §6 加"confirmed at appendix-directory level; the two sections have not been read in full"。
8. **[红线/EA §F-3] L69 H2/H3 计数证伪须同等如实记录数字**：草稿只给 H1 的"400-600→1,347/1,371"，H2-H4 合并一句"count predictions exceeded, recorded"。EA §F-3 明令与 H1 同等记录：**H2 预测 120-200 → 实测 336；H3 预测 72-168 → 实测 264**（Plan §1.2 §5 同要求三处数字）。顺带补 H5 修正溯源（原窗 45-47% → 复核修正 42.5-45.2%，Plan T4 行规格）。
9. **[结构] §1 缺"预注册 1.2× go/no-go 门槛 FAIL/NO-GO"背景句**：Plan §1.2 §1 强制要素（"作背景，非宣称"；T7 §8"1.2× 未达"）。现全文仅在 L75 以否定式提到 1.2×。补一句即可（§7 亦宜呼应"gate FAIL/NO-GO maintained"）。
10. **[语言] L67 "dual口径"**：英文稿残留中文词。改"dual measurement bases / dual reporting bases"。
11. **[结构/红线 #4/#5] 表注缺失（Plan §2"每张表 caption 强制六款"）**：T1-T4 无任何 caption。至少补：(a) T1 "GPU busy 11.8-13.1%" 标注 "kernel-window 口径"（EA e14 §C："必须标注 kernel-window 口径，非 profile-wall——后者 ~7.6%"；L64 的 ~10% 是 E13 span 窗口径，两者现无 label 并存易混）；(b) exec 份额值标"CUPTI 原始值=上界"；(c) "census ≠ TPOT/CI"与 12 采集非独立、r3 排除注记逐表或集中注记；(d) 无 speedup 措辞。

---

## 3. 红线合规矩阵（DA §1.3 八条）

| # | 红线 | 判定 | 备注 |
|---|---|---|---|
| 1 | 禁 speedup/门槛翻转 | ✓（局部欠账） | 无任何系统收益句式；1.2× 未达未作背景披露（必修 #9）；朴素 Amdahl 行缺席而非误标（必修 #2c） |
| 2 | 1.809× 与 1.03× 并列 | ✓ | 摘要/§1/T2/§7 四处成对；无几何均值/单报 |
| 3 | 12 采集非独立、E7 n=5 相关、无 CI | ✓ | L14/22/47/77 全披露；全文无区间估计 |
| 4 | census≠TPOT、禁 span 当计算占比、禁跨层相加、禁"recurrent 是瓶颈" | **◐ 违例一处** | L71"(ii) ~20% of stage device time"即 span→device 混写（必修 #1）；census≠TPOT 仅在前置块、正文表注缺（必修 #11） |
| 5 | 三层稀释+绝对锚点（EA §7 修正版）强制 | **◐ 三缺** | 归一化上界 ~1.15×、in-window 5.2-5.7%、stage 级 1.06-1.09/1.11-1.15 全缺；L71 退回 12% 旧表述（必修 #1/#2） |
| 6 | 六篇"不可声称"+Kimi/KLA 标栈+GDN-2 正面引 | ✓ | Triadic/高阶/chunk-parallel（L35）、KDA 不包装（L31-33）、首次三阶不声称（L35 HLA）、key-norm 归 KLA（L33"coefficient-level change"）、erase-write 未声称；Kimi server/vLLM+4K 重合+无归因 ✓；GDN-2 C.5/J 正面引用 ✓（缺目录级 caveat→必修 #7）；gated delta rule 未显式声明"非我们贡献"（建议 #10） |
| 7 | 单模型/单 GPU/质量未评 双出现；带宽 vendor spec；FT-6 目录级 | **◐ 两缺** | 模型/GPU/质量 ✓（L14+L75/77）；带宽 vendor spec 零出现（必修 #6）；FT-6 目录级零出现（必修 #7） |
| 8 | 草稿不授权实验；OPT-3/4 仅"待新闭环" | ✓（措辞欠紧） | L87 footer"under new audit loops"合规；L79"under the same audit protocol"建议改"pending a new five-role authorization loop; this draft authorizes none"（建议 #6） |

---

## 4. 结构完整性（vs Plan 规格）

- 七节 §1-§7 ✓；标题候选 3 条 ✓（均为负面/机制型，无 speedup 承诺；#3 与 Plan 候选 3 同构）；摘要 ✓（含单模型/单 GPU/质量未评，~185 词 vs 自标 ~140，见建议 #4）；红线前置块 ✓（L3-4）。
- 表：T1 ✓、T2 ✓（缺 2 行，必修 #2）、T3 ✓（缺 unattributed 行，建议 #7）、T4 ✓（缺证伪数字，必修 #8）、**T5 ✗**（必修 #6）；caption 六款 ✗（必修 #11）。
- §5 未按 Plan 5.1-5.6 小节化且 roofline 并入 T1 —— 内容齐、编组不同，随 T5 修复一并归位即可。
- 素材指针：footer ✓ 可溯，建议补 `e7_recomputed_stats.json`、`formal_t3_summary.json` 两个直接源（E7 数值与 Amdahl/朴素假设行的原始 JSON）。

## 5. 越界检查

- **零新数值、零新实验**：全部数字溯源到 E5-E7/E13/E14 裁定产物；"定位判断写成新实验结果"未发现（redirect 结论=E13 裁定+T7 §4；niche 判断=文献综合定位结论 3；"likely lm_head"留疑 ✓）。
- **一处未审计新信息（非数值）**：L31-33 四条引文的作者署名"Yang et al., 2025 / Kimi Team, 2025 / Zhang et al., 2026 / Hatamizadeh et al., 2026"——仓内核实元数据仅逐字转录了核心论文作者（RELATED_WORK §1：Oliver Sieberling 等，2026 ✓）；其余 9 篇档位表虽称"作者已核对"但姓名未落盘，故 **Yang/Zhang/Hatamizadeh/Kimi Team 及 HLA 年份"2026"（arXiv 2510=2025-10，仓内无 venue 年份）不可由仓内证据复现**。建议 #1：加 References（含仓内核实过的 arXiv 号 2412.06464/2510.26692/2510.27258/2605.22791/2609.36529）并对 abs 快照核验署名后再投稿。

## 6. 英文表述（技术准确性/一致性）

- L67 中文残留"口径"（必修 #10）。
- L22 "an 1.8x" → "a 1.8x"；L20 "reproduces … to kernel-accuracy" → "to within kernel-level numerical accuracy"；L33 "all models coinciding" → "nearly coinciding"（FT-3 原文"几乎相同"）；L41 "Endpoint ownership fixed in code and tests"语义不明（建议改"branch endpoints are owned by code and covered by 17 logic tests"，对 E14"17 项逻辑测试"）；L43 "straddling kernels" → "kernels outside every marker interval (kept unattributed)"（EA：408=step 间隙核）；L22 比值建议标方向"two_pass/fused (>1 = fused faster)"（`e7_recomputed_stats.json` direction_note）。
- 数字格式内部一致（"x"后缀、"us/ms/MB"统一）；建议全文统一"≥45.0-52.2%"而非 L83 的"≥45-52%"（保下界精度）。

## 7. 建议（非阻塞）

1. References 节 + 署名/年份核验（见 §5）。
2. L20 补全精度 p50 **56.320µs vs 101.888µs**（现舍入值 56.3/101.9 相除=1.81，与并列的 1.809× 有 0.001 视差）。
3. L14/27/65/83 各 Amdahl 点补一句"named 4.0-4.3% / in-window 5.2-5.7% of two_pass TPOT"（与必修 #2 一并落）。
4. 摘要补显式"we claim no model-level speedup"与 E7 n=5 相关披露（Plan §1.1 要点）；自标词数改 ~185。
5. L43 unattributed 写区间 **7.3-7.9%**（EA §A："7.8% 为单 trace 上沿，台账建议写区间"）并补归组率 92.3%。
6. §6 补：in-situ 层"证据等级中低"（Plan §5.1）；OPT-1（统计）/OPT-2（泛化）同口径旁挂占位；E14 为 CPU-only census、kernel-window ≠ serving TPOT；"this draft authorizes no experiments"正文句。
7. T3b 补 unattributed 行（7.3-7.9%，疑 lm_head gemv2T 为主）；T4 H7 补"EA structural recomputation, not a census artifact"标签与墙级 ~20-23%；H8 补 exec 差 0.46/1.47pp 与 recurrent 168 vs 192/step。
8. §4 补 E7 steps S=16、冻结资产 21/21 SHA256 核验句。
9. §2 补两句显式非声称：gated delta rule（FT-2）、erase/write 解耦（FT-6），凑齐六篇"claims we do not make"。
10. footer 素材指针补 `e7_recomputed_stats.json`、`formal_t3_summary.json`。

---

## 8. 复审口径

必修 #1-#11 全部为定点文本编辑（无新实验、无新数值，只回填既有裁定产物数值与披露）；修毕后按 Plan §5 顺序交 RM（零 GPU/冻结核验）→ EA（数值对 JSON 复核）→ DA（八条红线复裁）→ Plan。

## 边界声明

本审计只读；唯一写入 `reviews/ca_paper_draft.md`；未改源码/数据/冻结产物/其他报告；未运行 GPU。算子 1.809× 与模型 1.032653×/1.026383× 并列、系统 FAIL/NO-GO、Stage7/8、E2/E8 冻结、质量非劣未证、LAMBADA/RULER 未评测、census≠TPOT/CI 等永久边界全部不变。

---

## 9. 复审记录：v0.1→v0.2（HEAD `dbb4044`，2026-11-30）

> 方法：只读。对 v0.2 全文重读并与首轮 §2 必修清单逐项比对；新增文本逐数对账（T5 四 p50/gap vs `e7_recomputed_stats.json` + census JSON、5.34×/3.96-4.00× vs EA 台账、raw 1.06-1.09/1.11-1.15 vs E13 台账、~1.10x vs `formal_t3_summary.json` 1.1026/1.1022）；References 六条经 arXiv abs 页只读核验（webfetch，非 GPU）。本节为唯一写入追加。

### 9.1 逐项判定

| # | 必修项（首轮 §2） | 判定 | 依据 |
|---|---|---|---|
| 1 | L71→L82 机制段 | **CLOSED\*** | 12%→"roughly an eighth … an upper-bound estimate, not a measurement" ✓（EA §7-1 闭合）；span ~20%→"launch-cadence, not mode-dependent compute" ✓（去"device time"混写，红线 #4 闭合）；kernel-exec ~10%/TPOT 双框 ✓。*残留一处截断："~4-5% of TPOT"应为裁定粗口径"**~4-5.7%**"（5.7 被clip） |
| 2 | 红线 #5 三缺 | **CLOSED** | (a) L65 stage 级行 raw 1.06-1.09x / conv-normalized ~1.11-1.15x + "±8%" confound ✓（=E13 台账）；(b) in-window 5.2-5.7% 已入摘要 L14 与 T2 L64 ✓（C3 L27、§7 L94 仍单引 named——派生已在 T2/摘要展示，降为可选打磨）；(c) L67 "Rejected naive hypothesis" 行（20.8% span→~1.10x，标 rejected）✓（JSON 1.1026/1.1022 舍入一致；可选项：写全 1.1026/1.1022） |
| 3 | r3 排除 4/4 | **PARTIAL** | §3 L43 ✓（"All four r3 acquisitions … two named confounds + two by the symmetric exclusion rule"）、§4 L47 ✓；**§6 L88 未改**——仍"One profile run … and one for clock confounding"，与 §3/§4 形成内部矛盾 |
| 4 | 1.027→1.026-1.033 | **CLOSED** | L14、L66 均已改；全文无残留"1.027" |
| 5 | 失真 5.34×/3.96-4.00× | **PARTIAL** | §4 L47 ✓（"wall time inflated ~5.34x and the kernel window ~3.96-4.00x … never used as TPOT"）；**§6 L88 未改**——仍"Profiler wall ≈ 4-5x" |
| 6 | T5 独立表 + vendor-spec + 四 p50 | **CLOSED** | L71-78 表：153.691/158.710/154.265/158.335 ms 与 `e7_recomputed_stats.json` p50 三位一致 ✓；gap 38.5/39.8/38.7/39.7 与 census JSON 38.5177/39.7755/38.6615/39.6815 舍入一致 ✓；floor 3.99 ✓；vendor-spec 于 §4 L47、T1 L57、T5 标题三处 ✓；"153.7-158.3 vs gap 39.8"张力随四 p50 落表消除 ✓ |
| 7 | GDN-2 目录级 caveat | **CLOSED** | L33 "engaged here at catalog level, contents not read verbatim" ✓（=FT-6"目录级确认"如实降格） |
| 8 | H2/H3 计数证伪数字 | **CLOSED** | L80：H2 120-200→336/step、H3 72-168→264/step ✓（EA §F-3 同等记录要求满足）。残留建议级：H5 修正溯源（原窗 45-47%→42.5-45.2%）仍未写（修正值已全稿一致使用，非阻塞） |
| 9 | §1 门槛 FAIL 句 | **CLOSED** | L22 "pre-registered system gate (1.2x …) declared FAIL / NO-GO … structurally unreachable" ✓（背景式、非宣称） |
| 10 | "口径"→英文 | **CLOSED** | L69 "dual framing" ✓；全文无 CJK 残留 |
| 11 | 表注六要素/口径标签 | **NOT DONE** | v0.2 未加任何表注；T1 "GPU busy 11.8-13.1%" 仍无 kernel-window 标签、T2 "~10%" 仍无 span-window 标签（两者并存无区分）、exec 份额无 CUPTI 上界标签、census≠TPOT/12 采集非独立/r3 注记未随表 |

**References 六条（首轮 R1）→ CLOSED**：本轮只读核验全部通过——Triadic（仓内已核：Sieberling/Runwal/Jin/Chin/Panda/Kim, 2026-09-29 ✓）；GDN 2412.06464（Yang, S., Kautz, J., Hatamizadeh, A., ICLR 2025 ✓）；Kimi Linear 2510.26692（署名即"Kimi Team: Yu Zhang 等 59 人"，2025 ✓，引"Kimi Team (2025)"正确）；HLA 2510.27258（Yifan Zhang, Zhen Qin, Mengdi Wang, Quanquan Gu；v3 2026-05-14 ✓，标 2026 成立）；KLA 2605.08587（Jiaxuan Zou, Ruifeng Ren, Yong Liu, 2026-05 ✓）；GDN-2 2605.22791（Ali Hatamizadeh, Yejin Choi, Jan Kautz, NeurIPS 2026 ✓）。作者/年份/arXiv 号与 abs 页逐条一致，首轮"仓内不可溯"越界关注解除。

### 9.2 v0.2 新引入问题（编辑副产物）

- **[必修-lite] L14 摘要括号分母误标**："(5.2-5.7% of the profiled window)"——该 5.2-5.7% 是 **TPOT 的 in-window 全核占比**（E13 台账原文"in-window 5.2-5.7%"），分母为 TPOT 而非 profiled window（后者≈5.34×TPOT，按现文会改变数值语义）。T2 L64 "(in-window 5.2-5.7%)" 表述正确；摘要应改为 "(in-window 5.2-5.7%)" 或 "(in-window kernels: 5.2-5.7% of TPOT)"。
- [cosmetic] L1 标题仍"Working Draft (v0.1, 2026-11-30)" vs L105 footer "Draft v0.2" 版本不一致；T5 编号序在 T4 之前；摘要自标 "~140 words" 实际 ~190。

### 9.3 最终判定（v0.2）

**CHANGES_REQUIRED**（余 3 项，均定点文本编辑、零新数值）：

1. **§6 L88 同段两处**：r3 句改 4/4（与 §3/§4 措辞一致："all four r3 acquisitions excluded — two named confounds (CUPTI ~10x kernel-timing contamination; ~1.7x uniform clock shift), two by the symmetric rule"）；"Profiler wall ≈ 4-5x" 改 §4 已用的双口径（wall ~5.34x / kernel-window ~3.96-4.00x）。现文与 §3/§4 内部矛盾，必须消除。
2. **补首轮 #11 表注**：至少 (a) T1 busy 标 "kernel-window"（EA e14 §C 强制）、T2 "~10%" 标 span-window 口径；(b) exec 份额值标 "CUPTI raw = upper bound"；(c) 一条集中注记（census ≠ TPOT/CI；12 采集非独立；r3 排除见 §4；无 speedup 措辞）覆盖 T1-T5。
3. **L14 括号分母改 "(in-window 5.2-5.7%)"**；顺手修 §9.2 cosmetic（L1 版本号、T4/T5 顺序、词数自标）与两处可选打磨（L82 "~4-5%"→"~4-5.7%"；L67 可写全 1.1026/1.1022）。

修毕即为 CA 视角的 PASS 条件：数值面已全部对账一致、References 已外部核验、红线 #1/#2/#3/#6/#7/#8 实质合规；余项皆为披露措辞与标签，不触及任何裁定数值。复审建议：上述 3 项修完后可直接进 RM→EA→DA 链，CA 免全文重审（diff 范围仅 §6 一段 + 表注 + 摘要一括号）。

---

## 10. 终审记录：最后 3 条必修（HEAD `89d25fa`，2026-11-30）

> 方法：只读 diff 级复核（`dbb4044..89d25fa`，改动集中在 L1/L14/L55/L64/L69/L71-73/L82/L88），逐处对账 EA/E13/E14 裁定口径。本节为唯一写入追加。

### 10.1 逐条判定

| 条 | 内容 | 判定 | 依据 |
|---|---|---|---|
| ① | §6 r3 4/4 + 失真双口径 | **CLOSED** | L88："All four r3 acquisitions are excluded (two named confounds — one CUPTI-contaminated, one clock-shifted — plus two by the symmetric rule)" = E14 台账"r3 4/4 统一排除"+EA §F-6，与 §3 L43/§4 L47 一致，内部矛盾消除 ✓；"~5.34x for wall time and ~3.96-4.00x for the kernel window" = EA §2.6/EA e14 §E-2，与 §4 一致 ✓；全文无 "one…one"/"~4-5x" 残留 ✓ |
| ② | 表注/口径标签 | **CLOSED\*（引入 1 处错标，见 10.2）** | T1 L55 "kernel-window GPU busy 11.8-13.1%" ✓（EA e14 §C 强制标签，值=config 均值 ✓）；T2 L64 "kernel-exec share 9.9-11.5% (CUPTI-inflated upper bound)" ✓（红线 #5 上界语义落表）；T3 L69 caption "all exec values are CUPTI-inflated upper bounds; census values are never treated as TPOT" ✓（census≠TPOT+上界标签）；T5 vendor-spec ✓ 维持 |
| ③ | 摘要分母 + cosmetic | **CLOSED** | L14 "(in-window 5.2-5.7%)" —— 分母回归 TPOT（=E13 台账原文"in-window 5.2-5.7%"），与 T2 L64 一致 ✓；L14 "kernel-window GPU busy 11.8-13.1%" ✓；L1 标题 v0.2 ✓（与 footer 一致）；T4（L71）先于 T5（L73）✓；L82 "~4-5.7% of TPOT" ✓（=E14 台账粗口径）+ "(CUPTI-inflated upper bound)" ✓ |

新增数值扫描：本轮仅引入已裁定值（11.8-13.1%、5.34×、3.96-4.00×、in-window 5.2-5.7%、~4-5.7%），零未审计新数值 ✓。

### 10.2 唯一残留（1 词级必修）

**T2 L64 "(kernel-window GPU busy ~10%)" 口径错标**：kernel-window busy 的裁定值是 **11.8-13.1%**（config 均值，T1 L55 与摘要 L14 已正确使用）；T2 的 ~10% 来自 **E13 全 profile span 口径**（EA formal §2.4：L128_fused_r1 全部核 497,814µs / span 4,859,307µs = 10.2%——分母为整个 profiled span ≈5.34×TPOT，大于 kernel window ≈4×TPOT，故其 busy 必然低于 kernel-window busy）。现写法使 T1 与 T2 出现**同词（kernel-window GPU busy）不同值（11.8-13.1% vs ~10%）**的内部矛盾，属红线 #4 家族（span/kernel-window 口径不得互换）。

**修法（一词）**：L64 改 "(profile-span GPU busy ~10%)"（或 "(GPU busy ~10% over the profiled span)"），并可与 §4 的双口径失真句互证（span≈5.34×TPOT > kernel-window≈4×TPOT → busy 10% < 11.8-13.1% 自洽）。

### 10.3 最终判定（HEAD `89d25fa`）

**CHANGES_REQUIRED —— 仅剩 §10.2 一处一词级必修**。①③ 全部闭环；② 除该错标外全部到位。11 项原必修 + v0.2 三残留中，数值面已全部对账一致（含 T5 四 p50/gap、References 六条外部核验），红线 #1/#2/#3/#6/#7/#8 合规、#4/#5 仅余此一处标签错位。**§10.2 修后 CA 直接判 PASS（仅 diff 级确认该一行，无需全文复审）**，即可进 RM→EA→DA。可选打磨（非阻塞，随下次文档提交顺带）：L12 摘要自标 "~140 words" 实际 ~195；C3/§7 仍单引 named 口径（派生已在 T2/摘要展示）。


