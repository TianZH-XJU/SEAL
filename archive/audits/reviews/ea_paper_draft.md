# EA 审计报告 — PAPER_DRAFT.md v0.2 证据与结论质量

> 审计人：Experiment Results Auditor（EA）。日期：2026-11-30（UTC+08:00）。
> 对象：`PAPER_DRAFT.md` v0.2（HEAD `b2b7d8d`，零 GPU 文档轮；CA 全链三审 PASS 条件已由 b2b7d8d 一词修复满足、RM PASS 已入档 `rm_paper_draft.md`）。
> 职权：审**草稿的证据与结论质量**（数值可溯 / 叙事一致 / 结论边界 / DA 八红线 / 相关工作公平 / 引用可溯）。
> 方法：只读取证 + 纯 CPU 独立重算（JSON 逐字段读取、Amdahl/占比/roofline 算术复推）；References 抽 2 条经 arXiv abs 页只读复核（webfetch，非 GPU）。本文件为**唯一写入**；未改源码/数据/冻结产物/其他报告；未运行 GPU（本轮无任何 GPU 活动，与 RM 记录一致）。

---

## 0. 结论速览

**DRAFT_EVIDENCE_PASS**。核对了草稿全部数字的溯源性（超额：要求抽 6 条独立复核，实际完成 12 组，全部一致）、四处叙事同口径、结论边界与全部上/下界方向、DA `da_literature_verdict.md` §1.3 八条红线的落位、相关工作公平性与六"不可声称"、以及引用可溯性（含 2 条 arXiv 活源复核）。发现 **0 项实质问题**，附 **4 条非阻塞打磨注记**（§7，均为措辞/标签级，不触及任何裁定数值、不翻转任何结论方向）。

---

## 1. 数值可溯 — 12 组独立重算（要求 6 组，超额完成）

对账源：`e7_recomputed_stats.json`、`e14_kernel_census.json`、`reviews/ea_formal_results.md`（§0/§2/§8 锚点 + §F 永久边界）、`EXPERIMENT_LOG.md` E13/E14 行、`BOTTLENECK_HYPOTHESES.md`（预注册+终裁节）、EA `ea_e14_results.md` §C/§F。

| # | 草稿值（位置） | 独立重算 | 判定 |
|---|---|---|---|
| 1 | 模型级 **1.026-1.033**（摘要 L14）/ **1.032653×(L128)/1.026383×(L512)**（§1 L22）；p90 **0.987-1.054** straddle 1.0（§6 L88） | `e7_recomputed_stats.json`：speedup=1.0326526851682796/1.0263832374112531；p90_speedup=0.9865281/1.0538518 → 三位舍入 1.033/1.026、0.987/1.054 | ✓ |
| 2 | **in-window 5.2-5.7%** + Amdahl 带 **1.018-1.026× / 1.041-1.060×**（摘要 L14、T2 L66） | EA formal §2.5 锚点重算：in-window 9,006µs/158,710µs=5.67%、8,195µs/158,335µs=5.18% → 5.2-5.7 ✓；Amdahl(1.809×) named 1.0194/1.0178、in-window 1.0260/1.0237 → 并带 **1.018-1.026** ✓；核无限加速 named 1.0444/1.0407、in-window 1.0601/1.0546 → **1.041-1.060** ✓；观测 [1.026, 1.033] 落于两带包络内（"bracketing"成立） | ✓ |
| 3 | stage 级残差 **raw 1.06-1.09× / conv 归一化上界 ~1.11-1.15×**（T2 L65） | EA formal §2.3/§8 锚点重算：767,877/723,994=1.0606（L128）、841,802/770,936=1.0919（L512）→ raw 1.06-1.09 ✓；×conv 比 1.0807/1.0183 → 1.1462/1.1119 → 1.11-1.15 ✓（归一化在比值上对称，确系上修而非下修，EA 修正口径落位） | ✓ |
| 4 | **T5 四 TPOT p50 + gap**（L75-80：153.691/158.710/154.265/158.335 ms；38.5/39.8/38.7/39.7） | `e7_recomputed_stats.json` p50 逐位一致（153.69126892089844 等）；census `gap_x`=38.5177/39.7755/38.6615/39.6815 → 舍入一致；floor 3.9901415625 ms = 730.6167（MiB 计）×2²⁰/192GB/s = **766.1 MB** ✓（766.1MB/token、3.99ms、38.5-39.8× 均自洽） | ✓ |
| 5 | **936/step 三小核链**（conv 336 + out-norm 336 + gate 264，median 8.7-11.7µs）（T1 L55） | census `stage_kernel_count_per_step_mean`：336+336+264=936 ✓；median 带 8.72（gate L512 fused）–11.70µs（conv L128 two_pass）→ 8.7-11.7 ✓ | ✓ |
| 6 | **host launch/dispatch ≥45.0-52.2%（下界）** + busy **11.8-13.1%** + **1,347/1,371 kernels/step**（摘要 L14、T1 L55） | census config 均值 ratio 0.47825/0.48137/0.48446/0.55030 → 补 44.97-52.18% ✓；busy 0.11762/0.12813/0.13101/0.11942 → 11.8-13.1 ✓；kernels/step 1347（fused）/1371（two_pass）✓ | ✓ |
| 7 | **GEMV/GEMM 家族 75.0-77.6%**；MLP 42.5-45.2%；qkv 14.7-15.9%；o/gate 16.5-17.8%；recurrent 9.9-11.5%（摘要 L14、T1 L56） | 逐 config 重加总（MLP+qkv+onorm+gate exec share）：75.75/74.95/77.61/75.92% → **75.0-77.6** ✓；MLP 42.47-45.22 ✓；qkv 14.74-15.92 ✓；onorm+gate 16.47-17.81 ✓；recurrent 9.92-11.54 ✓（EA e14 §F①②④ 修正窗逐条吻合） | ✓ |
| 8 | **被拒朴素假设 ~1.10×**（T2 L67） | 1/(1−0.208+0.208/1.809)=**1.1026** ✓ = `formal_t3_summary.json` `amdahl_predicted` 1.1026/1.1022 的舍入；以"Rejected / the seductive wrong answer, kept visible"身份出现，与 EA formal §5-2 红线及 E13 台账一致 | ✓ |
| 9 | **in-situ 0.77-1.34× 符号不稳、两模式核均比隔离慢 2-3×** + **profile-span GPU busy ~10%**（T2 L63/L64） | EA formal §2.4：L128 逐 run 1.34/0.93/0.77/1.23、L512 0.88-1.20；fused 190-305µs/call vs 56.3µs → 慢 2-3×；busy 497,813.8/4,867,972.7=10.23% → ~10% ✓，且 L64 标签已正确写为 **profile-span**（b2b7d8d 一词修复落位，与 T1 的 kernel-window 11.8-13.1% 不再同词异值） | ✓ |
| 10 | **H1-H8 终裁 + 三处计数证伪数字**（T4 L71：400-600→1,347/1,371；120-200→336；72-168→264；H5 GEMV/GEMM 标签；H7 77.7-79.9% 结构性降格；H8 0.0%） | `BOTTLENECK_HYPOTHESES.md` 预注册（L15-22）+ 终裁节（L53-60）逐字一致；H8 `max_count_diff_pct`=0.0 ✓；MIXED_GPU_LAUNCH 0.4782-0.5503=census config 均值端点 ✓ | ✓ |
| 11 | **1.809×**（p50 56.3 vs 101.9µs；4MiB vs 6MiB；launch 2→1；0 spills；grep=0）（§1 L20/L18） | 101.888/56.320=1.80896 → 1.809 ✓（EA formal §F bv16/w8 口径）；6→4MiB、2→1、0 spills=ACL 差距 L15（`fused_bv16_w8_profile.json`/E6）；grep=0=ACL 差距 L20/RELATED_WORK §3 | ✓ |
| 12 | **失真 5.34×（wall）/3.96-4.00×（kernel-window）**；**r3 4/4 排除（2 具名 confound + 2 对称规则）**（§4 L47、§6 L88） | EA formal §2.6（wall/step 789-884ms vs TPOT → 5.34×）+ EA e14 §E-2；E14 台账"r3 4/4 统一排除"=EA e14 §F-6 ✓；对称排除规则经 `ca_e14_plan.md`（PLAN PASS）预注册、`ca_e14_diff.md` 确认无偏离 → §6"logged and pre-registered"成立 | ✓ |

**小注（非阻塞）**：摘要/T2 的"named 核占 TPOT **4.0-4.3%**"沿用的是 E13 台账及其后全链条（DA formal、plan_next_steps、plan_paper_draft、plan_e14_closure、CA §1.1）标准化的裁定带；其底层 EA formal 重算值为 4.25%（L128）/3.91%（L512)（EA §0 记作"~3.9-4.3%"），L512 端低于草稿下沿 0.09pp。不影响任何派生带（3.91% → Amdahl 1.0178 → 仍落 1.018-1.026 带内；上限、包络、裁定方向全部不变）。见 §7-N2。

---

## 2. 叙事一致性（四处同口径）

- **两级堵塞点**：摘要（launch ≥45.0-52.2 + busy 11.8-13.1；GEMV/GEMM 75.0-77.6，MLP 42.5-45.2）／§1 Q2（launch + weight streaming）／T1 表（同数字 + 936/step + roofline）／§7 结论（≥45-52 wall、75-78 GPU exec——仅为舍入粗化，无矛盾）。四处口径一致，无一处把 span 当计算占比、无一处写"recurrent 是瓶颈"。
- **三层稀释**：§1 Q1 与 C3 立三层+Amdahl 锚点框架；T2 表五行完整落位（① in-situ 不复现 0.77-1.34 符号不稳；② share 4.0-4.3/5.2-5.7 + span 18.6-20.8 launch-cadence 主导；③ stage 级残差 raw 1.06-1.09/归一化 1.11-1.15 ≪1.809；④ Amdahl 双带包住观测；⑤ 被拒朴素行）；§5 机制段用绝对锚点（~4-5.7% TPOT）收口于 <1.06×。**被拒朴素 Amdahl 行（~1.10×）与实验记录完全一致**：1.1026/1.1022、rejected 身份、拒绝理由（launch-cadence span ≠ mode-dependent compute）均与 EA formal §2.5/§5-2 及 E13 台账逐字对应，且"kept visible"满足红线 #1 的展示要求。
- **统计口径四处一致**：12 采集非独立（摘要/§3/§4/§6）、E7 n=5 同轨迹相关且 p90 跨 1.0、全文无 CI/bootstrap/区间估计。
- 未发现任何"数字同源不同值"的内部矛盾（CA 曾指出的 §6 r3"one…one"与"~4-5x"两处已在 89d25fa/b2b7d8d 闭合，本轮全文复核确认无残留）。

## 3. 结论边界与上/下界方向

- **"can ever pay off at the system level"（§7）不越界**：该句的主语是**作为可复用方法发布的协议**（C2 贡献），不是普适负断言；具体科学断言已被双向钉死——§6 明写"No claim that Triadic-family models cannot reach 1.2x system gains — only that the recurrent-kernel path cannot (measured ceiling 1.041-1.060x)"，且单模型/单 GPU/L128-L512 的泛化边界在摘要与 §6 双出现。这与 E13 裁定（"T5 recurrent 分支判科学上不可行，仅限 recurrent-kernel 路径"）同口径。摘要末句的优化重定向表述与已裁定的 ACL 差距三句骨架第 3 句（ACL_PAPER_GAP_ANALYSIS L39）一致，带"short context / consumer hardware"限定。
- **全部界方向核对（8 处，全对）**：launch 份额 = 下界并冠"at least ≥"（CUPTI 膨胀 → GPU 份额上界/launch 下界，摘要/§3/T1/§6 四处方向一致）；GEMV/GEMM 与 recurrent exec = CUPTI 膨胀上界（T1/T2/T3 表注）；conv 归一化 = 上界 ~1.15×（归一化对称性使 fused 优势上修，方向正确）；"roughly an eighth of the stage" = 反解**上界拟合**且明标"not a measurement"（EA §7-1 口径）；Amdahl 1.018-1.026 与无限速 1.041-1.060 = 模型级收益**上限**；roofline 3.99ms = TPOT **下界**（gap 38.5-39.8× 在其上）；"bracketing the observed values" = 观测落在两带包络 [1.018-1.060] 内，成立。

## 4. DA 八条红线逐条（`da_literature_verdict.md` §1.3）

| # | 红线 | 判定 | 落位 |
|---|---|---|---|
| 1 | 禁 speedup/门槛翻转；~1.10× 以被拒假设出现 | ✓ | 无任何系统收益句式；1.2× 门槛以背景句出现（§1"declared FAIL / NO-GO…structurally unreachable"）；T2"Rejected naive hypothesis"行 |
| 2 | 1.809× 与 1.032653×/1.026383× 永并列、禁合单数 | ✓ | 摘要/§1（六位精确值）/T5/§7 四处成对；摘要用舍入带 1.026-1.033 但与 1.809× 并列出现、从未合并为单一数字 |
| 3 | 12 采集非独立、E7 n=5 相关、无 bootstrap/CI、无 OPT-1 区间 | ✓ | 摘要/§3/§4/§6 全披露；全文无 CI/区间估计 |
| 4 | census≠TPOT、CUPTI 界语义、r3 污染标注、禁跨层相加、禁单引 span 当计算占比、禁"recurrent 是瓶颈" | ✓ | T3 表注"census values are never treated as TPOT；all exec values are CUPTI-inflated upper bounds"；T2 span 18.6-20.8 明标"launch-cadence, not mode-dependent compute"；busy 双口径已分别标注（kernel-window 11.8-13.1 / profile-span ~10%）；r3 具名 confound 三处一致；无相加、无 bottleneck 误称 |
| 5 | 三层稀释+绝对锚点（EA §7 修正版）强制；禁退回旧"双层/≤1.10×" | ✓ | T2 五行含 in-situ 层、双口径 share、raw/归一化区间、Amdahl 双带；上限写 <1.06×（非旧 1.10×）；§5 机制段"two dilutions"字样见 §7-N1（措辞打磨级，实质三层内容齐备，CA 同句已裁合规） |
| 6 | 六"不可声称"进 Related Work；Kimi/KLA 标栈+无归因；GDN-2 正面引 | ✓ | 详见 §5 |
| 7 | 单模型/单 GPU/单 workload/质量未评/带宽 vendor spec/FT-6 目录级 | ✓ | 摘要"single-model, single-GPU, quality-unevaluated" + §6 三项 + §4/T1/T5 三处 vendor-spec；FT-6"catalog level, contents not read verbatim"（§2 L33） |
| 8 | 草稿不授权实验；OPT-3/4 仅"待新闭环" | ✓ | footer"under new audit loops"合规；§6"under the same audit protocol"措辞欠紧见 §7-N3（CA 建议级，非违规） |

## 5. 相关工作公平性（红线 #6 展开）

- **Kimi/KLA/GDN-2 三引均带栈上下文 + "无归因"说明**（§2 L33）：Kimi 6.3×@1M 标"server GPUs, vLLM"+4K 曲线重合（=FT-3"长上下文 KV-cache 消除收益、短上下文无收益"，与 LITERATURE_FULLTEXT_NOTES L33-34 逐点吻合）；KLA 2.1×@32K 标"FLA stack, coefficient-level change"且"neither work attributes decode time to stages"（=FT-5 口径，L49-50 吻合）；GDN-2 正面引用附录 C.5/J recurrent decoding kernel 存在性并如实降格"engaged here at catalog level, contents not read verbatim"（=FT-6 强制 + 红线 #7 目录级披露，L59 吻合）。
- **六"不可声称"逐条无违反**：①Triadic/高阶/chunkwise/state-tiling——"saturated track…We claim nothing"+§2"Higher-order states are not ours to claim"，"missing"限定于 vendored FLA 的本架构 decode 算子（grep=0）且与 GDN-2 正面引并存，无首次宣称；②gated delta rule 归 Yang et al.，未据为己有；③KDA kernel/vLLM 未包装为本项目方法；④无任何"first"宣称（HLA 独立提供三阶 streaming/chunk-parallel，FT-4 落位）；⑤key-norm 未提为本项目贡献（KLA 收益表述为系数级改动）；⑥erase-write 解耦归于 GDN-2 标题/引用，未声称。DeltaProduct/KDN/CCQ/SDM 四篇如实按摘要级降格"excluded from mathematical positioning"（=DA §1.4-4）。
- 补充核对：H5 家族标签 GEMV/GEMM（非纯 GEMV）、H7 疑 lm_head 留疑措辞、qkv/o-gate 修正窗——均与 EA e14 §F 修正一致，无夸大。

## 6. 引用与来源可溯

- **References 抽 2 条活源复核（arXiv abs 页，只读 webfetch）**：①2609.36529 = "Triadic Linear Attention: Three-Dimensional Recurrent States for Long-Context Sequence Modeling"，作者 Oliver Sieberling, Bharat Runwal, David Jin, Ryan Chin, Rameswar Panda, Yoon Kim，2026-09-29 提交——与草稿署名/年份/题名/编号逐字一致；②2605.22791 = "Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention"，作者 Ali Hatamizadeh, Yejin Choi, Jan Kautz（v2 2026-11-06，NeurIPS 2026）——一致。CA 已外部核验全部六条，本轮抽样与其结论相符。
- **正文无任何不可溯来源**：全部数字溯至 E13/E14 台账、census/E7 JSON、EA formal/e14 锚点、BOTTLENECK_HYPOTHESES、LITERATURE_FULLTEXT_NOTES、RELATED_WORK、ACL 差距表；正文定位性判断（niche/redirect/400M 配置）均可在上述裁定文档中找到对应句，未发现"定位判断写成新实验结果"。

## 7. 非阻塞打磨注记（下次文档提交顺带，不构成 CHANGES_REQUIRED）

- **N1（措辞，低风险）**：§5 机制段"Compounding **the two dilutions** (kernel slice within stage, stage within decode)"字面上计两层，而全文强制口径为三层稀释。实质无违规（第①层 in-situ 不复现在 T2 行 1 已呈现；该句的"两层"指 (ii)×(iii) 复合算术；上限写 <1.06× 而非旧 ≤1.10×；CA 已审该句并判合规）。建议改为"the stage-level and decode-level dilutions"或加半句引用 T2 行 1，以杜绝"双层"误读。
- **N2（数值下沿，cosmetic）**："4.0-4.3% of TPOT"（摘要/T2）为链条标准化裁定带，但 EA formal §0/§2.5 底层值为 4.25%/3.91%（"~3.9-4.3%"）。建议摘要改"~3.9-4.3%"或加舍入注；不改亦不损任何派生带（1.0178 仍落 1.018-1.026 内）。
- **N3（红线 #8 措辞收紧，CA 建议级）**：§6 OPT-3/4 句建议补"pending a new five-role authorization loop; this draft authorizes none"（footer 已是合规格式，正文与之对齐更稳）。
- **N4（CA 遗留可选项）**：摘要自标"~140 words"实约 ~195；C3/§7 仍单引 named 口径（双口径已在摘要/T2 展示）。可顺手对齐。

## 边界声明

本轮只读（唯一写入 `reviews/ea_paper_draft.md`）；未改源码/数据/冻结产物/其他报告；未运行 GPU。算子 1.809× 与模型 1.032653×/1.026383× 并列、系统 FAIL/NO-GO、Stage7/8、E2/E8 冻结、质量非劣未证、LAMBADA/RULER 未评测、census≠TPOT/CI 等永久边界全部不变。本报告不授权任何新实验（OPT-3/4 仍须新五角色闭环）。

**EA 签署：`DRAFT_EVIDENCE_PASS`。**草稿证据与结论质量达到入链标准：数值面全部可溯且重算一致、叙事同口径、结论边界与界方向全部正确、八红线落位、相关工作公平、引用可溯。§7 四条为打磨项，随下一次文档提交顺带处理即可，不阻断后续 DA 裁定。
