# EA 审计报告：全文文献阅读轮（档位 0→6）证据质量

- 审计人：Experiment Results Auditor (EA)，SEAL 主循环
- 日期：2026-11-30；对象 HEAD `bfed696`（CA PASS 已落、RM PASS 后）
- 审计对象：`LITERATURE_FULLTEXT_NOTES.md`（FT-1…FT-6）、`RELATED_WORK.md` §6、`RESEARCH_STATUS.md` §13、`CORE-THINKING.md` §12 追加节、`ACL_PAPER_GAP_ANALYSIS.md` #8 行
- 方法：只读。证据链核验（快照 + webfetch tool-output 存档逐一映射、哈希比对）+ 抽 2 条独立复核（FT-3、FT-5，**存档全文 + 活源 arXiv 双重**复核）+ git 取证 + repo 全文检索污染。未改源码/数据/其他报告，未运行 GPU；本报告为唯一写入产物。
- 结论：**EVIDENCE_ADMISSIBLE**（发现项均为跨文档同步/措辞级，不阻塞；见 §7）

## 1. 档位主张的可追溯证据链（核对项 1）——成立

- **核心论文快照在盘**：`C:\Users\zyc\AppData\Local\Temp\opencode\fulltext_triadic_2609_36529.txt`（204,982 B，2026-11-30 17:09:58），文件头 `RootWebArea "Triadic Linear Attention…" url="https://arxiv.org/html/2609.36529v1"`，来源干净。CA 引用的行号（L1017/1023/1793）在本 EA 重读中逐字复现（"blocks of 32 columns"、"512 KiB in FP32, twice the register file of a Hopper streaming multiprocessor"、"reaching 5.1 times faster at 64k"）。
- **六篇 webfetch 全文存档 1:1 映射**：`tool_22bb81f7…`=Triadic、`tool_22bb8d6c…`=GDN、`tool_22bb9173…`=Kimi、`tool_22bb9686…`=HLA、`tool_22bb9e4d…`=KLA、`tool_22bba1ba…`=GDN-2（112–218 KB，17:10:16–17:12:26，提交前落盘）。另有 `tool_22bbcae5…`（17:15:15）为 GDN 重复抓取，SHA256 与 17:11 份**完全一致**（`EEF057C8…`）——无冲突、无替代内容。笔记头部经 CA 修正后正确区分"快照（仅核心论文）"与"六篇 webfetch 存档"。
- **FT-6 保守标注足够诚实**：笔记明写"目录级确认；本次未逐字核读两节内容，如实标注"——未冒充逐字核读。本 EA 独立确认两标题**逐字存在**（存档 L1026 `### C.5 Recurrent decoding kernel`、L1223 `## Appendix J Decoding latency relative to KDA`）。笔记紧随其后的内容级定性（"在 NVIDIA 栈上、无 kernel→模型 TPOT 阶段归因、无消费级 GPU 分析"）严格说超出目录级阅读深度，但经 CA 全文核验与本 EA 抽读（附录 J 原文："Modeled decoding latency of one recurrent step on an **NVIDIA Blackwell SM100** GPU with an 8K-token prefix"——建模 kernel 级延迟表，无阶段归因；训练吞吐在 H100）双重证实为真。定性正确 + 标注保守 = 诚实方向的偏差，可采信；建议论文 Related Work 引用前补读两节全文（笔记自身已要求正面引用其存在性）。
- 档位升级声明（"已读全文 0→6"）与磁盘证据相称，无夸大。

## 2. 可复现性：抽 2 条独立复核（核对项 2）——全部逐字命中（存档 + 活源双重）

**FT-5 / KLA（arXiv:2605.08587v1）**——本 EA 以存档与活源（arxiv.org/html/2605.08587v1）分别核对，逐字命中：
- "KLA matches GDN prefill latency. Figure 3a shows that, at **131K** context, prefill takes **1220 ms for KLA, 1227 ms for GDN**" → 笔记"prefill 与 GDN 相同"成立且有精确数值支撑。
- "At 32K context, KLA reaches **3.54 tokens/s**, which is **2.1×** higher than GDN (**1.65 tokens/s**)"；图 3 注 "**batch size 1**"；§5.1 "prefill plus decode metrics from the **FLA library** [45]" → 笔记"（3.54 vs 1.65 tok/s，batch=1，FLA 栈）"四要素全部原文可溯。
- 附带核验：式 3 `β_t=η_t/(‖k_t‖²₂+ε)`、定理 1 "Projection, line search, and normalized SGD"、"kernel changes only through the diagonal coefficient matrix B"（=笔记"仅 B 矩阵不同"）、PPL 8.09 vs 8.50（0.4B/1B tokens SlimPajama）均逐字相符；复现声明 "All reported experiments used 4 NVIDIA A100 80GB GPUs"（服务器级，非消费级）——与定位含义"为 recurrent 侧改动划定适用边界"自洽。

**FT-3 / Kimi Linear（arXiv:2510.26692v2）**——同法双重核对：
- 图 1(b) 图注原文："yielding a **6.3× faster TPOT (1.84ms vs. 11.48ms)** than MLA at 1M tokens"；正文 §5.6 "For decoding at 1M context length, Kimi Linear is **6×** faster than full attention"。→ 笔记"6.3×（1.84 vs 11.48 ms/token）"的毫秒数**实为论文图注原文数字**（详见 §6 发现 4：CA 发现 #1 系转义检索假阴性）。
- "uniform **3:1** ratio"、"**3B activated / 48B total**"、"**1.4T** tokens"、"reduces memory and KV-cache usage **by up to 75%**"均逐字相符。
- **"4k 时三者几乎相同（图 1b 4K 处三条线重合）"**：属图轴视觉读数，正文无逐句对应（§5.6 仅对 prefill 说 "comparable to MLA at shorter lengths (4k–16k)"）。但图注措辞 "maintains a low TPOT, matching GDN-H and **outperforming MLA at long sequences**"（"在长序列处才胜 MLA"⇒短处不胜）+ 轴数据（x 自 4K 起、0–10 ms 量程、6.3×/5.7×/4.8× 标注仅在长端）+ 同物理机制，共同支撑该读数方向成立。笔记已将其括注归属图 1b——可采信；建议与毫秒数统一加"图轴/图注读数"限定词（见 §7-5）。
- 附带核验：FT-1 负向声明"全文无 decode TPOT/推理分析"——本 EA 对 Triadic 存档独立检索 `decode|TPOT|prefill` 命中数 = **0** ✓（CA 对 HLA 同样 0 命中，互证）。

两篇抽取保真度：活源与存档逐字一致（含公式、图表注、参考文献），证明 webfetch 存档链未失真、未注入外部内容。

## 3. 证据边界（核对项 3）——守住

- 4 篇摘要级（DeltaProduct/KDN/CCQ/SDM）在**四份文档一致**明标："不用于数学推导判断"（笔记综合结论 #4、`RELATED_WORK.md` §6、`CORE-THINKING.md` §12 追加、ACL #8 行"按需补读"）✓。
- 笔记未越出"调研定位"：综合结论 #3 引用的本项目数字（≥45–52% wall、75–78% GPU exec、recurrent ~10% GPU exec/~4-5% TPOT、1.809×→1.02-1.06×）全部是**已裁定既有结果**（E13/E14/E7/Amdahl 区间带）的转引且取保守侧，非本轮新结论；本轮无任何实验、无新数值、无 novelty 宣称（六条 FT 均含"不可声称"清单）✓。

## 4. 与 ACL 差距文档一致性（核对项 4）——#8 升级自洽；发现 3 处同文件/跨文档陈旧

- **#8 行 ◐ 升级成立**："0→6（公式级溯源笔记）；还需 2-4 篇补读（按需）"与四文档档位声明一致。
- **"4-8 周"估计仍自洽**：该估计于 512bc44（E14 轮）引入，本轮未触碰；已读 6/10 篇使剩余文献工作缩至"2-4 篇按需"≈ 亚日级，被 P4（1–2 周、并行旁挂）吸收，不动关键路径——估计不受损、边际更强。
- **残留（均为低severity，建议下次文档提交顺带）**：
  1. 同文件 `ACL_PAPER_GAP_ANALYSIS.md` L39 统计口径仍写"3 个 ◐、4 个 ✗"且把"全文文献"列入剩余硬缺口——bfed696 单行同步 #8 后未同步该段，现表格实为 4 ◐/3 ✗、文献为 ◐（剩按需补读），段-表不一致。
  2. `RESEARCH_STATUS.md` §13 "由 ✗ → ◐" 与 ACL #8 行实际原状态 "◐ 弱"（本 EA 经 `git show 512bc44` 确认）起点表述不一致——CA 发现 #3 已登记的既有歧义，本轮修正未顺带解决。
  3. ACL §4 P4 行仍写"全文文献阅读（核心+5–8 篇）"未随 #8 行收窄（5 已读 + 4 补 = 9 微超 8 上限，由"按需"缓冲）；另 L39 "4-8 周" 与 §4 "约 6–10 周" 双估计并存系 E14 前既有现象，非本轮引入。

## 5. 定位结论支撑度（核对项 5）——三条腿均由全文级证据支撑，无越级

1. **训练侧饱和**：FT-1（chunkwise CuTe/SM90+、state tiling）、FT-2（WY/UT）、FT-3（DPLR 特化 + WY/UT）、FT-4（associative scan chunk-parallel）、FT-6（chunkwise WY + gate-aware backward）——五篇全文级直接支撑 ✓。
2. **decode 长上下文已有**：Kimi 6.3×@1M（正文 6× + 图注 6.3× 逐字，server/vLLM/48B）、KLA 2.1×@32K（§5.4 逐字，A100/FLA/batch=1）、GDN-2 附录 C.5/J **存在性**（标题逐字；内容=SM100 建模 kernel 延迟、无阶段归因）——笔记对 GDN-2 只主张"存在性"，未越级使用其内容结论 ✓。
3. **短上下文消费级归因为空白**：六篇的 decode 证据全部位于服务器级硬件（A100/H100/SM100）与长上下文（32K–1M），Triadic/HLA/GDN 无 decode 系统分析（Triadic 0 命中为本 EA 独立复验），无任何一篇做 kernel→TPOT 阶段归因或消费级 GPU 分析——空白主张成立 ✓。
- **单摘要级论文越级检查**：定位结论 #1–#3 引用的论文全部在 FT-1…FT-6（全文级）之内；DeltaProduct/KDN/CCQ/SDM 未出现在任何定位/数学判断中 ✓。

## 6. 引用污染与"转述当逐字"残留（核对项 6）——无污染；CA 修正有效且发现 1 处假阴性（安全方向）

- **引用污染**：五份审计对象中 `D:\ccar-lab`/`acl_root` 零出现（repo 全检索：该词仅存在于 ledger/RM/DA/E14 等监控报告中的**越界登记**，即规定动作本身）；六份存档来源头均为 arxiv.org html 页面，标题/编号与六篇逐一相符；本 EA 两份活源复核与存档逐字一致——抽取链未注入任何外部工作区内容 ✓。
- **转述当逐字（CA 修正后）**：FT-4 已改为"自述聚焦算法结构与实现（转述其导语要旨，非逐字引文）"✓；FT-6 引号内 "Recurrent decoding kernel"/"Decoding latency relative to KDA" 经本 EA 核实**确为逐字标题**，非冒充 ✓；FT-3 毫秒数修正后标注为"图轴读数量级、非正文数字"——实测其为**图注原文数字**（见下），标注偏保守但方向安全。
- **CA 发现 #1 为检索假阴性（新发现，信息级）**：存档图注实含 "yielding a 6.3× faster TPOT (1.84ms vs. 11\.48ms)"，其中 LaTeX 转义 `11\.48` 使 CA 的字面检索未命中而误判"存档全文中不存在"。原笔记的毫秒数**从来不是编造**，而是图注原文；bfed696 的降级标注使其比实际更保守（低风险方向），后续文档轮可把措辞升级为"图注原文数字"。

## 7. 发现清单（全部非阻塞）

| # | 级别 | 发现 | 处置建议 |
|---|---|---|---|
| 1 | 低 | ACL L39 统计口径未随 #8 行同步（3◐/4✗、"全文文献"列硬缺口 vs 表格现状 4◐/3✗） | 下次文档提交同步 |
| 2 | 低 | `RESEARCH_STATUS.md` §13 "由 ✗ → ◐" 与 ACL #8 原状态 "◐ 弱" 起点不一致（CA 发现 #3 遗留） | 下次文档提交统一口径 |
| 3 | 低 | ACL §4 P4 行 "核心+5–8 篇" 未收窄为"剩余 2–4 篇按需" | 下次文档提交同步 |
| 4 | 信息 | CA 发现 #1 假阴性：Kimi 图注原文即含 "(1.84ms vs. 11.48ms)"，转义致检索漏；现标注过保守（无害方向） | 可升级为"图注原文数字" |
| 5 | 极低 | FT-3 "4k 三条线重合"宜加"图轴读数"限定词；"KV cache 省至 75%"宜改"节省最高 75%"（原文 "by up to 75%"，现措辞偏保守无害） | 措辞打磨 |
| 6 | 极低 | `RELATED_WORK.md` §6 "快照存档在 opencode temp"宜限定指核心论文（CA 发现 #4 遗留） | 措辞打磨 |
| 7 | 备忘 | 档案链完整在盘（快照 + 6 存档 + 1 份 17:15 GDN 重复抓取哈希一致）；RM 已标记 checkpoint `full_text_read: 0` 与 ledger 文献轮小节待轮末回填（非阻塞） | 轮末回填时处理 |

## 8. 结论

**EVIDENCE_ADMISSIBLE**。

"已读全文 0→6"的档位主张有完整、可追溯、经双重独立复核的证据链（核心论文 a11y 快照 + 六篇 webfetch 全文存档 1:1 映射 + 公式级笔记逐字可溯）；抽检 2 条（FT-5 1220/1227ms@131K prefill 与 3.54/1.65 tok/s@32K decode；FT-3 6.3×@1M 及毫秒数字）在存档与活源均逐字命中；FT-6 目录级保守标注诚实且不冒充逐字核读；4 篇摘要级边界在四文档一致守住；定位结论（训练侧饱和 / decode 长上下文已有 / 短上下文消费级归因空白）仅由全文级证据支撑、无单摘要级越级；无引用污染、无转述冒充逐字残留。发现项 1–7 均为跨文档同步与措辞级问题，不影响证据可采信性，可随下一次文档提交顺带处理，不构成本轮 CHANGES_REQUIRED。

---

*本报告为 EA 只读审计产物，仅写入 `reviews/ea_literature.md`；未修改任何源码/数据/其他报告，未运行 GPU，永久边界不变。*
