# 论文草稿结构与执行计划（SEAL 主循环第五角色：Plan）

> 审计人：下一步计划（Plan）。日期：2026-11-30（UTC+08:00）。
> 输入（只读）：`reviews/da_literature_verdict.md`（CONTINUE，文献轮 CLOSED，P0=论文草稿）、`T7_CLOSURE_MATERIAL.md`、`LITERATURE_FULLTEXT_NOTES.md`、`ACL_PAPER_GAP_ANALYSIS.md`、`reviews/ea_formal_results.md`（E13 §7 修正口径）、`reviews/ea_e14_results.md`（E14 终裁+6 修正）、`reviews/plan_next_steps.md`（五句骨架）、`reviews/plan_e14_closure.md`、`checkpoints/seal_48h_checkpoint.json`、`RESEARCH_STATUS.md`/`CORE-THINKING.md`/`RELATED_WORK.md`/`SEAL_48H_LEDGER.md`（陈旧行定位）。
> 方法：只读取证。**本文件为唯一写入**；未改源码/数据/其他报告，未运行 GPU。
> 职权：Plan 不授权任何新实验；本计划产出的草稿自身也不授权任何实验（DA §1.3-8）。OPT-1..4 全部旁挂，须新五角色闭环。所有数值转录自既裁定报告，本计划零新数值。

---

## 0. 结论速览

P0 = 新建 `PAPER_DRAFT.md`（零 GPU、纯文档，英文成稿，ACL 系统与分析向 track 为目标出口 `NEGATIVE_RESULT_WITH_MECHANISM`）。结构、图表、红线映射、清扫清单、执行顺序见下。草稿提交**顺带清扫** DA §1.4-3 指定的 7 处存活文档陈旧 "已读全文=0" + ledger 文献轮小节 + checkpoint `updated_utc`（清单见 §4，历史记录一律不动）。

---

## 1. `PAPER_DRAFT.md` 章节结构（每节必含要素 + 素材指针）

**成稿语言**：英文（ACL 目标）。**前置块（DA §2 指针 1 "红线全文前置"）**：正文 §1 之前放 "Writing constraints (deviation if violated)" 块，逐条引用 `da_literature_verdict.md` §1.3 的 8 条红线（映射表见本文件 §3），保证写作会话先读红线后动笔。

### 1.0 标题候选（负面结果 + 机制型，禁 speedup 承诺）

1. **Where 1.8× Went: Three-Layer Dilution from a Fused Recurrent Kernel to Model-Level Decode on a Consumer GPU**
2. **1.809× at the Operator, 1.03× at the Model: A Pre-Registered Attribution of Speedup Non-Transfer in Triadic Linear-Attention Decode**
3. **Launch-Bound and Weight-Stream-Bound: Why Fused Recurrent Kernels Cannot Accelerate Short-Context Linear-Attention Decode on Consumer GPUs**

红线：标题不得出现 "speed up X×" 式系统收益承诺；候选 3 的 "Cannot Accelerate" 为机制否定式，合规。

### 1.1 摘要草稿（要点式，~135 词，含全部边界）

- On a consumer GPU (RTX 3050 Ti, SM86), we implement a single-read fused recurrent decode kernel for Triadic Gated DeltaNet — reference-correct, 1.809× over a two-pass Triton baseline at operator level (p50 56.320µs vs 101.888µs).
- In the full 383M model, the decode TPOT ratio is only 1.026–1.033× (E7: n=5 same-trajectory correlated samples; no CI), below a pre-registered 1.2× threshold; **we claim no model-level speedup**.
- Pre-registered staged attribution (12 non-independent timeline-stability runs; 8-trace kernel census, ≠ TPOT; CUPTI raw values as upper bounds) locates the loss: the 1.809× does not reproduce in-situ; the named kernel is 4.0–5.7% of TPOT.
- Decode is capped by host launch/dispatch (≥45–52% of wall; lower bound) and BF16 GEMV/GEMM weight streaming (75–78% of GPU exec): any recurrent-path gain is bounded at 1.018–1.060×.
- Scope: single model, single GPU, single workload; quality not evaluated.

### 1.2 逐节结构

| 节 | 必含要素 | 素材指针 |
|---|---|---|
| **§1 Introduction** | 研究问题（算子加速为何不传递）；1.809× 与 1.032653×/1.026383× **并列**呈现；预注册 1.2× go/no-go 门槛 FAIL/NO-GO（作背景，非宣称）；三句叙事骨架；三条贡献（工程/系统分析/方法学）；明确"负面结果+机制"定位句；明示"不宣称模型级 speedup" | `T7` §1/§4；`ACL_PAPER_GAP_ANALYSIS.md` L39 三句骨架；`plan_next_steps.md` §3 五句骨架；DA §1.3-1/2 |
| **§2 Related Work** | 三块：(a) 训练侧 kernel 已覆盖（chunkwise/WY/UT/scan/tiling：Triadic 原文、GDN、Kimi、HLA、GDN-2），本项目不在该赛道；(b) decode 侧两类既有工作——长上下文 KV-cache 消除（FT-3 Kimi 6.3×@1M：server GPU+vLLM 栈、4K 无收益、与本项目互补；FT-5 KLA 2.1×@32K：FLA 栈、无阶段归因）与 decode kernel 存在性（FT-6 GDN-2 附录 C.5/J **正面引用**）；(c) 未被覆盖的空白 = 短上下文、消费级 GPU 的**阶段级归因**。六篇"不可声称"清单逐条入边界段；4 篇摘要级论文（DeltaProduct/KDN/CCQ/SDM）仅按摘要级诚实引用，不做数学推导判断 | `LITERATURE_FULLTEXT_NOTES.md` FT-1..FT-6 + 综合定位结论；`RELATED_WORK.md` §2/§6；DA §1.3-6、§1.4-4 |
| **§3 Method** | (a) fused kernel：single-read 状态更新、state 读写 6→4 MiB、launch 2→1、0 spills、FLA oracle correctness；(b) "最强可得对照"论证（vendored FLA 无 `fused_recurrent`、官方 CuTe 仅 SM90+ → SM86 不可用，two-pass 为合理 baseline，正面处理 ACL #5）；(c) 归因协议：Gate A 7 标签阶段标记、同协议 12 采集=时间线稳定性复测（**非独立**，如实声明）、预注册 H1–H8 三分支+计数预测、census 归组（92.3%、unattributed 不摊派）；(d) 计量语义：原始 kernel-sum/TPOT=GPU 份额**上界**、launch 份额=**下界**、profile wall≈5.34× TPOT、kernel-window≈3.96–4.00× TPOT、r3 排除（CUPTI ~10× 膨胀/时钟 ~1.7× confound） | `T7` §1/§2；`ea_formal_results.md` §2.5/§7；`ea_e14_results.md` §A/§E；`BOTTLENECK_HYPOTHESES.md`；`DATA_CONTRACT_FIELDS.md`；`ACL_PAPER_GAP_ANALYSIS.md` #5 |
| **§4 Experimental Setup** | 模型卡（E4 383M = Triadic 400M 族：24 层/d_model 1024/8 heads/d=128、E=4、状态 25.2MB）；硬件（RTX 3050 Ti 4GB、SM86、消费级）；workload（短上下文 decode L128/L512、S=16）；四 config（fused/two_pass × L128/L512）；统计口径披露（E7 n=5 同轨迹相关、p90 0.9865–1.0539；12 采集=3/config 非独立；**无 bootstrap/CI/模型级区间**，OPT-1 未跑）；冻结资产 21/21 哈希核验；E14 为 CPU-only census（kernel-window 口径 ≠ serving TPOT） | `T7` §2/§5；`ea_e14_results.md` §A（TPOT p50 153.69–158.71ms）；`e7_recomputed_stats.json`；`LITERATURE_FULLTEXT_NOTES.md` FT-1 §3.1 |
| **§5 Results and Analysis** | 5.1 三层稀释（分层证据等级：(i) in-situ 0.77–1.34× 符号不稳、模型内核比隔离慢 2–3×，等级中低；(ii) 核仅占 span ~5–11%、stage 优势 raw 1.06–1.09×/conv 归一化 1.11–1.15×，等级高；(iii) rec span 18.6–20.8%、六段和占 profiled wall 52–60%、命名核 4.0–4.3% TPOT（in-window 5.2–5.7%），等级高）；5.2 两级堵塞点（T1）；5.3 Amdahl 区间带（T2；带包住 E7；`amdahl_predicted 1.1026/1.1022` **仅以"被拒绝的朴素假设"身份出现**）；5.4 阶段 share（T3 双口径）；5.5 H1–H8 终裁（T4；计数证伪三处如实：400–600→1,347/1,371、120–200→336、72–168→264；H5 数值窗修正 45–47%→42.5–45.2%；H7 降格结构性并标"EA 重算、非 census 工件"）；5.6 roofline（T5，先验算术）；unattributed 桶=单枚大 gemv2T/step（疑 lm_head）+小 memcpy，非纯小核 | `T7` §1/§3；`ea_formal_results.md` L59–65/L100–102；`ea_e14_results.md` §B/§C/§D/§F |
| **§6 Discussion and Limitations** | 系统级含义（decode 优化应瞄准小核链融合与权重流路径，而非 recurrent kernel 本身）；可复用的"算子→模型收益审计协议"贡献；**局限全清单**：单模型/单 GPU/单 workload、带宽 192GB/s 为厂商 spec 未实测、质量非劣未证（LAMBADA/RULER 未评测）、E14 kernel-window ≠ serving TPOT、profiler 失真、in-situ 层证据等级中低、FT-6 附录为目录级确认（引用其结论须先补读 C.5/J 全文）；OPT-1..4 全部以"增强实验（待新五角色闭环）"占位，**草稿不授权任何实验** | `T7` §5/§6；DA §1.2-2、§1.3-7/8；`ACL_PAPER_GAP_ANALYSIS.md` #3/#6/#7 |
| **§7 Conclusion** | 一句话机制回答（两级堵塞点封顶）；可复用协议贡献；负面结果定位（门槛 FAIL/NO-GO 维持）；未来工作不得隐含已授权实验 | `T7` §1/§4；ACL L39 骨架句 (3) |

---

## 2. 必备图表清单（ASCII/markdown 表，草稿内嵌实现草案）

**T1 两级堵塞点表**

| 层级 | 机制 | 实测值 | 语义标注（图注必带） |
|---|---|---|---|
| (i) wall 级 | host launch/dispatch | 份额 ≥45.0–52.2%（=1−0.4782/0.4814/0.4845/0.5503，4/4 config） | **下界**（CUPTI 膨胀→真实份额可能更高）；MIXED 分支，禁写 LAUNCH_BOUND_CONFIRMED |
| (i) 副口径 | GPU busy | 11.8–13.1%（config 均值） | kernel-window 口径 ≠ profile wall（后者 ~7.6%） |
| (i) 病理 | 小核链 | ~1,347/1,371 kernels/step；三条注册链合计 936/step（336+264+336）；median 8.3–11.7µs | CUPTI 计数口径 |
| (ii) GPU 计算级 | GEMV/GEMM 权重流家族 | 75.0–77.6% GPU exec（MLP 42.5–45.2% > o/gate 16.5–17.8% > qkv 14.7–15.9%） | exec 口径；原始值=**上界** |
| (ii) 对照 | recurrent 命名核 | 9.9–11.5% GPU exec；4.0–4.3% two_pass TPOT（in-window 5.2–5.7%） | 双口径并列，禁跨层相加 |

**T2 Amdahl 区间带表**

| 情形 | named-kernel 口径 | in-window 全核口径 | 备注 |
|---|---|---|---|
| 1.809× 全额兑现 | 1.018–1.019× | 1.024–1.026× | 模型级上界 |
| 核无限加速 | 1.041–1.044× | 1.055–1.060× | 递减上界 |
| stage 级 | raw 1.06–1.09×；conv 归一化 1.11–1.15×（上界 ~1.15×） | — | ≪1.809× |
| E7 实测 | 1.032653×（L128）/1.026383×（L512） | 落于 [named, in-window] 带内 | n=5 同轨迹相关样本，无 CI |
| 朴素 Amdahl | `amdahl_predicted` 1.1026/1.1022（`e7_recomputed_stats.json` 原序转录） | — | **仅以"被拒绝的朴素假设"身份出现** |

**T3 阶段 share 表（双口径并列，两个子表，不做行间映射）**

- T3a span 口径（占六标记段和）：conv 25.6–26.0% ｜ o_norm 22.7–23.8% ｜ gate 15.4–16.1% ｜ mlp 13.0–13.6% ｜ recurrent fused 18.6–18.8% / two_pass 20.7–20.8%
- T3b exec 口径（占 GPU kernel-window exec）：mlp 42.5–45.2% ｜ o/gate 16.5–17.8% ｜ qkv 14.7–15.9% ｜ recurrent 9.9–11.5% ｜ unattributed 7.3–7.9%（疑 lm_head gemv2T 为主）
- 图注必带：两口径并列、**禁跨层相加、禁单引 span 20.8% 当"计算占比"、禁写"recurrent 是瓶颈"**（span 口径 conv/onorm 更大、exec 口径 MLP 最大）；六段和仅占 profiled wall 52–60%。

**T4 H1–H8 终裁表**

| # | 预注册规则 | 计数预测→实测 | 终裁 |
|---|---|---|---|
| H1 | 原始 kernel-sum/TPOT 三分支（<25/[25,75)/≥75%） | 400–600 → 1,347/1,371（**证伪，如实记录、不参与裁定**） | PARTIAL（0.4782/0.4814/0.4845/0.5503 → 4/4 MIXED） |
| H2 | 小核链 median<50µs、exec≪span | 120–200 → 336（被超出） | CONFIRMED（median 9.4–11.7µs；exec 4.1–6.9% vs span 25.6–26.0%） |
| H3 | GEMV+elementwise 链 | 72–168 → 264（被超出） | CONFIRMED（median 8.3–9.9µs；exec 3.3–4.8% vs span 15.4–16.1%） |
| H4 | 同 H3、o_proj 单核较大 | — | CONFIRMED（336/step；median 8.96–11.12µs；**标签修正：o_proj=CUTLASS GEMM 非 GEMV**） |
| H5 | MLP 最大 GPU 计算消费者 | — | CONFIRMED 附修正（exec 42.5–45.2%、**数值窗 45–47%→42.5–45.2%**；span 13.0–13.6%、反差 3.1–3.5×；家族标签 GEMV/GEMM） |
| H6 | roofline gap ~38× | — | CONFIRMED（38.52/38.66/39.68/39.78；先验算术、192GB/s 厂商 spec） |
| H7 | 未标记墙 >10% | — | PARTIAL 降格结构性（exec 口径 unattributed 7.3–7.9%；EA 结构性重算 span 覆盖 77.7–79.9% → 墙级 ~20–23%，**标注"EA 重算、非 census 工件"**） |
| H8 | 非 recurrent stage 差 <5% | — | CONFIRMED（count 差 0.0%；exec 差 0.46pp(L128)/1.47pp(L512)；recurrent 168 vs 192/step） |

**T5 Roofline 表**

| 量 | 值 | 口径 |
|---|---|---|
| 每步权重字节 | 766.1 MB/token | BF16 权重流算术 |
| 带宽 | 192 GB/s | **厂商理论峰值（未实测，§6 声明）** |
| 带宽下限耗时 | 3.990 ms/token | 766.1MB ÷ 192GB/s |
| 实测 TPOT p50 | 153.69/154.27/158.34/158.71 ms（4 config，归属转录自 `e7_recomputed_stats.json`） | E7 |
| gap | 38.5–39.8×（38.52/38.66/39.68/39.78） | TPOT ÷ 下限，按模式分母；**先验算术、非实测带宽** |

**图注红线（每张表 caption 强制六款）**：① 口径标签（span/exec/wall/kernel-window，三者不得互换；② CUPTI 上/下界语义（引原始值必带）；③ census ≠ TPOT/CI；④ 12 采集非独立 + E7 n=5 相关（引到即带）；⑤ r3 排除与 CUPTI 污染标注（引 r3 核时长的表必带）；⑥ 无 speedup/门槛措辞。

---

## 3. 写作红线 → 章节映射（DA §1.3 八条，违反即偏离）

| # | 红线 | 落点章节 | 实施方式 |
|---|---|---|---|
| 1 | 禁 speedup/TPOT 改善/门槛翻转；`amdahl_predicted 1.1026/1.1022` 仅作"被拒绝的朴素假设" | 标题/摘要/§1/§5.3/§7 | 全文无系统收益宣称句式；§5.3 T2 行标注"rejected naive hypothesis" |
| 2 | 1.809× 与 1.032653×/1.026383× 永并列，禁合并单报 | 摘要/§1/§5 开篇/T2 | 每处成对出现；禁几何均值/单一数字 |
| 3 | 12 采集非独立、禁 bootstrap/CI/均值当独立统计；E7 n=5 相关；OPT-1 未跑→不给模型级区间 | §4/§5 全部脚注 | Setup 统计披露段 + 图注红线 ④ |
| 4 | census ≠ TPOT/CI；profile wall ≠ TPOT（~5.34×、kernel-window 3.96–4.00×）；禁跨层相加、禁单引 span 20.8% 当计算占比、禁写"recurrent 是瓶颈" | §3 语义节/§5 图注 | T1/T3 caption 强制；§5.4 双口径并列 |
| 5 | CUPTI 上界语义强制（kernel-sum/TPOT=GPU 份额上界、launch=下界）；r3 核时长必带污染标注 | §3/§5/T1/T4/T5 | 语义定义在 §3 一次、图注逐表引用 |
| 6 | 六篇"不可声称"清单进 Related Work 边界（Triadic/高阶/chunkwise/state-tiling；gated delta rule；KDA kernel/vLLM；"首次高阶/首次三阶 chunk-parallel"；key-norm 步长；erase-write 解耦；**FT-6 GDN-2 附录 C.5/J 正面引用**） | §2 | 每篇一段"claims we do not make"；FT-6 正面引用独立成句 |
| 7 | 单模型/单 GPU/单 workload 局限明示；带宽 vendor spec；质量非劣未证（LAMBADA/RULER）；FT-6 目录级确认（引结论须先补读） | §4/§6 | Limitations 全清单逐条落 §6 |
| 8 | Kimi/KLA 引用标注 server 栈与无阶段归因（FT-3：长上下文 KV-cache 消除收益、server+vLLM、短上下文无收益、与本项目互补；FT-5：FLA 栈、无阶段归因观测） | §2 | FT-3/FT-5 定位句固定措辞，禁包装为本项目方法 |
| — | （随附）草稿不授权任何实验；OPT-3/4 仅"增强实验（待新闭环）" | §6 | OPT 段固定占位措辞 |

---

## 4. 陈旧 "已读全文=0" 清扫清单（7 处，文件+行级；随草稿同一文档提交执行，本 Plan 只读不落）

| # | 文件:行 | 现行陈旧文本 | 修正方向 |
|---|---|---|---|
| 1 | `ACL_PAPER_GAP_ANALYSIS.md` L19 | 资产表 "…**已读全文=0**" | → "已读全文=6（2026-11-30，`LITERATURE_FULLTEXT_NOTES.md`）" |
| 2 | `ACL_PAPER_GAP_ANALYSIS.md` L71 | §6 边界 "…已读全文=0；本文档不授权任何实验。" | → "已读全文=6" |
| 3 | `T7_CLOSURE_MATERIAL.md` L51 | §7 "全文文献（已读全文=0）" | → "已读全文=6、余 4 篇按需补读" |
| 4 | `T7_CLOSURE_MATERIAL.md` L55 | §8 边界 "已读全文=0" | → "已读全文=6" |
| 5 | `RESEARCH_STATUS.md` L6 | 头部 "…已读全文=0；系统门槛 FAIL / NO-GO" | → "已读全文=6"，消除与 L191（§13 已记 0→6）的内部不一致 |
| 6 | `CORE-THINKING.md` L184 | §12 档位表 "1. **已读全文**：当前无（待补）。" | 原地以日期标注更新为 6 并指向文末 §12 档位更新（追加记录保留，不删历史） |
| 7 | `RELATED_WORK.md` L11 | 档位表 "已读全文 … **无**" | → "6 篇（`LITERATURE_FULLTEXT_NOTES.md`；档位更新记录见 §6）" |
| — | `SEAL_48H_LEDGER.md` L77 | §4 边界 "…已读全文=0。" | → "已读全文=6"；**同提交补文献轮小节**（RM 预告的轮末回填，置于 §4 相邻） |
| — | `checkpoints/seal_48h_checkpoint.json` L3 | `"updated_utc": "2026-11-27T07:00:00Z"` | 回填草稿轮实际时戳；语义字段（round/phase/next_task）按 §48.2.1 惯例同提交更新，`permanent_boundary` 块零改动 |

**不动**：`EXPERIMENT_LOG.md` E13/E14 边界行、round1–6 审计报告、`AUDIT_CLOSURE`、`PHASE_REPORT`、T5A 骨架、FORMAL_T3 申请书等全部历史记录（回改即伪造历史）；不动源码/数据/冻结产物。

---

## 5. 执行顺序

1. **草稿（P0，零 GPU）**：按 §1 结构写 `PAPER_DRAFT.md`（红线前置块 + §1–§7 + T1–T5 内嵌 + 摘要）；数值仅从既裁定素材转录（T7/ea_formal/ea_e14/e7_recomputed_stats/census JSON），零新数值；同一文档提交顺带执行 §4 清扫 + ledger 文献轮小节 + checkpoint `updated_utc`。
2. **五角色审计链（按序）**：CA（diff/范围：纯文档、数字与素材逐字一致）→ RM（零 GPU、冻结 21/21 哈希、无运行）→ EA（数值对原始 JSON 逐项复核 + 红线核验）→ DA（§1.3 八条偏离裁定）→ Plan（下一步指针）。任一角色 STOP 则回到草稿修订，不进提交。
3. **提交**：文档-only commit（草稿 + 清扫 + ledger 小节 + checkpoint 台账）；不动源码/数据/冻结产物/历史日志。
4. **OPT-3/4 旁挂待新闭环**：草稿按现口径写作、§6 留"增强实验（待新五角色闭环）"占位（OPT-3 launch-gap 无插桩直测、OPT-4 GEMV/GEMM 权重流 microbench；OPT-1 统计/OPT-2 泛化同口径旁挂）；若所有者启动，须全新五角色闭环（PS 设计签→CA→RM→EA→DA），结果定点强化回填草稿，无需重构。

---

## 6. 边界声明

本计划不改变任何授权状态与永久边界：算子 1.809× 与模型 1.032653×/1.026383× 并列；系统门槛 FAIL/NO-GO 不翻转；Stage7=`BLOCKED_BY_ENV`、Stage8=`CLOSED_NO_GO`；E2/E8 冻结；质量非劣未证；LAMBADA/RULER 未评测；census ≠ TPOT/CI；无 GPU 运行授权（OPT-1..4 均须新五角色闭环）。

报告路径：`reviews/plan_paper_draft.md`。
