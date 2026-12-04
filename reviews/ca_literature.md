# CA 审计报告：全文文献阅读步骤（HEAD 2a89af9）

- 审计人：Code Auditor (CA)
- 日期：2026-11-30
- 对象：`LITERATURE_FULLTEXT_NOTES.md`（FT-1…FT-6）、`RELATED_WORK.md` §6、`RESEARCH_STATUS.md` §13
- 方法：逐条对照原始论文全文（核心论文 a11y 快照 `C:\Users\zyc\AppData\Local\Temp\opencode\fulltext_triadic_2609_36529.txt`；6 篇 webfetch 全文存档 `C:\Users\zyc\.local\share\opencode\tool-output\tool_22bb*`，2026-11-30 17:10–17:12 落盘）+ git 取证 + 本地 vendored 源码复验。未改任何源码/数据/其他报告，未运行 GPU。

## 1. 技术准确性抽查（超额完成：6/6 条全部核验，非仅 3 条）

| 条目 | 笔记声明 | 原文核验结果 |
|---|---|---|
| FT-1 式 2 | `S_t = S_{t-1} + k⊗k'⊗v`，`o_t = S_t ×₁q ×₂q'` | **逐字相符**（快照 L283-340，标注 "(2)"）；"第二 key 只加两个投影"相符（L379-386） |
| FT-1 式 5 | 联合 key 展开等价 key 维 d·E 的 GDN | **逐字相符**（L686-701："corresponds to Gated DeltaNet with a key dimension of d·E…with a per-slice scalar decay"，标注 "(5)"） |
| FT-1 式 7/8 | chunk 内代价 C²(d+E)；value 轴 32 列一块、全部 E slices 驻寄存器、E=8 状态 512KiB=Hopper SM 寄存器文件 2× | **逐字相符**（L886-945："forming the matrix costs C²(d+E)"；L1017-1023："blocks of 32 columns…all E slices…512 KiB in FP32, twice the register file of a Hopper SM"，标注 "(8)"） |
| FT-1 §3.1/§3.5 | 400M=24 层/1024/8 heads/d=128；E=8 +1.2%；H100、CuTe vs FlashQLA(TileLang) vs FlexAttention、E=8@64k 5.1× | **全部相符**（L1039-1069、L1758-1793："reaching 5.1 times faster at 64k"）；"表 1 状态 25.2MB"= 论文 Table 1（caption 明示 "State in MB (assuming 2 bytes per entry)"，E=4 行=25.2），与 `DEV-EXECUTION-PLAN.md:243` 的 48MiB（FP32/4 字节口径）不矛盾 |
| FT-2 式 10 | `S_t = S_{t-1}(α_t(I−β_t k k^ᵀ)) + β_t v k^ᵀ` | **逐字相符**（GDN 论文 §3.1 Eq.10，含 S_{t-1} 左乘次序）；式 4–7 WY/UT（式 6 为 UT transform T 矩阵）、式 8–9 chunkwise、§3.3 F/G+Γ、表 1 test-time SGD+adaptive weight decay、§3.2 三条 S-NIAH 结论——均相符 |
| FT-3 式 1 | `S_t = (I−β_t k k^ᵀ) Diag(α_t) S_{t-1} + β_t k v^ᵀ`，通道级 Diag | **逐字相符**（Kimi Linear §3 Eq.1）；"refines GDN's scalar decay by…Diag(α_t)"相符；DPLR 特化 ✓（§3.2 "nearly 2× speed of DPLR"≈"约 100%"）；3:1/48B-A3B/1.4T/KV 省至 75%/图 1(b) 6.3×@1M ✓ |
| FT-4 定理 3.1/4.1 | 前缀充分统计量 (S^K, C^QV, m^Q) + 交叉摘要 (G, h)；O(d²+d·dv)/token；scan 精确匹配串行；§7 三阶扩展 | **全部相符**："Theorem 3.1 (Masked streaming identity for second order)"；"Theorem 4.1 (Scan equivalence: serial vs. (decayed) associative scans)"；O(d²+d·dv)（L156/244）；"cross-summaries" 术语相符（L539）；§4.1 monoid/§4.2 masked semidirect product；§7 三阶 streaming+chunk-parallel ✓ |
| FT-5 式 3 | `β_t = η_t/(‖k_t‖²+ε)` | **逐字相符**（KLA Eq.3）；定理 1 "Projection, line search, and normalized SGD" ✓；"kernel changes only through B=Diag(β₁,…,β_C)"=笔记"仅 B 矩阵不同" ✓；0.4B 参数/1B tokens（SlimPajama）PPL 8.09 vs GDN 8.50（"improves…by 0.41"）✓；32K decode 3.54 vs 1.65 tok/s、2.1×、batch=1、prefill 几乎相同 ✓ |
| FT-6 式 10 | `S_t = (I − k_t(b_t⊙k_t)^ᵀ) D_t S_{t-1} + k_t(w_t⊙v_t)^ᵀ`，erase(key 轴)/write(value 轴) 解耦 | **逐字相符**（boxed Eq.10；b_t∈[0,1]^dk erase、w_t∈[0,1]^dv write）；退化链逐字相符："recovers KDA exactly when b_t=β_t·1, w_t=β_t·1…recovers Gated DeltaNet by further setting α_t=α_t·1"（L270）；1.3B/100B FineWeb-Edu、RULER S-NIAH/MK-NIAH、附录 C.5/J 标题均存在 ✓ |

**结论**：可核验的公式/定理/数值全部逐字或实质相符，未发现任何过度简化成错误的表述；"全文无 decode 分析"类负向声明亦经全文检索证实（Triadic 与 HLA 存档中 "decode/TPOT/prefill" 命中数 = 0）。

## 2. 档位诚实性

- **FT-6 附录 C.5/J**：笔记明写"目录级确认；本次未逐字核读两节内容，如实标注"——诚实且偏保守（存档文本实际含两节全文，作者未冒充已读）。两节内容核验为 Blackwell SM100 kernel 级延迟对比（batch 1–16、8K prefix），与笔记"无 kernel→模型 TPOT 阶段归因、无消费级 GPU 分析"的定性一致。
- **"已读全文=6" 与阅读方式相称**：磁盘证据齐全——核心论文 a11y 快照（204,982 字节，2026-11-30 17:09:58）+ 6 篇 webfetch 全文存档（112–218KB，17:10–17:12，提交前 1–3 分钟）逐一对应 6 篇论文，且均为完整 HTML 全文（本 CA 直接以之完成上表核验）。阅读深度声明（"式 1–8/1–10 逐条核读"）有实质支撑：所有抽查公式逐字命中。**无夸大**。
- 其余 4 篇（DeltaProduct/KDN/CCQ/SDM）明示仍为摘要级、不用于数学推导判断——边界沿用 §2，诚实。

## 3. 范围合规

- `git show --stat 2a89af9`：仅 3 文件、+84 行、0 删除（LITERATURE_FULLTEXT_NOTES.md 新增 70 行；RELATED_WORK.md 追加 §6；RESEARCH_STATUS.md 追加 §13）；`git status --porcelain` 干净，无未提交改动。
- 零代码改动：kernel/实验/冻结产物均未触碰；DECISIONS.md、授权状态、永久边界、NO-GO 判定无任何变化（三个文档均自声明且经 diff 证实）。**合规**。

## 4. 与既有仓库证据一致性

- **FLA 无 `fused_recurrent`**：本 CA 对 `triadic-gdn-inference/third_party/flash-linear-attention/fla/ops/triadic_gdn/` 独立复验 grep 计数 = 0（目录仅 chunk/chunk_bwd/chunk_fwd/naive/__init__ 五文件），与 `RELATED_WORK.md` §3 原结论一致。
- **CuTe SM90+ 互证不矛盾**：vendored `cute-triadic-gdn/README.md`："Hopper (H100, sm90) and Blackwell (sm100/sm103)"；论文快照 L3973："We implement the chunkwise form for Hopper GPUs in the CuTe DSL of CUTLASS"——与 FT-1 定位含义①"原论文 kernel 全是 chunkwise 训练内核（CuTe、SM90+），无 recurrent decode kernel"互证成立。
- **笔记引用的本项目数字**（综合结论 #3 的 45–52% wall、75–78% GPU exec、~10% GPU exec/~4-5% TPOT、1.809×→1.02-1.06×）与 `ACL_PAPER_GAP_ANALYSIS.md` 统计口径（L39，E14 裁定值 45.0-52.2%/75.0-77.6%/9.9-11.5%/~4-5.7%）逐项吻合，且笔记取的是偏保守侧，无拔高。

## 5. 贡献归属方向

- 六条 FT 均含明确"不可声称"清单（不可发明 Triadic/高阶/chunkwise/state-tiling、gated delta rule、KDA kernel/vLLM、首次三阶 chunk-parallel、key-norm 步长、erase/write 解耦），方向全部正确；FT-6 还主动要求在论文 related work 中正面引用 GDN-2 的 decode kernel 存在性。
- 未发现反向让渡：本项目独有结论（短上下文消费级 GPU decode 阶段归因、fused kernel 三层稀释）在 6 篇论文中确无对应物（各存档全文检索证实），笔记将其保留为本项目空白，且未把他人数值/方法记入本项目名下。

## 6. 发现与建议（均为低严重度，不阻塞）

1. **FT-3 毫秒小数不可溯源（低）**：正文仅说 "6× faster"，图 1(b) 标注为 6.3×；笔记括注 "1.84ms vs 11.48ms/token" 在存档全文中不存在，且 11.48/1.84≈6.24 与 6.3× 微差——应删除该小数或标注为"图轴读数估计"。
2. **FT-4 引号内非逐字引文（低）**："deliberately focus on algorithmic structure and implementation" 在存档全文中无逐字对应，属转述；建议去掉引号或改为转述句式。实质结论（算法结构论文、无 decode/消费级 GPU 分析）经 0 命中检索证实无误。
3. **跨文档陈旧（低，建议后续同步，不属本提交范围）**：`CORE-THINKING.md` §12 仍写"已读全文：当前无（待补）/仍全部未读全文"；`ACL_PAPER_GAP_ANALYSIS.md` 表行 #8 仍写"已读全文=0"（且该行原标 "◐ 弱" 与 RESEARCH_STATUS §13 "由 ✗ → ◐" 的起点表述不一致，系该文件行/段落口径的既有歧义）。本次只读步骤未改两文件是对的；建议下一次文档提交统一同步。
4. **快照归档措辞（极低）**：笔记头部的 `fulltext_*.txt` 快照模式仅核心论文有对应文件，其余 5 篇全文在 webfetch tool-output 存档（头部已同时声明，`RELATED_WORK.md` §6 "快照存档在 opencode temp" 宜同样限定指核心论文）。

## 7. 结论

**PASS**。核心公式（FT-1 式 2/5/8、FT-2 式 10、FT-3 式 1、FT-4 定理 3.1/4.1、FT-5 式 3、FT-6 式 10）全部逐字核实，档位声明与磁盘证据相称且 FT-6 目录级披露诚实，范围合规（3 文档 +84 行、零代码、边界不变），与 FLA/CuTe/ACL 差距分析等既有证据互证无矛盾，贡献归属方向正确。上述 4 项为精度打磨与后续同步建议，可在下一次文档提交顺带处理，不构成对本工作流产物的否决。

---

*本报告为 CA 只读审计产物，仅写入 `reviews/ca_literature.md`。*
