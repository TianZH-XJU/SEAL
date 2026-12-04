# Round 6 CA 审计（1/4，串行首位）— 只读

- 对象：`ACL_PAPER_GAP_ANALYSIS.md`（未跟踪新文档，文档级差距分析，无代码改动）。
- 基线：HEAD `3b7c54f107586d6cbfaccdf5e41712167661305b`；`git ls-remote origin refs/heads/main` 同 SHA（local/remote 一致、0/0）；`git status --porcelain` 仅 `?? ACL_PAPER_GAP_ANALYSIS.md`（即受审文档本身）；无 kernel/state/模型/冻结产物改动；全仓 `formal_*` 产物=0（glob 复核）。未运行 GPU，未改源码/数据/其他报告。

## 1. 事实证据逐项核对（引用 → 实况）

| 文档引用 | 仓库实况 | 判定 |
|---|---|---|
| 算子 1.809×（bv16/w8）、0 spills、state 6→4 MiB、launch 2→1 | `two_pass_rerun.json` p50=101.888µs ÷ `fused_bv16_w8.json` p50=56.320µs = 1.809×；`fused_bv16_w8_profile.json` `fused_n_spills=0`；读+写各 2,097,152B=4MiB、`launch_count=1`；`FINAL_REPORT.md:7` 同口径 | 一致 |
| E7 L128 1.032653× / L512 1.026383×，n=5 同 state 轨迹、顺序固定 | `e7_recomputed_stats.json` 1.032652685…/1.032383237… 逐位吻合；`decode_check_L*_S16.json` 每 mode 5 样本；执行树 §0「同一 state 轨迹上的相关样本」、T4 草案 §5「n=5 相关样本、顺序固定」 | 一致 |
| Gate A 7 标签（6×ok count=96 + derived host gap）、finite、state=24、rel_logits=0.0 | `gateA_summary.json`（7 标签、finite=true、state_count=24）、`gateA_fused_r1_meta.json`（6 stage 各 count=96 + host gap derived）、`phase1_correctness_state_snapshot.json`（rel_logits=0.0<0.05）、PS §47.1 同口径 | 一致 |
| `formal_*` 产物=0 | 全仓 glob `**/formal*` 无命中 | 一致 |
| RELATED_WORK：10 篇摘要（核心1+相关9）、9 类重叠风险、已读全文=0 | `RELATED_WORK.md` 证据分级表（合计 10 篇）、§4.2 恰列 9 类、§4.1「仍未读全文」 | 一致 |
| FLA `triadic_gdn/` 无 `fused_recurrent`（grep=0）、CuTe 仅 SM90/100/103 | 独立 grep vendored 目录 0 命中；`cute-triadic-gdn/README.md` 仅 Hopper/Blackwell | 一致 |
| tokenizer pinned `d02ad6cb…` | `gateA_fused_r1_meta.json:17` `d02ad6cb9dd2c2296a6332199fa2fdca5938fef0`；FORMAL_T3 §3 同 | 一致 |
| 审计链 R1–R5 四角色 + PS §41–§47、66 份报告 | `reviews/*.md` 实数 66；`round{1..5}_{ca,rm,ea,da}.md` 齐全；PS §41–§47 章节实存 | 一致 |
| Amdahl 6% 是假设算例 | `RESEARCH_STATUS.md:111`「若占比 6%…只是解释性计算，不是实测占比」 | 一致 |
| E4 383M、RTX 3050 Ti 4GB SM86 | `FINAL_REPORT.md:8`「真实 383M checkpoint」；`environment_manifest.json` RTX 3050 Ti Laptop | 一致 |
| `FINAL_REPORT.md` 约 4.4k 字符（证据列「文件长度已实测」） | 实测 **4007 字符（UTF-8，6039 字节）** ≈ 4.0k，非 4.4k | **不一致（见 F1）** |

## 2. 10 维度状态标记核对

1 ✅（D1）/ 4 ◐（D4、D5、D8、D9）/ 5 ✗（D2、D3、D6、D7、D10）：计数与逐项支撑相符。D2/D3 的 ✗ 由 `formal_*=0`、E7 n=5 相关样本、T4 未跑实据；D6 单模型/单 GPU；D7 LAMBADA/RULER 未评测且 tokenizer 已 pin；D10 无草稿无图（全仓无论文图表）；D5 的 FLA/CuTe 已独立复核。未见夸大（未把 Gate A 当机制证据，§2 明写「Gate A 只是 n=1 标记可用性」），亦未见贬低（D9 ◐ 与日志/trace/合同实况相符，全仓无一键复现打包）。判定：**状态标记与实况相符**。

## 3. 计划 P0–P5 依赖与门槛核对

- P0=PS 明确 YES，标注「你/PS 决策（**当前唯一硬阻塞**）」：与 PS §47.2/§47.5（正式 T3 一律 BLOCKED 须新审批、仅可准备审批材料）、`FORMAL_T3_APPROVAL_REQUEST.md`（NOT AUTHORIZED、生命周期含 PS YES）、执行树 §11 一致；「不可由主进程自行授权」表述成立。✓
- P1（P0 + 完整 RM；S=8、每配置 3 次非独立短采；三分类出口）：与 FORMAL_T3 §2/§3/§6、PS §47.3 逐项一致。✓
- P2 前置写「P1 完成」：`T4_PAIRED_TPOT_PROTOCOL_DRAFT.md:3` 前置为「正式 T3 完成且**获新 PS YES**」，30 blocks/AB/BA/CI 对 1.2×/跨门槛≤50 等内容本身全部一致，**唯前置列漏「新 PS YES」**（F2）。
- P3 前置写「P1 有可干预机制 + P2 基线」：`T5A_OPTIMIZATION_PROPOSAL_SKELETON.md:3` 前置为「…+ **新 PS YES**」；T6 亦须新审批（执行树 §11 行 6–7）。内容（单一可证伪提案、≤2 轮、T6 复测、`NEGATIVE_RESULT_WITH_MECHANISM` 收口）与骨架/执行树 §7–§9 一致，**唯前置列漏「新 PS YES」**（F3）。
- P4/P5 为并行/收尾规划，量级为估计，不构成授权宣称；全文明示「本文档不授权任何实验」。✓

## 4. 永久边界与越界核对

§6 边界逐项在仓：1.809× 与 1.032653×/1.026383× 并列（FINAL_REPORT:7–8/45）；系统门槛 FAIL/NO-GO（DECISIONS:18）；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`（PROJECT_STATUS:28）；E2/E8 冻结（golden_manifest 16 行）；质量非劣未证、LAMBADA/RULER 未评测、已读全文=0（多文档一致）。未把规划当进度（P0–P5 均以「计划/门槛」表述，无 DONE/授权字样），未把 Gate A n=1 当机制证据，未触碰台账/checkpoint/原始产物。✓

## 结论

**CHANGES_REQUIRED**（3 处，均为纯文档修订，不涉及源码/GPU/授权/永久边界；修毕可直接进入 RM → EA → DA）：

- **F1（L22，事实错误）**：`FINAL_REPORT.md`「约 4.4k 字符」改为「约 4.0k 字符（6,039 字节 UTF-8）」——实测 4007 字符；该行证据列自述「文件长度已实测」，实测值不得写 4.4k。
- **F2（L56，P2 前置不全）**：「P1 完成」→「P1 完成 + 新 PS YES」；T4 草案 L3 明文前置含「获新 PS YES」，且 T4 须 Smoke + CA/EA/PS（执行树 §11）。
- **F3（L57，P3 前置不全）**：「P1 有可干预机制 + P2 基线」→「…+ 新 PS YES」；T5a 骨架 L3 前置含「新 PS YES」，T6 复测另须新审批。P0 行「当前唯一硬阻塞」表述本身准确（指当前时点），无需改动。

其余全部核对项（算子/E7/Gate A/文献/tokenizer/审计链/状态标记/边界）与仓库实况一致，无夸大或贬低；工作树无越界改动。

## 复审闭环（Round 6 CA 复核，只读）

- **F1 已闭环**：`ACL_PAPER_GAP_ANALYSIS.md` L22 现为「实测 4,007 字符 / 6,039 字节」，与本 CA 独立实测（UTF-8 4007 字符、6039 字节）逐位一致，原「约 4.4k 字符」误值消除。
- **F2 已闭环**：L56（P2 前置）现为「P1 完成 + **新 PS YES**」，与 `T4_PAIRED_TPOT_PROTOCOL_DRAFT.md:3`（正式 T3 完成且获新 PS YES）一致。
- **F3 已闭环**：L57（P3 前置）现为「P1 有可干预机制 + P2 基线 + **新 PS YES**（T5b/T6 各须单独审批）」，与 `T5A_OPTIMIZATION_PROPOSAL_SKELETON.md:3` 及执行树 §11 行 6–7（T5b/T6 须新 CA/EA/PS）一致。
- 复核基线：HEAD 仍 `3b7c54f107586d6cbfaccdf5e41712167661305b`；`git status` 仅未跟踪 `ACL_PAPER_GAP_ANALYSIS.md` 与本报告；除上述 3 行外文档其余内容（含 §6 永久边界、P0 唯一硬阻塞表述、10 维度标记）逐行未变；无 GPU、无源码/数据/台账/checkpoint 改动、无 `formal_*`。

**复审结论：PASS**（F1–F3 全部闭环，可交付 RM → EA → DA 串行审计）。
