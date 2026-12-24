# SEAL b 系列联合收尾签认（五角色合并，轻量轮）

> 收尾审计员：CA+RM+EA+DA+Plan 合并签认。日期：2026-12-01。对象 HEAD `643a217`（实核 local==origin/main、`git rev-parse` 逐位一致、工作树 dirty=0）。
> 性质：只读取证（git diff/stat、冻结清单独立重哈希、nvidia-smi 快照、arXiv 10 条 abs 页外部核验）；不运行 GPU、不改源码/数据/其他报告；唯一写入 = 本文件。

## 0. 联合结论

**`B_SERIES_CLOSED`** — CA PASS / RM PASS / EA PASS / DA `CPU_SET_EXHAUSTED_VERIFIED`（附两条非阻塞残留，见 §4）/ Plan PASS。

## 1. CA — PASS

- **b-1/b-2/b-4 纯文档**：三提交（`3393b72`/`5a88846`/`643a217`）stat 实核仅触 `.md/.json`（LITERATURE_FULLTEXT_NOTES、RELATED_WORK、PAPER_DRAFT、ACL_PAPER_GAP_ANALYSIS、B4_VENUE_RECOMMENDATION 新增、SEAL_48H_LEDGER、checkpoint json），零源码/冻结产物；b-1 v0.5→v1.0 diff 逐行复核为纯文字（Related Work 扩段 + Baseline fairness 段 + 4 条 References + footer），无新数值。
- **PAPER_DRAFT v1.0 vs E13–E16 逐项一致**：4.0-4.3%/5.2-5.7%（E13）、span 18.6-20.8%、in-situ 0.77-1.34×、raw 1.06-1.09×/归一 1.11-1.15×、Amdahl 1.018-1.026×/1.041-1.060×、阶段 share 六行逐字；≥45.0-52.2% 下界 + 直测 47.39-53.64% 并列 + D=1.864-2.110 + 8/8（E15）；75.0-77.6% / MLP 42.5-45.2% / qkv 14.7-15.9% / o-gate 16.5-17.8% / recurrent 9.9-11.5%、1,347-1,371 kernels、936=336+336+264、busy 11.8-13.1%、roofline 3.99ms、38.5/39.8/38.7/39.7× 算术自洽（E14）；OPT-4 r1 0.5683/r2 0.6253、gate_up 1.67×、反事实 <0.60、lm_head 0.955/0.957、isolated 6.3-8.3%（E16）；H1-H8 终裁含三处计数证伪逐字；1.809× 与 1.032653×/1.026383× 并列；56.3/101.9µs、失真 5.34×/3.96-4.00×、底层带 3.91-4.25% 均溯源台账（§8 EA N2）。头部红线"no new numbers"成立。
- **References 10/10 外部核验一致**：10 条 abs 页逐条抓取比对，作者名单全部一致（含 Kimi Team 团队署名口径、SDM 十人顺序、GDN-2 Choi= Y. Choi）。附注：383M/400M 并存系"实测参数 vs 源文配置名"，与 CORE-THINKING/FT-1 记录一致，非矛盾。

## 2. RM — PASS

- **本轮确无 GPU**：nvidia-smi 实测快照 RTX 3050 Ti **0% util / 9 MiB**（空闲）；三提交无代码/产物/run-log 改动（仅文档）。
- **冻结 22 项独立重哈希**：对照 `logs/48h/frozen_before_opt4_full22.txt` 逐项 SHA256 重算 **22/22 = 0 mismatch**（含 model.safetensors `295ECD66…`、e7_stats `5CB32741…`、census `EEC5B7ED…`，两份根目录 md 亦核对一致）。

## 3. EA — PASS

- **FT-7..FT-10 抽 2 条对全文外部核验**：FT-8（KDN 2609.07816v2）线性高斯 SSM/Kalman 增益、isotropic 代理坍缩回 delta rule、Diagonal O(d_k)/Isotropic O(1)、对数深度结合扫描、750M/1.3B——与 arXiv 记录一致；FT-9（CCQ 2606.01294v2）二阶 Taylor 曲率=运行 key 协方差、只改读步、可组合骨干、EMNLP 2026——一致（附带 FT-7/FT-10 亦一致）。FT-3 的 6.3× 标注"图轴读数、非正文数字"，与正文"up to 6 times"如实并存，不构成夸大。
- **b-4 矩阵如实**：证据画像表逐格与冻结值/边界一致；无夸大——主会 ★★☆☆☆ 明示"暂不建议"并列单模型/单 GPU/无 CI/无质量为弱点，workshop/arXiv 评级以 venue 常态论证，arXiv 保底不涉竞争力宣称；"10 篇无 decode 阶段归因"与外部核验方向一致。

## 4. DA — `CPU_SET_EXHAUSTED_VERIFIED`（两条非阻塞残留）

- b-1✅（v1.0 候选+公平性+References）、b-2✅（6→10 全文）、b-4✅（出口矩阵+默认建议）、b-3 记账✅（ledger §11 已补、统计口径行终态 ✅5/◐3/✗2 与维度表逐行一致）。**无未做的自主研究/分析/决策项**。
- **用户门控三项如实分离**：a-1 泛化、a-2 T4/OPT-1 统计、a-3 质量解冻——checkpoint `next_task=USER_GATED_ONLY_...`、ledger §11/§12、B4 决策栏、PAPER_DRAFT footer 四处一致。
- **无"已投稿/已接收"误写**：全仓 grep 零命中；v1.0 头部明示 "Submission Candidate … not submitted anywhere"；B4 用"可投/随时可发"能力语态。
- 残留（不触任何裁定值，可并入已声明的 LaTeX 机械步）：①`ACL_PAPER_GAP_ANALYSIS.md` #8 行/§6 边界仍写"已读全文=6、还需补读 4 篇"，与 b-4 统计口径行/checkpoint `full_text_read=10` 陈旧不一致（前 DA b-3 同款瑕疵的残余），且口径行留有句中自改痕迹（终值正确）；②前 DA b-1 枚举中的三张图（两级堵塞点分解/census family/E13 稀释锚点）未生成——穷尽判定仅在"图表归入 LaTeX 机械工作"的定义下成立（T1-T4 表格数据已齐，图可由既有 JSON 机械导出）。

## 5. Plan — PASS

- **终态指针清晰**：checkpoint `B4_DONE_CPU_REACHABLE_SET_EXHAUSTED`→`USER_GATED_ONLY_GENERALIZATION_T4_QUALITY`；ledger §12"剩余仅用户门控三项 + LaTeX 机械工作"；ACL #10"剩余=LaTeX 化（纯机械）"；B4 §3 出口无关的标题/骨架就绪声明——四处互恰，无歧义指针。
- **`WORKSHOP_OR_ARXIV_FIRST` 合理落盘**：B4 §4 决策栏含理由（主会可预期弱点不浪费周期）、备选（FINDINGS_OF_ACL 自担过审风险）、升级路径（三项解锁→Findings→主会 ★★★★☆）；与 ACL 差距分析 §5 及前 DA b-4"系统/分析向 track 备选"一致。

## 6. 联合签认

五视角全过、永久边界零漂移、四层证据链完整支撑 `NEGATIVE_RESULT_WITH_MECHANISM` 候选。**终裁：`B_SERIES_CLOSED`**（HEAD `643a217`；两条非阻塞残留随 LaTeX/venue 格式化文档提交顺带清偿，不构成重开 CPU 集的理由；用户门控三项与 LaTeX 机械工作为唯一剩余）。

> 落款：联合收尾审计完成。本报告为唯一写入；只读，未运行 GPU。
