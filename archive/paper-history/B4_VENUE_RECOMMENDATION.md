# B-4 投稿出口匹配度分析（纯 CPU，决策即闭环）

> 日期：2026-12-01。依据：`PAPER_DRAFT.md` v1.0 投稿候选 + `ACL_PAPER_GAP_ANALYSIS` 终态（✅5/◐3/✗2）+ `reviews/da_final_closure_verdict.md` 证据画像。本文件为决策建议文档，不运行 GPU、不改源码。

## 1. 证据画像（决定出口匹配的硬事实）

| 事实 | 数值/状态 |
|---|---|
| 出口分类 | `NEGATIVE_RESULT_WITH_MECHANISM`（四层证据链完整互恰） |
| 核心结果 | 算子 1.809× → 模型 1.026–1.033×；机制三层稀释 + 两级堵塞点 + 双直测确认 |
| 覆盖 | 单模型（E4 Triadic GDN 400M）、单 GPU（RTX 3050 Ti 4GB SM86）、L128/L512 |
| 统计 | E7 n=5 相关样本无 CI；T3 n=3 非独立；OPT-3 8/8、OPT-4 双分支如实 |
| 质量 | 非劣未证、LAMBADA/RULER 未评测 |
| 文献 | 10 篇全文级（相关工作全覆盖） |
| 可复现 | 完整 artifact 包（fingerprint/index/reproduction guide） |
| 方法论贡献 | 预注册三分支裁定 + CUPTI 上界语义 + 预测证伪留痕——"kernel 收益能否传导到系统级"的事前检查协议 |

## 2. 出口匹配度矩阵

| 出口 | 匹配度 | 理由 | 用户门控解锁后的升级路径 |
|---|---|---|---|
| **系统类 workshop**（如 MLSys-adjacent、Efficient ML workshop） | **★★★★☆ 首选（当前状态可投）** | 机制完整、方法论可复用、单模型/单 GPU 在 workshop 级完全可接受；负面结果+机制正是该类 venue 的核心叙事；无 CI 在系统 workshop 常见 | 质量评测 + 统计增强后可升主会 |
| **Findings of ACL/EMNLP/NAACL** | **★★★☆☆ 次选（当前状态可投，过审不确定）** | NLP 会议的 Findings 通道对"分析型系统负面结果"接受度中等；单模型/单 GPU + 无质量评测是主要弱点；Related Work 10 篇全文是加分项 | 泛化（第二模型）+ 质量解冻后竞争力显著上升 |
| **ACL/EMNLP 主会** | **★★☆☆☆ 暂不建议直接投** | 主会需要至少统计 CI 与多模型/多硬件泛化——当前两项均为用户门控；单 venue 否决风险高、浪费一个投稿周期 | T4 统计（30 paired + CI）+ OPT-2 泛化 + 质量评测三项全解锁后可升 ★★★★☆ |
| **技术报告 / arXiv preprint** | **★★★★★ 保底（随时可发）** | 证据链完整、artifact 齐备、诚实披露充分；无 venue 风险 | 不适用（无升级路径需要） |

## 3. 建议

1. **当前（不依赖任何用户门控项）**：以 `NEGATIVE_RESULT_WITH_MECHANISM` 投 **系统类 workshop**，或先挂 **arXiv preprint** 占据优先权。
2. **用户门控三项全解锁后**（泛化 + T4 统计 + 质量评测）：升 **Findings→主会** 路径——届时十维度达 ✅8+/◐2，主会竞争力 ★★★★☆。
3. **无论选哪个出口**：论文标题与叙事骨架已备（三个英文候选，`PAPER_DRAFT.md`）；提交前只差 LaTeX 化（纯机械工作）。

## 4. 决策栏

- **默认建议**（无用户输入时）：`WORKSHOP_OR_ARXIV_FIRST`——理由：单模型/单 GPU + 无 CI 在主会是可预期弱点，不浪费主会周期；workshop/arXiv 立即可发，后续升级无损。
- 若用户偏好 NLP venue：`FINDINGS_OF_ACL` 可直接投，过审风险自担。

---
本文件为决策建议，不改任何实验/冻结/授权状态；永久边界不变。
