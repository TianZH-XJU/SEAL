# 提交后终检 — post_commit_integrity_final（只读核验，2026-11-26）

> 范围：仅核验 `HEAD=221bdc2` 提交后的仓库状态；除本报告外未修改任何文件。
> 结论：**PASS（含 2 项非阻断观察）**。

## 1) 提交/推送/工作树 — PASS

- `git rev-parse HEAD` = `221bdc223bf801c6ebf63a1dd1e9802064dea7ab`（= `221bdc2`）；`git log -1 --oneline` = `221bdc2 Complete dataset/tokenizer module and three-mode quality preservation evaluation`。
- `git ls-remote origin HEAD` = `221bdc223bf801c6ebf63a1dd1e9802064dea7ab	HEAD`，与本地 HEAD 逐位一致 → 已推送。
- 核验时 `git status --porcelain` 无任何输出 → 工作树干净（本报告落盘后自身为唯一新增未跟踪文件）。

## 2) 关键交付物入库 — PASS（data/ 有保留，见观察 A）

`git ls-files` 证据（均在当前 HEAD 中）：

| 交付物 | 入库路径 | 判定 |
|---|---|---|
| FINAL_REPORT.md / PROJECT_STATUS.md / TASK_LOG.md / EXPERIMENT_LOG.md / DECISIONS.md | 仓库根 | PASS（5/5 均入库） |
| dataset_manifest.json | `triadic-gdn-inference/results/manifests/dataset_manifest.json`（同目录另有 benchmark/environment/model manifest） | PASS |
| quality_full.json | `triadic-gdn-inference/results/quality/quality_full.json`（另有 quality_smoke.json） | PASS |
| data/ 五目录 | 工作树 `triadic-gdn-inference/data/`：`wikitext2`、`wikitext103`、`lambada`、`pg19_subset`、`ruler_generated`（共 14 文件） | **保留**：五个目录在工作树齐备，且逐文件 SHA256/bytes 被已入库的 dataset_manifest.json 固定（`total_bytes=168862321`、`within_5GB=true`）；但原始文件被 `.gitignore:19 data/` 排除，**未 git 入库**（设计为可脚本重建） |
| checkpoints/tokenizer 四文件 | `triadic-gdn-inference/checkpoints/tokenizer/`：`tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`、`tokenizer.model` | PASS（4/4 入库，哈希见 manifest） |
| reviews/ 审计与 RM 报告 | `reviews/` 共 20 份：code_audit_{dataset,quality,stage_a}、code_auditor_init、data_analyst_{dataset,e3,e4,e5,e6,e7,init,quality}、experiment_auditor_init、plan_supervisor_init、runtime_monitor_{dataset,dataset_r2,e6_r2,e7,init,model_download,quality} | PASS |

## 3) 全仓不当表述检索 — PASS（0 违规）

- **质量保持性写成 NLP 贡献**：全仓命中均为否定/禁止语境，未发现肯定式宣称。关键证据：`FINAL_REPORT.md:5,27`「不得宣称端到端加速或 NLP 贡献」「不得据此宣称 NLP 贡献」；`DECISIONS.md:19`、`PROJECT_STATUS.md:24`、`EXPERIMENT_LOG.md:133` 均「不宣称 NLP 贡献」；`run_quality_eval.py:4-5,182` 与 `quality_full.json:105` `scope="quality preservation only; does not reverse system NO-GO"`；`reviews/code_audit_quality.md:13,88`、`data_analyst_quality.md:14,46-47` 明确「未发现宣称」「绝对 PPL/EM 不是方法贡献」。`data_analyst_dataset.md:15`「数据集就绪 ≠ 系统/NLP 收益成立」。
- **翻转系统 NO-GO**：未发现。`FINAL_REPORT.md:3` 结论仍为「NO-GO」、`:26`「系统加速 ≥10%：FAIL」、`:43`「系统门槛 NO-GO 不变」；`DECISIONS.md:18`「Go/No-Go = NO-GO（系统门槛）」；`code_audit_quality.md:89`「NO-GO 未翻转：通过」。
- **宣称 ≥10% 系统加速**：未发现肯定式表述。所有 `≥10%` / `系统加速` 命中均为诚实否定/边界：`未达成`、`FAIL`、`无任何 ≥10% 加速`、`0 个加速负载`、`不得宣称系统加速`（`CORE-THINKING.md:6`、`archive/.../FINAL_STATUS.md:5/13`、`final_completion_audit*.md`、`post_commit_integrity_check*.md` 等）；唯一阈值常量 `SPEED_MIN = 1.10` 为脚本常量，非宣称。

## 4) FINAL_REPORT.md 并列与限制记载 — PASS

- **并列 1.809× / 1.03×**：`:7` 算子 p50 56.32µs、相对 two-pass 101.89µs = **1.809×**；`:8` 真实 383M checkpoint TPOT **1.03265×(L128)/1.02638×(L512)**、「算子收益只传递约 4%」；`:16/:21` 证据表并列；`:43` 明确「算子级 1.809× 与模型级 1.03× 必须**并列报告**」。
- **质量保持性**：`:27`「仅模式间保持性成立」、三模式 NLL=10.7862/10.7863/10.7844（极差 0.018%）、relative_to_oracle≈0.993、「fused 未引入可测质量退化」；`:43`「在 WikiText teacher-forcing 上证明三模式间无质量退化」。
- **EM 协议限制**：`:27`「LAMBADA 20 与 RULER 4K–64K×2 的 EM 三模式全 0，因评分协议输入/标签错位且可能截断 needle，判为协议不可答/未评测，不得当质量等价或失败」；`:43`「LAMBADA/RULER 因协议限制未形成可用质量证据」；另记 PG-19 仅 3 本、wikitext103 与 w2 同文件、logits 级 BF16 未闭环。

## 观察（非阻断，不改变 PASS）

- **A**：`data/` 五目录未 git 入库（`.gitignore:19` 排除、可脚本重建），但已由入库 manifest 逐文件哈希固定；若终检口径严格要求“原始数据集文件入库”，该项应单独记为 FAIL，请主会话确认口径。
- **B**：`PROJECT_STATUS.md:4` 仍写旧 HEAD `94302a8…`「本轮代码/报告尚未提交」，为提交后文案滞后（不影响本报告四项核验，建议主会话后续同步）。

## 判定

**PASS** — 第 1、3、4 项完全通过；第 2 项交付物齐备且在册，data/ 以 manifest 哈希固定方式交付（观察 A 待口径确认）。
