# 代码审计 — 质量评测脚本

- 日期：2026-11-26；角色 Code Auditor（只读）；未改源码/数据；本报告为唯一写入。
- 对象：`triadic-gdn-inference/scripts/run_quality_eval.py`；证据 `results/quality_smoke.log`、`results/bridge_logits_diag.log`、`results/quality_smoke_r2.log`、`results/quality/quality_smoke.json`。
- HEAD 实核 `c8035c5329768cf39d11b4c9e1122133b9e10d66`。脚本 mtime `04:09:55` 早于 r2 产物 `04:10:52`，晚于初版 smoke `04:08:06`/bridge diag `04:09:29`，说明“跳过短行 + RULER 答案取首 token”修复在 r2 前完成，无运行期改码。

## 1. 五项重点核对

| # | 核对项 | 判定 | 证据 |
|---|---|---|---|
| 1 | 复用 pinned tokenizer/数据集/manifest、seed、fp_fusion | **部分通过（有追溯缺口）** | `:32,:42-43` 从 `checkpoints/tokenizer/tokenizer.json` 加载并设 `add_bos_token=False`，与 pinned revision `d02ad6c…` 的 BOS 修复一致；`:91,99,106-108` 直接读取已准备的 `data/wikitext2`、`data/lambada`、`data/ruler_generated`（全量数据已由 `verify_datasets.py` 17/17 校验）。`:118` 结果写入 tokenizer revision、`:120` 记 `fp_fusion`（r2 日志为 `"0"`）、`:121` 记 `seed=20261126`。**缺口**：脚本运行时未读取 `dataset_manifest.json` 复核数据集/tokenizer 的 sha256，revision 是硬编码字符串；代码未调用 `torch.manual_seed`，数据顺序虽确定性但 `seed` 字段名义化；`fp_fusion` 仅读取不强制，依赖调用方显式设置 |
| 2 | 三模式同 token 序列与 `reset_states()` | **通过** | `main` 先构造唯一 `wt_samples/lm_samples/ruler_samples`（`:91-113`），再对三个 mode 逐一 `run_mode`（`:124-127`）；`run_mode:52-54` 每次 `d.reset_states()` 后 `d.set_mode(mode)`；`:57-64` 对每个样本用同一 `ids[:-1]` 作 prompt、`ids[-1]` 作目标，`gpt._hidden` prefill、`gpt.decode_step` 单步；每样本重新 prefill 覆盖 state，无跨样本污染。`bridge_logits_diag.log` 三模式 vs 原始 forward 的 `max_abs=0.125`、`relative=1.44%`、`orig_argmax=got_argmax=285`，证明桥接后的 logits 与原模型一致（差异为 BF16 量级），是模式对照可信的前提 |
| 3 | 是否把绝对 PPL/EM 当 NLP 贡献 | **通过（未发现宣称）** | 脚本头 `:4-5` 明确 “does NOT claim NLP contribution or reverse the system-level NO-GO; it only checks quality preservation”；`:122` 结果 `scope="quality preservation only; does not reverse system NO-GO"`，日志同字段；`FINAL_REPORT.md:43` 仍写“没有证明长上下文质量保持”。r2 三模式 PPL=65778.95 完全相同、EM 全 0，未出现任何“模型质量好/贡献”表述。**但绝对数值本身无解释力**（见 §2） |
| 4 | Windows-only、框架/E2/E8 冻结 | **通过** | 脚本头 `:1` Windows only；无 vLLM/SGLang/nano-vLLM import，仅作者模型 + FLA + transformers；仓库仍无框架集成源码；E2/E8 golden 未使用（脚本只取 wikitext2/lambada/ruler），`DECISIONS.md:12,16` 与 golden_manifest 的 16 条 unlock_condition 仍冻结 |
| 5 | 低样本 smoke 外推风险 | **阻止将 smoke 结果用于任何质量结论** | `--smoke`（`:85-87`）把 wikitext/lambada/ruler 样本数全部设为 1、`max_ctx=1024`；`run_mode:58` `ids=s["input_ids"][:max_ctx]` 对 4096/16384/32768/65536 的 RULER 样本一律截到 1024 token，而 needle 位于原长 0.1/0.5/0.9 处（数据生成器），绝大多数 needle 被截断，故三模式 EM 全 0 是协议产物而非模型能力；PPL 只来自 1 条 32–64 token 的 wikitext 行（`:94-96`），65778.95 不是可比的语料 PPL；LAMBADA 1 样本 EM=0。初版 `quality_smoke.log` 的 `wt_samples=0` 由 `:95` 跳过短行修复为 r2 的 1，**但仍只有 1 样本，不能外推** |

## 2. 必改项（进入正式质量评测前）

1. **RULER 上下文截断**：`--smoke` 的 `max_ctx=1024` 不能用于 4K–64K NIAH；正式评测必须令 `max_ctx ≥ 目标长度`（或对长上下文分段但保证 needle 在窗口内），并逐长度报告 retrieval accuracy。当前所有 `ruler_exact_match=0` 不可解释为“模型检索失败”或“三模式质量一致”。
2. **PPL 协议**：单条 32–64 token 样本的 `exp(mean NLL)` 不是语料 PPL；须固定 token 数、批量累计 NLL，并同时报告参考（原始模型 forward）与三模式的相对差异，不能把 65778.95 写进结论表。
3. **可追溯性**：运行时读取 `dataset_manifest.json` 并对所用 tokenizer/parquet/jsonl 复核 sha256/bytes；落实 seed（或删除名义字段）；显式要求/校验 `TRITON_DEFAULT_FP_FUSION=0`。
4. **样本量**：正式评测按计划使用 `--wikitext-samples/--lambada-samples/--ruler-samples-per-length` 的完整值与多长度分组，禁止用 smoke 的 1 样本/长度做质量判定。

## 3. 非阻断提示

- `tok.encode(..., add_special_tokens=False)` 与 BOS 修复一致，但评测脚本未显式记录 tokenizer revision 的运行时校验，仅写死字符串（见必改 3）。
- `FINAL_REPORT.md:27` 仍写“质量评测未做、tokenizer revision 未 pin”，与当前 smoke/已 pin 状态冲突，属台账滞后，由主会话回填。
- 初版失败与修复均有日志留痕（`quality_smoke.log` 的 0 样本 → r2 的 1 样本），未发现掩盖。
- 本脚本只做 one-token teacher-forcing 式检查（prefill prompt + 预测末 token），不等同完整生成质量或 serving 场景。

## 4. 结论

**需修改 — 仅限“代码正确性与协议边界”，smoke 本身可作为桥接线索，但不能作为质量证据。**

- 五项中 2/3/4 通过，1 部分通过，5 阻止外推：pinned 数据/tokenizer 来源与 seed/fp_fusion 字段有缺口但可追溯；三模式同序列、同 reset_states，桥接 logits 与原模型一致；未把绝对 PPL/EM 当 NLP 贡献；仍 Windows-only、无框架、E2/E8 冻结。
- 必改四项完成后方可进行正式质量评测；在此之前不得声称“长上下文质量保持”或“三模式质量等价”。
- 本 PASS/需修改不构成质量或系统加速结论；系统 NO-GO 未被推翻，框架集成与 E2/E8 继续冻结。
- 下次复审触发：正式质量评测脚本与产物（全样本、全长度、manifest 复核、原模型对照）；若把 smoke 的 PPL 65778/EM=0 写成质量结论或系统收益，判 BLOCK。

---

## 复审 #2 — CA 必改项与 PS §30 两点

- 日期：2026-11-26；只读；本报告唯一写入。脚本 mtime `04:14:38` 早于 r3 日志/JSON `04:15:54`，无运行期改码；HEAD 仍 `c8035c5…`。

| 项 | 判定 | 证据 |
|---|---|---|
| PS §30.2-① RULER 截断 | **全量已修；smoke 仍截断（须标注未评测）** | `:132-133` `--max-ctx` 默认 65536，覆盖 64K 且等于 `block_size`；但 `:140-142` `--smoke` 仍把 `max_ctx` 覆盖为 1024，故 r3 的 RULER 四长度 EM 全 0 仍是截断产物，只能当连通性探测，**不得解读为检索失败或质量等价** |
| PS §30.2-② PPL 定义 | **部分闭环（实现已换，但与 oracle 口径错位）** | `:91-107` 新增 `run_full_ppl`（per-position NLL/PPL），`:110-123` 新增 `oracle_ppl`（原始 forward，`lp[0,:-1]` 对 `ids[0,1:]`），`:180` `metric_note` 与 `:197-199` `relative_to_oracle` 均落盘；r3 NLL 12.5354/12.5385/12.5400、PPL 278005/278869/279280、relative 1.1040/1.1043/1.1044，**三模式彼此接近**。但 `run_full_ppl` 先 prefill `ids[:-1]`（state 已含这些 token），再对 `ids[1:]` 逐个 `decode_step(t)` 并以**同一个 t 作为标签**评分；`oracle_ppl` 用 `h[..., :-1]` 预测 `ids[1:]`。两者计算量不同，1.104 的 10.4% 差距被该错位污染，不能解释为“BF16 保持性误差”或与 oracle 的可比 PPL 比 |
| CA 必改（manifest/seed/fp_fusion） | **通过** | `:39-49` `verify_manifest()` 读 `dataset_manifest.json`、检查 `within_5GB` 并逐文件核 tokenizer sha256（r3 `manifest_files_verified=4`）；`:136-137` 显式要求 `TRITON_DEFAULT_FP_FUSION=="0"`（r3 `"0"`）；`:138-139` `random.seed`/`torch.manual_seed(20261126)`；`:179-180` 记录验证数与口径 |
| 是否允许全量 | **CA 不单独授权** | PS §30.4 要求“修截断与 PPL → 重跑 smoke → EA SIGN_OFF → CA 审计 → PS 签署 → 登记 RM → 全量 → DA → CA → PS”。本轮虽已 CA 复审，但 PPL/oracle 口径未对齐、smoke 仍截断，且未见 EA/PS/RM 新签署证据 |

## 结论

**需修改（不授权全量质量评测）** —— manifest/seed/fp_fusion 三项必改闭环；RULER 全量默认 65536 已覆盖 64K，但 smoke 仍 1024 且 r3 EM=0 不可解释；PPL 已改为完整 teacher-forcing 形式但评分口径与 oracle 错位，`relative_to_oracle≈1.104` 不能作为质量保持性结论。必改：`run_full_ppl` 的标签/步序对齐 oracle（例如仅 prefill 首 token、逐步用上一步 logits 预测下一个 token，或直接用 `lm_head(h[:-1])` 对 `ids[1:]`），并在 smoke 中把 RULER 标为“未评测/仅连通性”。之后按 PS §30.4 补齐 EA/PS/RM 签署再谈全量。边界不变：系统 NO-GO 未被推翻，E2/E8 与框架仍冻结，不得宣称 NLP 贡献。

---

## 复审 #3 — PPL/oracle 口径闭环（r5）

- 日期：2026-11-26；只读；本报告唯一写入。脚本 mtime `04:19:31` 早于 r5 日志 `04:20:43`，无运行期改码；HEAD 仍 `c8035c5…`。

| 项 | 判定 | 证据 |
|---|---|---|
| PPL 步序/标签对齐 oracle | **已闭环** | `run_quality_eval.py:100-106`：先用 `ids[:4]` 做 4-token 预热建立 causal conv 历史（CONV_SIZE-1=3），对 `i=4..T-1` 用 `decode_step(ids[i-1])` 的 logits 预测 `ids[i]` 并累计 NLL，记录 `scored_tokens=T-4`；`oracle_ppl:119-124` 用原始 forward 的 `logits[3:-1]` 对 `ids[4:]`，同样只评分位置 4..T-1。两者口径一致，上一轮“同一 token 既作输入又作标签”的错位已消除 |
| r5 数值 | **通过（仅连通性/保持性线索）** | `quality_smoke_r5.log`：三模式 NLL=10.7277/10.7363/10.7325（极差 <0.1%），`relative_to_oracle=0.99223/0.99303/0.99268`（约低 0.7–0.8%，与 BF16/桥接差异量级一致），oracle NLL=10.81167；`manifest_files_verified=4`、`fp_fusion=0`、`seed=20261126`、`scope` 不变。r3 的 1.104 伪差已消失。`metric_note` 仍写“over positions”，实际为位置 4..T-1，属措辞微瑕（非数值错误） |
| RULER smoke 截断 | **未闭环（仅 smoke 层）** | `:140-142` `--smoke` 仍把 `max_ctx` 覆盖为 1024，r5 的 `ruler_exact_match=0.0` 仍是截断产物；全量不传 `--smoke` 时默认 65536（PS §31.1 已判“已修”）。报告须把 smoke RULER 标为“未评测/仅连通性”，不得当检索质量 |

### 裁定

**PASS（CA 代码层必改闭环）— 但 CA 不单独授权全量。**

- 上一轮 CA 必改（PPL/oracle 步序与标签错位）已修，r5 三模式与 oracle 的相对值约 0.992、彼此极差 <0.1%，可作为“质量保持性”的连通性线索；manifest/seed/fp_fusion 继续有效。
- 按 PS §31.2/§31.3，全量启动仍需：①针对 r5 的 **EA SIGN_OFF**（现有 EA E9 签字基于旧协议）；②显式 `--wikitext-samples 4`（脚本默认 2 低于 EA 要求）；③RM 登记（编排/各模式 PID、统一日志 START/END/退出码，64K 下 OOM/超时/样本数为 0/非有限即中止）；④披露仅读 wikitext2、且 wikitext103 validation/test 与 w2 逐字节相同、不作独立数据集。
- 全量范围仅为 WikiText/LAMBADA/RULER 三模式质量保持性对照；禁宣称 NLP 贡献或翻转系统 NO-GO；E2/E8、框架、tile 调参继续 BLOCK。

---

## 复审 #4 — E9 全量质量评测后审计

- 日期：2026-11-26；只读；本报告唯一写入。HEAD 实核 `c8035c5…`。
- 对象：`scripts/run_quality_eval.py`、`results/quality/quality_full.json`、`results/quality_full_run.log`、`EXPERIMENT_LOG.md` E9。

| 核对项 | 判定 | 证据 |
|---|---|---|
| manifest / pinned tokenizer / seed / fp_fusion / 显式样本数 / max_ctx | **通过（max_ctx 仅台账可证）** | JSON：`tokenizer_revision=d02ad6c…`、`checkpoint_sha256=295ECD66…`、`fp_fusion="0"`、`seed=20261126`、`manifest_files_verified=4`；`wikitext_samples=4`、`lambada_samples=20`、RULER 每长度 `n=2`，与 `EXPERIMENT_LOG.md:129` 的显式 `--wikitext-samples 4 --lambada-samples 20 --ruler-samples-per-length 2` 一致；`:132-133` `--max-ctx` 默认 65536，E9 台账记 65536，产物未写该字段（追溯缺口，非错误） |
| 运行期改码 | **未发现** | 脚本 mtime `04:19:31`、sha16 `AE43B1EB…` 早于 full log START `04:23:03` 与产物 `04:27:31/34`；log `START fp_fusion=0` / `END exit=0`，无 Traceback/OOM/NaN；HEAD 未变 |
| 绝对 PPL/EM 是否被写成 NLP 贡献 | **通过（未发现）** | JSON `scope="quality preservation only; does not reverse system NO-GO"`、`metric_note` 说明口径；`EXPERIMENT_LOG.md:133` 明确“仅质量保持性检查，不得翻转系统 NO-GO”；`FINAL_REPORT.md:5,43` 仍写“不得宣称端到端加速或 NLP 贡献”“没有证明端到端加速 ≥10%”。PPL 48349–48352（三模式）、EM 全 0 均未被包装为成果 |
| NO-GO 未翻转 | **通过** | `FINAL_REPORT.md:3` 结论仍为 NO-GO；`:26` 系统加速 FAIL(1.03×)；`:43` 要求并列 1.809× 与 1.03×；本轮只产出质量相对对照，无加速/贡献表述 |
| 框架 / E2/E8 仍冻结 | **通过** | 仓库（除 third_party）无 nano-vLLM/vLLM/SGLang 源码；脚本仅作者模型+FLA；golden_manifest 16 条 `PRE_GENERATED_FROZEN_UNUSED` 与 `DECISIONS.md:12,16` 未动 |
| RULER 4 长度完整未截断 | **通过（结构层）** | `ruler_by_length` 含 4096/16384/32768/65536 各 `n=2`；全量未传 `--smoke`，`max_ctx=65536`，`run_mode:73` 的 `[:max_ctx]` 不会截断这些样本（生成时答案追加后长度 ≤65536）；四长度三模式 exact 均为 0 |

## 非阻断提示

1. `run_mode`（LAMBADA/RULER EM 用）仍以 `ids[-1]` 同时作 `decode_step` 输入与 argmax 标签，与标准“上一步 logits 预测下一 token”不一致；因此 LAMBADA/RULER 的绝对 EM=0 只能视为协议代理值，**不可解释为模型检索能力为零**；三模式完全相同只支持“融合未引入相对退化”。
2. 结果 JSON 未记录 `max_ctx` 与实际命令行；建议落盘以便独立复核 64K 未截断。
3. `FINAL_REPORT.md:43` 仍写“没有证明长上下文质量保持”，与 E9 的三模式相对等价证据在措辞上滞后；绝对质量本就未证明，主会话可补充“相对保持性已测、绝对质量未证”。
4. E9 DA 仍 PENDING（`EXPERIMENT_LOG.md:132`）；本审计只判执行合规与数据真实性，不替代 DA。

## 结论

**PASS — 仅限 E9 执行合规与三模式相对质量保持性证据。**

- 六项全部通过：配置与协议一致、无运行期改码、绝对 PPL/EM 未被写成 NLP 贡献、NO-GO 未翻转、框架/E2/E8 冻结、RULER 四长度完整未截断。
- 数值边界：三模式 WikiText NLL=10.7862/10.7863/10.7844、relative_to_oracle≈0.9929/0.9931/0.9929，彼此极差 <0.02%，支持“fused 未引入可测质量退化”；绝对 PPL≈48.3k 与 LAMBADA/RULER EM=0 均为协议层数值，不得作为质量结论。
- 系统结论不变：算子 1.809× 与模型 1.03× 仍须并列报告，系统门槛 FAIL/NO-GO 未被质量评测推翻；E2/E8 与框架继续冻结。
- 下次复审触发：E9 DA 结论与最终报告措辞同步，或任何把 PPL≈48k / EM=0 写成 NLP 质量/系统收益、解禁 E2/E8、启动框架的行为（后者 BLOCK）。
