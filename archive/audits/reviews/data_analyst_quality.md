# 数据分析报告 — E9 三模式质量保持性评测（全量）

> 角色 C（Data Analyst），**只读声明**：未修改任何源码、配置、数据或日志；仅新建本报告 `reviews/data_analyst_quality.md`。
> 分析对象：`results/quality/quality_full.json`、`results/quality_full_run.log`、`results/quality/quality_smoke.json`、`results/wikitext_oracle`（JSON 内字段）、`results/manifests/dataset_manifest.json`、`EXPERIMENT_LOG.md` E9、`scripts/run_quality_eval.py`。
> 依据：`DEV-EXECUTION-PLAN.md` §5.9/§7、`CORE-THINKING.md` §10/§11、`reviews/data_analyst_e7.md`（系统 NO-GO）、`reviews/data_analyst_dataset.md`（E8 PASS）。

---

## 0. 结论

**DA 结论：PASS（仅限“模式间质量保持性”；LAMBADA/RULER 子项 PARTIAL，需协议复核）。**

- 允许写：**“在 4 个 WikiText-2 样本（teacher-forced，每样本 28 个计分 token）上，fused / two_pass / reference 三模式 NLL 极差 0.00191（0.018%）、PPL 极差 92.2（0.19%）、relative_to_oracle=0.9929–0.9931，未见模式间质量退化。”**
- **不得**写“模型质量好”“NLP 贡献成立”“系统加速”；绝对 PPL≈48k 与 LAMBADA/RULER EM=0 只能标为**当前模型/评测协议下的数值**，不是方法贡献。
- **不得翻转 E7 的 system NO-GO**（算子 1.809×、模型 1.03× 仍须并列报告）。
- 需反馈代码智能体/EA：LAMBADA(20) 与 RULER(4 长度×2) 三模式 EM 全为 0（含 reference），该子集无判别力，需审计评分协议后决定是否重跑（见第 4 节）。

---

## 1. 配对条件与数据完整性（PASS）

- `checkpoint_sha256=295ECD66…BDC1CB9BDF9D5` 与 E7 完全一致；`tokenizer_revision=d02ad6cb9dd2c2296a6332199fa2fdca5938fef0` 与 E8 manifest 一致；`manifest_files_verified=4`（tokenizer 4 文件哈希由脚本复核）；`dtype=bfloat16`、`fp_fusion='0'`、`seed=20261126`、`config` 一致；`quality_full_run.log` START/END exit=0、START 标 `fp_fusion=0`。
- 三模式同一批样本：WikiText-2 validation 前 4 个有效样本（`wt2_3/7/8/9`，各截 32 token、计分位置 4..31 共 28 token）、LAMBADA 20 样本、RULER 4 长度×2 样本；`reset_states()` 后逐模式独立 prefill，且 `run_full_ppl`/`run_mode` 每次 `_hidden()` 会重置 state（见 bridge `prefill_forward`），无跨样本串线证据。
- `wikitext_oracle` 4 条逐样本记录齐全，`scored_tokens=28` 与 decode 路径对齐（脚本注释：oracle 取 `[0, 3:-1]`、target `ids[0,4:]`，即同一 28 个位置），口径一致。

---

## 2. 独立重算

| 模式 | NLL/token | PPL | relative_to_oracle（独立复算=记录值） | LAMBADA EM (n=20) | RULER EM |
|---|---:|---:|---:|---:|---:|
| fused | 10.7862119174 | 48349.5366 | 0.9930915452 | 0.0 | 0.0（4 长度×2 全 0） |
| two_pass | 10.7862770376 | 48352.6853 | 0.9930975408 | 0.0 | 0.0 |
| reference | 10.7843684969 | 48260.4902 | 0.9929218206 | 0.0 | 0.0 |

- Oracle 均值 NLL = (10.8116713+10.8991966+10.5847588+11.1493587)/4 = **10.86124635**；三模式 `nll_mean/oracle_mean` 与记录值逐位一致（Δ=0），relative≈0.993 的含义是 decode 路径 NLL 略低于原始 forward 路径，非退化。
- **NLL 极差** = 10.7862770 − 10.7843685 = **0.0019085，相对 0.0177% <0.1%**；fused vs two_pass 仅差 0.0000651（0.0006%）。
- **PPL 极差** = 48352.6853 − 48260.4902 = **92.1951，相对 0.191%**（经 exp 放大，略高于 0.1%，但门槛按 NLL/relative 判定；仍如实披露）。
- 三模式 LAMBADA EM=0/20、RULER 每个长度 EM=0/2（4096/16384/32768/65536）。

---

## 3. 结论边界（必须同时写进最终报告）

1. **模式间无质量退化 = PASS**；但判别力只来自 WikiText NLL/PPL 这一相对比较，且样本量极小（4 样本 ×28 token = 112 个计分 token；LAMBADA 20；RULER 8），不能外推到整体模型质量。
2. **绝对指标只能标为模型/协议层数值**：PPL≈48349 是“32-token 截断片段、无 BOS、从第 4 位起计分、BF16 权重、4 样本”的协议结果；LAMBADA/RULER 的 0 EM 同样只反映该协议+该 checkpoint 的表现。三者都**不是**本方法的 NLP 贡献，也不能用作“达到某 SOTA/论文质量”的证据。
3. **不能翻转系统 NO-GO**：E7 已定系统门槛 FAIL（fused/two-pass TPOT 1.033×/1.026×，算子收益传递 3–4%）；质量保持不提供系统加速证据。允许写“质量保持性通过”，禁止写“系统加速”“NLP 贡献”“ACL 主会适配达标”。
4. **披露缺口**：① PG-19 按长度分组 PPL **完全未覆盖**；② E8 已证实 wikitext103 的 validation/test 与 wikitext2 为同一文件（同 sha256），故本实验**没有独立的 WikiText-103 证据**；③ **logits 级 FP32→BF16 转换误差未闭环**，现只有权重级 `conversion_error.json`（max_rel=0.386%、worst `decay_bias`）；④ 无生成式/teacher-forcing 长文本对照、无采样参数固定、无更大样本量。

---

## 4. 需反馈代码智能体与 EA 的异常/偏差

| 项 | 现象 | 反馈与处置 |
|---|---|---|
| Q1 | LAMBADA 20 样本与 RULER 4×2 样本在 **fused / two_pass / reference 三模式 EM 全为 0**（含 oracle 路径），该子集无模式间判别力 | 请代码智能体审计 `run_quality_eval.py` 评分协议：LAMBADA 是否应用了正确 last-word 目标/上下文；RULER 构造 `ids = input_ids[:-64] + "\nAnswer:" + answer[:1]` 可能把 end 位置的 needle 截掉（去掉末尾 64 token），需确认 needle 位置与答案 token 对齐、greedy argmax 是否正确；EA 复核后决定是否修正并重跑。**DA 不改源码/数据** |
| Q2 | 相对 oracle 的 relative≈0.993 < 1（decode 路径 NLL 更低） | 已核实为位置/步序对齐差异（oracle `3:-1` vs decode `4..T-1`），非异常；但需在论文中说明口径，避免误读为“融合提升质量” |
| Q3 | PPL 相对极差 0.191% 略高于 0.1% | 属 exp 放大，NLL 口径 0.018% 达标；如实披露，不用 PPL 口径偷换门槛 |
| Q4 | smoke→full 一致性 | `quality_smoke_r5.log` 曾报 relative≈0.992、NLL 极差<0.1%，full 方向一致；无偏离 |

---

## 5. 一句话总判定

**E9 PASS（限定模式间质量保持性）：三模式 WikiText NLL 极差 0.00191（0.018%）、PPL 极差 92.2（0.19%）、relative_to_oracle≈0.993，未见融合导致的质量退化；但 PPL≈48k 与 LAMBADA/RULER EM=0 仅为模型/协议层数值，不得当 NLP 贡献，且不得翻转 E7 系统 NO-GO；PG-19 未覆盖、wikitext103 与 w2 同文件、logits 级 BF16 转换误差未闭环，LAMBADA/RULER 全零需代码智能体/EA 协议复核后决定是否重跑。**
