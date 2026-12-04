# 数据分析报告 — E8 全量数据集与 tokenizer 准备

> 角色 C（Data Analyst），**只读声明**：未修改任何源码、配置、数据或日志；仅新建本报告 `reviews/data_analyst_dataset.md`。
> 分析对象：`results/dataset_full_r2.log`、`results/dataset_verify.log`、`results/manifests/dataset_manifest.json`、`data/` 目录（5 个子目录）、`checkpoints/tokenizer/`、`EXPERIMENT_LOG.md` E8、`dataset_full.log`（首轮失败）。
> 依据：`DEV-EXECUTION-PLAN.md` §1.1–§1.5、`CORE-THINKING.md` §13、`DECISIONS.md` PS §29（质量评测前必须锁定 tokenizer/数据集 manifest）、`reviews/data_analyst_e7.md`。

---

## 0. 结论

**DA 结论：PASS（数据集/tokenizer 准备全量通过，无未闭环异常或偏离）。**

**是否允许进入质量评测（WikiText PPL / LAMBADA EM / RULER retrieval）：允许。** 数据集与 tokenizer 的唯一真源已锁定（pinned revision + 逐文件 sha256 + seed + sample_ids + preprocessing），满足 PS §29 的前置条件。质量评测必须复用本 manifest 的同一 token 序列与 tokenizer，不得换 revision 或重新随机采样。

但须明确：数据集就绪 ≠ 系统/NLP 收益成立。E7 已判系统门槛 FAIL，质量评测是**判断 NLP 贡献是否存在的必要证据**，不是对系统加速的补救；PPL/LAMBADA/RULER 结果与算子 1.809×、模型 1.03× 必须并列如实报告。

---

## 1. 独立核对清单

| 检查项 | 独立证据 | 判定 |
|---|---|---|
| 5 目录齐全 | `data/` 下存在 `wikitext2`(2 文件)、`wikitext103`(3)、`lambada`(1)、`pg19_subset`(4，含 `validation_files.txt`)、`ruler_generated`(4) | PASS |
| verify 一致性 | `dataset_verify.log`: `checked=17, failures=[], exit=0`，`total_bytes_manifest=168862321`，5 个 dataset keys 与 manifest 完全一致 | PASS |
| 逐文件 hash/size | DA 只读重算 manifest 中 **17/17 文件**（4 tokenizer + 13 数据文件）的字节数与 SHA256，**全部匹配，bad=[]** | PASS |
| total_bytes 口径 | manifest 各项 bytes 求和 = **168862321**，与 `dataset_full_r2.log`、`dataset_verify.log` 完全一致；口径=4 个 tokenizer 文件 + 13 个数据文件，**不含** `pg19_subset/validation_files.txt`（1036B 元数据）。`data/` 目录实际文件合计 166518917B，差额由 tokenizer 文件与元数据解释 | PASS |
| <5GB | 168862321B ≈ 161MiB / 169MB，远小于 5GB；`within_5GB=true` | PASS |
| wikitext103 train_shard_0 | `data/wikitext103/train_shard_0.parquet` = **156987808B（≈157MB）**，sha256 `74da360f2382…`；与 wikitext2 validation 的 sha256 `204929b7ff9d…`（657209B）**不同**，且 parquet 可读、900675 行、`text` 列 | PASS |
| wikitext validation/test | wiki2 与 wiki103 的 validation/test 分别同 hash（3760/4358 行），符合两者共享相同验证/测试 split 的事实；train shard 独立 | PASS |
| lambada parquet | `data/lambada/en_test.parquet` = 1157764B，sha256 `99d8a9e5…`，5153 行、`text` 列 | PASS |
| pg19 3 本书 | `1022.txt`(68996B)、`11155.txt`(502104B)、`13089.txt`(576815B)，sha256 均匹配，`selection="first 3 validation files"` | PASS |
| RULER 4×6 样本 | 4 个 jsonl：4096/16384/32768/65536；DA 逐行读取：每文件 **6 行**，`len(input_ids)` **恰等于**对应 context_length（4096/16384/32768/65536），`sample_id` 与 manifest 的 6 个 ID 一一对应（start/middle/end × 1/2）；字段含 `sample_id/context_length/needle_count/position/answer/input_ids` | PASS |
| tokenizer revision/hash | manifest `revisions.tokenizer = d02ad6cb9dd2c2296a6332199fa2fdca5938fef0` 与 `tokenizer.revision` 一致；4 个文件（tokenizer.json/config/model/special_tokens_map）bytes+sha256 全部复核一致；`vocab_size=32000`、`add_bos_token=false`、roundtrip `"The quick brown fox jumps over the lazy dog."`；模型 config `vocab_size=32000` 一致 | PASS |
| manifest 记录完整性 | `seed=20261126`；RULER 每组 `sample_ids` + `samples=6` + `seed` + generator；`preprocessing`: bos=false、eos=document boundary only、cross_document_concat=false、document_boundary_resets_recurrent_state=true；各数据集 pinned revision（wikitext/lambada/pg19）已记录 | PASS |
| 异常/偏离 | 首轮 `dataset_full.log` 因 PG19 URL 404 失败，**留痕完整**且已在 r2 修复（CA PASS：BOS 修复、PG19 GCS、train_shard 交叉检查；EA SIGN_OFF 条件；PS §28 CONTINUE）；r2/RM 告警 0/7、8/8 通过，无未闭环偏离 | PASS（首轮异常已处置） |

---

## 2. 仍缺项 / 下阶段前置条件（不是 E8 失败项）

1. **logits 级 BF16 转换误差未测**：`results/correctness/conversion_error.json` 只有权重级 FP32→BF16 统计（315 tensors、max_abs=0.01555、max_rel=0.386%，worst `decay_bias`）。E7 的三方 logits 相对误差 0.64%–1.80% 已包含转换影响，但**没有“原始 FP32 模型 vs BF16 转换模型”的同 prompt logits 对照**；若质量评测出现异常，不能把 BF16 转换误差与 kernel/融合算法混为一谈，需单独补测。
2. **质量评测尚未运行**：WikiText-2/103 PPL、PG-19 按 `<4K/4K–16K/16K–64K` 分组 PPL、LAMBADA exact-match、RULER/NIAH 按长度/needle 位置/数量的 retrieval accuracy 均无结果；teacher-forcing logits 对照未做。
3. **评测协议未固定**：采样参数、生成长度、batch、是否 teacher-forcing、文档边界重置 state 的实现一致性、各模式的 tokenizer 序列一致性需在评测脚本/manifest 中二次锁定；本 manifest 已给出 `preprocessing`，但评测 runner 尚未绑定。
4. **系统门槛 FAIL 未解除**（`reviews/data_analyst_e7.md`）：1.809× 算子收益只传递 3–4%，不得因数据集就绪而宣称系统加速或 NLP 贡献；E2/E8 golden 仍冻结。
5. tokenizer 质量评测前须再次 pin revision（已为 `d02ad6cb…`）；本实验用 token-id，不受 tokenizer 变化影响，但 PPL/LAMBADA 必须固定。

---

## 3. 一句话总判定

**E8 PASS：5 目录齐全、17/17 文件 hash/size 一致、total_bytes=168862321 且 <5GB、train_shard_0=157MB 且与 wiki2 validation 哈希不同、lambada parquet/PG19 三本书/RULER 4×6 样本长度与 ID 全部正确、tokenizer revision 与 seed/preprocessing/sample_ids 已锁定；首轮 404 已留痕并修复；允许进入质量评测，但 BF16 权重级以外的 logits 级转换误差仍缺，且系统门槛 FAIL 与算子/模型双报义务不变。**
