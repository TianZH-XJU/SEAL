# Runtime Monitor — 全量数据集准备 (dataset_full)

- 角色：RM（只读监视；本报告为唯一写入）
- 监视对象：编排 PID 40520（`sh_21449c91e001yN89PasVu7QssB`）
- 日志：`D:\experiment-tzh\triadic-gdn-inference\results\dataset_full.log`（4188 B，mtime 2026-11-26 03:58:33 +08:00）
- 报告时间：2026-11-26（本地）
- 结论：**失败 / 建议中止（ABORT）**

---

## 1. 告警状态：已触发（TRIGGERED）

| 告警阈值 | 状态 | 证据 |
|---|---|---|
| 非零退出 | **触发** | 日志以 Python Traceback 结束；编排 PID 40520 已不存在，当前无 `prepare_datasets.py` / 相关 python 进程存活 |
| HTTP 404 / 网络错误 | **触发** | `urllib.error.HTTPError: HTTP Error 404: Not Found` |
| Traceback | **触发** | 日志含完整 `Traceback (most recent call last)` |
| 磁盘 > 5GB | 未触发 | 磁盘数据合计 8,383,194 B；含 tokenizer 共 10,727,634 B（≈10.2 MB） |
| 单文件下载 > 10 分钟无进展 | 未触发 | 失败为即时 404，非卡死；日志末次写入 03:58:33 |
| manifest 缺失 | 未触发（但**内容过期/不完整**） | 文件存在，但为先前 `--smoke` 运行产物，缺少 3 个数据集键 |

### 失败点（精确）

```
scripts/prepare_datasets.py:158  main()
scripts/prepare_datasets.py:103  p = fetch(hf_model("deepmind/pg19",
                                       REV["pg19"], "data/" + name, "datasets"), ...)
scripts/prepare_datasets.py:34   urllib.request.urlretrieve(url, dest)
urllib.error.HTTPError: HTTP Error 404: Not Found
```

即：在下载 PG19 第一本书时 404。`pg19_subset/validation_files.txt` 已成功下载（1036 B），首条为 `validation/1022.txt`，说明 revision `4d28bd77...` 下列表可见、但拼接后的 `data/validation/1022.txt` 解析 404（HF 仓库路径/修订不匹配）。脚本在写 manifest 之前退出，因此磁盘上的 manifest 仍是旧的 smoke 产物。

> **建议：中止本次运行。** 不可用旧 manifest 冒充全量产物；需修正 PG19 下载 URL/修订（或改用可用镜像/本地清单）后重跑完整流程，确保 manifest 由本次全量运行在末尾重新生成。

---

## 2. 完成后核对（6 项）

| # | 检查项 | 结果 | 说明 |
|---|---|---|---|
| 1 | 5 个数据目录齐全 | **FAIL** | 5 目录均存在，但 `pg19_subset` 仅有 `validation_files.txt`（1036 B），**无任何图书 .txt**；`wikitext103` 两个 parquet 与 `wikitext2` **sha256 字节完全一致**（疑似 wikitext2 副本，非真实 wikitext-103） |
| 2 | manifest 含 5 个数据集键 | **FAIL** | 仅 `wikitext2`、`ruler_generated`；缺 `wikitext103`、`lambada`、`pg19_subset` |
| 3 | total_bytes < 5GB | PASS | manifest `total_bytes=8179015`、`within_5GB=true`；磁盘数据 8,383,194 B、含 tokenizer 10,727,634 B，均远低于 5GB（注：manifest 统计未覆盖缺失的 3 个数据集） |
| 4 | tokenizer revision / hash | PASS | revision `d02ad6cb9dd2c2296a6332199fa2fdca5938fef0` 一致；4 个 tokenizer 文件 sha256 与字节数全部匹配 |
| 5 | 各文件 sha256 与磁盘一致 | **FAIL** | manifest 已声明的 6 个条目（wikitext2×2、RULER×4）全部匹配；但 wikitext103 / lambada / pg19_subset 的 4 个磁盘文件未在任何 manifest 中声明，无法核验，且 wikitext103 内容与 wikitext2 重复 |
| 6 | RULER 24 样本长度正确 | PASS | 4 组 × 6 = 24 样本；每组 `input_ids` 长度均等于 4096 / 16384 / 32768 / 65536 |

---

## 3. 磁盘证据（只读核对）

| 目录 | 文件 | 字节 | sha256 |
|---|---|---|---|
| wikitext2 | validation-00000-of-00001.parquet | 657209 | 204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c |
| wikitext2 | test-00000-of-00001.parquet | 732610 | 5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91 |
| wikitext103 | validation-00000-of-00001.parquet | 657209 | 204929b7…（与 wikitext2 **相同**） |
| wikitext103 | test-00000-of-00001.parquet | 732610 | 5f1bea06…（与 wikitext2 **相同**） |
| lambada | en_test.parquet | 1157764 | 99d8a9e54cda761c6340ddd4fa6feda7f846ffb0e716afa52968dea75495eea7 |
| pg19_subset | validation_files.txt | 1036 | e66d9f76a39a7a73a62270e98395c9532d306ecd2b7a10ae4098dcdd133d179b |
| ruler_generated | niah_4096.jsonl | 154127 | 68f2be282a9a6ded69fb3232c22ba543d658a92f444d27c3531762c6ffa36a36 |
| ruler_generated | niah_16384.jsonl | 613530 | 4bee68a3603d6260b3d3146f3278d02d0d53e6ec924b478bf090eb41beddcd51 |
| ruler_generated | niah_32768.jsonl | 1226040 | 5cd1dbc5256d54dc4bbabc1549f037ec8eace437ddc115f2c9e393e6b8f7487c |
| ruler_generated | niah_65536.jsonl | 2451059 | 7e6946d4ad16ac461c1d0c01fe1c01e51232f254fe13656dd7f5db3c0ced34b8 |

Tokenizer（`checkpoints/tokenizer/`，全部与 manifest 匹配）：
- tokenizer.json 1842764 B / 8eea70c4866c4f1320ba096fc986ac82038a8374dbe135212ba7628835b4a6f1
- tokenizer_config.json 1542 B / c43a787e4eb83e0167f36aff633ebe8523f073e98d684e05f189a2a4e784293d
- special_tokens_map.json 411 B / ff3b4a612c4e447acb02d40071bddd989fe0da87eb5b7fe0dbadfc4f74de7531
- tokenizer.model 499723 B / 9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347

Manifest `created_utc=2026-11-25T19:57:21.881341+00:00`（本地 03:57:21），早于 404 失败（03:58:33）约 70 秒 → 确认为 smoke 旧产物。

---

## 4. 最终 6 行 PASS/FAIL

```
FAIL  #1 5 个数据目录齐全（pg19_subset 无图书；wikitext103 与 wikitext2 内容重复）
FAIL  #2 dataset_manifest 含 5 个数据集键（缺 wikitext103/lambada/pg19_subset）
PASS  #3 total_bytes < 5GB（8,179,015 B / 磁盘 10,727,634 B）
PASS  #4 tokenizer revision/hash 一致（d02ad6cb…，4/4 文件匹配）
FAIL  #5 各文件 sha256 与磁盘一致（已声明 6/6 匹配，3 数据集未声明、无法核验）
PASS  #6 RULER 24 样本长度正确（4 组×6，长度全对）
```
