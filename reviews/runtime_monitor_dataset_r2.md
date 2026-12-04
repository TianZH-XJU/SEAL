# 运行监视报告 — 全量数据集准备重跑（dataset_full_r2）

- **角色**：RM（只读监视；本报告为唯一写入文件，未改源码/数据/日志）
- **监视对象**：编排 PID 23268（`sh_2144f69c1001BxdbAKYqRiMioz`）；核对时进程已正常退出，无残留
- **日志**：`triadic-gdn-inference/results/dataset_full_r2.log`（522 B，mtime 2026-11-26 04:04:43 +08:00）、`dataset_verify.log`（456 B，mtime 04:04:44 +08:00）
- **产物**：`data/{wikitext2,wikitext103,lambada,pg19_subset,ruler_generated}`、`results/manifests/dataset_manifest.json`（mtime 04:04:43 +08:00）
- **背景**：首轮 `dataset_full` 因 PG19 URL 404 失败（见 `runtime_monitor_dataset.md`）；本次为修复后的重跑
- **结论**：**PASS（重跑成功）** — 全部告警未触发，8 项完成后核对全部通过

---

## 1. 告警状态：全部未触发（0/7）

| 告警阈值 | 状态 | 证据 |
|---|---|---|
| 非零退出 | 未触发 | PID 23268 已退出；两份日志均以完整 JSON 收尾，无 `Traceback`/`AssertionError`/`Error` |
| HTTP 404 / Traceback | 未触发 | 对两份日志全文扫描 `404`/`Traceback`/`Error`/`FAILED`，命中 0；PG19 3 本书已落盘 |
| 磁盘 > 5GB | 未触发 | manifest `total_bytes=168,862,321`（≈161 MiB / 169 MB）；磁盘 5 目录合计 166,505,011 B（含 tokenizer 10,727,634 B），均远低于 5 GiB |
| 单下载 > 10min 无进展 | 未触发 | 整轮起止在数秒内完成（manifest `created_utc=2026-11-25T20:04:38Z`，日志 04:04:43/44 写入），无停滞 |
| verify failures 非空 | 未触发 | `dataset_verify.log`: `"failures": []` |
| manifest 缺 5 数据集键 | 未触发 | `dataset_keys` = `wikitext2, wikitext103, lambada, pg19_subset, ruler_generated`（5/5） |
| train_shard_0 未下载 / 断言触发 | 未触发 | `data/wikitext103/train_shard_0.parquet` 存在，156,987,808 B（≈157 MB），sha256 与 manifest 一致 |

---

## 2. 完成后核对：8/8 PASS

| # | 检查项 | 结果 | 证据 |
|---|---|---|---|
| 1 | 5 目录齐全 | **PASS** | `wikitext2`(2 files)、`wikitext103`(3)、`lambada`(1)、`pg19_subset`(4)、`ruler_generated`(4) 均存在 |
| 2 | manifest 5 键 | **PASS** | `datasets` 含 5 个键；verify `dataset_keys` 亦为 5 个 |
| 3 | train_shard_0 ≈157MB | **PASS** | 156,987,808 B（156.99 MB），sha256 `74da360f2382…` 与 manifest 一致 |
| 4 | PG19 3 本书 | **PASS** | `1022.txt`(68,996)、`11155.txt`(502,104)、`13089.txt`(576,815)，sha256 全部匹配 manifest（另含 `validation_files.txt` 元数据） |
| 5 | RULER 24 样本长度正确 | **PASS** | 4 组 × 6 = 24 行；每条 `input_ids` 长度均等于 `context_length`（4096/16384/32768/65536），逐条校验 BAD=0 |
| 6 | verify checked≥15 / exit=0 | **PASS** | `checked=17` ≥ 15，`failures=[]`；`verify_datasets.py` 仅在 failures 非空、checked<15 或 `within_5GB=false` 时 `SystemExit(1)`，故本次 exit=0 |
| 7 | total < 5GB | **PASS** | `total_bytes=168,862,321`（≈161 MiB），`within_5GB=true`，与磁盘实测一致 |
| 8 | tokenizer hash 一致 | **PASS** | revision `d02ad6cb9dd2c2296a6332199fa2fdca5938fef0` 一致；4 个 tokenizer 文件字节数与 sha256 全部匹配；`vocab=32000`、`roundtrip` 一致 |

---

## 3. 完整性证据（重算 SHA256 vs manifest，全部一致）

| 文件 | 字节 | SHA256（实测 = manifest） |
|---|---:|---|
| wikitext2/validation-00000-of-00001.parquet | 657,209 | `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c` |
| wikitext2/test-00000-of-00001.parquet | 732,610 | `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91` |
| wikitext103/validation-00000-of-00001.parquet | 657,209 | `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c` |
| wikitext103/test-00000-of-00001.parquet | 732,610 | `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91` |
| wikitext103/train_shard_0.parquet | 156,987,808 | `74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212` |
| lambada/en_test.parquet | 1,157,764 | `99d8a9e54cda761c6340ddd4fa6feda7f846ffb0e716afa52968dea75495eea7` |
| pg19_subset/1022.txt | 68,996 | `008528d5f55bce57538fa475e8cbe504d48424f1b4a702c6d7de5e5935e6cc5b` |
| pg19_subset/11155.txt | 502,104 | `2df49972f98e3eae8c4ee551be35921a1553366b2ef90a66665c18686a9b598e` |
| pg19_subset/13089.txt | 576,815 | `a3eb3813dd81bf2ec2694c9de68f27624b586f73f15156ab06d6efb10a4d44ca` |
| ruler_generated/niah_4096.jsonl | 154,127 | `68f2be282a9a6ded69fb3232c22ba543d658a92f444d27c3531762c6ffa36a36` |
| ruler_generated/niah_16384.jsonl | 613,530 | `4bee68a3603d6260b3d3146f3278d02d0d53e6ec924b478bf090eb41beddcd51` |
| ruler_generated/niah_32768.jsonl | 1,226,040 | `5cd1dbc5256d54dc4bbabc1549f037ec8eace437ddc115f2c9e393e6b8f7487c` |
| ruler_generated/niah_65536.jsonl | 2,451,059 | `7e6946d4ad16ac461c1d0c01fe1c01e51232f254fe13656dd7f5db3c0ced34b8` |

Tokenizer（`checkpoints/tokenizer/`，实测 = manifest）：
- `tokenizer.json` 1,842,764 B / `8eea70c4866c4f1320ba096fc986ac82038a8374dbe135212ba7628835b4a6f1`
- `tokenizer_config.json` 1,542 B / `c43a787e4eb83e0167f36aff633ebe8523f073e98d684e05f189a2a4e784293d`
- `special_tokens_map.json` 411 B / `ff3b4a612c4e447acb02d40071bddd989fe0da87eb5b7fe0dbadfc4f74de7531`
- `tokenizer.model` 499,723 B / `9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347`

---

## 4. 残留观察（非本次告警阈值/核对项，仅提示）

- `wikitext103` 的 validation/test parquet 与 `wikitext2` 字节完全一致（沿用首轮观察），但本次新增的 `train_shard_0.parquet` 为独立分片（156,987,808 B，hash `74da360f…`）。本次重修目标为 PG19 404，未触及该点；若任务要求真实 wikitext-103 的验证/测试集，需另行确认。此项不作为本次 FAIL（不在指定判据内）。
- manifest 由本次全量运行在末尾重新生成（`created_utc=2026-11-25T20:04:38.930903+00:00`），晚于首轮失败时间，且均由当前磁盘文件哈希核验通过，确认非旧 smoke 产物。

---

## 5. 最终 6 行 PASS/FAIL

```
PASS | 5 目录齐全 + manifest 5 键（wikitext2/wikitext103/lambada/pg19_subset/ruler_generated）
PASS | train_shard_0 已下载 156,987,808 B (≈157 MB) 且哈希一致；PG19 3 本书齐全
PASS | RULER 4×6=24 样本，input_ids 长度 = context_length (4096/16384/32768/65536)
PASS | verify checked=17 (≥15)、failures=[]、exit=0
PASS | total 168,862,321 B (<5GB)；tokenizer 4 文件哈希与 revision 一致
PASS | 告警零触发：无非零退出/404/Traceback/磁盘超阈/下载卡死/断言
```
