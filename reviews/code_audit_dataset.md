# 代码审计 — 数据集准备与 tokenizer 固定

- 日期：2026-11-26
- 角色：Code Auditor（只读）；未修改任何源码/数据/日志；本报告为唯一写入文件。
- 对象：`triadic-gdn-inference/scripts/prepare_datasets.py`、`results/manifests/dataset_manifest.json`；证据 `results/dataset_smoke_r3.log`、早期失败 `dataset_smoke.log`/`dataset_smoke_r2.log`、产物 `data/wikitext2/*`、`data/ruler_generated/niah_*.jsonl`、`checkpoints/tokenizer/tokenizer_config.json`。
- HEAD 实核：`c8035c5329768cf39d11b4c9e1122133b9e10d66`（本轮已由主会话提交；此前审计时仍为 `94302a8`）。脚本 mtime `03:55:30` 早于 r3 日志/清单 `03:55:41`，无运行期改码。

## 1. 六项重点核对

| # | 核对项 | 判定 | 证据 |
|---|---|---|---|
| 1 | tokenizer 来源 / 固定 revision / vocab 32000 | **通过** | `prepare_datasets.py:21-26` `REV["tokenizer"]="d02ad6cb9dd2c2296a6332199fa2fdca5938fef0"`；`:27` 固定 4 个文件；`:64-66` 全部用 `hf_model("hf-internal-testing/llama-tokenizer", REV["tokenizer"], f)` 下载并记录 bytes/sha256；`:68-72` `LlamaTokenizerFast(...)` 后断言 `len(tok)==32000`。manifest `:10-35` 记录 source/type/revision/`vocab_size_expected=32000`/`vocab_size=32000`/四文件 sha256；r3 日志 `vocab: 32000`。模型 config `vocab_size=32000`（`model_manifest.json`），一致 |
| 2 | 数据集 URL 是否 pinned revision | **通过** | `REV` 中 `wikitext=b08601e…`、`lambada=900124b…`、`pg19=4d28bd…`；`hf_model:38-40` 统一生成 `.../resolve/{rev}/{file}`；`:79,86,91,95,100` 所有下载均带对应 rev。manifest `:4-9` 固化四个 revision。早期失败 `dataset_smoke.log` 是 URL 指向 `_builder` 变体导致 404，已改为 pinned `resolve/{rev}` 文件直链，r3 通过 |
| 3 | RULER/NIAH seed / 长度 / 位置 / 数量 | **通过** | `:28` `SEED=20261126`，`:107` `random.Random(SEED)`，manifest `:3,:106` 与 r3 无冲突；`:111` 四长度 `(4096,16384,32768,65536)`；`:113-114` 位置 `start/middle/end` × needle 数 `1/2` → 每组 6 样本，共 24 条；`:115-126` 固定 needle 文本、确定性插入、逐条记录 `sample_id/context_length/needle_count/position/answer/input_ids`；manifest `:47-108` 四组 `samples=6`、完整 `sample_ids`、逐组 bytes/sha256；磁盘 4 个 `niah_*.jsonl` 与清单一致。早期 `dataset_smoke_r2.log` 的 `FileNotFoundError`（`ruler_generated` 目录不存在）已由 `:105-106` `mkdir(parents=True, exist_ok=True)` 修复 |
| 4 | manifest 是否含 sha256/bytes/sample_ids/preprocessing/预算断言 | **部分通过（preprocessing 字段与 tokenizer 实际行为不符）** | 齐全项：tokenizer 四文件与 wikitext2 两 split 的 bytes+sha256（`:15-45`）、RULER 四组 bytes+sha256+sample_ids（`:47-108`）、`seed`、`revisions`、`total_bytes=8014538`、`within_5GB=true`（`:117-118`），代码 `:143-145` 超预算直接 `RuntimeError`。**缺陷**：manifest `:111` 写 `"bos": false`，但 `checkpoints/tokenizer/tokenizer_config.json` 实际 `"add_bos_token": true`，且 manifest 自身 `:34` 的 roundtrip 为 `"<s> The quick brown fox jumps over the lazy dog."`——说明 `tok.encode()` 自动插入 BOS；RULER 的 `base_ids=tok.encode(filler)`（`:109`）与 `nid=tok.encode(needle)`（`:116`）都带 `<s>`，BOS 被平铺进 filler 并在 needle 插入位置重复出现。见 §2 必改 |
| 5 | 是否把数据准备当质量结论 | **通过** | 脚本只打印 `total_bytes/within_5GB/vocab/roundtrip/datasets`（`:149-151`），r3 日志同内容；无 PPL/LAMBADA/PG-19/RULER accuracy 指标、无“质量提升/加速”字样；`FINAL_REPORT.md:27` 仍明确“质量评测：未做 PPL/LAMBADA/PG-19/RULER”，未拿数据准备冒充结果 |
| 6 | 是否仅 Windows | **通过** | 脚本头 `:1` “Windows only”；无 vLLM/SGLang/nano-vLLM import，无 WSL2 调用；纯 `urllib`/`transformers`/`pathlib`；`model_manifest.json:41` scope 仍 Windows only；无框架集成源码 |

## 2. 必改项

1. **BOS 声明与实际 tokenization 不一致**：要么把 tokenizer 实例化改为 `LlamaTokenizerFast(..., add_bos_token=False)` 并按此重生成 `input_ids`/roundtrip/manifest，使 sequences 与 `preprocessing.bos=false` 一致；要么把 manifest 的 `bos` 改为 `true`，并明确记录 RULER needle 的 token id 内含 `<s>` 的处理策略。当前 manifest 自称“评测唯一真源”，该字段会误导后续 PPL/RULER 评测的 token 对齐（`reviews/data_analyst_init.md:12` 要求 BOS/EOS 策略与清单一致）。修复后须重跑 `--smoke` 并核对 `sample_ids`/sha256 变化。

## 3. 非阻断提示

- `:107` 的 `rng = random.Random(SEED)` 实际未被使用；生成靠固定字符串与确定性平铺，结果可复现但“seed”名义化。建议删除或使用它做 needle 位置扰动并记录。
- smoke 仅覆盖 `wikitext2 + ruler_generated`（r3 日志 `datasets`），`wikitext103`/`lambada`/`pg19_subset` 的 pinned URL 尚未实跑；正式准备须核实这些链接可用并把全部数据集写入 manifest。
- `FINAL_REPORT.md:27` 仍写“tokenizer revision 未 pin”，与本轮已固定的 d02ad6c… 冲突，属台账滞后（不在本审计写权限内），由主会话回填。
- `dataset_smoke.log`/`r2.log` 的失败已由 r3 修复并留痕，未发现掩盖失败或覆盖证据的行为。
- 早期 HEAD 为 `94302a8`，当前 `c8035c5`（已提交完整工作）；数据集产物仍为未跟踪文件，提交前建议连同 manifest 一并纳入版本控制。

## 4. 结论

**需修改（仅 §2 一项；其余五项通过）。**

- tokenizer 来源/revision/vocab、数据集 pinned revision、RULER 长度/位置/数量、哈希/预算字段、非质量结论、Windows-only 均合规；早期 404 与 mkdir 失败均有日志并已修复。
- 必改：`bos=false` 与 tokenizer `add_bos_token=true`、roundtrip `<s>` 的矛盾必须先解决，再进入 PPL/RULER 质量评测。
- 本结论不构成任何质量或系统加速判定；E2/E8 与框架集成仍冻结，tokenizer pin 修复后方可进行质量实验。
- 下次复审触发：修正后的 `prepare_datasets.py` + 重跑 smoke 日志 + 新 manifest（BOS 策略自洽、哈希/样本清单更新）；若把数据集准备写成质量结论，判 BLOCK。

---

## 复审 #2 — BOS 必改闭环

- 日期：2026-11-26；只读；本报告唯一写入。HEAD 仍 `c8035c5…`。

| 项 | 判定 | 证据 |
|---|---|---|
| BOS 必改已闭环 | **通过** | `prepare_datasets.py:71` 在 `tok.encode()` 之前设置 `tok.add_bos_token = False`，`:72` 写入 `manifest["tokenizer"]["add_bos_token"]`；manifest `:33` `add_bos_token:false`、`:35` `roundtrip:"The quick brown fox jumps over the lazy dog."`（无 `<s>`）、`:112` `preprocessing.bos:false`，三者一致；`dataset_smoke_r4.log` 的 roundtrip 与 vocab=32000 同步更新 |
| 重生成产物完整 | **通过** | manifest RULER 四组：4096/16384/32768/65536 各 `samples=6`、6 个 `sample_ids`、bytes 与 sha256 已更新（如 4096 组 `154127B / 68f2be28…`，旧为 `148453B / 8d92542e…`）；磁盘 4 个 `niah_*.jsonl` 字节数与 manifest 逐项一致；tokenizer 四文件仍记录 sha256，`vocab_size=32000`，`total_bytes=8179015 < 5GB`、`within_5GB=true`。脚本 mtime `03:57:11` 早于 manifest/r4 `03:57:23`，无运行期改码 |
| 新风险 | **未发现** | 只是关闭 tokenizer 自动 BOS 并重生成数据/清单；数据集 URL、pinned revision、RULER 长度/位置/数量、预算守卫、Windows-only、无框架均未变；无质量结论或加速宣称 |

### 结论

**PASS — 唯一必改项已闭环，无新风险，可进入后续质量评测的数据侧准备。**

- 非阻断遗留（同初审）：`rng` 仍未使用、smoke 仍仅覆盖 wikitext2+ruler_generated、`FINAL_REPORT.md:27` 的“tokenizer revision 未 pin”表述滞后需主会话回填。
- 边界不变：本 PASS 仅覆盖数据准备合规；不得当作质量/系统加速结论，E2/E8 与框架集成仍冻结。

---

## 复审 #3 — PG19 GCS URL、`path` 字段与 verify 脚本

- 日期：2026-11-26；只读；本报告唯一写入。HEAD 仍 `c8035c5…`。

| 项 | 判定 | 证据 |
|---|---|---|
| PG19 URL 修正方向 | **通过（方向正确，缺可达性证据）** | `prepare_datasets.py:108-110` 改为 `https://storage.googleapis.com/deepmind-gutenberg/{name}` 并注明 PG19 正文在 GCS 而非 HF repo；原 HF resolve 拼接 404 已由 `reviews/runtime_monitor_dataset.md:22-34` 实测定位。**但全仓检索 `storage.googleapis`/`deepmind-gutenberg` 只命中脚本本身，无 RM 探针日志/产物证明新 URL 可达**；用户所述“RM 实测”未落盘为可核证据 |
| `path` 字段全覆盖 | **通过** | `:66,85,94,100,111,140` 对 tokenizer、wikitext2/103、lambada、pg19、RULER 均写 `path`；当前 smoke manifest 10 条（4 tokenizer + 2 w2 + 4 RULER）均带 path/sha256/bytes。r4 输出 `total_bytes=8179015`、`within_5GB=true`、vocab 32000、roundtrip 无 BOS，与复审 #2 一致，无回归 |
| `verify_datasets.py` 正确性 | **通过（但能力有限）** | `:13-21` 递归收集含 `path/sha256/bytes` 的条目，`:29-36` 逐条比对存在性、sha256、bytes，`:37-40` 输出 checked/failures/total/keys，`:41-42` 有失败、超预算或 `entries<15` 则 `SystemExit(1)`。smoke 10 条 → `failures=[]` 但退出 1 属预期，非数据错误；脚本只读、无新风险 |
| **是否允许全量重跑** | **阻止（先修 §必改项）** | `fetch()` `:33-34` 仅在文件不存在时下载；磁盘 `data/wikitext103/validation-00000-of-00001.parquet` 与 `test-...parquet` 的 sha256 前 16 位分别为 `204929B7FF9D6184`/`5F1BEA06…`，与 wikitext2 **逐字节相同**（`reviews/runtime_monitor_dataset.md:42,57-58` 已标 FAIL）。直接全量重跑会跳过这两个坏文件，并把重复内容当作真实 wikitext-103 写入新 manifest；`verify_datasets.py` 只核 hash 一致性、无法发现语义重复 |

## 必改项（全量重跑前置）

1. 删除或强制覆盖 `data/wikitext103/` 下两个错误 parquet，确保全量运行真正下载 wikitext-103；在 `verify_datasets.py` 增加“wikitext103 与 wikitext2 sha256 不得相同”的交叉检查（或至少由 RM 在下载后核对并留痕）。
2. 补齐 PG19 GCS URL 的可达性证据（RM 探针日志：首本 `validation/1022.txt` 返回 200 且字节/类型合理），或在全量运行中由 RM 以 404 为中止阈值逐本核对；当前只有代码注释，无产物级证据。

## 非阻断提示

- 全量运行成功判定应为 `failures=[]` 且 `checked≥15` 且 `exit=0`；smoke 的 `exit=1` 只因条目数不足，不得被解释为失败数据。
- 全量须显式 `--pg19-books` 取值并按计划启用 RM、统一日志、START/END 与退出码登记（EA `experiment_auditor_init.md:81-82`、PS `:555`）。
- tokenizer BOS 已闭环，无回归；仍无框架集成、无质量结论；E2/E8 继续冻结。

## 结论

**需修改（阻止立即全量重跑）** —— 本轮三项改动方向正确、无新代码风险，但磁盘上 wikitext103 与 wikitext2 重复的旧产物会被 `fetch()` 跳过并写入新 manifest，且 PG19 GCS 可达性无落盘证据；完成上述两项必改并 RM 签署后再允许全量重跑。本结论不构成质量/加速判定。

---

## 复审 #4 — 必改闭环与全量重跑授权

- 日期：2026-11-26；只读；本报告唯一写入。HEAD 仍 `c8035c5…`。

| 必改项 | 判定 | 证据 |
|---|---|---|
| wikitext103 语义重复 | **已闭环（代码层；待全量实测兑现）** | `prepare_datasets.py:89-95` 为 w103 增加第三个 split `train_shard_0`，指向 `wikitext-103-raw-v1/train-00000-of-00002.parquet`（与 w2 的 validation/test 不同文件）；`:96-98` 单独落盘为 `wikitext103/train_shard_0.parquet`（当前磁盘尚不存在，故 `fetch()` 不会跳过）；`:99-101` 记录 path/bytes/sha256；`:102-104` 若其 sha256 等于 wikitext2 validation 则 `RuntimeError`。`:92-94` 注释说明 HF 对 w2/w103 的 validation/test 本就是同一文件——这解释了原“相同 hash”的合法性，用户所述 HF API 证据未在仓库内单独落盘，但代码注释与之一致 |
| PG19 GCS 可达性 | **已闭环** | `results/pg19_gcs_probe.log` 全文 `PG19_GCS_PROBE 200 68996 512`：HTTP 200、Content-Length 68996，证明 `storage.googleapis.com/deepmind-gutenberg/{name}` 首书可访问；`prepare_datasets.py:117-118` 使用该 URL。探针只覆盖第一本，全量仍须逐本以 404 为中止阈值由 RM 监视 |
| verify 脚本 | **无新风险** | `verify_datasets.py` 仍按 `path/sha256/bytes` 逐条校验、`failures=[]` 且 `checked≥15` 且 `exit=0` 才通过；smoke 10 条退出 1 属预期 |

### 授权判定

**PASS（必改闭环）— 有条件允许全量重跑。**

- 两项必改在代码与探针层面均已落实，无新代码风险；改动只触及非 smoke 分支（脚本 mtime `04:02:53` 晚于 r4 smoke `03:57:23`，故 r4 的 8,179,015/vocab 32000/无 BOS 仍有效，但建议跑后补一次 smoke 确认无回归）。
- 全量重跑条件：①显式 `--pg19-books`（如 3）并由 RM 登记 PID/统一日志/START-END/退出码，404/OOM/Traceback/超时即中止；②确认 `wikitext103/train_shard_0.parquet` 实际下载（约 157MB）且断言未触发、hash 与 w2 validation 不同；③跑后 `verify_datasets.py` 输出 `failures=[]`、`checked≥15`、`exit=0`，manifest 含 5 个数据集键、`within_5GB=true`、所有文件 path/sha256/bytes 匹配。
- 边界不变：本授权只覆盖数据准备；不得把数据准备当质量或系统加速结论，E2/E8 与框架集成继续冻结，tokenizer BOS 已闭环无回归。

---

## 复审 #5 — 全量数据准备后审计

- 日期：2026-11-26；只读；本报告唯一写入。HEAD 实核仍 `c8035c5…`。
- 对象：`scripts/prepare_datasets.py`、`scripts/verify_datasets.py`、`results/dataset_full_r2.log`、`results/dataset_verify.log`、`results/manifests/dataset_manifest.json`。

| 核对项 | 判定 | 证据 |
|---|---|---|
| pinned revisions / seed | **通过** | manifest `:3` `seed=20261126`；`:4-9` tokenizer `d02ad6c…`、wikitext `b08601e…`、lambada `900124b…`、pg19 `4d28bd…` 与脚本 `REV:21-26` 一致；`:38-40` `hf_model()` 全部 `resolve/{rev}/`；PG19 正文走 GCS `:117-118`（探针 200/68996 已在复审 #4 落盘）。`dataset_full_r2.log` 的 vocab=32000、roundtrip 无 BOS，与 BOS 修复一致 |
| 无运行期改码 | **通过** | `prepare_datasets.py` mtime `04:02:53`、`verify_datasets.py` mtime `04:00:52`，均早于 manifest/full log `04:04:43` 与 verify log `04:04:44`；HEAD 未变；full log 无 Traceback/404/非零退出，正常输出 5 个数据集键 |
| hash 验证真实 | **通过** | `verify_datasets.py:13-21` 递归收集带 `path/sha256/bytes` 的条目，`:29-36` 实际 `read_bytes()` 计算 sha256 并比对大小；`dataset_verify.log`：`checked=17, failures=[], within_5GB=true, dataset_keys` 5 个，脚本 `failures or not within_5GB or len(entries)<15` 才退出 1，本轮无失败即退出 0。审计独立抽查：`wikitext103/train_shard_0.parquet` 156,987,808B / sha16 `74DA360F…` 与 manifest 一致且 ≠ w2 validation `204929B7…`；PG19 三本 `1022.txt(68996)/11155.txt(502104)/13089.txt(576815)` 的 sha16 与 manifest 逐本一致；w2 两 split 亦一致 |
| manifest 5 键 + 预算 | **通过** | `keys=wikitext2,wikitext103,lambada,pg19_subset,ruler_generated`（full log 与 verify log 同）；`total_bytes=168,862,321`（约 161MB）<5GB，`within_5GB=true`，脚本 `:163-165` 超预算 `RuntimeError`；PG19 `books=3` 均来自 GCS 并有 path/bytes/sha256；RULER 四长度 × 6 样本与 manifest sample_ids 保持完整；所有文件记录含 `path`，`add_bos_token=false` 与 `preprocessing.bos=false` 自洽 |
| 未当质量结论 | **通过** | full/verify 日志只含 total/within_5GB/vocab/roundtrip/datasets 与 checked/failures/keys；无 PPL/LAMBADA accuracy/RULER retrieval 或加速/贡献表述；`FINAL_REPORT.md:27` 仍明示质量评测未做，数据准备未被包装为成果 |
| E2/E8 与框架仍冻结 | **通过** | 仓库无框架集成源码；`DECISIONS.md:12,16` 与 golden_manifest 的 16 条 unlock_condition 仍冻结 E2/E8；本轮只产出数据文件/清单，未触及模型或 serving |

## 结论

**PASS — 仅限全量数据准备的执行合规与产物真实性。**

- 六项全部通过：pinned revisions/seed 一致、无运行期改码、verify 按 path/sha256/bytes 真校验（17 条全匹配）、manifest 5 键且 168,862,321B <5GB、未把数据准备写成质量结论、E2/E8 与框架仍冻结。
- 前置必改已全部兑现：wikitext103 独立 train shard（hash 与 w2 不同）、PG19 GCS 可达且有实测探针、BOS 策略自洽、verify 脚本随全量产物通过。
- 边界：本 PASS 不构成任何质量（PPL/RULER/LAMBADA）或系统加速判定；进入质量评测前仍需按计划固定评测协议并与 kernel 版本配对。
- 下次复审触发：正式质量实验产物，或任何把数据准备当质量/加速结论、覆盖冻结 E2/E8、启动框架集成的行为（后者 BLOCK）。
