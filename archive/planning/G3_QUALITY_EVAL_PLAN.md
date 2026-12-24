# 质量评测解冻执行计划（G3，v2 — 修正 CA 5 项必修）

> 授权：项目所有者 2026-12-01 "允许…质量评测解冻"。按 §51/§52 先例走完整五角色 + PS §55 复签。
> v2 修订：CA `reviews/ca_g3_quality_plan.md` 五项必修全部闭环——LAMBADA 末词（多 subtoken）评分协议、RULER 查询/答案与位置、判定分支补全、margin/功效对齐、纯函数测试边界。

## 1. 目标

三方（fused/two_pass/reference）在 E4 上的**受控质量对照**：验证 fused kernel 未损害模型输出质量。仅报 delta，**不做"质量成功/非劣性已证"宣称**。

## 2. 协议（预注册，修毕 CA 5 项）

### 2.1 LAMBADA（末词多 token 协议）

- **数据**：`lambada_openai`（HF，pinned revision，tokenizer `d02ad6cb…` 校验）。
- **HF auth 缺失处置（预注册，修 Plan Auditor B3）**：LAMBADA 为 gated 数据集；若无 HF token / 数据文件缺失 → **fail-fast：打印缺失路径并以 exit≠0 中止，禁止带空数据继续跑出 `acc=0.0, n_valid=0` 假结果**。fallback = 手工下载指引后中止；该 run 不写结果文件。
- **切分**：context = 末词之前的全部 token；target = 末词的**完整** token 序列（多 token）。
- **主指标**：teacher-forced **exact match**——对 target 全部 token 联合似然取 argmax 生成，与 gold 字符串规范化后 exact match；同时报 first-token accuracy 作为**诊断**（不得标为 LAMBADA accuracy）。
- **覆盖率披露**：单 token 末词 passage 占比、多 token 末词 passage 占比；若多 token 末词 <5% 则降级为 first-token diagnostic 并如实报告。

### 2.2 RULER S-NIAH 短上下文

- **上下文**：1K/2K/4K（prefill chunkwise，4K 显存估算 <2GB，smoke 中记录 peak memory 并把 >3.5GB 作为中止条件——**代码须实现真实 abort 分支：超限即 exit≠0 停止，禁止只记字段继续跑**）。
- **规格（预注册，修 Plan Auditor B2）**：**50 样本 × 3 任务（s_niah_1/2/3）× 3 长度（1024/2048/4096）= 450 样本/模式**；三任务必须**独立采样**（不同 seed 命名空间：`seed = 20261126 + task_idx*100000 + i`），严禁同 seed 同函数复制（伪重复使功效论证失效）。**编排**：`--length` 为单值参数 → 全矩阵 = 3 lengths × 3 modes = 9 次 ruler 运行 + 3 次 lambada 运行（3 modes × 1），由编排脚本逐个串行（单 GPU 互斥），总输出 = 每 run 一个 `opt_q_<task>_<mode>_L<len>.json` + 汇总 `opt_q_summary.json`（运行时生成，含全 12 run 索引与逐 run exit 码）。
- **位置 3 分桶（预注册）**：needle 位置均匀采样于**全长度范围 `[0, L-10]`**（不再排除前 1/4），按位置三分桶 前 [0,L/3) / 中 [L/3,2L/3) / 后 [2L/3,L)；每样本记录 `position_bucket` 字段，结果按桶分别报 EM。
- **模板**：needle 注入 haystack（合成 essays，seed 固定），位置分布 = 3 个预注册分桶（前/中/后）× 多 needle 数；**完整答案评分**（EM 基于完整答案，不取 `answer[:1]`）。
- **合成声明**：明确标为 synthetic short-context，**不宣称标准 RULER 完全复现**；位置分桶报告。
- **移除 `[:-64]` 截断**：needle 与 haystack 完整保留。

**ERRATUM 2026-12-01（append-only，原行不改；Plan Auditor smoke 复审发现）**：id-soup 版合成样本（`ruler_needle_sample` 随机 id + 以 haystack 末 token 为 query）在 smoke 中产出**全模式 0/0 的假平行**——查询没有检索指令、任务无从作答，违反"受控检查"的可解释性要求。**自 full run 起改用自然文本 NIAH**：haystack = LAMBADA 自然 passages 合成拼装（长度截断到 1K/2K/4K），needle 句 `The magic number is N.` 注入全范围随机位置，问题模板 `Question: What is the magic number?\nAnswer:` 追加；答案 = needle 数字的 token 序列，贪心生成后 **完整答案 EM**；三任务 = 独立 seed 命名空间 `20261126 + t_idx*100000 + i`（均为 **1 needle**——多 needle 变体因"单数提问 vs 多答案"歧义不纳入）。位置分桶按 needle 在 token 序列中的实际位置三分。若参考模式准确率仍为地板（0），须作为 floor effect 如实披露"parity 不具信息量"，不得声称通过。

**ERRATUM-2 2026-12-01（append-only；Plan Auditor 复审发现截断 bug）**：初版自然文本构造先拼 question 再 `ids[:L]` 截断，2K/4K 下问题模板被整体截掉（1K 下丢 `Answer:`），导致 2/3 矩阵不可答。已修：先按 `L - len(question_ids) - 4` 预算拼 haystack，再拼 question 并断言总长 ≤ L；回归测试覆盖 256/1024/2048/4096 的尾部完整性。**该 bug 的 smoke 结果（02:27Z）作废归档，须重跑 smoke 后 full run。**另：首轮 full run（02:32:50Z 启动，lambada fused）在发现该 bug 后**人工中止**（FULL_EXIT=-1，无结果文件写出，日志保留 START 无 END 作为中止证据），不构成数据。

### 2.3 三路序列保真

- fused/two_pass/reference 共用同一 `input_ids`（prefill 全部 chunkwise，decode 各自 mode）。
- 产物记录 `input_ids_sha256` + 逐样本 id 列表；三模式断言一致；`reset_states()` 每模式前调用。
- reference 的 naive recurrence 使用 float 而 fused/two_pass 使用 bf16——差异作为预期数值边界，不单独解释为退化。

### 2.4 判定分支（四分支预注册）

- `QUALITY_PARITY_WITHIN_CI`：CI 含 0（passage 级 bootstrap，≥10,000 resamples，seed 预注册，percentile/BCa 预注册，分层键 LAMBADA/RULER×length）。
- `QUALITY_REGRESSION_FLAGGED`：CI 下界 < −margin（margin = 5pp，基于 RULER n≈450 半宽 3–4.6pp 的功效修正；LAMBADA n≈5k 半宽 1.4pp）。**两任务共用 5pp 为有意选择（保守方向一致，避免事后挑 margin）**，但 LAMBADA 须同时披露其 1.4pp 半宽供读者判断。
- `QUALITY_IMPROVEMENT_FLAGGED`：CI 下界 > 0。
- `QUALITY_INCONCLUSIVE`：其余（CI 跨 0 但下界 ≥ −margin）。
- 措辞：仅"受控检查通过/未见可测退化"，禁止"质量成功/质量等价/贡献成立"；CI 含 0 不推出等价。

## 3. 代码改动白名单（3 文件）

| 文件 | 改动 |
|---|---|
| `scripts/quality_eval.py`（新增） | LAMBADA + RULER 短上下文三方评估；**纯逻辑（`classify_quality_outcome`、`sample_indices`、RULER 样本构造）与 GPU/model 执行分离**，保证 `tests/test_profile_tool.py` 可无 GPU 运行 |
| `tests/test_profile_tool.py`（追加） | 四分支 classify、样本抽样、RULER 位置分桶纯函数测试 |
| `scripts/download_quality_data.py`（新增） | LAMBADA HF datasets 下载（pinned revision）+ RULER 合成生成（seed 固定）；仅下载 LAMBADA 测试集，不落大文件；复用/校验 `dataset_manifest.json` 的 tokenizer 与 LAMBADA 哈希，不得修改 tokenizer |

## 4. 五角色闭环

CA 方案 → 实现 → CA diff → EA 签 → PS §55 → smoke（每任务 5 样本）→ EA smoke 复审 → 全量（RM）→ EA 结果 → DA → Plan → E18 落账 + PAPER_DRAFT 升级（#7 披露型→受控检查）。

## 5. 实现层必修（2026-12-01 Plan Auditor B1 FAIL 清单，CA diff 复审要点）

1. **bootstrap/CI + 四分支调用**：`quality_eval.py` 必须实现 passage 级 bootstrap（≥10,000，seed 预注册，percentile）并在 main 中**实际调用** `classify_quality_outcome`，输出落 `ci_95` + `outcome` 字段——四分支判定必须可产出。
2. **RULER 任务去重**：三任务独立 seed 命名空间（见 §2.2），禁伪重复。
3. **位置 3 分桶实现** + `position_bucket` 输出字段（见 §2.2）。
4. **去硬编码**：`prefill_mode_invariant` 不得写死 True——要么实现三模式同序列真实断言，要么删该字段并披露未验证。
5. **逐样本 `input_ids_sha256`**（计划 §2.3 承诺）落盘。
6. **>3.5GB 真实 abort 分支**（见 §2.2）。
7. **LAMBADA fail-fast**（见 §2.1）+ `download_quality_data.py` **pinned revision 真实传参** + `dataset_manifest.json` 校验读取（`TOKENIZER_REVISION` 常量不得定义后弃用）。
8. **环境断言对齐**：去掉 `os.environ.setdefault` 静默补值，改 assert 式（与 `t4_paired_blocks.py` 先例一致）。

## 6. 运行封装（继承 `PHASE_G_PLAN.md` 统一规范）

退出码直接捕获（START/END 成对 append-only，禁回填）；LAMBADA 数据缺失 / 显存超限 / 护栏失败即 exit≠0 中止记 `abort_reason`；重试换新 run_id 不覆盖；`opt_q_summary.json` 记录全部 12 run 的 exit 码。

## 6.1 地板效应与披露（EA smoke2 条件，2026-12-01）

- 本 checkpoint（E4）质量处于地板：EA 复核记录 WikiText teacher-forcing NLL **10.7862**（≈ln32000=10.37 的随机水平），本机诊断另测 CE **8.71**（协议不同，取较优者披露）——两者均表明模型仅略优于随机；短提示生成不可读。
- 因此 **LAMBADA/RULER 的 EM 若全为 0，仅作 floor effect 披露："parity 不具信息量"，禁止任何"受控检查通过/无质量退化/质量等价"宣称**；G3 结论只能是"未观察到可测差异，但评测在地板，无法建立非劣性"。
- 全量 run 在 EA smoke2 签署前已启动（02:44:49Z，matrix pid 40744）——排队记录如实披露，不构成质量证据。
- 已知缺口（披露）：`quality_eval.py` 未在运行时校验 `TOKENIZER_REVISION`/`dataset_manifest.json` 哈希（下载脚本已校验）；LAMBADA 指标为 token-id 精确匹配（非计划 §2.1 的字符串规范化 EM），模式间对照公平但绝对分不可与文献直接比较。

## 7. 红线

不做 NLP 质量成功宣称；CI 含 0 只称"受控检查通过"；三方对照不做性能比较；tokenizer pinned 不变；E7/E13–E16 产物不覆盖；输出 `opt_q_<task>.json` + 拒覆盖 + `prefill_mode_invariant`/`bootstrap`/`memory_peak_mb` 字段；旧 `run_quality_eval.py` 冻结不作为 G3 证据。
