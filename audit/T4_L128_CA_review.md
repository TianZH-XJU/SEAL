# CA 审计 — T4 L128 配对块实验（Critical Auditor，五角色链第 1 环）

- 日期：2026-12-01（运行日当天）；角色：CA（对抗式关键审计）。
- 审计对象：`T4_EXECUTION_PLAN.md`（预注册协议）+ `triadic-gdn-inference/scripts/t4_paired_blocks.py` + L128 30×2 结果与执行证据 + 冻结/命名红线。
- 方法：独立脚本取证（不复用他人中间产物），只读运行：
  - 全量 `json.load` + `raw_decode` 尾部解析 + 原始字节重复键/大括号配平扫描（60 文件）；
  - RM 日志 START/END 全解析（配对、区间重叠、PID 归属）；
  - `created_utc` vs START/END 窗口 vs mtime 三方比对；
  - `logs/48h/frozen_before_opt4_full22.txt` 22 项独立 SHA256 重算；
  - `git status/diff/log --diff-filter=A` 取证。
- 与 EA/DA 报告的关系：本报告独立重算，结论交叉一致处注明；§7 为 DA 遗留待裁项（3 文件改写事件）的**最终裁定**。

---

## 1. 配对块设计：同 block 同 seed（fused/two_pass 两臂）— **PASS**

- 协议：`T4_EXECUTION_PLAN.md:12,14`（同 pinned token 序列、每 block 独立进程、不复用 state）。
- 实测：60/60 文件 `seed = 2026112600+block`，30 个 block 各 2 臂 seed 完全一致（0 例不配对）；`token_hash` 每 block 两臂**完全相同**（30/30）；`final_state_sha256` 60/60 互异（无状态轨迹复用证据）。
- 独立性由代码保证：`t4_paired_blocks.py:66-69`（每次进程内 `torch.manual_seed` → 重新生成 prompt+tokens）、`:64 reset_states()`、每次调用仅跑一个 arm（`:115-119` 参数仅 config/block/arm/seed）。
- 附带小项（不改判）：①计划文本写 `seed=20261126+i`（`T4_EXECUTION_PLAN.md:28`），实际为 `2026112600+i`（与脚本文档串 `:4-5` 一致）——公式字面偏离但配对性质不受影响，须落账更正；②prompt 未单独哈希（`token_hash` 只覆盖 16 个 decode token，`:68-69`），同 seed 同代码路径下 prompt 必然一致，属记录完整性小缺口。

## 2. 每臂单进程（one-process-per-arm）— **FAIL**

独立区间重叠分析（START→同 (block,arm) 下一条 END 配对，PID 区分，重叠 >0.5s 计）：

- **同臂并发孪生 17 对**：block **20 fused**（9.7s）与 block **21/22/23/25/26/27/28/29 的两臂**（各 16 对，重叠 18s–106s），例：`phase1_profile_rm.log:166 START block21 fused pid=32120` + `:168 START block21 fused pid=44868` → `:169/:171` 两条 `exit=0` END。
- **跨臂/跨块并发 5 对**：如 b20 fused 孪生 vs b20 two_pass（9.4s）、b24 two_pass vs b25 fused（8.9s）、b25 fused 孪生 vs b25 two_pass（5.3s）——**同一配对块的两臂在 GPU 上同时活跃**，配对两侧受污染未必对称。
- **无 START 的并发产物**：`opt_t4_L128_block20_two_pass.json` 的 `created_utc=05:32:13.51` 落在 b24 two_pass 窗口内，日志中不存在对应 START ⇒ 至少 1 个未登记 GPU 进程（`phase1_profile_rm.log:164-165` 是该臂唯一登记尝试，`exit=1`）。
- **两个 START 无 END（退出码未闭合）**：`phase1_profile_rm.log:136`（block14 fused pid=56092）、`:145`（block16 fused pid=55408）。
- 根因（代码层）：`t4_paired_blocks.py:122-126` —— `dst.exists()` 只在**进程启动时**检查，真正写盘在 `:126`（运行 ~40-80s 之后）且为非原子 `write_text`；孪生进程双双通过检查、双双 `exit=0`、后写者覆盖先写者（TOCTOU 竞态）。**这正是 3 个文件出现尾随多余 `}` 的成因**（见 §7）。
- 协同证据：孪生期内单进程时长由 ~45s 涨到 69–106s（如 b28/b29），`step_wall_us` 极值 36ms–588ms，与双进程 GPU 争用一致。
- 缓解事实（如实记录）：block 0–13 严格串行单进程；孪生区多数 block 两臂均有孪生（争用大体对称）；clean 区 gmean=1.157 vs 孪生区 gmean=1.125（差异小）。**但协议红线 `T4_EXECUTION_PLAN.md:14,37`（block 独立进程保真）在 05:19:31–05:42:31 窗口内不成立 ⇒ FAIL。**

## 3. 退出码直接捕获（不回填）— **FAIL（覆盖面/归属）**

- 支持"直捕"的证据：`git diff --numstat` 对 `phase1_profile_rm.log` = **260 insertions, 0 deletions**（审计时点；EA 时点 248）⇒ T4 段为增量追加，历史行未改写；T4 END 行格式为 `END t4 … exit=N` 实时戳，无 `NOT_CAPTURED` 标记；文件头 `:2` 的 "NOT captured / exit inferred" 免责声明只覆盖 **Gate A L64 段**（`:3-6` 带 `artifact_trace_mtime` 标签），T4 段无此标签；`exit=1` 实例与真实失败吻合（04:49:24 三次 0.07s 拒覆盖、`:194-195` 91ms 拒覆盖）——不可能由产物反推。
- 但覆盖面不足，按"每臂直捕"要求判 FAIL：
  - 89 START / 87 END（EA 计数，本审计复核 2 个 L128 START 未闭合：`:136`、`:145`）；
  - **`opt_t4_L128_block20_two_pass.json` 由完全未登记的进程产生**（见 §2），该臂没有任何 `exit=0` 直捕记录 ⇒ 无法排除事后补写风险；
  - END 行**不带 PID**，孪生窗口内 END 无法归属到具体进程（同臂两条 `exit=0` 无法判定哪一个写了最终文件）。
- 另：`--plan` 编排器未落地（见 §6），实际驱动器不在版本库内，退出码捕获逻辑不可审计。

## 4. `TRITON_DEFAULT_FP_FUSION=0` 强制 — **PASS（附条件）**

- 硬断言：`t4_paired_blocks.py:56-57`（环境变量非 "0" 直接 RuntimeError，不可能产出 JSON）；记录于 `:97`。
- 实测：60/60 文件 `fp_fusion == "0"`（唯一取值）。
- 条件：日志层无 T4 专用 env 回显（`phase1_profile_rm.log:7 ORCHESTRATOR … fp_fusion=0` 属 Gate A 段），结论依赖运行时字段 + 硬断言，落账时注明"无独立日志回显"。

## 5. AB/BA 随机化预注册顺序 — **FAIL**

- 预注册：`T4_EXECUTION_PLAN.md:12`"两 arm 交替 AB/BA 随机化（预注册 RNG seed）"、`:37`"AB/BA 预注册不事后挑"；CA diff `reviews/ca_t4_diff.md:19` 与 EA 签署 `reviews/ea_t4_signoff.md:10` 均勾选"parity 决定（偶 fused-first / 奇 two_pass-first）✓"。
- 实测：**L128 30/30 block 全部 fused-first**（START 顺序与 60 文件 `created_utc` 双证据一致），含全部 15 个奇数块 ⇒ parity 规则 15/15 违反，随机化 0 实现；`t4_paired_blocks.py` 内**无任何排序逻辑**（`main()` 仅接单臂参数）。
- 影响：臂序与块内时间序完全混杂（fused 恒先、two_pass 恒后），顺序/热漂移偏差方向为**抬高** fused 比值；DA 已交叉发现 L512 恰好全为 two_pass-first 且 gmean 几乎相同（削弱单向漂移解释），但预注册偏差成立且此前两个 ✓ 属未证实勾选，须更正留痕。

## 6. 预注册 orchestrator `--plan` 模式 — **FAIL**

- 计划白名单承诺：`T4_EXECUTION_PLAN.md:28`"orchestrator 模式 `--plan <config.json>` 输出顺序矩阵"。
- 实际：`t4_paired_blocks.py:113-120` 无 `--plan` 参数、全脚本无编排逻辑；矩阵由**未入库的外部驱动器**执行（其行为异常见 §2/§3：孪生启动、START/END 不闭合、无 PID 归属、日志行交错、`phase1_profile_rm.log:235/236` 重复 END）。
- 后果：白名单"2 文件"边界被事实突破（编排逻辑无 diff 可审），执行顺序与重试行为不可复现、不可问责。此项与 §2/§3/§5 互为因果。

## 7. 3 个被手工去尾 `}` 文件的数据完整性裁定 — **PASS_WITH_CONDITIONS**

**对象**：`opt_t4_L128_block26_fused.json`、`opt_t4_L128_block27_two_pass.json`、`opt_t4_L128_block29_two_pass.json`（三者 mtime 同为 2026-12-01 **05:43:06.019/.021/.023**，同一次操作，晚于各自 `created_utc` 35–505s，落在最后一个 L128 END（05:42:31）与第一个 L512 START（05:43:27）之间；其余 57 文件 |mtime−created_utc| ≤ 2.6s）。

**(a) 化妆性修复还是数据污染？** —— **判定：化妆性序列化修复（cosmetic），非数据污染。**
- 机制与 §2 竞态自洽：三个文件恰是同臂孪生 END 相差 30–50ms 的最紧密写竞争块（b26f `:208/:209`、b27t、b29t），多余字节为两次非原子 `write_text` 交叠的尾迹；污染源是**写竞争**，不是人为改值。
- 无任何改值迹象（见 (b) 全项通过）；若为人为拼接/取值篡改，`wall_us=16×step_wall_us` 精确关系、配对 `token_hash`、时间窗归属不可能同时成立。

**(b) 内容一致性核验（本审计独立重算）** —— 全部通过：
| 检查 | 结果 |
|---|---|
| `json.load` + `raw_decode` 整体解析、尾部残留 | 60/60 通过，三文件 trailing = `''` |
| 原始字节重复键扫描（22 个键各出现 1 次）、`{`/`}` 配平 1/1 | 60/60 通过 ⇒ **排除中部拼接/双记录混写** |
| `finite=true`、`state_count=24` | 三文件 3/3，全量 60/60 |
| schema 与未修文件逐键一致（1 个键集变体，22 键） | 三文件与 57 未修文件**完全同构** |
| `step_wall_us` 合理性与 `wall_us/16` 精确一致 | b26f 204.2ms、b27t 164.4ms、b29t 319.8ms（全在全量 36–589ms 分布内），误差 <1e-6 相对 |
| `created_utc` 落在该臂日志 START/END 窗口内 | 3/3（b26f 05:34:41 ∈ [05:33:52, 05:34:44]；b27t 05:37:06 ∈ [05:36:24, 05:37:08]；b29t 05:42:26 ∈ [05:41:26, 05:42:31]），且均有 `exit=0` END |
| `run_id`/文件名/`block`/`arm` 互证 | 一致；`seed` 与配对臂相同、`token_hash` 与配对臂逐字相同 |
| `fp_fusion="0"`、`baseline_commit=ad714b8…` 全量恒定 | 通过 |

**(c) 裁定（definitive）**：**该 `}` 剥离属可接受的化妆性修复——不因修复本身而强制重跑；接受条件为必须披露**（记录：05:43:06 一次操作、3 文件、移除 1 个尾随 `}`、修复后逐项校验如上、**修复前字节镜像已不存在 ⇒ 无法独立复核"只多一个 `}"` 这一断言**，此局限必须原文写入 `EXPERIMENT_LOG`/台账，不得写成"已完整验证"）。
**但**：三个 block（26/27/29）同时位于 §2 的孪生并发窗口内——它们必须随 block 14/16/20–29 一并按 §2 整改处置（重跑或由 EA/PS 出具书面偏离接受），**该义务源自并发执行缺陷，与 `}` 修复无关**；不得以"修复已裁定 cosmetic"为由豁免 §2。

## 8. 冻结产物未被触碰 — **PASS**

- `git status --porcelain`（全仓 99 行）除 `opt_t4_*`（新增/更新的 T4 自身产物）外**唯一改动**是 `triadic-gdn-inference/results/end_to_end/phase1_profile_rm.log`（M），且 `git diff --numstat` = **260 insertions / 0 deletions** ⇒ 仅尾部追加，符合 `reviews/ea_formal_smoke.md:15` 约定的"Gate A 原始字节前缀完整 + 尾部追加"；文件头 `:1-6` 历史 `NOT_CAPTURED` 行字节级保留。
- 冻结 22 项独立重哈希（`logs/48h/frozen_before_opt4_full22.txt`）：**22/22 SHA256 全等**，含 `model.safetensors 295ECD66…`、`e7_recomputed_stats.json 5CB32741…`、Gate A 11 项、`e14_kernel_census.json EEC5B7ED…`。
- E13/E14/E15/E16、E7、Gate A、formal、opt3/opt4 产物 mtime 均早于 T4 首个 START（04:23:12），无一在 T4 窗口内被写；`T4_EXECUTION_PLAN.md:37`"冻结 22 项不触碰；E7/E13-E16 产物不覆盖"成立。

## 9. run_id / 文件名唯一性与不覆盖旧结果 — **PASS_WITH_CONDITIONS**

- 命名符合：`t4_paired_blocks.py:122` → `opt_t4_{config}_block{i}_{arm}.json`；`run_id = t4_{config}_block{i}_{arm}`（`:94`）60/60 与文件名互证一致，无重复 run_id。
- 无旧文件被覆盖：`git log --diff-filter=A -- 'results/end_to_end/opt_t4_*'` 仅 `ad714b8`（2026-12-01 04:49:08）——**T4 命名空间为新命名空间**，历史中不存在 pre-T4 同名文件；同目录其他结果使用 `gateA_/formal_/opt3_/opt4_/e7_/decode_check_` 前缀，互不相交。
- **条件（必须披露）**：commit `ad714b8` 收录的 blocks 0–2 首轮产物（created 04:24–04:34，`baseline_commit=ca33ec5…`、旧版 `correctness_note` 文本）在 04:49:24 遭遇 3 次拒覆盖 `exit=1`（`phase1_profile_rm.log:74/76/78`）后**被删除并于 04:50:14–04:55:37 重跑覆盖**（现工作树 diff 显示 6 文件 +10/-10）。缓解：首轮副本在 git 历史中完整保留可恢复；重跑后的工作树文件才是进入统计的矩阵数据（smoke/首轮不入统计边界由此成立），但仍属"绕过拒覆盖机制"，须在台账写明删除者、时间与理由（当前仓库无任何记录，grep `block0|重跑|覆盖` 无 incident 条目）。

---

## 汇总

| # | 审计项 | 裁定 |
|---|---|---|
| 1 | 配对设计（同 block 同 seed/同 token 序列，state 不复用） | **PASS**（附 seed 公式字面、prompt 未哈希两小项） |
| 2 | 每臂单进程 | **FAIL**（17 同臂并发 + 5 跨臂并发 + 1 无 START 产物 + 2 START 未闭合；`exists()` TOCTOU 竞态） |
| 3 | 退出码直接捕获不回填 | **FAIL**（追加式=未回填成立，但 block20 two_pass 无任何直捕 exit=0、END 无 PID 不可归属、2 START 无 END） |
| 4 | `TRITON_DEFAULT_FP_FUSION=0` | **PASS（附条件：无日志回显）** |
| 5 | AB/BA 预注册顺序 | **FAIL**（L128 30/30 fused-first，parity/随机化均未实现；CA/EA 前序 ✓ 与事实矛盾） |
| 6 | 预注册 `--plan` orchestrator | **FAIL**（未实现，驱动器未入库不可审计） |
| 7 | 3 文件尾随 `}` 修复裁定 | **PASS_WITH_CONDITIONS**：化妆性修复、内容全项自洽、**不因修复重跑；强制披露 + 承认修复前镜像不可复核**；三 block 是否重跑由 §2 并发缺陷单独决定 |
| 8 | 冻结产物 | **PASS**（22/22 SHA256 重算全等；RM 日志仅追加 260+/0−） |
| 9 | run_id/文件名唯一、不覆盖旧结果 | **PASS_WITH_CONDITIONS**（无 pre-T4 撞名；block0–2 已提交首轮产物被删除重跑，须披露，git 历史可恢复） |

## 复签前置（CA 整改要求）

1. 单进程串行重跑受影响窗口（block 14/16/20–29，至少含 26/27/29），或由 EA+PS 出具**事前书面偏离接受**并把争用偏差写入结果局限；驱动器必须入库（补 `--plan` 或等价脚本），END 行带 PID、START/END 逐条闭合。
2. AB/BA：实现并按预注册顺序重跑，或重新预注册固定臂序 + 披露偏差方向（现序抬高 fused 比值）；更正 `ca_t4_diff.md:19` / `ea_t4_signoff.md:10` 的未证实 ✓。
3. 披露入账：①3 文件 05:43:06 `}` 剥离（含"修复前镜像不可复核"）；②block0–2 首轮删除重跑；③block20 two_pass 未登记产物；④seed 公式字面更正。
4. 上述闭环后再跑 `analyze_t4.py` 出 CI（当前 `t4_paired_analysis.json` 尚不存在，未见任何提前判定）。

**CA_VERDICT: FAIL**（每臂单进程/退出码全覆盖/AB/BA 预注册顺序/预注册 orchestrator 四项未成立；§7 的 3 文件 `}` 修复本身裁定为化妆性、可披露接受，§8 冻结与 §9 命名红线通过；完成"复签前置"4 项后可复审）
