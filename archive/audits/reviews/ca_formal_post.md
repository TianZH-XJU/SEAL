# CA 跑后执行版本复核（C 步收尾）——正式 T3 归因矩阵 12 runs + smoke_r0b

> 审计人：Code Auditor（CA）。日期：2026-11-30（UTC+08:00）。
> 对象：12 份 `formal_L*_r*_meta.json` + `formal_smoke_r0b_meta.json` + RM 日志 + 冻结清单 + EA 修正意见（`reviews/ea_formal_results.md` §7）。
> 方法：**只读**（git diff/status、SHA256 抽检、JSON 读取）。未改源码/数据/其他报告，未运行 GPU；本文件为唯一写入。

---

## 结论速览

**PASS（执行版本一致，可进 DA/Plan 收口）。** 无需任何代码改动或回滚；EA 五项修正全部属"分析口径/写作表述修正"，现有产物与执行版本可原样支撑 `DIAGNOSTIC_COMPLETE_WITH_MECHANISM` 收口。

---

## 1. baseline_commit / HEAD / git status

- **13/13 meta 全部** `baseline_commit = 2e922451c9b2ed81e4a0775c25509d010e2cdd12`（12 formal + smoke_r0b，逐一读取复核）。
- 工作树 HEAD = `2e922451c9b2ed81e4a0775c25509d010e2cdd12`，**与 meta 基线逐位一致**。
- `git status` 仅有两类改动，均为预期：
  - 已跟踪修改仅 2 个文件：`triadic-gdn-inference/results/end_to_end/phase1_profile_rm.log`（追加写，见 §3/§5）与 `checkpoints/seal_48h_checkpoint.json`（SEAL 台账按协议的状态推进：round 7→8、phase/next_task/formal_t3 状态更新、run 注册表追加；授权引文、integrity rules、既有 completed_runs 条目逐字保留——属台账更新而非冻结数据覆盖）。
  - 未跟踪全部为预期新增：`results/end_to_end/formal_*`（meta/trace/txt/sidecar + `formal_cmp_L128/L512/` 独立子目录 + `formal_t3_summary.json`）、`logs/48h/formal_*`、`logs/48h/frozen_before_formal.txt`、`reviews/ea_formal_results.md`、`reviews/ea_formal_smoke.md`（审计报告新增）。
- **源码零改动**：无任何 `.py`（或 `src/`、`scripts/`、`tests/`、`third_party/`）出现在 modified 列表。

## 2. 执行版本一致性（vs CA 已审 diff）

- `git diff HEAD -- '*.py'` **输出为空**（stat 同样为 0 文件）→ `triadic-gdn-inference/scripts/profile_model_decode.py` 与 `triadic-gdn-inference/src/models/triadic_gdn_decode.py` 自 `2e92245` 起**未被再次修改**，与 `reviews/ca_formal_diff.md` 判 **DIFF PASS** 时所审并随后作为 `2e92245` 提交的源码状态逐位一致。
- 即：12 runs + smoke_r0b **跑的正是 CA 已审版本**，跑后无回改、无补丁、无二次触碰。

## 3. 冻结产物完整性

- `git status` 中 results/ 下已跟踪文件仅 `phase1_profile_rm.log` 一个被修改，且为**纯追加**（+28 行 / −0 行）：原头部 Gate A L64 段落（含 `exit=NOT_CAPTURED` 历史注记）逐行保留。
- 对 `logs/48h/frozen_before_formal.txt`（21 条清单）做 SHA256 独立抽检，**6/6 MATCH**：`model.safetensors`（295ECD66…BDC1CB9BDF9D5）、`e7_recomputed_stats.json`、`fused_bv16_w8_profile.json`、`gateA_summary.json`、`phase1_correctness_state_snapshot.json`（Gate A 根快照）、`gateA_manifest.json`。
- E7 原始（`e7_*.log`、`e7_recomputed_stats.json`）、microbench 冻结 JSON（`two_pass_frozen_E3.json`、`fused_bv16_w8_profile.json` 等）、Gate A 产物均无修改记录；`formal_cmp_L128/L512` correctness 快照为**独立新子目录**（hash 与 Gate A 根快照不同且互不相同），根快照 hash 保持冻结值——无覆盖。
- `formal_*` 全部为新增未跟踪文件，符合预期。

## 4. EA 修正意见性质判定（§7 五项）

| 修正项 | 性质 | 是否需代码改动 |
|---|---|---|
| 1. 双层→**三层稀释**（1.809× 在模型内核塌缩至 ~1.0–1.3×；核仅占 stage span ~5–11%，span 差为发射节奏主导） | 机制表述重构，数据全部来自已采集 trace/meta 的重解析 | **否** |
| 3. **绝对量锚点**（命名核 ≈ TPOT 3.9–4.3%、in-window ~5.2–5.7% → Amdahl 1.018–1.026×、无限加速上限 1.041–1.060×） | 由现有 meta/trace 派生的分析口径新证据 | **否** |
| 2. rec stage 上界 `≤1.10×` → **raw 1.06–1.09 / conv 归一化 1.11–1.15（上界 ~1.15×）** | 定量上界修匀（conv 归一化比值对称），纯分析修正 | **否** |
| 5. (two_pass,L128) 均值含污染 r3 → **标注 CUPTI 污染、稳定对口径为准** | 报告写作标注要求 | **否** |
| 4. 占比更新采用**双口径**（span 18.6–20.8% + 核执行 ~8–10%），禁称 span 为"计算占比" | 文案口径规范 | **否** |

EA 自述方法为"只读 + 纯 CPU 复核脚本，未改任何源码/数据/报告"；五项修正均不触及采集逻辑（markers、meta 字段、exit 直捕、smoke 排除 `if d.get("smoke"): continue`、六段求和）的正确性——现有产物已含支撑全部修正所需字段。**需代码改动清单：空。无需回滚。**（备注项 6/7 亦为写作措辞与备忘，同属零代码。）

## 5. 覆盖/伪造/补写迹象扫描

- **无**。RM 日志追加写（+28/−0），12/12 正式 START/END 实时亚秒时间戳 + 独立 pid + `exit=0` 直捕，时序窗口 06:02→06:39 连续合理；smoke_r0 失败以 `ABORT … reason=exit_not_captured_no_artifacts_no_stdout_flush` **如实记录**且无残留 meta（无 exit 回填/伪造），smoke_r0b 以 `smoke:true, steps:2` 标记并按设计从聚合排除；checkpoint 台账 `failed_attempts` 同步披露 smoke_r0 作废与重试，无粉饰。
- 冻结 hash 抽检 6/6 MATCH（含 1.5GB `model.safetensors`），EA 全量复核 21/21 MATCH 相互印证；Gate A 原始行（含 NOT_CAPTURED 注记）保留未清洗。

---

**CA 签署：`PASS`。执行版本与已审 diff 一致（源码自 2e92245 零改动）、冻结产物完好、RM 日志追加合规、EA 修正为纯分析口径可直接采纳。T3 归因可按 EA §7 修正意见进入 DA/Plan 收口，无需任何代码变更。**
