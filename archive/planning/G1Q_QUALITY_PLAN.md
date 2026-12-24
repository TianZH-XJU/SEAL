# G1-Q 质量子研究预注册计划（G1Q_QUALITY_PLAN，v1.1 — 修 CA 方案审 4 阻断项）

> 授权：项目所有者 2026-12-01 全授权（质量评测解冻 + 泛化 + 严禁等审批）。DA `DA_g3_results_review.md` 建议：在 **GDN 340M（真实训练模型）** 上另立预注册质量研究，设 NLL 门与 floor-abort 规则；**不追溯验证 G3/E4**。
> 日期：2026-12-01。状态：v1.1 预注册于任何 G1-Q GPU 运行之前（commit 先行；v1 从未执行）。
> **v1.1 修订（CA `CA_g1q_plan_review.md` 4 阻断项）**：①成本重算并砍 RULER（stepwise 1024 ≈2.2min/样本 → 3.2h/跑，爆自设 2h 上限）；②LAMBADA floor 条款；③单次生成 + sha 跨模式复用声明；④smoke 步 + 参考侧变更披露。

## 1. 动机与边界

E4 的 G3 受控检查落在模型地板（NLL≈10.79），parity 不具信息量。GDN 340M 是 20B token 训练的真实模型（泛化对象，适配器已过 CA 验收），其质量对照才有统计意义。**本研究只对 G1-Q 生效；G3/E4 结论（地板披露）不变。**

## 2. 协议（预注册）

- **模型**：`m-a-p/340M-20B-GatedDeltaNet-pure-baseline`，三模式 = ours fused / ours two_pass / official FLA fused_recurrent（**参考侧 = 官方路径**，因 FLA chunk prefill 在本卡 D=256 SMEM 超限不可用于我方；官方 fused_recurrent 可批量 prefill）。
- **参考侧变更披露（CA 条件①）**：本研究参考侧与 G3 不同——G3 参考 = naive recurrence（共享 chunkwise prefill），G1-Q 参考 = 官方 fused_recurrent 整路径。这是**路径级对照**（stepwise 我方 kernel vs 官方实现），非 G3 式同 prefill 分支；结论不得与 G3 的 reference 数字直接互换。
- **我方侧 prefill**：stepwise（我方 decode kernel，fp32 输入，同验收口径）。
- **单次生成 + sha 复用（CA 条件③）**：每个样本的 token 序列**只生成一次**（seed 固定，`sample_indices(5153, 300, seed=20261201)` 分层子样本），产物记 `input_ids_sha256`；三模式**逐字节复用同一批序列**，`summarize_runs` 以 sha 相等断言跨模式配对（G3 同机制），官方侧同样记 sha。
- **NLL 门（floor-abort 预注册）**：先测官方参考侧 WikiText-2 验证集 NLL（1024 token × 8 段）。若 **NLL > 9.5** → **abort**：判模型质量不可评，G1-Q 不跑矩阵，如实记 floor（`opt_g1q_nll_gate.json` 落盘）。
- **LAMBADA（本研究唯一任务，CA 条件② 范围修订）**：NLL 门通过 → **seed 分层子样本 n=300**；三模式同样本；指标沿用 G3 修后实现（context-only 预填 + 完整末词贪心生成 EM + first-token 诊断）。**floor 条款**：若参考模式 acc < 1%（近 0）→ 判 **LAMBADA 亦地板**，四分支照算但结论强制为"floor，parity 不具信息量"，禁任何受控通过措辞。
- **RULER：从 G1-Q 移除（CA 条件① 成本阻断）**：stepwise 1024 ≈2.2min/样本 → 3.2h/跑，爆 2h 单跑上限；G1-Q 范围 = **仅 LAMBADA**，如实记为范围缩减（RULER 在 GDN 上的评测留作后续，须另预注册）。
- **判定（预注册四分支，复用 G3）**：配对 bootstrap（≥10000，seed 20261130，percentile）CI + margin 5pp → `QUALITY_*` 四支；**仍禁"质量成功/贡献"宣称**，仅"受控检查"。
- **成本上限（CA 重算后仍成立）**：ctx 均值实测 ~87 token；fused ≈ 300×87×0.126s ≈ **55 min**、two_pass ×0.163s ≈ **71 min**、official 批量 prefill 快 → **总 ≈ 2.2h < 6h 上限**；单 run 均 <2h。**单 run >2h 或总窗 >6h → abort 记录**。
- **smoke 步（CA 条件④）**：全量前 **5 篇 × fused 单模式** smoke（+官方侧 5 篇），验 shim/sha/四分支管线，exit 直捕；smoke 产物 `_smoke` 命名空间。
- **运行封装**：`PHASE_G_PLAN.md` 统一规范（直捕 exit、START/END pid、拒覆盖 `opt_g1q_*.json`、abort_reason）。

## 3. 代码白名单

| 文件 | 改动 |
|---|---|
| `scripts/quality_eval_g1q.py`（新增） | G1-Q 矩阵（**仅 LAMBADA**）：GDN session shim——我方侧 `__call__(x)` → `GDN340MSession.prefill` 取末位 logits、`decode_step(t)` → `decode_one`；官方侧 `__call__` → `FLAReferenceSession.prefill` 末位、`decode_step` → `decode_one`——从而 `_eval_lambada_one`/`summarize_runs` 原样复用；输出 `opt_g1q_*` 拒覆盖；NLL 门子命令独立落 `opt_g1q_nll_gate.json` |
| `tests/test_profile_tool.py`（追加） | shim 映射 + 子样本确定性（n=300/seed）测试 |

## 4. 五角色闭环

CA 方案（本文件）→ 实现 → CA diff → EA 签 → 运行（RM 监控）→ EA 结果 → DA → Plan → 落账。**NLL 门结果先行单独落盘（`opt_g1q_nll_gate.json`），abort 与否都记。**

## 5. 红线

禁质量成功/等价宣称；四分支仅"受控检查"措辞；G3 地板披露与"非劣性未证"边界保持不变直至 G1-Q 有自己的五角色结论；不覆盖任何既有产物；tokenizer 用已 pin 的 `d02ad6cb…`；退出码直捕。
