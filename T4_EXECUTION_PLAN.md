# T4 统计增强执行计划（G2，新五角色闭环）

> 授权：项目所有者 2026-12-01 "允许T4统计增强"。按 §51/§52 先例：CA 方案 PASS → 实现 → CA diff → EA 签 → PS 复签 → smoke → 矩阵（RM）→ EA → DA → Plan。
> 模型：现有 E4（无需等待 G1 下载）。日期：2026-12-01。

## 1. 目标

把 E7 的 n=5 相关样本升级为**正式统计判定**：30 个独立 paired blocks + bootstrap 95% CI，回答"fused 相对 two_pass 的模型级 TPOT 收益在统计上是否显著非零、是否跨越 1.2× 门槛"。

## 2. 协议（沿用 T4_PAIRED_TPOT_PROTOCOL_DRAFT + EA 已裁定的结构性上界）

- **测量单位**：一个独立 paired block = fused arm 与 two_pass arm **各自** fresh 进程内 reset+prefill 同一 pinned token 序列后 decode S=16 步，CPU perf_counter + 末尾单 sync（与 E7 同构 = OPT-3 Regime A）；两 arm **交替 AB/BA 随机化**（预注册 RNG seed）。
- **矩阵**：L128/L512 × fused/two_pass；每 config **30 个独立 blocks**；CI 跨 1.2× 且达精度条件最多扩至 50。
- **独立性来源**：每 block 独立进程（fresh CUDA context、独立 JIT warmup 4 步、独立 seed block_i）——**不复用 state 轨迹**（与 E7 的关键区别）。
- **主指标**：per-block paired `log(t_two/t_fused)`（>0 = fused 快）；geometric mean speedup = exp(mean log)；**bootstrap 95% CI**（10,000 resamples，percentile 法）。
- **判定（预注册三分支）**：
  - CI 下界 > 1.2× → `GATE_12X_SUPPORTED`（限实测范围）
  - CI 上界 < 1.2× → `GATE_12X_NOT_SUPPORTED`（确认未达门槛——**预期落点**，与 E13/E14 上界一致）
  - 跨越 1.2× → 扩至 50 对；仍跨 → `INCONCLUSIVE`
  - 另报：CI 是否含 1.0（fused 与 two_pass 无差异的零假设）
- **correctness 护栏**：每 block 末 logits finite + state_count=24；任一失败该 block 作废并记录（不静默丢弃）。
- **成本**：30 blocks × 4 configs = 120 进程 ≈ 每 config ~9s/block（16 步 × ~155ms + load ~40s → 实际每进程 ~50-60s）→ **总 ~2 小时**；RM 阈值单进程 >10min/总窗 >4h。

## 3. 代码改动白名单（2 文件）

| 文件 | 改动 |
|---|---|
| `scripts/t4_paired_blocks.py`（新增） | 复用 `launch_gap_probe.load_model`/桥接；per-block 进程内：seed=20261126+i、prefill、warmup 4、A-regime 16 步计时、finite/state 护栏；输出 `opt_t4_<config>_block<i>.json`（拒覆盖）；orchestrator 模式 `--plan <config.json>` 输出顺序矩阵 |
| `tests/test_profile_tool.py`（追加） | 三分支 classify 端点、paired log 计算、bootstrap 纯函数测试 |

**ERRATUM 2026-12-01（append-only，原行不改）**：第 2 节"独立 seed block_i"与白名单中 `seed=20261126+i` 的公式与实跑不符——**实际 seed = `2026112600 + block`**（含 smoke 与全部 r1 块，`t4_paired_blocks.py` 调用行可证；CA 补救审 P8 要求勘误）。r2 起以 `--seed-base 2026112600` 显式钉死（run_plan 默认值即此），配对语义（两 arm 同 seed）不受影响。

## 4. 五角色闭环

CA 方案（本文）→ 实现+测试 → CA diff → EA 签（预注册三分支 + AB/BA seed + 护栏）→ **PS §54 复签** → smoke（3 pairs 不入统计）→ EA smoke 复审 → 30×4 矩阵（RM 全程）→ EA 结果（CI 判定 + 与 E7/E13/E14 一致性）→ DA → Plan → E17 落账 + PAPER_DRAFT 升级（统计严谨 ✅3→提升）。

## 5. 红线

无 speedup 宣称（只有 CI 判定）；block 独立进程保真不共享 state；AB/BA 预注册不事后挑；护栏失败如实记录；冻结 22 项不触碰；E7/E13-E16 产物不覆盖。
