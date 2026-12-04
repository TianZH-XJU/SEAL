# G1 事件披露日志（G1_INCIDENT_LOG，2026-12-01）

> 目的：G1（GDN 340M 泛化）验收过程全部事件的如实披露。所有涉及产物只读保留/归档，无删除。CA `audit/CA_g1_acceptance_review.md` 判定本文件为阻断级补办项（stale/fix/rerun 序列无处披露）。

## G1-01 FLA chunk prefill SMEM 超限（运行时发现）

- **事实**：GPU 首次验收（07:23Z，fused）在 prefill 阶段 `triton OutOfResources: shared memory Required 132612 > Hardware 101376`（RTX 3050 Ti）。定位：FLA `chunk_triadic_gdn` 前向 kernel（`fla/decorators.py` 调用栈），D=256 时 tile 需求超卡上限。
- **证据**：`phase1_profile_g1.log` ERRTAIL（07:24:32 END exit=1）；`third_party/flash-linear-attention/fla/ops/triadic_gdn/chunk_fwd.py` 无 BLOCK 旋钮暴露，third_party 禁改。
- **裁定**：硬件可行性约束，非数据污染。**我方 `triadic_decode_fused`/`triadic_decode_two_pass` 在 D=256 实测 SMEM 可用**（`_diag_decode_d256.py`：双 kernel OK、finite、S=(1,4,1,256,256)）。
- **处置**：prefill 增加 **stepwise 回退**（用我方 decode kernel 逐 token 覆盖全 512 序列，同一递归代数），`prefill_impl` 随 payload 披露（见 G1-03 修正）。

## G1-02 stepwise bf16 漂移致判据 (a) FAIL（首版产物归档）

- **事实**：stepwise 首版在 kernel 边界量化 bf16（E4 生产口径），512 步累积漂移使 prefill_max rel L2 = **0.0240 > 1e-2** → fused overall FAIL（07:37Z）。同轮 decode 腿 0.00199 PASS、greedy 200/200 PASS、state PASS——失败面精确限于 prefill 腿。
- **产物归档**：`results/end_to_end/archive_prefix_g1/opt_g1_acceptance_fused.bf16stepwise_STALE.json`（FAIL 原件字节保留）+ 过期 summary `…T073749Z` 同目录。
- **修复**：stepwise prefill 改 **fp32 kernel 输入**（`_attn_decode(kernel_dtype=torch.float32)`；decode 腿保持 bf16 生产口径不变）→ prefill_max 降至 **3.14e-5**（776× 改善），确证根因 = bf16 每步量化而非代数差异。
- **重跑**：07:51Z fused exit=0 → `verdicts {fused: PASS, two_pass: PASS}`、`G1_EXIT=0`（summary `…T075130Z`）。

## G1-03 过程回归（自查抓出，均在提交前修复）

- stepwise 首版编辑丢失 `self._cache = cache` 与 `transformer.ln_f` 归一化 → CPU cross-check 测试 `rel=0.986` 爆出（`test_fla_reference_cpu_cross_check`），补齐后 20/20 adapter tests 通过。
- CA 复审指出 `ef1dd73` 提交信息声称 "prefill_impl disclosed in payload" 但 payload 未接线——**本文件即更正**：根因披露以本日志 + log ERRTAIL 为准；payload 接线随本修复一并提交（见 `acceptance_check` config.prefill_impl）。

## G1-04 验收终值（正式证据）

| 判据 | fused | two_pass | 阈值 |
|---|---|---|---|
| (a) prefill_max | 3.14e-5 | 3.09e-5 | ≤1e-2 |
| (a) decode_steps_max (200) | 1.67e-3 | 2.01e-3 | ≤1e-2 |
| (b) greedy | 1.0 (200/200) | 1.0 (200/200) | ≥0.95 |
| (c) state | PASS (1,4,256,256) fp32 | PASS | == 官方 |

官方侧 = `fused_recurrent` attn_mode，单进程导出 bundle（104,892,645 B，六项 meta provenance 校验），验收子进程仅加载我方模型（4GB 卡 OOM 规避）。

## G1-05 遗留义务（G1 关闭前）

1. ~~跨模型复现判定未评估~~ → **已完成，见 G1-06/G1-07**。
2. 非阻断披露项（CA 已列）：payload prefill_impl（本文件一并修复）、CE 8.71 无独立产物（诊断脚本在案）。

## G1-06 复现探针 v1 G_ub 双计数（CA 发现，已修）

- **事实**：v1 `opt_g1_replication.json` 的 G_ub=82.19ms 把 `aten::*` 包装器与其子 kernel 的设备时间**重复计入**（CA 逐位证明：`aten::mul self_dev == 两个子 kernel 之和`、`aten::mm 0.357 ≈ gemv 0.348`），G_ub 虚高约 1.8×。
- **处置**：v1 原件只读保留（判定 CA 已验证在任何口径下不变）；探针改为 **E14 kernel-category-only**（本 torch 版本无 `.cat` 属性 → 按名称前缀过滤 `aten::/cuda*/c10::/Memcpy` 等，`_diag_prof_attrs.py` 实测依据）；G_ub≤0 时**拒绝出判定**。
- **v2 中间缺陷**：首版前缀过滤过严导致 G_ub=0 却错标 `PARTIAL_REPLICATION` —— 三份 v2 产物归档为 `archive_prefix_g1/opt_g1_replication_v2_*.kernel0_DEFECT.json`，修复后重跑。

## G1-07 复现判定终值（v2 kernel-only 口径 + 三方标签）

| 侧 | A/step | G_ub/step | D | top2 份额 | 判定 |
|---|---|---|---|---|---|
| ours fused | 126.64ms | 46.05ms | 2.75 | 65.8% | **CROSS_MODEL_REPLICATED** |
| ours two_pass | 162.83ms | 55.64ms | 2.93 | 70.9% | **CROSS_MODEL_REPLICATED** |
| official FLA | 156.23ms | 19.81ms | 7.89 | 76.4% | **CROSS_MODEL_REPLICATED** |

- top kernel 全为 **GEMV 家族**（gemv1 52% + gemv2 13.8% + gemv2T 6.5% ≈72%）——与 E4 权重流主导结构同构。
- **三方 A/step 对齐（PHASE_G_PLAN (f) 预注册 ±10%）**：fused vs official 18.9% → `DIVERGENT`；two_pass vs official 4.2% → `CONSISTENT`；整体标签 **`DIVERGENT`**（`opt_g1_replication_three_way.json`）。方向：我方 kernel 在本卡更快——**这是 A/step 三方报告，非 speedup 宣称**，1.809×/1.03× 边界不动。
- **n=1 披露**：A/step 每侧单块；跨批运行间摆动实测 ±5–15%（fused 119.1→126.6、official 164.5→156.2），对齐标签精度受此限制，须并报。
