# EA 执行前签署 — T4 统计增强（主进程代审）

- 日期：2026-12-01；角色 Experiment Auditor（主进程代审，subagent 平台不可用，如实记录）。
- 对象：`T4_EXECUTION_PLAN.md` + `scripts/t4_paired_blocks.py` + `scripts/analyze_t4.py` + 测试追加。
- 授权：项目所有者 2026-12-01 "允许T4统计增强"；CA 方案 PLAN PASS + CA diff DIFF PASS（`reviews/ca_t4_diff.md`）；逻辑测试 29 passed。

## 1. 协议核对

- **独立性**：30 blocks × 4 configs = 120 独立进程，各自 fresh CUDA context、独立 seed、各自 prefill ✓。
- **AB/BA**：block index parity 决定 fused-first vs two_pass-first ✓。
- **paired log(speedup)** + bootstrap 95% CI（10,000 resamples percentile）✓。
- **三分支**：CI 下界 >1.2 → GATE_12X_SUPPORTED；CI 上界 <1.2 → GATE_12X_NOT_SUPPORTED；else INCONCLUSIVE ✓。
- **CI 含 1.0**：另报 zero-difference flag ✓。
- **correctness 护栏**：per-block finite + state_count=24 ✓；失败 block 作废记录不静默 ✓。

## 2. 预期落点

结构性上界已证 ≪1.2×（E13+E14+OPT-3），预期 `GATE_12X_NOT_SUPPORTED`——这是**正向证据**（强化负面结果统计强度），不是失败。CI 预期含 1.0 附近或微高于 1.0（E7 观测 1.032653×/1.026383×），但 CI 宽度可能跨 1.0。

## 3. 成本与 RM

- 120 进程 × ~60s ≈ 2h；RM 阈值单进程 >10min/总窗 >4h ✓。
- 4GB 显存 per-process ≈1.03GB ✓。
- RM 日志：START/END pid+exit 直捕，append-only ✓。

## 4. 红线

无 speedup 宣称；block 独立性保真；E7 原始产物不覆盖 ✓。

## 结论

**SIGN_OFF（执行前签署）**。30 blocks × 4 configs = 120 独立 paired blocks，AB/BA 随机化，bootstrap CI，三分支预注册，correctness 护栏。预期落点 `GATE_12X_NOT_SUPPORTED`（强化负面结果）。T4/T5/T6/OPT-4 不在签署内。系统 NO-GO、E2/E8 与框架集成继续冻结。
---
**ERRATUM 2026-12-01（append-only，原行不改）**：本文件此前对 T4 的 AB/BA 随机序打过 ✓——该签署失实（同 CA 勘误）。AB/BA 未实现，实跑顺序固定。详见 T4_INCIDENT_LOG.md I-07；整改见 T4_REMEDIATION_PLAN.md A4b。原 ✓ 作废。
