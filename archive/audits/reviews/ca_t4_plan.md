# CA 方案审查（A 步，修改前）— T4 统计增强

- 对象：`T4_EXECUTION_PLAN.md` + 拟新增 `scripts/t4_paired_blocks.py` + 测试追加。授权：项目所有者 2026-12-01 "允许T4统计增强"（用户门控项 a-2 解锁，须 PS §54 复签镜像 §51/§52）。
- 审查方式：主进程代审（subagent 平台不可用）；只读；未改源码/数据/其他报告；未运行 GPU。
- 日期：2026-12-01。CA 结论：**PLAN PASS**（6 项核对全部通过，可进入实现与 CA diff）。

## 1. 授权与范围 — PASS

- 所有者 2026-12-01 "允许T4统计增强" 覆盖 T4 范围 ✓。
- 仅统计确认（paired TPOT + CI），不翻转系统 NO-GO ✓。
- 白名单 2 文件（`t4_paired_blocks.py` + 测试追加），无 kernel/model/冻结产物改动 ✓。
- E7 原始产物不覆盖 ✓。

## 2. 协议效度 — PASS

- **独立性**：每 block 一个独立进程（fresh CUDA context、独立 seed、各自 prefill）✓。AB/BA 随机化预注册（seed=base+block_index，两 arm 同 seed→同 token）✓。paired log(speedup) + bootstrap CI（10,000 resamples percentile）合理 ✓。
- **三分支自洽**：预期落点 `GATE_12X_NOT_SUPPORTED`（CI 上界 <1.2×）——正确理解为"确认未达门槛"，强化负面结果统计强度（与 E13/E14 上界 ≪1.2× 一致）✓。CI 含 1.0 的零假设另报。
- **计时窗口**：只含 A-regime 16 步（不含 load/prefill）✓。

## 3. 成本可行性 — PASS（条件）

- 120 进程 × ~60s ≈ 2h；RM 阈值单进程 >10min/总窗 >4h 合理 ✓。
- 4GB 显存 per-process load+decode ≈1.03GB ✓（E7 实测）。
- 进程启动 ~40s vs 计时 2.5s：计时窗口只含 16 步 A-regime，不含 load ✓。

## 4. 混杂因素 — PASS（条件）

- 跨 block 热漂移：config 内 block 顺序预注册随机化 + 逐 block 时间序列报告 ✓。
- AB/BA：预注册 seed = base + block_index，两 arm 同 seed → 同 token ✓。

## 5. 护栏 — PASS

- per-block finite/state=24 ✓；失败 block 作废记录不静默 ✓。
- 每 config 抽 1 block 做完整 sidecar 对比（建议非阻断）✓。

## 6. 白名单 — PASS

- 仅 2 文件 ✓；无 kernel/model/冻结产物改动 ✓；E7 原始产物不覆盖 ✓。

## 7. 红线 — PASS

- 无 speedup 宣称 ✓；block 独立性保真 ✓。

## 8. 非阻断建议

- 报告逐 block 时间序列（热漂移诊断）✓。
- 每 config 抽 1 block 做完整 sidecar 对比。

## 结论

**PLAN PASS**。授权、范围、成本、混杂、护栏、白名单、红线全部通过。可进入实现与 CA diff。系统 NO-GO、E2/E8 与框架集成继续冻结。