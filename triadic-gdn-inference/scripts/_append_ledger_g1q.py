# -*- coding: utf-8 -*-
"""Ledger 13.5: G1-Q NLL-gate ABORT_FLOOR closure (idempotent)."""
import io

p = "SEAL_48H_LEDGER.md"
s = io.open(p, encoding="utf-8").read()
marker = "### 13.5 G1-Q 质量子研究（NLL 门裁决，2026-12-01 追加）"
if marker in s:
    print("already present")
else:
    s = s.rstrip() + """

### 13.5 G1-Q 质量子研究（NLL 门裁决，2026-12-01 追加）

| 项 | 记录 |
|---|---|
| 预注册 | `G1Q_QUALITY_PLAN.md` v1.1（CA 方案 PASS 后、任何运行前 commit `f0aae48`/`cc68580`）：NLL>9.5 floor-abort 门、LAMBADA n=300 分层（seed 20261201）、smoke、sha 单次生成、参考侧变更披露 |
| 执行 | `--nll-gate` 完成（GATE_EXIT=0）：官方 fused_recurrent 侧 wikitext2 验证集 1024×8 段，**mean NLL = 9.571 > 9.5**（分段 8.69–9.97；随机基准 ln32000=10.37）→ **`ABORT_FLOOR`** |
| 裁决 | **按预注册规则：G1-Q 矩阵不执行**（模型质量不可评，floor）；`opt_g1q_nll_gate.json` 落盘为证；`opt_g1q_samples.json`（300/300）保留备用 |
| 意义 | **两个模型（E4 NLL≈10.79、GDN 340M NLL≈9.57）均为近随机质量** → LAMBADA/RULER 类绝对质量在本项目 checkpoint 上本质上不可评；"质量非劣性未证"边界**保持且机制性解释**（不是没跑，是跑了也无从评——G3 跑了地板、G1-Q 按门刹车） |
| 口径 | 禁"质量成功/等价/无退化"；G3 结论不变；省 2.2h GPU 由预注册门自动节省 |
"""
    io.open(p, "w", encoding="utf-8").write(s)
    print("ledger 13.5 appended")
