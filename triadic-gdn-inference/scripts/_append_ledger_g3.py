# -*- coding: utf-8 -*-
"""Append G3 full results to ledger (idempotent)."""
import io

p = "SEAL_48H_LEDGER.md"
s = io.open(p, encoding="utf-8").read()
marker = "### 13.3 G3 质量评测全量（2026-12-01 追加）"
if marker in s:
    print("already present")
else:
    s = s.rstrip() + """

### 13.3 G3 质量评测全量（2026-12-01 追加）

| 项 | 记录 |
|---|---|
| 执行 | 12 run + 8 summary 全 exit=0（FULL_EXIT=0）；`phase1_profile_g3.log` 直捕；内存峰值 1.03–1.09GB < 3.5GB 中止线 |
| LAMBADA | n=5153 全量；acc fused 0.0448 / two_pass 0.0448 / reference 0.0450；配对 bootstrap CI [-0.06, 0.0]pp → `QUALITY_PARITY_WITHIN_CI`（四分支规则，margin 5pp） |
| RULER | 自然文本 NIAH（1K/2K/4K × 3 任务 × 50 样本/模式）；全模式 0/50 → **地板效应**，CI [0,0] 退化 → 如实披露"parity 不具信息量" |
| 口径 | 仅"受控检查/未见可测差异"；**质量非劣性未证**（模型 NLL≈10.79/CE≈8.71 近随机）；禁"质量成功/等价/无退化"宣称 |
| 输入保真 | 8/8 summary `prefill_mode_invariant=true`（跨模式 input_ids_sha256 全等） |
"""
    io.open(p, "w", encoding="utf-8").write(s)
    print("ledger 13.3 appended")
