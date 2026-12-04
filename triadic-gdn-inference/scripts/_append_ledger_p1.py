# -*- coding: utf-8 -*-
"""Ledger 13.4 amend: P1 compile result (idempotent)."""
import io

p = "SEAL_48H_LEDGER.md"
s = io.open(p, encoding="utf-8").read()
old = "| G5 P3 tf32 |"
add = ("| G5 P1 compile | **`GUARDRAIL_FAIL`**：10 对中 4 对（pair1/2/4/6）rel_logits **1.10–2.13% > 1% 严档** → "
       "按预注册**不计算 CI、不作任何收益宣称**；通过的 6 对原始比值 0.225–0.449（geo 0.277）仅作 raw 观测留档，"
       "**引用必须带护栏失效披露**（EA `EA_g5_p1_review.md` §5 措辞）；EA 审 PASS（20/20 exit=0、10/10 配对 shuffle 全等、"
       "分析产物无 point_gain/ci95_gain 键） |\n| G5 P4 | 依预注册仅在 P1 CONFIRMED 时触发——P1 未 CONFIRMED → **不执行**（协议内） |\n| G5 P3 tf32 |")
if "G5 P1 compile |" in s:
    print("already present")
elif old in s:
    s = s.replace(old, add, 1)
    io.open(p, "w", encoding="utf-8").write(s)
    print("P1 row appended")
else:
    print("WARN pattern not found")
