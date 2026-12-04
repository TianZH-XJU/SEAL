# -*- coding: utf-8 -*-
"""Fill ledger A6 placeholders with r2 numbers (idempotent; expansion values only when present)."""
import io
import json

path = "SEAL_48H_LEDGER.md"
s = io.open(path, encoding="utf-8").read()

base = ("r2 n=30（confirmatory base，2026-12-01）：**geo 1.1145 / CI [1.0299, 1.2301] / median 1.053**；"
        "CI 不含 1.0（fused 配对优于 two_pass）但跨 1.2× → 依预注册扩样至 50；"
        "截尾(0.5<sp<2) n=28 geo 1.0525；per-arm max/min 2.66×/2.34×；speedup 0.889–2.605；"
        "plan 60/60 配平、0 失败、0 claim 冲突、时钟漂移 0.0%（210→210 MHz）")

if "_（A2 回填：" in s:
    s = s.replace("| r2 数值 | _（A2 回填：n、geo mean、CI、中位数、截尾敏感性、per-arm 离散、判定分支）_ |",
                  f"| r2 数值 | {base} |")
    io.open(path, "w", encoding="utf-8").write(s)
    print("A2 placeholder filled")
elif "r2 n=30（confirmatory base" in s:
    print("already filled")
else:
    print("WARN: A2 placeholder not found; check ledger section 13")
