# -*- coding: utf-8 -*-
"""Update ledger A6 r2 row to the final n=50 values (idempotent)."""
import io

path = "SEAL_48H_LEDGER.md"
s = io.open(path, encoding="utf-8").read()

old_marker = "| r2 数值 |"
final = (
    "| r2 数值 | **r2 n=50（confirmatory FINAL，2026-12-01）：geo 1.0856 / CI [1.0255, 1.1577] / "
    "median 1.0531 → `GATE_12X_NOT_SUPPORTED`（CI 上界 < 1.2）**；CI 不含 1.0（fused 配对优于 "
    "two_pass，幅度 < 1.2× 门槛）；截尾(0.5<sp<2) n=48 geo 1.0488；离群 block10=2.367/block15=2.605 "
    "（逐块披露）；per-arm max/min 2.66×/2.75×；speedup 0.699–2.605；扩样 30→50 依预注册仅一次、"
    "上限 50；plan 100/100 行配平、0 失败、0 claim 冲突；n=30 base 曾见 geo 1.1145 CI [1.0299,1.2301] "
    "（扩样前记录，如实并列） |"
)
lines = s.splitlines()
replaced = False
for i, ln in enumerate(lines):
    if ln.startswith(old_marker):
        # keep the leading table cell label, replace whole row
        lines[i] = final
        replaced = True
        break
if not replaced:
    if "r2 n=50（confirmatory FINAL" in s:
        print("already final")
    else:
        print("WARN: r2 row not found")
else:
    io.open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("r2 row updated to n=50 final")
