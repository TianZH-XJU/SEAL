# -*- coding: utf-8 -*-
"""Rewrite the ledger r2 row wholesale with RM/DA-compliant wording (idempotent)."""
import io

path = "SEAL_48H_LEDGER.md"
lines = io.open(path, encoding="utf-8").read().splitlines()
row = ("| r2 数值 | **r2 n=50（confirmatory FINAL，2026-12-01）：geo 1.0856 / CI [1.0255, 1.1577] / "
       "median 1.0531 → `GATE_12X_NOT_SUPPORTED`（CI 上界 < 1.2）**；CI 不含 1.0 为**次级/非 gate/"
       "非多重校正旁证**（fused 配对差异，幅度 < 1.2×；不得写作 'significantly faster'）；"
       "截尾(0.5<sp<2) n=48 geo 1.0488（仅披露）；离群 block10=2.367/block15=2.605（逐块披露）；"
       "per-arm max/min 2.66×/2.75×；speedup 0.699–2.605；扩样 30→50 依预注册仅一次、上限 50；"
       "**plan 100 行 = 60 skip_exists（blocks 0–29 原样复用）+ 40 ran（blocks 30–49），40/40 exit=0 "
       "attempts=[0]、配平 100/100**；**窗口敏感性披露：base 窗口 geo 1.1145 [1.0299,1.2301] vs 扩样窗口 "
       "geo 1.0437 [0.9720,1.1163]（p≈0.26，晚窗绝对墙钟低 27–30%）；gate 判定对窗口稳健"
       "（晚窗上界 1.1163<1.2），须并报**；n=30 base 曾见 geo 1.1145 CI [1.0299,1.2301]（如实并列） |")
changed = False
for i, ln in enumerate(lines):
    if ln.startswith("| r2 数值 |"):
        lines[i] = row
        changed = True
        break
if changed:
    io.open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("r2 row rewritten")
else:
    print("WARN r2 row not found")
