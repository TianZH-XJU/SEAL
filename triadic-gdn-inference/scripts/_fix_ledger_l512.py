# -*- coding: utf-8 -*-
"""Fill L512 r2 final values in ledger 13.2 + A3 row (idempotent)."""
import io

path = "SEAL_48H_LEDGER.md"
s = io.open(path, encoding="utf-8").read()

old512 = "| L512 | r2 confirmatory | — | — | — | — | — | **待跑（r1 义务未闭环）** |"
new512 = ("| L512 | **r2 confirmatory** | 30 | **1.0350** | **[0.9618, 1.1271]** | 1.0334 | "
          "n=29, 1.0036 | **GATE_12X_NOT_SUPPORTED**（CI 上界 1.1271 < 1.2，未触发扩样；CI 含 1.0） |")
if old512 in s:
    s = s.replace(old512, new512)
    print("13.2 L512 row updated")
elif "1.0350" in s and "0.9618" in s:
    print("already updated")
else:
    print("WARN: 13.2 L512 row not found")

old_a3 = ("| 扩样 | **L128：触发并完成 30→50（仅一次，上限 50）→ n=50 终局 `GATE_12X_NOT_SUPPORTED`；"
          "L512：r1 CI [0.844,1.276] 跨 1.2 → 同规则独立扩样义务未完成（r2 待跑），T4 暂不得称全量 FINAL**；")
new_a3 = ("| 扩样 | **L128：触发并完成 30→50（仅一次，上限 50）→ n=50 终局 `GATE_12X_NOT_SUPPORTED`；"
          "L512：r2 确认集 n=30 CI [0.9618,1.1271]（上界 <1.2、含 1.0）→ 直接落 `GATE_12X_NOT_SUPPORTED`，"
          "按规则不触发扩样；T4 双配置预注册义务闭环（L512 r1 义务由 r2 确认集解除）**；")
if old_a3 in s:
    s = s.replace(old_a3, new_a3)
    print("A3 row updated")
else:
    print("WARN: A3 row not found (check wording)")

io.open(path, "w", encoding="utf-8").write(s)
