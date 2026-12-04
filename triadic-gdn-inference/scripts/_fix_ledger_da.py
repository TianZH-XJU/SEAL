# -*- coding: utf-8 -*-
"""DA final FAIL fixes: fill A3 expansion row, add r1/r2 co-report table (idempotent)."""
import io

path = "SEAL_48H_LEDGER.md"
s = io.open(path, encoding="utf-8").read()

# 1) A3 expansion row
old = "| 扩样 | _（A3 回填：是否触发、n、终局判定）_；上限 50；必报功效四数 n≈58/117/377 + GATE_12X_SUPPORTED 点估下不可达 |"
new = ("| 扩样 | **L128：触发并完成 30→50（仅一次，上限 50）→ n=50 终局 `GATE_12X_NOT_SUPPORTED`；"
       "L512：r1 CI [0.844,1.276] 跨 1.2 → 同规则独立扩样义务未完成（r2 待跑），T4 暂不得称全量 FINAL**；"
       "功效四数（RM）：n≈58 排除 1.0 / n≈117 达 80% 功效 / n≈377 达 NOT_SUPPORTED / "
       "GATE_12X_SUPPORTED 在点估 1.086 下 n≤50 不可达 |")
assert old in s, "A3 row not found"
s = s.replace(old, new)

# 2) r1/r2 co-report table, appended after §13.1 if absent
marker = "### 13.2 T4 r1/r2 并报表（DA 收口项，2026-12-01 追加）"
if marker not in s:
    table = """

### 13.2 T4 r1/r2 并报表（DA 收口项，2026-12-01 追加）

| config | set | n | geo | CI95 | median | 截尾(0.5<sp<2) | 判定 |
|---|---|---|---|---|---|---|---|
| L128 | r1 exploratory（污染窗 20–29、AB/BA 未实现） | 30 | 1.1399 | [0.960, 1.371] | 1.043 | n=26, 1.055 | INCONCLUSIVE（跨 1.0/1.2） |
| L128 | **r2 confirmatory** | 50 | **1.0856** | **[1.0255, 1.1577]** | 1.0531 | n=48, 1.0488 | **GATE_12X_NOT_SUPPORTED** |
| L512 | r1 exploratory（全 two_pass-first 序偏差） | 30 | 1.0333 | [0.844, 1.276] | 1.0188 | n=23, 0.989 | INCONCLUSIVE（跨 1.0/1.2）→ 扩样义务未完成 |
| L512 | r2 confirmatory | — | — | — | — | — | **待跑（r1 义务未闭环）** |

口径：r1 与 r2 无条件并报，禁止池化/选集；1.2× gate 判定只看 confirmatory 集；CI 不含 1.0 为次级/非 gate/非多重校正的旁证，最终措辞须以 1.2× 判定为主，禁"significantly faster"/"1.0856× speedup"式宣称。
"""
    s = s.rstrip() + table + "\n"

io.open(path, "w", encoding="utf-8").write(s)
print("ledger updated: A3 row filled + 13.2 co-report table")
