# -*- coding: utf-8 -*-
"""Update L512 r2 row to n=50 final (idempotent)."""
import io

p = "SEAL_48H_LEDGER.md"
s = io.open(p, encoding="utf-8").read()
old = ("| L512 | **r2 confirmatory（n=30 暂定）** | 30 | **1.0350** | **[0.9618, 1.1271]** | 1.0334 | "
       "n=29, 1.0036 | **GATE_12X_NOT_SUPPORTED（n=30 暂定）**；按 A3 L53 预注册（其 r1 CI 跨 1.2× → 扩至 50），"
       "**blocks 30–49 扩样已排队（G3 全量后执行）**，终局以 n=50 为准（CI 含 1.0） |")
new = ("| L512 | **r2 confirmatory FINAL** | 50 | **1.0249** | **[0.9779, 1.0823]** | 1.0303 | "
       "n=49, 1.0062 | **GATE_12X_NOT_SUPPORTED**（CI 上界 1.0823 < 1.2；CI 含 1.0）；"
       "扩样 blocks 30–49 依 A3 执行（100 行 = 60 skip + 40 ran，0 失败、配平 200/200 全日志）；"
       "**离散度披露：per-arm 3.84×/4.10×（>3× 预注册披露线，仅披露不重跑）**；n=30 暂定值 1.0350 [0.9618,1.1271] 如实并列 |")
if old in s:
    s = s.replace(old, new)
    print("13.2 L512 -> n=50 final")
elif "1.0249" in s:
    print("already final")
else:
    print("WARN pattern not found")

old2 = ("L512：r2 确认集 n=30 CI [0.9618,1.1271]（暂定 `GATE_12X_NOT_SUPPORTED`）；"
        "**按 A3 L53 预注册（r1 CI 跨 1.2×）仍须扩至 50 —— blocks 30–49 已排队（G3 后执行），终局以 n=50 判定**；"
        "T4 在 L512 n=50 完成并复签前不得称全量 FINAL**；")
new2 = ("L512：r2 确认集扩样至 50（A3 L53 义务履行）→ n=50 geo 1.0249 CI [0.9779,1.0823] "
        "`GATE_12X_NOT_SUPPORTED`（CI 含 1.0）；**T4 双配置 n=50 终局齐备，等待五角色终审复签**；")
if old2 in s:
    s = s.replace(old2, new2)
    print("A3 row -> L512 done")
else:
    print("WARN A3 pattern not found")

io.open(p, "w", encoding="utf-8").write(s)
