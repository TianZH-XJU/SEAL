# -*- coding: utf-8 -*-
"""Align L512 A3 wording with strict pre-registration reading (expansion queued)."""
import io

p = "SEAL_48H_LEDGER.md"
s = io.open(p, encoding="utf-8").read()
old = ("| L512 | **r2 confirmatory** | 30 | **1.0350** | **[0.9618, 1.1271]** | 1.0334 | "
       "n=29, 1.0036 | **GATE_12X_NOT_SUPPORTED**（CI 上界 1.1271 < 1.2，未触发扩样；CI 含 1.0） |")
new = ("| L512 | **r2 confirmatory（n=30 暂定）** | 30 | **1.0350** | **[0.9618, 1.1271]** | 1.0334 | "
       "n=29, 1.0036 | **GATE_12X_NOT_SUPPORTED（n=30 暂定）**；按 A3 L53 预注册（其 r1 CI 跨 1.2× → 扩至 50），"
       "**blocks 30–49 扩样已排队（G3 全量后执行）**，终局以 n=50 为准（CI 含 1.0） |")
if old in s:
    s = s.replace(old, new)
    print("13.2 L512 row -> queued expansion")
elif "扩样已排队" in s:
    print("already queued")
else:
    print("WARN L512 row pattern not found")

old2 = ("L512：r2 确认集 n=30 CI [0.9618,1.1271]（上界 <1.2、含 1.0）→ 直接落 `GATE_12X_NOT_SUPPORTED`，"
        "按规则不触发扩样；T4 双配置预注册义务闭环（L512 r1 义务由 r2 确认集解除）**；")
new2 = ("L512：r2 确认集 n=30 CI [0.9618,1.1271]（暂定 `GATE_12X_NOT_SUPPORTED`）；"
        "**按 A3 L53 预注册（r1 CI 跨 1.2×）仍须扩至 50 —— blocks 30–49 已排队（G3 后执行），终局以 n=50 判定**；"
        "T4 在 L512 n=50 完成并复签前不得称全量 FINAL**；")
if old2 in s:
    s = s.replace(old2, new2)
    print("A3 row -> queued expansion")
else:
    print("WARN A3 row pattern not found")

io.open(p, "w", encoding="utf-8").write(s)
