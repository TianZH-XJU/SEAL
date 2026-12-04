# -*- coding: utf-8 -*-
"""Append the A6 boundary-bound ledger entry (E17 skeleton) — idempotent guard."""
import io
import sys

ENTRY = """

## 13. T4 补救与 r2 预注册条目（E17 骨架，2026-12-01，r2 启动前预写）

> A6（DA 收口项 iv）：本条目在 r2 任何进程启动前预写（A7 commit 时间戳即不可变先证）。数值字段由 A2/A3 回填，**边界字段不可改**。

| 项 | 记录 |
|---|---|
| 背景 | 五角色并行审核对 T4 r1 全 FAIL（CA/RM/EA/DA 各报告 audit/T4_L128_*.md）；根因 = 并发双胞胎 TOCTOU + AB/BA 未实现 + n=30 提前终局；事件披露 = `T4_INCIDENT_LOG.md` I-01…I-09 |
| 数据集声明 | **r1 = exploratory（只读归档，不删不改）；r2 = 唯一 confirmatory 分析集（预注册 `T4_REMEDIATION_PLAN.md` A2/A3/A7）；r1+r2 无条件并报，禁止池化、禁止按结果选集、禁止因 CI 不好看重跑（一次性 QC → 另预注册 r3）**；披露：声明时 r1 数值（geo 1.14 / CI [0.96,1.37]）已知 |
| r2 数值 | _（A2 回填：n、geo mean、CI、中位数、截尾敏感性、per-arm 离散、判定分支）_ |
| 扩样 | _（A3 回填：是否触发、n、终局判定）_；上限 50；必报功效四数 n≈58/117/377 + GATE_12X_SUPPORTED 点估下不可达 |
| 永久边界（不可改） | **1.809×（operator）与 1.03×（model）并列报告；r2 的 1.14/1.137 等任何 T4 数值不得替代 1.03× 锚点、不得作 speedup 宣称（只有 CI 判定）**；系统 gate **FAIL/NO-GO** 保持；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO` 不变；E2/E8 冻结；**质量非劣性未证**（G3 完成前）；全文精读 = 10 |
| G3 口径联动 | G3 完成后 LAMBADA/RULER 状态改"受控检查"，仅"受控检查通过/未见可测退化"措辞，禁"质量成功/等价/贡献成立"；CI 含 0 不推出等价 |
| 审计链 | r2 完成后 CA/RM/EA/DA/Plan **复签**（T4_REMEDIATION_PLAN §3.6 门）——复签前 T4 不得结账 |
"""

path = "SEAL_48H_LEDGER.md"
s = io.open(path, encoding="utf-8").read()
if "T4 补救与 r2 预注册条目" in s:
    print("already present, no-op")
else:
    with io.open(path, "a", encoding="utf-8") as f:
        f.write(ENTRY)
    print("appended")
tail = io.open(path, encoding="utf-8").read()[-300:]
sys.stdout.buffer.write(tail.encode("utf-8"))
