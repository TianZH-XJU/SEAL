# -*- coding: utf-8 -*-
"""Ledger: update replication row to v2 kernel-only numbers + three-way (idempotent)."""
import io

p = "SEAL_48H_LEDGER.md"
s = io.open(p, encoding="utf-8").read()
lines = s.splitlines()
for i, ln in enumerate(lines):
    if ln.startswith("| **G1 跨模型复现** |"):
        lines[i] = ("| **G1 跨模型复现** | **`CROSS_MODEL_REPLICATED`（三侧全部复现）**"
                    "（v2 kernel-only 口径，`opt_g1_replication_v2_*.json` + 三方 `opt_g1_replication_three_way.json`，"
                    "REPL_EXIT=0）：ours fused A/step **126.64ms**/G_ub **46.05ms**/D=**2.75**/top2 **65.8%**；"
                    "ours two_pass 162.83/55.64/D=2.93/70.9%；official FLA 156.23/19.81/D=7.89/76.4%——"
                    "**三侧 D>1.5 且 top2>50%，top kernel 全为 GEMV 家族（≈72%），与 E4 权重流主导结构同构**；"
                    "**三方 A/step 标签 `DIVERGENT`**（fused vs official 18.9%；two_pass 4.2% CONSISTENT；±10% 预注册）"
                    "——A/step 三方报告非 speedup 宣称；**v1 G_ub 双计数已披露（G1-06，判定不变）**；"
                    "**n=1 A 块 + 运行间 ±5–15% 摆动须并报**（G1-07） |")
        print("replication row -> v2 numbers")
        break
else:
    print("WARN replication row not found")
io.open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
