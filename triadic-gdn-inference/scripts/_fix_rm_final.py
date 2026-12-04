# -*- coding: utf-8 -*-
"""RM/DA final compliance edits (idempotent):
- ledger r2 row: label CI-excludes-1.0 as secondary/non-gate, disclose 60 skip/40 ran,
  power-four historical caveat, window-sensitivity disclosure
- FINAL_REPORT line 45: soften 'no quality degradation proven' to NLL-range only
- T4_REMEDIATION_PLAN: fix L512 r1 geo typo 1.137 -> 1.0333
"""
import io

# ---- ledger ----
p = "SEAL_48H_LEDGER.md"
s = io.open(p, encoding="utf-8").read()

old = ("CI 不含 1.0（fused 配对优于 two_pass，幅度 < 1.2× 门槛）；截尾(0.5<sp<2) n=48 geo 1.0488；"
       "离群 block10=2.367/block15=2.605（逐块披露）；per-arm max/min 2.66×/2.75×；speedup 0.699–2.605；"
       "扩样 30→50 依预注册仅一次、上限 50；plan 100/100 行配平、0 失败、0 claim 冲突；")
new = ("CI 不含 1.0（次级/非 gate/非多重校正旁证，不得写作 'significantly faster'）；截尾(0.5<sp<2) n=48 geo 1.0488；"
       "离群 block10=2.367/block15=2.605（逐块披露）；per-arm max/min 2.66×/2.75×；speedup 0.699–2.605；"
       "扩样 30→50 依预注册仅一次、上限 50；**plan 100 行 = 60 skip_exists（blocks 0–29 原样复用）+ 40 ran（blocks 30–49），"
       "40/40 exit=0 attempts=[0]、配平 100/100**；**窗口敏感性披露：base 窗口 geo 1.1145 [1.0299,1.2301] vs 扩样窗口 geo 1.0437 "
       "[0.9720,1.1163]（p≈0.26，晚窗绝对墙钟低 27–30%）；gate 判定对窗口稳健（晚窗上界 1.1163<1.2），但须并报**；")
if old in s:
    s = s.replace(old, new)
    print("ledger r2 row amended")
elif "60 skip_exists" in s:
    print("ledger already amended")
else:
    print("WARN ledger pattern not found")

old_pw = ("功效四数（RM）：n≈58 排除 1.0 / n≈117 达 80% 功效 / n≈377 达 NOT_SUPPORTED / "
          "GATE_12X_SUPPORTED 在点估 1.086 下 n≤50 不可达")
new_pw = ("功效四数（RM，**历史估算，基于 r1 sd≈0.506**）：n≈58 排除 1.0 / n≈117 达 80% 功效 / "
          "n≈377 达 NOT_SUPPORTED（r1 方差口径；实际 r2 n=50 已直接达 NOT_SUPPORTED，故 n≈377 非本集需求）/ "
          "GATE_12X_SUPPORTED 在点估 1.086 下 n≤50 不可达")
if old_pw in s:
    s = s.replace(old_pw, new_pw)
    print("power-four caveat added")
io.open(p, "w", encoding="utf-8").write(s)

# ---- FINAL_REPORT ----
p2 = "FINAL_REPORT.md"
s2 = io.open(p2, encoding="utf-8").read()
old2 = "并在 WikiText teacher-forcing 上证明三模式间无质量退化；"
new2 = ("并在 WikiText teacher-forcing NLL 上观测到三模式极差 0.018%（仅模式间保持性，非质量等价/非 NLP 贡献；"
        "LAMBADA/RULER 受评分协议与弱模型地板限制，G3 仅作受控受检）；")
if old2 in s2:
    s2 = s2.replace(old2, new2)
    io.open(p2, "w", encoding="utf-8").write(s2)
    print("FINAL_REPORT softened")
else:
    print("WARN FINAL_REPORT pattern not found")

# ---- T4_REMEDIATION_PLAN typo ----
p3 = "T4_REMEDIATION_PLAN.md"
s3 = io.open(p3, encoding="utf-8").read()
if "1.137" in s3:
    s3 = s3.replace("1.140/1.137", "1.140/1.0333")
    s3 = s3.replace("geo mean 几乎相同（1.140 vs 1.137）", "geo mean 相近（1.140 vs 1.0333）")
    io.open(p3, "w", encoding="utf-8").write(s3)
    print("fixed 1.137 typo")
else:
    print("no 1.137 typo left")
