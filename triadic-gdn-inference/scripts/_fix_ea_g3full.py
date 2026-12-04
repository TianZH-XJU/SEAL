# -*- coding: utf-8 -*-
"""EA G3-full conditions: ledger disclosures + FINAL_REPORT/RESEARCH_STATUS wording."""
import io

# 1) ledger 13.3 additions
p = "SEAL_48H_LEDGER.md"
s = io.open(p, encoding="utf-8").read()
old = "| 输入保真 | 8/8 summary `prefill_mode_invariant=true`（跨模式 input_ids_sha256 全等） |"
new = ("| 输入保真 | 8/8 summary `prefill_mode_invariant=true`（跨模式 input_ids_sha256 全等） |\n"
       "| LAMBADA 覆盖 | n=5153 全量；**单 token 末词 43.5% / 多 token 56.5%** 均按完整末词生成评分；"
       "按 n≈5k 的功效半宽**约 1.4pp**（margin 5pp 为保守共用） |\n"
       "| RULER 独立性质疑 | 9 个 cell 中 4 个存在**重复 prompt**（unique n=47–50）且共用同一 haystack 拼装源——"
       "**『50 independent samples』属表述过强，如实披露为『近独立（47–50 unique）』**；地板效应下不影响结论但须并报 |\n"
       "| 日志注记 | `phase1_profile_g3.log` 有 6 条良性 `ERRTAIL`（tokenizer >2048 警告，无 traceback），"
       "非『零 ERRTAIL』，如实记录 |")
if old in s:
    s = s.replace(old, new)
    io.open(p, "w", encoding="utf-8").write(s)
    print("ledger 13.3 disclosures added")
elif "RULER 独立性质疑" in s:
    print("already added")
else:
    print("WARN ledger pattern not found")

# 2) FINAL_REPORT no-degradation wording
p2 = "FINAL_REPORT.md"
s2 = io.open(p2, encoding="utf-8").read()
if "fused 未引入可测质量退化" in s2:
    s2 = s2.replace("fused 未引入可测质量退化",
                    "fused 在该 NLL 口径未见可测差异（非质量等价；G3 全量见 §质量评测：LAMBADA 地板平行、RULER 地板，非劣性未证）")
    io.open(p2, "w", encoding="utf-8").write(s2)
    print("FINAL_REPORT wording fixed")
else:
    print("FINAL_REPORT phrase not found")

# 3) RESEARCH_STATUS stale check
p3 = "RESEARCH_STATUS.md"
try:
    s3 = io.open(p3, encoding="utf-8").read()
    print("RESEARCH_STATUS exists; lines:", len(s3.splitlines()))
    print("contains '未评测' or 'LAMBADA':", ("未评测" in s3) or ("LAMBADA" in s3))
except FileNotFoundError:
    print("RESEARCH_STATUS absent")
