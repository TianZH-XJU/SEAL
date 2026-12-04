# -*- coding: utf-8 -*-
"""Update stale status rows in RESEARCH_STATUS.md (targeted, factual)."""
import io

p = "RESEARCH_STATUS.md"
s = io.open(p, encoding="utf-8").read()

# row 57: quality status
s = s.replace(
    "| 模型质量非劣 | WikiText-2 小样本 teacher-forcing：三模式 NLL 极差仅 0.018%、relative_to_oracle≈0.993；LAMBADA/RULER EM 因协议问题判“未评测” | **未正式证明非劣** |",
    "| 模型质量非劣 | WikiText-2 小样本 teacher-forcing：三模式 NLL 极差仅 0.018%、relative_to_oracle≈0.993；**G3 全量（2026-12-01）：LAMBADA n=5153 fused/two_pass/reference acc 0.0448/0.0448/0.0450，配对 CI [-0.06,0.0]pp 属 `QUALITY_PARITY_WITHIN_CI`；RULER 1K/2K/4K 全模式 0/50 地板 → parity 不具信息量（如实披露）** | **未正式证明非劣**（模型近随机：NLL≈10.79/CE≈8.71；地板平行 ≠ 质量等价） |")

# row 99: quality section
s = s.replace(
    "WikiText-2 小样本保持性通过；LAMBADA/RULER 判“未评测”；PG-19 仅少量书籍；无独立 W103 质量证据。不得包装成 NLP 质量成功。",
    "WikiText-2 小样本保持性通过；**G3 全量已执行（LAMBADA 5153 全量：0.0448/0.0448/0.0450，CI [-0.06,0.0]pp；RULER 1K/2K/4K：全模式 0/50 地板）→ 受控检查仅见地板平行，非劣性未证**；PG-19 仅少量书籍；无独立 W103 质量证据。不得包装成 NLP 质量成功。")

# row 134: T4 status
s = s.replace(
    "| T4 独立配对 TPOT | OPTIONAL_PENDING_OWNER_DECISION（结构性上界已达 1.2×，统计确认属增强非必需） |",
    "| T4 独立配对 TPOT | **STAT_DONE：r2 confirmatory L128 n=50 geo 1.0856 CI [1.0255,1.1577]，L512 n=30 暂定 1.0350 CI [0.9618,1.1271]（扩样至 50 执行中）——均 `GATE_12X_NOT_SUPPORTED`（1.2× 未达；非 speedup 宣称）** |")

io.open(p, "w", encoding="utf-8").write(s)
print("RESEARCH_STATUS updated (quality row, quality section, T4 row)")
