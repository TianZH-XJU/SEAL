# -*- coding: utf-8 -*-
"""FINAL_REPORT incomplete-section refresh (line-precise)."""
import io

p = "FINAL_REPORT.md"
lines = io.open(p, encoding="utf-8").read().splitlines()

# line 29 (index 28): quality bullet
assert lines[28].startswith("- **质量评测"), lines[28][:40]
lines[28] = (
    "- **质量评测**：tokenizer revision `d02ad6cb…` 与 5 组数据（168,862,321B<5GB）固定；"
    "三模式 WikiText-2 teacher-forcing NLL 极差 0.018% 仅作模式间保持信号（**非质量等价**）。"
    "**2026-12-01 增量**：G3 全量受控检查已执行——LAMBADA n=5153 三模式 0.0448/0.0448/0.0450、"
    "配对 CI [−0.06,0.0]pp 平行；RULER 自然文本 NIAH 全 0/50 地板（parity 不具信息量，如实披露）；"
    "**G1-Q 预注册 NLL 门（GDN 340M 官方路径 9.571>9.5）按规则刹车，矩阵未跑**。"
    "**质量非劣性仍未证，且已有机制解释：两 checkpoint 均近随机地板**"
    "（EXPERIMENT_LOG E18/E21、ledger §13.3/§13.5）。**不得据此宣称 NLP 贡献**。"
)
# line 28 (index 27): system-speedup bullet -> append T4 final
assert lines[27].startswith("- **系统加速 ≥10%**"), lines[27][:40]
lines[27] = (
    "- **系统加速 ≥10%**：FAIL（1.03×，且 5 样本重叠严重）。"
    "**2026-12-01 终局**：T4 正式配对统计双配置 n=50 `GATE_12X_NOT_SUPPORTED`"
    "（L128 1.0856 [1.0255,1.1577]、L512 1.0249 [0.9779,1.0823]）——1.2× 门槛未获支持，"
    "FAIL/NO-GO 不变（EXPERIMENT_LOG E17、ledger §13.2）。"
)
# ACL bullet: append increment
acl = [i for i, l in enumerate(lines) if l.startswith("- **ACL 适配性**")]
assert acl, "ACL bullet not found"
i = acl[0]
if "2026-12-01 增量" not in lines[i]:
    lines[i] = lines[i].rstrip() + (
        "**2026-12-01 增量**：跨模型泛化（T7 `CROSS_MODEL_REPLICATED` ×3 侧）+ 正式配对统计（T6）"
        "+ 即插即用负结果（T9）补强通用性/严谨性叙事，但 NLP 贡献维度未变（PAPER_DRAFT v1.1）。"
    )

io.open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("FINAL_REPORT refresh done")
