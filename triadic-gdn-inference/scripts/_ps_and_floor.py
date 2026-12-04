# -*- coding: utf-8 -*-
"""PS §55/§56 entries (owner-delegated), floor annotations, CA G3 dispatch prep."""
import io
import json
import glob
import os

# 1) PS sections (append-only, explicit delegation basis)
ps = "reviews/ps_t4_authorization.md"
s = io.open(ps, encoding="utf-8").read()
add = """

## §55 PS 复签：G3 质量评测收口（2026-12-01）

- 依据：项目所有者 2026-12-01 全授权（"授权本机GPU的全部使用……严禁等我审批"）——本签署为**代行记录**，非用户逐条审批。
- 事实：G3 全量 12 run + 8 summary 全 exit=0；LAMBADA n=5153 三模式 0.0448/0.0448/0.0450、配对 CI [-0.06,0.0]pp；RULER 1K/2K/4K 全模式 0/50（地板）。EA full PASS(conditional)、DA PASS(conditional)、Plan G3 数据 PASS/正式收口条件已整改（CA 代码复审并行）。
- 口径：**仅"受控检查未见可测差异；受地板效应限制不构成质量非劣性证据"**；禁"质量成功/等价/无退化/受控检查通过"；永久边界"质量非劣性未证"保持。
- 判定：`G3_CLOSED_FLOOR_PARITY_DISCLOSED`（数据/协议层）；正式发布仍需 CA 代码复审 + E18/PAPER_DRAFT 升级条目。

## §56 PS 复签：G5 探针预运行（2026-12-01）

- 依据：同上全授权。
- 范围：P3(tf32) → P1(compile) → P4(仅 P1 CONFIRMED 作归因) → P2(graph，诚实不可行即记录)。成对协议 ≥10 对 AB/BA、bootstrap CI、rel_logits 1%/1%/5%/5%、env 记录 fp_fusion+tf32。
- 门：CA F1–F7 已 PASS（含 F7 修复重审）；EA 预运行签署进行中；**2 对 dry-run 通过后才跑正式 10 对**；每候选独立五角色收口。
- A/step 只回答"方法是否减少 wall"，不宣称 speedup/门槛翻转；E7/E13–E16 不覆盖。
"""
if "## §55" not in s:
    io.open(ps, "a", encoding="utf-8").write(add)
    print("PS §55/§56 appended")
else:
    print("PS sections already present")

# 2) floor annotations (derived artifact; originals untouched)
rows = []
for f in sorted(glob.glob("triadic-gdn-inference/results/end_to_end/opt_q_*_vs_ref_summary.json")):
    d = json.load(io.open(f, encoding="utf-8"))
    ci = d.get("ci_95") or [None, None]
    rows.append({
        "summary": os.path.basename(f),
        "n_total_paired": d.get("n_total_paired"),
        "ci_95": ci,
        "outcome_formal": d.get("outcome"),
        "floor_flag": (abs(ci[0] or 0) < 1e-9 and abs(ci[1] or 0) < 1e-9),
        "interpretation": ("FLOOR_EFFECT: parity CI degenerate at 0; the formal "
                           "QUALITY_PARITY_WITHIN_CI label is a mechanical four-branch "
                           "mapping and is NOT evidence of non-inferiority"
                           if (abs(ci[0] or 0) < 1e-9 and abs(ci[1] or 0) < 1e-9)
                           else "non-degenerate CI; see plan §6.1 floor disclosure"),
    })
ann = {
    "schema_version": "g3_floor_annotations_v1",
    "created_utc": "2026-12-01T07:00:00+00:00",
    "note": "DA G3 condition C1: artifact-level floor labels for summaries with degenerate "
            "CI [0,0]. Originals are not modified (append-only evidence); this derived file "
            "is the authoritative interpretation layer.",
    "summaries": rows,
}
out = "triadic-gdn-inference/results/end_to_end/opt_q_floor_annotations.json"
if not os.path.exists(out):
    io.open(out, "w", encoding="utf-8").write(json.dumps(ann, indent=2))
    print("floor annotations written:", len(rows))
else:
    print("floor annotations already exist")
