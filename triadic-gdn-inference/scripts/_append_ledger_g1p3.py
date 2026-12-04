# -*- coding: utf-8 -*-
"""Ledger: G1 acceptance + G5 P3 results (idempotent)."""
import io

p = "SEAL_48H_LEDGER.md"
s = io.open(p, encoding="utf-8").read()
marker = "### 13.4 G1 泛化验收 + G5 首候选（2026-12-01 追加）"
if marker in s:
    print("already present")
else:
    s = s.rstrip() + """

### 13.4 G1 泛化验收 + G5 首候选（2026-12-01 追加）

| 项 | 记录 |
|---|---|
| G1 验收 | **GDN 340M（E=1 实例）fused + 双模式 PASS，G1_EXIT=0**：(a) prefill_max 3.14e-5/3.09e-5、decode_max 1.67e-3/2.01e-3 ≤1e-2；(b) greedy 200/200=1.0 ≥0.95；(c) state 24 层全 finite、(1,4,256,256) fp32 == 官方。官方侧 = fused_recurrent 单进程 bundle（104,892,645B，六项 provenance），我方侧仅加载自家模型（4GB OOM 规避） |
| G1 事件 | FLA chunk SMEM 132612>101376（RTX 3050 Ti）→ stepwise 回退（我方 kernel 全序列）；bf16 每步量化致 0.024 FAIL → fp32 kernel 输入修至 3e-5；stale 产物归档；全序列见 `G1_INCIDENT_LOG.md` G1-01…05 |
| G1 遗留 | 跨模型复现判定（A/step vs G_ub，`g1_replication_probe.py` 就绪）未跑——G1-05 |
| G5 P3 tf32 | **`NO_EFFECT`**：点估 +0.26%、CI [-6.0%, +6.1%]、10/10 对、护栏全过（rel_logits 0.0% ≤1%）、env 证实开关生效（highest→high）；EA 审 PASS（AB/BA 0 失配 6/4 混排） |
| 口径 | A/step 只回答"方法是否减少 wall"，非 speedup 宣称；禁门槛翻转 |
"""
    io.open(p, "w", encoding="utf-8").write(s)
    print("ledger 13.4 appended")
