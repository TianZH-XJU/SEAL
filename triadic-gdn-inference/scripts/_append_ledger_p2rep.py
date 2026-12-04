# -*- coding: utf-8 -*-
"""Ledger: P2 row + G1 replication row (idempotent, whole-row replaces)."""
import io

p = "SEAL_48H_LEDGER.md"
s = io.open(p, encoding="utf-8").read()

# --- P2 row: insert before P4 row (whole-line aware) ---
if "G5 P2 graph |" not in s:
    p4_line = "| G5 P4 | 依预注册仅在 P1 CONFIRMED 时触发"
    idx = s.find(p4_line)
    assert idx != -1, "P4 row not found"
    p2_row = ("| G5 P2 graph | **`P2_CAPTURE_INFEASIBLE`**：10/10 graph 载荷 `method_valid=false`、"
              "wall/state 全 null（无计时宣称）、rebind 检测于 24/24 层实证（`triadic_gdn_decode.py` "
              "`st['S']=S.detach()` 使 CUDA Graph 回放非法）→ 按预注册如实记录不可行；analysis 无 CI 键；"
              "EA 审 PASS（20/20 exit=0、probe 先于 capture、无计时回退路径） |\n")
    s = s[:idx] + p2_row + s[idx:]
    print("P2 row inserted")
else:
    print("P2 row exists")

# --- G1 replication: replace the legacy owed row wholesale ---
legacy_prefix = "| G1 遗留 |"
if "CROSS_MODEL_REPLICATED" not in s:
    lines = s.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith(legacy_prefix):
            lines[i] = ("| **G1 跨模型复现** | **`CROSS_MODEL_REPLICATED`**"
                        "（`opt_g1_replication.json`，REPL_EXIT=0）："
                        "A/step **138.53ms**（非插桩 16 步）/ G_ub/step **82.19ms**（profiled kernel 和）"
                        "→ **D=1.69 >1.5**；**top-2 kernel 份额 60.9% >50%**"
                        "（aten::mm 35.7% + cuBLAS GEMV 25.2%——GEMV/权重流主导，与 E4 结构一致）；"
                        "预注册三支判定（PHASE_G_PLAN G1）；prefill_impl=stepwise_fp32_fused 已披露 |")
            print("legacy owed row replaced with replication result")
            break
    else:
        lines.append("| **G1 跨模型复现** | **`CROSS_MODEL_REPLICATED`**（`opt_g1_replication.json`）："
                     "A/step 138.53ms / G_ub 82.19ms → D=1.69>1.5；top-2 份额 60.9%>50%"
                     "（aten::mm+cuBLAS GEMV，与 E4 同构） |")
        print("replication row appended (no legacy row found)")
    s = "\n".join(lines) + "\n"
else:
    print("replication row exists")

io.open(p, "w", encoding="utf-8").write(s)
