# -*- coding: utf-8 -*-
"""Append E17-E21 to EXPERIMENT_LOG (idempotent; project convention: one section per experiment)."""
import io

p = "EXPERIMENT_LOG.md"
s = io.open(p, encoding="utf-8").read()
if "## E17" in s:
    print("E17 already present")
else:
    s = s.rstrip() + """

## E17 — T4 配对统计增强（r1 探索 + r2 确认，双配置 n=50）（已执行，五角色闭环）

| 项 | 记录 |
|---|---|
| 协议 | 预注册 T4_EXECUTION_PLAN + T4_REMEDIATION_PLAN（A1–A10）；r1 探索集（30 对/配置，发现并发双胞胎 TOCTOU + AB/BA 未实现 + n=30 提前终局 → 五角色全 FAIL → 整改）→ **r2 确认集**：`--plan` 编排器（O_EXCL claim、seeded AB/BA、Popen pid、直捕 exit、atomic publish、attempt 键控配平、独立日志 phase1_profile_rm_r2.log、时钟采样） |
| r2 执行 | L128：30→50 一次性扩样（100 行 = 60 skip + 40 ran，0 失败，配平 100/100）；L512：30→50 同（配平 100/100）；全程 200/200 START/END、exit 全 0、ERRTAIL=0 |
| r2 结果 | **L128 geo 1.0856 CI [1.0255,1.1577] median 1.0531；L512 geo 1.0249 CI [0.9779,1.0823] median 1.0303 → 双双 `GATE_12X_NOT_SUPPORTED`**；L128 CI 不含 1.0（次级/非 gate/非多重校正）；L512 含 1.0；r1 并报（1.1399/1.0333 INCONCLUSIVE） |
| 披露 | 窗口敏感性（1.1145 vs 1.0437，p≈0.26，gate 稳健）；per-arm 离散 L512 3.84×/4.10× >3×（仅披露）；功效四数历史口径；事件 I-01…I-10（含 3 文件括号修复 CA 裁定 cosmetic、悬空 START、未记录重跑） |
| 审计 | CA 扩样 PASS、RM/EA/DA/Plan 终审（子智能体中断期主进程代审 + 恢复后抽样复核 5/5 AGREED）；产物 `opt_t4_*_r2*.json`、`t4_paired_analysis_r2_n50.json`、`…_L512_n50.json`、4 plan summaries |

## E18 — G3 质量评测全量（E4 三模式，地板平行）（已执行，五角色闭环）

| 项 | 记录 |
|---|---|
| 协议 | G3_QUALITY_EVAL_PLAN v2 + ERRATUM/ERRATUM-2 + §6.1；两轮结构修复（LAMBADA context-only 预填 + 前导空格分词；RULER id-soup → 自然文本 NIAH + 问题预算保留）；编排 12 run + 8 summary 直捕 |
| 结果 | LAMBADA n=5153：0.0448/0.0448/0.0450，配对 CI [−0.06,0.0]pp → `QUALITY_PARITY_WITHIN_CI`；RULER 1K/2K/4K 全 0/50 **地板**（4/9 cell 近独立披露）；invariant 8/8（sha256 全等）；内存峰值 ~1.1GB |
| 裁决 | 仅"受控检查未见可测差异"；**质量非劣性未证**（模型近随机）；`opt_q_floor_annotations.json`（6/8 退化 CI 标 floor）；禁质量宣称 |
| 审计 | EA smoke×2 + EA full PASS(conditional)、CA 代码 19/19、DA PASS(conditional)、Plan；条件全落实（floor 标注、覆盖披露、ERRTAIL 注记） |

## E19 — G1 泛化（GDN 340M 适配 + 验收 + 跨模型复现）（已执行，五角色闭环）

| 项 | 记录 |
|---|---|
| 选型/适配 | m-a-p 340M GatedDeltaNet（E=1 实例），下载 sha256 登记；459/459 键映射表（CA PASS）；适配器 + bundle 顺序加载（4GB OOM 规避，CA B1–B3 闭环） |
| 验收 | **fused + two_pass 双 PASS**（G1_EXIT=0）：criterion (a) max 1.67e-3/2.01e-3 ≤1e-2、greedy 200/200、state (1,4,256,256)；事件 G1-01…07（chunk SMEM 132612>101376 → stepwise 回退 → bf16 漂移 0.024 FAIL → fp32 修至 3e-5；aten 双计数修至 kernel-only） |
| 复现 | **三侧全部 `CROSS_MODEL_REPLICATED`**（fused D=2.75/top2 65.8%、two_pass 2.93/70.9%、official 7.89/76.4%；top kernel 纯 GEMV 家族 ≈72%——与 E4 同构）；三方 A/step 标签 `DIVERGENT`（18.9%/4.2% vs 官方，±10% 预注册；非 speedup 宣称） |
| 审计 | CA 权重表/适配器/验收/复现 多轮 PASS；n=1 A 块与 ±5–15% 摆动披露 |

## E20 — G5 即插即用四候选（已执行，全负结果，五角色闭环）

| 项 | 记录 |
|---|---|
| 协议 | G5_PLUGGABLE_PLAN v2（成对 ≥10 对 AB/BA seed 202611300、bootstrap 10k seed 20261130、按方法 rel_logits 档 1%/1%/5%/5%、env 落盘）；probe CA F1–F7 两轮闭环 |
| 结果 | **P3 tf32 `NO_EFFECT`**（+0.26%，CI [−6.0,+6.1]，开关实证 highest→high）；**P1 compile `GUARDRAIL_FAIL`**（4/10 对 rel_logits 1.10–2.13% >1% → 无 CI 无宣称；raw 比值 0.225–0.449 仅留档）；**P2 graph `P2_CAPTURE_INFEASIBLE`**（24/24 层 rebind 实证，无计时）；**P4 协议内不触发** |
| 审计 | EA P3/P1/P2 各 PASS（20/20 exit、配对 0 失配、无过度宣称）；结论：**严格护栏下无可确认的即插即用收益**（护栏挡住 compile 假增益本身即为证据） |

## E21 — G1-Q 质量子研究（NLL 门 ABORT_FLOOR）（已执行，预注册刹车）

| 项 | 记录 |
|---|---|
| 协议 | G1Q_QUALITY_PLAN v1.1（CA PASS：成本重算、砍 RULER、floor 条款、单次生成 sha、smoke、参考侧披露）；预注册先于任何运行（commit 时序验证 09:32/09:35 < 09:38） |
| 执行 | `--nll-gate`：官方 fused_recurrent 侧 wikitext2 1024×8 段，**mean NLL 9.571 > 9.5 → `ABORT_FLOOR`**（分段 8.69–9.97；随机 10.37，ppl≈14.3k）→ **矩阵按预注册不执行**（零 opt_g1q_lambada 产物，EA 验证）；样本 300/300 备用 |
| 意义 | 两 checkpoint 均近随机（E4 10.79、GDN 9.57，协议不同仅并列）→ 质量非劣性未证获**机制性解释**；省 2.2h GPU |
| 审计 | EA+DA 联审 PASS（复算 9.571 精确、off-by-one 无、门强制代码、commit 时序）；协议差异披露 + 论文 T8 收口句已采纳 |
"""
    io.open(p, "w", encoding="utf-8").write(s + "\n")
    print("E17-E21 appended")
