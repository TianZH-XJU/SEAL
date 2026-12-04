# Plan 终审：T4 收口 + G1/G5 队列（主进程代审）

> 审计方式：主进程代审（子智能体用量上限中断）。

## 1. T4 §3.6 门

- 数据/协议/分析：L128 n=50 + L512 n=50 终局齐备；4 plan summaries、200/200 直捕 exit、incident I-01…I-10、r1/r2 并报齐。**剩余仅正式复核项**：子智能体恢复后对代审报告（RM/EA/DA/Plan_t4_final_mainprocess）抽样复核。
- Ledger §13/13.1/13.2/13.3：占位符全清；A3/窗口/离散/次级 1.0/功效历史口径披露齐。

## 2. G3 收口缺口

- CA 对 G3 代码（B1 8 项 + f7e5152 + 9940efd 结构修复）的复审：**未完成（子智能体中断）** → 主进程代审见 `CA_g3_code_mainprocess.md`。
- DA G3：PASS(conditional)；C1 floor 标注产物 ✅（`opt_q_floor_annotations.json`，8 summaries）；C2 ledger 措辞 ✅；C3 G1-Q 建议 → 已登记待 G1 验收后预注册；C4 NLL 出处 → 见 CA 代审附注。
- PS §55/§56 代行记录 ✅（`reviews/ps_t4_authorization.md`）。

## 3. G1/G5 门与队列

1. **G1 512/200 进行中**（官方 bundle 导出 → fused/two_pass 验收；CA B3 device 修复已主进程代审 8/8 验点 + CPU preflight overall=PASS 真实 ckpt）。门：验收三判据（max rel L2 ≤1e-2 / greedy ≥95% / finite+shape）。
2. **G5**：CA F1–F7 已 PASS（含 F7 重审）；EA 预运行签署因中断未完成 → 主进程代审（probe 代码静态 8 项 + 95 tests + 2 对 dry-run 要求）→ P3(10-20min) → P1(30-60min) → P4(条件) → P2(20-40min 或 infeasible 记录)。
3. G1-Q（GDN 质量子研究）：G1 验收后另行预注册（NLL 门 + floor-abort），不追溯 G3/E4。

## 4. 排期证据

- G3 full ≈3h（实测 02:44–05:5x）；T4 扩样 L512 40 procs ≈28min 实测；G1 预计 15–25min；G5 预计 1.5–2.5h。

## PLAN_VERDICT

**PLAN_VERDICT: PASS（主进程代审，带 2 个恢复后补办项）**——队列：G1 收口 → G5（P3→P1→P4?→P2）→ 代审抽样复核 → E18/PAPER_DRAFT 升级。
