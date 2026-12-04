# 独立抽样复核：五份主进程代审报告（2026-12-01）

| 代审报告 | 独立验证证据 | 判定 |
|---|---|---|
| RM_t4_final_mainprocess | 重跑 `_t4_final_evidence.py`：L128 n=50 geo 1.0856 CI [1.0255,1.1576] 含1.0=否；L512 n=50 geo 1.0249 CI [0.9779,1.0823] 含1.0=是；两配置 GATE_12X_NOT_SUPPORTED；窗口/离散/离群数全一致；原生 `_` 断言（finite/state=24/fp_fusion="0"/seed/token_hash）未崩溃 | AGREED（小注：RM 表 median 1.0536/1.032 取自证据脚本 `sorted[n//2]`，产物/ledger 为 1.0531/1.0303，差 ≤0.002、定义差异非造假；CI 上界 1.1576 vs 产物 1.157665→1.1577 同为舍入） |
| EA_t4_final_mainprocess | 同脚本 LOG 行：L128/L512 START=END=100/100、unmatched=0、exits={'0':200}、ERRTAIL=0；PLAN 行恰 4 份（223122Z ran60 / 235548Z skip60+ran40 / 005015Z ran60 / 055637Z skip60+ran40，全 aborted=False recon_equal=True）；ART 行 50/1.0856 与 50/1.0249 均 NOT_SUPPORTED、r1 三份原样（INCONCLUSIVE/NOT_SUPPORTED 并存） | AGREED |
| DA_t4_final_mainprocess | 双配置 CI 上界 1.1577/1.0823 均 <1.2 → NOT_SUPPORTED 与产物一致；grep `significantly faster|1.0856× speedup|证明.*加速|显著加速` 于 T4 文档仅命中"禁止清单/否定句"（ledger L161/L187、DA review 引述；FINAL_REPORT:45 为"没有证明…加速"），无操作性过度宣称；I-01…I-10 见 T4_INCIDENT_LOG.md:6-66 | AGREED |
| PLAN_t4_g1_g5_mainprocess | 4 plan summaries、200/200 直捕 exit、ledger §13 无占位符（TODO/TBD/占位 grep 0 命中）、§13.1–13.3 齐；G3/G1/G5 引用未全量复核（超出本次抽样范围，其"代审抽样复核"待办恰由本文件履行） | AGREED |
| CA_g3_code_mainprocess | 重跑 `_ca_g3_checks.py`：恰 19 行 OK；一致性行 lambada 3×n=5153、ruler 9 run n=50、buckets 168/150/132、shas 450/450、floor 8/6、LAMBADA CI [-0.058,0.0] + bootstrap 10k/seed20261130 全符；`TRITON_DEFAULT_FP_FUSION=0 pytest triadic-gdn-inference/tests/ -q` → **95 passed in 24.21s** | AGREED |

Ledger §13.2 逐格核对：L128 r2 50/1.0856/[1.0255,1.1577]/1.0531、L512 r2 FINAL 50/1.0249/[0.9779,1.0823]/1.0303、r1+r2 无条件并报、L512 离散 3.84×/4.10× >3× 披露线"仅披露不重跑" —— 与复算产物逐项吻合。

REVIEW_VERDICT: PASS (5/5 代审 AGREED；仅 RM median/CI 末位舍入定义差异，不影响任何判定；DA 钉死措辞与 ledger CI 1.1577 一致，grep 无违禁表述；pytest 95 passed、CA 19/19 复现)
