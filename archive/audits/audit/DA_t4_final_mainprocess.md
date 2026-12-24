# DA 终审：T4 FINAL 决策（主进程代审）

> 审计方式：主进程代审（子智能体用量上限中断）。依据：独立复算（`_t4_final_evidence.py`）+ ledger/incident/plan 产物。

## 判定

1. **预注册映射**：L128 n=50 CI 上界 1.1577<1.2 → `GATE_12X_NOT_SUPPORTED`；L512 n=50 CI 上界 1.0823<1.2 → 同判定。与 `T4_EXECUTION_PLAN.md:16-19` 三分支规则一致。✅
2. **A3 义务履行（执行式，非事后改规则）**：L128 30→50 一次（cap 50）；L512 依 A3 L53（r1 CI 跨 1.2）扩至 50 —— 4 plan summaries 证明 skip60+ran40 各一次，**无为结果重跑**。✅
3. **§3.6 五角色门状态**：CA 扩样 PASS（`CA_t4_L128_expansion_review.md`）；EA L128 n=50 PASS；EA L512 r2 PASS（n=30 期）+ 本轮 EA 终审（主进程代审 PASS）；RM 终审（主进程代审 PASS）；DA 本签；Plan 本代审（随附）——**子智能体中断期间以代审记录补齐，恢复后建议抽样复核代审报告**。✅（代审披露）
4. **允许的最终表述（钉死）**：
   - "T4 配对统计在预注册协议下判定 `GATE_12X_NOT_SUPPORTED`（L128 r2 n=50 geo 1.0856 CI [1.0255,1.1577]；L512 r2 n=50 geo 1.0249 CI [0.9779,1.0823]）——1.2× 门槛未获支持"
   - "L128 CI 不含 1.0 为**次级/非 gate/非多重校正旁证**"
   - **禁**："significantly faster"、"1.0856× speedup"、任何 gate 翻转；1.809×/1.03× 并列；FAIL/NO-GO；Stage7/8；E2/E8 冻结；质量非劣性未证；全文精读=10。
5. **grep**：当前文档无速度/显著性过度宣称（此前两轮 grep PASS；本轮新增行均为"NOT_SUPPORTED/次级"口径）。✅

## DA 结论

**DA_VERDICT: PASS（主进程代审）**——T4 数据与协议层 **FINAL**：`T4_FINAL_GATE_12X_NOT_SUPPORTED_BOTH_CONFIGS`；正式发布前须披露代审机制（子智能体中断），并以 §4 表述为唯一允许措辞。
