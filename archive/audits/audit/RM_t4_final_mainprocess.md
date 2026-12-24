# RM 终审：T4 L512 n=50 + 双配置终局（主进程代审）

> 审计方式：**主进程代审**——2026-12-01 五路子智能体因 OpenCode Go 周用量上限全部中断（error: usage limit reached），依项目先例（T4 r1 期间同机制）由主进程以**独立实现**复算，非复用 `analyze_t4.py` 代码。证据脚本：`triadic-gdn-inference/scripts/_t4_final_evidence.py`（自带 bootstrap，独立断言）。

## 独立复算结果（全部与产物一致）

| config | n | geo | CI95 | median | 含1.0 | 判定 |
|---|---|---|---|---|---|---|
| L128 r2 | 50/50（missing=[]） | 1.0856 | [1.0255, 1.1576] | 1.0536 | 否 | GATE_12X_NOT_SUPPORTED |
| L512 r2 | 50/50（missing=[]） | 1.0249 | [0.9779, 1.0823] | 1.032 | 是 | GATE_12X_NOT_SUPPORTED |

- 窗口敏感性：L128 base30 1.1145 / exp20 1.0437；L512 base30 1.0350 / exp20 1.0098 —— 晚窗上界均 <1.2，**gate 判定对窗口稳健**（并报披露已在 ledger）。
- 离散度：L128 2.66×/2.75×（<3×）；L512 **3.84×/4.10×（>3× 预注册披露线）—— 仅披露不重跑**（预注册规则），ledger 13.2 已记。
- 离群：L128 block10/15；L512 block2（均已在产物 `speedup_outliers_outside_0.5_2` 逐块披露）。
- 断言全过：finite/state=24/fp_fusion="0"/seed/token_hash 逐对一致。
- bootstrap 确定性：seed 20261126、10k 复算一致。

## RM 结论

**RM_VERDICT: PASS（主进程代审）**——无重跑需求；披露义务：L512 离散 >3×、双窗口数值、L128 次级 1.0 排除、功效四数历史口径（均已在 ledger §13/13.2/13.3。
