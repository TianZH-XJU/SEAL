# EA 终审：T4 双配置 n=50 证据链（主进程代审）

> 审计方式：主进程代审（子智能体用量上限中断）。证据：`_t4_final_evidence.py` 独立日志/文件计数。

## 计数证据（命令输出原样）

- **日志** `phase1_profile_rm_r2.log`：L128 START/END = **100/100**；L512 START/END = **100/100**；按 (cfg,block,arm,attempt) 键配平 **unmatched=0**；**exits 全为 0（200/200）**；**ERRTAIL=0**；无 claim 残留。
- **plan summaries（4 份，全 aborted=false、recon_equal=true）**：
  - L128 base `…223122Z`：ran=60
  - L128 expansion `…235548Z`：skip_exists=60 + ran=40
  - L512 base `…005015Z`：ran=60
  - L512 expansion `…055637Z`：skip_exists=60 + ran=40（attempt 全 `[0]`）
- **产物对账**（ART 行）：`t4_paired_analysis_r2_n50.json` 50/1.0856/NOT_SUPPORTED；`…_L512_n50.json` 50/1.0249/NOT_SUPPORTED；r1 三份原样保留（INCONCLUSIVE/NOT_SUPPORTED 如实并存）。
- **文件校验**：逐对 finite/state=24/fp_fusion="0"/seed/token_hash 相同（断言失败即脚本崩溃——未崩溃）。
- **冻结件**：此前多轮 EA 审计（EA_t4_r2/EA_t4_L512_r2/EA_t4_L128_n50）均报 22/22 SHA256 一致、`4a7f5aa` 后 diff 为空；本轮未再触碰（本轮仅新增分析/文档）。
- r1 60+60 文件字节未变（前轮 EA 已核，本轮 ART 行显示 r1 分析产物原样）。

## 披露项（非阻断）

1. 4h 窗口间隔（L512 base 00:50–02:00Z vs expansion 05:56–06:24Z）已由 RM 侧窗口数值披露。
2. 时钟采样为空闲边界（210MHz），非负载锁频（A10 record-or-disclose 口径）。
3. `baseline_commit` 跨多 commit，T4 计时路径未变（commit 间只改文档/其他脚本）。

## EA 结论

**EA_VERDICT: PASS（主进程代审）**——T4 FINAL 证据包齐备：r1+r2 并报、incident I-01…I-10、4 份 plan summary、200/200 直捕 exit、双配置 n=50 分析产物。
