# EA 预运行签署：G5 成对探针（主进程代审）

> 审计方式：主进程代审（子智能体恢复探测进行中）。对象：`triadic-gdn-inference/scripts/pluggable_probe.py` @ commit 3d979b7+（CA F1–F7 两轮复审 PASS 后无改动）。

## 静态核验项（HEAD）

1. **成对协议**：`run_plan` ≥10 对强制（F12）；AB/BA = `random.Random(202611300+i).shuffle`（seed 与计划一致）；一进程一臂；父进程 O_EXCL claim 贯穿子进程。
2. **直捕 exit**：`Popen.returncode`，START/END 带真实 pid，ERRTAIL 记子进程 stderr 尾部。
3. **产物**：per-candidate baseline 文件名 `opt_p_baseline_<method>_pair<i>.json`（F2）；atomic `.partial`→`os.replace`；拒覆盖；summary 时间戳唯一（B3 同类修复）。
4. **判定**：`classify_pluggable_outcome` 三支与计划 §2 一致（CI 含 0 → NO_EFFECT，F4 已修，测试钉死）；guardrail 任一失败 → GUARDRAIL_FAIL 不出 CI（F5）；P2 不可行如实记（F6/F7）。
5. **护栏**：finite + state_count=24 + token_hash 配对 + rel_logits compile/tf32=1%、baseline/graph=5%。
6. **环境**：assert-only `TRITON_DEFAULT_FP_FUSION=0`；`tf32_precision`（实际生效值）+ `tf32_requested` 逐 run 落盘（F9）。
7. **测试**：`pytest tests/ -q` → 95 passed（含 classify/rel_logits/bootstrap 确定性三测试）。

## 预运行门（P3 正式 10 对之前）

- [x] CA F1–F7 PASS（`CA_g5_probe_rediff.md`、`rediff2.md`）
- [x] PS §56 代行记录（`reviews/ps_t4_authorization.md`）
- [x] 静态核验（本文件）
- [ ] **1 对 dry-run**：`--run --method baseline --pair 0` + `--run --method tf32 --pair 0`（GPU 空闲后、正式 plan 前），验 exit=0、json 结构、env 落盘；正式 `--plan --pairs 10` 将 skip pair 0 续跑 1–9
- [ ] EA 签署运行后结果（每候选五角色收口）

## 结论

**EA_PRERUN_VERDICT: PASS（主进程代审，附 dry-run 条件）**——dry-run 通过即放行 P3。
