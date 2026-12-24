# CA 复审：G3 质量评测代码 + 结构修复（主进程代审）

> 审计方式：主进程代审（子智能体用量上限中断）。证据脚本：`triadic-gdn-inference/scripts/_ca_g3_checks.py`；测试：`TRITON_DEFAULT_FP_FUSION=0 pytest tests/ -q` → **95 passed**；AST 三脚本 OK（此前轮已验）。

## 逐项（19/19 OK，命令输出见审计会话）

**LAMBADA 结构（Plan/EA 两轮发现的缺陷）**
1. target 前导空格分词 OK（`encode(" " + target_str)`）
2. 预填仅 context OK（`torch.tensor([ctx_ids])`）
3. decode_step 自回归生成 OK；`gpt(x)[0]` 元组解包 OK
4. EM 归一化剥前导空格 OK

**RULER 结构**
5. 问题预算先留（`L - len(q_ids) - 4`）OK；总长断言 OK —— 2K/4K 截断 bug 已消（回归测试覆盖 256/1024/2048/4096 尾部）
6. 单 needle + 每任务独立 seed 命名空间 OK

**判定链**
7. `classify_quality_outcome` 在 summarize 中真实调用 OK；bootstrap 10k/seed 20261130/percentile 落盘 OK
8. `prefill_mode_invariant` 实算（sha 相等），无硬编码 True OK
9. >3.5GB `_check_mem_abort` OK；LAMBADA fail-fast exit=3 OK；无 `setdefault` 静默补环境 OK

**编排器**
10. 直捕 `proc.returncode` + pid 进 START/END OK；失败中止 OK；lambada `_L1024` 命名匹配 OK

**产物一致性**
11. LAMBADA 3 run 各 n=5153；RULER 9 run 各 n=50；buckets front 168/mid 150/back 132（450/450 带 sha）
12. floor annotations 8 条、6 条标 floor（RULER CI [0,0] 退化）；LAMBADA summary CI [-0.058,0.0] 非退化

## 结论

**CA_VERDICT: PASS（主进程代审）**——两轮结构修复闭环，全量产物与代码一致；非阻断遗留（计划已披露）：运行时 tokenizer/manifest 校验缺口、token-id EM 非字符串规范化、RULER 4/9 cell 近独立披露、NLL 10.7862 出处为 `quality_full.json` 协议（非 E7）、CE 8.71 无独立产物（诊断脚本 `_diag_ce.py` 在案可复跑）。
