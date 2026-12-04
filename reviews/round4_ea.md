# Round 4 — Experiment Results Auditor（EA）审计报告（3/4，CA → RM → EA → DA 串行，只读）

- 角色/顺序：SEAL 主循环 EA；在 CA PASS（`reviews/round4_ca.md`）、RM PASS（`reviews/round4_rm.md`）之后、DA 之前完成。本报告为唯一允许写入。
- 只读声明：仅用 `glob`/`read`/`grep` 只读审阅；**未改源码/数据/其他报告，未运行 GPU/benchmark，未启动任何实验**。
- 审计对象：`T4_PAIRED_TPOT_PROTOCOL_DRAFT.md`、`T5A_OPTIMIZATION_PROPOSAL_SKELETON.md`，作为**未来设计草案**审阅（非执行授权）。
- 审计时刻：2026-11-27（UTC+08:00）；工作目录 `D:\experiment-tzh`。
- 结论：T4 = **DESIGN_READY_PENDING_PS**；T5a = **DESIGN_READY_PENDING_PS**。二者均无 CHANGES_REQUIRED 项。

## 1. T4 配对单位（审计点 1）— PASS

- §1 明确一个独立 paired block：fused 与 two_pass 两 arm **各自** `reset_states()`、重新 prefill、对同一 token 序列 decode；AB/BA 随机化并记录 seed；两 arm 不共享 recurrent state 轨迹。
- §1 明确"禁止复用 E7 的 n=5 相关样本，禁止用同一 state 轨迹连续计时充当独立重复"；§5 重申 E7 的 1.03265×/1.02638× 仅为 n=5 相关样本历史观察、顺序固定、不得构造独立 bootstrap CI。配对独立性双重锁定。

## 2. T4 矩阵与扩样（审计点 2）— PASS

- §2 表：L128/L512 × S16/S32、batch=1；每主配置 30 个独立 paired blocks；主配置须预先声明、不得事后挑最好一格。
- 扩样条款：95% CI 跨越 1.2× 且满足预注册精度条件时最多扩至 50 对、到上限停止；Smoke 3–5 对只验证 harness、不纳入正式统计。环境锁定 E4 checkpoint、BF16/FP32 state、fp_fusion=0、同 tokenizer/prompt hash。

## 3. T4 统计（审计点 3）— PASS

- §3：主指标 paired `log(speedup)`、geometric mean speedup、bootstrap 95% CI；另报 median paired speedup、paired difference、全部原始点。
- CUDA Event 与 CPU wall-clock 分开报告；不以 p95/p99 作 n=30 主结论；多重比较预先声明主配置与处理方式、禁止事后择优。统计口径完整、无事后择优漏洞。

## 4. T4 判定（审计点 4）— PASS

- §4：CI 下界 >1.2× → 在该实测范围支持系统门槛；CI 上界 <1.2× → 确认该配置未达门槛；CI 跨门槛 → 按预注册上限扩样，之后 `INCONCLUSIVE`。
- correctness/state continuity 系统性失败 → 停止并回 CA，不允许静默丢弃失败样本。判定三分支闭合，失败不静默。

## 5. T5a 分支与约束（审计点 5）— PASS

- §2 分支 A–E 逐项列出触发证据/允许方向/禁止：A recurrent_kernel（单一机制假设、先静态产物+小 microbench、禁无机制 tile sweep）；B QKV/gate/GEMV/MLP（形状/dtype/stride/布局核对、禁未审批改精度/结构/量化称等价）；C conv/norm/output projection（确认 stage 与 kernel count、安全融合、禁捆绑多改动）；D host dispatch/launch gap（先排同步/插桩偏差、禁未审批 CUDA Graph）；E 无单一瓶颈（最多一次有界补充诊断、`INCONCLUSIVE`/`NO_SINGLE_DOMINANT_STAGE` 收口）。方向与禁区清晰。
- §1 必填：可证伪假设（方向+幅度+反证条件）、代码白名单/数学·state 不变量/数值误差/回滚点、分层验收 microbench→correctness→模型阶段 timing→最终 TPOT、成本/abort/公平比较。
- 头部规则 + §4：一次一瓶颈、一次一因素；最多两轮，第二轮须说明首轮失败并给出新证据支持不同机制假设；两轮未改善即停止优化分支、结案为负面结果，不堆 tile。

## 6. T5a 授权边界（审计点 6）— PASS

- 标题/状态 `CONDITIONAL PLANNING / NOT AUTHORIZED`、"骨架，未授权"，§5 末句"本骨架不授权任何优化实施"；前置 T3 明确机制 + T4 基线完成 + 新 PS YES。未把骨架当优化授权。
- §3 明言"局部 microbench 加速 ≠ 模型 TPOT 提升；不得提前写正向系统结论"。
- §4 明言局部通过后仍须新审批才能进 T6 优化后独立 paired TPOT，且 T6 不复用 T4 样本。三道授权闸门齐备。

## 7. 永久边界（审计点 7）— PASS

- T5a §5：算子 1.809× 与模型 1.03× 并列；系统 FAIL/NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结；LAMBADA/RULER 未评测；质量非劣未证；已读全文=0。逐字齐备。
- T4 §5：算子 1.809× 与模型 TPOT 并列、质量非劣未证、系统 FAIL/NO-GO、Stage7/8、E2E8 冻结不变；与 T5a/CA/RM 记录一致，未翻案 NO-GO。

## 8. 非阻塞观察（不影响结论）

- T4 §5 用"E2E8"紧凑写法、未逐项列出 LAMBADA/RULER/已读全文=0，但审计点 7 归 T5a，其 §5 已逐字列全；T4 的审计点 1–4 全部满足。属措辞粒度差异，非缺口。
- 两文档均为草案、前置新 PS YES，设计层完整但**未授权执行**；`DESIGN_READY_PENDING_PS` 仅表示设计就绪、待 PS 放行，不构成任何运行/采集/CI 计算许可。

## 9. 结论

- **T4：DESIGN_READY_PENDING_PS** — 审计点 1–4 全部满足：配对单位独立且禁复用 E7 n=5；矩阵/30 对/≤50 扩样/预注册/Smoke 不入统计齐备；paired log·geo-mean·bootstrap·原始点·CUDA/CPU 分列·p95/p99 限定·多重比较预声明齐备；三分支判定与 correctness 回 CA 闭合。无 CHANGES_REQUIRED。
- **T5a：DESIGN_READY_PENDING_PS** — 审计点 5–7 全部满足：A–E 触发/允许/禁止清晰、一次一因素、可证伪假设、白名单/不变量/回滚、分层验收、最多两轮含新证据；未当授权、microbench≠TPOT、T6 新审批不复用 T4 样本；永久边界逐字保持。无 CHANGES_REQUIRED。
- 二者均待 PS YES → CA 预审 → EA 签署 → Smoke → 复审 → SIGN_OFF → PS 放行后才可启用；本报告不授权 GPU 运行、样本采集或优化实施。
