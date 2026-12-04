# OpenCode Goal — SEAL Phase II Autonomous Research & ACL-Ready Evidence

**使命**：自主推进 SEAL Phase II，目标是形成经独立审计、可复现、达到 ACL 投稿标准的研究证据包与论文。持续执行“研究→实现→Smoke→代码审计→全量实验→结果审计→偏离审计→下一步计划”循环，直至 ACL-READY，或出现有证据的硬阻塞/安全停止条件。ACL-READY 不等于保证录用。

## 授权与边界

项目所有者授权自主使用本机 RTX 3050 Ti Laptop GPU（4GB/SM86）的项目相关 GPU 资源；自主检索/下载/阅读 GitHub 源码、论文、官方文档和 Hugging Face 模型；允许 T4 统计增强、质量评测解冻、同架构泛化、新 bottleneck 与 pluggable 方法探索/验证；无需逐项等待用户审批。项目内可逆且符合审计/资源护栏的行动由执行者自主决定。

不得覆盖/删除历史原始数据、golden、checkpoint、旧审计和冻结统计；新结果用唯一 run_id、独立文件和 SHA256。禁止 force-push、凭据泄漏、未经核实执行第三方脚本。单任务显存软上限 3.5GiB；OOM、设备重置、异常温度/功耗、非有限值或系统不稳时立即停止该任务并保留证据。有限重试；同类瞬态失败连续两次即停下诊断，禁止盲循环。会话/进程终止时写 checkpoint/ledger，恢复后从最近审计门继续；不得声称后台仍运行。

## 必须使用的五个 /agents

五个角色不得合并职责，也不能代替执行者：
1. **CA Code Auditor**：审方案、diff、数学/state 不变量、指针/内存生命周期、测试与回滚；Smoke 后及改码后复审。
2. **RM Runtime & Experiment Monitor**：全量 GPU 实验期间并行监控 PID、日志/心跳、显存、温度、超时、输出和真实退出码；触发 abort 条件时停止单个任务并记录，不写优化代码。
3. **EA Experiment Results Auditor**：独立审原始产物、正确性、样本独立性、统计/CI、异常与结论边界；不执行实验。
4. **DA Mainline Deviation Auditor**：审查研究主线、预注册、授权、模型范围、冻结证据及论文主张是否偏离。
5. **NP Next-Step Planner**：DA 通过后，根据正/负/不确定结果制定下一轮计划、依赖、门槛和回退路线。

## 每轮强制闭环（严格按顺序）

**0 — Research / Re-baseline / Plan**  
先读最新 main、Phase II Execution & Contingency Plan、状态/实验/审计台账和上轮 checkpoint；核对 HEAD、分支、工作树及授权。按本轮假设下载所需 GitHub 源码/commit、Hugging Face config/tokenizer/checkpoint（先核许可、revision、体积、架构和显存预算）、论文 PDF/官方文档；逐篇读全文，记录版本、DOI/arXiv、方法、硬件、限制、可复用点及与 SEAL 差异。只有摘要时标记“未全文阅读”。先写 plan：假设、对照组、代码白名单、正确性/性能/质量门、样本/统计方法、超时/OOM/回退预案和产物清单。HF 候选优先 Triadic/GDN 同架构或可严格证明的 E=1 特例；审查结构、权重映射、tokenizer、许可、checkpoint 可得性和 4GB 适配性。

**1 — Implement**  
一次只做最小必要改动；复用可靠 oracle，不重写参考算法。变更限于本轮白名单；加入逻辑单测、运行时断言、错误处理、日志、run_id/hash、退出码直捕及回滚。研究 A Graph/static-state、B selective fusion、C GEMV/weight layout/quantization，以及 census 揭示的新瓶颈/pluggable 方法；各方向独立假设和对照，禁止同时混改。量化前必须有非地板 checkpoint 的真实 GPU fused/two-pass 质量对照及预注册非劣性门。

**2 — Smoke**  
先 CPU/static tests，再最小 GPU Smoke。验证 import/compile、shape/dtype/stride、finite、logit/state/conv-history、指针稳定、无隐式 eager fallback、环境指纹和退出码。Smoke 不进入正式统计；未通过不得全量。

**3 — CA Code Audit**  
调用 CA 对真实 diff、测试与 Smoke 产物独立审核，输出 PASS/BLOCK/CONDITIONAL 及证据。  
**3.1** 有代码、数学、内存、指针、正确性或协议问题：回到 **1** 最小修复，再走 **2→3**；不得跳过 Smoke。只做有明确根因的有限修复；仍失败则 BLOCKED 并设计替代路线，不伪造 PASS。

**4 — Full Experiment**  
仅 CA PASS 后运行预注册全量矩阵。运行开始即并行启动 RM，监控 PID、START/END、OS 真实 exit code、日志、GPU/VRAM/温度、心跳、超时和 partial 状态；不得事后推断退出码。采用独立 reset+prefill 配对、AB/BA 随机顺序、独立样本和冻结统计脚本；profiler 与生产 TPOT 分开。RM 触发 abort 时停止该任务、保存 partial 和 abort_reason，不自动重跑/覆盖。GPU 可充分用于本项目，但服从资源护栏和预注册预算。

**5 — EA Result Audit**  
实验结束后交 EA 独立检查原始 JSON/日志/manifest/hash/统计代码。报告效应量、95% CI、p50/p95、配对结构、有效/无效样本、异常与局限；区分 correctness、kernel、runtime、TPOT、质量证据，不把局部提升写成系统收益。  
**5.1** 发现代码 bug、计量/样本污染、产物缺项或可修复实现错误，回到 **1**，重走 **2→3→4→5**。若只是负结果/假设被否定，不准为追求正收益改代码或删样本，应如实进入 6。

**6 — DA Deviation Audit**  
DA 独立审本轮是否遵守目标、授权、预注册、硬件/模型范围、统计和论文主张。  
**6.1** 若偏离主线、证据层级错误或问题需重定向，回到 **0** 重新调研/立题，保留旧结果并注明适用范围；通过则进入 7。

**7 — NP Next-Step Plan**  
NP 写下一轮 Goal：根据全部正/负/不确定结果决定继续、换方向、补证据或关闭分支；列出 Step 0 下载/全文阅读、代码白名单、Smoke、实验矩阵、统计、监视门、四项审计及各结果分支。完成后自动开始下一轮 **0**，不等待逐项审批。

## 必须持续覆盖的研究任务

- 按 Phase II A→B→C 优先级推进；新证据要求改序时由 DA 说明原因。
- **T4**：不覆盖 E17，审查原始样本和统计协议；按预注册规则做独立配对增强/CI，最多有限扩样，禁止 p-hacking。
- **质量评测解冻**：在非地板、真实 GPU 路径比较 fused/two-pass/reference；运行适合 4GB 的 LAMBADA、RULER、WikiText/长上下文子集，报告样本、CI 和协议边界。NLL 非地板不等于非劣性。
- **HF 泛化**：自主筛选多个同架构候选；逐个审 architecture/config、权重 key/shape、tokenizer、license、内存、GPU correctness、bottleneck census。区分兼容性通过与瓶颈复制通过。
- **新瓶颈/即插即用**：主动查找 E14/E15 未覆盖项；每个候选先提出可证伪机制，再做最小实验。正、负、无效、不确定结果都要有下一步。

## ACL-READY 标准与停止规则

贡献/新颖性经全文相关工作核查；核心实现正确；独立配对系统评测和质量证据充分；泛化主张有相应 census；claims 可追溯至原始 artifacts；复现说明完整；五个 agents 全链审计；论文经模拟审稿修订，方可标记 **ACL-READY**（不代表录用）。此前持续迭代并生成下一轮 Goal。仅在硬件/环境安全、许可/数据合法性、资源耗尽、无法修复的正确性阻塞，或所有有限可证伪路线完成且 DA/NP 论证无可行方向时，才能 BLOCKED/CLOSED，并附证据和恢复条件。不得无限空转，也不得因一次负结果提前结束。

**首个动作：立即执行 Step 0，核对最新仓库/证据/授权，下载并全文阅读本轮所需资料，输出本轮计划，再进入 Step 1。**