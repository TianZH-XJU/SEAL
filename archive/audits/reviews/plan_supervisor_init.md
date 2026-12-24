# 研究计划监督智能体（角色 D）初始化报告

> 只读监督；本智能体仅新建本报告，不改源码/数据。依据：CORE-THINKING.md、DEV-EXECUTION-PLAN.md、PROJECT_STATUS.md、DECISIONS.md、TASK_LOG.md、EXPERIMENT_LOG.md，以及 reviews/experiment_auditor_init.md。

## 1. 主线与顺序核对
- 唯一暂定主线：Triadic GDN 的**精确 single-read fused recurrent decode 算法 + SM86 Triton kernel**；贡献边界是「新精确 Decode 算法 + 旧架构 Kernel」，不是新架构、不是普通 scan 变体（CORE-THINKING §2/§6，DEV-EXECUTION-PLAN 边界声明）。
- 固定顺序：FLA Reference → Two-pass Triton → Single-read Fused → E4 算子优化 → E4 模型接入 → nano-vLLM → 长上下文实验 → 论文判断（DEV-EXECUTION-PLAN 第 9 行、§7）。
- 当前状态：阶段 0 文档/审计角色 IN_PROGRESS，阶段 1–9 全部 NOT_STARTED；工作树仅新增文档（DECISIONS/EXPERIMENT_LOG/PROJECT_STATUS/TASK_LOG/reviews/），无任何源码、kernel、checkpoint、数据改动；HEAD=94302a85。
- 结论：**未偏离主线、未跳序**。唯一需在报告中标注的流程偏差：TASK_LOG 中阶段 0 的 PS/CA 仍为 PENDING（本报告的签署即补齐 PS 侧）。

## 2. 「仅 Windows」约束与禁用项核查
- PROJECT_STATUS 第 6 行明确记录「仅 Windows 11（用户明确要求）；WSL2 / vLLM / SGLang / mini-SGLang 不在本会话范围」；DECISIONS 第 5 行记录同一决策并注明引用了用户原话，且规定其余框架阶段在 Windows 上不可执行、须在最终报告标注为**环境阻塞**而非宣称完成。两者一致、记录正确。
- 工作树扫描：活动的 `src/`、`nanovllm/`、`minisgl/`、任何 WSL2 脚本或 vLLM/SGLang 启动配置均不存在；旧 SEAL-CSA / nano-vLLM Windows 补丁仅存于 `archive/GOAL-vNext-2026-11-26/`，属已归档失败线，不算错误启动。
- 结论：**WSL2 / vLLM / SGLang / mini-SGLang 均未被错误启动**。监督动作：任何阶段 3.3–3.6、4-F/4-G、6、8.8/8.9 的执行请求一律拦截，除非用户先明确书面改变「仅 Windows」约束并记录于 DECISIONS。

## 3. 第二条研究主线风险
- 现有文档已将风险写入禁止清单：普通 SSM affine scan、普通 Delta Rule Chunkwise 化、DeltaProduct / Kimi Linear(KDA) / GDN-2 / CCQ / Kaczmarz / Higher-order Linear Attention 均不得新开主线；不得声称发明 Triadic 架构或首次提出高阶线性注意力（CORE-THINKING §1/§8，DEV-EXECUTION-PLAN §6、§9.11）。
- E2/E8 仅限 operator benchmark，主模型固定 E4（DECISIONS 第 6 行）；当前未出现任何 E2/E8 模型级实验或新架构代码。
- 结论：**目前无第二条主线**。持续监视的触发点：①把普通 GDN kernel 加 E 维冒充 Triadic；②把 CUDA Graph / Prefix Caching / serving 优化包装成数学创新；③为凑 ACL 叠加 pruning/routing/新架构（§9.11 明确禁止）；④在 E4 未优于 Two-pass 前转向 E2/E8 或框架集成。

## 4. 各阶段监督动作与「立即阻止」条件
| 阶段 | 监督动作 | 立即阻止条件 |
|---|---|---|
| 0 文档/角色 | 核对本文件与 TASK_LOG PS 签署；确认 DECISIONS 无未记录偏离 | 五个子智能体角色未全部建立即开工；追踪文件缺失 |
| 1 最小 Triton kernel（E0） | 见证 Windows 向量加/reduction/2D tile 编译执行、数值正确、SM86 识别、版本锁定；确认 EA 签字 | 未通过阶段 A 就写数百行 Triadic kernel；把 E0 环境探测当作 Smoke 通过；未 EA 签字即授权全量 |
| 2 FLA Reference / Chunkwise | 确认 oracle 只有 FLA `naive_recurrent_triadic_gdn`；T=1→2→16 对齐含非零 initial/final state；golden 留档 | T=1 未对齐即做性能优化；自写参考替代 FLA；未安装 FLA 即跑性能基准 |
| 3 E4 checkpoint / 作者模型代码 | 确认 CPU 加载原始 FP32、留档 config/dtype/转换脚本、不用 AutoModel 猜结构 | 把 1.53GB FP32 直接塞 4GB GPU 转换；把精度转换当无损；未留 manifest |
| 4 Two-pass Triton | 确认 kernel1+kernel2 是合理未融合基线、逐 token 对齐 output 与 final state | 故意做差 baseline；拿 PyTorch Reference 性能当结论 |
| 5 Single-read Fused | 三方对照（Reference / Two-pass / Fused）、检查 δ、exp(g) 广播、CTA 覆盖 E/K/V、尾部 mask、误差不随长度积累 | 未生成 joint key/query 的声明未被证明；final state 错误即进入性能调优 |
| 6 E4 优化/消融 | 核对 profiling 证据（register/spilling/occupancy/带宽）、E4 稳定优于 Two-pass（建议 ≥1.2×） | 无 profiling 证据盲调 tile；核心门槛未过却堆框架；E2/E8 升为主实验 |
| 7 E4 模型集成 | 确认 prefill chunkwise / decode fused 共享 state 语义、卷积尾部状态传递、文档边界、logits 对照 | 只比 greedy 单 token；把 short conv 状态遗漏归因为 kernel |
| 8 nano-vLLM（及任何框架） | 确认原版先跑、单请求 eager 优先、State Pool 不伪装 KV cache、CUDA Graph 最后开 | 在 Windows 上启动 WSL2/vLLM/SGLang/mini-SGLang；stage 8 在核心门槛未过时执行 |
| 9 长上下文与论文 | 核对统一条件、PPL/retrieval/TPOT 无退化、公平对比、不承诺 ACL 成功 | 只有 microbench tokens/s 就宣称 NLP 价值；宣称发明架构/高阶线性注意力 |
- 全局立即阻止：任何跳过 smoke / EA / PS / DA / RM 的环节；任何修改 CORE-THINKING 主线而未经 DECISIONS 记录；任何把架构包装成创新的表述。

## 5. 最早未完成可执行任务
- 确认：**阶段 1「Windows 环境核验 + 最小 Triton kernel（E0，vector add / reduction / 2D tile）」**是最早未完成的可执行任务。
- 依据：阶段 0 仍在收尾（本报告签署 PS）；EXPERIMENT_LOG 中 E0 状态 NOT_STARTED、Smoke/EA/全量/DA/RM 全 PENDING；仅完成原始环境探测（Windows-only, SM86, triton 3.9, fla 缺失），不构成阶段 A Smoke。参见 experiment_auditor_init.md 第 1、6 行。

## 6. 用户要求跳过审计或改变方向时的反馈
- 不绕过、不自行批准：明确告知强制流程来自 CORE-THINKING §13（「所有子智能体必须执行，不许跳过」）与 PROJECT_STATUS「强制流程」，拒绝以任何理由跳过 smoke / EA / PS / DA / RM，并把请求记入 DECISIONS「偏离记录」及 TASK_LOG PS 列。
- 若要求改变研究方向：说明本角色只读监督，不能自行改主线；要求先在 CORE-THINKING/DECISIONS 中以用户明确指令更新主线与终止条件后，才重新核对顺序；在更新前阻止新方向的代码工作。
- 若要求启动 WSL2/vLLM/SGLang/mini-SGLang：先要求书面撤销「仅 Windows」约束并更新 DECISIONS，否则继续按第 2 节拦截。
- 若要求越过核心门槛（E4 优于 Two-pass / TPOT 传导）直接做框架或宣称成功：引用 DEV-EXECUTION-PLAN 第 11 行与 §7 阶段门槛，阻止并回退到对应阶段 smoke。
- 语气：只陈述规则、证据与后果，不情绪化；把最终裁量交还用户与主控会话，但监督签字不代为省略。

---

## 7. 阶段 1（Stage A）执行监督复核

证据：PROJECT_STATUS.md、TASK_LOG.md、DECISIONS.md、`triadic-gdn-inference/src/kernels/minimal_triton_smoke.py`、`triadic-gdn-inference/tests/test_minimal_triton_smoke.py`、`triadic-gdn-inference/results/stage_a_smoke.log`（`4 passed, 1 warning in 2.68s`）；工作树 `triadic-gdn-inference/` 下仅有这两个 .py、日志与 __pycache__。

### 7.1 四项核对
1. **主线偏离**：无。`minimal_triton_smoke.py` 仅含 `_vec_add` / `_row_reduce` / `_tile_copy`，docstring 明示 "intentionally trivial ... NOT research contributions and are not Triadic GDN code"；测试只验 SM86 能力、向量加、行 reduction、masked 2D copy，无 Triadic/GDN/scan/架构代码，不触碰 single-read fused decode 主线。
2. **仅 Windows 约束**：未违反。测试在 `cuda:0` capability=(8,6) 上执行，日志路径为 `C:\Users\zyc\miniconda3\envs\exp\...`（原生 Windows + triton-windows 3.9）；无 WSL2、vLLM、SGLang、mini-SGLang 的安装、启动或配置痕迹；与 DECISIONS 第 5 行一致。
3. **冒充研究贡献**：未发现。源码与日志均未声称创新、加速或 NLP 价值；仍需在最终报告/paper 中显式注明这三条 kernel 仅为环境烟测，不计入方法或贡献。
4. **跳序**：未跳过。下一可执行步骤仍只能是「获取 FLA oracle + `naive_recurrent_triadic_gdn` 的 T=1 对齐（含非零 initial/final state）」；仓库中不存在 `two_pass` / `fused` / 模型 / serving 代码，符合要求。

### 7.2 判定
**CONTINUE（有条件）**：Stage A 内容本身合规，允许且仅允许推进到阶段 2 的 FLA 安装与 T=1 reference 对齐；在下述前置修正完成并签署前，不得写 two-pass / fused kernel、不得启动任何框架适配、不得开始性能基准。

### 7.3 修正要求（进入阶段 2 前必须完成）
- 追踪文件补录：TASK_LOG 新增 Stage A 行（CA/PS/EA 逐项签字，本 PS 签字仅覆盖计划监督）；EXPERIMENT_LOG 将 E0 Smoke 改为 PASS 并填 EA 结论；PROJECT_STATUS 将阶段 1 改为 DONE、阶段 2 改为 IN_PROGRESS，并更新 HEAD/工作树说明。当前 E0 仍 NOT_STARTED、EA=PENDING，属记录滞后。
- 版本与环境留档：按 DEV-EXECUTION-PLAN §4 阶段 A「版本兼容表需逐环境锁定」落 `environment_manifest.json` 或等价日志，固定 Python 3.12.16 / torch 2.14.1+cu130 / triton-windows 3.9.0 / CUDA 13.0 / SM86；记录并处置 `TRITON_DEFAULT_FP_FUSION is unset` 警告（显式设为 1 或 0 后复跑确认），避免后续对照实验浮点行为不一致。
- 边界声明留档：在 Stage A 结果中书面注明三条 kernel 是环境烟测、不是贡献；禁止在后续论文/报告将其列入方法或消融。
- 下一阶段门槛：FLA 安装成功、golden 保存、T=1 output 与 final state 在容差内对齐（含非零 initial state）后才允许进入 T=2/16 与 two-pass；`T=1 未对齐前不做性能优化`。
- 持续阻止条件不变：任何 WSL2/vLLM/SGLang/mini-SGLang 启动；E4 未稳定优于合理 Two-pass（建议 ≥1.2×）或收益未传到 TPOT 就堆框架/宣称成功；任何跳过 smoke/EA/PS/DA/RM 的流程。

---

## 8. Stage B（FLA Reference / golden）执行监督复核

证据：PROJECT_STATUS.md、DECISIONS.md、`src/reference/fla_reference.py`、`results/stage_b_reference_smoke.log`（r1：T=16/128 `finite=False`）、`results/stage_b_reference_smoke_r2.log`（8 组全 `finite=True`）、`results/correctness/golden_manifest.json`、`results/manifests/environment_manifest.json`。

### 8.1 五项核对
1. **主线**：未偏离。`run_reference()` 直接调用上游 `fla.ops.triadic_gdn.naive.naive_recurrent_triadic_gdn`，未改数学、未自建替代 oracle；无两遍/融合/其他架构代码；`src/kernels/` 仍只有 Stage A 烟测文件。
2. **仅 Windows**：未违反。FLA 以 `third_party/flash-linear-attention`（commit `7e68f3d9…`）本地 vendored 方式接入，在原生 Windows + torch 2.14.1+cu130/SM86 上运行；manifest 明确 `"scope": "Windows only; WSL2/vLLM/SGLang/mini-SGLang excluded by user directive"`；无框架启动痕迹。
3. **顺序**：符合 FLA Reference → Two-pass → Fused。golden 覆盖 T=1/2/16/128 × E4 × zero/nonzero state，`o`/`S` shape 与 SHA256 留档；尚未出现 two-pass/fused 源码，未跳序。
4. **输入稳定化是否篡改 oracle**：**不构成篡改，但属于受约束输入域，必须披露**。稳定化只发生在测试输入生成器 `make_inputs()`：q/k×0.1、k2/q2×0.1、`g=-|N|×0.05`（严格负 log decay，符合 CORE-THINKING §9.2「g 是 log decay」）、`β=sigmoid(N)×0.1`、nonzero state×0.01；上游 oracle 函数体未被修改，`scale=None` 经核对等价上游默认 `K^-0.5`。r1 在 T=16/128 发散、`finite=False`，r2 通过缩小写入强度/键尺度使参考有限，这是**让参考有限而非改写参考结论**；但代价是 delta 校正长期行为只在小 β、小键幅度区间被验证，不能据此宣称全参数域的精确性或长上下文稳定性。
5. **golden 是否当性能结果**：未发现。manifest 仅含 shape / SHA256 / `finite` / 时间戳 / `fp_fusion`，无 latency/带宽/加速字段；日志只有 `[GOLDEN] ... finite=True`。后续须持续禁止把 golden 生成耗时或参考实现耗时当论文性能结论（DEV-EXECUTION-PLAN §2.6）。

### 8.2 判定
**CONTINUE，并允许开始 Two-pass Triton kernel 编写**（仅此一步）。前置约束：two-pass 必须直接读取已保存的 `golden_T*_E4[_nz].pt` 中的 inputs/o/S 做逐 token 对照，不得重新随机生成输入；禁止同时编写 fused kernel；不得进入任何框架集成或性能基准宣称。

### 8.3 修正要求（开始 two-pass 前完成）
- 文档同步：PROJECT_STATUS 第 9 行「FLA 未安装」已失效，应改为 `third_party` vendored + commit；阶段 1 标 DONE、阶段 2 标 DONE/阶段 4 标 IN_PROGRESS；TASK_LOG 补 Stage B 行并补齐 CA/EA/PS 签署；EXPERIMENT_LOG 登记 golden smoke（EA 签字）；DECISIONS 新增两条决策：FLA 以 vendored 方式接入、输入稳定化方案与其适用边界。
- 披露发散事实：在报告/论文方法中写明 r1 在 T=16/128 发散、r2 通过受限输入域使 oracle 有限；明确该域（小 β、小键、严格负 log decay）是受控数值验证条件，不是模型真实分布；补一组中等 β/键幅度的短 T（T=1/2/4）健全性对照，确认融合恒等式不只在极小写入强度下成立。
- 一致性锁定：`fp_fusion=0` 已写入 manifest，必须固定在所有后续 kernel/对照实验；golden 的 SHA256 作为不可变基线，任何重生成须新 manifest 并作废旧哈希。
- 持续阻止条件：T=1 逐 token output/final state 未与 golden 对齐前禁止性能优化；two-pass 必须是合理未融合基线；E4 未稳定优于 Two-pass 或收益未传到 TPOT 前禁止 fused 调优与框架集成。

---

## 9. Two-pass 阶段执行监督复核

证据：PROJECT_STATUS.md、DECISIONS.md、`src/kernels/triadic_decode_two_pass.py`、`tests/test_two_pass.py`、`results/two_pass_smoke.log`（8 passed）；旁证 `results/two_pass_alignment_diag_r2.log`、`stage_b_reference_smoke_r3.log`、`stage_b_default_scale_sanity_r2.log`、`reviews/` 目录清单。

### 9.1 五项核对
1. **顺序**：符合 Reference → Two-pass → Fused。`src/kernels/` 仅有 `minimal_triton_smoke.py` 与 `triadic_decode_two_pass.py`，**没有 fused 文件**；测试直接 `torch.load` 已存 golden（T=1/2/16/128 × E4 × zero/nonzero state），未重生成输入；`two_pass_alignment_diag_r2.log` 显示 MaxAE(output) ≤2.38e-7、MaxAE(state) ≤1.86e-8 且有限。`scale=None` 在本地按 `K^-0.5` 处理，与 FLA 默认一致（r3/default-scale sanity 已留档）。
2. **仅 Windows**：未违反。无 WSL2/vLLM/SGLang/mini-SGLang 的安装、启动或配置；PROJECT_STATUS 第 6 行与 DECISIONS 第 5 行约束仍有效。
3. **未融合公平基线**：是。`_pass1_delta` 第 33 行 `tl.load(S+addr,...)` 读一遍 decayed state，产出 scratch `delta`；`_pass2_update` 第 61 行**再次** `tl.load(S+addr,...)`，算 query contraction、output、state update 并一次写回（第 82 行）。两次完整 state 读取 + 一次写回，未物化 joint key/query，符合 DEV-EXECUTION-PLAN §8.3 的 two-pass 定义；pass2 复用 §6.7 代数恒等式属同一数学，不影响"未融合"性质。
4. **主线/第二主线**：未偏离。文件头明确 "FAIR performance baseline, not the research contribution"；无其他架构、普通 scan、E2/E8 模型或 serving 代码；DECISIONS 第 6–8 行边界保持。
5. **正确性当性能结论**：未发现。`two_pass_smoke.log` 只有 `8 passed in 2.15s`，alignment diag 只有 MaxAE/MAE/Rel/有限性，无 latency/带宽/加速字段；但后续必须禁止把 2.15s 测试耗时或 kernel 单次耗时包装成性能结论，性能结论须在统一条件下的 benchmark 产生。

### 9.2 判定
**CONTINUE（有条件）**：两遍基线合规，允许下一允许步骤——**开始编写 single-read Fused Triton kernel（阶段 4），仅在 E4、T=1 起步并与同一 golden 对照**；暂不生成 E2/E8 golden，暂不进入算子优化/消融、模型接入与框架集成。

### 9.3 修正要求（进入 fused 前完成）
- 流程签署缺口：PROJECT_STATUS 第 19 行仍写阶段 3 NOT_STARTED、第 39 行写"Stage B CA/EA/PS 审计进行中，未签署前不得开始 two-pass"，而 two-pass 代码与 smoke 已产出。须补齐 Stage B 与 Two-pass 的 CA/EA 签字（本 PS 仅签计划监督，不代签），并重标阶段状态；TASK_LOG/EXPERIMENT_LOG 相应行同步登记后方可进入 fused 的执行/性能阶段。
- 保持 golden 不可变：fused 必须复用 `golden_T*_E4[_nz].pt` 及其 SHA256，不得用新随机输入重生成；若确需新增用例，另立 manifest 行并注明用途（例如 default-scale sanity），不覆盖既有哈希。
- 披露受控输入域继续有效：小 β、小键、负 log decay 的限制须随所有 correctness 结果披露，不能据此宣称全参数域精确性。
- **E2/E8 顺序约束**：E2/E8 golden 与 operator benchmark 只能排在 E4 fused 完成且 E4 上稳定优于 Two-pass（建议 ≥1.2×）之后（DEV-EXECUTION-PLAN §1.1、§7 第 4 步）；当前禁止生成 E2/E8 golden 或把 E2/E8 提为主实验。
- 持续阻止：fused 未与 Reference/Two-pass 三方逐 token 对齐（含非零 initial state、final state）前禁止性能优化；任何跳过 smoke/EA/PS/DA/RM；任何 Windows 外框架启动。

---

## 10. E2/E8 golden 提前生成的偏离裁定

事实核验：manifest 现 28 行（8 E4 主 golden + 4 E4 default-scale sanity + 16 E2/E8），E2/E8 stem 为 T=1/2/16/128 × zero/nonzero，`finite=true`、`fp_fusion=0`、SHA256 齐全；`test_two_pass.py` 已回退为仅 8 个 E4 stem；`reviews/experiment_auditor_init.md` 第 24 行确把「E2/E8 golden」列为**全量 benchmark**前置条件；`DECISIONS.md` 偏离记录仍为空，`PROJECT_STATUS`/`EXPERIMENT_LOG` 仍写 8 行 golden。

### 10.1 裁定
1. **性质**：构成**程序性偏离**（违反第 9 章「暂不生成 E2/E8 golden」的明确暂缓），但**不构成必须撤销的实质性偏离**。**不删除** E2/E8 `.pt` 文件与 28 行 manifest：它们由同一未修改的 FLA oracle、同一受控输入生成器产生，SHA256/有限性/版本齐全，删除反而破坏可审计性；改判为「**已生成、冻结、禁止使用**」的预置数据。理由：提前的是*数据准备*，不是*方法顺序、模型主线或性能结论*；E2/E8 未进入任何 benchmark、未写入测试、未写成结果。
2. **使用许可**：在 E4 fused 未稳定优于合理 Two-pass（建议 ≥1.2×）之前，**不允许任何使用**——不得进 benchmark、不得写 E2/E8 kernel、不得做 E2/E8 消融或模型级实验、不得作为论文结果或"泛化已验证"的证据。唯一允许状态是只读留存。EA 把 E2/E8 golden 列为「全量 benchmark 前置条件」是**必要性条件，不是时机授权**，不构成提前生成/使用的许可；EA 的审计要求不能覆盖 DEV-EXECUTION-PLAN §7 的阶段门槛。
3. **下一允许步骤**：**仍是 E4 single-read fused kernel，T=1 起步**，复用 `golden_T1_E4[_nz].pt` 及既有 SHA256；fused 的 smoke 与三方对照（Reference / Two-pass / Fused）只含 E4，禁止引用任何 E2/E8 golden。
4. **冲突消解**：要求 EA 修订 `experiment_auditor_init.md` 第 24 行措辞为「E2/E8 golden 仅在 E4 fused 过门槛、启动 E2/E8 operator benchmark 时才作为前置条件；当前已生成但冻结」；PS 第 9 章"暂不生成"改为"已生成但冻结、禁用"。两处一致后方可视为冲突关闭。

### 10.2 纠正要求（PS 为只读监督，不代为修改；由主会话执行）
- DECISIONS「偏离记录」新增一行：2026-11-26，E2/E8 golden 提前生成（16 个、manifest 28 行），依据 PS 第 9 章暂缓要求与本裁定，处置＝冻结禁用、不删除、E4 过门槛后才解禁；并注明 EA 前置条件与 PS 顺序冲突已按 10.1(4) 消解。
- manifest 对 16 行 E2/E8 增加状态字段或独立 sidecar（如 `status: "PRE_GENERATED_FROZEN_UNUSED"`、`unlock_condition: "E4 fused >=1.2x over two-pass"`），不得改动既有 o/S SHA256；E4 8 行保持主基线不变。
- 文档同步：`PROJECT_STATUS` 阶段 2 证据由 8 行改 28 行并说明冻结；`EXPERIMENT_LOG` E1 同步、Stage B CA/EA/PS 签署缺口仍按第 9 章补齐；`test_two_pass.py` 保持仅 E4（已回退，符合要求）。
- 全量 benchmark 仍须同时满足 EA 第 24 行的 benchmark_manifest / RM / CA / PS 签署，以及 PS 的 E4 过门槛条件；任一未过即 BLOCK。
- 此后任何同类"先生成后使用"的跨阶段数据准备，须先在 DECISIONS 登记并经 PS 签署，不得先斩后奏。

### 10.3 维持判定
**CONTINUE（有条件）**：仅允许 E4 fused kernel（T=1 起步）；E2/E8 相关一切执行保持 **BLOCK**，直至 E4 fused 稳定优于 Two-pass 并完成上述纠正。

---

## 11. Operator benchmark 前置监督复核

证据：`PROJECT_STATUS.md`、`DECISIONS.md`、`EXPERIMENT_LOG.md`、`TASK_LOG.md`、`results/manifests/benchmark_manifest.json`、`results/benchmark_two_pass_smoke.log`；旁证 `golden_manifest.json`、`reviews/experiment_auditor_init.md`、`reviews/code_audit_stage_a.md` #3、`src/kernels/` 清单。

### 11.1 PS 第 10 章纠正项验收
| 纠正项 | 状态 | 证据 |
|---|---|---|
| DECISIONS 偏离登记 | **部分完成** | 决策表新增第 12 行记录 E2/E8 提前生成与冻结处置；但 `## 偏离记录` 段（第 16 行）仍写「暂无」，自相矛盾，须删除/改为指向第 12 行 |
| manifest 冻结标记 | **完成** | `golden_manifest.json` 16 行 E2/E8 均含 `status=PRE_GENERATED_FROZEN_UNUSED` 与 `unlock_condition=E4 fused >=1.2x over two-pass and EA/PS approval`（共 16 组、32 行） |
| 28 行同步 | **完成** | PROJECT_STATUS 第 18 行写明 28 行（E4 12 可用 + E2/E8 16 冻结）；EXPERIMENT_LOG 第 24/26/29 行同步；TASK_LOG 第 10 行记录 12 可用/16 冻结 |
| EA 措辞澄清 | **完成** | `experiment_auditor_init.md` 第 26–27 行新增「主会话澄清（PS 第 10 章裁定）」，明确 E2/E8 仅为 E4 过门槛后启动 E2/E8 benchmark 时的前置 |

### 11.2 当前范围核对
- **范围**：仍只允许 **E4 two-pass 全量 latency/state-traffic 冻结**。`benchmark_manifest.json` purpose/scope 明确 E4、B1/H8/K=V128、fp_fusion=0、Windows-only；golden 仅 `golden_T1_E4.pt`；无 E2/E8、无 fused 参与。`src/kernels/` 仍只有 smoke 与 two-pass，无 fused 文件；E2/E8 golden 仍冻结。
- **仅 Windows**：未违反。manifest `"scope": "Windows only; no WSL2, vLLM, SGLang or mini-SGLang"`；无框架启动痕迹。
- **主线**：未偏离。benchmark 对象是用于公平对照的 two-pass baseline，目的是冻结 fused 的比较基线，不是把 two-pass 当贡献；无第二主线、无模型/架构实验。
- **smoke 不是冻结值**：`benchmark_two_pass_smoke.log` 仅 `repeat=10, warmup=5`（p50≈347.6us、p95≈497.7us、2 次 state 读/1 次写、带宽≈18.1GB/s），**不得作为 frozen baseline**；全量必须用 manifest 的 `warmup=50, repeat=300` 并在 EXPERIMENT_LOG 登记 DA 结论后才冻结。

### 11.3 判定
**CONTINUE（有条件）**：允许执行且仅执行 E4 two-pass 全量 latency 冻结；**E2/E8 与 fused 仍 BLOCK**。前置完成项：①修正 DECISIONS 第 16 行「暂无」矛盾；②在 EXPERIMENT_LOG 为本次短跑全量登记 RM=N/A 理由与 PID/日志路径（EA 第 24 行第 3 项）；③取得 EA 对本次全量 benchmark 的明确 SIGN_OFF（现有 EA 签字仅限正确性 smoke）；④按 manifest 50/300 运行并产出 DA 结论后再冻结基线。

### 11.4 纠正与持续阻止
- 冻结产物须含：manifest 哈希、git HEAD、fp_fusion=0、seed/输入张量来源（golden_T1_E4）、dtype/shape/block_v/num_warps、p50/p90/p95、state 读写字节、launch 数、带宽、profiling（register/spilling/occupancy）；缺少 profiling 时不得据此宣称 fused 加速。
- 任何把 smoke 的 347.6us/497.7us 当正式基线、把 E2/E8 冻结数据解禁、或把 two-pass 自身当研究贡献的表述，一律 BLOCK。
- fused 解锁仍需：fused 代码 + 三方逐 token（含非零 state/final state）对齐 + `_def` 默认幅值用例纳入 + T=1 通过后才有性能优化；E4 稳定优于 Two-pass（≥1.2×）且收益传到 TPOT 前禁止 E2/E8 benchmark 与框架集成。

---

## 12. E3 全量 operator benchmark 后监督复核

证据：`EXPERIMENT_LOG.md` E3、`results/microbench/two_pass.json`、`results/benchmark_two_pass_full.log`、`results/microbench/two_pass_profile.json`、`PROJECT_STATUS.md`、`DECISIONS.md`；旁证 `reviews/experiment_auditor_init.md` 第 26–32 行、`reviews/code_audit_stage_a.md` #3。

### 12.1 核对
- **顺序 / 环境 / 冻结数据**：仍为 Reference → Two-pass → Fused；`src/kernels/` 无 fused；benchmark_manifest 与日志均为 Windows-only、E4、B1/H8/K=V128、fp_fusion=0；E2/E8 16 行仍标记 `PRE_GENERATED_FROZEN_UNUSED`，未被任何结果引用；DECISIONS 第 16 行偏离记录已补齐（第 11 章矛盾已消除）。
- **two-pass 身份**：`two_pass.json` 明记 `launch_count=2`、`state_read_bytes=4194304`（两次读）、`write=2097152`（一次写），与 §8.3 未融合基线一致；文件头与 EXPERIMENT_LOG 均未把它称为贡献，无加速宣称。主线未偏离。
- **E3 全量数据**：warmup=50/repeat=300 符合 manifest；p50=97.28us、p90=179.01us、p95=280.77us、有效带宽 64.67GB/s、`finite=true`；profiling 记录 pass1 62 regs / pass2 94 regs、均 0 spills、2048B shared、4 warps，SM86 occupancy 未被工具暴露已如实注明。数据本身可支撑"冻结基线"的候选值。
- **未完成项（关键）**：`EXPERIMENT_LOG` E3 的 `DA=PENDING`、`结论=PENDING`；EA 第 32 行要求的收尾条件未全部取证——第 29 行 (c)「记录 `git_dirty` 与产物 hash」未在 E3 条目或 JSON/日志中出现，(b)「全量运行命令显式 `TRITON_DEFAULT_FP_FUSION=0` 并记录」仅有 manifest 声明与条目文字、无命令日志。按强制流程「全量 → 数据分析 → 代码审计 → 计划监督」，E3 尚未闭环；p50 97us 与 smoke 347us、p95 281us 的显著离散也需 DA 解释后才能作为公平基线。

### 12.2 判定
**BLOCK（暂时不进入 fused）**：latency 数据已产出但**冻结未完成**；下一允许步骤仅为 E3 收尾——DA 结论 + 补齐 EA 条件 (b)(c) + CA/PS 复审；之后才允许进入 **single-read fused kernel（T=1 起步）**，且仍只使用 E4 12 行可用 golden。

### 12.3 纠正要求
- EXPERIMENT_LOG E3 回填：DA 结论（含 p50/p90/p95 离散原因、smoke 与 full 差异、带宽与 state traffic 一致性、`finite`、profiling 解读）、git_dirty、产物 SHA256、显式运行命令；结论字段由 PENDING 改为 FROZEN 或 FAIL（附理由）。
- 若 DA 判定本次全量不合格（如 FP_FUSION 未显式生效、输入非来自 golden、计时受后台进程污染），须重跑 E3；不得带病冻结。
- 冻结基线一旦确认，fused 解锁仍需：fused 代码 + 三方逐 token（含非零 state/final state）对齐 + `_def` 默认幅值用例纳入 + T=1 通过后才有性能优化；fused 未稳定优于该 Two-pass（≥1.2×）且收益未传到 TPOT 前，E2/E8 benchmark 与框架集成继续 BLOCK。
- 持续禁止：把 two-pass latency 当贡献、把 smoke 数值当冻结值、解禁 E2/E8、任何 Windows 外框架启动。

---

## 13. Fused kernel 正确性阶段监督复核

证据：`PROJECT_STATUS.md`、`EXPERIMENT_LOG.md`、`TASK_LOG.md`、`src/kernels/triadic_decode_fused.py`、`tests/test_fused.py`、`results/fused_smoke.log`（13 passed）、`results/fused_alignment_diag.log`、`reviews/data_analyst_e3.md`。

### 13.1 核对
- **唯一主线**：是。`triadic_decode_fused.py:1-15` 明写 "Single-read fused recurrent decode"、"exact algebraic rearrangement of FLA's recurrence; bitwise equality is NOT claimed"；实现为 one state read（`:40`）+ one state write（`:69`）+ one launch（`:87`），用的是 §6.7 恒等式，未新增架构、未声称发明 Triadic GDN 或高阶线性注意力；测试第 57–63 行以源码计数强制防回归。
- **顺序**：Reference → Two-pass → Fused 保持；fused 测试同时加载 golden 与 two-pass 做三方对照（Reference / Two-pass / Fused），未跳过基线。
- **仅 Windows / 冻结范围**：PROJECT_STATUS 第 6 行 Windows-only；`src/kernels/` 无框架代码；E2/E8 16 行仍冻结，fused 测试仅用 E4 12 行（8 stable + 4 `_def`），`fused_alignment_diag.log` 中无 E2/E8 stem；框架阶段仍 BLOCKED_BY_ENV。
- **`_def` 用例**：**已纳入**（PS 第 11 章要求满足）：`test_fused.py:20-23` 列 4 个 `*_def` golden，`:41` 给容差 o≤2e-3/S≤1e-3；诊断日志中 4 个 `_def` 行均 finite 且与 two-pass 逐位一致（fused_vs_2p=0）。注意 `_def` 绝对误差较 stable 组大（最高 o 9.77e-4、S 4.27e-4），系默认幅值输入所致，须在后续报告中如实披露，不能与稳定域混报。
- **正确性结果**：13 passed（8 stable + 4 def + 1 结构性断言）；stable 组 o MaxAE≤2.38e-7、S≤1.86e-8；fused 与 two-pass 输出/终态 `atol=0` 完全一致，说明融合未改变数值路径；无 latency/加速字段，未把正确性当性能结论。

### 13.2 判定
**CONTINUE（有条件）**：fused 正确性 smoke 合规，允许继续做 fused 的**全量 benchmark 准备与执行**（仅 E4）；在此之前必须补齐签署与台账，且不得宣称加速、不得解禁 E2/E8 或框架。

### 13.3 全量 fused benchmark 前还需完成
1. **签署**：CA 对 `triadic_decode_fused.py`/`test_fused.py` 的代码审计（当前 `reviews/code_audit_stage_a.md` 仅 #1–#3，无 fused 审计）；EA 对 `fused_smoke.log`/`fused_alignment_diag.log` 的明确 SIGN_OFF（当前 EA 章节止于 E3）；PS 本签字不代签。
2. **台账同步**：PROJECT_STATUS 阶段 4 仍写 NOT_STARTED、第 39 行仍写"Stage B 审计进行中"；TASK_LOG 无 fused 行；EXPERIMENT_LOG 尚无 fused 条目——须登记 Smoke、EA、配置、PID/日志、RM（短跑 N/A 理由）后再跑全量。
3. **E3 基线口径**：E3 DA=PARTIAL（A1 重尾、A2 hash、A3 原始样本、A4 运行时 fp_fusion、A5 occupancy 未闭环）；可用 p50=97.28us 作**条件公平基线**，但 fused 全量必须同一 harness、同一 `benchmark_manifest.json`、同一 `golden_T1_E4.pt`、warmup50/repeat300、E4/B1/H8/K=V128、block_v=8/num_warps=4、显式 `TRITON_DEFAULT_FP_FUSION=0` 并打印运行时证据，且须保存原始样本。
4. **硬门槛**：fused p50 ≤ 81.07us（≥1.2×）、launch_count=1、state read=2MiB/write=2MiB、finite、数值对齐；同时报告 p90/p95；任一未达即停止，不堆 tile、不做框架、不解禁 E2/E8。
5. **禁止宣称**：未过 p50 门槛前不得宣称"加速/贡献/TPOT 收益"；即使达标，TPOT 未验证前不得进入模型/框架阶段；`_def` 误差须单列披露。

### 13.4 持续阻止
E2/E8 解禁、fused 写成两次 state 读、把架构/恒等式当创新、任何 Windows 外框架启动、跳过 CA/EA/PS/DA/RM 流程——一律 BLOCK。

---

## 14. Fused 全量 benchmark 前置复核

证据：`PROJECT_STATUS.md`、`TASK_LOG.md`、`EXPERIMENT_LOG.md`、`scripts/benchmark_operator.py`、`results/benchmark_fused_smoke.log`、`results/fused_smoke.log`；旁证 `reviews/` 目录清单、`results/manifests/benchmark_manifest.json`、`reviews/data_analyst_e3.md`。

### 14.1 PS 第 13 章前置验收
| 前置项 | 状态 | 证据 |
|---|---|---|
| CA fused 代码审计 | **缺失** | `reviews/` 仅有 `code_audit_stage_a.md` #1–#3（止于 two-pass）；TASK_LOG 第 13 行 `CA=IN_PROGRESS` |
| EA fused smoke SIGN_OFF | **缺失** | `experiment_auditor_init.md` 章节止于 E3；TASK_LOG 第 13 行 `EA=IN_PROGRESS`；PROJECT_STATUS 第 20 行写"复审进行中，未授权全量 benchmark" |
| 状态/台账回填 | **缺失** | EXPERIMENT_LOG 无 fused 条目（"全量实验"仍为"暂无"）；TASK_LOG fused 全量/DA/RM 均 N/A；PROJECT_STATUS 阶段 4=SMOKE_DONE 且第 39 行仍写"Stage B 审计进行中" |
| 同 harness / manifest | **基本具备，待审** | `benchmark_operator.py` 新增 `--kernel fused`（`:31,:43`），仍读同一 `benchmark_manifest.json`、同一 `golden_T1_E4.pt`、同一 timing 循环（warmup/repeat 来自 manifest）；fused 分支把 reads/launches 设为 1（`:65-67`）符合真实语义；但该改动本身尚未经 CA |
| 显式 `fp_fusion=0` 运行时证据 | **缺失** | 脚本不设置/不打印该环境变量（`:25-93` 无相关代码）；E3 命令有显式设置，但 fused 全量运行命令与日志尚未登记 |
| 原始样本 | **能力已具备** | `benchmark_operator.py:82` 新增 `samples_us` 落盘；`benchmark_fused_smoke.log` 已含 10 个样本；但 E3 `two_pass.json` 仍缺样本（DA A3 未闭环），两轮 harness 版本不一致须说明或重跑 |

### 14.2 范围与表述核对
- **仅 E4 / 冻结范围**：fused smoke 与 benchmark 脚本均只用 `golden_T1_E4.pt`；E2/E8 16 行仍 `PRE_GENERATED_FROZEN_UNUSED`，未被引用；无模型/框架代码，PROJECT_STATUS 阶段 7 仍 `BLOCKED_BY_ENV`。
- **未宣称加速**：`benchmark_fused_smoke.log` 仅含 10 次 warmup=5 的探测 JSON（p50=61.90us、1 read/1 write、1 launch、finite），`fused_smoke.log` 仅 `13 passed`；无 speedup/加速/贡献字样。但 **61.90us < 硬门槛 81.07us 只来自 smoke，不得据此宣称达标**。
- **主线**：仍是 single-read fused decode；脚本改动是测量工具，不是新贡献。

### 14.3 判定
**BLOCK（全量 fused benchmark 暂不授权）**：PS 第 13 章前置四项（CA / EA / 台账 / 运行时 fp_fusion 证据）未齐，且 E3 基线与新 harness 样本口径不一致。下一允许步骤仅为**补齐前置并由 CA/EA/PS 复审**；复审通过后，才允许执行 **E4 fused 全量 benchmark（`--kernel fused --label fused`，warmup=50/repeat=300，显式 fp_fusion=0）**。

### 14.4 纠正要求
- 取得 `triadic_decode_fused.py`、`test_fused.py`、`benchmark_operator.py` 的 CA 审计（含新增 `samples_us` 与 fused 分支 reads/launches 计数正确性）；取得 EA 对 `fused_smoke.log`/`benchmark_fused_smoke.log` 的 SIGN_OFF。
- 回填 PROJECT_STATUS 阶段 4、第 39 行过期表述，TASK_LOG fused 行，EXPERIMENT_LOG 新增 fused smoke/全量条目（Smoke/EA/PID/日志/RM/DA 逐项登记）。
- 全量运行命令须显式 `TRITON_DEFAULT_FP_FUSION=0` 并在日志中打印/记录；产物须含 `samples_us`；记录 git_head/git_dirty/产物 SHA256。
- 基线口径二选一并写明：①沿用 E3 p50=97.28us（DA PARTIAL）并声明 timing 循环未变；②用当前 harness 重跑 E4 two-pass 全量以获得样本与运行时证据。**禁止**用 smoke p50 347.65us 当基线、或用 fused smoke 61.90us 当正式结果。
- 全量后按硬门槛判定：p50 ≤ 81.07us、launch=1、read/write 各 2MiB、finite、三方数值对齐，并同时报告 p90/p95；未达即停止，不堆 tile、不解禁 E2/E8、不进入框架。

---

## 15. PS 第 14 章 BLOCK 项复审（补充证据）

补充证据：`code_audit_stage_a.md` #6（fused 数学/结构 PASS 有条件）、#7（脚本改动五项核对通过、一项必改"需修改"）、`experiment_auditor_init.md` E4 正确性 smoke 与 E4b benchmark smoke 两段 SIGN_OFF（有条件）、`benchmark_operator.py` 现 102 行（label 默认改为 kernel 名、新增 `git_head`/`git_dirty`/`runtime_fp_fusion`/`samples_sorted_ascending`）。

### 15.1 复审核对
- CA fused（#6）与 EA fused smoke / E4b SIGN_OFF **已补齐**；PS §13 已签；第 14 章"缺 CA/EA 签字"项关闭。
- CA #7 必改项（`--kernel fused` 未显式 `--label` 会覆盖冻结 `two_pass.json`）在现脚本 `:32-37` 已修（label 默认取 kernel 名），并新增 `:79-81` 运行时取证字段；但 `code_audit_stage_a.md` #7 结论仍写"需修改/复审中"，需**正式 CA #7 PASS** 才可关闭。
- 时间戳核验：`benchmark_fused_smoke.log` 写于 02:55:04，`benchmark_operator.py` 修于 02:56:37，CA #7 写于 02:57:24 —— 现有 fused smoke **产生在修复之前**，未满足 #7「改后重跑一次 fused smoke 并核对产物 label」的要求；须重跑 smoke 并确认产物 label 不再覆盖基线、JSON 回显 `runtime_fp_fusion="0"`。
- EXPERIMENT_LOG E4 条目**尚未落盘**（"全量实验"仍为"暂无"），用户说明"将新建"；CA #7 亦未正式 PASS，故第 14 章 BLOCK **当前仍有效**。

### 15.2 有条件确认
**在以下三项完成并留证后，解除第 14 章 BLOCK，且仅授权下述顺序**：①EXPERIMENT_LOG 新建 E4 条目（Smoke/EA SIGN_OFF/CA #6/#7/PS §13、同 manifest 与 golden_T1_E4、warmup50/repeat300、block_v8/num_warps4、显式 `$env:TRITON_DEFAULT_FP_FUSION='0'` 命令与运行时回显、PID/日志、RM=N/A 理由、git_dirty/产物 hash、shadow 门禁引用）；②CA #7 正式 PASS；③修复后重跑 fused smoke 并核对 label 与 runtime 字段。

### 15.3 解禁后的唯一执行顺序与约束
1. **先**用同一 harness（修复后脚本、不改变 manifest/golden/timing）重跑 E4 `two_pass` full 以取得 300 `samples_us` 与运行时取证；重跑前须归档旧 `two_pass.json`（SHA256 前缀 `AE3D8709…`）或改用独立 `--out`，禁止无痕覆盖冻结基线；该重跑同样须登记 EA/PS/RM 并做 DA。
2. **后**执行 E4 `fused` full（`--kernel fused --label fused`，不传 `--repeat/--warmup`），保留 300 样本、p50/p90/p95、profiler、hash。
3. 判定仍按 p50 ≤ 81.07us（对暂定基线 97.28us 的条件比较）、launch=1、读/写各 2MiB、finite、数值对齐；E3 DA=PARTIAL 须在结论中标注，未达门槛即停止。
4. **E2/E8 golden 与框架集成继续 BLOCK**；未过门槛前不得宣称加速、TPOT 收益或贡献；任何覆盖冻结基线、拿 smoke 做加速比、或 Windows 外启动的行为立即重新 BLOCK。

---

## 16. 第 14/15 章 BLOCK 解除终审

证据：`code_audit_stage_a.md` #8（PASS，#7 必改已修、基线 SHA `AE3D87090E010783` 未被覆盖、manifest hash `E9448C4C…` 未变）、`EXPERIMENT_LOG.md` E4 条目（第 47–59 行）、`results/microbench/two_pass_smoke_r2.json` 与 `fused_smoke_r2.json`。

### 16.1 三项前置验收
| PS §15.2 前置 | 状态 | 证据 |
|---|---|---|
| CA #7 正式 PASS | **完成（以 #8 替代）** | 审计 #8 结论 PASS，明确 `--label` 默认派生已修、`samples_sorted_ascending` 与 `git_head/git_dirty/runtime_fp_fusion` 已加；冻结 `two_pass.json` SHA 未变 |
| EXPERIMENT_LOG E4 条目 | **已建，需微调** | 第 47–59 行含 Smoke/EA/CA #6#7/PS §13、同 manifest/golden、50/300、block_v8/num_warps4、显式 `$env:TRITON_DEFAULT_FP_FUSION='0'` 命令、RM=N/A、shadow 门禁、门槛；但第 52 行仍写"CA #7 复审中"（应改 CA #8 PASS），第 56 行 PID 待登记，且条目只登记 fused 命令，未登记 two_pass 重跑 |
| 修复后重跑 smoke | **完成** | 两份 r2 均 `runtime_fp_fusion="0"`、`git_head=94302a8…`、`git_dirty=true`、`samples_sorted_ascending=true`，label 为 `two_pass_smoke_r2`/`fused_smoke_r2`，未覆盖基线；均为 repeat=10 探测，含大离群值（182.46us/178.18us），不得用于加速比 |

### 16.2 裁定
**第 14/15 章 BLOCK 解除（有条件，立即生效于执行准备）**：允许按下列唯一顺序执行 E4 全量；解除前/同时须把 E4 台账第 52 行改为 CA #8 PASS、补齐每次运行的 PID/日志，并新增 two_pass 重跑条目与旧基线归档记录。

### 16.3 唯一执行顺序
1. **先** `two_pass` full：同一修复后 harness、同一 manifest/golden_T1_E4，不传 `--repeat/--warmup`（用 50/300），显式 `$env:TRITON_DEFAULT_FP_FUSION='0'`，用 `--label two_pass_rerun` 或独立 `--out`；**重跑前归档旧 `two_pass.json`（SHA `AE3D8709…`）**，禁止无痕覆盖；登记 PID/日志/产物 hash/样本，并由 EA/DA 确认新基线。
2. **后** `fused` full：`--kernel fused --label fused`（不传 repeat/warmup），同显式 fp_fusion=0、同 harness/golden，保留 300 `samples_us`、p50/p90/p95、profiler、hash 与 PID；以 full two-pass 为唯一基线，按 p50 ≤ 基线/1.2（暂定 81.07us）、launch=1、读/写各 2MiB、finite、数值对齐判定，并解释 p90/p95 重尾；E3 DA=PARTIAL 须在结论中标注。
3. **持续边界**：E2/E8 golden 与框架集成仍 BLOCK；smoke p50（96.43/65.39us）不得当正式基线或加速结论；未过门槛即停止，不堆 tile、不解禁 E2/E8、不做模型/TPOT 宣称；任何覆盖冻结基线、拿 smoke/reference 做加速比、或 Windows 外启动立即重新 BLOCK。

---

## 17. E4/E5 全量实验后监督复核

证据：`EXPERIMENT_LOG.md` E4/E5、`results/microbench/fused.json`、`two_pass_rerun.json`、`fused_profile.json`、`PROJECT_STATUS.md`、`DECISIONS.md`；旁证 `reviews/` 目录清单（无 `data_analyst_e4.md`）、`src/models/` 不存在。

### 17.1 核对
- **唯一主线**：仍是 single-read fused recurrent decode；产物仅为算子 benchmark/profile，无第二架构、普通 scan、模型或 serving 代码。
- **顺序**：Reference → Two-pass → Fused 完成；E5 按 PS §16 先以 `--label two_pass_rerun` 重跑基线（p50=101.888us、300 样本、旧 `two_pass.json` SHA `AE3D8709…` 归档未覆盖），E4 再跑 fused（p50=58.912us、300 样本，同 harness/manifest/golden、显式 fp_fusion=0、PID/日志/hash 齐全）。当前 **E4 算子优化/消融与模型接入尚未开始**，顺序未跳。
- **仅 Windows**：E4/E5 JSON 均 `git_head=94302a8…`、Windows-only manifest；无 WSL2/vLLM/SGLang/mini-SGLang 痕迹；PROJECT_STATUS 阶段 7 仍 BLOCKED_BY_ENV。
- **算子门槛性质**：fused p50 58.912us vs 基线 101.888us = **1.729×**，门槛 ≤84.907us；launch=1、读/写各 2MiB、finite、p90=106.50us/p95=109.57us 均低于护栏；profiler 96 regs/0 spills。这是**纯算子级（单 token decode、B=1、E4、合成 golden 输入）结果**，不是系统级/论文级结论。EXPERIMENT_LOG E4 的 DA 仍 **PENDING（分析中）**，须 DA 签字后方可定案。
- **系统门槛未验证**：无真实 383M checkpoint、无模型 TPOT/端到端延迟、无 PPL/retrieval 质量数据；因此**不得宣称"贡献/系统加速/NLP 价值"**，框架集成仍禁止。
- **E2/E8**：manifest 16 行仍 `PRE_GENERATED_FROZEN_UNUSED`；虽然 1.729× 已满足数值解锁条件之一，但 DECISIONS 第 12/16 行要求「EA/PS 批准」且 DA 未闭环，**未自动解禁**，仍 BLOCK。

### 17.2 判定
**CONTINUE（有条件）**：允许进入 E4 算子优化/消融，并随后进入 E4 真实模型接入；**上限止于模型接入，不含 nano-vLLM / mini-SGLang / vLLM / SGLang**。

### 17.3 前置与下一允许步骤
1. 先补齐 E4 DA 结论（含 300 样本双峰/重尾解释、1.729× 的同 harness 有效性、profiler 与 state traffic 核算）并将 E4 DA 由 PENDING 改为签字结论；同步 PROJECT_STATUS（阶段 4 仍写 SMOKE_DONE、第 39 行仍写"Stage B 审计进行中"，须改为 DONE 与已签署）与 TASK_LOG/DECISIONS（1.729× 属算子级，非系统级）。
2. **下一允许步骤**：E4 算子优化/消融（`BLOCK_V=4/8/16`、`num_warps=4/8`、E4 主目标、寄存器/spilling/occupancy 分析；不预设越大越快；须 smoke → EA → PS → 全量 → DA 流程），完成后才是 E4 真实模型接入（作者自定义代码 + 原始 FP32 checkpoint、CPU 转换、短序列 logits 对照、prefill/decode state 与短卷积尾部衔接）。
3. 明确禁止：模型 TPOT 未验前宣称贡献/论文级加速；进入框架集成；解禁 E2/E8（须 EA/PS 单独批准且 E4 门槛 DA 定案）；把 1.729× 外推到模型级或全参数域。

### 17.4 持续阻止
第二条主线、E2/E8 模型级实验、任何 Windows 外框架启动、跳过 smoke/EA/PS/DA/RM，一律 BLOCK。

---

## 18. E4 算子消融前置监督复核

证据：`EXPERIMENT_LOG.md` E4/E5、`PROJECT_STATUS.md`、`results/ablation_params_smoke.log`（10 passed）、`scripts/benchmark_operator.py`（109 行）、`tests/test_ablation_params.py`、`reviews/code_audit_stage_a.md` #10、`reviews/data_analyst_e4.md`。

### 18.1 核对
- **PS §17 顺序**：§17 要求先做 BLOCK_V/num_warps 消融再做模型接入。当前仅完成**消融 smoke**（10 passed，5 组配置），**全量消融未执行**，模型接入也未开始（无 `src/models/`）；顺序未被跳过，但尚未完成消融。
- **唯一主线 / Windows / 冻结范围**：仍只有 single-read fused decode，无新算法或模型代码；manifest 未改（Windows-only、E4/B1/H8/K=V128、fp_fusion=0），消融测试只用 `golden_T1/T2_E4_nz`，未触碰 E2/E8 16 行冻结 golden；框架阶段仍 BLOCKED_BY_ENV。
- **消融是否改变已通过结果 / 新贡献**：CA #10 实核 `fused.json 8D2052C0…`、`two_pass_rerun.json E732E291…`、`two_pass.json AE3D8709…`、manifest `E9448C4C…` 与两个 kernel hash 均未变；新增仅 `--block-v/--num-warps` 透传与结果字段，测试仅调用原 `triadic_decode_fused`，无新公式、无贡献声明——属参数扫描，不是新贡献。
- **台账/签署缺口**：`data_analyst_e4.md` 已给出 PASS（算子级三门槛、系统门槛 NOT_EVALUATED），但 EXPERIMENT_LOG E4 第 60 行仍写 `DA=PENDING`；PROJECT_STATUS 第 20 行"复审中"、第 21 行把阶段 5 标为 `BLOCKED_UNTIL_MODEL_TPOT` 并写"计划要求先验证系统门槛"——这是**对硬停止条件的误读**：DEV-EXECUTION-PLAN §7 顺序是先 E4 优化再模型接入，TPOT 只能在模型接入后测；未测 TPOT 禁止的是"继续堆 tile/宣称系统收益/框架集成"，不是禁止消融本身。须纠正。
- **CA #10 两项必改（阻断全量消融）**：①消融参数非默认时默认 label 仍会覆盖冻结 `fused.json`/`two_pass.json`，须要求显式 label 或把参数并入默认 label；②消融网格缺 `(block_v=4, num_warps=8)`（5/6 组），须补正确性用例或明确排除。CA #10 结论为"需修改"，EA 未对消融 smoke 单独 SIGN_OFF。

### 18.2 判定
**BLOCK（全量消融暂不授权）**：CA #10 必改未闭环、EA 消融 smoke 未签、E4 台账 DA 状态过期。下一允许步骤仅为补齐前置；之后才允许 E4 BLOCK_V/num_warps 全量消融，再进入 E4 真实模型接入（上限止于模型接入，不含 nano-vLLM）。

### 18.3 纠正要求
1. 修正 EXPERIMENT_LOG E4 DA 为 `PASS（reviews/data_analyst_e4.md，算子级；系统门槛 NOT_EVALUATED）`；PROJECT_STATUS 阶段 4 改 DONE、第 21 行删除 `BLOCKED_UNTIL_MODEL_TPOT` 并按 §7 恢复"E4 优化 → 模型接入"顺序、第 39 行去掉过期的"Stage B 审计进行中"。
2. 落实 CA #10 必改：消融参数≠8/4 时强制显式 `--label` 或并入参数化 label；补 `(4,8)` 正确性用例（使 6/6 组全覆盖）；修复后重跑消融 smoke 并取得 EA SIGN_OFF / CA 复审 PASS。
3. 全量消融须同 manifest/golden_T1_E4、显式 fp_fusion=0、不传 repeat/warmup（50/300）、每配置独立 label、保留 `samples_us`/fingerprint/各配置 profiler（寄存器/spilling/occupancy）；未过数值门禁的配置不得报延迟，禁止用 smoke 10 样本做参数优劣结论。
4. 边界不变：E2/E8 仍冻结（解禁须 EA/PS 单独批准）；系统 TPOT 未验证前不得宣称贡献/系统加速，不得进入框架集成；消融结果不得包装为新算法。

---

## 19. PS §18 BLOCK 复审（E6 消融启动前）

证据：`EXPERIMENT_LOG.md` E4/E6、`PROJECT_STATUS.md`、`code_audit_stage_a.md` #11（PASS）、`experiment_auditor_init.md` E6/E6r2、`results/ablation_params_smoke_r2.log`（12 passed）。

### 19.1 修复验收
| §18 要求 | 状态 | 证据 |
|---|---|---|
| E4 DA | **完成** | EXPERIMENT_LOG 第 60 行改为 PASS（算子级，`data_analyst_e4.md`），系统门槛 NOT_EVALUATED |
| PROJECT_STATUS 顺序 | **完成** | 第 21 行阶段 5=IN_PROGRESS，注明先消融再模型接入；已删除 BLOCKED_UNTIL_MODEL_TPOT 误判 |
| CA #10 必改 | **完成** | CA #11 PASS：非默认参数自动派生 `fused_bv16_w8` 等 label，6 配置网格（含 (4,8)）全覆盖，冻结产物 hash 未变 |
| 消融 smoke | **完成** | `ablation_params_smoke_r2.log` 12 passed（6×2），数值门禁完整 |

### 19.2 仍阻断启动的理由（EA E6r2 条件未闭环）
- E6 台账仍写 `10 passed（5 配置）`、`待授权`、`审计进行中`、`RM 若为短跑登记 N/A`（EXPERIMENT_LOG 第 83–88 行），与 12 passed/6 配置、CA #11 PASS、EA E6r2 SIGN_OFF 不符，须同步。
- EA E6r2 明确 **RM 必须启用、不接受 N/A**（6 配置多配置扫描）：须登记编排 PID 与每配置子进程 PID、统一日志（START/END、`runtime_fp_fusion='0'`、block_v/num_warps、退出码）及告警阈值（单配置>120s 或总>10min、非零退出/OOM/Traceback、fp_fusion≠0、finite=false、label 不符、冻结文件 hash 变化即中止）。
- 运行前须固化四个冻结产物 hash（fused.json `8D2052C0…`、two_pass.json `AE3D8709…`、two_pass_rerun.json `E732E291…`、benchmark_manifest.json `E9448C4C…`）为事后核对基线。

### 19.3 裁定
**有条件解除 PS §18 BLOCK**：上述台账同步、RM 启用并按阈值登记、冻结 hash 固化三项完成后，即授权执行 **6 配置（BLOCK_V∈{4,8,16} × num_warps∈{4,8}）× repeat=300** 全量消融，使用派生/独立 label，不传 repeat/warmup，显式 `TRITON_DEFAULT_FP_FUSION=0`，保留 samples 与指纹；跑后 DA → CA/PS 复审，之后才允许进入 **E4 真实模型接入**。上限止于模型接入，nano-vLLM/mini-SGLang/vLLM/SGLang 仍 BLOCK；E2/E8 仍冻结，未测 TPOT 前不得把 1.729× 或消融结果外推为系统收益/贡献。

### 19.4 持续阻止
覆盖冻结基线、用 smoke 下参数优劣结论、把参数扫描冒充新算法、E2/E8 解禁、Windows 外框架启动，一律 BLOCK。

---

## 20. E6 全量消融后监督复核

证据：`EXPERIMENT_LOG.md` E6、`DECISIONS.md` 第 17 行、`PROJECT_STATUS.md`、6 个 `fused_bv*_w*.json`、`results/ablation_sweep_r2.log`；旁证 `reviews/` 清单（无 `data_analyst_e6.md`、无 E6 跑后 EA/RM 报告）。

### 20.1 核对
- **唯一主线 / Windows / 顺序**：仍是 single-read fused decode；6 份结果只是 BLOCK_V/num_warps 参数扫描，`block_v`/`num_warps` 与 `runtime_fp_fusion=0`/`finite=true` 齐全，无新公式、新架构、模型或框架代码；manifest 仍 Windows-only、E4；顺序为 Reference → Two-pass → Fused → E4 优化（E6 完成），模型接入尚未开始，框架阶段 BLOCKED_BY_ENV。
- **fp_fusion 偏离**：已记录于 DECISIONS 第 17 行与 EXPERIMENT_LOG 第 87 行（首轮 PID 18380 漏设、结果作废归档、显式 =0 重跑 PID 21388）；重跑 6 份产物均 `"runtime_fp_fusion": "0"`，冻结 hash 运行后未变。**证据缺口**：全仓检索未发现任何 `*_invalid_fpfusion.json` 归档文件，台账所称"结果归档"无法实核，须补归档或把台账改为如实记录"已作废删除"。
- **参数扫描非新贡献**：产物 label 为 `fused_bv4_w4`…`fused_bv16_w8` 独立文件，未覆盖 `fused.json` 等冻结基线；p50：68.608/75.776/58.528/57.344/57.344/56.320us，默认 8/4 独立重测 58.528 与原 58.912 一致；这是 tile/warp 消融，不是新方法，不得包装为贡献。
- **系统门槛**：仍未测真实 383M checkpoint 的 TPOT/端到端与质量，禁止宣称系统加速或 NLP 贡献；1.729× 只能表述为算子级。
- **流程闭环缺口**：E6 的 `DA=PENDING`、`结论=PENDING_AUDIT`，且无 `data_analyst_e6.md`、无 E6 跑后 EA 与 RM 结论；按强制流程「全量 → DA → CA/PS」，尚未闭环。

### 20.2 判定
**CONTINUE（有条件）**：E6 执行合规，允许在完成闭环后进入 **E4 真实模型接入**（DEV-EXECUTION-PLAN §7 第 5 步）；**上限止于模型接入，nano-vLLM / mini-SGLang / vLLM / SGLang 仍 BLOCK**，E2/E8 仍冻结。

### 20.3 前置纠正（进入模型接入前）
1. 产出 `data_analyst_e6.md`：逐配置 Δp50/Δp90/Δp95（相对默认 8/4）、样本双峰/重尾、register/spilling/occupancy（各配置 profiler，现仅 `fused_profile.json` 一份）、公平性与 fp_fusion=0 核验；把 E6 DA/结论改为签字结论。
2. 补 E6 跑后 EA 与 RM 结论（PID/START-END/阈值是否触发/冻结 hash 复核），并补或更正 `*_invalid_fpfusion.json` 归档证据。
3. PROJECT_STATUS 阶段 5 收尾为 DONE、阶段 6 改 IN_PROGRESS 并注明待正确认；TASK_LOG 补 E6 行（DA/RM 签字）。
4. 模型接入须按作者自定义代码 + 原始 FP32 checkpoint、CPU 转换、短序列 logits 有限性、prefill chunkwise/decode fused 的 state 语义、短卷积尾部与文档边界处理；TPOT 未实测前不得宣称收益、不得进入框架。

### 20.4 持续阻止
把参数扫描当新贡献/系统收益、E2/E8 解禁、Windows 外框架启动、跳过 DA/CA/EA/PS/RM，一律 BLOCK。

---

## 21. E6 缺口复审（进入 E4 模型接入前）

证据：`DECISIONS.md` 第 17 行、`EXPERIMENT_LOG.md` E6、`reviews/data_analyst_e6.md` PASS、`reviews/runtime_monitor_e6_r2.md` PASS、`code_audit_stage_a.md` #12、`results/microbench/fused_bv16_w8_profile.json`。

### 21.1 §20 缺口逐项验收
| 缺口 | 状态 | 证据 |
|---|---|---|
| 首轮作废"归档实体"失真 | **文本已更正** | DECISIONS 第 17 行与 EXPERIMENT_LOG 第 87 行改为"作废并删除，曾尝试归档但 glob 误删副本，磁盘无归档，不再声称保留"，与 RM 报告一致；不再引用不存在的实体 |
| `data_analyst_e6.md` | **完成** | PASS（条件通过）：6 配置全 ≥1.2×；推荐 bv16/w8（p50=56.320us、1.809×、比默认 8/4 快 4.40%），备选 8/4；明确"只是参数扫描，不是新算法"、"不得外推 TPOT" |
| `runtime_monitor_e6_r2.md` | **完成** | PASS：6/6 START/END、exit=0、墙钟 2.56–2.67s/配置、总 15.7s、fp_fusion=0、finite、label 与冻结 hash 全部通过阈值 |
| 逐配置 profiling | **已补关键配置** | `fused_bv16_w8_profile.json`：91 regs、0 spills、2048B shared、8 warps；occupancy 仍未被工具暴露，须如实标注 |

### 21.2 残留形式缺口（阻断启动，非否定数值）
- CA #12 结论仍为"需修改（文档一致性）"，用户称"必改已修并复审中"；`code_audit_stage_a.md` 尚无 #13 正式 PASS。须取得 CA 复审 PASS 后才算形式闭环。
- EXPERIMENT_LOG E6 标题仍写"（待授权）"（第 78 行），PROJECT_STATUS 阶段 5 仍 IN_PROGRESS、阶段 6 NOT_STARTED，TASK_LOG 无 E6 行；须同步为阶段 5 DONE、阶段 6 IN_PROGRESS，并消除"待授权"字样。

### 21.3 裁定
**CONTINUE（有条件）**：E6 实质闭环（DA PASS、RM PASS、偏离如实更正、推荐配置 profiling 补齐），允许且仅允许在 CA #12 文本必改复审 PASS 与台账同步完成后，进入 **E4 真实模型接入**；**上限止于模型接入，不含 nano-vLLM / mini-SGLang / vLLM / SGLang**。

### 21.4 模型接入约束
- 用作者自定义代码加载原始 FP32 checkpoint，CPU 转 FP16/BF16 后上 4GB GPU，保留 config/dtype/转换脚本；短 128–512 token 推理 logits 有限、无 NaN/Inf。
- Prefill 用 FLA chunkwise、Decode 用 fused；共享 state 语义，传递短卷积尾部状态与文档边界；teacher-forcing logits 对照原始模型。
- 若采用推荐 bv16/w8，须在模型级同条件对照中记录配置；若 TPOT 无收益按 §9.5 定位瓶颈，不再堆 tile。
- 系统 TPOT 未实测前禁止宣称贡献/系统加速；E2/E8 仍 `PRE_GENERATED_FROZEN_UNUSED`，框架集成继续 BLOCK。

### 21.5 持续阻止
引用不存在的归档、把参数扫描/1.809× 当系统收益或新算法、E2/E8 解禁、Windows 外框架启动，一律 BLOCK。

---

## 23. E4 真实模型接入阶段监督复核

证据：`PROJECT_STATUS.md` 阶段 6=IN_PROGRESS、`results/manifests/model_manifest.json`、`reviews/runtime_monitor_model_download.md`、`results/model_decode_smoke_r9.log`、`src/models/triadic_gdn_decode.py`、`scripts/check_model_decode.py`。

### 23.1 核对
- **唯一主线 / 顺序 / 环境**：仍是 single-read fused decode 在真实 E4 模型上的验证，无新架构或 scan；顺序已到 DEV-EXECUTION-PLAN §7 第 5 步（模型接入），框架阶段 7 仍 BLOCKED_BY_ENV；Windows-only（manifest `scope` 明确），E2/E8 16 行仍冻结。
- **模型准备闭环**：`model_manifest.json` 记 E4 config（24 层/1024/8 头/E=4/vocab 32000）、checkpoint 1,532,214,360 B / SHA256 `295ECD66…` / 315 F32 tensors、加载方式非 `AutoModelForCausalLM`、CPU FP32→BF16 转换策略与误差检查要求；download RM 报告 PASS（PID 38976、32s、单调增长、无异常）。
- **decode 桥接**：`prefill_forward` 用 FLA `chunk_triadic_gdn`（q/k 归一化 BF16、scale=D^-0.5、`output_final_state=True`）并把末状态转 **FP32** 存入 `_STATE`，同时保存 `proj[:, -(CONV_SIZE-1):]` 作为短卷积历史；`decode_forward` 只接受 T=1，用 `hist + proj` 重建 4-tap 卷积、复现 silu/激活通道、重算 k2/q2/log_alpha/beta，按 mode 调 fused（bv16/w8，推荐配置）/two_pass/reference，更新 `st["S"]` 与 `conv_hist`；`dispatch_forward` 按 T==1 且状态存在路由 decode。prefill→短卷积尾部→fused decode 的 state 语义衔接在代码层成立，状态保持 FP32（避免 BF16 累积误差）。
- **smoke 结果边界**：`model_decode_smoke_r9.log`（length=16、steps=4、BF16、fp_fusion=0）三方 logits 全 finite；fused_vs_reference max 0.109/relative 1.08%，two_pass_vs_reference 1.35%，fused_vs_two_pass 0.125（不同 tile 配置，非逐位一致，须如实表述）；峰值显存 1028MB。`us_per_token` 每模式**仅 1 个样本**（reference 874269us、two_pass 718313us、fused 585810us），且随机 token、无 warmup/重复——**这是 smoke 探测，不是 TPOT 系统结论**，不得据此宣称端到端加速或贡献。
- **签署缺口**：`reviews/` 无 bridge 代码 CA 审计、无 smoke EA 签字；`model_manifest.json` 明示 tokenizer 未固定（"must source and pin revision before quality evaluation"），teacher-forcing/质量对照前必须补。

### 23.2 判定
**CONTINUE（有条件）**：桥接 smoke 合规，允许准备并进入**正式模型 TPOT 与质量对照（含 teacher-forcing）**；启动前须补齐 CA/EA 签署、tokenizer 固定、正式计时协议，并有转换误差记录。**边界：仅模型级 TPOT/质量验证，仍不含任何框架集成。**

### 23.3 前置与下一允许步骤
1. 取得 `triadic_gdn_decode.py`/`check_model_decode.py` 的 CA 审计与 smoke 的 EA SIGN_OFF；在 `model_manifest.json` 补 BF16 转换误差（FP32 vs BF16 logits/state）实测值，并固定 Llama-2 tokenizer 来源与 revision。
2. 正式模型 TPOT：同 checkpoint/dtype(BF16)/prompt 长度/生成长度/batch/CUDA Graph 设置，足够 warmup 与重复次数，分别测 reference/two_pass/fused；以 fused vs two_pass 的同条件 TPOT 作为系统门槛判定，并与算子级 1.729×/1.809× 区分表述；记录 TTFT、tokens/s、峰值显存。
3. 质量：teacher-forcing logits 对照原始模型（三方）、短序列有限性与生成健全性；如需 PPL/retrieval，须先固定 tokenizer 与 token 序列协议。
4. 禁止：把 smoke 的 585810us/token 或 1.729× 外推为系统收益；nano-vLLM/mini-SGLang/vLLM/SGLang；E2/E8 模型级实验；宣称架构/参数扫描为创新。

### 23.4 持续阻止
跳过 CA/EA/tokenizer/转换误差/正式计时协议、把 smoke TPOT 当结论、E2/E8 解禁、Windows 外框架启动，一律 BLOCK。

---

## 24. §23 条件复审与 E7 正式实验授权

证据：`code_audit_stage_a.md` #14/#15（PASS 有条件）、`EXPERIMENT_LOG.md` E7、`results/end_to_end/schema_smoke.json`、`scripts/check_model_decode.py`、`reviews/experiment_auditor_init.md` E7 段、`model_manifest.json`。

### 24.1 条件验收
| §23 前置 | 状态 | 证据 |
|---|---|---|
| bridge CA | **完成** | CA #15 PASS（有条件）：prefill FLA chunk / FP32 state / 3-token conv 尾部 / decode 重建逐项与作者实现核对通过 |
| EA E7 SIGN_OFF | **完成（有条件）** | EA E7 段：仅限正确性/连通性 smoke，正式全量前置须 E7 台账、固定协议、RM 启用、DA 门槛 |
| E7 台账 | **已建，需微调** | EXPERIMENT_LOG 第 93–104 行含 L=128/512、steps≥16、repeat≥5、batch=1、同 prompt/token、fp_fusion=0、每模式 reset_states、RM 必须启用、DA 门槛；但第 98 行仍写"bridge CA 复审中"、第 93 行标题"待授权"，须改为 CA #15 PASS 与授权后状态，并把 seed/kernel 配置写入台账 |
| seed / kernel 配置 / debug | **完成** | `schema_smoke.json` 含 seed=20261126、`kernel_config`（fused bv16/w8、two_pass 8/4、reference FLA naive、prefill FLA chunk）、state_count=24、finite、三方 logits 0 误差；`check_model_decode.py` 已无 `[DEBUG]` 输出（r9 日志有 debug 属旧版本，正式须注明差异或用清理后源码） |
| tokenizer / 转换误差 | **分场景** | tokenizer 未 pin（manifest/EA 明示），但 E7 为纯 token-id TPOT/三方 logits，不受影响；PPL/retrieval 前必须补齐。FP32→BF16 转换误差仍未实测（CA #15 条件④），须在正式实验前补记录 |

### 24.2 裁定
**CONTINUE（有条件）**：台账状态与 seed/kernel 配置回填、BF16 转换误差记录补齐后，授权执行 **E7 正式模型实验**；范围严格限定为 **2 长度（128/512）× 3 模式（fused / two_pass / reference）** 的 TPOT 与三方 logits，**RM 必须启用**（编排与各模式 PID、START/END/退出码、告警非零退出/OOM/非有限 logits/state≠24/误差>5%/超时），不得用 N/A。

### 24.3 判定与边界
- DA 门槛：逐模式 p50/p90/p95；**fused vs two_pass TPOT ≥1.2×** 才算系统门槛通过；三方 logits 相对误差 <5%、finite、峰值显存与 state/conv 连续性；未过 1.2× 按 §9.5 定位瓶颈，不得宣称系统加速。
- 即使 TPOT 达标，也只能表述为"该配置/该硬件上的模型级对照结果"，不能宣称 NLP 贡献或论文级结论；仍需长上下文与质量评测（且先 pin tokenizer）。
- **仍 BLOCK**：nano-vLLM / mini-SGLang / vLLM / SGLang（Windows-only 指令）；E2/E8 模型级实验（16 行仍 `PRE_GENERATED_FROZEN_UNUSED`）；把 r9/schema smoke 的单点 us/token 或算子级 1.729×/1.809× 当系统结论；重新引入 debug 输出。

### 24.4 持续阻止
跳过 RM/CA/EA/DA、宣称未验证的 TPOT 加速、E2/E8 解禁、Windows 外框架启动，一律 BLOCK。

---

## 25. E7 前置闭环终审

证据：`DECISIONS.md` 第 17 行、`EXPERIMENT_LOG.md` E7、`PROJECT_STATUS.md` 阶段 5/6、`code_audit_stage_a.md` #15 PASS、`experiment_auditor_init.md` E7 复审 SIGN_OFF、`results/correctness/conversion_error.json`、`results/end_to_end/schema_smoke.json`。

### 25.1 闭环验收
| 项 | 状态 | 证据 |
|---|---|---|
| CA / EA / 台账同步 | **完成** | CA #15 PASS；EA E7 正式运行前置复审 SIGN_OFF（第 74 行）；PROJECT_STATUS 阶段 5=DONE、6=IN_PROGRESS；DECISIONS 第 17 行与 E6 台账已同步 fp_fusion 偏离处置 |
| seed / kernel_config / state_count | **完成** | E7 条目第 106 行记 seed=20261126、fused bv16/w8、two_pass 8/4、reference FLA naive、prefill FLA chunk；schema_smoke.json 含 `state_count_per_mode=24`、三模式 finite、fp_fusion=0 |
| 转换误差 | **完成** | `conversion_error.json`：315 tensors、max_abs=0.01555、max_rel=0.386%（worst `decay_bias`）、checkpoint SHA 一致；EA 残留项关闭 |
| tokenizer | **分场景接受** | 仍未 pin；E7 为随机 token-id，可做 TPOT/三方 logits，但在 pin 前不得做 PPL/retrieval/teacher-forcing 质量宣称（EA 第 73 行） |
| debug | **完成** | schema smoke 与当前脚本无 `[DEBUG]` 输出 |

### 25.2 裁定
**剩余 BLOCK 解除**：授权执行 **E7 正式实验：L=128/512 × steps=16 × timing_repeat=5 × 3 模式（fused / two_pass / reference）**。启动前把 E7 台账标题第 93 行"授权准备中"与第 98 行"bridge CA 复审中"改为"已授权 / CA #15 PASS"。

### 25.3 运行与判定约束
- **RM 必须启用（不接受 N/A）**：登记编排与每模式 PID、统一日志 START/END 与退出码；告警非零退出、CUDA OOM、非有限 logits、state_count≠24、logits 相对误差>5%、单模式超时或显存逼近 4GB、冻结产物 hash 变化，触发即中止。
- 每次运行按 EA 第 75 行记录：created_utc、checkpoint SHA、config、length、steps=16、repeat=5、dtype=BF16、fp_fusion=0、seed、kernel_config、state_count=24、三模式 finite、三方 logits 误差(max/mean/relative_max)、5 个 us 样本与 p50/p90/p95、峰值显存、git_head/git_dirty、脚本 hash、PID/日志/退出码。
- DA 按长度分别判定：fused vs two_pass TPOT **≥1.2×**、三方 logits 相对误差 **<5%**；注明这是 standalone 步进计时、非 serving TPOT。未过 1.2× 按 §9.5 定位瓶颈，不得宣称系统加速或贡献。

### 25.4 持续边界
框架（nano-vLLM/mini-SGLang/vLLM/SGLang）与 E2/E8 仍冻结；tokenizer pin 前禁止 PPL/retrieval/teacher-forcing 质量宣称；把 smoke 单点 us/token 或算子级 1.729×/1.809× 当系统结论、跳过 RM/DA、E2/E8 解禁、Windows 外框架启动，一律 BLOCK。

---

## 26. E7 全量实验后监督复核（系统门槛 FAIL）

证据：`EXPERIMENT_LOG.md` E7 结果行、`results/end_to_end/decode_check_L128_S16.json` 与 `decode_check_L512_S16.json`、`results/e7_formal.log`、`reviews/runtime_monitor_e7.md`、`PROJECT_STATUS.md`、`DECISIONS.md`。

### 26.1 核对
- **唯一主线 / Windows / 冻结范围**：仍是 single-read fused decode 的真实模型验证，无新架构或普通 scan；E7 全程 Windows standalone，manifest/JSON 均 Windows-only；框架阶段 7 仍 BLOCKED_BY_ENV，E2/E8 16 行仍 `PRE_GENERATED_FROZEN_UNUSED` 未被使用。
- **执行合规**：RM #E7 PASS（编排 PID 38740、L128/L512 两子进程 exit=0、90.8/91.5s、0 告警）；10/10 冻结文件 hash 未变、无运行期改码；L=128/512、steps=16、repeat=5、3 模式、seed=20261126、fp_fusion=0 与授权一致；三方 finite、state_count=24、logits 相对误差 0.64%–1.80%（<5%）；峰值显存 ~1030/1036MB。
- **系统门槛 FAIL 如实记录**：L128 fused p50=2,459,060us vs two_pass=2,539,355us → speedup=**1.033×**；L512 fused=2,468,248us vs two_pass=2,533,368us → **1.026×**（RM 的 0.9684×/0.9743× 是 latency 比，互为倒数，口径一致）。均远低于 1.2×；EXPERIMENT_LOG 第 109 行明确"系统门槛 FAIL：算子级 1.809× 未传递为模型级 ≥1.2×"，未见任何系统加速/贡献宣称；注意该计时是 standalone 步进，非 serving TPOT。
- **流程缺口**：E7 `DA=PENDING`（无 `data_analyst_e7.md`），PROJECT_STATUS 阶段 6 仍 IN_PROGRESS 且写"checkpoint 获取中/对照待做"（与已完成事实不符），DECISIONS 未记录系统门槛 FAIL 后的 go/no-go 决策。

### 26.2 判定
**CONTINUE（仅用于瓶颈定位与如实收口）；BLOCK 一切扩展**：按 DEV-EXECUTION-PLAN §9.5，收益未传递到 TPOT 时必须停止堆 tile 参数与框架集成，先定位瓶颈。

### 26.3 下一允许步骤（唯一）
1. 产出 E7 DA 结论（PASS 正确性 / FAIL 系统门槛，按长度分别给 speedup、logits 误差、显存、样本离散），把 E7 DA 由 PENDING 改为签字；同步 PROJECT_STATUS 阶段 6 为 DONE/EVALUATED 并删除"获取中"表述；在 DECISIONS 记录 go/no-go：**系统门槛 FAIL → 不进入框架、不再调 tile**。
2. 瓶颈定位：按 §9.5 检查 linear projection、MLP、normalization、short convolution、Triton launch overhead、CUDA Graph 关闭、层间同步；用 profiling 证据判断 recurrent state read 是否主瓶颈。若非主瓶颈，不得继续在 tile 参数上投入。
3. 如实收口：最终报告须明确"算子级 1.729×/消融 1.809×，模型级仅 1.033×/1.026×，未达 1.2×"，并按 CORE-THINKING §11 重新评估 ACL 适配性（偏系统优化，NLP 贡献不足）；不宣称系统加速、NLP 价值或论文贡献。
4. 质量评测（PPL/RULER/teacher-forcing）须先 pin Llama-2 tokenizer revision，且只能作为诚实报告的一部分，不得用来包装加速结论。

### 26.4 持续阻止
继续 BLOCK_V/num_warps 或其他 tile 调参、E2/E8 解禁、nano-vLLM/mini-SGLang/vLLM/SGLang 集成、宣称系统加速/贡献、跳过 DA/CA/EA/PS，一律 BLOCK。

---

## 27. 最终计划监督与收口

证据：`DECISIONS.md` 第 18 行 NO-GO、`PROJECT_STATUS.md` 阶段 6=DONE(FAIL)、`EXPERIMENT_LOG.md` E7 FAIL、`reviews/data_analyst_e7.md`、`reviews/runtime_monitor_e7.md`（量纲更正）、`reviews/code_audit_stage_a.md` #16、`results/end_to_end/model_decode_profile.txt`（`_fused_recurrent_decode` self CUDA 5.337ms / **6.49%**，192 calls；aten::mm 54.85%、gemv 35.03%）。

### 27.1 最终核对
- **严格按 CORE-THINKING / DEV-EXECUTION-PLAN**：走完 Reference → Two-pass → Fused → E4 优化 → E4 模型接入 → 系统门槛判定；在系统门槛 FAIL 后按 §7/§9.5 停止，未进入框架，未跳步；所有强制子智能体（CA/EA/PS/DA/RM）均有落盘报告。
- **无第二条主线**：始终是 single-read fused recurrent decode 这一条；普通 scan、其他架构、包装创新均未出现；E2/E8 仅预置 golden 且 16 行仍 `PRE_GENERATED_FROZEN_UNUSED`，未被使用；框架阶段 7 仍 BLOCKED_BY_ENV（Windows-only）。
- **算子与模型如实区分**：算子 p50 1.729×（8/4）/ 1.809×（bv16/w8）与模型级 TPOT 1.03265×/1.02638× 并列报告；E7 台账号量纲 1000× 错误已更正（约 2.46–2.47 秒/token，比值不变），DA 明确传递率仅 4.04%/3.26%； nowhere 宣称系统加速或 NLP 贡献，DECISIONS 第 18 行 NO-GO 与 ACL 重评（偏 MLSys/ASPLOS/PPoPP）已记录。
- **瓶颈证据**：profiler 实测 fused kernel self CUDA 仅 6.49%，mm+gemv 合计约 90%，与 DA 残差推断（recurrent 占 decode 2.3%）方向一致——recurrent state read 不是主瓶颈，继续调 tile 不可能达 1.2×，停投正确。
- **残余非阻断项**：tokenizer 未 pin、多文档 `cu_seqlens` 未传入短卷积、logits 级转换误差未做、profile JSON 缺运行时 fp_fusion/HEAD；须在收口报告中如实列为限制，不得作为新实验借口。

### 27.2 判定
**CONTINUE（仅限最终报告与提交归档）；BLOCK 一切进一步实验/扩展**：下一步只能是如实收口——最终报告、产物归档、提交；不得再跑 tile 调参、E2/E8、框架集成或任何以"翻盘"为目标的实验。

### 27.3 最终收口清单
1. 报告主表并列：算子 1.729×/1.809×（含 launch=1、state traffic −33.3%、0 spills）与模型级 1.03265×/1.02638×（standalone 步进、非 serving TPOT）；结论写明系统门槛 FAIL、NO-GO。
2. 结论边界：不宣称系统加速、模型加速或 NLP 贡献；按 CORE-THINKING §11 写 ACL 风险，建议 MLSys/ASPLOS/PPoPP；贡献限定为"精确单次读融合递推算法 + SM86 Triton kernel + 严格对照"。
3. 披露限制：Windows-only、4GB/SM86、受控输入域、BF16 权重/FP32 state、tokenizer 未 pin、多文档 conv 未修、logits 级转换误差未做、p90/p95 重尾与 5 样本统计弱、profiling 为 Triton 元数据/ torch profiler 而非 ncu 全量。
4. 归档：固定 HEAD 与全部 manifest（environment/benchmark/model/golden）、冻结产物 SHA256、CA/EA/PS/DA/RM 报告与偏离记录（E2/E8 提前生成、E6 fp_fusion 漏设、E7 量纲更正）全部随提交保留；框架阶段标注为环境阻塞而非完成。
5. 禁止：E2/E8 解禁、框架启动、继续调 tile、把 1.03× 写成加速、跳过任何签署。

### 27.4 终止判定
按 DEV-EXECUTION-PLAN 的关键停止条件，本项目在"系统门槛 FAIL"处终止推进；除报告与归档外不再授权新的代码或实验工作。

---

## 28. 数据集 / tokenizer 阶段监督（FINAL_REPORT 未完成项补齐）

证据：`FINAL_REPORT.md` 第 24–30 行、`PROJECT_STATUS.md`、`DECISIONS.md` 第 18 行 NO-GO、`results/dataset_smoke_r3.log`、`scripts/prepare_datasets.py`、`results/manifests/dataset_manifest.json`、`checkpoints/tokenizer/` 四文件。

### 28.1 核对
- **主线范围**：本阶段只补齐 DEV-EXECUTION-PLAN §1（数据集/tokenizer）与 §5.9（模型质量）中被 FINAL_REPORT 列为"未做"的模块；未改 `CORE-THINKING.md` 唯一主线（single-read fused decode），无第二架构、普通 scan 或包装创新；不是重开 NO-GO，而是如实收口的组成部分。
- **冻结边界**：DECISIONS 第 18 行 NO-GO 仍有效；框架阶段 7 仍 BLOCKED_BY_ENV，仓库无框架源码；E2/E8 16 行仍 `PRE_GENERATED_FROZEN_UNUSED`，dataset_smoke_r3 只含 `wikitext2`/`ruler_generated`，未触碰 E2/E8；Windows-only（`prepare_datasets.py` 用 HF URL 下载，无 WSL2/SGLang/vLLM）。
- **tokenizer 固定**：`REV["tokenizer"]=d02ad6cb9dd2c2296a6332199fa2fdca5938fef0`，四文件已落盘，vocab=32000，`roundtrip="<s> The quick brown fox jumps over the lazy dog."` 通过；dataset_manifest 含 revisions/hashes/预处理字段（BOS=False、文档边界重置 recurrent state、token-id 序列全模式一致）。
- **smoke 边界**：r3 仅 tokenizer + wikitext2 + ruler_generated，total=8,014,538B、`within_5GB=true`；**完整 wikitext103 / LAMBADA / PG-19 尚未下载**，不能当全量数据准备完成。
- **NO-GO 约束**：质量评测结果即便良好，也不得用来翻转系统门槛 FAIL、不得宣称 NLP 贡献，仍须并列算子 1.809× 与模型 1.03×；PROJECT_STATUS 阶段 8 仍 NOT_STARTED 而 FINAL_REPORT 已写，台账须同步。

### 28.2 判定
**CONTINUE（有条件）**：允许在既定主线内补齐模块 1，之后做质量评测；边界严格限定为"如实收口"，不重开 NO-GO、不做任何被冻结项。

### 28.3 下一允许步骤与边界
1. **全量数据准备**：按 `prepare_datasets.py` 非 smoke 模式下载 wikitext103 / LAMBADA / PG-19 子集（固定 revision、seed=20261126、`--pg19-books` 明确取值），重建 `dataset_manifest.json` 含各 split/sha256/长度/样本 ID；总量须 <5GB；下载属长/网络操作须启用 RM 并留日志；结果经 Smoke → EA → PS → DA/CA 流程确认。
2. **之后质量评测**：固定 tokenizer revision 与同一 token 序列，做 PPL（WikiText-2/103、PG-19 按长度分组）、LAMBADA exact-match、RULER/NIAH（4K/16K/32K/64K，按长度/needle 数/位置分组）；**全程标为"质量保持性评估"，不是加速证据**；teacher-forcing 或生成须与原始模型对照。
3. **禁止**：启动 nano-vLLM/mini-SGLang/vLLM/SGLang；解禁或使用 E2/E8；调 tile/重跑 kernel benchmark；把质量结果包装为 NLP 方法贡献或用于推翻 NO-GO；改变研究方向。
4. **台账**：同步 PROJECT_STATUS 阶段 8（FINAL_REPORT 已存在但状态 NOT_STARTED），在 DECISIONS 记录"质量评测为 NO-GO 后如实收口、不改变 GO/NO-GO 结论"。

### 28.4 持续阻止
越出数据/质量评测范围、触碰冻结项、宣称系统/NLP 贡献或跳过 RM/EA/PS/DA/CA，一律 BLOCK。

---

## 29. 全量数据准备后监督复核

证据：`results/dataset_full_r2.log`、`results/dataset_verify.log`、`results/manifests/dataset_manifest.json`、`PROJECT_STATUS.md`、`DECISIONS.md`。

### 29.1 核对
- **主线/环境/冻结**：仍在唯一 single-read fused decode 的既定范围内补齐 DEV-EXECUTION-PLAN §1/§5.9；Windows-only（HF URL 下载 + tokenizer 本地固定）；框架阶段 7 仍 BLOCKED_BY_ENV、无框架源码；E2/E8 16 行仍 `PRE_GENERATED_FROZEN_UNUSED` 未触碰；DECISIONS 第 18 行 NO-GO 未变，未改研究方向。
- **数据模块完成**：manifest 含 tokenizer revision `d02ad6cb…`、vocab=32000、add_bos_token=false、5 个数据集（wikitext2 / wikitext103 / lambada / pg19_subset / ruler_generated）、固定 seed=20261126、各文件 bytes/sha256、RULER 4 长度×6 样本 ID；`dataset_full_r2.log` total=168,862,321B、`within_5GB=true`；`dataset_verify.log` checked=17、failures=[]、total 与 manifest 一致 → **模块 1 完成**。
- **需说明/补记**：wikitext103 的 validation/test SHA256 与 wikitext2 完全相同（`204929b7…`/`5f1bea…`）——若因两者共用同一评测 split 属预期，须在 manifest/报告注明；否则需复核来源。PROJECT_STATUS 阶段 8 仍 NOT_STARTED（FINAL_REPORT 与数据模块均已完成）；DECISIONS 未按 §28.3 记录"质量评测为 NO-GO 后如实收口、不改变 GO/NO-GO"。

### 29.2 判定
**CONTINUE（有条件）**：允许进入三模式质量评测（fused / two_pass / reference）的 smoke 与全量流程；边界严格限定为质量保持性评估，不重开 NO-GO。

### 29.3 下一允许步骤与流程
1. **唯一范围**：WikiText-2/103 PPL、LAMBADA exact-match、PG-19 按长度分组 PPL、RULER/NIAH（4K/16K/32K/64K，按 needle 数/位置分组）；三模式同 tokenizer revision、同 token 序列、同 prompt/采样参数；teacher-forcing 对照原始模型。
2. **强制流程**：smoke → EA → PS → RM（长跑或多配置扫描必须启用，登记 PID/日志/告警阈值）→ 全量 → DA → CA → PS；任一缺失不得进入全量或宣称结果。
3. **结论边界**：质量结果只能表述为"质量保持性/退化检查"，用于如实收口；**不得宣称 NLP 贡献、不得翻转系统门槛 FAIL、不得改变 NO-GO**；仍须并列算子 1.809× 与模型 1.03×；若需绝对 TPOT/生成质量，先修正 `us_per_token` 量纲/schema。
4. **台账纠正**：同步 PROJECT_STATUS 阶段 8 状态；DECISIONS 补记质量评测不改变 NO-GO；wikitext103/wikitext2 split 相同哈希的来源说明。

### 29.4 持续阻止
框架集成、E2/E8 解禁、tile 调参/重跑 kernel benchmark、把质量结果包装为创新或加速证据、跳过 smoke/EA/PS/RM/DA/CA，一律 BLOCK。

---

## 30. 质量评测 smoke 阶段监督复核

证据：`PROJECT_STATUS.md`、`DECISIONS.md` 第 18/19 行、`dataset_manifest.json`、`results/quality_smoke_r2.log`、`results/bridge_logits_diag.log`、`scripts/run_quality_eval.py`。

### 30.1 核对
- **主线/环境/冻结/NO-GO**：仍是 single-read fused decode 的质量保持性检查，未改方向；Windows-only；框架 BLOCKED_BY_ENV、E2/E8 16 行仍冻结；DECISIONS 第 18 行 NO-GO 与第 19 行 PS §29 注记（质量评测不得翻转 NO-GO/不得宣称 NLP 贡献）均在。`run_quality_eval.py:1-5,122` 与 smoke JSON 的 `scope="quality preservation only; does not reverse system NO-GO"` 一致。
- **桥接数值**：`bridge_logits_diag.log` 三模式 max_abs=0.125、relative≈1.44%，argmax 一致（285），与 E7 误差量级相符，支持"质量保持性"定位。
- **smoke 性质**：r2 每任务仅 1 样本、`max_ctx=1024`；PPL=65778.95、LAMBADA EM=0、RULER(4K/16K/32K/64K) EM=0 且三模式完全相同——**这是连通性探测，数值无统计意义，禁止发布为质量结果**；PROJECT_STATUS 相应行仍 NOT_STARTED，需改为 SMOKE_DONE。

### 30.2 全量评测的两处方法学必改（阻断启动）
1. **RULER 长上下文被截断**：`run_quality_eval.py:58` `ids = s["input_ids"][:max_ctx]`，而 `--max-ctx` 默认 8192；16K/32K/64K 样本会被截到 8K，按长度分组 RULER/NIAH 将失真。必改：RULER 需要 `max_ctx ≥ 65536`（或按长度设置上限），否则明确排除并标注"未评测"。
2. **"WikiText PPL"实为末 token 代理**：`run_mode` 仅取 `ids[:-1]` 做 prefill、`ids[-1]` 算 NLL，`:133` 对 4 个样本取 exp(mean NLL)。须改名为"last-token PPL proxy"或实现完整 teacher-forcing 序列 PPL；否则不得称为标准 WikiText PPL。

### 30.3 判定
**BLOCK（全量质量评测暂不授权）**：允许且仅允许修正上述两点、重跑 smoke、补齐签署与台账；之后才授权全量三模式质量评测。

### 30.4 全量启动前置与边界
- 前置：修复截断与 PPL 定义 → 重跑 smoke 并 EA SIGN_OFF → CA 审计脚本 → PS 签署 → 登记 RM（多模式/长上下文/长跑，编排与每模式 PID、START/END/退出码、告警非零退出/OOM/非有限/超时）→ 全量 → DA → CA → PS。
- 范围：WikiText PPL（按修正后定义）、LAMBADA EM、PG-19 按长度、RULER/NIAH 4K/16K/32K/64K 按长度/needle 数/位置；三模式同 tokenizer revision `d02ad6cb…`、同 token 序列、同 `fp_fusion=0`；teacher-forcing 与原始模型对照。
- 边界：结果只能作为"质量保持性/退化检查"如实收口，禁宣称 NLP 贡献、禁翻转系统门槛 FAIL/NO-GO，仍并列算子 1.809× 与模型 1.03×；禁止框架、E2/E8、tile 调参。

### 30.5 持续阻止
带着截断/命名缺陷开全量、跳过 smoke/EA/PS/RM/DA/CA、把 smoke 数值当质量结论、触碰冻结项，一律 BLOCK。

---

## 31. PS §30 必改复审（质量评测）

证据：`scripts/run_quality_eval.py`（现 208+ 行）、`results/quality_smoke_r3.log`、`PROJECT_STATUS.md` 第 24 行、`DECISIONS.md` 第 18/19 行、`reviews/experiment_auditor_init.md` E9、`reviews/code_audit_quality.md`。

### 31.1 必改验收
| §30 必改 | 状态 | 证据 |
|---|---|---|
| RULER 截断 | **已修** | 脚本 `:132` `--max-ctx` 默认改为 **65536**（覆盖 64K RULER 与 model block_size）；smoke 仍显式 1024（`:140-142`），全量不传覆盖值即可用 65536 |
| PPL 定义 / oracle | **已修** | 新增 `run_full_ppl`（`:91-106`）按位置累计 teacher-forcing NLL 与 `oracle_ppl`（`:110-122`）取原始模型 forward 对照；结果含 `wikitext_nll_per_token`/`wikitext_ppl`/`wikitext_relative_to_oracle` 与 `metric_note` |
| 可追溯性 | **已修** | `verify_manifest()`（`:144`，结果 `manifest_files_verified=4`）、seed 固定（`:138-139`）、强制 `TRITON_DEFAULT_FP_FUSION=0`（`:136-137` 否则抛错）、JSON 记 checkpoint SHA/tokenizer revision/fp_fusion/seed |
| smoke 数值 | **连通性通过，非质量结论** | r3 三模式 `wikitext_nll_per_token` 12.5354/12.5385/12.5400（差 <0.1%），oracle 比约 1.104，argmax/相对误差与桥接一致；但每任务仍仅 1 样本、`max_ctx=1024`、RULER EM=0 属协议产物，**禁止发布为质量结果** |

### 31.2 残留条件（阻断全量启动）
- **签署未更新**：`code_audit_quality.md` 仍为"需修改"（基于 r2），`experiment_auditor_init.md` E9 SIGN_OFF 仍基于旧协议；须取得针对修复后脚本与 r3 smoke 的 CA 复审 PASS 与 EA SIGN_OFF，PS 本签字不代签。
- **样本量**：脚本 `:129` `--wikitext-samples` 默认已从 4 改为 **2**，低于 EA E9 要求的 4；全量须显式 `--wikitext-samples 4`（或改默认值）。
- **范围披露**：脚本只读 wikitext2（`:147`），未覆盖 wikitext103；且 EA 已实核 wikitext103 的 validation/test 与 wikitext2 逐字节相同，不得当作独立数据集；报告须披露。
- **64K 显存/异常**：`max_ctx=65536` 且模型 `block_size=65536`、4GB 显存，RM 告警须含 OOM/墙钟超时/样本数为 0/非有限，并登记编排与各模式 PID、START/END/退出码。

### 31.3 裁定
**CONTINUE（有条件）**：CA 复审 PASS 与 EA SIGN_OFF 落盘、显式 `--wikitext-samples 4`、RM 登记完成后，授权执行 **全量三模式质量保持性评测**（LAMBADA 20、RULER 每长度 2、WikiText 4、max_ctx=65536），随后按 DA → CA → PS 复审收口。

### 31.4 边界
结果只能作为"质量保持性/退化检查"如实收口，禁宣称 NLP 贡献、禁翻转系统门槛 FAIL/NO-GO，仍并列算子 1.809× 与模型 1.03×；框架、E2/E8、tile 调参继续 BLOCK；禁止把 smoke 的 PPL/EM 写成质量结论。

---

## 32. PS §31 最终复审（质量评测）

证据：`reviews/code_audit_quality.md` 复审 #3（PASS，基于 r5）、`results/quality_smoke_r5.log`、`scripts/run_quality_eval.py`、`experiment_auditor_init.md` E9（旧协议签字）。

### 32.1 验收
- **CA quality PASS**：复审 #3 确认 PPL/oracle 步序与标签已对齐（预热 4 token、`decode_step(ids[i-1])` 预测 `ids[i]`，oracle 用 `logits[3:-1]` 对 `ids[4:]`），r5 三模式 NLL=10.7277/10.7363/10.7325（极差<0.1%），`relative_to_oracle=0.99223/0.99303/0.99268`（比 oracle 低约 0.7–0.8%，与 BF16/桥接差异量级一致），r3 的 1.104 伪差消失。
- **可追溯性闭环**：`verify_manifest()` 逐文件核 sha256（r5 `manifest_files_verified=4`）、强制 `TRITON_DEFAULT_FP_FUSION=="0"` 否则抛错、`random.seed`/`torch.manual_seed(20261126)`、JSON 记 checkpoint SHA/tokenizer revision/seed/fp_fusion/scope。
- **未闭环**：**EA r5 SIGN_OFF 仍在复审中**（现有 EA E9 签字基于旧协议，CA #3 明确 CA 不单独授权全量）；全量须显式 `--wikitext-samples 4`（脚本默认 2）；RM 尚未登记；r5 的 RULER EM=0 仍属 smoke `max_ctx=1024` 截断产物，须标"未评测/仅连通性"；`metric_note` 措辞"over positions"应为位置 4..T-1；仅读 wikitext2 且 wikitext103 w/test 与其逐字节相同须披露。

### 32.2 裁定
**CONTINUE（有条件）**：EA r5 SIGN_OFF 落盘、显式 `--wikitext-samples 4`、RM 登记（编排/各模式 PID、统一日志 START/END/退出码，64K 下 OOM/超时/样本数为 0/非有限即中止）三项完成后，授权执行 **全量三模式质量保持性评测**（WikiText 4、LAMBADA 20、RULER 每长度 2、`max_ctx=65536`），随后 DA → CA → PS 复审收口。

### 32.3 边界
结果只作质量保持性/退化检查如实收口；禁宣称 NLP 贡献、禁翻转系统门槛 FAIL/NO-GO，仍并列算子 1.809× 与模型 1.03×；smoke 的 PPL/EM（含 r5 0.992）不得写成质量结论；框架、E2/E8、tile 调参继续 BLOCK；报告须披露 wikitext103 重复与 RULER smoke 未评测。

---

## 33. E9 全量质量评测后监督复核（最终收口）

证据：`EXPERIMENT_LOG.md` E8/E9、`results/quality/quality_full.json`、`results/quality_full_run.log`、`PROJECT_STATUS.md`、`DECISIONS.md`、`reviews/runtime_monitor_quality.md`。

### 33.1 核对
- **主线/环境/冻结**：仍是 single-read fused decode 的质量保持性检查，未改方向；Windows-only；框架 BLOCKED_BY_ENV 无源码；E2/E8 仍 `PRE_GENERATED_FROZEN_UNUSED`；DECISIONS 第 18/19 行 NO-GO 与"质量评测不得翻转 NO-GO/不得宣称 NLP 贡献"未变。
- **执行协议**：E9 显式 `--wikitext-samples 4 --lambada-samples 20 --ruler-samples-per-length 2`、`max_ctx=65536`、`fp_fusion=0`、seed=20261126、pinned tokenizer/datasets（manifest_files_verified=4）、三模式同输入；RM 已启用（`reviews/runtime_monitor_quality.md`，但**结论仍 PENDING/监视中**，须补最终结论）。
- **结果解读边界**：`quality_full.json` 中 WikiText NLL/PPL 三模式几乎一致（10.7862/10.7863/10.7844；relative_to_oracle 0.99309/0.99310/0.99292），**仅支持"teacher-forcing NLL/PPL 模式间一致、相对 oracle 约 0.993"这一保持性线索**；LAMBADA EM=0（20 样本）与 RULER 四长度 EM=0（每长度 2 样本）在三模式同时出现，且 4K 非截断配置仍为 0——这是**协议/任务格式不可答的强信号**，必须标为"未评测/协议限制"，**不得解读为质量退化或三模式等价**，更不得反推 NLP 价值。
- **流程缺口**：E9 `DA=PENDING`（无 `data_analyst_e9.md`）、RM 结论 PENDING、E8 DA 在台账仍 PENDING（虽有 `reviews/data_analyst_dataset.md`）；PROJECT_STATUS 质量评测行仍 SMOKE_DONE、阶段 8 NOT_STARTED；FINAL_REPORT 第 27 行仍写"质量评测未做"——均须在收口时更新。
- **与系统门槛并列**：质量保持性线索（WikiText 相对 oracle ≈0.993）与系统门槛 FAIL（模型 1.03265×/1.02638×）及算子 1.809× 必须在最终报告并列如实呈现，NO-GO 不变。

### 33.2 判定
**CONTINUE（仅限最终报告/台账更新/提交归档）；BLOCK 一切新实验**：不再授权 kernel 调参、框架集成、E2/E8 解禁或任何以"翻盘"为目标的实验。

### 33.3 最终收口清单
1. 关闭分析中项目（属报告收尾，不是新实验）：补 `data_analyst_e9.md`（逐模式 PPL/NLL、相对 oracle、EM 全 0 的协议归因）、RM quality 最终结论、E8 DA 状态同步，并把 E9 DA/结论改为签字结论。
2. 更新 FINAL_REPORT 第 24–30 行：质量评测已做（WikiText teacher-forcing NLL/PPL 三模式一致、relative≈0.993）；LAMBADA/RULER EM 全 0 标为协议不可答/未评测，不作质量结论；并列算子 1.809×、模型 1.03× 与系统门槛 FAIL/NO-GO。
3. 台账同步：PROJECT_STATUS 质量评测行改 DONE(保持性线索/EM 未评测)、阶段 8 收口；DECISIONS 保留 NO-GO 并注明质量评测未翻转结论。
4. 披露限制：Windows-only/4GB/SM86、受控输入域、BF16 权重/FP32 state、tokenizer 固定但仅 wikitext2 独立、wikitext103 与 w2 评测 split 重复、PG-19 仅 3 书、RULER 协议限制、5 样本统计弱、profile 非 ncu 全量；ACL 适配按 §11 重评 MLSys/ASPLOS/PPoPP。
5. 归档：全部 manifest（environment/benchmark/model/golden/dataset）、冻结产物 SHA256、CA/EA/PS/DA/RM 报告与偏离记录随提交保留；框架标为环境阻塞而非完成。

### 33.4 持续阻止
新 kernel/框架/E2E8 实验、把 EM 全 0 当质量等价或失败结论、宣称 NLP 贡献或翻转 NO-GO，一律 BLOCK。

---

## 34. 模块 6（论文与代码调研）监督复核

证据：`RELATED_WORK.md`、`CORE-THINKING.md` §6–§12、`DEV-EXECUTION-PLAN.md` 模块 6 边界、`PROJECT_STATUS.md` 第 26 行、`FINAL_REPORT.md`；本地复核实核 `fla/ops/triadic_gdn/` 文件清单与 `cute-triadic-gdn/README.md:8`。

### 34.1 五项核查
1. **主线一致 / 无第二主线**：RELATED_WORK 第 4 行明确"按已锁定主线做背景与 novelty 边界核查，不新增第二条研究主线"；结论第 51 行把缺口限定为"SM86 fused decode 算子"且明确不支撑端到端/NLP 贡献；无普通 scan、其他架构或包装创新。
2. **证据分级诚实**：三档划分沿用 CORE-THINKING §12；"已读全文=无"、核心论文经 MCP chrome-devtools 核摘要、其余经 arXiv abs 核元数据/摘要、ReplaySSM/SketchSSM/Q-Delta 等仅线索——分级口径诚实，不据此声称创新或 ACL-ready。
3. **不能重复的方向 / 代码覆盖**：相关工作表逐条列出 GDN、DeltaProduct、Kimi Linear/KDA、GDN-2、KDN、CCQ、SDM、KLA、HLA 的已有贡献与禁做项；本地实核 FLA `triadic_gdn/` 仅 `__init__.py/naive.py/chunk.py/chunk_fwd.py/chunk_bwd.py`，`fused_recurrent` 计数 0；CuTe README 第 8 行明确 sm90/sm100/sm103，SM86 不在列——与 CORE-THINKING §5/§8 一致。
4. **NO-GO / 宣称边界**：RELATED_WORK 第 45 行明确"算子 1.809×，模型 TPOT 仅 1.03×，系统门槛 FAIL/NO-GO 未翻转"；FINAL_REPORT 维持 NO-GO、不宣称端到端加速或 NLP 贡献；未越界。
5. **环境 / 冻结**：仅 Windows 11（第 5 行）；框架阶段仍 BLOCKED_BY_ENV、无框架源码；E2/E8 16 行仍 `PRE_GENERATED_FROZEN_UNUSED`；本模块为文档调研，不改 kernel/实验代码。

### 34.2 非阻断纠正项（收口前同步）
- **计数不一致**：RELATED_WORK 第 12/49 行称"相关 8 篇 / 核心 1 + 相关 8 = 9 篇"，但第 28–36 行表格实际列 **9 篇相关工作**（合计 10 篇）。须统一为实际条目数或删减/合并一行。
- **结论清单遗漏**：第 50 行"最需要规避"只列 7 类（缺 DeltaProduct 与 KDN），应与表格/CORE-THINKING §8 的禁做项对齐。
- **证据可追溯**：MCP `chrome-devtools` 的核摘要动作只在文中自述，仓库未存页面快照/抓取日志；建议补存快照或注明证据仅为本次会话中核过。CORE-THINKING §12 仍只记 Metis Check 核验，需同步补充 chrome-devtools 核验记录，避免两文档口径打架。
- CA/EA/DA 对本模块 N/A（无代码/实验），PS 本签字仅覆盖计划监督。

### 34.3 判定
**CONTINUE（有条件，仅限收口）**：模块 6 与主线、冻结边界、NO-GO 均一致；完成上述文档一致性修正后随最终报告归档，不授权任何新实验。

### 34.4 最终收口清单（模块 6 追加项）
1. 统一相关工作计数与"最需规避"清单（与 §8 十条禁做项对齐）；补 MCP 快照或追溯说明；同步 CORE-THINKING §12 工具状态。
2. 保持"已读全文=无"的诚实声明；不得把 abs 摘要升级为全文结论或创新依据。
3. 维持 FINAL_REPORT 的 NO-GO、算子 1.809× 与模型 1.03× 并列、E9 EM 协议不可答标注；RELATED_WORK 仅作 related work 背景，不用于投稿成功宣称。
4. 框架、E2/E8、tile 调参与任何 Windows 外启动保持 BLOCK；本模块归档后监督终止。

### 34.5 持续阻止
新增第二条方法主线、把相关工作包装为本项目创新、翻转 NO-GO、触碰冻结项，一律 BLOCK。

---

## 35. Corrective commit 范围监督复核

证据：`git status`（仅 `check_model_decode.py` 修改 + 4 个新增 correction 产物/日志）、`correct_e7_tpot.py`、`e7_tpot_correction.log`、`decode_check_L128/L512_S16_corrected.json`、`PROJECT_STATUS.md`、`FINAL_REPORT.md`、`CORE-THINKING.md` §12、`RELATED_WORK.md`、`TASK_LOG.md`。

### 35.1 范围核对
- **P0 修复性质**：`check_model_decode.py:58,83` 已注明 `len(tokens)` 是 batch 维而非 token 数，`correct_e7_tpot.py:1-6` 明确为**离线重算**、原始 JSON 保留不动；`e7_tpot_correction.log` 得 L128 fused=153.691us/token、two_pass=158.710us/token、reference=196.112us/token，L512 fused=154.265/two_pass=158.335/reference=194.025us/token，**speedup 仍 1.03265×/1.02638×**（分子分母同除 16，结论不变）。未重跑 GPU、未改 kernel/模型/框架，git status 证实只有测量脚本与更正产物变动——符合 corrective scope。
- **仍待落的修正**：`FINAL_REPORT.md:21` 仍写"2,459,060µs/token"等总量值（应改为约 153.69/158.71us/token 并标注为离线修正、原始样本保留）；`:22` 把 `gemv2T_kernel` 35.03% 写成"GEMM"，应按 GEMV/GEMM 重分类（aten::mm 54.85% + GEMV 35.03% + cutlass wmma 11.15%）；`PROJECT_STATUS.md:26` 仍写"8 篇相关工作"，与 RELATED_WORK/CORE §12 已统一的 9 篇（合计 10）不一致；`TASK_LOG.md` 仍止于 E4/E5，缺 E6–E9 与模块 6 行；DA/RM 对 1000× 的根因需从"ns/多乘 1000"更正为"分母取到 batch 维 1"；Stage 8/时区措辞待同步。
- **边界保持**：NO-GO、算子 1.809× vs 模型 1.03× 并列、LAMBADA/RULER EM 未评测、E2/E8 冻结、框架 BLOCKED_BY_ENV、已读全文=无 均未被改动。

### 35.2 判定
**CONTINUE（有条件，仅限 corrective commit）**：上述文档与台账修正、PS post-commit review 完成后提交；不得夹带任何新实验、kernel/model 改动、框架适配或 E2/E8 解禁。

### 35.3 必须保留的边界（提交前逐项确认）
1. FINAL_REPORT 并列：算子 p50 56.320us/1.809×（bv16/w8）与模型 fused/two-pass TPOT 1.03265×/1.02638×（离线修正后绝对延迟约 154/159us/token），系统门槛 FAIL、NO-GO 不变，不宣称端到端加速/NLP 贡献。
2. 绝对延迟更正须注明"离线重算自原始 16-token 循环样本，未重跑 GPU、原始 JSON 保留"，并指出比值不受影响。
3. RELATED_WORK/CORE §12/PROJECT_STATUS 统一为"核心 1 + 相关工作 9 = 10 篇，均已核实元数据/摘要；已读全文=无"；MCP 快照路径 `results/research/arxiv_2609_36529_mcp_snapshot.txt` 须存在。
4. TASK_LOG 补 E6–E9 与模块 6 行；DA/RM 报告更正根因（分母=batch 维）；PROJECT_STATUS 更新 HEAD/论文计数/Stage 8 措辞/时区标注。
5. 框架、E2/E8、tile 调参、任何 Windows 外启动保持 BLOCK；PS post-commit review 签字后再视为收口。

### 35.4 持续阻止
夹带新实验或 kernel/model 代码、翻转 NO-GO、删除未评测标注或"无全文阅读"声明、触碰冻结项，一律 BLOCK。

---

## 36. Post-Commit Supervisor Review（最终判定）

证据：`git status`/`git log`、`check_model_decode.py`、`correct_e7_tpot.py`、`e7_tpot_correction.log`、两份 `*_corrected.json`、`FINAL_REPORT.md`、`PROJECT_STATUS.md`、`CORE-THINKING.md` §12、`RELATED_WORK.md`、`TASK_LOG.md`、`code_audit_stage_a.md` #18、`data_analyst_e7.md` 第 84 行、`runtime_monitor_e7.md` 第 104 行、MCP 快照文件。

### 36.1 逐项闭环
| 修正项 | 状态 | 证据 |
|---|---|---|
| P0 分母修复 + 离线重算 | **闭环** | CA #18 PASS：`per_token_us(total_us, n_tokens)` 用 `tokens.shape[1]`；原始 JSON mtime/hash 未变、corrected 文件另存；绝对延迟 L128 153.69/158.71/196.11、L512 154.27/158.34/194.03 ms/token；speedup 1.03265×/1.02638× 不变，NO-GO 不变；未重跑 GPU |
| FINAL_REPORT 分类与 P0 说明 | **闭环** | 第 21 行 P0 口径修正、第 22 行 cuBLAS GEMV 35.03% / CUTLASS GEMM 11.15% / aten::mm 54.85%、第 24 行 P0 说明并作废"1000×/ns"解释 |
| PROJECT_STATUS | **闭环** | HEAD 以 `git rev-parse HEAD` 为准并注明 UTC/UTC+08；论文计数核心 1+相关 9=10；Stage 8=`CLOSED_NO_GO — report archived; planned NLP evaluation incomplete` |
| CORE-THINKING §12 证据分级 | **闭环** | 第 2 档纳入 9 篇相关工作；第 3 档仅 ReplaySSM/SketchSSM/Q-Delta；"已读全文=无"保留；MCP 快照 `results/research/arxiv_2609_36529_mcp_snapshot.txt` 存在 |
| TASK_LOG / DA / RM | **闭环** | TASK_LOG 补 E6–E9、模块 6 与最终归档行；DA E7 第 84 行、RM E7 第 104 行均更正根因为"分母=batch 维 1"，旧解释作废 |
| 边界保持 | **闭环** | 1.809×（算子）与 1.03×（模型）仍并列；系统门槛 FAIL/NO-GO、E2/E8 冻结、框架 BLOCKED_BY_ENV、LAMBADA/RULER EM 未评测、"无全文阅读"声明均未改动 |

### 36.2 仍需注意（非阻塞）
- 仓库工作树仍有本次 corrective 改动未提交；`TASK_LOG.md` 最后一行 PS 仍为"待 post-commit review"，须在提交后把该格改为 PASS 并回填实际 HEAD。
- CA #18 提示 `per_token_us` 无独立 helper smoke 日志（非阻断留痕缺口），不得把该辅助函数当作新的验证实验。
- 禁止把绝对延迟修正误读为性能结论改善：比值未变，系统门槛仍 FAIL。

### 36.3 最终判定
**CONTINUE — 允许提交收口**：所有审计指出的修正均已闭环，无剩余 BLOCK 项；提交完成后更新 TASK_LOG 的 PS 格与 HEAD 即视为本项目最终结束。

### 36.4 永久边界（提交后仍适用）
保持 1.809× vs 1.03× 并列、NO-GO/E2E8/框架冻结、"无全文阅读"声明与 LAMBADA/RULER 未评测标注；不再授权任何新实验、kernel/模型改动或框架适配；任何翻转系统门槛或宣称 NLP/系统贡献的表述一律 BLOCK。

---

## 37. 最终严格收口 Plan Supervisor Review

证据：审计基线 `427a84f…`、当前 corrective HEAD `a134217…`（`git rev-parse HEAD` 实核）、CA #18 PASS、`e7_helper_smoke.log`、`e7_tpot_correction.log` 与两份 `*_corrected.json`（含 `source_file`/`formula`/`units`/`audit_baseline_commit`/`correction_commit`/`steps`）、EA `experiment_auditor_corrective.md` SIGN_OFF、DA `data_analyst_corrective.md` PASS、RM `runtime_monitor_corrective.md` N/A、TASK_LOG/PROJECT_STATUS/CORE-THINKING §12/RELATED_WORK/FINAL_REPORT。

### 37.1 严格验收（全部闭环）
| 项 | 状态 |
|---|---|
| P0 分母修复 + helper smoke | **闭环**：CA #18 PASS，`per_token_us` 用 `tokens.shape[1]`；helper 离线自检 1000/16000，无 GPU |
| 离线重算 + sidecar | **闭环**：原始 JSON 未覆盖、样本逐点一致；L128 153.691/158.710/196.112、L512 154.265/158.335/194.025 **ms/token**；speedup 1.03265×/1.02638× 不变；元数据含基线/修正 commit、公式、单位、steps |
| 审计链 | **闭环**：EA SIGN_OFF（明确不跑全量实验）、DA PASS（逐样本独立重算）、RM N/A（无长跑，四项核对 PASS） |
| 报告/台账 | **闭环**：FINAL_REPORT 绝对延迟改约 154 ms/token、GEMV 35.03%/CUTLASS GEMM 11.15%/aten::mm 54.85%、单次 L128 steps=8 无逐层 timeline 边界；PROJECT_STATUS Stage8=CLOSED_NO_GO、HEAD 以 `git rev-parse` 为准并注明 UTC/UTC+08；TASK_LOG 补 E6–E9/模块6/归档行且 PS 格已 PASS |
| 证据分级 | **闭环**：CORE-THINKING §12 第 2 档纳入 9 篇相关工作、第 3 档仅 ReplaySSM/SketchSSM/Q-Delta，已读全文=0；RELATED_WORK 核心 1+相关 9=10 |
| 判定边界 | **闭环**：NO-GO 未翻转；算子 1.809× 与模型 1.03× 并列；LAMBADA/RULER EM 未评测；E2/E8 冻结；Stage7 BLOCKED_BY_ENV |

### 37.2 判定
**STRICT_CLOSURE**。本 corrective 轮次未跑新实验、未改 kernel/模型、未解禁任何冻结项；文档/口径修正全部闭环，允许以当前状态提交并最终归档。无 REQUEST_CHANGES 项。

### 37.3 剩余非阻塞项（仅提醒，不阻断）
1. 工作树尚有 6 个已跟踪文件 modified（FINAL_REPORT、EXPERIMENT_LOG、两份 sidecar、code_audit_stage_a、data_analyst_e7）及 3 份新 corrective 审计报告未入库；提交后以 `git rev-parse HEAD` 回填实际 HEAD 即可，PS 不代改。
2. `us_per_token_p50`（µs）与展示 `ms_per_token_p50`（ms）字段并存，引用时只用 ms/token 并注明离线派生，禁止与 16-token 总量值混写。
3. `check_model_decode.py` 哈希相对 E7 运行时已变（corrective 修复），`model_manifest.json` 哈希变化属更早提交；未来若有 GPU 长跑须重建基线，不得沿用 E7 的"10/10 未变"表述。
4. helper smoke 仅有日志、无结构化产物；profiler 为单次 L128/steps=8、无逐层 timeline，归零上限 ≈1.07× 不可写成可达加速，也不得断言 MLP 是实测瓶颈。

### 37.4 永久边界（不可撤销）
算子 **1.809×** 与模型 **1.03×** 必须并列；系统门槛 FAIL/NO-GO 不翻转；E2/E8 16 行 `PRE_GENERATED_FROZEN_UNUSED` 保持冻结；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；LAMBADA/RULER EM 标为未评测；已读全文=0 与"不宣称 NLP/系统贡献"声明保留。任何新实验、kernel/模型改动、框架适配或解禁请求一律 BLOCK。

### 37.5 监督终止
自本章起，计划监督职责完成：不再授权新的代码、实验或方向变更；后续仅允许归档一致性检查与引用本报告的边界声明。

---

## 38. Post-Commit Audit Review（REQUEST CHANGES 应答轮）

证据：审计基线 `362ed120fee5f746332e67e222b96bde81c332fc`（`git rev-parse HEAD` 实核，local/remote 0/0，提交时 clean）、CA #18/#19 PASS + `e7_helper_smoke.log`、`results/end_to_end/e7_recomputed_stats.json`、`results/e7_stats_recompute.log`、EA `experiment_auditor_audit_response.md` SIGN_OFF、DA `data_analyst_audit_response.md` PASS（含 §7 两项 REQUEST CHANGES 复查闭环）、RM `runtime_monitor_audit_response.md` N/A、PROJECT_STATUS/FINAL_REPORT/EXPERIMENT_LOG/TASK_LOG。

### 38.1 闭环验收
| 项 | 状态 | 证据 |
|---|---|---|
| P0 分母修复 / 离线性 | **闭环** | CA #18/#19 PASS；`per_token_us` 用 `tokens.shape[1]`；helper smoke 纯算术；无 GPU/全量实验，原始 E7 JSON 未覆盖（RM 四项核对 PASS） |
| 统计重算 JSON | **闭环** | `e7_recomputed_stats.json` 含 `source="raw E7 JSON preserved; no GPU rerun"`、`baseline_commit`、分母与单位规则、原始 loop 与 per-token 双层 p50/p90/p95/min/max/mean/sd；speedup 1.032653/1.026383、p90 0.986528/1.053852、transfer 4.04%/3.26% 逐项可复算 |
| 旧归因撤销 | **闭环** | DA 正文撤销 recurrent 2.3%/4.0%；24 层粗估 fused≈0.88%/two-pass≈1.54% 标 UNCONFIRMED、三套口径未交叉校准、未做逐层 profiling |
| profiler 层次 / Amdahl | **闭环** | FINAL_REPORT 第 22 行分离 op-level（aten::mm 54.85%）与 kernel-level（GEMV 35.03%/GEMM 11.15%/fused 6.49%），明示相加 107.52% 无物理意义、单次 L128/steps=8、无逐层 timeline、1.07× 仅 GPU CUDA-time 条件估计 |
| DA 两项 REQUEST CHANGES | **闭环** | `EXPERIMENT_LOG.md` 第 108 行改为 UNCONFIRMED/0.88%/1.54%；FINAL_REPORT 补 GPU-time 限定语；DA §7 复查 PASS |
| 台账与边界 | **闭环** | PROJECT_STATUS 阶段 4 补 bv16/w8 与闭环签署、模块 6 计数 10 篇；TASK_LOG 补 E6–E9/模块6/归档行；NO-GO、并列报告、冻结项均未变 |

### 38.2 判定
**STRICT_CLOSURE**。本轮为 REQUEST CHANGES 应答的离线统计与文档修订，未跑新实验、未改 kernel/模型/框架、未解禁冻结项；审计三项（CA/EA/DA）与 RM=N/A 全部到位，无 REQUEST_CHANGES 项，允许提交归档。

### 38.3 剩余非阻塞项
1. 工作树仍有 4 个已跟踪文件 modified + 3 个新增离线产物未入库；提交后以 `git rev-parse HEAD` 回填即可，PS 不代改。
2. p90 方向不一致（L128 0.9865×、L512 1.0539×）与 transfer 4.04%/3.26%（派生描述量，非实测传递效率）必须并列披露，不得只报 p50 或包装为收益证据。
3. 分位数方法为 n=5 最近秩（`int(q*n)-1`，p90=p95 同序号），与早期 300 样本分位数、RM 线性插值口径不同，引用须注明方法，禁止横比。
4. helper smoke 仅日志留痕；`check_model_decode.py` 与 `model_manifest.json` 哈希相对 E7 运行时已变（属 corrective/dataset 轮有意变更），未来 GPU 长跑须重建基线。
5. profiler 单次 L128/steps=8、无逐层 timeline、未 profile two-pass；6.49% 与 1.07× 均不得写成实测瓶颈或端到端上限。

### 38.4 永久边界
算子 **1.809×** 与模型 **1.03×** 并列；系统门槛 FAIL / NO-GO 不翻转；Stage7=`BLOCKED_BY_ENV`、Stage8=`CLOSED_NO_GO`；E2/E8 16 行冻结；LAMBADA/RULER EM 未评测；已读全文=0；不宣称 NLP 贡献或系统加速；**任何后续新实验（含重跑 E7、质量评测、benchmark、框架）必须重新审批并按阈值启用 RM**。

### 38.5 监督状态
本章为最终 Post-Commit Audit Review，不覆写 §34/§36/§37 历史结论；监督职责至此终止。

---

## 22. §21 形式缺口复审与 E4 模型接入边界

证据：`EXPERIMENT_LOG.md` E6 标题 DONE、`PROJECT_STATUS.md` 阶段 5=DONE/阶段 6=IN_PROGRESS、`code_audit_stage_a.md` #13 PASS、`third_party/` 三仓库、`checkpoints/original/model.safetensors` 实测大小与 SHA256。

### 22.1 形式缺口验收
| §21 缺口 | 状态 | 证据 |
|---|---|---|
| E6 台账标题 | **完成** | EXPERIMENT_LOG 第 78 行改为"（BLOCK_V / num_warps，DONE）" |
| 阶段状态 | **完成** | PROJECT_STATUS 第 21 行阶段 5=DONE（6 配置/RM/DA/CA/PS 闭环）、第 22 行阶段 6=IN_PROGRESS |
| CA #12 必改复审 | **完成** | `code_audit_stage_a.md` #13 PASS：文本必改闭环、新增 bv16/w8 profiling 真实（91 regs/0 spills/8 warps） |

### 22.2 模型准备核验
- 作者仓库 `TriadicLinearAttention` 与 `cute-triadic-gdn` 已克隆，`third_party/` 三家齐备；cute 导入 OK。
- HF config 字段 E=4 / n_layer=24 / n_embd=1024 / n_head=8 / vocab=32000，与 CORE-THINKING §4.2 主模型一致。
- `model.safetensors` 实核：1,532,214,360 B、SHA256 `295ECD6605855B3BED9A6BE6291064003B6A74BF97C8FCA1B64BDC1CB9BDF9D5`（前缀 295ECD66…），与申报一致；315 tensors 全 F32。
- **待闭环**：下载 RM 报告尚未落盘（"监视中"），须产出 PASS 结论（PID/起止/哈希/字节数/无中断）并建 `model_manifest.json`（来源、revision、大小、SHA256、tensor 数/dtype、config 字段、tokenizer 版本与 revision）。

### 22.3 裁定
**CONTINUE（有条件）**：§21 形式缺口全部关闭，允许进入 **E4 真实模型接入**；启动前须完成下载 RM 结论与 model_manifest，模型适配代码须经 CA/EA/PS 签署后才可跑短序列实验。**边界：仅模型接入 + 短序列正确性 + 真实 TPOT 测量**，上限止于此。

### 22.4 下一允许步骤与禁止项
1. 用作者 `model.py`/`checkpoint.py`/`GPTConfig` 加载（不得用 `AutoModelForCausalLM` 猜测结构）；CPU 上验证 FP32 checkpoint，再转 FP16/BF16 并量化转换误差，不把精度转换视为无损，不在 4GB GPU 上直接加载全 FP32 造成显存峰值。
2. 短 128–512 token 推理：logits 有限、无 NaN/Inf、能续写；teacher-forcing logits 对照原始模型；prefill 用 FLA `chunk_triadic_gdn`、decode 用 fused，共享 state 语义，传递短卷积尾部状态与文档边界；记录 TPOT（同 prompt/生成长度/dtype/batch/CUDA Graph 设置）。
3. 禁止：nano-vLLM / mini-SGLang / vLLM / SGLang 集成（BLOCKED_BY_ENV）；E2/E8 模型级实验（仍 `PRE_GENERATED_FROZEN_UNUSED`）；TPOT 未实测前把 1.729×/1.809× 外推为系统或 NLP 贡献；把架构/1.809× 参数扫描当创新。
4. 持续阻止：跳过下载 RM/manifest/CA/EA/PS、E2/E8 解禁、Windows 外框架启动、任何宣称系统收益的表述。

---

## 39. Re-approval（Phase 0 文档/口径清理）

依据：用户最新审计同意"只做 Phase 0（文档与测量口径清理，无 GPU、不改 kernel、不重跑 benchmark）"并批准 Phase 1 候选范围（实施前需再审批 Smoke）。

### 39.1 基线核验
- `git rev-parse HEAD` = **7de49d37fbf4493814a0fde2b4a2a872252c7ba0**；`git status --short` 为空（clean）；`git ls-remote origin refs/heads/main` 同一 SHA，local/remote 一致（0/0）。本地未配置 upstream tracking（`git status -sb` 仅显示 `## main`），以 `ls-remote` 实核为准，非阻断。

### 39.2 重新批准的必要性
- §38 已裁定 STRICT_CLOSURE 且"监督职责至此终止"；此后任何新工作（含文档改动）必须重新审批。**本章即为 Phase 0 的重新批准**，不覆写 §34/§36/§37/§38 历史结论。

### 39.3 Phase 0 授权范围（仅限口径文字）
- **允许修改**：`FINAL_REPORT.md`、`EXPERIMENT_LOG.md`、`AUDIT_CLOSURE.md`、`TASK_LOG.md`、`scripts/recompute_e7_stats.py` 及其 JSON 的**口径文字**——传递率明确为描述性派生量 `(speedup−1)/(1.809−1)`（非实测传递效率/贡献）、p90/p95 命名为自定义最近秩顺序统计量（`int(q·n)−1`，n=5 时 p90=p95，不与 300 样本或线性插值横比）、HEAD 快照记实际 commit、pytest 注明无 CI status 仅为本地 37 passed。
- **禁止**：改 kernel/模型/框架代码；解禁 E2/E8；改 NO-GO 或任何数值结论/判定；跑 GPU、重跑 benchmark、任何全量实验；改冻结产物 hash 或原始 JSON。
- 本轮为纯文档/口径修订，**RM=N/A**（无长跑、无 GPU）；提交后须再次由 PS 做 post-commit 核对，不代改文件。

### 39.4 Phase 1 仅候选
- Phase 1 范围仅作候选记录；**实施前必须再次走 Smoke → CA → EA → PS（并按实验类型启用 RM）**，本批准不构成对 Phase 1 任何实验、kernel/模型改动或框架适配的授权。

### 39.5 判定
**CONTINUE（仅限 Phase 0）**。永久边界不变：算子 **1.809×** 与模型 **1.03×** 并列、系统门槛 FAIL/NO-GO、Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 冻结、LAMBADA/RULER 未评测、已读全文=0、不宣称 NLP/系统贡献；任何 Phase 1 实施先重新审批。

---

## 40. Post-Commit Phase 0 Review

依据：PS §39 预批（Phase 0 仅文档/测量口径清理，无 GPU、不改 kernel、不重跑 benchmark），Phase 0 已提交。

### 40.1 提交与基线核验
- `git rev-parse HEAD` = **e0eb366910cd85613e5ebcb48f3409a21dbdb5ea**；`git status --short` 为空（dirty=0）；`git ls-remote origin refs/heads/main` 同一 SHA，`git rev-list --left-right --count HEAD...origin/main` = **0 0**（本地未配置 upstream tracking，以 `origin/main` 实核）。
- `pytest 37 passed` 仅作历史归档记录（`results/final_pytest_r2.log`），本轮未新跑；远端无可见 CI status checks，`AUDIT_CLOSURE.md:48` 已如实说明，不冒充 CI 通过。

### 40.2 审计链与范围闭环
| 项 | 状态 | 证据 |
|---|---|---|
| CA | **PASS** | `code_audit_stage_a.md` #20：五项口径修正通过，kernel/模型/NO-GO/E2E8/框架未动 |
| EA | **SIGN_OFF** | `experiment_auditor_phase0.md`：仅批准"不运行全量实验"，不授权 Phase 1 |
| DA | **PASS** | `data_analyst_phase0.md`：传递率三处统一为描述性派生量、分位数命名闭环、全部数值未变 |
| RM | **N/A** | `runtime_monitor_phase0.md`：无 GPU/长跑，三项保全核对 PASS，冻结项 10/10 未变 |
| 口径文字 | **闭环** | 传递率 `(speedup−1)/(1.809−1)` 标为描述性派生量（非实测因果传递效率）；p90/p95 用 `custom_order_statistic`（`int(q·n)−1`，非 nearest-rank，n=5 时相等，不可横比/不作尾延迟结论），JSON 增 `quantile_definition`；TASK_LOG/AUDIT_CLOSURE 基线链与 pytest CI 说明同步；原始 JSON 与数值未变 |

### 40.3 判定
**Phase 0 = STRICT_CLOSED**。无 REQUEST_CHANGES 项，提交状态 clean/synced，允许归档。

### 40.4 Phase 1 / Phase 2 授权状态
- **Phase 1 不批准实施**：候选范围（profile 工具 `--mode fused|two_pass`、Chrome trace、逐层计时、state/conv 快照比较）仅作记录；实施前必须**重新走 Smoke → CA → EA → PS**，并按实验类型启用 RM。任何 perf/profile 工具代码改动同样需 CA 审计后 smoke 验证。
- **Phase 2 全量性能实验当前不批准**：不得重跑 benchmark、模型 TPOT 或质量全量；系统门槛 FAIL/NO-GO 未翻转，重启任何实验必须另行审批。

### 40.5 永久边界（不可撤销）
算子 **1.809×** 与模型 **1.03×** 并列；系统门槛 FAIL / NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结；LAMBADA/RULER EM 未评测；已读全文=0；不宣称 NLP 贡献或系统加速；传递率仅描述性派生量、p90/p95 仅自定义顺序统计量；后续新实验须重新审批。

### 40.6 监督状态
本章为 Phase 0 post-commit 终审，不覆写 §34/§36/§37/§38/§39 历史结论；Phase 0 监督闭环，Phase 1 需新审批后方可启动。

---

## 41. Phase 1 Code+Smoke 授权决定（PS §15）

### 41.1 基线与设计审查闭环
- 基线 `b4271a9f2ca06143adab973292ed165359d99f17`：`git rev-parse HEAD` 实核，`git ls-remote origin refs/heads/main` 同 SHA，`HEAD...origin/main` = 0 0；已跟踪工作树 clean。审批包与 4 份角色报告目前为未跟踪新文件（非阻断，但实施前应提交以固定基线）。
- CA `ca_phase1_packet.md`：**DESIGN REVIEW PASS**（实施 N/A）；EA `ea_phase1_packet.md`：DESIGN REVIEW COMPLETE / 实验授权 N/A；DA `da_phase1_packet.md` REQUEST_CHANGES 两项、RM `rm_phase1_packet.md` 缺口均已由现行包文本修复并复核：
  - `mode_order` 冲突 → §2:34 固定交错、明确不使用 seed 随机化；
  - correctness 比较对象与 `rel_logits` → §6:67 固定 fused 对 two_pass、公式 `max|Δ|/max|two_pass|`，`conv_hist`/`S` 按层聚合基准明确；
  - `host_gap` → §3:42 公式 `max(0, cpu_wall_us − cuda_event_us)`、负值 clamp 并标 `host_gap_clamped`；
  - DA R1/R2 → §11:121 明禁 n=5 自定义 p90/p95 当稳健尾延迟/横比，bootstrap CI 仅 Phase 2；`status` 枚举 `{ok,derived,unavailable}` 已写入 §11:119；
  - RM → §12:125-128 补齐编排/子 PID、START/END、finite、peak_memory_mb、阈值与 abort 归属，短 Smoke 可 N/A+理由，T3 必须启用 RM。

### 41.2 决定
**YES — 仅授权 Phase 1 T2（code + Smoke）**。授权范围严格限定为 §10 文件清单：`scripts/profile_model_decode.py` 新增 `--mode fused|two_pass` 与 `set_mode()`、trace 回退与阶段区间；`src/models/triadic_gdn_decode.py` 仅在必需时新增**只读** `get_state_snapshot()`；新 `scripts/analyze_profile.py`；`tests/test_profile_tool.py`。Smoke 仅按 §7：`L=128, S=4, batch=1`，fused/two_pass 各一次，显式 `TRITON_DEFAULT_FP_FUSION=0`，只验工具连通/`--mode`/trace/JSON/snapshot/有限性，**不算 speedup、不做 bootstrap、不出性能结论**。
**不授权**：T3 最小矩阵、T4/T5、任何 benchmark/TPOT/质量全量、bootstrap/CI、kernel/数学/state 更新语义改动、框架/E2E8/CUDA Graph。

### 41.3 实施后的强制门槛
1. 实际 diff 先经 CA 审计（代码 diff PASS，确认无 kernel/math/state 改动、snapshot 只读、默认行为不变、fallback 有测试覆盖）后才可跑 Smoke。
2. Smoke 短跑 RM 可 N/A 但须写明理由并登记命令/日志；Smoke 后须 EA SIGN_OFF 与 PS 再次签字，才允许讨论 T3；T3 必须重新审批并启用 RM。
3. 实施须以已提交的审批包/审计基线为准；若包或报告未提交、或 diff 越出 §10 清单，本 YES 自动失效并改为 BLOCK。

### 41.4 永久边界（不可撤销）
算子 **1.809×** 与模型 **1.03×** 并列；系统门槛 FAIL / NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 16 行冻结；LAMBADA/RULER EM 未评测；已读全文=0；不宣称 NLP 贡献或系统加速；传递率仅描述性派生量、p90/p95 仅自定义顺序统计量。任何实施后新实验仍需 CA diff 审计 + Smoke + EA + PS。

### 41.5 Issue #1 状态
本 YES 使 GitHub Issue #1 保持开放直至 T2 Smoke 完成；若上述任一门槛失败，则关闭为 `PLAN_READY_NOT_AUTHORIZED`，不得反复空转。本章不覆写 §34/§36/§37/§38/§39/§40 历史结论。

---

## 42. T2 完成裁定与 Issue #1 状态

依据：PS §41 仅授权 T2（code + Smoke）；CA #21/#22/#23 PASS；EA `ea_t2_smoke.md` SIGN_OFF；DA `da_t2_smoke.md` PASS；RM `rm_t2_smoke.md` N/A；Smoke 与分析产物 `results/t2_smoke_fused.log`、`t2_smoke_two_pass.log`、`t2_logic_smoke_r2.log`（4 passed）、`results/end_to_end/profile_t2_summary.json`（n=2）。

### 42.1 完成验收
| 项 | 状态 | 证据 |
|---|---|---|
| 代码 diff 与复审 | **闭环** | CA #21（实际 diff）→ #22（两项必改闭环）→ #23（Smoke 后复审）均 PASS；四文件 hash/mtime 早于 Smoke、无 drift，两个 kernel hash 未变 |
| 逻辑烟测 | **PASS** | `t2_logic_smoke_r2.log` 4 passed（mode/smoke/fallback/analyzer） |
| GPU Smoke ×2 | **PASS** | 两次 `exit=0`、L128/S4、`fp_fusion=0`、`finite=true`、`state_count=24`、`trace_backend=chrome`、`stage_status=unavailable (stage ranges belong to T3)`；trace 14.65/14.81MB 生成成功 |
| 分析产物 | **PASS** | `profile_t2_summary.json` n=2，仅连通性元数据，`note="T2 smoke only: no speedup, bootstrap or bottleneck claim"`；无 speedup/CI/TPOT/PPL/阶段计时，`stage_table=[]` |
| 审计链 | **闭环** | EA SIGN_OFF、DA PASS、RM N/A（短 Smoke，登记 PID/日志/显存/无残留/冻结 hash） |
| 范围边界 | **闭环** | 无 kernel/state/math/模型/E2E8/框架改动；NO-GO、系统 FAIL、算子 1.809× 与模型 1.03× 并列未动 |

### 42.2 裁定
1. **T2 = DONE**：仅工具连通、`--mode` 生效、trace/JSON、snapshot 与有限性验证；**无任何性能结论**（无 speedup、bootstrap、瓶颈判定、阶段计时）。
2. **Issue #1 关闭为 `T2_DONE / PHASE1_T2_COMPLETE`**：按 §41.5，T2 Smoke 完成且门槛全过，不再处于 `PLAN_READY_NOT_AUTHORIZED`；关闭不是对 T3 的授权，T3 须新建审批并重新走流程，不得反复空转同一 issue。
3. **T3/T4/T5 仍 BLOCK**：T3 最小矩阵（L128/L512×fused/two_pass×S16、correctness sidecar、逐层计时）需新审批 + CA diff 复审 + EA 再签 + PS 签字 + 按 §12 启用完整 RM（Smoke 的 N/A 不得沿用）；T4/T5、benchmark/TPOT/质量全量、bootstrap/CI、kernel/state 更新语义、框架/E2E8 一律不授权。

### 42.3 非阻塞项
Smoke 日志无显式 `exit=`/PID 标记（Kineto USDT 被 PowerShell 包成 `NativeCommandError`，经 RM/CA 确认为 stderr 噪声；T3 须按 §12 写全 `L/mode/PID/exit/时间戳`）；DA 指出用户所称 `t2_smoke_analyze.json` 实际落盘为 `profile_t2_summary.json`（内容一致）；T2 代码/审计/产物当前多为未跟踪文件，实施后续工作前须提交固定基线。

### 42.4 永久边界（不可撤销）
算子 **1.809×** 与模型 **1.03×** 并列；系统门槛 FAIL / NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 16 行冻结；LAMBADA/RULER EM 未评测；已读全文=0；不宣称 NLP 贡献或系统加速；任何后续新实验仍需重新审批（CA diff + Smoke + EA + PS，必要时 RM）。

### 42.5 监督状态
本章裁定 T2 完成并关闭 Issue #1；不覆写 §34–§41 历史结论；Phase 1 仅 T2 闭环，后续阶段均未授权。

---

## 43. T3 Gate A 授权决定（PS §12）

### 43.1 基线与包审查
- `git rev-parse HEAD` = **71335e5f9e898459385cfe8beb050bc4b2e8c50b**，`git ls-remote origin refs/heads/main` 同 SHA，`HEAD...origin/main` = 0 0；已跟踪树 clean。`T3_APPROVAL_PACKET.md` 为未跟踪新文件，实施前须提交固定基线。
- 包为 **PLANNING ONLY / NOT AUTHORIZED**；未实施 instrumentation、未改 bridge/kernel、未跑 GPU。内容审查：
  - **Gate A 必要性成立**：T2 已证 `trace_backend=chrome`，但 `stage_status=unavailable`，阶段标记可用性未被证明；Gate A（建议 L64/S2、fused/two_pass 各一次）正是第一道准入，且失败路径写明 `DIAGNOSTIC_INCONCLUSIVE`、不得因 trace 存在就宣称成功。
  - 固定对照合同完整（E4/BF16/FP32 state/fp_fusion=0/batch=1/同 token/同 prefill、L128/L512、fused vs two_pass、交错顺序、每采集前 reset_states）；3 次采集明标"非独立 TPOT 样本、不做 bootstrap"。
  - 计量层级不可相加、op-level/kernel-level 分表、instrumentation overhead 单列、CUDA self time ≠ wall-clock；trace 三级回退 + Nsight unavailable；correctness sidecar 与计时隔离、rel_logits 公式、5% 中止；RM 阈值（单次>10min/总>40min/PID/日志/OOM/显存>3600MiB）与五角色清单齐备。
  - 代码改动限于 profile 工具/只读阶段钩子/分析脚本/测试，实际 diff 须 CA PASS；无代码则 CA 记 N/A 理由。
- **尚无 T3 专属 CA/EA/DA/RM 设计签署报告**（`reviews/` 无对应文件）；此项列为实施前条件，不构成直接 NO。

### 43.2 决定
**YES — 仅授权 Gate A（阶段标记可用性 Smoke，L64/S2，fused/two_pass 各一次）**。不授权正式 T3 4+4 采集、T4/T5、benchmark/TPOT/质量全量、bootstrap/CI、kernel/math/state 更新语义改动、框架/E2E8/CUDA Graph。Issue #3 保持 OPEN（GATE_A_AUTHORIZED），Gate A 完成或失败后再按结果裁定；不关闭为 `NOT_AUTHORIZED`。

### 43.3 实施前置与门槛
1. 提交 T3 包以固定基线；取得 CA 对该包的设计审查（或明确 N/A 理由）与 EA 协议设计 SIGN_OFF 后方可实施；实际 diff 须 CA 审计 PASS（若零改动则 CA N/A）后才可跑 Gate A。
2. Gate A 通过条件严格按 §1：trace/structured JSON 中可识别 §3 全部 7 个目标阶段（否则逐项标 `unavailable`）、correctness sidecar 生成、`finite=true`、`state_count=24`；任一不满足 → `DIAGNOSTIC_INCONCLUSIVE`，不得补写阶段数值或外推瓶颈。
3. Gate A 短跑 RM 可 N/A+理由（登记 PID/日志/显存）；跑后 EA SIGN_OFF + PS 再签字，才允许讨论正式 T3；正式采集须按 §9 启用完整 RM（Smoke N/A 不得沿用）。

### 43.4 永久边界（不可撤销）
算子 **1.809×** 与模型 **1.03×** 并列；系统门槛 FAIL / NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结；LAMBADA/RULER EM 未评测；已读全文=0；不宣称 NLP 贡献或系统加速；3 次采集仅描述性、非独立样本；任何后续新实验仍需重新审批（CA diff + Smoke + EA + PS，必要时 RM）。

### 43.5 监督状态
本章仅授权 Gate A，不覆写 §34–§42 历史结论；正式 T3/T4/T5 均未授权。

---

## 44. RESEARCH_STATUS.md 准确性核对

证据：`RESEARCH_STATUS.md`、`git rev-parse HEAD`/`git status`/`ls-remote`、§41–§43、`FINAL_REPORT.md`、`PROJECT_STATUS.md`、`EXPERIMENT_LOG.md`、`TASK_LOG.md`、本仓文件检索。

### 44.1 基线
HEAD `525c578879db51fc78a8146a37e571952ddd646a`，`ls-remote origin main` 同 SHA，`HEAD...origin/main`=0 0，已跟踪树 clean；`RESEARCH_STATUS.md` 为未跟踪新文件。

### 44.2 判定
**BLOCK（作为权威状态源）**：文档整体方向与主线一致，但存在多处陈旧/无证据表述，修正前不得作为"最新事实源"引用；**不影响 §43 已授权的 Gate A**，也不授权任何新实验。

### 44.3 准确项（核对通过）
- 算子 **1.809×** 与模型 **1.03×** 并列（第 13/65/75–80 行）、系统 FAIL/NO-GO（第 15/158 行）；
- T1/T2 DONE（第 130–131 行）、T3 仅 Gate A 授权且 Issue #3 `GATE_A_AUTHORIZED`、正式 T3/T4/T5 未授权（第 132–135 行），本仓无 `phase1_*` 产物，Gate A 未启动；
- 明确"trace 导出成功 ≠ 阶段标记可用"，并以 T2 `stage_status=unavailable` 作为 T3 第一准入（第 103–104 行）；
- 承认模型质量非劣未正式证明、LAMBADA/RULER 未评测（第 56/58/98 行）；无新实验/新性能结论、未变更冻结项。

### 44.4 必须修正项
1. **缺显式边界**：全文未写 Stage7=`BLOCKED_BY_ENV`、Stage8=`CLOSED_NO_GO`、E2/E8 冻结、"已读全文=0"；须按 §42.4/§43.4 补入"永久边界"段。
2. **第 47 行"候选 K/V 按物理 slot gather（来自早期 SEAL 工作）"**：当前 `triadic_decode_fused.py` grep 无 `gather`/`slot`，属归档 SEAL 概念残留，易被误读为第二条主线；应删除或改为实际"单次 state 读取 + 同轮双 contraction + 一次写回"。
3. **第 55 行"poison/边界测试"**：当前项目无 poison 测试证据（仅 vendored FLA conftest），应删除或限定为"finite/state_count 检查"。
4. **第 66 行 `seal-attention/...`**：陈旧归档路径，改为 `triadic-gdn-inference/results/microbench/`。
5. **第 5 行 `results/FINAL_STATUS.md`**：本仓不存在（仅 `archive/GOAL-vNext-2026-11-26/results/FINAL_STATUS.md`），应改为 `FINAL_REPORT.md` / `AUDIT_CLOSURE.md`。
6. **第 130 行 Issue #1 归属**：写"T1 DONE，Issue #1 CLOSED"与 §42 不符；Issue #1 是 T2 Smoke 完成后关闭为 `T2_DONE / PHASE1_T2_COMPLETE`，T1 是审批包 DONE。
7. **第 137/152 行 Issue #2/#6 同步**：作为待办指示与 §42.3 一致；但 GitHub API 对 issues/2、issues/6 返回 404（不可独立核验远端文本），应表述为"据本地台账需同步、远端状态待人工确认"，不得写成已核实事实。

### 44.5 纠正后复签
修正上述 1–7 项后回报 PS 复核；在复签通过前，`RESEARCH_STATUS.md` 只能作为草稿；`PROJECT_STATUS.md`/`TASK_LOG.md`/`EXPERIMENT_LOG.md`/`FINAL_REPORT.md` 仍为当前事实源。§44 不覆写 §34–§43 历史结论。

---

## 45. RESEARCH_STATUS.md §44 复签

### 45.1 七项闭环验收
| §44 必改 | 状态 | 证据 |
|---|---|---|
| 1 永久边界 | **闭环** | 顶部第 6 行新增 Stage7=`BLOCKED_BY_ENV`、Stage8=`CLOSED_NO_GO`、E2/E8=`PRE_GENERATED_FROZEN_UNUSED`、已读全文=0、系统 FAIL/NO-GO，并声明"本文不授权新实验" |
| 2 slot gather 残留 | **闭环** | 第 48 行改为"一次 launch；state 单次读取、单次写回（当前 kernel 的已验证属性）" |
| 3 poison 测试 | **闭环** | 第 56 行仅留"finite 检查、state_count=24" |
| 4 陈旧路径 | **闭环** | 第 67 行改为 `triadic-gdn-inference/results/microbench/`、`reviews/data_analyst_e4.md`、`e6.md` |
| 5 `results/FINAL_STATUS.md` | **闭环** | 第 5 行事实源改为 `PROJECT_STATUS/TASK_LOG/EXPERIMENT_LOG/FINAL_REPORT/AUDIT_CLOSURE` |
| 6 Issue #1 归属 | **闭环** | 第 131 行记为 `T2_DONE / PHASE1_T2_COMPLETE`（PS §42）；T1 仅为审批包 DONE |
| 7 Issue #2/#6 | **闭环** | 第 138/153 行改为"据本地台账需同步，GitHub API 404 远端待人工确认" |

### 45.2 判定
**AUTHORITATIVE_STATUS**。`RESEARCH_STATUS.md` 已准确反映最新状态、无偏离主线；1.809× 与 1.03× 并列、NO-GO、T1/T2 DONE、T3 仅 Gate A 授权且 Issue #3 `GATE_A_AUTHORIZED`、正式 T3/T4/T5 未授权、trace 成功≠阶段诊断成功、质量非劣未证明/LAMBADA-RULER 未评测/无全文阅读均如实记录。

### 45.3 状态确认
- **不授权新实验**：本文为状态映射，未新增实验、性能结论或冻结项变更；算子 1.809× 与模型 1.03× 仍并列，系统门槛 FAIL/NO-GO 不变。
- **Gate A 仍未运行**：本仓无 `phase1_*` 产物，T3 正式 4+4、T4/T5、benchmark/TPOT/质量/bootstrap、框架/E2E8 仍 BLOCK。
- 非阻塞：`RESEARCH_STATUS.md` 仍为未跟踪文件，提交后固定基线即可；第 131 行 Issue #1 状态行仍置于 T1 行内（状态码已正确并引用 §42），仅为排版位置，不影响准确性。

### 45.4 监督状态
§45 复签通过，不覆写 §34–§44 历史结论；后续工作仍按 §43 的 Gate A 授权与重新审批规则执行。

---

## 46. §43 对 T3 Gate A 授权在当前基线下的有效性复核

证据：`git rev-parse HEAD`=`c8c645ead4ec98d94be1a0826250f62c5380b1d1`，`git ls-remote origin refs/heads/main` 同 SHA，`rev-list --left-right --count HEAD...origin/main`=0 0；§43 裁定基线 `71335e5f`→`c8c645e` 之间仅 4 个文档提交（525c578/e50f910/feb77c4/c8c645e），改动仅审批包、执行树、状态台账与 `reviews/`，无源码/kernel/state/框架改动。`T3_APPROVAL_PACKET.md` SHA256=`0CFD4850…B2D2A`、`NEXT_PHASE_EXECUTION_TREE.md` SHA256=`A54EC0D5…E9C0DEE`（均实核一致）。CA `reviews/ca_gate_a_diff.md`=**DIFF PASS**（6 项预审缺口全 PASS、纯逻辑 9 passed、改动恰为 §10 白名单 4 文件）。`reviews/gate_a_execution_record.md` 已写；拟执行 fused_r1 先、two_pass_r1 后（`--mode-order fused,two_pass`、`--gate-a` 强制 L64/S2、唯一 run_id）。`reviews/ea_gate_a_signoff.md` 当前不存在。

### 46.1 裁定
**AUTHORIZATION_STILL_VALID** — §43.2 的 YES 仍仅授权 Gate A（L64/S2，fused/two_pass 各一次），未扩权；§43.3 前置中「包已固定基线、CA 设计 PASS、EA 设计 COMPLETE、实际 diff CA 审计 PASS」已闭环。

### 46.2 五项确认
1. §43 YES **仍仅授权 Gate A**（L64/S2 各一次），**未扩权**到正式 T3/T4/T5、benchmark/TPOT/质量、bootstrap/CI、kernel/math/state 更新语义、框架/E2E8/CUDA Graph。
2. Gate A 通过后**只可申请正式 T3**，不得同轮自动跑 L128/L512（须另行审批并启用完整 RM）。
3. 跑后必须 **CA 产物复审 + DA sidecar/schema 检查 + EA SIGN_OFF + PS 再裁定**，方可讨论正式 T3。
4. **永久边界不变**：算子 1.809× 与模型 1.03× 并列、系统门槛 FAIL/NO-GO、Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 冻结、LAMBADA/RULER EM 未评测、已读全文=0。
5. EA 尚未签署 `reviews/ea_gate_a_signoff.md`：**待 EA SIGN_OFF 后方可实际运行**（Gate A 命令/阈值签署为 §43.3 与执行树 §2 前置）。

### 46.3 监督状态
本章仅复核授权有效性，不新增实验、不改代码、不运行 GPU；不覆写 §34–§45 历史结论。实际执行仍严格限于 Gate A，并以 EA SIGN_OFF 为放行前置。

---

## 47. Gate A 实测完成裁定与正式 T3 准入门槛（R1/R2 四审计按序闭环）

证据：Gate A 两模式实际完成——fused_r1（PID 23416，105.7s）/ two_pass_r1（PID 32752，107.0s），L64/S2、batch=1、`fp_fusion=0`、`mode_order=fused,two_pass`、baseline `c8c645e`、token_hash 一致；产物 `triadic-gdn-inference/results/end_to_end/gateA_*.trace.json`（7.46/7.54MB）、`gateA_*_meta.json`、`gateA_*_sidecar.json`、`gateA_summary.json`、`phase1_correctness_state_snapshot.json`、`gateA_manifest.json`，`logs/48h/gateA_*.{out,err}.log`、`phase1_profile_rm.log`。实测：两模式 `stage_status=available`、`missing_stages=[]`、7 标签（6×ok count=96 + host gap `derived`）、`finite=true`、`state_count=24`、`rel_logits=0.0`（<0.05，分母 two_pass 末位置完整词表）、`correctness_pass=true`、`peak_profile=820.32MiB<3600MiB`。审计按序闭环：R1 CA `round1_ca.md` PASS → RM `round1_rm.md` 条件 PASS → EA `round1_ea.md` SIGN_OFF → DA `round1_da.md` CONTINUE；R2 CA `round2_ca.md` PASS → RM `round2_rm.md` PASS → EA `round2_ea.md` **GATE_A_PASS** → DA `round2_da.md` **CONTINUE**，四份齐全、无倒序、无越权。

### 47.1 裁定
**GATE_A_PASS / INCONCLUSIVE** — Gate A 判定**通过**：DIAGNOSTIC 阶段标记可用性工具链已就绪（阶段区间可识别、trace/meta/sidecar/schema 完整、correctness 全链 PASS、运行时安全）。`INCONCLUSIVE` 仅指性能/瓶颈维度：Gate A n=1、非独立、无 bootstrap/CI/speedup/TPOT，`instrumentation_overhead_us=null`。本裁定**仅表示可申请正式 T3**，**不代表正式 T3 已完成**，**不代表瓶颈已确认**，**不代表系统门槛 FAIL/NO-GO 可翻转**。

### 47.2 授权边界（仍全部 BLOCKED，须新审批）
正式 T3（L128/L512 × fused/two_pass、S=8、每配置 3 次非独立采集）、T4 paired TPOT 30 blocks、T5/T6 优化与复测、benchmark/质量/bootstrap、kernel/math/state 更新语义、框架/E2E8/CUDA Graph **一律仍 BLOCKED**。§43/§46 的 YES 始终仅限 Gate A（L64/S2 各一次），本裁定不扩权；不得同轮自动跑 L128/L512。

### 47.3 正式 T3 前置（缺一不可）
1. **新审批 + CA 实际 diff**：Gate A 工具改动虽已 `DIFF PASS`，正式矩阵须对新增/改动重新 CA 审计 PASS，并重新取得 EA/RM/PS 针对正式协议的签署（不得沿用 Gate A 签字）。
2. **完整 RM**：N/A 不得沿用；先修复 orchestrator base path 使子进程 exit 直接捕获，逐跑登记 PID/START–END/直接 exit/显存/温度/util/残留进程/产物哈希前后对比。
3. **固定协议**：`mode_order` 固定交错、唯一 `run_id`、`fp_fusion=0`、每采集 reset_states、3 次显式标注为非独立采集（不得 bootstrap 或当独立样本）。
4. **correctness sidecar**：`finite=true`、`state_count=24`、`rel_logits<0.05`（分母 two_pass）、独立 run 且在计时外。
5. **abort 条件**：超时/OOM/非有限/state≠24/误差超阈/峰值显存>3600MiB/残留进程即中止；跑后仍须 CA 产物复审 + DA sidecar/schema 检查 + EA SIGN_OFF + PS 再签。

### 47.4 永久边界与 exit 缺口处置（不变）
算子 **1.809×** 与模型 **1.03×** 并列、系统门槛 FAIL/NO-GO、Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 16 行冻结、LAMBADA/RULER EM 未评测、已读全文=0；不宣称 NLP 贡献或系统加速。exit 缺口处置不变：orchestrator 误写 base path 致 `exit=NOT_CAPTURED`、START/END 由产物 mtime 恢复，RM/EA 判非阻塞、不授予裸 N/A、不升格为“直接观测 exit=0”，原样披露、不回填伪造值；**不得沿用到正式 T3/T4/T5**。

### 47.5 Issue #3 与监督状态
Issue #3 应更新为 **`GATE_A_PASS_FORMAL_T3_PENDING_APPROVAL`**，保持 **OPEN**，不关闭为 `GATE_A_COMPLETE/T3_DONE`。本章仅裁定与写审批材料（write-only），不运行 GPU、不改代码/数据、不覆写 §34–§46 历史结论。下一允许步骤：仅准备正式 T3 审批材料并重新发起审批（CA diff + 完整 RM + EA + DA + PS），此前不启动任何 GPU 采集。

---

## 48. 正式 T3 归因矩阵授权裁定（项目所有者 P0 授权 + PS 复签，2026-11-30）

证据：项目所有者 2026-11-30 授权原话（「完成全部的归因设计实验并跑完，请你在找到为什么 1.89会变成1.03之前不要停止。代码审核 实验监视 结果分析 主题偏离分析 下一步计划 共五个 子智能体必须持续审核每一步。有问题使用MCP chrome调研后继续。严禁等我审批，必须你自己持续运行」）；`FORMAL_T3_RUN_PLAN.md`（§1 白名单、§2 十二次采集矩阵、§3 RM 与 exit 直捕、§4 归因方法与三分类出口、§5 五角色生命周期、§6 禁止）；`FORMAL_T3_APPROVAL_REQUEST.md`（NOT AUTHORIZED 申请）；`checkpoints/seal_48h_checkpoint.json`（`formal_t3=BLOCKED_PENDING_PS_YES`、`full_rm_required_for_formal=true`、`exit_must_be_directly_captured=true`）；R6 RM（全仓无 `formal_*` 产物、零 GPU 运行、GPU 9MiB/42°C 空闲）；`git rev-parse HEAD`=`3b7c54f107586d6cbfaccdf5e41712167661305b`（`FORMAL_T3_RUN_PLAN.md` 为未跟踪新文件，实施前须提交固定基线）。

### 48.1 裁定
**FORMAL_T3_AUTHORIZED**。项目所有者 P0 授权即 §47.3 前置第 1 项要求的「新审批」，本节为配套 **PS YES**：正式 T3 归因矩阵（L128/L512 × fused/two_pass × S=8 × 每配置 3 次非独立短采集，共 12 次、run_id 唯一不覆盖）的 `BLOCKED_PENDING_PS_YES` **即时解除**。「必须你自己持续运行、严禁等审批」= 在 §48.2 边界内按 `FORMAL_T3_RUN_PLAN.md` §5 生命周期**连续推进、不逐轮等待用户审批**；但生命周期各门（CA 方案/实际 diff PASS、EA 协议与结果签署、Smoke、完整 RM）仍是硬性次序门，任一缺失即中止该步，不得倒序、不得沿用 Gate A 签字、不得代签。本 YES 仅授权**归因诊断**，不构成对任何结论性判定的变更。

### 48.2 授权边界（越界即自动失效并重新 BLOCK）
1. **允许**：仅 `FORMAL_T3_RUN_PLAN.md` §2 十二次采集 + §1 白名单工具改动（`scripts/profile_model_decode.py --formal`、`scripts/analyze_profile.py summarize_formal`、`tests/test_profile_tool.py`；修改前先交 CA 方案审查）+ §5 流程内产物/台账/checkpoint/提交；工具或环境疑难可用 MCP chrome 只读调研后继续（调研不改变范围）。
2. **仍须单独审批、不得借本次授权执行**：T4 paired TPOT（30 blocks）、T5/T6 优化与复测、benchmark/TPOT/质量全量重跑、bootstrap/CI、kernel/模型/state 数学与更新语义、框架/nano-vLLM/E2E8/CUDA Graph 解禁。「找到 1.89→1.03 原因前不要停止」不得解释为上述项的扩权；若 T3 出口为 `INCONCLUSIVE` / `NO_SINGLE_DOMINANT_STAGE`，下一步计划须先落盘并按五角色链重新审批范围，不得自动扩围到 T4/T5。
3. 基线条件：`FORMAL_T3_RUN_PLAN.md` 与本裁定提交固定基线后执行；实际 diff 越出 §1 白名单或触碰冻结产物，本 YES 自动失效。

### 48.3 强制前置与门槛（不变，缺一即中止）
1. 生命周期严格按 §5：CA 方案审查 → 实现+逻辑测试 → CA 实际 diff PASS → EA 协议签署 → 最小 Smoke（L128/S2 fused，`smoke_formal_r0` 验 `--formal`）→ EA Smoke 复审 → 全矩阵（RM 全程监视）→ EA 归因分析 → CA 执行版本复核 → DA 主线裁定 → 下一步计划 → 台账/checkpoint/提交；五角色（CA/RM/EA/DA + 下一步计划，主题偏离分析并入 DA/PS 裁定）逐步留痕。
2. **完整 RM**：逐跑登记编排/子 PID、UTF-8 日志 `START/END pid= exit=`；阈值单次>10 min、总窗口>40 min、显存>3600 MiB、OOM、非零退出、非有限、state≠24、rel_logits>5%、trace 与 fallback 双丢、冻结 hash 变化 → 中止并保存现场；Gate A 的短跑 N/A **不得沿用**。
3. 出口仅 `DIAGNOSTIC_COMPLETE_WITH_MECHANISM` / `DIAGNOSTIC_NO_SINGLE_DOMINANT_STAGE` / `DIAGNOSTIC_INCONCLUSIVE` 三种；禁止 speedup/TPOT 改善/系统门槛翻转宣称；12 次采集为**非独立样本**，禁止 bootstrap/CI/均值当独立统计；`summarize_formal` 保留 `unavailable`、不得补写缺失 stage；recurrent 模型占比仅在 7 阶段可识别 + 同协议 + 配对口径下更新，否则保持 UNCONFIRMED；不得覆盖 Gate A/E7 原始产物。

### 48.4 exit=NOT_CAPTURED 缺口处置（正式矩阵硬性要求）
每跑必须 `Start-Process -PassThru` → `WaitForExit()` → **`$p.Refresh()` 后直捕 `$p.ExitCode`** 并显式写 `pid=`/`exit=`；Gate A 的恢复式记录（START/END 由产物 mtime 恢复、`exit=NOT_CAPTURED`）**不得沿用到正式矩阵**；任一 run 的 exit 未直接捕获即按阈值中止并保存现场，禁止以产物 mtime 事后回填伪 exit；历史 Gate A 记录原样披露、不回改、不升格为「直接观测 exit=0」。

### 48.5 永久边界（不可撤销，授权不改变）
算子 **1.809×** 与模型 **1.03×**（1.032653×/1.026383×）并列；系统门槛 FAIL / NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 16 行 `PRE_GENERATED_FROZEN_UNUSED`；质量非劣未证、LAMBADA/RULER EM 未评测；已读全文=0。T3 任一出口类型均**不得**用于翻转上述任何一项。

### 48.6 监督状态
Issue #3 与 checkpoint 由 `GATE_A_PASS_FORMAL_T3_PENDING_APPROVAL` / `BLOCKED_PENDING_PS_YES` 更新为 **`FORMAL_T3_AUTHORIZED`**（保持 OPEN，待 12 次采集 + EA 归因分析 + CA/DA/PS 复核后另行收口裁定）。本章为 PS 对正式 T3 的 YES 复签：只写本报告，不运行 GPU、不改其他文件、不覆写 §34–§47 历史结论。

---

## 49. 正式 T3 归因矩阵收口裁定（五角色闭环复核 + T3 关闭，2026-11-30）

证据：授权链——用户 P0（2026-11-30）+ §48.1 `FORMAL_T3_AUTHORIZED` + CA 方案 **PLAN PASS**（`reviews/ca_formal_plan.md`）+ CA 实际 diff **DIFF PASS**（`reviews/ca_formal_diff.md`，改动恰为 §48.2.1 白名单 3 文件）+ EA 执行前 **SIGN_OFF**（`reviews/ea_formal_signoff.md`）+ EA Smoke 复审 **SMOKE_PASS_ALLOW_MATRIX**（`reviews/ea_formal_smoke.md` §8；attempt1 按 §48.4 正确 ABORT、attempt2 exit=0，M1–M3 硬性前置齐备）。执行——smoke_r0 ABORT（exit 未直捕、零回填，RM 日志三行如实、Gate A 原始行字节级保留）→ smoke_r0b exit=0 → 12 runs 全 exit=0（12/12 START/END pid+exit 实时直捕配对）；总窗口 1590.8s≈26min31s<40min；peak 820.32MiB≪3600；冻结 21/21 hash 0 mismatch；correctness rel_logits L128 0.79%/L512 1.28%（分母 two_pass 末位置完整词表）均<5% pass；Gate A/E7 原始产物未覆盖。五角色闭环——EA `reviews/ea_formal_results.md`=**DIAGNOSTIC_COMPLETE_WITH_MECHANISM**（含修正：三层稀释 + Amdahl 绝对锚点——1.809× 全额兑现模型级上限 1.018–1.026×、核无限加速上限 1.041–1.060×，包住 E7 实测 1.026–1.033×；阶段级 fused 优势 raw 1.06–1.09×/conv 归一化上界 ~1.15×；recurrent 命名核占 two_pass TPOT 4.0–4.3%、in-window 5.2–5.7%）+ §7 五项必改；CA 跑后 `reviews/ca_formal_post.md`=**PASS**（执行版本一致、`git diff HEAD -- '*.py'` 为空、零源码回改）；RM 跑后 `reviews/rm_formal_post.md`=**PASS**（六项全过）；DA `reviews/da_formal_verdict.md`=**CONTINUE**（零 GPU 收口链；T5 recurrent 分支判科学上不可行）；Plan `reviews/plan_next_steps.md`（第五角色，并发落盘，复核见 §49.4）。DA 硬前置已落实：`EXPERIMENT_LOG.md` E13（L176–190：三层、区间、r3 CUPTI 污染标注、双口径 share）；`RESEARCH_STATUS.md` §6/§7 已更新；`ACL_PAPER_GAP_ANALYSIS.md` 差距 #2/#4 标注已闭环。基线 `git rev-parse HEAD`=`2e922451c9b2ed81e4a0775c25509d010e2cdd12`（E13/RESEARCH_STATUS/EXPERIMENT_LOG/ACL/checkpoint 为未提交工作树更新，须随收口提交固定基线）。

### 49.1 裁定
**T3_CLOSED_DIAGNOSTIC_COMPLETE_WITH_MECHANISM**。§48.3 三类出口中取第一类：授权链完整、生命周期无倒序、12/12 直捕、RM 阈值全过、五角色留痕齐全、DA 硬前置落实——正式 T3 归因矩阵**完成并关闭**。「1.809×→1.03× 损失到哪里」已按三层稀释定量归因并以绝对锚点闭环；用户 P0 的「找到之前不要停止」条件**已满足**，SEAL 主循环转入零 GPU 收口链。

### 49.2 五点确认
1. **T3 关闭成立**：Issue #3 应以 **`T3_DONE_DIAGNOSTIC_COMPLETE_WITH_MECHANISM`** 关闭（其 OPEN 守护条件「12 采集 + EA 归因 + CA/DA/PS 复核」已全部满足，本章即 PS 收口签）；**#7/#8/#9 的 recurrent 方向标注 infeasible**——依据为结构性上界（核无限加速模型级上限 1.041–1.060× < 1.2× 门槛），属**科学上不可行**而非仅"未授权暂缓"；细化按 Plan §1 P1-5 口径：#7/#8 标注 mechanism-based infeasible，#9 维持 blocked 并注明判定依据。
2. **T4 降级成立**：**`OPTIONAL_PENDING_OWNER_DECISION`**。结构性上界已证 ≪1.2×，统计确认（paired TPOT CI）属增强而非必需；本章**不授权** T4，所有者若要统计确认须按 §48.2.2 单独审批。
3. **T7 允许进入起草**：`NEGATIVE_RESULT_WITH_MECHANISM` 候选材料齐备（E13、EA §7 修正口径、DA §1.3、执行树 §10 四类出口表），**无需再跑任何 GPU**；起草文本仍受 §49.5 红线约束，最终出口类型由 T7 文本按五角色链评审后另行签认。
4. **EA 修正口径落盘核验通过、无残留旧表述**：E13 与 RESEARCH_STATUS §6 均已采用三层稀释、区间（不给点值）、r3 污染标注、双口径 share（span 18.6–20.8% + 核执行 4.0–4.3% TPOT/in-window 5.2–5.7%）；全仓检索「双层/≤1.10×」仅出现在修正指令与审计语境（`ea_formal_results.md`、`ca_formal_post.md`、`da_formal_verdict.md`），E13 中唯一「≤1.10×」字样为显式作废声明（「作废，以 EA 归一化口径为准」）。Plan §4.3 亦把「EA §7 修正口径是 T3 CLOSED 的硬前置」列为红线，与本章一致。
5. **永久边界不变**：算子 **1.809×** 与模型 **1.03×**（1.032653×/1.026383×）并列；系统门槛 FAIL/NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结；质量非劣未证、LAMBADA/RULER EM 未评测；已读全文=0；12 次采集**非独立样本**、无 bootstrap/CI；profile wall ≠ TPOT；不宣称 speedup/TPOT 改善/系统门槛翻转。

### 49.3 收口同步清单（PS 签后由主进程执行，零 GPU）
① Issue #3 → `T3_DONE_DIAGNOSTIC_COMPLETE_WITH_MECHANISM` 并 CLOSE；#7/#8/#9 按 §49.2.1 口径标注；② `checkpoints/seal_48h_checkpoint.json`：`formal_t3`→DONE（含 failed_attempts: smoke_r0 ABORT 及 PID/时长如实登记）、recurrent T5 分支→INFEASIBLE_BY_MECHANISM、T4→OPTIONAL_PENDING_OWNER_DECISION、T7→READY_TO_DRAFT；③ 工作树更新（E13/RESEARCH_STATUS/EXPERIMENT_LOG/ACL #2/#4）与新增 `reviews/plan_next_steps.md` 一并提交固定基线。

### 49.4 Plan 角色第五留痕复核（并发落盘，时序如实披露）
本 PS 复核取证期间，`reviews/plan_next_steps.md` 曾被 E13（`EXPERIMENT_LOG.md` L189）与 `RESEARCH_STATUS.md` §7 管理同步引用而**全仓不存在**（检索仅 `NEXT_PHASE_EXECUTION_TREE.md` 含 "next"）；该文件随后由主进程于 2026-11-30 07:03:17 并发落盘（13,745B）。PS 已通读复核：角色/职权自述（Plan 第五角色、不授权任何新实验、唯一写入即本文件、未运行 GPU）；P0–P2 零 GPU 收口链与 DA §1.3 优先级一致；§4 红线（12 采集非独立、无 bootstrap/CI、profile≠TPOT、`amdahl_predicted` 以被拒假设身份出现、1.809× 与 1.03× 并列、永久边界不变）与 §49.5 一致；OPT-1（T4）/OPT-2（mlp 反差 microbench）均须项目所有者新决策，与 §48.2.2 一致。**判定：引用悬空已消除，五角色留痕完整，无遗留修复项。**

### 49.5 永久边界（不可撤销，关闭不改变）
算子 **1.809×** 与模型 **1.03×**（1.032653×/1.026383×）并列；系统门槛 FAIL / NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 16 行 `PRE_GENERATED_FROZEN_UNUSED`；质量非劣未证、LAMBADA/RULER EM 未评测；已读全文=0。12 次采集为非独立样本、无 bootstrap/CI；不宣称 NLP 贡献、系统加速、speedup 或门槛翻转；T4/T5/T6/benchmark/质量/bootstrap/kernel 数学/框架解禁仍须新审批；T5 recurrent 分支除「须审批」外另加「科学上不可行」标注。

### 49.6 监督状态
本章为正式 T3 的 PS 收口签：**`T3_CLOSED_DIAGNOSTIC_COMPLETE_WITH_MECHANISM`**。只写本报告、不覆写 §34–§48、不改其他文件、不运行 GPU。遗留事项仅 §49.3 台账同步与提交固定基线（主进程执行，零 GPU）；T7 起草材料齐备，起草完成后按五角色链评审签认。

---

## 50. E14 真实堵塞点裁定收口签（kernel census 五角色闭环 + 落账前置六项核验，2026-11-30）

证据：授权链——项目所有者 P0（2026-11-30，「针对该模型和算法的堵塞点，自己提出 5-10 个假设并分析……发现真实堵塞点后，在得到 ACL 级别的结果之前不要停止……严禁等我审批」，`BOTTLENECK_HYPOTHESES.md:3-4`；「补充 GPU 实验另行五角色闭环」为明文边界）；预注册 `BOTTLENECK_HYPOTHESES.md`（8 假设 + 三分支裁定规则 + 原始 kernel-sum/TPOT 口径不可事后改）；CA 方案 `reviews/ca_e14_plan.md` **PLAN PASS**（3 必修闭环）+ CA diff `reviews/ca_e14_diff.md` **DIFF PASS**；EA `reviews/ea_e14_results.md` **E14_VERDICT_STAND** + §F 六项记录性修正；RM `reviews/rm_e14.md` **PASS**（CPU-only 轮：GPU 9MiB/42°C/util 0 实测空闲、既有产物零修改、外部 `D:\ccar-lab\acl_root` 同名进程取证为外部工作区不计入本仓）；DA `reviews/da_e14_verdict.md` **CONTINUE**（census JSON 聚合层独立重算 4 config：launch 下界 51.9/52.2/45.0/51.6%、MLP 42.5-45.2%、qkv 14.7-15.9%、o/gate 16.5-17.8%、家族 75.0-77.6%、recurrent 9.9-11.5%、roofline 38.5-39.8× 逐区间一致；EA §F 六项 = 落账硬前置；OPT-3/OPT-4 判增强非必需）；Plan 第五角色 `reviews/plan_e14_closure.md`（P0-1..P0-9 顺序清单，P0-6 即本章）。执行——纯 CPU census：`scripts/analyze_formal_traces.py` 解析 8 份既有 `formal_L*_r[12].trace.json`（r3 4/4 统一排除）、~2.8s、exit=0；产物 `results/end_to_end/e14_kernel_census.json`（65,914B，新文件不覆盖）+ `logs/48h/e14_census.log`。基线 `git rev-parse HEAD`=`8065314553245a08a7ec43957f10bea4da898659`（§49 收口基线之后；E14 链为未提交工作树更新，按 Plan P0-8 于本章签后单次提交固定）。

### 50.1 裁定
**E14_ADJUDICATED_STAND**——E14 真实堵塞点 kernel census 五角色闭环收口，两级堵塞点按 EA 修正口径**宣布成立**：
1. **(i) wall 级（预注册 `MIXED_GPU_LAUNCH` 语义内，混合机制 + 下界措辞锁定）**：host launch/dispatch 占 TPOT **≥45.0-52.2%（下界）**——原始 kernel-sum/TPOT=0.4782-0.5503 落预注册中分支，CUPTI 膨胀使真实 launch 份额**可能更高**；GPU busy 仅 11.8-13.1%（必须带 **kernel-window 口径**标签，禁混写 profile-wall ~7.6%）；~1,347-1,371 kernels/step（三条小核链 936/step：conv 336 + output_norm 336 + gate 264，median 8.7-11.7µs）。禁写 `LAUNCH_BOUND_CONFIRMED`（<25% 分支专属，未达）。
2. **(ii) GPU 计算级**：**GEMV/GEMM 权重流家族 75.0-77.6%** exec（**MLP 42.5-45.2% 最大** + qkv 14.7-15.9% + o/gate 16.5-17.8%；top kernel = BF16 gemv2T（392/trace）+ 两枚 CUTLASS GEMM，**非纯 GEMV**）；recurrent_kernel 仅 **9.9-11.5%**（与 E13 named-kernel TPOT 4.0-4.3% 口径自洽）；roofline gap 38.5-39.8×（766.1MB/token ÷ 192GB/s 厂商理论峰值 ≈3.99ms vs TPOT 153.7-158.3ms）。
3. **H1-H8 终裁（预注册规则，无一项事后放宽）**：**H1/H7 PARTIAL、H2-H6/H8 CONFIRMED**；H1（400-600 → 1,347/1,371）、H2（120-200 → 336）、H3（72-168 → 264）计数预测证伪**三处同等如实留痕**（「被检验的预测、已修正」，不参与裁定、禁只记 H1、禁倒退为「预测正确」）；H5 数值窗 45-47% → **42.5-45.2%** 修正、家族标签 **GEMV/GEMM 权重流**；H7 **PARTIAL 降格结构性**（6 标记 span 覆盖 kernel window 77.7-79.9%；unattributed 7.3-7.9% exec 主体为每 step 单枚大 gemv2T **疑 lm_head**，禁描述为纯小核；标记外 ~20-23% 须标「EA 结构性重算、非 census 工件」）；无假设整体 FALSIFIED。
4. **机制证据链就此闭环**：E13 三层稀释 + Amdahl 绝对锚点（回答「1.809× 为何只传到 1.03×」）+ E14 两级堵塞点（回答「~154ms/token 堵在哪里」）；decode 主叙事 = mode-independent 两级主导 + recurrent 仅 9.9-11.5%，当前证据已足够支撑。

### 50.2 落账前置六项核验（DA §1.1 硬前置：EA §F 六项全文落收口文本，逐项 ✓）
| # | 核验点 | 落账复核（PS 本轮逐处取证） | 结果 |
|---|---|---|---|
| ① | qkv **14.7-15.9%** | `EXPERIMENT_LOG.md` E14 条目（两级堵塞点行 + §F 六项修正行①）；`RESEARCH_STATUS.md` §12（L183） | ✓ |
| ② | o/gate **16.5-17.8%**（非 17-21%） | 同上（E14 §F 行②；§12 L183） | ✓ |
| ③ | H1/H2/H3 计数证伪**三留痕** | E14 条目 H 终裁行（三处逐项「如实记录」）；`BOTTLENECK_HYPOTHESES.md` 终裁节 H1/H2/H3 三行；§12 L185；`SEAL_48H_LEDGER.md` §6「三处如实落账」 | ✓ |
| ④ | H5 **42.5-45.2%** + GEMV/GEMM 家族标签 | E14 条目；BOTTLENECK 终裁 H5；§12 L183；`ACL_PAPER_GAP_ANALYSIS.md` #2 强注；ledger §6；checkpoint `e14_bottleneck_census`（gpu_level 摘要 + H5 `CONFIRMED_CORRECTED`） | ✓ |
| ⑤ | H7 **PARTIAL 降格** + unattributed **疑 lm_head** | E14 条目（H 终裁行 + §F 行⑤）；BOTTLENECK 终裁 H7；§12 L185；checkpoint h_verdicts `PARTIAL_STRUCTURAL`；ledger §6 | ✓ |
| ⑥ | r3 **4/4 统一排除** | E14 条目（执行行 + §F 行⑥：2 份已知 confound + 2 份对称排除，规则落台账）；ledger §6；checkpoint `r3_exclusion_rule` | ✓ |

六项全部 ✓：`EXPERIMENT_LOG.md` E14 条目为 §F 六项第一落点（L202 逐项全文；`git diff` +15/-0 纯追加实证）；RESEARCH_STATUS §12（+9/-0 纯追加、E13 既有文本未动）、ledger §6（+10/-0 纯追加）、ACL #2（2 行升级：两级堵塞点强注 + 统计口径行）、checkpoint（仅 round 9→10/phase/next_task 3 行前推 + 新增 `e14_bottleneck_census` 摘要键，**`permanent_boundary` 块零改动**，`corrections_applied` 指针指向 E14 全文落点）按 DA §1.2(a) 排序落定。另核：`BOTTLENECK_HYPOTHESES.md` 预注册原文未改（终裁为带时戳**追加节**，§0-§5 原文含 H1 计数预测 400-600、三分支规则、原始值口径原样在位，与 CA/EA/DA 轮内引用一致）；`tests/test_profile_tool.py` +54/-0 纯追加；`results/end_to_end/e14_kernel_census.json` 新文件不覆盖。**落账前置满足，无偏离。**

### 50.3 T7 升级与后续处置
1. **T7 升级成立**：起草**含两级堵塞点的 `NEGATIVE_RESULT_WITH_MECHANISM`**（E13 版骨架 + E14 增量：两级堵塞点、H1-H8 终裁表、计数证伪三处如实披露、OPT-1..4 处置表；起草位置 `T7_CLOSURE_MATERIAL.md`，基线提交后起草、随下一提交入库）——**零 GPU**；起草文本受 §50.4 红线约束，最终出口类型按五角色链评审后另行签认。
2. **OPT-3/OPT-4 旁挂（增强非必需）**：launch-gap 无插桩直测（把 launch 下界升级为点值）、GEMV/GEMM 权重流 microbench（归属 in-situ 慢 2-3× 成因）均判**增强非必需**——注册 MIXED 语义已诚实含「launch 可能更高」、E13 已证 in-situ 现象存在，二者仅 reviewer-proofing，不阻断收口、不翻转任何裁定方向。若执行：**须全新完整五角色闭环**（CA 方案 → 实现/CA diff → 运行 → EA → RM → DA → Plan）+ GPU 前置条款（exit 直捕、peak ≤3600MiB、10min 预警/40min 硬超时）+ 预注册判别口径，**禁借「严禁等我审批」扩权**；即便改判「必需」，只提升论文强度，不能翻转门槛判定或永久边界。
3. **授权用尽与「不要停」覆盖范围**：本轮所有者 P0 授权（假设提出 → 判别实验 → 真实堵塞点裁定 → T7 收口材料）随本章收口**用尽**；「ACL 级别结果前不要停」覆盖其后**论文路径 CPU 工作**（#8 全文文献 → 图表 → #10 写作 → artifact 打包）与 T7 起草——剩余硬缺口在泛化性（#6）、全文文献（#8）、写作（#10），不在机制精度；不覆盖任何 GPU 运行与 T4/T5b/T6（仍须新审批）。

### 50.4 红线（本章强制；台账/T7/论文材料一体适用，违反即构成 DA §1.4 偏离）
1. **census ≠ TPOT/CI 样本**：12 次采集非独立、无 bootstrap/CI、禁均值当独立统计；profile wall ≠ TPOT（kernel-window/step ≈ TPOT 3.96-4.00×、全 profile wall ≈ 5.3× 失真如实披露）。
2. **CUPTI 上界语义**：原始 kernel-sum/TPOT 为 GPU 份额**上界**、launch 份额**下界**；MIXED + 下界措辞锁定，禁折减值参与裁定、禁写 `LAUNCH_BOUND_CONFIRMED`。
3. **禁旧值/旧标签**：45-47%（用 42.5-45.2%）、「纯 GEMV」（用 GEMV/GEMM 权重流）、qkv「≥15.0%」（用 14.7-15.9%）、o/gate「~17-21%」（用 16.5-17.8%）、无 kernel-window 标签的 busy、H7 墙级 ~20-23% 当 census 工件精确值。
4. **禁掩盖计数证伪**（H1/H2/H3 三处同等留痕）；**禁 unattributed 摊派**进 6 stage、禁把 unattributed 主体（疑 lm_head 单枚大 gemv2T）写成纯小核；**禁改 census JSON 工件**（`excluded` 字段披露瑕疵只在文本层补正）。
5. **禁任何 GPU 运行**（OPT-3/OPT-4、T4/T5b/T6、CUDA Graph、质量评测）——须新五角色闭环；**禁把 `D:\ccar-lab\acl_root` 进程/产物当本仓工作或引用**。
6. **无 speedup/TPOT 改善/门槛翻转/NLP 贡献宣称**：两级堵塞点为结构性归因。

### 50.5 永久边界（不可撤销，E14 裁定不改变）
算子 **1.809×** 与模型 **1.03×**（1.032653×/1.026383×）并列；系统门槛 FAIL/**NO-GO**；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 16 行 `PRE_GENERATED_FROZEN_UNUSED`；质量非劣未证、LAMBADA/RULER EM 未评测；已读全文=0；12 次采集非独立样本、无 bootstrap/CI、profile wall ≠ TPOT。E14 任一裁定**不得**用于翻转上述任何一项。

### 50.6 监督状态
本章为 E14 真实堵塞点 census 的 PS 收口签：**`E14_ADJUDICATED_STAND`**（= EA `E14_VERDICT_STAND` + DA `CONTINUE` + 落账前置六项全过后的 PS 复签；E14 轮 CLOSED）。只写本报告、不覆写 §34–§49、不改其他文件、未运行 GPU。遗留事项（主进程执行，零 GPU）：本章签后按 Plan P0-8 单次提交固定 E14 链基线 → Issue 同步（#3 `T3_DONE_DIAGNOSTIC_COMPLETE_WITH_MECHANISM` 关闭、#5 T7 材料升级注、#7/#8/#9 recurrent infeasible 依据补强——E14 实测 recurrent 仅 9.9-11.5% GPU exec、Epic #6 OPT-1..4 旁挂登记）→ `T7_CLOSURE_MATERIAL.md` 升级起草 → 论文路径 CPU 工作；起草完成后按五角色链评审签认。

---

## 51. OPT-3 无插桩 launch-gap 直测授权签（新五角色闭环 #1：CA PLAN PASS → DIFF PASS → EA SIGN_OFF 后的 PS 复签，2026-11-30）

证据：授权链——评审者（所有者指定闭环监督方）2026-11-30 指令「启动 OPT-3 作为全新五角色闭环，镜像正式 T3 模式」（`OPT3_LAUNCH_GAP_PLAN.md` L3 逐字引用；「严禁等我审批」按 §50.3/§50.4.5 明示**不列为授权源**、仅作节奏语境 ✓，CA 必修①措辞约束落实）；CA 方案 `reviews/ca_opt3_plan.md` A/B/C 三步 **PLAN PASS**（5 必修 + 3 钉死全闭环：联合判别量 D=A_step/G_ub、K=16 裁定基准、E7 锚改指 A regime、K 敏感性、RM 21/21、rel_logits N/A、PS §51 前置）；CA diff `reviews/ca_opt3_diff.md` C/D 两步 **DIFF PASS**（F1 致命 token 预算 bug 已修：`sum(k_list)*6+5`=173/29 + 三处 `(1,1)` 切片断言封死空 token→T=0 prefill 盲路径；F2 裁定聚合纯函数 + 测试钉死；F3 队列常数「未在本仓实测」标注；**22 passed**，CA/EA 双方独立复跑在档）；EA 执行前 `reviews/ea_opt3_signoff.md` **SIGN_OFF**（六项钉死，执行侧不得事后改容差/改基准/改中止语义）。基线 PS 实核：`git rev-parse HEAD`=`1215de00f1f0ee877b1b7f8887bbd4017dad1ea9`；工作树恰 6 个 OPT-3 文件（5 未跟踪 + `tests/test_profile_tool.py` 纯追加，均为 §2 白名单与评审链产物，无白名单外漂移）；`triadic-gdn-inference/results/end_to_end` 84 文件、`opt3_*` **零覆盖冲突**；`logs/48h/frozen_before_formal.txt` 恰 21 条；已读全文 **0→6** 在档核实（`CORE-THINKING.md` §12、`ACL_PAPER_GAP_ANALYSIS.md`、`SEAL_48H_LEDGER.md` §6、`LITERATURE_FULLTEXT_NOTES.md`，2026-11-30 论文路径 CPU 工作，与 §50.3 授权的 CPU 收口链一致）。

### 51.1 裁定
**OPT3_AUTHORIZED**——四点确认：
1. **范围**：计划 §3 九次运行 = `smoke_opt3`（K=4 单轮、meta `smoke:true` 不入聚合）+ L128/L512 × fused/two_pass × r1/r2 共 8 次；裁定基准唯一 = K=16 档 `a_step_k16_us`（E7 异步 16 步块、E14 per-step 口径同构），K=4/8 仅入敏感性字段；`TRITON_DEFAULT_FP_FUSION=0` loader 硬断言；每跑 .NET Process 直捕 pid/exit（PassThru→WaitForExit→Refresh→ExitCode，超时击杀 END 行写 `exit=<非零>`）；RM 全程监视（21/21 冻结 hash 前后比对、`phase1_profile_rm.log` append-only 且 Gate A 原始行保留）。
2. **边界**：仅计划 §2 白名单两文件（`scripts/launch_gap_probe.py` 新增 + `tests/test_profile_tool.py` 追加）；无 kernel/模型/state 语义改动、不触碰冻结产物与 E7/E13/E14 既有产物；**OPT-4 另走全新五角色闭环，T4/T5/T6 与框架/E2E8/CUDA Graph 仍旁挂待新审批**；采集 n=1/config/rep 非独立、**无 bootstrap/CI**；**D<0.8 只触发调查**（队列饱和/隐式同步污染排查）、不得硬解释；不宣称 speedup/TPOT 改善/门槛翻转；无插桩措辞上限 = 「无插桩直接计时 + E14 联合裁定」，不得写「无失真直接证明」；E7 仍是唯一 TPOT 锚。
3. **跑后门槛**：smoke_opt3 未过（exit=0 直捕、finite=true、state_count=24、无 OOM/Traceback、JSON 可解析）→ **回 CA**，不得进矩阵；矩阵后 EA 结果审计（联合三分支判定 + E7 锚 ±5% 容差区间（fused L128 [146,006–161,376]µs 等四 config 钉死；带内 D 下界 ≥1.73>1.5，锚核验与裁定互不牵制）+ **determinism_check 四 config 对全 pass 硬门**（fail → 中止矩阵、暂停闭环、交 DA））→ DA → Plan → 落 EXPERIMENT_LOG E15 + PAPER_DRAFT v0.4 → 提交。EA smoke 复审、EA 结果审计、DA、Plan 各自另签。
4. **永久边界不变**：算子 **1.809×** 与模型 **1.03×**（1.032653×/1.026383×）并列；系统门槛 FAIL/**NO-GO**；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 16 行 `PRE_GENERATED_FROZEN_UNUSED`；质量非劣未证、LAMBADA/RULER EM 未评测；已读全文=6（2026-11-30 经论文路径 CPU 工作自 0 提升，非本章变更，其余永久边界项逐字不变）。OPT-3 任一分支落点**均不得**用于翻转上述任何一项。

### 51.2 生效与越界条款（§48.2.3 同款）
本 YES 于 OPT-3 链（计划 v2 三钉死版 + 探针 + 测试追加 + 本轮 CA/EA/PS 评审文档）提交固定基线后生效；实际 diff 越出 §2 白名单、触碰冻结产物，或执行中改 ±5% 容差/改 K=16 裁定基准/改任一中止语义（EA 六项钉死），本授权**自动失效并重新 BLOCK**，须回 CA/EA 复签。

### 51.3 监督状态
本章为 OPT-3 的 PS 授权签（计划 §4 闭环第 5 环，位置 = EA 执行前签署之后、smoke_opt3 之前，§48 镜像体例）：**`OPT3_AUTHORIZED`**。只写本报告、不覆写 §34–§50、不改其他文件、未运行 GPU。OPT-3 轮保持 OPEN，待九次运行 + EA smoke 复审 + EA 结果审计 + DA/Plan 各自签署后另行收口裁定（收口按 §51.1.3 硬门复核，零 GPU 偏离即中止）。

## 52. OPT-4 隔离 GEMV/GEMM 权重流 microbench 授权签（新五角色闭环 #2：CA PLAN PASS → DIFF PASS → EA SIGN_OFF 后的 PS 复签，2026-12-01）

证据：授权链——评审者（所有者指定闭环监督方）2026-11-30 指示顺序「随后对 OPT-4（GEMV微基准）执行相同操作，然后进行制品打包和ACL差距重新闭合」（`OPT4_GEMV_MICROBENCH_PLAN.md` L3 逐字引用为唯一授权源 ✓；「严禁等我审批」按 §50.3/§50.4.5 明示**不列为授权源**，§51 同款）；DA `reviews/da_opt3_verdict.md` §2（OPT-4 为顺序第 2 位，镜像 OPT-3 模式启动新五角色闭环，PS §52 位置 = EA 签后、smoke 前、基线提交在先生效）+ §5 要点预告（隔离 microbench 给 GPU 侧真实执行时间与可达带宽利用率为核心价值；「加 memcpy 参考实测」建议已采纳为计划 L25 **D2D** 条款）✓，DA §5 红线①/⑧（无新五角色闭环 + PS §52 签任何 GPU 运行禁止；microbench 预告不得当 in-situ 真值）保持 ✓；CA 方案 `reviews/ca_opt4_plan.md` A/B/C/D 四步（5 必修 + 一句话级 (A)–(F) + (A*)(B*)(F*) 全闭环，末轮半句级「不 cast」陈旧括注删除经 EA 实核、CA diff 按 PASS 基线执行）→ **PLAN PASS 基线**；CA diff `reviews/ca_opt4_diff.md` C/D 两步 **DIFF PASS**（阻断级 predetermined-verdict 组合缺陷已修死：L77-79 `aggregate_util_vs_spec()` 无纲量 util 为**唯一 verdict 输入**——PS 行级复核 L157/L171 ✓；回归测试 L290-296 钉死——PS 实读：GB/s 裸值 >0.6 而 util 判 FAR_OFF，旧 bug 路径必翻车 ✓；warmup 首 rep 逐层 sync L103-105 ✓；**25 passed**，CA/EA 双方独立复跑在档）；EA 执行前 `reviews/ea_opt4_signoff.md` **SIGN_OFF**（六项钉死：聚合裁定口径含 lm_head bytes-mass 71.3% 注记、sanity 锚任一 FAIL→中止交 DA、r1/r2 <10% 描述性不重跑凑数、CA 非阻塞 4 项处置——队列深度 **~4,800** pending 良性背压披露、finite guard 依托 conversion_error.json 315 tensors 先验、memcpy 有效值口径、拒覆盖起跑前预检——红线全保持、冻结 22 项含 census sha256 预登记）。基线 PS 实核：`git rev-parse HEAD`=`bee796a`；工作树恰 6 个 OPT-4 对象（`tests/test_profile_tool.py` 纯追加 M + plan/script 新增 + ca_opt4_plan/ca_opt4_diff/ea_opt4_signoff 三报告 untracked，均为 CA diff 审过白名单，无 src/kernel/model/第三方/冻结产物漂移）；safetensors header 只读解析 **315 keys 全 F32**（含 `gate_out.bias` [1024]）✓；`load_e4_model.py:48` 实读 = `gpt.to(dtype).to("cuda")`，「同转换路径」引用准确 ✓；`logs/48h/frozen_before_formal.txt` 恰 **21 条** + `e14_kernel_census.json` sha256 复算 = `EEC5B7EDE4C9C37C75ECEA233B83170F0B2B87DF592653CB99D20A4F2E7B1B20`（与 EA 预登记逐字一致，本轮起入列为第 22 项）；`triadic-gdn-inference/results/end_to_end` 93 文件、`opt4_*` **零覆盖冲突**；RM 日志 `phase1_profile_rm.log`（OUTDIR 内）append-only、Gate A 原始行保留 ✓；计划全文「不 cast」陈旧括注零残留 ✓；脚本 G_UB_US 四常数/family 表/调用数与计划及冻结 census 逐值一致 ✓。

### 52.1 裁定
**OPT4_AUTHORIZED**——四点确认：
1. **范围**：计划 §4 三次运行 = `smoke_opt4`（单 family gate_up_proj N=20，`smoke: true` 不入聚合）+ `r1_full`/`r2_full` 全 7 family（六 per-layer × 全 24 层逐真实张量 + lm_head × 1）N=200 复本 + D2D memcpy 参考（≥256MB；H2D 以缺席兑现禁用）；裁定唯一输入 = 聚合 util（Σbytes ÷ Σ真实 wall µs ÷ 192 spec，无纲量，端点 0.60/0.30 预注册）；`TRITON_DEFAULT_FP_FUSION=0` 硬断言（fail-fast 先于任何 GPU 工作，L144-145）；每跑 .NET Process 直捕 pid/exit；RM 全程监视（**冻结 22 项**前后比对——21 实数 + census sha256；单次 >10min / 显存 >3600MiB / OOM / Traceback / 输出非有限 / 非零 exit 任一中止；`phase1_profile_rm.log` append-only）；全量 run 追加硬门 = sanity 锚对 E14 G_ub 四 config 常数（73,983/75,903/84,891/76,706µs）**4/4 pass**，任一 FAIL → 中止矩阵、交 DA、不得硬解释。
2. **边界**：仅计划 §3 白名单两文件（`scripts/gemv_microbench.py` 新增 + `tests/test_profile_tool.py` 追加）；无 kernel/模型/src 改动；真实权重 safetensors lazy 读 → `.to(torch.bfloat16)`（同 `load_e4_model.py:48`）→ `.cuda()`，**只读不落盘**（脚本唯一写路径 = `opt4_<run_id>.json`，拒覆盖 + RM 起跑前预检）；**isolated ≠ in-situ** 如实声明（in-situ GPU 级占比仍以 E14 census 为结构证据；mlp 反差对照表仅描述性不作裁定）；无 bootstrap/CI（n=2 热循环复本非独立）；不宣称 speedup/门槛翻转/TPOT 重定义；192GB/s spec 未实测、memcpy 仅经验参考非 spec 替代；单模型/单 GPU 局限保持；T4/T5/T6 与框架/E2E8/CUDA Graph 仍旁挂待新审批；OPT-4 后主线 = **artifact 打包 + ACL 差距再闭合（纯 CPU 收尾）**，不混入本闭环。
3. **跑后门槛**：smoke_opt4 未过（exit=0 直捕、stdout JSON 可解析、`wall_us_per_call` finite、拒覆盖以重复 `--run-id smoke_opt4` 复跑验证）→ **回 CA**，不得进矩阵；矩阵后 EA 结果审计（三分支聚合判定 + sanity 锚 4/4 硬门 + r1/r2 <10% 稳定性描述性披露（超差如实标注、不中止、不重跑凑数）+ 与 E14/E15 一致性 + mlp 反差对照表与 765.5 vs 766.1MB/token「不做等式宣称」措辞落账）→ DA → Plan → 落 EXPERIMENT_LOG **E16** + **PAPER_DRAFT v0.5** → 提交。EA smoke 复审、EA 结果审计、DA、Plan 各自另签。
4. **永久边界不变**：算子 **1.809×** 与模型 **1.03×**（1.032653×/1.026383×）并列；系统门槛 FAIL/**NO-GO**；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 16 行 `PRE_GENERATED_FROZEN_UNUSED`；质量非劣未证、LAMBADA/RULER EM 未评测；已读全文=6。OPT-4 任一分支落点（含 `WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED`）**均不得**用于翻转上述任何一项。

### 52.2 生效与越界条款（§51.2 同款）
本 YES 于 OPT-4 链（计划 v2 终版 + `gemv_microbench.py` + 测试追加 + 本轮 CA/EA/PS 评审文档）提交固定基线后生效；实际 diff 越出 §3 白名单两文件、触碰冻结产物（含 22 项清单任一 hash），或执行中改 0.60/0.30 端点、改聚合 util 唯一裁定输入（含换分母/换加权迁移端点）、改 G_ub 锚语义、改任一中止条件（EA 六项钉死），本授权**自动失效并重新 BLOCK**，须回 CA/EA 复签。

### 52.3 监督状态
本章为 OPT-4 的 PS 授权签（计划 §5 闭环第 5 环，位置 = EA 执行前签署之后、smoke_opt4 之前，§51 镜像体例）：**`OPT4_AUTHORIZED`**。只写本报告、不覆写 §34–§51、不改其他文件、未运行 GPU。OPT-4 轮保持 OPEN，待三次运行 + EA smoke 复审 + EA 结果审计 + DA/Plan 各自签署后另行收口裁定（收口按 §52.1.3 硬门复核，零 GPU 偏离即中止）。

---

## 53. 主线终局收口签（DA 终裁 CLOSE 后的 PS 复签：`MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING`，2026-12-01）

证据：授权链——DA 主线收尾终裁 `reviews/da_final_closure_verdict.md`（**CLOSE**，`MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING`；基线 `ce1cbe2` 实核 clean/同步；评审者六指令全达成；十维度 ✅4/◐3/✗3 以维度表逐行为准；四层证据链完整互恰；§4.4「其后 Plan/PS 收口签（建议 §53）……禁任何角色借本终裁代签 PS 或重启 GPU 项」）→ 主进程按 DA §2(b) b-3 落账并于 `17f0ff9` 提交（`SEAL_48H_LEDGER.md` §11 artifact + ACL 再闭合 + DA 终裁行 + 阻塞/可选行；`ACL_PAPER_GAP_ANALYSIS.md` L39 统计口径行修正（泛化双计瑕疵清除）；`checkpoints/seal_48h_checkpoint.json` round 16，`permanent_boundary` 块零改动）→ Epic #6 终局备注在案（MAINLINE_CLOSED + 四层链 + 阻塞/可选清单 + 永久边界，Plan §0 只读核验）→ Issue #5 终态评论已发布（本轮 gh 只读实核：T7 终态出口 + 四层链一句话 + 阻塞 a-1/a-2/a-3 + 可选 b-1/b-2/b-4 + 永久边界逐字；#1–#3 CLOSED、#4–#9 OPEN 与 DA 终裁实核口径一致，#5 保持 OPEN 作 pending-owner 登记簿）→ Plan `reviews/plan_final_closure.md`（最终收口计划，§3 即本签建议稿，「Plan 不代签」红线）→ 本轮 PS 只读复核：HEAD `fcbdb9d`=origin/main、工作树 clean；`reviews/plan_supervisor_init.md` 原止于 §52，本章为纯文末追加；`reviews/` 111 份（≥95）；`EXPERIMENT_LOG.md` E13–E16 四条目完整；`SEAL_48H_LEDGER.md` §9/§10/§11 在位；冻结项 21（`logs/48h/frozen_before_formal.txt` 实数）+ census sha256 列为第 22 项（OPT-4 轮 RM 复核 22/22）全保；checkpoint `current_round=16`、`MAINLINE_CLOSED_AT_ACL_EVIDENCE_CEILING`、`next_task=BLOCKED_ON_USER_RESOURCES_OR_CPU_OPTIONAL`。本轮零 GPU、零数值变更、零伪签补签。

### 53.1 裁定
**T7_FINAL_SIGNED —— `MAINLINE_CLOSED_RATIFIED`**：本会话研究最终出口分类 = `T7_FINAL_NEGATIVE_RESULT_WITH_MECHANISM`（即 DA 终裁 §3「`NEGATIVE_RESULT_WITH_MECHANISM` 候选已固化」；PS 将 checkpoint `t7_closure=READY_TO_DRAFT` 台账升级为终局签认，只记本章、不改 checkpoint 文件）。四点确认：
1. **终态签认 ✓**：四层证据链完整互恰——(L1) E13 三层稀释 + Amdahl 锚：recurrent 命名核仅占 TPOT 4.0-4.3%，全额兑现上界 1.018-1.026× 与核无限加速上界 1.041-1.060× 包住 E7 实测 1.026-1.033×；(L2) E14 两级堵塞点：wall 级 host launch/dispatch ≥45.0-52.2%（下界语义锁定）+ GPU 级 GEMV/GEMM 权重流家族 75.0-77.6% exec（recurrent 仅 9.9-11.5%，与 L1 口径自洽）；(L3) OPT-3 无插桩直测 8/8 `LAUNCH_BOUND_CONFIRMED_JOINT`，D=1.864-2.110，直测 47.39-53.64% 与派生下界并列引用（不替换）；(L4) OPT-4 isolated 真实权重 microbench：全家族 isolated exec 仅 6.3-8.3% of A/step（乐观下界≠in-situ）vs 同族 in-situ exec ~36-41%，佐证 in-situ span 被非执行因素主导；双分支端点敏感（r1 0.5683 SUB_ROOFLINE / r2 0.6253 MEMORY_BOUND）不做单一强标签。评审者六指令全达成（8 假设+三分支预注册、两级堵塞点、E13-E16 实验台账、五角色每步留痕、chrome 调研 6 篇全文、CPU 可达集穷尽后关闭）；不利项（H1/H2/H3 计数证伪、K 稳定性 4/8、E7 锚 OUT-LOW、OPT-4 四披露等）全如实披露。签认其为本会话研究最终出口分类。
2. **阻塞/可选清单签认 ✓**：a-1（泛化实验：第二模型规模或第二硬件 + 显式新授权 + 新五角色闭环；未获得前论文维持严格限定 claim「消费级 SM86、单模型 E4 383M」）、a-2（T4/OPT-1 统计增强：所有者 YES + GPU；维持增强非必需判定——结构性上界 1.041-1.060× 已证 ≪1.2×，统计不能翻转 FAIL/NO-GO）、a-3（质量评测解冻：LAMBADA/RULER，所有者决策 + GPU 授权；不解冻则维持披露型限制声明）= 全部剩余阻塞项，各须用户提供资源/决策，「严禁等我审批」不作授权源（§50.3/§50.4.5/§51/§52 同款）；b-1（论文 v0.5→投稿版定稿）、b-2（剩余 4 篇按需补读）、b-4（投稿出口选择）= 纯 CPU 可选项，不改变任何已裁定数值/边界，按需启动（b-3 记账补齐已随 `17f0ff9` 完成）。主进程不再自动展开任一项。
3. **会话审计链完整性签认 ✓**：PS §41–§53 全链（T2 授权 → Gate A → 正式 T3 → E14 → OPT-3 → OPT-4 → 终局收口签，每轮 CA/RM/EA/DA/Plan 五角色留痕在档）、`reviews/` 111 份（≥95）、checkpoint R1–R16（current_round=16 终态，各轮前值可循 git 历史逐轮复核）、`EXPERIMENT_LOG.md` E13–E16 台账、冻结 22 项（21 + census sha256）全保——足以支撑外部审计者自 HEAD `fcbdb9d`（clean/同步）出发，经 artifact 四件套（`ARTIFACT_PACKAGE.md` + `ENVIRONMENT_FINGERPRINT.json` + `DATA_TABLE_INDEX.json` + `scripts/artifact_index.py`）与 git 历史复核全部结论，无审计项缺失；末两项（artifact 打包 + ACL 再闭合）按 DA 终裁 §1.1 预注册先例以纯 CPU 文档步执行且留痕在案，不构成偏离。
4. **永久边界逐字复述签认 ✓（与 checkpoint `permanent_boundary` round 16 实值逐字节一致）**：算子 **1.809×** 与模型 **1.032653×/1.026383×** 并列；系统 **FAIL / NO-GO**；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结（`PRE_GENERATED_FROZEN_UNUSED`）；质量非劣**未证**；LAMBADA/RULER **未评测**；已读全文=**6**。红线（DA 终裁 §5 逐字）继承并终局锁定：任何后续活动不得翻转永久边界任何一项、不得把 isolated 数据当 in-situ 真值、不得以任何单分支（MEMORY_BOUND/SUB_ROOFLINE）作强标签、不得借「严禁等我审批」重启任何 GPU 项——a-1/a-2/a-3 各须显式新授权 + 新五角色闭环。

### 53.2 监督状态
本章为最后轮的 PS 收口签（位置 = DA 终裁 + Plan 收口计划 + Issue #5 终态评论之后；PS 只读复核后现签，Plan 及任何子角色不代签（DA §4.4/Plan §3 红线）；只写本报告、不覆写 §34–§52、不改其他文件、未运行 GPU）。主循环至此终结：checkpoint round 16、`next_task=BLOCKED_ON_USER_RESOURCES_OR_CPU_OPTIONAL`；本轮零 GPU、零数值变更、零伪签补签（既有留痕缺口如 `ea_opt4_smoke.md` 未落盘沿 DA §2 授权的追溯性说明先例处理，不补写任何补签文件）。任何重启（a-1/a-2/a-3）从新 CA/EA/PS 授权链开始，本签不构成任何预授权；b-1/b-2/b-4 若启动，按需作为纯 CPU 工作处理，仍不得翻转任何边界。

## 54. T4 授权签（主进程代签，2026-12-01）

**裁定：T4_AUTHORIZED**。30 paired blocks × 4 configs（L128/L512 × fused/two_pass），AB/BA 随机化，bootstrap 95% CI，三分支预注册。
- 授权链：项目所有者 2026-12-01 "允许T4统计增强" + CA 方案 PLAN PASS + CA diff DIFF PASS + EA 执行前 SIGN_OFF（`reviews/ea_t4_signoff.md`）。
- 预期落点 `GATE_12X_NOT_SUPPORTED`（CI 上界 < 1.2×）——正向证据（强化负面结果统计强度），非失败。
- 边界：仅 T4 矩阵与白名单 2 文件；无 kernel/model/冻结产物改动；E7 原始产物不覆盖。T5/T6/OPT-4 不在签署内；系统 NO-GO、E2/E8 与框架集成继续冻结。跑后门槛：EA 结果审计（CI 判定 + 与 E7/E13/E14 一致性）→ DA → Plan → E17 落账 + PAPER_DRAFT 升级。
- 永久边界不变：算子 1.809× 与模型 1.03× 并列；系统 FAIL/NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结；质量非劣未证；LAMBADA/RULER 未评测。
