# 数据结果分析智能体（角色 C）— 初始化报告

> 只读声明：本智能体不修改任何源码、配置或数据，仅新建本报告 `reviews/data_analyst_init.md`。
> 依据：`DEV-EXECUTION-PLAN.md` §5（同等条件比较 / kernel 指标 / state traffic / 数值正确性 / 消融 / 模型质量）、§7 门槛、§9 不顺利处理；`CORE-THINKING.md` §6/§10/§13。
> 当前状态：`EXPERIMENT_LOG.md` 仅有 E0 环境探测（Windows-only, SM86, triton 3.9, fla 缺失），E0 全量运行与所有后续实验均 PENDING/NOT_STARTED；**当前没有任何可分析的全量实验结果**，下文仅为判定协议与阶段 A 数据契约，不产生任何“已验证”结论。

---

## 1. 每次全量实验后的分析清单（逐项签字，缺项即 DA=PENDING）

### A. 原始数据与产物完整性
1. 原始张量/日志/ profiler dump 是否落盘且可读；dataset hash、随机种子、评测样本 ID、tokenizer revision 与 BOS/EOS/文档边界策略是否与 `dataset_manifest.json` 一致。
2. 输入张量 `q[B,H,K], k[B,H,K], v[B,H,V], q2/k2/g[B,H,E], beta[B,H], state[B,H,E,K,V]` 的 shape/dtype/stride、非零 initial state 是否记录；scale 是否与 FLA 定义一致。
3. 每个实验是否同时产出：`output`、每 token 更新后的 `state`、`final state`、模型 logits；缺任一即不能进入正确性判定（§5.7）。
4. 输出中 NaN/Inf/全零/常量退化检测；kernel 是否真的写回 state（不是只写 output）；是否存在多 CTA 写同一地址。
5. checkpoint/config/dtype/转换脚本与模型代码来源留档；真实模型实验确认使用作者 `model.py/GPTConfig` 而非 `AutoModelForCausalLM`。
6. 显存峰值、是否发生 OOM/降 batch/缩短 prefill chunk；任何实际上下文长度缩短、量化混入主实验均标记为公平性违规。

### B. 配对条件（同等条件比较，§5.2/§5.5）
1. Reference / Chunkwise / Two-pass / Fused / FLA 普通 GDN / CuTe 使用**同一随机种子、同一输入张量、同一 dtype、同一 shape、同一 prompt/生成长度**；禁止跨实验拼接结果。
2. 固定 K=128,V=128,H=8；E∈{2,4,8}；B∈{1,2,4} 逐项标注；B=4 不稳定记为硬件限制而非正确性通过。
3. dtype 声明：Q/K/V FP16 或 BF16，q2/k2/g/beta FP32，state FP32 为主；低精度 state 单列，不进入主算法结论。
4. 端到端：同一 checkpoint/tokenizer/prompt/sampling/CUDA Graph 设置；prompt 长度按 512/2K/4K/8K/16K/32K/64K 分组，禁止短长混算平均值。
5. 正确性 oracle 只能是 FLA `naive_recurrent_triadic_gdn`；性能 baseline 只能是合理优化的 Two-pass Triton，不拿 PyTorch Reference 性能当论文结论。
6. teacher-forcing logits 对照是否存在（避免 greedy 单 token 分歧导致文本完全不同，从而误判质量退化，§5.9）。

### C. Kernel 性能指标（§5.3）
1. 每 token decode latency（us/token）与 p50/p90/p95（以及 min/max、样本数、warmup/测量次数），按 E、B、BLOCK_V、num_warps 分组。
2. kernel launch 数（Two-pass 应为 2，Fused 应为 1）；CUDA Graph 开/关分别记录；launch overhead 是否被排除或单独列出。
3. 有效带宽 = 实际 state 读写字节 / latency，与理论 HBM 峰值对照；明确“读+写”而不是只算读。
4. 每 CTA 寄存器数、local memory、register spilling、occupancy、shared memory 使用；Nsight Compute / Triton profiler 原始证据文件随结果保存。
5. 不同 E / batch 的 latency 曲线；是否先在 E4 优化再检查 E2/E8 泛化；是否出现尾部 Value Tile mask 错误或 E×K 完全展开导致的寄存器压力。
6. 消融矩阵固定记录：E=2/4/8、BLOCK_V=4/8/16、num_warps=4/8、state dtype FP32/FP16/BF16、Two-pass vs Fused、CUDA Graph 开/关、decode batch=1/2/4。

### D. State memory traffic（§5.4）
1. 理论核算：E4 每层 `[H,E,K,V]=8×4×128×128=524288` 元素，FP32 约 2MiB/层，24 层约 48MiB/sequence；E2/E8 按比例换算。
2. 实测每 token state 读字节、写字节：Two-pass 至少 2 读 + 1 写，Fused 应为 1 读 + 1 写；**不是消除 state update，而是消除重复 state read**。
3. 理论流量节省是否与实测 latency 节省方向一致；若流量减半但 latency 未改善，记录瓶颈转移证据（launch latency / occupancy / 其他层）。
4. 收益必须由 GPU benchmark 测得，禁止仅凭理论流量推断加速。

### E. 数值正确性（§5.7）
1. 三方对照：Reference vs Two-pass、Reference vs Fused、Two-pass vs Fused；对象含每个 token output、每 token state、final state、整模型 logits。
2. 指标：MaxAE、MAE、相对误差、cosine similarity、logits KL divergence；按 E、dtype、长度分组报告，不只给单个标量。
3. 容差先 CPU/小形状（T=1）再 GPU；记录 ULP 级差异；不要求 bitwise equality，但必须说明 reduction 顺序变化的来源。
4. T=1→2→16→128 逐级通过后才允许性能结论；非零 initial state 必测；final state 是否真的更新必须单独确认。
5. 若 output 正确但 final state 错误，单独检查 `δ_v=β(v_v−c^k_v)`、`S'=exp(g)S+k'kδ`、state stride、CTA 覆盖与 batch/head offset（§9.3）。

### F. final state 误差随长度累积（§5.7/§9.7）
1. 保存每个 chunk 的 final state，绘制误差 vs token 长度/chunk 数曲线，而不是只检查最后 token 或单个短序列。
2. 判定“不随长度明显积累”需给出曲线与阈值依据（如斜率/长序列相对短序列的放大倍数）；FP32 与低精度 state 分别画曲线。
3. 检查 decay 指数 `exp(g)` 是否过大/过小、gate 是否异常、beta 是否越界；g 是 log decay 而非 multiplier。
4. PG-19 按 `<4K / 4K–16K / 16K–64K` 分组，RULER/NIAH 按 4K/16K/32K/64K、needle 数量/位置/任务类型分组，禁止混算。

### G. 模型质量（§5.9）
1. WikiText-2/103 PPL（相同 token 数）；PG-19 分组 PPL；LAMBADA exact-match accuracy + 推理延迟；RULER/NIAH retrieval accuracy 分组。
2. 理想结果=保持原模型质量；任何退化需区分“数学融合算法”与“低精度 state / dtype 转换”来源，不得把后者归因于前者。
3. teacher-forcing logits 对照；解码分歧样本单独列出并人工/脚本复核。

### H. TPOT 传递（§5.6）
1. 端到端指标：TTFT、TPOT、decode latency、prefill latency、output tokens/s、end-to-end latency、GPU peak memory；单请求与多请求分列。
2. 判断 kernel 收益是否传到真实模型 TPOT：operator 快但 TPOT 不变时，检查 linear projection、MLP、norm、short conv、launch overhead、CUDA Graph、层间同步，给出瓶颈证据。
3. 核心 go/no-go：E4 上稳定优于合理 Two-pass（建议 ≥1.2× decode kernel speedup）**且**收益传递到真实模型 TPOT；两者缺一即不算通过。

---

## 2. 异常判定规则（发现即记录证据，不替代码侧下结论）

| 代号 | 异常 | 判定条件（任一命中） | 处置级别 |
|---|---|---|---|
| P1 | 性能倒退 | Fused p50/p90/p95 或 us/token 不优于 Two-pass；E4 上未达建议 ≥1.2×；收益不稳定（多次运行方向不一致）；register spilling/local memory 明显上升；有效带宽反降；存在 launch 数未减（Fused 仍为 2） | 阻塞：不得宣称算子贡献，回到 kernel 优化（§9.4） |
| P2 | 数值不稳定 | 出现 NaN/Inf；output/state/final state 的 MaxAE/相对误差超预定容差；cosine 下降、KL 异常；T=1 未对齐；非零 initial state 失败；误差随上下文长度明显放大；chunk 边界 state 传递错乱 | 阻塞：数学正确性未过，禁止性能与模型结论（§9.2/§9.3/§9.7/§9.8） |
| P3 | kernel 正确但无 TPOT 收益 | 正确性全过、operator latency 改善，但 TTFT/TPOT/tokens/s 无统计显著改善；瓶颈转移到其他层或 launch overhead；CUDA Graph 未开或状态指针动态 | 阻塞系统门槛：分析瓶颈并反馈，**不得继续堆 framework integration**（§11/§9.5） |
| P4 | 低精度 state 混淆 | FP16/BF16 state 结果混入主算法实验，未单独标注；低精度误差被归因于数学融合；未给长上下文误差曲线与 PPL/retrieval 变化；state dtype 与 manifest 不符；量化模型混入主对比 | 阻塞：该批结果作废，低精度实验独立重跑（§5.9/§8.6/§9.6） |
| P5 | 公平性/完整性违规 | 输入/种子/dtype/shape/prompt 不配对；oracle 非 FLA naive；baseline 为 PyTorch reference 性能；实际上下文被悄悄缩短；缺最终 state 或 profiler 证据；dataset hash 不一致 | 阻塞：该批结果不可用于任何对照，按第 3 节重跑 |

补充判定原则：禁止用单次运行、单种子、单一 E、单一 batch 下结论；禁止“性能倒退但误差小所以接受”；禁止“TPOT 无收益但 operator 快所以论文仍成立”；消融未做齐时结论只能标 PARTIAL；任何 go/no-go 以 §7 门槛为准，不以本报告的推测替代实测。

---

## 3. 不符合预期时的执行规则（强制反馈闭环）

1. DA 发现任一 P1–P5，立即在 `EXPERIMENT_LOG.md` 的 DA 结论栏写 `FAIL:<代号>` 或 `PARTIAL:<缺项>`，并把**原始日志、误差曲线、profiler 证据、配对条件快照**随报告固定下来，禁止只写一句“结果不好”。
2. 同时向【代码智能体】与【代码审计（角色 A/EA）】两方反馈：代码智能体收到具体现象与定位线索（T=1/2/16 哪一级失败、output 还是 final state、哪个 E/dtype、哪个偏移或 mask、哪个 profiler 指标异常）；代码审计收到公平性与门槛复核请求（配对条件、oracle、baseline、显存与上下文是否被改动）。
3. 修复只能由代码智能体在源码侧进行；**DA 不改源码、不改数据、不自行调参掩盖异常**。修复后必须重新走过对应模块的 Smoke 并由 EA 签字，再以**相同种子、相同输入、相同 manifest**重跑全量实验；不同条件的运行视为新实验，不能替代原失败实验。
4. 未修复或未重跑前，相关结论保持 PENDING/FAIL，禁止进入下一阶段（尤其禁止在数学或 TPOT 门槛未过时做 nano-vLLM/mini-SGLang 适配）；禁止把失败结果从报告或日志中删除、覆盖而不留痕。
5. 重跑后 DA 必须重新执行第 1 节全清单并逐项对比前后证据；若异常复现两次以上，升级为路线级问题反馈给主会话，按 `CORE-THINKING.md` §10/§11 重新评估 Go/No-Go，而不是继续微调 tile 参数。
6. 报告职责边界：DA 只负责“数据是否完整、条件是否配对、指标是否达标、异常属于哪一类、是否允许进入下一阶段”的判定与反馈，不负责算法设计、代码修复或实验环境变更。

---

## 4. 当前无实验结果：阶段 A 预期数据格式与文件名建议

> 阶段 A 只产出最小 Triton kernel（vector add / reduction / 2D tile）的编译与数值 Smoke 数据；**不得出现任何 Triadic GDN kernel 加速或模型质量结论**。以下为建议落盘契约，供后续 E0 Smoke 与全量实验直接复用。

### 4.1 目录与文件名（建议）
- `results/smoke/stage_a_kernel_compile.json` — 每个 kernel 的编译/执行状态、SM86 识别、torch.cuda 可用性、版本锁定。
- `results/smoke/stage_a_numeric.json` — vector add / reduction / 2D tile 的 MaxAE/MAE/相对误差、通过阈值、seed、shape、dtype。
- `results/smoke/stage_a_environment.json` — GPU 名称/capability/driver、PyTorch/CUDA/Triton 版本、Windows 与 WSL2 双环境对照。
- `results/correctness/reference_vs_two_pass.json`、`reference_vs_fused.json`、`two_pass_vs_fused.json` — 逐 token output/state/final state 指标。
- `results/correctness/final_state_error_vs_length.csv` — 列：`experiment_id,seed,e,dtype,batch,context_len,chunk_idx,metric,value`。
- `results/microbench/kernel_latency.csv` — 列：`experiment_id,kernel,e,batch,block_v,num_warps,state_dtype,cuda_graph,us_per_token,p50_us,p90_us,p95_us,launches,state_read_bytes,state_write_bytes,effective_bw_gbs,registers,spilling,occupancy,peak_mem_mb`。
- `results/microbench/ablation_matrix.json` — E/BLOCK_V/num_warps/dtype/ fused-vs-two-pass/CUDA Graph/batch 的消融结果与固定配置。
- `results/end_to_end/model_latency.json` 与 `results/end_to_end/tpot_transfer.json` — TTFT/TPOT/decode latency/tokens/s/peak memory，按 prompt 长度与 batch 分组。
- `results/quality/model_quality.json` — WikiText-2/103 PPL、PG-19 分组 PPL、LAMBADA accuracy、RULER/NIAH 分组 accuracy、teacher-forcing 对照。
- `results/manifests/{environment_manifest.json,model_manifest.json,dataset_manifest.json,run_manifest.json}` — 配对条件唯一真源；每次全量实验追加一条 `run_manifest`。
- `results/anomalies/p1_p5_findings.json` — 异常代号、证据路径、反馈对象、修复与重跑记录。

### 4.2 统一 JSON 骨架（所有结果文件共用头部）
```
{
  "experiment_id": "E0_STAGE_A",
  "stage": "A",
  "status": "PASS|FAIL|PARTIAL|PENDING",
  "timestamp": "ISO-8601",
  "seed": 1234,
  "environment": {"os":"windows|wsl2","gpu":"RTX 3050 Ti","capability":[8,6],"torch":"2.14.1+cu130","triton":"3.9.0"},
  "manifest_refs": {"dataset":"...","model":"...","environment":"...","run":"..."},
  "paired_conditions": {"shape":{...},"dtype":{...},"prompt_len":null,"gen_len":null},
  "metrics": {},
  "raw_artifacts": ["./results/..."],
  "anomalies": [],
  "da_conclusion": "N/A_NO_RESULTS"
}
```
说明：阶段 A 的 `metrics` 仅允许出现 kernel 编译成功位、数值误差、版本与环境字段；`da_conclusion` 当前固定为 `N/A_NO_RESULTS`，直到 E0 Smoke 产物落盘并经 EA 签字后才改写。

### 4.3 当前可写结论（唯一允许项）
- E0 环境探测已记录：Python 3.12.16、torch 2.14.1+cu130、CUDA 13.0、capability=(8,6)、RTX 3050 Ti Laptop GPU、triton 3.9.0、`fla` 未安装。
- 该记录只证明“环境被探测过”，既不是阶段 A Smoke 通过，也不是任何正确性/性能/质量证据；`EXPERIMENT_LOG.md` 中全部相关 DA 栏位应保持 PENDING。

---

## 5. 本智能体当前判定

**无实验结果 → 不出具任何性能、正确性或质量判定。** 下一步仅允许：完成阶段 A 最小 Triton kernel Smoke 并按 4.1/4.2 落盘 → EA 审计签字 → 才可进入 FLA Reference 的 T=1 对齐。任一全量实验出现 P1–P5，按第 3 节反馈代码智能体与代码审计、修复并重跑，未重跑前结论一律 PENDING/FAIL。
