# 数据分析报告 — E3 Two-pass E4 operator latency 冻结（全量）

> 角色 C（Data Analyst），**只读声明**：未修改任何源码、配置、数据或实验结果；仅新建本报告 `reviews/data_analyst_e3.md`。
> 分析对象：`triadic-gdn-inference/results/microbench/two_pass.json`、`benchmark_two_pass_full.log`、`results/manifests/benchmark_manifest.json`、`results/microbench/two_pass_profile.json`、`results/two_pass_smoke.log`（+ `two_pass_smoke.json`、`two_pass_alignment_diag_r2.log`、`golden_manifest.json`、`EXPERIMENT_LOG.md` E3）。
> 分析依据：`DEV-EXECUTION-PLAN.md` §5/§7/§9、`CORE-THINKING.md` §10/§13、`reviews/data_analyst_init.md` 清单与 P1–P5 判定规则。

---

## 0. 结论（最终判定）

**DA 结论：PARTIAL（条件通过，可用作 fused 的公平性能基线，但存在 4 项待补证/异常，不得作为最终冻结基线）。**

**是否允许进入 fused kernel 编写：允许（有条件）**——允许开始 single-read fused kernel 的实现与 T=1 正确性对齐；但 fused 的“≥1.2×”判定必须在本报告第 6 节规定的同等条件下进行，且补齐第 5 节补证项前，**不得宣称 E3 为最终论文基线、不得解锁 E2/E8 golden**。

**fused 必须达到的 p50 目标（硬门槛）**：

> p50 ≤ 97.28000313043594 / 1.2 = **81.06666927536328 us/token（≈81.07 us）**。

建议同时满足的护栏（非计划硬门槛，但为应对 p90/p95 重尾）：p90 ≤ 149.17 us、p95 ≤ 233.97 us（同为 1.2×），且 fused 的 `launch_count` 必须为 **1**、`state_read_bytes_per_token` 必须为 **2097152**、`state_write_bytes_per_token` 为 **2097152**（1 读 + 1 写）。

---

## 1. 原始数据完整性与 manifest 一致性

| 检查项 | 证据 | 判定 |
|---|---|---|
| `two_pass.json` 与 `benchmark_two_pass_full.log` 内容 | 两者 JSON 字段与数值逐字一致；日志为全量输出非截断 | PASS |
| manifest 路径引用 | `two_pass.json.manifest = "triadic-gdn-inference/results/manifests/benchmark_manifest.json"`，文件存在且字段可解析 | PASS |
| 版本/环境 | `environment_manifest.json`：Windows-11、Python 3.12.16、torch 2.14.1+cu130、CUDA 13.0、SM86 (8,6)、triton 3.9.0、GPU RTX 3050 Ti；与 E0 探测一致 | PASS |
| git 固定 | manifest 与 E3 记录 `git_head=94302a85e2615886ea13f5e4c57e9f480fdd65a9`，与 `PROJECT_STATUS.md` 一致；`git_dirty=true` 已如实记录 | PASS |
| **产物 hash** | EA 条件要求“记录 git_dirty 与产物 hash”；`git_dirty` 有记录，但**三个产物文件均未记录 hash**。DA 只读补算供后续登记：`two_pass.json` SHA256=`AE3D8709...A9973`、`benchmark_two_pass_full.log` SHA256=`A4F74AE3...91AEDA`、`two_pass_profile.json` SHA256=`78AD0786...F47C9` | **PARTIAL（EA 条件未闭环）** |
| **原始逐次样本** | `benchmark_operator.py` 生成 `times[300]` 后只写 p50/p90/p95，未落盘原始序列；无法复核分布、剔除异常点与重算统计量 | **PARTIAL（P5 数据缺口）** |
| 退出码 | `EXPERIMENT_LOG.md` 记 `BENCH_EXIT=0`；日志正文未单独保存退出码字段 | PASS（依赖实验记录） |
| RM | E3 记 RM=N/A（单次 E4 配置、warmup50+repeat300 预计数秒），理由成立；已捕获 PID/日志路径 | PASS |
| 范围 | manifest `scope = Windows only; no WSL2, vLLM, SGLang or mini-SGLang`，与用户指令/DECISIONS 一致 | PASS |

补充完整性核验（DA 只读计算）：`golden_manifest.json` 中 **12 条 E4 行**（T=1/2/16/128 × zero/nonzero + default-scale）的 `o`/`S` sha256 与 `.pt` 实际张量（o 转 float32 后哈希）**全部一致，bad=[]**；`golden_T1_E4.pt` 即 manifest 指定的 benchmark 输入，来源可信。

---

## 2. 配对条件核对（E4 / B1 / H8 / K=V128 / dtype / fp_fusion=0）

| 条件 | manifest | 实际产物/代码 | 判定 |
|---|---|---|---|
| shape | B=1,H=8,K=128,V=128,E=4 | `benchmark_operator.py` 从 golden `q[:,0]` 取 t=0，`state=initial_state.clone()`，形状由 golden 决定；golden 结构校验一致 | PASS |
| dtype | q/k/v=float16；q2/k2/g/beta/state=float32；output=float16 | kernel 内 FP32 累积、`out=empty_like(v)` 为 FP16、delta FP32，与 manifest 一致 | PASS |
| 随机种子 | seed=20261126 | golden 已冻结并 hash 校验；benchmark 直接加载 golden，不重新随机生成 | PASS |
| `fp_fusion=0` | `benchmark_manifest.json.spurpose` 与 `environment_manifest.json.triton_default_fp_fusion="0"` 均为 0；DECISIONS 要求显式设置 | **运行日志/脚本未打印运行时环境变量**；`stage_a_smoke.log` 曾出现 “TRITON_DEFAULT_FP_FUSION is unset” 警告。manifest 声明为 0，但**缺少本次运行的独立运行时证据** | **PARTIAL** |
| kernel 配置 | block_v=8, num_warps=4, block_ek=512 | `benchmark_operator.py` 传入 manifest 的 block_v/num_warps；kernel 用 `next_power_of_2(E*K)=512` | PASS |
| 计时配置 | warmup=50, repeat=300, torch.cuda.Event | `two_pass.json` repeat=300/warmup=50；代码逐次 Event + `end.synchronize()` | PASS |

**结论**：核心配对条件（E4/B1/H8/K=V128/dtype）全部对齐；`fp_fusion=0` 仅有 manifest 声明、缺运行时独立证据，列为 PARTIAL 并要求补证。

---

## 3. Oracle / shadow 数值门禁

- **Oracle**：manifest 声明 `fla.ops.triadic_gdn.naive.naive_recurrent_triadic_gdn`（vendored commit `7e68f3d9ae3a511884eb82b29d5b4f15ef632e10`），`golden=results/correctness/golden_T1_E4.pt`；FLA 本地 commit 与 `environment_manifest.json` 一致 → 唯一正确性 oracle 合规。
- **跑前 shadow 门禁**：`two_pass_alignment_diag_r2.log`（写入时间 2026-11-26 02:43:02，早于全量 02:49:09）与 `two_pass_smoke.log`（8 passed, 02:43:22）均在全量前完成 → 时序正确。
- **数值结果**（E4，T=1/2/16/128，zero/nonzero initial state，全部 finite=True）：
  - output MaxAE：T=1 zero 为 0；T=1 nz 5.96e-08；T=16 nz 1.19e-07；T=128 zero 1.19e-07；T=128 nz 2.38e-07（FP16 量化量级）。
  - state MaxAE：T=1 zero 为 0；T=2 nz 1.49e-08；T=16 nz 1.86e-08；T=128 nz 7.92e-09（相对误差 3.80e-07）。
  - **未见误差随 T 累积**（T=128 state MaxAE 反小于 T=16），满足 §5.7“不随长度明显积累”；output 相对误差高达 3.0e-04 来自分母 clamp 的小量级，绝对误差仍在 1e-7 量级，不构成 P2。
- **`finite=true`**：`two_pass.json.finite=true`，且 shadow 全部 finite，无 NaN/Inf → 无数值不稳定。

**判定：PASS（oracle/shadow 门禁合规，数值偏差可解释且无累积）。**

---

## 4. Latency 分布异常分析（重点）

### 4.1 数值

| 指标 | 值 | 相对 p50 | 按该分位计算的带宽 |
|---|---:|---:|---:|
| p50 | 97.28 us | 1.00× | 64.67 GB/s |
| p90 | 179.01 us | **1.84×** | 35.15 GB/s |
| p95 | 280.77 us | **2.89×** | 22.41 GB/s |

- p90/p50=1.84，p95/p50=2.89，**p95/p90=1.57**：尾部极重，不是高斯式轻微抖动。
- 跑前 smoke（repeat=10/warmup=5）p50=347.65 us、p90=p95=497.66 us，与全量 p50 相差 **3.57×**；小样本 + 启动阶段进一步证明测量受宿主/时钟状态强烈影响。

### 4.2 可能原因（基于代码证据，非最终归因）

1. **测量方式是 host-inclusive**：`benchmark_operator.py:52-58` 每次迭代新建一对 `torch.cuda.Event`，调用 `end.synchronize()` 逐次同步；事件区间包含 Python 侧两次 kernel launch 之间的 host gap 与同步等待，Windows WDDM/驱动调度会造成偶发长尾。
2. **每次迭代都有动态分配**：`triadic_decode_two_pass()` 内 `torch.empty_like(v)`（out）与 `torch.empty((B,H,V))`（delta scratch）在计时区间内执行，allocator 行为可变，是合理的尾部来源。
3. **0 spills 排除寄存器溢出**（见第 5 节），因此 p95 飙升**不是** kernel 自身 spilling/local memory 导致。
4. GPU  clocks / 后台进程 / 首次分配页错误也可能导致，但**无原始样本、无 Nsight 时间线，无法确证**。

### 4.3 处置

- 归类为 **P1（性能分布异常）+ P5（原始样本缺失）**，但**不否定 p50 作为基线**：p50 在相同 harness 下可复现对比。
- 反馈代码智能体/EA：补存 `times[300]` 原始序列；增加一次“无逐次同步/多次重复”或 CUDA Graph 对照以分离 host 开销；运行时打印 `TRITON_DEFAULT_FP_FUSION`。
- fused 对比**必须使用同一 harness、同一 manifest、同一 golden T1 E4**；若 fused 的收益只来自少一次 launch 的 host gap 缩短，必须额外说明，不能算作 state traffic 带来的 kernel 收益。

---

## 5. State traffic、profiling 与公平性

### 5.1 理论 vs 实测（完全一致）

- 每 token state 元素数：`B*H*E*K*V = 1*8*4*128*128 = 524288`，FP32 → **2097152 B = 2 MiB**（与 §5.4 一致）。
- 理论 traffic：`reads=2 × 2MiB = 4194304 B`、`writes=1 × 2MiB = 2097152 B`，合计 **6291456 B = 6 MiB**。
- 实测：`state_read_bytes_per_token=4194304`、`state_write_bytes_per_token=2097152` → 完全一致，PASS。
- 带宽核算：`6291456 / (97.280003e-6) / 1e9 = 64.67 GB/s`，与记录一致，PASS。
- 代码侧复核：`_pass1_delta` 第 33 行 load state、`_pass2_update` 第 61 行再 load state、第 82 行 store state → **确为 2 读 1 写，kernel 语义与流量声明一致**（k/k2/g 的重复 load 为小量，不计入 state traffic）。
- 说明：该“实测”是按 manifest 声明 × 代码结构核算的**逻辑流量**，非 Nsight 硬件计数器读数；报告不把它夸大为硬件实测。

### 5.2 Profiling

- pass1：62 regs、0 spills、2048 B shared、4 warps；pass2：94 regs、0 spills、2048 B shared、4 warps。
- **0 spills 满足 P1 排除条件**；寄存器数为正常范围，无 local memory 异常证据。
- 局限：`occupancy_note` 明确 triton-windows 3.9 不暴露 SM86 occupancy，**occupancy 未实测**，§5.3 的 occupancy 项只能标 PARTIAL（如实记录，不算造假）。

### 5.3 是否可作为 fused 的公平基线

**可以（有条件）**：
- 是 FLA reference 之外的、同样基于 Triton 的未融合 baseline；2 次完整 state 读取 + 1 次写回，且数学与 oracle 对齐（第 3 节），**不是故意做差的 baseline**。
- 固定 warmup/repeat/block_v/num_warps/dtype/E4/B1，冻结 manifest 与 golden，具备作为 head-to-head 对照的条件。
- 限制：单 E4/B1 配置、Windows-only、host-inclusive 计时、缺原始样本与运行时 fp_fusion 证据 → 只能支撑“operator 级相对比较”，**不能支撑模型级 TPOT 或论文级最终结论**。

---

## 6. 暴露的偏差 / 异常清单与反馈规则

| 编号 | 异常 | 等级 | 处置 |
|---|---|---|---|
| A1 | p90/p95 相对 p50 重尾（1.84×/2.89×），smoke→full p50 差 3.57× | P1 | 反馈代码智能体 + EA：补原始样本与稳定计时对照；fused 必须同 harness 且同时报告 p90/p95 |
| A2 | 产物 hash 未记录（EA 条件未闭环） | P5 | 反馈 EA：将本报告第 1 节补算的 SHA256 登记入 manifest/EXPERIMENT_LOG；若无法补证则以同 manifest 重跑冻结 |
| A3 | 原始 `times[300]` 未落盘 | P5 | 反馈代码智能体：下次 benchmark 落盘原始样本；E3 本次结果保留但标 PARTIAL |
| A4 | `fp_fusion=0` 仅有 manifest 声明，无运行时日志 | P5 | 反馈代码智能体/EA：运行脚本显式设置并打印环境变量；否则不能排除 fusion 差异污染对比 |
| A5 | occupancy 未实测（工具限制） | PARTIAL | 如实保留 `occupancy_note`；不据此宣称 occupancy 优化 |

按 `reviews/data_analyst_init.md` §3：**DA 不改源码/数据、不自行调参**；A1–A5 已同时反馈代码智能体（定位与补证）与代码审计/EA（条件闭环与公平性复核）。修复/补证后须经 Smoke + EA 签字再重跑；未闭环前 E3 保持 `PARTIAL`，E2/E8 golden 继续 `PRE_GENERATED_FROZEN_UNUSED`。

---

## 7. fused kernel 进入条件与判定口径

1. 允许开始编写 `triadic_decode_fused.py`；T=1 output/final state 与 `golden_T1_E4.pt` 对齐前不做性能优化（§9.2）。
2. 对比口径：同一 `benchmark_manifest.json`、同一 golden T1 E4、warmup=50/repeat=300、E4/B1/H8/K=V128、block_v=8/num_warps=4（若 fused 改 tile 需另记消融，不算 head-to-head）、同 `fp_fusion=0`、同计时脚本。
3. **硬门槛：fused p50 ≤ 81.07 us（≥1.2× vs 97.28 us）**，且 launch_count=1、state read=2MiB、write=2MiB、finite=true、数值对齐 oracle。
4. 状态流量从 6MiB 降至 4MiB（-33.3%）；若纯带宽受限理论 p50≈64.85 us，但实际含 host/launch 开销，必须以实测为准，禁止用理论流量替代结论。
5. 若 fused 达标但模型 TPOT 无收益，按 §9.5 定位瓶颈，**不得继续堆 tile 参数或框架适配**。

---

## 8. 一句话总判定

**E3 = PARTIAL：数据与配对条件完整、oracle/shadow 门禁通过、state traffic 与 0 spills 合规，可作为 fused 的公平基线；但产物 hash/原始样本/运行时 fp_fusion/occupancy 四项待补证且 p90/p95 重尾未归因，故非最终冻结基线。允许进入 fused kernel 编写，硬门槛 p50 ≤ 81.07 us。**
