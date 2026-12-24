# G4 新堵点探索 — H9 / H10 / H11 DA 侧报告

- 作者: DA-side exploration analyst (subagent), SEAL G4 track (`PHASE_G_PLAN.md` L43-48)
- 日期: 2026-12-01
- 范围: **CPU-only, 只读既有已审计产物**。未运行任何模型/Profiler/GPU；未改动 `results/` 下任何冻结产物；新增文件仅在 `audit/`。
- 永久边界不变: 算子 1.809× / 模型 1.03× 并列；系统 FAIL/NO-GO；E2/E8 冻结；质量未证；本报告不宣称任何 speedup 或门槛翻转。
- 新增分析产物（只读源, 新写目标）:
  - `audit/h9_h11_trace_decomp.py` → `audit/h9_h11_trace_decomp.json`（8 份 formal trace 的 unattributed 逐核名拆解 + gather 类核扫描; 归因规则逐行复刻 `scripts/analyze_formal_traces.py` L79-153）
  - `audit/h9_h11_per_layer.py` → `audit/h9_h11_per_layer.json`（逐层 marker 拆解; 校验每层均匀性）

---

## H9 — lm_head 64MB GEMV 是否为 decode wall 的隐藏大项

### (1) 证据清单
| 来源 | 关键内容 |
|---|---|
| `results/end_to_end/opt4_r2_full.json` L103-116 | lm_head family: `bytes_per_call=65,536,000`, `wall_us_per_call=356.5585`, `gb_s_wall=183.80`, `util_vs_spec=0.957`, `calls_per_step=1`, verdict `WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED` |
| `results/end_to_end/opt4_r1_full.json` | lm_head r1: `wall_us_per_call=357.264`, `gb_s=183.44`, `util=0.955`（双复本一致, Δ=0.2%）|
| `results/end_to_end/e14_kernel_census.json` | 每 trace `unattributed_count=408`（=51/step）、`unattributed_exec_us` 38,522–55,681（=4.82–6.96 ms/step）、`unattributed_median_dur_us≈10.6–12.6`；`attributed_exec_fraction≈0.923`（unattributed ≈7.8% of kernel exec）；`tpot_ms_per_token=153.691/158.710/154.265/158.335`；stage `kernel_count/step` 全为 24 的整数倍（L41-47）|
| `EXPERIMENT_LOG.md` L201-202 (E14) | H7 "PARTIAL 降格结构性": unattributed 7.8% exec 主体为每 step 单枚大 gemv2T，**疑 lm_head**（当时未证）|
| `audit/h9_h11_trace_decomp.json` (本次) | unattributed 桶**完全枚举**: 每 step = 1× gemv2T + 25× vectorized_layer_norm + 24× CUDAFunctor_add + 1× indexSelect = 51 ✓ |
| `results/end_to_end/model_decode_profile.json` | aten::mm `count=968`（=121/step = 5 个投影族 120 + lm_head 1）; gemv2T `count=392`（=49/step = 48 + 1 多出的 1 枚）|

### (2) 定量（算术全列）
**身份判定（推断, 非直接标注 — INFERENCE）**: 六个 stage 的 kernel 计数全部是 24 的整数倍 ⇒ 任何"每 step 仅 1 次"的算子必在 unattributed；unattributed 只有 4 种核（1 gemv2T + 25 layernorm + 24 add + 1 indexSelect），其中唯一能承载 `Linear(1024→32000)` 的是 gemv2T；aten::mm 121/step = 120 + 1 也吻合 ⇒ **每 step 那枚大 gemv2T = lm_head**（概率性判定, 无 pre-registered 标签, 按 INFERENCE 披露）。

**份额（三条独立口径, 分母 = E7 TPOT 锚）**:
1. **隔离直测（OPT-4, 无插桩, 真权重, 最可信）**: 356.6–357.3 µs/step ÷ 153.691 ms = **0.232%**（÷158.710 ms = 0.225%）。
2. **物理下界 ESTIMATE**: 65,536,000 B ÷ 192 GB/s（vendor spec, 未实测, census 同一分母）= **341 µs → 0.222%**。假设: 整权重单次读、带宽跑满 spec。
3. **in-situ CUPTI 上界（本次 trace 拆解）**: 单枚大 gemv2T = 4,225–6,362 µs/step ÷ TPOT = **2.66–4.12%**（÷OPT-3 A/step 144.9–161.8 ms = 2.6–4.4%）; 占 unattributed 桶 **87.4–92.0%**（"unattributed 主体即它"成立）; unattributed 全桶 = 3.04–4.51% of TPOT。
4. 交叉一致性: in-situ lm_head/qkv 时长比 ≈ 4,263/538.7 ≈ 7.9–9.4× vs OPT-4 隔离比 356.6/44.5 = 8.0× ⇒ 量级自洽; in-situ/隔离 ≈ 12–18× 膨胀与 E16 "in-situ span 被非执行因素主导"（`EXPERIMENT_LOG.md` L229）同向。

**"major" 判据**: 若 major = ≥10% of TPOT，需 ≥15.4 ms/step；观测上界 6.36 ms、物理下界 0.34 ms —— 均远低于该线。

### (3) 裁定: **REFUTED**（主张"隐藏大项"被否；括注前提"unattributed 主体是它"**成立**）
lm_head 份额: 隔离 **0.23%**、物理下界 **0.22%**、即便整桶 CUPTI 上界也只有 **≤4.2% of TPOT**。它不是 decode wall 的隐藏大项；census unattributed（7.8% kernel exec / 3.0–4.5% TPOT）的主体确是它，但该桶本身很小。

### (4) 收口所需
**无需新 run** —— 已由既有数据闭合。若要 100% 钉死身份（去掉 INFERENCE 标签），最便宜的 GPU run: 单次 8-step profile 在 `lm_head` 前加一条 `record_function("lm_head_probe")`（约 1 分钟 GPU，profiler 内），只比对标签与 kernel 名。价值 = 把推断变直接标注，不改数值。

### (5) 对论文机制故事的影响: **无（不值得 GPU 时间）**
Amdahl 锚（recurrent 4.0–4.3% TPOT, 上限 1.018–1.026×/1.041–1.060×, `EXPERIMENT_LOG.md` L185）与三层稀释均不涉及 lm_head；本结果反而是**加分素材**: "unattributed 桶完全解析, 最大隐项为 lm_head GEMV ≤4.2% in-situ / 0.23% isolated —— 无隐藏 GPU 大项, 与 E16 in-situ 膨胀结论自洽"。建议: **从既有数据收口, 不排队 GPU**。

---

## H10 — wte embedding gather 在 decode 的开销被低估

### (1) 证据清单
- `audit/h9_h11_trace_decomp.json` (本次): 全部 8 份 trace 中匹配 `embed|gather|index|select` 的**唯一** kernel = `at::native::..._11_Indexing_cu_...indexSelect...`，`count=8/8 traces ⇒ 恰好 1/step`，全部落在 unattributed，`exec_us` 全窗 111.4–130.5 µs。
- `results/end_to_end/model_decode_profile.json`: top_events 无任何 embedding/gather 条目（device <1.3 ms/8step 未进榜）⇒ 与"极小"一致。
- `scripts/gemv_microbench.py` L49: OPT-4 的 7 个 family **不含** wte gather（无隔离直测——故本假设原以为不可测）。

### (2) 定量
- 13.9–16.3 µs/step（=111.4–130.5 µs ÷ 8 step）。
- ÷ TPOT 153.691/158.710 ms = **0.0090–0.0106% of TPOT**。
- 占 unattributed 桶 ≈ 0.3%；占 in-situ kernel-sum（62–86 ms/step, census）≈ **0.02%**。
- 量级校验 ESTIMATE: 单行 wte = 1024×2 B = 2 KB → 192 GB/s 下 ~0.01 µs 传输；即使 host 侧 op 派发 5–10 µs（未单测, 计入 host residual）也仍在 0.01% 量级。
- 身份为推断（INFERENCE）: 计数恰为 1/step（decode 每步恰一次 token 嵌入）、是全 trace 唯一 gather 类核；若它是别的 index_select，则 wte gather 必被融合进其它核（更小），不改变结论方向。

### (3) 裁定: **REFUTED** —— 且本假设**可**用既有数据测（NOT_TESTABLE 不适用）
gather 开销 in-situ 实测 14–16 µs/step ≈ **0.01% of TPOT**，不存在被低估到有实质份额的空间；即便叠加 10× 膨胀与 host 派发也 <0.2%。

### (4) 收口所需
已收口。可选 GPU 验证（不建议）: 与 H9 的同一分钟 `record_function("embed_probe")` run 顺带打标。

### (5) 对论文机制故事的影响: **无（不值得 GPU 时间）**
0.01% 不进任何账（Amdahl 锚、三层稀释、45–52% host 下界均不变）。建议: **既有数据收口**；报告里可作为"已排查的非堵点"一行枚举，强化"无遗漏小项"的完备性。

---

## H11 — 24 层 Python dispatch 顺序锁（每层成本未拆）

### (1) 证据清单
| 来源 | 关键内容 |
|---|---|
| `opt3_L128_fused_r1.json` L242-246（及 8 份 opt3_*.json） | `a_step_k16_us`（无插桩 A/step）、`g_ub_us`（E14 census 常数 73,983/75,903/84,891/76,706 µs）、`d_ratio_k16` 1.8643–2.1099、`verdict_joint=LAUNCH_BOUND_CONFIRMED_JOINT` |
| `e14_kernel_census.json` configs | `kernels_per_step_mean = 1347.0`(fused) / `1371.0`(two_pass); stage `kernel_count/step` (L41-47): 24/336/264/168/336/168 |
| `audit/h9_h11_trace_decomp.json` (本次) | unattributed 51/step = 1 gemv2T + 25 layernorm + 24 add + 1 indexSelect ⇒ 非逐层项恰 3 枚 (gemv2T/final-norm/indexSelect) |
| `audit/h9_h11_per_layer.json` (本次) | marker 逐层重建（192 gpu_user_annotation = 24 层 × 8 步 × 每 stage ✓）: 24 层间 span 均匀, **sd/mean = 4.1–7.4%**（GPU 与 CPU 侧均然）|
| `DATA_CONTRACT_FIELDS.md` L47 | 7 标签契约只有 stage 级、**无逐层标签** ⇒ 官方产物无逐层拆分的原因（结构性缺失, 非遗漏）|
| `formal_t3_summary.json` L59-63 | `host_dispatch_launch_gap`（= max(0, cpu_wall−cuda_event)）= 239–903 µs/窗 —— 注意: cuda_event 覆盖整条 GPU 时间线, 该派生量**小不等于** launch 占比小（`RESEARCH_STATUS.md` L122 同注）|
| `EXPERIMENT_LOG.md` L214-215 (E15) | 8/8 LAUNCH_BOUND_JOINT; 直测非 GPU 份额（见下）|

### (2) 定量（算术全列）
**逐层 kernel 数（实测计数, 非估计）**:
- fused: (1296 attributed + 24 add + 24 layernorm) / 24 = **56 kernels/层/step**（1347 − 3 非逐层 = 1344 = 56×24 ✓）
- two_pass: (1320 + 24 + 24) / 24 = **57 kernels/层/step**（1371 − 3 = 1368 = 57×24 ✓）

**每层 host 残差（OPT-3 无插桩直测导出, G_ub 为 CUPTI 膨胀上界 ⇒ 下界语义）**:
- 逐 run 非 GPU 时间 = A16 − G_ub: 70.94, 71.17, 80.71, 75.25, 75.11, 73.37, 85.14, 82.11 ms/step → **占 A/step 46.36–52.61%**（与 E14 注册下界 45.0–52.2% 逐 config |Δ|≤2.9pp, `reviews/ea_opt3_results.md` L45: config 均值 46.65–52.16%）。
- **每 kernel 槽位 host 节奏 = 52.7–62.1 µs**（例: 70,943.75/1347 = 52.67 µs; 85,138.82/1371 = 62.10 µs）。
- **每层 host 成本 = (A−G_ub)/24 = 2.96–3.55 ms/层**（例: 70,943.75/24 = 2,956 µs; 85,138.82/24 = 3,547 µs）⇒ ×24 层 = 70.9–85.1 ms/step。
- 标注 **ESTIMATE**: 假设 ① 非 GPU 残差全归 dispatch/cadence（实际含 sampler、Python glue、同步点）; ② 逐层均匀分配（已由本报告均匀性检查结构支撑 sd 4–7%, 但**无逐层 host 直测**）; ③ G_ub 上界 ⇒ 残差为下界。

**逐层拆分的证据状态**: 既有产物**没有**逐层 host 计时（契约无此标签）; profiler 侧逐层 CPU marker span 可重建（本次: 22.1–25.8 ms/层, 但 profile wall 失真 5.34×, `EXPERIMENT_LOG.md` L190, 只能作均匀性证据, 不能作绝对值）。

**口径警示（如实记录, 不改边界）**: `reviews/ea_opt3_results.md` L45 明确 **47.39–53.64% = 1/D = G_ub/A（GPU 份额上界）**, 其补集（非 GPU）= 46.36–52.61% per-run; 而 `PAPER_DRAFT.md` L57 将 47.39–53.64% 描述为 "launch/dispatch band"。两者数值带高度重叠（45–53%）, 机制结论不受影响, 但标签疑似互换 —— 建议主会话转 RM/CA 复核（本报告无权改冻结文本, 亦不构成任何边界主张）。

### (3) 裁定: **SUPPORTED**（方向已被 OPT-3 预注册裁定确认; 每层量级可由既有数据括定为 2.96–3.55 ms/层 ≈ 46–53% 墙钟的均匀 1/24, 但"每层"拆分本身是 **均匀分配 ESTIMATE, 非逐层直测**）
顺序锁的结构解释: 56–57 launches/层 × 24 层串行、GPU 忙碌率仅 11.8–13.1%、非 GPU 残差 46.4–52.6% —— 三者自洽。

### (4) 收口所需（可选, 便宜 GPU run — 未执行）
1 分钟级 GPU run（无 profiler, 避免 5.34× 失真）: 在 `decode_step` 每层循环尾加 `perf_counter` 分段计时, 8 step × 2 config, 输出 24 层 host 直方图 → 把"均匀分配 ESTIMATE" 升级为直测。**不与 G3/T4-r2 抢队列。**

### (5) 对论文机制故事的影响: **边际（不值得挤占 GPU 时间）**
已有 "≥45.0–52.2% 下界 + 直测带 + 8/8 联合裁定" 的墙级证据链（L1–L4, `reviews/plan_final_closure.md` L42）; 逐层拆分只是把同一数字除以 24, **不改变** Amdahl 锚、三层稀释、1.2× 门槛 FAIL/NO-GO 或任何永久边界。建议: **标为 exploratory, 从既有数据以 ESTIMATE 收口**; 若 G3（~4h）与 T4 r2 之后仍有空闲 GPU 窗口, 上述 1 分钟 run 可作为可选加固, 优先级最低。

---

## 汇总建议（给主会话）

| 假设 | 裁定 | 值得 GPU 时间? |
|---|---|---|
| H9 lm_head 隐藏大项 | **REFUTED**（前提"unattributed 主体=它"成立: 87–92% of unattributed; 但份额 隔离 0.23% / in-situ 上界 ≤4.2% of TPOT, 非 major） | **否** — 既有数据完全收口; 可选 1 分钟打标 run 仅为去 INFERENCE 标签 |
| H10 wte gather 被低估 | **REFUTED**（可测且已测: 13.9–16.3 µs/step ≈ 0.01% of TPOT, 全 trace 唯一 gather 核, 1/step） | **否** |
| H11 24 层 dispatch 顺序锁 | **SUPPORTED**（方向 OPT-3 已证; 每层 56–57 kernels、host 残差 2.96–3.55 ms/层 = 46–53% 墙钟, 均匀 sd 4–7%; 逐层拆分为 ESTIMATE 非直测） | **否（低优先可选）** — 标 exploratory; 空闲窗内 1 分钟 perf_counter run 可加固, 不抢 G3/T4-r2 |

机制故事（Amdahl 锚 / 三层稀释）不因任一假设改变; H9/H10 的闭合反而强化"无隐藏 GPU 大项 + in-situ 膨胀"叙事。永久边界（1.809×/1.03×、FAIL/NO-GO）在本报告中零触碰。
