# 即插即用方法验证计划（G5，新五角色闭环）

> 授权：项目所有者 2026-12-01 "其他可以即插即用的方法，每个方向再进行探索和验证，选择最终有用的部分"。PS §56 复签。模型：现有 E4。日期：2026-12-01。

## 1. 目标

在**不改 kernel 数学/不改模型结构**的前提下，测试可减少 host launch/dispatch 或权重流开销的即插即用方法，用 OPT-3 已验证的 A/step 直测协议判定收益。

## 2. 候选（P1–P4，逐项独立判定）

| 候选 | 方法 | 预期机制 | 判定协议 |
|---|---|---|---|
| **P1** | `torch.compile(decode_step, mode="reduce-overhead")` | 编译融合 Python dispatch + CUDA Graph 自动捕获 | A/step(K=16) vs 基线 144.9-161.8ms；**>=10% 下降 = 有效** |
| **P2** | CUDA Graph 手动 capture（`torch.cuda.graphs.make_graphed_callables` 或 capture-replay） | 消除 ~1,347 launches/step 的 host 侧发射 | 同上；须验证 state 更新语义（S 每步变化 → capture 的静态图是否合法——**若不合法则如实报告"P2 不可行"**） |
| **P3** | TF32（`torch.set_float32_matmul_precision('high')`） | matmul 内部 TF32 加速 | BF16 权重下可能无差；1 行试 |
| **P4** | MLP `gate_up_proj`（1024→5632）单次 F.linear 后 chunk——已是单 GEMV；检查是否可再合并 o_norm+gate_out 的 elementwise 链（`torch.compile` 应覆盖） | 小核链融合 | **P4 定位 = P1 的归因子项（非独立候选）**：仅在 P1 CONFIRMED 时拆测归因，共享 P1 的 CA/运行链，不单独出 verdict |

**判定的预注册规则（v2，修 Plan Auditor C2 阻断项）**：基线区间 144.9–161.8ms 自身波动 ≈11.7% ≥ 判定阈值，单点直测无效——改为**背靠背成对协议**：
- 每候选与基线**成对交替采集 ≥10 对（AB/BA 随机序，seed 预注册 = 202611300 + pair_idx）**，每对 = 独立 reset+prefill+K=16 计时；
- 主指标 = 配对 log(candidate/baseline) 几何均值 + bootstrap 95% CI（10,000 resamples，seed=20261130）；
- 判定：CI 上界 ≤ −10%（即加速 ≥10% 且 CI 不跨 −10%）→ `PLUGGABLE_GAIN_CONFIRMED`；点估 5–10% → `MARGINAL`；CI 含 0 或点估 <5% → `NO_EFFECT`。
- **所有候选 correctness 护栏**：finite + state_count=24 + rel_logits ≤ 5%（对基线 sidecar）；P1/P3 属数值敏感项，单列更严档 **rel_logits ≤ 1%**，超阈即该候选 FAIL 护栏并如实落账。

**环境规约（预注册，修 Plan Auditor C1）**：
- 每次运行 `TRITON_DEFAULT_FP_FUSION=0` 仍强制（assert 式，不静默 setdefault），与全项目先例一致；
- P3 的 TF32 开关（`torch.set_float32_matmul_precision`）记录在输出 JSON 的 `env.tf32_precision` 字段 + 环境指纹；`TRITON_DEFAULT_FP_FUSION` 与 TF32 是不同旋钮（Triton FMA vs cuBLAS matmul），共存不冲突但两者取值必须逐 run 落盘；
- TF32 若实测 no-op（E4 BF16 权重下大概率）→ 按 `NO_EFFECT` 如实落账，不得改称其他分支；TF32 结果允许与冻结基线并排，但引用时必须带 `env.tf32_precision` 标注。

## 3. 代码改动白名单（2 文件）

| 文件 | 改动 |
|---|---|
| `scripts/pluggable_probe.py`（新增） | `--method {compile,graph,tf32,baseline}` 逐候选开关；复用桥接+计时；输出 `opt_p<method>.json`（拒覆盖） |
| `tests/test_profile_tool.py`（追加） | 三分支 classify、method 枚举测试 |

## 4. 执行顺序

P3（1 行、最快）→ P1（compile，预期最强）→ P4（仅当 P1 CONFIRMED，作 P1 归因子项）→ P2（graph，最复杂且可能不合法）。**每候选独立走五角色**（共享 CA 方案审一次、diff 一次、运行一次，EA 结果合并审）。

## 4.1 运行封装（继承 `PHASE_G_PLAN.md` 统一规范）

退出码直接捕获（START/END 成对 append-only，禁回填）；exit≠0 或护栏失败即 abort 并记 `abort_reason`；重试换新 run_id 不覆盖；输出 JSON 记 `env.triton_default_fp_fusion` + `env.tf32_precision`。

## 5. 红线

不改 kernel 数学/state 语义/模型权重；P2 若 capture 语义不合法即如实记录不可行（不硬做）；A/step 只回答"方法是否减少 wall"，不宣称 speedup/门槛翻转；E7/E13-E16 产物不覆盖。
