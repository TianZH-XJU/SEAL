# OPT-3 无插桩 launch-gap 直测执行计划 v2（新五角色闭环 #1）

> 授权依据：评审者 2026-11-30 明确指示"启动 OPT-3 作为全新五角色闭环，镜像正式 T3 模式"；按 §48 先例，EA 签署后加 **PS §51 授权签**方运行矩阵。"严禁等我审批"不列为授权源（§50.3 措辞约束）。
> v2 修订：按 CA `reviews/ca_opt3_plan.md` 五项必修重写——判别量由 A/S 单独裁定改为**与 E14 kernel-sum 上界的联合裁定**；"无插桩直接测量"措辞降级为"无插桩直接计时 + E14 联合裁定"；E7 锚改指 A regime；RM 补冻结 hash 前后比对、state hash 护栏、append-only；预注册 K 队列深度敏感性。

## 1. 研究问题与预注册联合裁定

无 profiler 条件下测得的每步 async wall（A/step），相对 E14 已裁定的 kernel-sum 上界（G_ub，CUPTI 膨胀，故为 GPU 真实执行时间的**上界**），判定 decode 的绑定约束。

- **记号**：P=每步 CPU 侧固定开销（Python/状态簿记）、L=CPU 发射时间、G=GPU 真实执行。S≈P+max(L,G)+ε、A≈max(P+L,G) ⇒ **A/S 可达域 (0.5,1.0]，单独使用不可判别**（CA 必修②）——故 A/S 仅作描述性记录，不参与裁定。
- **联合判别量**：`D = A_step / G_ub(config-matched)`，**裁定基准钉死为 K=16 档**（与 E7 异步 16 步块、E14 每 step 口径同构）；K=4/8 仅描述性（K=4 含 ~9% 块首瞬态偏置，不入裁定）。G_ub 取 E14 `kernel_sum_us_per_step_mean`（fused L128 73,983µs、two_pass L128 75,903µs、fused L512 84,891µs、two_pass L512 76,706µs）。
- **预注册三分支（先于测量写死）**：
  - `D ≥ 1.5` → `LAUNCH_BOUND_CONFIRMED_JOINT`：无插桩 A/step 超出膨胀上界的 1.5 倍以上——CPU 供给是绑定约束（45-52% 下界获直接计时证据）。
  - `0.8 ≤ D < 1.5` → `MIXED_CONFIRMED_JOINT`：与 E14 `MIXED_GPU_LAUNCH` 同向。**子区间补注（预注册）**：D∈[1.0,1.5) 时 A_step>G_ub，属严格 host-bound；该子区间不下强标签仅因确认余量 <50%（<1.5），非因 GPU 贡献可观——强标签的门槛是余量，不是 GPU 的存在。
  - `D < 0.8` → `GPU_DOMINATED_JOINT`：与 E14 方向冲突 → 触发调查（检查 A regime 是否被队列饱和或同步点污染），不得硬解释。
- **E7 锚（CA 必修③修正）**：E7 计时循环实为**异步 16 步块 + 末次单 sync**（`check_model_decode.py:66-85`）= 与本计划 Regime A 同构；故 E7 TPOT (153.691/158.335… ms) 与 A/step 直接可比，作一致性核验锚；S regime 与 A/S 比仅描述性。
- **队列饱和（CA 必修⑤）**：~1,024 pending launch 上限 < 每步 ~1,347 个核 ⇒ run-ahead <1 步（**队列常数 ~1,024 为 CUDA 文档默认值，未在本仓实测**）；预注册 **K=4/8/16 三档描述性敏感性**（每档独立计时块），若三档 A/step 稳定（极差 <5%）则队列饱和不影响稳态吞吐的结论成立。

## 2. 代码改动白名单（仅 2 个工具文件）

| 文件 | 改动 |
|---|---|
| `triadic-gdn-inference/scripts/launch_gap_probe.py`（新增） | 纯计时（**无 profiler、无 record_function**）：复用既有桥接（E4/BF16/FP32 state/fp_fusion=0/seed 20261126/pinned token）；prefill→warmup 4 步逐步 sync→对每个 K∈{4,8,16} 交替 S/A 各 3 块（顺序写死 S,A,S,A,S,A）→ 块末 state sha256 护栏 + finite + state_count=24→输出原始 JSON（每步 wall、块 wall、A/S、D、分支判定、三档 K 敏感性、commit、fp_fusion、token_hash） |
| `triadic-gdn-inference/tests/test_profile_tool.py`（追加） | classify_opt3 端点归属（1.5/0.8）、D 计算函数、K 敏感性判定纯逻辑测试 |

不改 `src/`、kernel、模型、冻结产物；默认无参行为不变；correctness 侧车 rel_logits 在本探针 **N/A+理由**（无 paired logits 对比）；**块末 state 哈希仅作记录**（pinned token 下状态逐步演化、各块末哈希必然互异，不作等值中止条件），中止条件 = 非有限 / state_count≠24；**末态哈希作跨 run 核验**：同 config 的 r1/r2 因同 seed/token/prefill 应逐位等值，不等则记 `determinism_check=fail` 并交 EA/DA 复核。

## 3. 运行矩阵（9 次，exit 直捕）

| 顺序 | run_id | 说明 |
|---|---|---|
| 0 | `smoke_opt3` | L128 fused 1×（K=4 单轮）验证脚本路径，meta 标 `smoke: true` 不入聚合 |
| 1–4 | `L128_fused_r1/r2`、`L128_two_pass_r1/r2` | L128 |
| 5–8 | `L512_two_pass_r1/r2`、`L512_fused_r1/r2` | L512（顺序同 T3） |

- 输出 `results/end_to_end/opt3_<run_id>.json`（新文件不覆盖）；聚合用 r1/r2。
- **RM（CA 必修④）**：START/END pid+exit 直捕；中止条件 = 非零退出/OOM/Traceback/非有限/state≠24/**冻结 hash 前后比对 21/21**/显存>3600MiB/单次>10min/总窗>40min；RM 日志 **append-only**（复用 `phase1_profile_rm.log`，Gate A 原始行保留）；rel_logits=N/A+理由。

## 4. 审计闭环（镜像正式 T3 + PS §51）

CA 方案审查（本文）→ 实现+逻辑测试 → CA diff → EA 执行前签署 → **PS §51 授权签** → smoke_opt3 → EA smoke 复审 → 8 次矩阵（RM 全程监视）→ EA 结果审计（联合分支判定 + 与 E14/E7 一致性）→ DA → Plan → 落 EXPERIMENT_LOG E15 + PAPER_DRAFT v0.4 → 提交。

## 5. 红线

全部采集非独立、无 bootstrap/CI；不宣称 speedup/门槛翻转；A/step 只回答"谁绑定供给"，**不重定义 TPOT**（E7 仍是唯一 TPOT 锚）；措辞上限：无插桩"直接计时"+联合裁定，不得写"无失真直接证明"；单模型/单 GPU 局限保持；E7/E13/E14 既有产物不覆盖。
