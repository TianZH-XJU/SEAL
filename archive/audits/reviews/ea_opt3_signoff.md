# EA 执行前签署（pre-execution sign-off）— OPT-3 无插桩 launch-gap 直测

- 签署对象：`OPT3_LAUNCH_GAP_PLAN.md` v2（三钉死版）+ `triadic-gdn-inference/scripts/launch_gap_probe.py` + `tests/test_profile_tool.py`（17+5=22 测试），拟执行 9 次矩阵（smoke_opt3 + 8 次正式，工作目录 triadic-gdn-inference，fp_fusion=0，.NET Process 直捕 pid/exit）。
- 授权链核对：评审者 2026-11-30 指令"启动 OPT-3 新五角色闭环，镜像正式 T3"（计划 L3 逐字引用）✓；CA 方案 `reviews/ca_opt3_plan.md` A/B/C 步 **PLAN PASS** ✓；CA diff `reviews/ca_opt3_diff.md` C/D 步 **DIFF PASS**（F1/F2/F3 闭环）✓；闭环位置 = EA 本签署 → **PS §51 授权签** → smoke_opt3 → EA smoke 复审 → 8 次矩阵 → EA 结果审计 → DA（计划 §4）。本 PASS 仅覆盖 OPT-3 九次矩阵，不解禁 T4/T5/T6/OPT-4（见 §6）。
- 签署方式：只读取证 + 纯逻辑测试复跑（`python -m pytest -q tests/test_profile_tool.py` = **22 passed, 45.69s**，无 GPU）；未改任何源码/数据/其他报告；唯一写入 = 本文件。
- 基线状态（git 实核）：HEAD `1215de0`；改动恰为 CA diff 审过白名单（test 文件 M + plan/probe 新增 + 两份 CA 报告），无其他漂移。

## 结论：**SIGN_OFF**（附六项钉死 + 非阻塞提示；无 CHANGES_REQUIRED 项）

---

## 1. E7 一致性容差（钉死，描述性、不入裁定）

- **锚统计量钉死为 E7 `per_token_us` p50**（= `per_token_ms_p50`×1000，16 步异步协议，与 Regime A 同构；源 `e7_recomputed_stats.json`，冻结 hash `5CB32741…F6B0C0EF`，分母 steps=16 逐字在档）。容差 **±5%**，区间端点按外向取整（floor/ceil）钉死如下：

| config | E7 锚 p50 (µs) | ±5% 容差区间 (µs) | G_ub (µs) | 区间内 D 带 |
|---|---|---|---|---|
| fused L128 | 153,691.27 | **[146,006, 161,376]** | 73,983 | [1.973, 2.181] |
| two_pass L128 | 158,709.70 | **[150,774, 166,646]** | 75,903 | [1.986, 2.194] |
| fused L512 | 154,265.47 | **[146,552, 161,979]** | 84,891 | [1.726, 1.908] |
| two_pass L512 | 158,335.49 | **[150,418, 166,253]** | 76,706 | [1.961, 2.168] |

- 判据语义：裁定档 K=16 的 `a_step_k16_us`（3 个 A 块 mean）落区间 → **E7 锚核验 pass**；超差 → **如实标注、不中止、不得重跑凑数**——A 块（perf_counter 増 + 4 步 warmup）与 E7（CUDA event + 2 步 warmup）计时实现存在合法差异，超差本身是可披露的描述性结果。
- 稳健性注记：E7 `mean_us`（155,009 / 158,666 / 152,993 / 159,253µs）全部落在各自 ±5% 区间内 → 容差对 p50-vs-mean 选择不敏感。
- 分支一致性注记：四 config 的区间内 D 带下界均 ≥1.73 > 1.5 ⇒ **±5% 带内任何落点都不可能翻转分支**；锚核验与联合裁定互不牵制。
- G_ub 四常数已对 `e14_kernel_census.json` `kernel_sum_us_per_step_mean` 逐值复核（73,982.63/75,902.84/84,891.48/76,706.26 → 取整 73,983/75,903/84,891/76,706，附 `g_ub_source`）✓。

## 2. determinism_check（钉死，硬门）

- 每个 config 的 r1/r2 完成后各跑一次 `python -u scripts/launch_gap_probe.py --compare-final-hash <r1.json> <r2.json>`（共 4 对），`determinism_check` **必须 pass**。
- **fail → 中止**（矩阵停止推进、后续闭环步骤全部暂停），交 DA 裁定；不得继续聚合/出结论。
- 可行性依据（实核）：`_hash_state` 只哈希张量字节、不含 `id(self)` 键值，插入序跨进程稳定；正式 T3 先例 r1/r2 sidecar 全 24 模块 state sha256 **逐位相等**（L128 fused、L512 two_pass 双双实测 True）⇒ 该硬门有先例支撑、非假阳性陷阱。
- 块末哈希仅记录（pinned 下状态必然演化），不设等值中止 ✓（脚本与计划 L26 一致）。

## 3. 联合三分支判定（钉死，预注册）

- **D = a_step_k16_us / G_ub(config-matched)**，裁定基准唯一 = K=16 档（E7/E14 同构）；K=4/8 仅入 `k_spread_pct` 敏感性字段，不入裁定。
- 端点归属（测试 `test_classify_opt3_endpoints` 钉死）：**D≥1.5 → LAUNCH_BOUND_CONFIRMED_JOINT（1.5 归强标签）**；**[0.8,1.5) → MIXED_CONFIRMED_JOINT（0.8 归 MIXED）**，其中 D∈[1.0,1.5) 为严格 host-bound 子区间（A>G_ub，强标签仅因余量 <50% 暂扣）；**D<0.8 → GPU_DOMINATED_JOINT → 触发调查（队列饱和/隐式同步污染排查），不得硬解释**。
- verdict 按 run 逐个如实报告；config 级结论仅当 r1/r2 落同分支才可写，分叉即如实披露交 DA。预期落点（E7 锚外推）D≈1.82–2.09，全带宽余 ≥21%。
- `as_ratio_descriptive_k16` 与 `k_spread_pct`/`k_saturation_stable_lt5pct` **仅描述**；K=4 块首瞬态理论偏置 ~9% 可能触线 ≥5%，属预期内描述性结果，不改裁定、不中止。

## 4. RM 前置（钉死，全部入合同）

- **21/21 冻结 hash 前后比对**：清单实体在档（`logs/48h/frozen_before_formal.txt` 恰 21 条，含 checkpoint `295ECD66…` 与 E7 `5CB32741…`）；RM 须在 smoke 前与 8 次矩阵后各独立复算一轮，任一 mismatch → 中止 ✓。
- 中止条件全套（计划 §3）：非零退出（.NET Process 直捕）/单次>10min/总窗>40min/OOM/Traceback/非有限/**state≠24**（24 有先例：Gate A 与正式 T3 全部 meta/sidecar 实核）/显存>3600MiB；超时击杀路径 END 行写 `exit=<非零>`。
- RM 日志 `phase1_profile_rm.log` **append-only**，Gate A 原始行字节级保留，禁截断 ✓。
- `rel_logits = N/A + 理由` 已在合同（计划 §2）+ 落盘字段 `correctness_rel_logits`（"unpaired probe; guardrail = finite + state_count + cross-run final-hash determinism check"）✓。
- 环境前置：`TRITON_DEFAULT_FP_FUSION=0` 由共享 loader **硬断言**（非 0 即 RuntimeError），运行编排须在进程启动前设置；JSON 落 `fp_fusion` 字段佐证 ✓。

## 5. 聚合与措辞红线（钉死）

- 聚合**必须按 `smoke:true` 过滤**（`opt3_smoke_opt3.json` 不入任何聚合/裁定）；smoke 的 `verdict_joint`/`k_spread_pct`/`a_step_k16_us`（实为 K=4 fallback 值，`k_list:[4]` 自披露）无裁定意义，smoke 只验执行路径。
- smoke 门槛照拟执行稿：exit=0 直捕、finite=true、state_count=24、无 OOM/Traceback、输出 JSON 可解析——全过方进矩阵。
- 矩阵样本 n=1/config/rep 非独立、**无 bootstrap/CI**；不宣称 speedup、不宣称门槛翻转、不重定义 TPOT（E7 仍是唯一 TPOT 锚）；单模型/单 GPU 局限保持；无插桩措辞上限 = "无插桩直接计时 + E14 联合裁定"，不得写"无失真直接证明" ✓。
- 基础设施已核：`results/end_to_end/` 无任何现存 `opt3_*`（零覆盖冲突）+ 脚本自带 refuse-to-overwrite + `--run-id` 必填 + smoke 强制 `k_list=(4,)` ✓；矩阵顺序（L128 fused→two_pass、L512 two_pass→fused）与计划 §3/正式 T3 mode_order 一致 ✓。

## 6. 边界

- **T4/T5/T6 与 OPT-4 不在本签署内**；本 SIGN_OFF 仅授权 §4 闭环推进至 PS §51 → smoke → 8 次矩阵，后续 EA smoke 复审、EA 结果审计、DA 各自另签。

## 非阻塞提示（结果审计时核对，不阻执行）

1. smoke JSON 字段名 `a_step_k16_us`/`d_ratio_k16` 在 smoke 下承载 K=4 值——聚合侧按 `smoke:true` 过滤即可，勿引用该字段出结论（CA diff 已留档，此处钉死到结果审计）。
2. `compare_final_hashes` 不校验两文件同 config；操作侧必须传对同 config 的 r1/r2 文件（错配方向只会 fail、不会假 pass，安全）。
3. r1/r2 计时漂移为描述性披露项（无数字硬门；硬门仅 exit/finite/state/final-hash/冻结 hash）。
4. 建议结果审计时顺带披露各 run 首个 warmup 步 wall vs 后续（无残余编译漂移留证，CA 非阻塞建议延续）。

## 独立核验证据汇总（全部只读/纯逻辑）

- 22 passed 独立复跑 ✓；F1 修复体实读（`sum(k_list)*6+5`=173/29 预算 + L98 预算断言 + L116/L128/L139 三处 `(1,1)` 断言封死 T=0 prefill 盲路径）✓；F2 纯函数 + 2 测试实读 ✓；F3 计划 L17 标注实读 ✓。
- decode 全链无隐式 sync（`triadic_gdn_decode.py` grep 无 .item/.cpu/synchronize/print/autotune；`tensor_hash` 的 .cpu 仅在取墙之后）✓；A 块 clean-start sync ✓。
- E7 计时循环 `check_model_decode.py:66-85`（异步 16 步 + 末次单 sync = A 同构）实读 ✓；E7/G_ub 全部数值逐位对源 ✓。
- 正式 T3 r1/r2 sidecar 24 模块 state sha256 跨进程逐位相等（两 config 实测）✓；frozen 21 条清单在档 ✓；git 基线 `1215de0` 与 CA diff 审计状态一致 ✓。

**EA 签署：SIGN_OFF**（2026-11-30；六项钉死如上，执行侧不得事后改容差/改基准/改中止语义——任何偏离须回 EA 复签）。

报告路径：`reviews/ea_opt3_signoff.md`（本文件，本次签署唯一写入）。
