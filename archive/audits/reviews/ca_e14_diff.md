# CA diff 审查（C 步，实现后、运行 E14 前）— E14 kernel census 分析器

- 审查对象（相对 HEAD 8065314）：新增 `triadic-gdn-inference/scripts/analyze_formal_traces.py`；修改 `triadic-gdn-inference/tests/test_profile_tool.py`（纯追加，`git diff` 无删改行）；`BOTTLENECK_HYPOTHESES.md`（含三项必修+附条件项落文）。另有 `reviews/ca_e14_plan.md` 系 CA 自身 A/复审报告（审计链文件，非实现改动）。
- 审查方式：只读 + 纯逻辑复核。已自跑 `python -m pytest -q tests/test_profile_tool.py` = **17 passed**（49.7s，CPU）；对 1 份真实 trace 做只读 `census_trace` 探针（见 §7，不落盘、不可引为 E14 结果）。未运行 GPU、未改任何源码/数据/其他报告（除本文件）。
- 日期：2026-11-30。CA 结论：**DIFF PASS（允许运行 E14 census）**。

## 1. 白名单与只读性 — PASS

- `git status`/`git diff HEAD --stat`：tracked 改动仅 `tests/test_profile_tool.py`（+51 行，纯追加）；untracked 仅上述脚本、假设文档、`reviews/ca_e14_plan.md`。**无 kernel/model/state/冻结产物改动** ✓。
- 脚本 import 仅 stdlib（argparse/bisect/json/pathlib/statistics），无 torch/cuda，物理上不可能触发 GPU ✓；唯一写路径是 `args.out`（`analyze_formal_traces.py:230`），默认 `results/end_to_end/e14_kernel_census.json`——实测该文件**当前不存在**，首次运行为纯新增，不覆盖任何既有产物 ✓；trace/meta/sidecar 全只读 ✓。

## 2. 归组正确性 — PASS

- 锚**只用 GPU 侧**：`:85` 严格判 `cat == "gpu_user_annotation"` 且 `name in STAGES`；CPU 侧 `user_annotation` 从未读取 → 无 CPU/GPU 混用、无双计 ✓。锚按 `(pid,tid)` 分轨（`:87`），kernel 亦按自身 `(pid,tid)` 查锚（`:107`），异轨核（测试 `k_otherstream` tid=2）落 unattributed ✓。
- innermost 包含：`bisect_right(starts, kts)-1` 后向前回溯，判据 `kts >= a0 and kend <= a1` 是**完整包含**（非仅起点落入）→ 跨界核（测试 195–215 跨 200 边界）对 conv/mlp 两区间包含均失败 → unattributed。`test_census_trace_grouping` 断言 `unattributed_count == 3`（跨界/区间外/异轨）且两 stage 各 1 核、exec 精确 5/10µs——**确实钉死了"不硬拆"** ✓。每核恰好计入 stage XOR unattributed 一次（`total_count` 二者之和，测试 `kernels==5`）✓。
- 只读探针（真实 L128_fused_r1，§7）：归组率 0.9218（exec 口径）与 plan 探针 92.2% 一致，逐 stage 计数 192/2688/2112/1344/2688/1344（=24/336/264/168/336/168 ×8 步）与 plan 附录逐项吻合——归组实现在真实 trace 结构上成立 ✓。

## 3. 裁定函数 — PASS

- `classify_h1`（`:42-48`）：`<0.25`→LAUNCH_BOUND_CONFIRMED、`[0.25,0.75)`→MIXED、`≥0.75`→GPU_DOMINATED，端点归属 0.25→MIXED、0.75→GPU_DOMINATED，与 docstring/`registered_rule` 输出串/`test_classify_h1_endpoints`（0.249/0.25/0.749/0.75 四点）三方一致，且已写入输出 JSON `registered_rule` 字段（"[0.25,0.75)"）供 EA 复核 ✓。与预注册 `BOTTLENECK_HYPOTHESES.md:33-36` 一致。
- E7 TPOT 分母按 (mode,L) ✓：脚本 153.691/158.710/154.265/158.335 vs 权威 `results/end_to_end/e7_recomputed_stats.json` p50 = 153.69126…/158.70970…/154.26547…/158.33549…——逐项匹配（3 位舍入误差 ≤0.0005ms，~3e-6 相对，方向中性）✓。
- 单位换算 ✓：`:173` `v / 1e3 / tpot`，v=µs/step → ms/step ÷ ms/token（1 step=1 token），无 1e3 错位；探针复核 62.2ms/step ÷ 153.691 = 0.405，与 plan 探针 40.5% 一致。`per_run_ratios` 逐 run 披露、`n_runs=2`（r1+r2）落实 plan §7.1 附条件项 ✓。

## 4. parse_name — PASS

- `:59-69`：先剥 `.trace.json`、`rsplit("_r",1)` 取 rep，再显式判 `head.endswith("_two_pass")` 剥后缀取 mode，fused 走 `rsplit("_",1)`；`_two_pass` 下划线歧义已消除（旧版会把 mode 解析成 "pass" → KeyError）。`test_parse_name` 覆盖 two_pass 带下划线 ✓。
- 完备性：`parse_name` 仅被 `main()` 中 glob `formal_L*_r[12].trace.json`（8 份正式文件）调用，gateA/profile/smoke/r0b/r3 均不进 glob，实际输入域内无崩溃路径；fused/two_pass 两模式均有测试或等价路径 ✓。

## 5. r3 排除与输出唯一性 — PASS

- `:161` glob `formal_L*_r[12].trace.json`：严格匹配 r1/r2 共 8 份，r3×4 全部排除（含未被点名污染的 L128_fused_r3、L512_two_pass_r3，统一规则）✓；smoke/gateA/profile_* 前缀不匹配 ✓。`excluded` 字段写死于输出 JSON ✓。
- 输出 `e14_kernel_census.json` 为新文件名，实测不存在 → 不覆盖任何产物 ✓（见 §1）。

## 6. 伪造/补值路径 — PASS

- unattributed 全保真：count/exec/median 三字段（`:141-144`），不摊派进 6 stage ✓；`attributed_exec_fraction` 自复算归组率并披露（落实 doc :26 要求）✓。
- None 不写死：`busy_fraction_window`/`exec_share`/`median`/`p90` 空值路径均返回 None 并原样落 JSON；聚合时 `or 0.0` 仅作用于"该 run 无核"的退化情形（真实 8 份 trace 各 stage 均非空），per-trace 原始行保留 None ✓。
- 无折减：ratio 全程原始 kernel-sum，无任何 2-3× 折减或事后调整代码路径；`registered_rule`/`note` 字段自declare"上界语义/不做 speedup 宣称"，与 `BOTTLENECK_HYPOTHESES.md:29` 预注册一致 ✓。roofline 硬编码 383,053,590×2B/192GB/s 且 `BANDWIDTH_NOTE` 注明厂商理论峰值属性 ✓（plan 复审建议落实）。

## 7. 只读探针（CA 复核用，**不得引为 E14 结果**）

`census_trace(formal_L128_fused_r1)`（只读，无写盘）：kernels=10,776（plan 区间 10,768-10,968 内）；unattributed 408=51/step×8、归组率 92.18%；stage exec mlp 207.2ms/8 步=25.9ms/step；top-1 为 cublasGemv——与 plan 附录探针全部同向同值。目的仅限：验证归组/单位换算在真实数据上成立（§2/§3），正式数值以 E14 运行 + EA 审计为准。

## 8. 非阻塞观察（移交 EA/RM，不构成返工）

1. **H8 布尔只按 count 判**：`h8_consistent_lt5pct` 仅用 count_diff<5%，exec 差以 `max_exec_share_abs_diff` 数值披露但不进门限，而 doc:22 写"count/exec 差异<5%"。两数俱在、可精确复算——EA 下结论时应同读两字段，勿只读布尔。
2. STEPS=8 硬编码（plan "建议"项，非强制）：未做 192÷24 自推导+meta 交叉报错。glob 限定 8 份正式 trace 均为 8 步（E13 记录），风险封闭。
3. busy 副口径实现为**核时间窗** busy（`window_us`=核 ts 跨度，探针 10.2%），与 doc:26 "profile-wall busy"（7.6%）口径不同；仅描述不参裁，且 `window_us` 同 JSON 披露——EA 表述时须写明"kernel-window"而非"profile-wall"。
4. `weight_mb_per_token` 用 2**20（=730.9MiB）但字段名 "mb"（十进制 766.1MB）；floor/gap 用原始字节计算不受影响，标签瑕疵。
5. `excluded` 串只点名 2/4 份 r3 理由（行为上 4 份全排除）；doc:4 "~28MB、2.3万事件" 仍为旧值——均系 plan 复审已列的非阻塞项，如实沿用。
6. 锚回溯对"同起点嵌套区间"会先命中最宽者、且内层包含失败即 break（跳过可能包含的外层）——真实 trace 中 6 阶段为同轨兄弟区间、不嵌套，且失败模式保守（落 unattributed，绝不误归组），无实际影响。
7. 主循环描述"新增 5 项/既有 12 项保留"与实测"新增 4 个测试函数/既有 13 个保留"拆分不符（总数 17 一致，`git diff` 纯追加无删改）——记账口径小疵，不影响结论。

## 9. 结论

六项必核对全部通过；无越界、无伪造/补值路径、无预注册偏离（H1 三分支端点、E7 分母、原始口径、r3 排除、unattributed 保留均与 plan PASS 版本及权威数据一致）。**DIFF PASS（允许运行 E14 census）**。运行后按五角色闭环走 EA。
