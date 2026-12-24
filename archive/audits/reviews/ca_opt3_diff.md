# CA diff 审查(C 步)— OPT-3 无插桩 launch-gap 探针实际实现(2026-11-30)

- 对象(相对 HEAD `1215de0`):新增 `OPT3_LAUNCH_GAP_PLAN.md`(v2+3 钉死版)、新增 `triadic-gdn-inference/scripts/launch_gap_probe.py`、`triadic-gdn-inference/tests/test_profile_tool.py` 追加 +29 行(文件末尾纯追加,既有 17 测试未动)。`git status` 佐证:仅上述 1 改 2 增;另有未跟踪 `reviews/ca_opt3_plan.md`(本人 A/B/C 步方案审查报告,流程产物,非源码白名单对象)。
- 方式:只读取证 + 纯逻辑模拟/测试(**未跑 GPU**;`python -m pytest -q tests/test_profile_tool.py` 复核 = **20 passed**, 44.05s)。核对锚:`src/models/triadic_gdn_decode.py`、`src/kernels/triadic_decode_fused.py`、`triadic_decode_two_pass.py`、`third_party/TriadicLinearAttention/model.py`、FLA `fla/ops/triadic_gdn/*`、`scripts/profile_model_decode.py`(被 import 复用,未改动)、`scripts/check_model_decode.py:66-85`、`results/end_to_end/e14_kernel_census.json`、`e7_recomputed_stats.json`。唯一写入 = 本文件。

## 结论:**DIFF CHANGES_REQUIRED**(1 项致命 + 2 项必修;修后仅需对 2 个白名单文件快速复核,无需重走全流程)

---

## F1(致命,必修)token 预算按 `max(k_list)` 计,实际消耗为 `Σ6k` — 默认矩阵裁定档 K=16 被空 token 污染

`launch_gap_probe.py:83`:`total_steps = max(k_list) * len(BLOCK_ORDER) * N_BLOCKS_PER_REGIME + 4`(=16×2×3+4=**100**),但 L95-117 循环实际消耗 `Σ_{k∈k_list} 6k + 4` = 6×(4+8+16)+4 = **172**,末尾 L120 还有 1 步 logits 步,合计需 **173**。纯逻辑模拟(可复核):

| k_list | tokens 尺寸 | 实际消耗 | 含末步需 | 首个空切片 |
|---|---|---|---|---|
| (4,) smoke | 28 | 28 | **29** | 末步 L120(`(1,28)[:,28:29]→(1,0)`,CPU 实测) |
| (4,8,16) 默认 | 100 | 172 | **173** | **(k=16, rep0, A, cursor=100)** |

后果链(逐步代码佐证):

1. cursor≥100 后每步 `tokens[:, cursor:cursor+1]` 为 `(1,0)` 空张量(CPU torch 实测);`decode_step` 中 `idx.ndim==2` 不触发 reshape,`wte` 得 `(1,0,emb)`。
2. `triadic_gdn_decode.py:180` `if x.shape[1] == 1 and ...` 判别失败 → **路由进 `prefill_forward(T=0)`**(L107-121),走 FLA `chunk_triadic_gdn` T=0 路径并 **L119 覆写 `_STATE`**——递归态被销毁、计时块内混入 prefill 调用。
3. **K=16(裁定档,L11 唯一口径)96 步中 72 步为空**:rep0 A 半块(第 9-16 步)、rep1/rep2 S+A 全空 ⇒ `a_means[16]`、`d_ratio_k16`、`verdict_joint`、该档块末哈希全部无效。K=4/8 档与 warmup(cursor≤76)不受影响。
4. **护栏对此全盲**:`torch.isfinite(logits)` 对 `(1,0,vocab)` 空真 → `final_logits_finite=true`;T=0 prefill 对 24 个模块逐一重写 `_STATE` → `state_count=24` 照样通过;末态哈希(跨 run determinism_check 的输入)哈希的是销毁后的状态——r1/r2 可能对"垃圾态"逐位等值而**假 pass**。
5. **smoke 档不住该缺陷**:smoke 全部计时块合法(cursor 4..27),仅末步/final 快照被污染 → smoke 会"绿着通过"(finite=true、state=24、A/step 数值貌似正常),随后 8 次正式矩阵默认即中招。FLA chunk 对 T=0 无 assert(L404-453 实读无 T 校验;grid=cdiv(0,BT)=0 不发射)——大概率静默污染而非崩溃,更危险。

**修复规格(均落在新探针文件内,不越白名单)**:`total_steps = sum(k_list) * len(BLOCK_ORDER) * N_BLOCKS_PER_REGIME + 4 + 1`(默认 173、smoke 29);并加**响亮护栏**防回归:`decode_step` 前断言 `idx.shape == (1, 1)`(或 `assert step_cursor + 1 <= total_steps`),使任何空切片立即 Traceback 而非静默路由;末步后可加 `assert logits.shape[1] == 1` 防 finite 空真。建议同步在 `probe()` 内断言每块 `blocks` 计数 = `len(k_list)*6`,供逻辑测试钉死。

## F2(必修,源自本 CA 终审清单②)D 聚合口径未按承诺入纯逻辑测试

计划 §2 测试行承诺"classify 端点归属、**D 计算函数**、K 敏感性判定";实现交付 classify/a_step+spread/compare 三测(20 passed),但 **"K=16 档 3 个 A 块取 mean + fallback=max(k_list)"的聚合口径**(probe L126-136 内联)无任何测试覆盖,且内联于需 GPU 的 `probe()` 中不可单测。本人实读核过该 6 行语义正确(mean over 3 A 块、K=16 优先、缺档 fallback),但度量口径无测试钉死即防漂移敞口(A 步 §2.1 同款原则)。**修复**:抽出纯函数(如 `aggregate_a_means(blocks, k_list) -> (a_means, s_means, a16)`)并加 1 测试(合成 blocks:三块 mean、K=16 基准、fallback、smoke 单档);顺带可覆盖 F1 修复后的块计数断言。

## F3(必修,源自终审清单④)队列常数缺"未在本仓实测"标注

计划 L17 已写入 ~1,024 pending < 每步 ~1,347 核 ⇒ run-ahead<1 步 + K 三档敏感性预注册(<5% 判据),但 B 步要求、终审清单④钉住的**"~1,024 为版本相关经典值、未在本仓实测"如实标注缺失**(现为事实性陈述)。脚本 `k_spread_pct` docstring 已注明"queue-saturation sensitivity"描述性质,常数本身可只留计划侧。**修复**:L17 一句话补注。

## 非阻塞留档(不阻 EA/PS,签署与执行侧核对)

- **E7 容差留位(用户清单#5 后半)**:§4 已留"EA 结果审计(联合分支判定 + 与 E14/E7 一致性)"槽位 ✓;±5% 数值容差(终审⑤建议)由 **EA 签署时钉死**,勿事后裁量。
- **超时击杀 END 行 `exit=<非零>`(终审⑥)**:§3 已列 START/END pid+exit 直捕 + 单次>10min/总窗>40min 中止条件;击杀路径 END 行的具体写法按正式 T3 先例,在 RM smoke 复审时核验。
- **smoke 字段命名**:smoke 下 `a_step_k16_us`/`d_ratio_k16` 实为 K=4 值——JSON 内 `smoke:true` + `k_list:[4]` 同披露,可接受;**EA 聚合必须按 `smoke:true` 过滤**(§3 契约)。
- **PS §51(终审⑦)**:签署时核验评审者指令权威来源并引用原文;本 diff 无代码侧动作。
- `git_dirty`/`adjudication_conventions` 字段、`opt3_*` 入 DATA_CONTRACT:维持 A 步"落账步执行"结论,不违反 2 文件代码白名单。

## 通过项(逐条留证)

1. **白名单 ✓**:恰 2 工具文件 + 计划文档;无 src/kernel/模型/冻结产物改动(`results/end_to_end/` 无 `opt3_*`,`glob` 实核);`profile_model_decode.py` 仅被 import 复用未改;探针 `--run-id` 必填、无参不可误跑;既有工具默认行为不变。
2. **无隐式 sync ✓(全链实读)**:`decode_step`(triadic_gdn_decode.py:187-197)→ `dispatch_forward`(L180,shape 元数据判别)→ `decode_forward`(L124-175,`_mark` 未启用即 nullcontext,纯张量算子)→ `triadic_decode_fused/two_pass`(形状元数据 + Triton 发射,无 autotune/item/cpu/print);author `model.py` 仅 `prepare_doc_batch`(L246)含 `.item()`,不在 decode 路径;FLA `fla/ops/triadic_gdn` 全目录 grep 无 item/cpu/print/sync。`tensor_hash` 的 `.cpu()` sync 仅发生于块末取墙**之后**(L114→L118)与全块结束后的末态快照,且每 A 块首有 clean-start sync(L108)、warmup 逐步 sync——A 块计时窗内零 sync。
3. **联合裁定口径 ✓(实现与计划一致,受 F1 数据污染)**:verdict 用 K=16 档 3 A 块均值;`classify_opt3` 纯函数端点 1.5/0.8 归属有测试钉死;A/S 仅描述字段(`as_ratio_descriptive_k16`,smoke 下如实为 null);K 缺失 fallback=max(k_list)。
4. **determinism_check 设计 ✓**:`_hash_state` 按插入序(snapshot 深拷贝保 `_STATE` 注册序,跨 run 稳定)哈希张量字节、**不含 `id(self)` 键**(对象 id 跨 run 不稳,被正确排除);`--compare-final-hash` 输出 `determinism_check: pass/fail` + 匹配布尔,测试双向覆盖;(注:F1 修复前其比较对象为销毁态,修复后语义成立)。
5. **常量无伪造 ✓**:G_ub 四值对 `e14_kernel_census.json` `kernel_sum_us_per_step_mean` 逐值核实(73,982.626/75,902.844/84,891.481/76,706.261 → 脚本取整 73_983/75_903/84_891/76_706,附 `g_ub_source`);E7 锚 153.691/158.335 ms 于 `e7_recomputed_stats.json` L70/L117 实在;E7 计时循环同构声明对 `check_model_decode.py:66-85` 实读成立(异步 N 步块 + 末次单 sync);verdict 仅由实测 D 计算、无硬编码;`spread<5%` 判据实现(L159 `spread < 5.0`)且 `k_spread_pct` 有纯逻辑测试。
6. **防覆盖/防误跑 ✓**:输出存在即 `refusing to overwrite`(L201-202);`--run-id` 必填;smoke 强制 k_list=(4,)(L194-195)并落 `smoke:true`。
7. **RM 前置在计划 §3 完整 ✓**:START/END pid+exit 直捕、非零退出/OOM/Traceback/非有限/state≠24/**冻结 hash 21/21**/显存>3600MiB/单次>10min/总窗>40min、`phase1_profile_rm.log` append-only 且 Gate A 原始行保留、rel_logits=N/A+理由(脚本侧 `correctness_rel_logits` 字段同口径落盘)。

## 修后复核口径

F1-F3 均为白名单内小改(F1 一行公式 + 2-3 行断言;F2 抽函数 + 1 测试;F3 一句话),不动裁定设计/G_ub/分支语义。修后 CA 仅复核 `launch_gap_probe.py` 的预算/断言/聚合函数与新增测试(纯逻辑可跑),计划文档看一句话补注;无需重走 A/B 步。**在 F1 修复并复核通过前,不得 EA 签署 → PS §51 → smoke。**

报告路径:`reviews/ca_opt3_diff.md`(本文件,本次审计唯一写入)。

---

# 复核(D 步)— F1-F3 闭环判定(2026-11-30,只读,未跑 GPU,唯一写入仍为本文件)

复核范围:`launch_gap_probe.py` 全文重读 + `OPT3_LAUNCH_GAP_PLAN.md` L17 + 测试 diff;`python -m pytest -q tests/test_profile_tool.py` = **22 passed**(46.29s,本人复跑)。

| 项 | 修复体(实读) | 判定 |
|---|---|---|
| **F1 token 预算** | L96 `total_steps = sum(k_list)*2*3 + 5`(默认 173=4 warmup+168 块+1 末步;smoke 29=4+24+1,与消耗公式逐位吻合);L98 预算断言;**L116(S)/L128(A)/L139(final)三处 `piece.shape==(1,1)` 断言**——空切片→T=0 prefill 的盲路径被封死为响亮 AssertionError;K=16 裁定档 96 步全为真 token;L94-95 why 注释钉死 max() 陷阱 | **闭环 ✓** |
| **F2 聚合口径测试钉死** | 新纯函数 `adjudication_a_step_us(blocks, k_list, adjudication_k=16)`(L60-68:K=16 档 A 块 mean、缺 16 时 fallback=max(k_list)、空块 ValueError),probe L152 改用之(替换原内联 `or` 表达式,语义等价);+2 测试:`test_adjudication_aggregation_pinned_to_k16`(K=16 均值 105.0,K=8 A 块与 K=16 S 块均被忽略;空块 raise)、`test_adjudication_fallback_uses_largest_k`(smoke 单档 4→50.0) | **闭环 ✓**(终审清单② 落实) |
| **F3 队列常数标注** | 计划 L17:"(**队列常数 ~1,024 为 CUDA 文档默认值,未在本仓实测**)"——"未在本仓实测"如实标注在位 | **闭环 ✓**(终审清单④ 落实) |

其余未动:G_UB 四常数/分支语义/插入序哈希/防覆盖/`--run-id` 必填均与首轮 diff 审查一致;非阻塞留档维持原判(E7 ±5% 容差 EA 签署时钉死、超时击杀 END 行 `exit=<非零>` RM smoke 侧核验、EA 聚合按 `smoke:true` 过滤、PS §51 签时核验评审者指令权威来源)。

## 最终结论:**DIFF PASS(允许 EA 签署→PS §51→smoke)**

F1-F3 全部闭环且无新缺陷引入;探针可按 §4 闭环进入 EA 执行前签署。边界不变:本 PASS 仅授权 OPT-3(9 次矩阵),不解禁 T4/T5b/T6/框架/E2E8/CUDA Graph,不构成 speedup/门槛翻转授权。

报告路径:`reviews/ca_opt3_diff.md`(复核节追加)。
