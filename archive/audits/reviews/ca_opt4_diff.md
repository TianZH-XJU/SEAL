# CA 实 diff 审查（C 步）— OPT-4 GEMV/GEMM microbench 实现（对照 CA-PASS 方案 v2 终审钉死项）

- 审查对象（相对 HEAD `bee796a`）：`triadic-gdn-inference/scripts/gemv_microbench.py`（新增，205 行）+ `triadic-gdn-inference/tests/test_profile_tool.py`（+30 行，恰 3 测试）+ `OPT4_GEMV_MICROBENCH_PLAN.md`（v2 终版，授权/钉死基线）。`git status` 实列：仅 `tests/test_profile_tool.py` M + 2 个新增对象 + 本 CA 报告自身；**无 src/kernel/model/third_party 改动 ✓**。
- 审查方式：只读取证（read/grep/只读 shell）；**未运行 GPU**；纯逻辑复核已执行：`python -m pytest -q tests/test_profile_tool.py` = **25 passed** 复现 ✓；safetensors header 只读解析（315 keys 全 F32 实核）；聚合裁定组合缺陷以纯逻辑脚本复现（见 §9）。本报告为唯一写入。
- 事实锚：`profile_model_decode.py:32/34/333`（CKPT=checkpoints/original/model.safetensors、OUTDIR=results/end_to_end、subprocess_check=git rev-parse HEAD）、`load_e4_model.py:48`（`gpt.to(dtype).to("cuda")`——"同路径"引用准确 ✓）、`e14_kernel_census.json` 四 config `kernel_sum_us_per_step_mean`=73,982.6/75,902.8/84,891.5/76,706.3、author `model.py:148-157,179-180`、`results/end_to_end/` 无 `opt4_*` 冲突（实列 0）✓。

## 9 项钉死核对（逐项，行级证据）

| # | 项 | 核验 | 判定 |
|---|---|---|---|
| 1 | 权重路径 | L84-92：`safe_open(CKPT, device="cpu")` lazy 读 → `get_tensor`（实核全 315 keys F32）→ `.to(torch.bfloat16)` → `.cuda()`，与 `load_e4_model.py:48` 同构 ✓；gate_out bias L89 `key.replace(".weight",".bias")` 兼取、同 cast 同上 GPU ✓（header 实核 `gate_out.bias` [1024] 存在）；全 24 层 L86 `range(N_LAYERS)`，N_LAYERS=24 ✓；lm_head 单 key `lm_head.weight`（无 `{i}` → 1 层）✓；七 family 形状与 header/author model 逐项一致（qkv [3136,1024]、gate [168,1024]、gate_out [1024,128]+bias、o [1024,1024]、gate_up [5632,1024]、down [1024,2816]、lm [32000,1024]）✓ | **PASS** |
| 2 | 调用形式 | L97 `torch.randn(1, in_features, device="cuda", dtype=torch.bfloat16)`；L99/L103/L111 `F.linear(x, w, b)`（bias=None/张量随 family）✓；计时路径无其他 cast（`.to(` 仅在 `_load_family` 权重处）✓；无 FLA/桥接 import（仅 torch+profile_model_decode 纯模块级）✓ | **PASS** |
| 3 | 计时 | warmup：L98-104 = 20 passes（1+19）、每 pass 后 sync ✓ 计时外 ✓；**但首 pass 为整层扫后单次 sync，非钉死项"首 rep 逐层 sync"**，且 L98 行内注释 "sync each" 与代码不符（必修 3，一句话级）；热循环 N=200（L109-111）无逐步 sync、首尾 sync（L106/L113）✓；wall=perf_counter（L107/L114）裁定基准 ✓；Event 双轨仅描述——`event_us_per_call` 不进 aggregate/per_step/任何 verdict ✓；聚合公式 L72-74 = Σ(bytes×reps)/Σ(wall_us×reps)，与钉死式逐字一致 ✓ | **PASS△**（首 rep 逐层 sync 缺 → 必修 3） |
| 4 | 三分支/bytes/裁定 | `classify_opt4` L56-62：≥0.60 MEMORY_BOUND、≥0.30 SUB、<0.30 FAR_OFF，开闭归属与 plan L27 一致 ✓，测试 L262-268 钉端点（0.60/0.30 两侧）✓；`family_bytes` L65-67 = 权重+bias 2B/entry，七 family 算术逐项对上 plan 表（6,422,528/344,064/264,192=262,144+2,048/2,097,152/11,534,336/5,767,168/65,536,000）✓ 测试 L271-276 ✓；per_family_verdict L151 并列 ✓、强标签聚合 L165——**组合缺陷（必修 1）** | **FAIL→必修 1** |
| 5 | sanity 聚合锚 | L77-78 `per_step_share_us` = Σ(wall_us_per_call × calls_per_step)（lm_head calls=1 含入）✓；L51-52 G_UB_US 四常数与冻结 census 逐值+config 映射核对（L128_fused 73,983/L128_two_pass 75,903/L512_fused 84,891/L512_two_pass 76,706 ↔ census length+mode 逐项）✓；L154 四 config **逐项** pass/FAIL（非逐 family 中位）✓ | **PASS** |
| 6 | memcpy | L121-134：D2D `dst.copy_(src)`、`min_bytes=256*2**20` ≥256MB ✓；全代码无 H2D 路径（"H2D 禁用"以缺席+note 兑现）✓；smoke 跳过 L169（`if not smoke else None`）✓；峰值显存 512MB（src+dst）≪ 3600MiB 阈 ✓ | **PASS** |
| 7 | 防护 | fp_fusion 硬断言 L139-140（非 "0" 即 RuntimeError abort）+ L159 落账 ✓；拒覆盖 L187-188（SystemExit）✓；`--run-id` required L177 ✓；finite_guard L171（输出非有限）✓；`isolated_not_in_situ: True` L162 + docstring L18 声明 ✓；correctness N/A+理由 L170 ✓；`weight_source`/`warmup_reps`/`n_reps`/`baseline_commit` 字段齐 ✓ | **PASS** |
| 8 | 越界 | git 实列恰 3 对象文件；脚本唯一写路径 = `results/end_to_end/opt4_<run_id>.json`（现列 0 冲突、拒覆盖兜底）✓；checkpoint 只读（safe_open，无任何落盘/写回）✓；E7/E13/E14/E15/Gate A/frozen_before_formal.txt 无代码引用、未触碰 ✓；逐 family 加载后重绑定释放，峰值显存 per-family（gate_up ~277MB 最大）≪ 阈 ✓ | **PASS** |
| 9 | 伪造路径 | 逐 family verdict = 实测 `gbps/SPEC_GB_S` L150-151 ✓；G_UB_US/SPEC_GB_S 为预注册常数（合法硬编码）✓，无实测数值硬编码 ✓；**但聚合强标签不是由实测 util 算出**：L165 `classify_opt4(agg)` 中 `agg` 为 GB/s（L74 `# GB/s`）而非 util，0.60/0.30 端点作用在 GB/s 量纲上 ⇒ 任何实测 ≥0.6 GB/s（= spec 的 0.3%）恒判 `WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED`——**预注册强标签被组合错误 predetermined**（必修 1）。纯逻辑复现：hypothetical 1.0 GB/s（真实 util=0.0052，应判 FAR_OFF）→ 代码输出 MEMORY_BOUND_CONFIRMED；测试自有 fixture（56.8 GB/s → 真实 util 0.296 应判 FAR_OFF）同翻支 | **FAIL→必修 1** |

## 必修清单（行级，均为纯文本/一两行级，不动测量结构）

1. **[阻断级] 聚合裁定组合缺陷** — `gemv_microbench.py` L164-165（打印 L192 随字段自动一致）：`aggregate_util` 返回 **GB/s**（L71-74 及测试 L287-288 `expect_gbps` 均按 GB/s 钉），而 `classify_opt4` 端点 0.60/0.30 作用域为 **util**（per-family 路径 L150-151 正确除以 SPEC_GB_S，聚合路径漏除）。修法：
   ```python
   "aggregate_util_vs_spec": agg / SPEC_GB_S,          # 字段名承诺 util，不得存 GB/s
   "aggregate_verdict": classify_opt4(agg / SPEC_GB_S),
   ```
   （可并行加 `"aggregate_gb_s": agg` 保描述性带宽。）
2. **[必修伴随，测试侧] 裁定组合无覆盖** — `tests/test_profile_tool.py` L279-289 仅钉 GB/s 返回值，未覆盖 util→verdict 组合，25-pass 恰好绿灯放行必修 1 缺陷。补一条组合断言（或新增纯函数 `aggregate_util_vs_spec(rows)` 并测三端点），如 `assert classify_opt4(aggregate_util(rows) / SPEC_GB_S)` 于 0.60/0.30 边界两侧。
3. **[一句话级] warmup 首 rep 逐层 sync** — `gemv_microbench.py` L98-100：现为首 pass 全 24 层连发后单次 sync；钉死项（暨 L98 自身注释 "sync each"）要求首 rep 逐层 sync。将 `torch.cuda.synchronize()` 移入首层循环内（一行，零测量影响、纯 init 逐层冲刷语义对齐）。

修毕仅需 CA 快速确认上述行 + 重跑纯逻辑测试（预期 26 passed），无需重走完整 diff 审。

## 非阻塞提示（EA/PS §52/落账阶段处置）

- **队列深度披露**：plan L27 "pending ~200 ≪ ~1,024" 仅对 lm_head（200 launches）成立；实现的 per-family 单块热循环为 200×24 ≈ **4,800** 个无 sync launch（6/7 family），将触 ~1,024 pending 上限的良性 host 背压。裁定量不受影响（GPU-bound：背压仅令 host 让路，wall≈GPU 吞吐即所测；host-bound：队列浅、保守 wall 已披露），但预注册队列句在账面为假——建议 EA/ledger 一句披露修正（或改逐层分段计时，per-call 均值不变）。
- **finite guard 对象**：现 guard 计时输出（plan L45 "输出非有限中止" ✓）；A 步必修2 原意的 cast 后权重 isfinite 未入绑定方案文本亦未实现——风险已被 `conversion_error.json`（315 tensors finite）先验覆盖，建议一行 `torch.isfinite(w).all()` 于 `_load_family` 转真护栏。
- memcpy D2D 按 bytes-copied/s（有效值）报告，DRAM 实际流量 2×：描述性且保守，建议 note 字段注明口径；拒覆盖检查在测量后（id 冲突浪费一次 GPU run），建议起跑前预检；`baseline_commit` 仅 HEAD 无 git_dirty（A 步提示沿用）；字段名 `weight_source` vs 建议 `weights_source` 纯命名差异，不影响。

## 结论

**DIFF CHANGES_REQUIRED** — 权重路径（真实 F32 lazy→BF16→cuda、24 层、bias 同路）、调用形式（F.linear+BF16 输入）、热循环计时结构、三分支端点与 classify 一致性、bytes 口径、聚合 sanity 锚（G_ub 四常数逐值核对一致、逐项判）、D2D memcpy、全部防护项、白名单与冻结产物零触碰：**逐项 PASS**；唯**聚合强标签的组合缺陷**（GB/s 直喂 util 端点 ⇒ 预注册裁定 predetermined 为 MEMORY_BOUND，违反钉死项 4/9 的"verdict 只由实测 util 计算"）为阻断级必修，加测试组合覆盖缺失与 warmup 首 rep 逐层 sync 两处一两行级必修。三处修毕经 CA 快速确认后即可 **EA 签署 → PS §52 → smoke**。

报告路径：`reviews/ca_opt4_diff.md`（本报告为本次审查唯一写入）。

---

# 快速确认（D 步）— 3 项必修闭环判定（2026-12-01，只读，未跑 GPU，唯一写入为本追加节）

对象：修订后 `gemv_microbench.py`（211 行）/ `tests/test_profile_tool.py`。逐项：

| 必修 | 核验（行级实读） | 判定 |
|---|---|---|
| ① 聚合组合 | 新增 L77-79 `aggregate_util_vs_spec()` = `aggregate_util(rows)/spec_gb_s`（默认 SPEC_GB_S=192.0）→ 无纲量 util，docstring 明示 "The only verdict input" ✓；L157 `agg_util = aggregate_util_vs_spec(rows)`；L171 `aggregate_verdict = classify_opt4(agg_util)`——verdict 只吃 util ✓；L170 `aggregate_util_vs_spec` 字段存 util ✓、L169 新增 `aggregate_gb_s` 描述性分列 ✓（打印 L198 随字段自动一致 ✓）；`aggregate_util` docstring 诚实改标 "-> GB/s aggregate" ✓。纯逻辑复核 fixture：56.798 GB/s ÷ 192 = 0.2958 → FAR_OFF（旧缺陷代码此处输出 MEMORY_BOUND）——predetermined-verdict 路径已死 | **闭环 ✓** |
| ② 测试组合覆盖 | L280-296：`aggregate_util_vs_spec(rows)` ≈ `expect_gbps/SPEC_GB_S`（1e-12）✓；`classify_opt4(util) == FAR_OFF`（util 0.296<0.30）✓；L295 **回归钉**：`assert aggregate_util(rows) > 0.6`——显式证明"GB/s 裸值已越 0.60 而 util 远低"仍判 FAR_OFF，旧 bug 在此 fixture 必翻车 ✓；L296 组合复断言 ✓。断言并入既有 `test_aggregate_util_and_share`（无新测试函数 ⇒ 计数 25 不变，与复核一致）。`python -m pytest -q tests/test_profile_tool.py` = **25 passed** 本机复现 ✓ | **闭环 ✓** |
| ③ warmup 首 rep 逐层 sync | L103-105：首 pass 循环体内 `F.linear(x,w,b)` 后即 `torch.cuda.synchronize()`——逐层 sync 实装 ✓，注释同步改 "sync per layer"（与代码一致）✓；余 19 reps 每 pass 末 sync（L106-109）、合计 20 reps 全在计时外 ✓；热循环结构未动（L114-118 无逐步 sync、首尾 sync）✓ | **闭环 ✓** |

另核 ✓：其余代码与 C 步审查版逐段比对零意外改动（FAMILIES/G_UB_US/load 路径/memcpy/sanity 锚/防护字段全同）；git 实列仍恰 3 对象文件（+2 报告），无 src/kernel/model/冻结产物触碰。

## 快速确认结论

**DIFF PASS（允许 EA 签署 → PS §52 → smoke）** — 3 项必修全部一句话级/一两行级闭环：聚合强标签现由实测 util（GB/s÷192 spec）计算且被回归测试钉死、GB/s 与 util 字段分列诚实、warmup 首 rep 逐层 sync 落实；25 passed 复现。非阻塞 4 项（队列深度披露、cast 权重 isfinite 护栏、memcpy 有效值口径注记、拒覆盖预检）留 EA/PS §52 阶段处置，不阻塞签署。

报告路径：`reviews/ca_opt4_diff.md`（快速确认追加节）。
