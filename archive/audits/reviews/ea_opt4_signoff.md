# EA 执行前签署（pre-execution sign-off）— OPT-4 隔离 GEMV/GEMM 权重流 microbench

- 签署对象：`OPT4_GEMV_MICROBENCH_PLAN.md` v2（CA D 步 PASS 基线，"不 cast" 括注已删实核）+ `triadic-gdn-inference/scripts/gemv_microbench.py`（211 行）+ `tests/test_profile_tool.py`（22+3=25 测试）；拟执行 3 次矩阵（smoke_opt4 + r1_full/r2_full，工作目录 `triadic-gdn-inference`，`TRITON_DEFAULT_FP_FUSION=0` 进程启动前置设置，.NET Process 直捕 pid/exit，RM 日志 `phase1_profile_rm.log` append-only）。
- 授权链核对：评审者 2026-11-30 顺序指令（OPT-3 → OPT-4（GEMV微基准）→ 制品打包 → ACL 差距再闭合；计划 L3 逐字引用）✓；DA `da_opt3_verdict.md` §2（顺序第 2 位）+ §5（OPT-4 要点预告）✓；CA 方案 A/B/C/D 四步 → **PLAN PASS 基线**（六处一句话级 (A)–(F)+(A*)(B*)(F*) 全闭环实核）✓；CA diff C/D 步 **DIFF PASS**（阻断级 predetermined-verdict 组合缺陷已修死：`aggregate_util_vs_spec` 无纲量 util 为唯一 verdict 输入 + 回归测试 L290-296 钉死；warmup 首 rep 逐层 sync 落实）✓。闭环位置 = 本签署 → **PS §52 授权签**（镜像 §51，基线提交在先生效）→ smoke → EA smoke 复审 → 2 次全量 → EA 结果审计 → DA（计划 §5）。
- 签署方式：只读取证 + 纯逻辑测试复跑（`python -m pytest -q triadic-gdn-inference/tests/test_profile_tool.py` = **25 passed, 22.38s**，无 GPU）+ safetensors header 只读解析；未改任何源码/数据/其他报告；唯一写入 = 本文件。日期：2026-12-01。
- 基线状态（git 实核）：HEAD `bee796a`；`git status` 恰为 CA diff 审过白名单（`tests/test_profile_tool.py` M + plan/script 新增 + 两份 CA 报告 untracked），无 src/kernel/model/third_party/冻结产物漂移 ✓。

## 结论：**SIGN_OFF**（附六项钉死 + 非阻塞提示；无 CHANGES_REQUIRED 项）

---

## 1. 裁定门槛（钉死，预注册端点）

- **强标签唯一输入 = 聚合 util（无纲量）**：`aggregate_util_vs_spec` = Σ(bytes_per_call×reps)/Σ(wall_us_per_call×reps) GB/s ÷ 192 spec（L77-79/L157/L171）；reps 全 family 均匀（N=200）⇒ 公式逐字等价计划 L24 钉死式 "Σbytes ÷ Σ真实µs"（per-call 加权）。`aggregate_verdict = classify_opt4(agg_util)`，GB/s 裸值只落 `aggregate_gb_s` 描述性分列——**回归测试 L290-296 钉死组合**（56.8 GB/s 聚合 → util 0.296 → FAR_OFF，旧 predetermined 路径在此必翻车）✓。
- **三分支端点预注册**（`test_classify_opt4_endpoints` 两侧钉死）：**util ≥ 0.60 → WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED（0.60 归强标签）**；**0.30 ≤ util < 0.60 → WEIGHT_STREAM_SUB_ROOFLINE（0.30 归 SUB）**；**util < 0.30 → WEIGHT_STREAM_FAR_OFF_ROOFLINE → 调查不硬解释**。三支物理可达（CA 方案 §4 实核非解析不可达）。
- **per-family verdict 并列呈现、不作强标签**（L156 `per_family_verdict` 随 family 行并列）；微小 family（gate_proj 0.34MB/gate_out 0.26MB）预期 FAR_OFF 噪声，仅描述性。
- 描述性注记（防结果审计争议）：per-call 口径下 lm_head 占 byte mass **71.3%**（65.5MB/91.97MB）、gate_up 12.5% ⇒ 聚合 util 由大 GEMV 主导；per-step 调用数加权（lm_head=1）只存在于 sanity 锚与份额描述表，**不进裁定**——此即钉死口径，不得事后换加权迁移端点。
- 时间基钉死：wall（perf_counter，块首尾 sync，热循环无逐步 sync）为裁定基准；CUDA Event 双轨仅描述、不相加不替换（L110-120）。bytes 口径 = 权重+bias（2B/entry），activation 流不计，字段/文档如实声明 ✓。

## 2. 聚合 sanity 锚（钉死，硬门）

- **锚量**：`per_step_weight_stream_us` = Σ(wall_us_per_call × calls_per_step)（六 per-layer family=24、lm_head=1，L82-83/L158）。
- **判据**：对 **G_ub 四 config 常数逐项** pass/FAIL（L51-52/L159）：L128_fused **73,983** / L128_two_pass **75,903** / L512_fused **84,891** / L512_two_pass **76,706** µs——本轮对 `e14_kernel_census.json` `kernel_sum_us_per_step_mean` 逐值复核（73,982.63/75,902.84/84,891.48/76,706.26，config 映射 fused128/two_pass128/fused512/two_pass512 逐项一致 ✓）。
- **FAIL（任一项）→ 中止矩阵、交 DA**，不得继续聚合/硬解释。量化语义：FAIL ⇔ per-step 聚合有效带宽 < ~9.46 GB/s（699.79MB ÷ 73,983µs）——仅病理性结果可触发；隔离预期 20-150GB/s ⇒ 预期 4/4 pass。锚为护栏不入裁定 ✓。

## 3. r1/r2 稳定性（钉死，描述性）

- 两 run aggregate util 相对差异 **<10%** 为描述性披露项：超差 → **如实标注、不中止、不得重跑凑数**（OPT-3 §1 E7 锚同款语义）；无数字硬门，硬门仅 §2 锚 + exit/finite/冻结 hash。r1/r2 = 同日热循环复本，n=2 非独立。

## 4. CA 非阻塞 4 项处置（钉死，账面披露、不改码）

1. **队列深度预注册句失真披露**：计划 L27 "pending ~200 ≪ ~1,024" 对实现不成立——per-family 热循环 200×24 ≈ **4,800** 个无 sync launch（6/7 family）将触 ~1,024 pending 上限，属**良性 host 背压**（GPU-bound：背压仅令 host 让路，wall≈GPU 吞吐即所测；host-bound：队列浅、保守 wall 已披露）。落账/结果审计一句披露修正，裁定量不受影响。
2. **finite guard 依赖先验**：代码 `finite_guard` 只盖计时输出；权重 finite 残余由 `results/correctness/conversion_error.json` 先验覆盖（**315 tensors、max_abs 0.015554**，本轮只读复验 ✓）。接受该先验为护栏基础；结果审计逐 run 复核 `finite_guard=true`。
3. **memcpy 有效值口径**：D2D `copy_()` 实测 gb_s = bytes-copied/s **有效值**（DRAM 实际流量 2×：一读一写）；**仅经验参考、不与 192 spec 等同、不作 spec 替代**（note 字段在案）；H2D 以缺席兑现禁用 ✓。
4. **拒覆盖预检**：代码内检查在测量后（SystemExit，L193-194）——**smoke 阶段覆盖**：smoke 成功后须以重复 `--run-id smoke_opt4` 复跑一次验证拒覆盖生效（预期非零 exit、既有文件字节不动）；此后 RM 对每次 launch **起跑前预检** `opt4_<run_id>.json` 不存在（`results/end_to_end/` 现列 0 个 `opt4_*` ✓）。

## 5. 红线（钉死，全部保持）

- **isolated ≠ in-situ**：隔离 microbench 不冒充 in-situ 真值；in-situ GPU 级占比仍以 E14 census 为结构证据（`isolated_not_in_situ: true` L162 + docstring L18）；mlp 反差对照表（T7 §6：isolated µs/step ÷ A/step vs census 42.5-45.2%）仅描述性，不作裁定。
- **真实权重只读不落盘**：safe_open lazy 读 → `.to(torch.bfloat16)`（同 `load_e4_model.py:48` 转换路径，本轮实读核对该行 = `gpt.to(dtype).to("cuda")` ✓）→ `.cuda()`；脚本唯一写路径 = `opt4_<run_id>.json`；E7/E13/E14/E15 产物与 Gate A 原始行零触碰（RM 日志 append-only，OPT-3 行保留实核 ✓）。
- **无 bootstrap/CI**（n=2 热循环复本非独立）；**不宣称 speedup/门槛翻转/TPOT 重定义**；**192GB/s spec 未实测**（SPEC_NOTE 落账）、memcpy 仅经验参考；单模型/单 GPU 局限保持；`correctness_rel_logits = N/A + 理由`（隔离算子计时）✓。

## 6. 边界与执行前置（钉死）

- **冻结 22 项（21+census）前后比对**：`logs/48h/frozen_before_formal.txt` 实数 **21 条**（含 checkpoint `295ECD66…`、E7 `5CB32741…`）本轮实核 ✓；`e14_kernel_census.json` 不在其中、本轮起新入列为第 **22** 项——**执行前 sha256 预登记 = `EEC5B7EDE4C9C37C75ECEA233B83170F0B2B87DF592653CB99D20A4F2E7B1B20`**；RM 于 smoke 前与 2 次全量后各独立复算一轮，任一 mismatch → 中止。
- **执行前置**：`TRITON_DEFAULT_FP_FUSION=0` 必须在进程启动前设置（脚本硬断言 RuntimeError、fail-fast 在任何 GPU 工作之前，L144-145）；.NET Process 直捕 pid/exit；RM 日志 `phase1_profile_rm.log` append-only；中止条件全套（计划 §4：单次 >10min / 显存 >3600MiB / OOM / Traceback / 输出非有限 / 非零 exit）。时长/显存包络预估：~1.4GB F32 lazy 读 + 热循环 ≈ 分钟级 ≪ 10min；峰值显存 ≤ ~578MB（memcpy 512MB + 末 family）≪ 3600MiB ✓。
- **smoke 门槛（照拟执行稿钉死）**：exit=0 直捕、stdout JSON 可解析、`wall_us_per_call` finite、拒覆盖生效（§4.4）；smoke JSON 落 `smoke: true` → **不入任何聚合/裁定**；smoke 的 aggregate/verdict 字段（单 family N=20、无 memcpy）无裁定意义，仅验执行路径。全量 run 追加硬门：sanity 锚 4/4 pass。
- **T4/T5/T6 不在本签署内**；本 SIGN_OFF 仅授权计划 §5 闭环推进至 PS §52 → smoke → 2 次全量，EA smoke 复审、EA 结果审计、DA 各自另签；不解禁框架/E2E8/CUDA Graph/质量评测（PS §51.2 同款越界自动失效条款保持）。

## 非阻塞提示（结果审计时核对，不阻执行）

1. `baseline_commit` 仅 HEAD（`bee796a`）无 git_dirty 字段——运行时工作树含本脚本 untracked 属预期，随账一句注明（OPT-3 同款）。
2. r1/r2 执行窗与 GPU 时钟/温度态披露（CA 非阻塞建议；未记录则如实登记，E14 r3 先例）。
3. mlp 反差对照表为结果审计交付物（T7 §6 登记），连同 700+65.5(wte)≈765.5 vs 766.1MB/token 干净核对的"不做等式宣称"措辞一并落账。
4. 字段名 `weight_source`（CA 曾建议 `weights_source`）纯命名差异；`opt4_*` 字段落账时登记 `DATA_CONTRACT_FIELDS.md`（文档层，不违 2 文件白名单）。

## 独立核验证据汇总（全部只读/纯逻辑）

- **25 passed 独立复跑**（22.38s，无 GPU）✓；aggregate 组合回归钉（GB/s>0.6 而 util 0.296 仍判 FAR_OFF）测试实读 ✓。
- safetensors header 只读解析：**315 keys 全 F32** ✓；qkv/gate/gate_out(+bias)/o/gate_up/down 各 24 层 + lm_head 1 ✓；形状 [3136,1024]/[168,1024]/[1024,128]+bias[1024]/[1024,1024]/[5632,1024]/[1024,2816]/[32000,1024] 与 FAMILIES/计划表逐项一致 ✓；config n_layer=24/n_embd=1024/gate_rank=128/vocab_size=32000 ✓。
- family_bytes 七项算术复核（6,422,528/344,064/264,192/2,097,152/11,534,336/5,767,168/65,536,000）✓；per-step 合计 24×26,427,392+65,536,000 = 699,793,408B ≈ 700MB 与计划 L18 一致 ✓。
- G_ub 四常数对 census 逐值+config 映射复核 ✓；conversion_error.json 315 tensors max_abs 0.015554 ✓；frozen 21 条 + census 第 22 项 hash 预登记 ✓；`results/end_to_end/` 零 `opt4_*` 冲突 ✓。
- 代码行级：fp_fusion 硬断言 L144-145、warmup 首 pass 逐层 sync L103-105、热循环无逐步 sync + wall/event 双轨 L110-120、util 唯一 verdict 输入 L77-79/L157/L171、sanity 逐项 L159、memcpy D2D ≥256MB/smoke 跳过 L126-139/L175、拒覆盖 L193-194、--run-id 必填 L183 ✓。

**EA 签署：SIGN_OFF**（2026-12-01；六项钉死如上，执行侧不得事后改端点/改锚/改加权/改中止语义——任何偏离须回 EA 复签）。

报告路径：`reviews/ea_opt4_signoff.md`（本文件，本次签署唯一写入）。
