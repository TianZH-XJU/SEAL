# 代码审计记录 #1 — Stage A 最小 Triton 冒烟

- 日期：2026-11-26
- 范围（仅此三件）：`triadic-gdn-inference/src/kernels/minimal_triton_smoke.py`、`triadic-gdn-inference/tests/test_minimal_triton_smoke.py`、`triadic-gdn-inference/results/stage_a_smoke.log`
- 审计方式：只读（`read`/`grep`/`git status`）；未修改源码、数据、文档或其他日志；本文件为唯一写入。
- HEAD：`94302a85e2615886ea13f5e4c57e9f480fdd65a9`（提交内容未变；被审文件为工作树未跟踪新增）。

## 1. 逐项核对（依据 `reviews/code_auditor_init.md` 第 1 节）

| 审计项 | 判定 | 证据（路径:行） |
|---|---|---|
| 仅为 Stage A 环境 smoke，非研究贡献 | **通过** | `minimal_triton_smoke.py:1-4` 文档串明确 “Stage A smoke kernels … NOT research contributions and are not Triadic GDN code”；`test_minimal_triton_smoke.py:1` 同样声明；内容仅为 vector add / row reduction / masked 2D tile copy（`:13-38`） |
| 不存在把此代码误称为 Triadic GDN kernel 的表述 | **通过** | 两个源文件与日志中唯一 `Triadic` 出现是否定式声明（`minimal_triton_smoke.py:4`）；全目录 grep `triadic_decode\|fused\|naive_recurrent\|oracle\|fla` 无匹配；没有 state、`E/K/V`、`g/beta/scale` 等 triadic 结构 |
| 越界 / 未 mask 访存 | **通过** | `_vec_add:15-19` load/store 均 `mask=offs<N`，grid=`cdiv(numel,BLOCK)`（`:44`）；`_row_reduce:25-29` load 有 `cols<WIDTH`，store 每 row 一次且 grid=`(rows,)`（`:53`）；`_tile_copy:34-38` load/store 同用 `(rows<M)&(cols<N)` 二维 mask，grid=`(cdiv(m,bm),cdiv(n,bn))`（`:61`）；测试刻意用非整齐尺寸 4097 / 7×513 / 33×17（`test:19,25,30`）覆盖尾部 |
| dtype / shape 安全 | **通过** | `vec_add:42-45` `empty_like` 保持 dtype，断言 numel 与 CUDA；`row_reduce:49-54` 要求 2D，`block=next_power_of_2(width)`，`.to(tl.float32)` 后 `tl.sum` 再存 FP32 输出（`:28,52`），避免低精度累加；`tile_copy:57-61` 要求 2D、`empty_like`，FP16 精确复制测试 `test:30-31`（`atol=0`）通过；`assert x.is_cuda` 等前置条件明确 |
| CTA / 输出地址冲突 | **通过（smoke 范围内）** | 三个 kernel 的输出分别是逐元素一一对应、每行一个 store、二维 tile 互不重叠；无 atomic、无跨 CTA 共享状态 |
| 实际执行证据 | **通过** | `stage_a_smoke.log` 末行 `4 passed, 1 warning in 2.68s`，与测试文件中 4 个 test 函数（`test:14,18,24,29`）一一对应；日志为 UTF-16LE 带 BOM（首字节 `FF FE`），读取需按 Unicode 解码，非代码缺陷 |
| SM86 环境门槛 | **通过** | `test:14-15` 断言 `get_device_capability(0)==(8,6)`；kernel 成功启动执行，即在该设备上完成 JIT 编译与运行；日志中的 `TRITON_DEFAULT_FP_FUSION is unset` 警告为 Triton 3.9 默认行为提示，非失败 |
| 三阶数学 / state 顺序 / decay 广播 / E 维 / scale / two-pass vs fused / FP32 state / prefill-decode 衔接（检查表 M/S/D/E/T/L/P 项） | **不适用（N/A）** | 本提交不含任何 triadic 数学或 state 代码；按 `DEV-EXECUTION-PLAN.md` §7 阶段顺序，这些门槛属于阶段 2/4/5/7，不能因本 smoke 通过而视为已满足 |
| 是否已用 FLA oracle | **确认未使用（符合当前阶段）** | 全部被审文件无 `fla`、`import fla`、`naive_recurrent`、`oracle` 等引用；`EXPERIMENT_LOG.md:19` 仍记录 `fla: ModuleNotFoundError`；本提交未写 triadic kernel，故未触发“无 oracle 不得写 kernel”禁令 |

## 2. 非阻断提示（不改变判定，交由主会话处理）

1. 台账滞后：`PROJECT_STATUS.md:16` 仍将阶段 1 标为 `NOT_STARTED`、`EXPERIMENT_LOG.md:10` 仍为 `PENDING`，与 `4 passed` 不一致；建议主会话更新（不在本审计写权限内）。
2. `__pycache__/`（两个目录）为运行产生物，建议加入 `.gitignore` 或清理，避免混入后续提交。
3. 后续正式 benchmark 前建议固定 `TRITON_DEFAULT_FP_FUSION`（日志警告），保证算子对照可复现；Stage A 无需。
4. 日志缺 pytest session header（仅见进度点与 summary），不影响 `4 passed` 的判定；若需更强证据，建议主会话保留完整 `-q`/`-v` 输出。

## 3. 结论

**通过（PASS）— 仅限 Stage A 环境冒烟范围。**

- 未发现越界/未 mask 访存、dtype/shape 隐患、CTA 输出冲突或误导性“Triadic GDN kernel”表述；文件自述与测试内容一致，确属最小 Triton 编译/正确性验证，不构成研究贡献。
- 本次通过**不等于**任何 triadic kernel、数学恒等式、性能加速或模型质量门槛通过；按 `code_auditor_init.md` §3 与 `DECISIONS.md` 第 8 行，FLA 未安装前仍禁止编写 two-pass/fused kernel 与性能基准。
- 下一道硬门槛：安装 FLA → 产出 `naive_recurrent_triadic_gdn` 的 `T=1` golden → 才解锁 two-pass；two-pass 对齐后才解锁 fused。
- 下次复审触发：主会话提交 FLA oracle golden 或首个 triadic kernel  diff + 对照日志。

---

# 代码审计记录 #2 — Stage B FLA Reference / Golden

- 日期：2026-11-26
- 范围（仅此）：`triadic-gdn-inference/src/reference/fla_reference.py`、`results/stage_b_reference_smoke.log`、`results/stage_b_reference_smoke_r2.log`、`results/correctness/golden_manifest.json` 及 8 个 `golden_*.pt`；旁证 `results/manifests/environment_manifest.json`、vendored FLA `fla/ops/triadic_gdn/naive.py`。
- 方式：只读；未改源码/数据/第三方目录；本文件为唯一写入（追加章节）。
- 说明：审计中读到 vendored FLA 的 `AGENTS.md`/`CONTRIBUTING.md`，本审计不对 FLA 做任何修改，仅核对其官方 `naive.py` 语义，符合其“不丢弃未提交改动、不改精度/算法需 RFC”的约束。

## 1. 五项重点核对

| # | 重点 | 判定 | 证据 |
|---|---|---|---|
| 1 | 直接调用 FLA 官方 `naive_recurrent_triadic_gdn`，未改动数学 | **通过** | `fla_reference.py:49` 直接 `from fla.ops.triadic_gdn.naive import naive_recurrent_triadic_gdn`；`:50-53` 仅转发 7 个张量 + `scale=None, initial_state, output_final_state=True`；`:54-56` 只做 final state 非空校验。wrapper 内无任何递推/收缩/衰减公式。vendored 路径 `:18-20`，版本固定见 `environment_manifest.json` 的 `fla_source`/`fla_commit=7e68f3d…`；官方实现数学见 `naive.py:59-79`（scale=K^-0.5、q 预缩放、exp(g)、κ=q2⊗k、δ=β(v−κS)、S+=κδ、o=ρS）。`scale=None` 即官方默认，符合要求 |
| 2 | 修复后输入生成只是稳定化 oracle 输入，而非改算法 | **通过** | `fla_reference.py:31-42` 仅对 `make_inputs` 的输入幅值/门控做缩放：q/k/k2/q2×0.1、g=−abs(fp32)×0.05、β=sigmoid(fp32)×0.1，v 保持原幅值；`:43-44` initial state 按 0.01 缩放或置零。早期日志 `stage_b_reference_smoke.log` 在 beta~O(1) 时 `T16`/`T16_nz` 为 `finite=False`，修复日志 `stage_b_reference_smoke_r2.log` 8 行全 `finite=True`——变化只在输入生成器；`run_reference`（`:48-56`）与官方调用未变。**附带风险**：小幅度输入缩小了 scale/g/beta 错误的敏感度，需在后续 two-pass 对齐时补一组默认幅值 T=1/2 用例（非本阶段阻断项） |
| 3 | golden 是否含 output、final state、非零 initial state | **通过** | `fla_reference.py:80` `torch.save({"inputs": inputs, "o": o, "S": s})`，输入含 `initial_state`（`:44`），输出含逐 token `o` 与最终 `S`；`:83-85` manifest 记录 `o_shape`/`S_shape`/`o_sha256`/`S_sha256`/`finite`。`golden_manifest.json` 共 8 行：T=1/2/16/128 × `nonzero_state=false/true`，`o_shape=[1,T,8,128]`、`S_shape=[1,8,4,128,128]`、`finite=true`，`fp_fusion="0"` 与 `environment_manifest.json` 一致 |
| 4 | 是否存在把 golden 当 kernel 性能结论的风险 | **通过（附强制边界）** | 实际产物无性能字段：`golden_manifest.json` 仅形状/哈希/finite/时间/FP_FUSION；8 个 `.pt` 仅输入/o/S；日志仅 `[GOLDEN] … finite=True`。本项目源码中未检出 speedup/latency 结论；`DEV-EXECUTION-PLAN.md:108`、`reviews/data_analyst_init.md:24` 已规定性能对照只能是合理优化的 Two-pass Triton。**禁止**把 PyTorch reference 延迟、golden 生成时间或理论流量节省当作 kernel 加速证据 |
| 5 | 是否允许解锁 two-pass kernel 编写 | **有条件允许（PASS 范围内）** | 依据 `reviews/code_auditor_init.md` §3 与 `DECISIONS.md:8`：oracle 已就位、T=1（含非零 initial state）golden 已产出 → 解锁 two-pass 的**编写与正确性对照**；仍未解锁 fused、性能基准、模型/框架集成。解锁条件见下节 |

## 2. 附加审计观察（非阻断）

1. golden 可复现性尚未被独立验证：manifest 有 sha256（`:84`），但无“同种子重跑并比对哈希”的记录。two-pass 使用前应补一次重跑校验，否则哈希只是记录而非门槛证据。
2. 覆盖仍窄：只有 B=1、E=4。计划 `DEV-EXECUTION-PLAN.md:181` 要求 E=2/E=8；可在 two-pass 对齐稳定后补 golden，不作为本阶段阻断。
3. 缺少 `tests/test_reference.py` 与可复现命令行留档；日志仅 8 行 `[GOLDEN]`，建议主会话把调用命令写入 manifest/日志。
4. `PROJECT_STATUS.md`/`EXPERIMENT_LOG.md` 的阶段状态仍滞后（同审计 #1 提示），由主会话回填。
5. 对齐要点提示给下一阶段作者：FLA 在 `naive.py:63` 先对 q 乘 `K**-0.5`，two-pass/fused 的 `c^q` 与 `(q·k)(q2·k2)` 必须使用同一缩放后的 q，避免 scale 重复或遗漏；`g` 为 log decay（`naive.py:73` 的 `.exp()`），`β` 只广播到 V（`naive.py:74`），state 为 FP32（`naive.py:62,65`）。

## 3. 结论

**PASS（有条件）— 仅限 Stage B：FLA oracle 与 golden 生成。**

- 未发现自写参考、改动 FLA 数学、输入修复混入算法、golden 缺 state、或性能结论冒用；早期 non-finite 已被输入稳定化消除且有前后日志对照。
- **允许解锁**：编写 `triadic_decode_two_pass.py` 及其正确性测试，并只与 golden 对照（先 T=1 + 非零 state，再 T=2/16；output 与 final state 双对照）。
- **仍禁止**：single-read fused kernel、任何 latency/speedup/bandwidth 结论、chunkwise prefill 性能归属、模型与框架集成。
- 强制条件：①用同种子重跑校验 golden sha256 后再作为判定门槛；②two-pass 必须复现 FLA 的 q 缩放/exp(g)/β 广播/更新顺序/FP32 state；③补一组默认幅值 T=1/2 用例以降低“温顺输入”漏检风险。
- 下次复审触发：two-pass 代码 + T=1（含非零 state）逐 token output/final state 对照日志；未过 T=1 不做任何性能优化。

---

# 代码审计记录 #3 — Stage 4 Two-pass Triton baseline

- 日期：2026-11-26
- 范围：`triadic-gdn-inference/src/kernels/triadic_decode_two_pass.py`、`scripts/check_two_pass.py`、`tests/test_two_pass.py`；证据 `results/two_pass_alignment_diag_r2.log`、`results/two_pass_smoke.log`；旁证前序 golden 与 `stage_b_*` 日志。
- 方式：只读；未改任何源码/数据/报告以外的文件。

## 1. 六项重点核对

| # | 重点 | 判定 | 证据 |
|---|---|---|---|
| 1 | 忠实 FLA 数学 | **通过** | pass1（`:33-43`）：`sd=s*exp(g)`、κ=`k2*k`（`:38`）、`c_k=Σ_ek sd*κ`（`:39`）、`δ=β(v−c_k)`（`:42`）。pass2（`:61-83`）：二次 `sd=s*exp(g)`（`:63`）、`c_q=Σ sd*(q2*q)`（`:68`）、`qk=Σ_j q_j k_j`（`:70-73`）、`q2k2=Σ_e q2_e k2_e`（`:74-77`）、`o=c_q+qk*q2k2*δ`（`:80`）、`s_new=sd+κ*δ`（`:81`）。这正是审计 #2 记录的 FLA `naive.py:59-76` 语义与 §6.7 恒等式。q 预乘 `K**-0.5` 在 `:66`（c_q 用 q）与 `:71`（qk 用 q）各一次，默认 scale 计算在 `:97`，与 FLA `naive.py:59-63` 一致，无重复/遗漏缩放 |
| 2 | 两次完整 state 读、一次写，保持未融合 baseline | **通过** | 内核 1 `_pass1_delta` 只读 `S`（`:33`）并写 scratch `DELTA`（`:43`），不写 state；内核 2 `_pass2_update` 再读 `S`（`:61`），写回 `S`（`:82`）与 `OUT`（`:83`）。宿主两次 launch（`:101-105`、`:106-111`），grid 覆盖完整 `[B*H,V]`（`:100`）。即两次全量 state read + 一次 state write，符合 `DEV-EXECUTION-PLAN.md:202` 与审计检查表 T1/T2，未偷换为 single-read |
| 3 | 不 materialize joint key/query | **通过** | κ 在寄存器中按 `BLOCK_EK` 计算（`:38`）后立即用于 contraction（`:39,:81`）；ρ=`q2*q` 亦为寄存器临时量（`:68`）；全文件无 `[E,K]`/`[E*K,V]` joint 张量分配，唯一大块是输入 state tile 与 scratch `delta[B,H,V]`（`:99`） |
| 4 | mask / stride / CTA 映射 | **通过** | 网格 `(B*H, cdiv(V,BLOCK_V))`（`:100`），`bh=tl.program_id(0)`（`:25,:53`），V tile 由 `program_id(1)`（`:26,:54`）。state 地址 `bh*E*KD*VD + ek*VD + voff`（`:32,:60`），`e=ek//KD, kk=ek%KD`（`:28-29,:56-57`）正确展开 `[E,K,V]`；`m_ek=ek<E*KD`、`m_v=voff<VD`（`:30-31,:58-59`）覆盖 load/store；g/k/k2/q/q2 用 `m_ek` 或 `kidx<KD`、`eidx<E`（`:34-37,:62-67,:70-77`）掩码；store 与 load 同 mask（`:82-83`）。CTA 之间 V tile 不重叠，state 写地址唯一；同 CTA 内先算 `o/s_new`（`:80-81`）再 store（`:82-83`），无读后写污染 |
| 5 | dtype 与 K/V/E 固定 | **通过** | state 输入为 FP32 golden，`delta` 显式 FP32（`:99`），累加 `sd` 来自 FP32 state，q/k cast FP32（`:36,:64-66,:71-72`），g/beta FP32；`out=torch.empty_like(v)`（`:98`）保持 FP16，写回前 `.to(OUT.dtype.element_ty)`（`:83`），与 FLA `naive.py:79` 的 `o.to(dtype)` 一致。shape 校验 `(B,H,E,K,V)`（`:92-96`）；测试配置固定 K=128、V=128、E=4（golden `o_shape/S_shape`），`BLOCK_EK=next_power_of_2(E*K)=512`（`:104,:109`）无冗余掩码。代码本身参数化 K/V/E，但当前只在 E4 上取证 |
| 6 | 未声称加速、未进入 fused | **通过** | 文件头 `:3-4` 明确 “FAIR performance baseline, not the research contribution” 与 “state is read twice”；`src/` 全目录 grep `fused|speedup|latency|加速|benchmark|microbench` 无匹配；`src/kernels/` 仅有 smoke 与 two-pass 两个文件，无 fused 文件；`results/` 无 latency/benchmark 日志 |

## 2. 数值证据

- `two_pass_smoke.log`：`8 passed in 2.15s`，与 `test_two_pass.py:30-33` 的 8 个参数化用例（T=1/2/16/128 × zero/nonzero）一致。
- `two_pass_alignment_diag_r2.log`：8 行全 `finite True`；output MaxAE 最大 `2.3841858e-07`（T=128_nz），state MaxAE 最大 `1.8626451e-08`（T=16_nz），均低于 `test_two_pass.py:40-41` 的 `5e-7`/`3e-8` 容差；T=16→128 的 state MaxAE 未增长（1.86e-8→7.92e-9），与“无累积”一致。
- 补充：`stage_b_default_scale_sanity_r2.log` 已生成 4 个默认幅值 golden（`golden_T1/T2_*_def`），manifest 12 行；但 `check_two_pass.py:33-34` 与 `test_two_pass.py:31-32` 尚未把 `_def` 用例纳入对齐循环——建议下一轮补入，以真正消除“温顺输入”漏检风险（非阻断）。

## 3. 非阻断提示

1. `_pass1_delta` 的 `SCALE: tl.constexpr`（`:23`）未被使用，属死参数；清理前置审阅即可，不影响正确性。
2. 尚未冻结 two-pass 的 latency/state-traffic 基线；这不影响本轮正确性判定，但任何 fused 加速结论必须先有该基线（见下）。
3. `PROJECT_STATUS.md`/`EXPERIMENT_LOG.md` 阶段状态仍滞后（同审计 #1/#2 提示），由主会话回填。
4. E=8 时 `E*K=1024`、`BLOCK_EK=1024`，two-pass 可接受；后续 fused 需重点看寄存器压力（`code_auditor_init.md` R1/R2），不能沿用本 baseline 的 tile 结论。

## 4. 结论

**PASS — 仅限 Two-pass Triton baseline 的正确性与基线身份。**

- 六项重点全部通过：数学与 scale/q 预乘忠实 FLA；确实是两次全量 state 读 + 一次写；无 joint key/query 物化；mask/stride/CTA 映射安全；dtype 与 E4 配置合规；无加速宣称、未进入 fused。
- 本 PASS **不是性能结论**，也不证明 fused 更快；按 `DEV-EXECUTION-PLAN.md:108` 和审计 #2 边界，性能对照必须是 frozen 的 two-pass latency 基线，而非 PyTorch reference。
- 下一阶段：按 §7 顺序允许编写 single-read fused，但必须 ①先冻结 two-pass latency/state traffic；②三方对照（Reference / Two-pass / Fused）逐 token output 与 final state；③把 `_def` 默认幅值用例纳入对齐；④未过 T=1 + 非零 state 不做性能优化。
- 下次复审触发：fused 代码 + 三方对照日志 + profiler 证据；若出现 fused 写成两遍 state 读或声称对 reference 加速，直接判 BLOCK。

---

# 代码审计记录 #4 — Two-pass baseline operator microbenchmark（smoke）

- 日期：2026-11-26
- 范围：`triadic-gdn-inference/scripts/benchmark_operator.py`、`results/manifests/benchmark_manifest.json`；证据 `results/benchmark_two_pass_smoke.log`、旁证 `results/microbench/two_pass_smoke.json`。
- 方式：只读；未改源码/数据；本文件唯一写入（追加）。

## 1. 重点核对

| # | 重点 | 判定 | 证据 |
|---|---|---|---|
| 1 | manifest 冻结项完整 | **通过** | `benchmark_manifest.json`：`seed=20261126`（`:8`）；shape `B=1,H=8,K=128,V=128,E=4`（`:9-15`）；dtype 逐张量 q/k/v=fp16、q2/k2/g/beta/state=fp32、output=fp16（`:16-26`）；`block_v=8, num_warps=4, block_ek=512`（`:27-31`）；`warmup=50, repeat=300, timer=torch.cuda.Event`（`:32-36`）；`git_head=94302a8`（`:4`）、`fp_fusion="0"`（`:5`）、oracle commit（`:6`）、golden 路径（`:7`）、scope（`:43`）。脚本从 manifest 读取这些值（`:31-34,:44-45,:60-61`），未散落在代码里 |
| 2 | CUDA Event 计时 + 每次 `end.synchronize()` | **通过** | `:52-58`：每轮新建 start/end Event，`start.record()` → `step()` → `end.record()` → `end.synchronize()` → `start.elapsed_time(end)*1000` 转 us；warmup 后有 `torch.cuda.synchronize()`（`:49`）。p50/p90/p95 用排序后索引（`:59,:67-69`） |
| 3 | state traffic 计算 | **通过** | `state_bytes_per_token=2097152`（manifest `:39`）= `8×4×128×128×4B = 2,097,152 B = 2MiB`，与 §5.4 一致；`reads=2,writes=1`（`:40-41`）对应 two-pass 的两次完整读 + 一次写（审计 #3）。脚本 `:70-73` 得 read=4,194,304 B、write=2,097,152 B、总 6,291,456 B；日志 p50=347.648us → 6,291,456/(347.648e-6)/1e9=18.097 GB/s，与日志 `effective_bandwidth_gb_s=18.0972` 吻合，计算链自洽 |
| 4 | 只测 two-pass，未测 fused | **通过** | `:19` 仅 import `triadic_decode_two_pass`；`:43` 仅调用该函数；默认 `label="two_pass"`（`:29`）；文件列表无 fused kernel、无 fused benchmark 结果 |
| 5 | 未把 PyTorch reference 当性能基线 | **通过** | golden 只用于装载输入（`:34-35`），warmup/计时循环均只跑 Triton kernel（`:41-58`）；结果 JSON 无 reference 延迟字段；性能对照仍须是 frozen two-pass（审计 #3 边界） |
| 6 | 无模型 / 框架 | **通过** | `:4` 明确 “No model involved”；manifest `:43` “Windows only; no WSL2, vLLM, SGLang or mini-SGLang”；无 model/serving import；结果仅为算子级 us/token、traffic、带宽 |

## 2. 非阻断提示（不改变本次 smoke 的 PASS，但影响后续 frozen baseline 的使用）

1. **本日志不是冻结基线**：`benchmark_two_pass_smoke.log` 的 `repeat=10, warmup=5` 是 CLI 覆盖值（脚本 `:32-33`），而 manifest 冻结的是 `warmup=50, repeat=300`。p50=347.6us 且 p90=p95=497.7us，样本少、方差明显；**不得**把这个数直接当作 fused 对照基线或写入加速比。
2. state 跨 repeat 复用（`:36,:41-45` 未重置），每轮输入 state 略变。对数据无关的 kernel 延迟影响很小，但为公平对照，frozen 官方跑应在每轮重置为 golden `initial_state`（或在 manifest 明确同协议）。
3. 尚无 ncu/Triton profiler 证据（registers/spilling/occupancy）；算子基线只需 latency/traffic，但 fused 声称加速时必须补 profiler（`code_auditor_init.md` R2）。
4. E2/E8 golden 已存在（`results/stage_b_e2_e8_golden.log`），但本 manifest 固定 E4 为基线，符合 §1.1 主线，不扩范围。
5. `PROJECT_STATUS.md`/`EXPERIMENT_LOG.md` 阶段状态仍滞后（同审计 #1–#3），由主会话回填。

## 3. 结论

**PASS — 仅限 two-pass baseline 的 smoke 计时方法学与 manifest 冻结。**

- 六项重点全部通过：冻结字段齐全、CUDA Event + 每次 `end.synchronize()`、state traffic 2MiB×2读+1写计算正确、只测 two-pass、未用 PyTorch reference 作性能基线、无模型/框架。
- 本 PASS 不构成任何 fused 加速结论；`p50≈347.6us` 仅为 smoke 观测值，不是 frozen baseline。
- 强制后续条件：①按 manifest 的 `warmup=50/repeat=300` 跑出正式 two-pass frozen baseline（含时间戳、HEAD、命令、结果 JSON）；②fused benchmark 必须使用同一 manifest、同一协议、同一 state 重置策略；③加速比只能是 fused vs 该 two-pass 基线，且需 profiler 解释。
- 下次复审触发：fused benchmark 结果 + 与 frozen two-pass 的同条件对照 + profiler 证据；若出现拿 reference 延迟或本 smoke 数做加速结论，判 BLOCK。

---

# 代码审计记录 #5 — E3 Two-pass E4 全量 latency 冻结后审计

- 日期：2026-11-26
- 范围：`triadic_decode_two_pass.py`、`benchmark_operator.py`、`profile_two_pass.py`、`benchmark_manifest.json`、`EXPERIMENT_LOG.md` 的 E3 段、`results/microbench/two_pass.json`、`results/microbench/two_pass_profile.json`、`results/benchmark_two_pass_full.log`。
- 方式：只读；未改源码/数据；本文件唯一写入（追加）。

## 1. 逐项核对

| 核对项 | 判定 | 证据 |
|---|---|---|
| 严格按 manifest 执行 | **通过（配置一致）** | `benchmark_two_pass_full.log`（与 `two_pass.json` 内容逐字段一致）：`repeat=300`（`:5`）、`warmup=50`（`:6`）、`label=two_pass`（`:2`）、`state_read_bytes=4194304`/`write=2097152`/`launch_count=2`（`:10-12`）。manifest 冻结 `warmup=50,repeat=300`（审计 #4 `:32-36`）、E4/B1/H8/K=V128（`:9-15`）、`fp_fusion="0"`（`:5`）、`git_head=94302a8`（`:4`）、golden=`golden_T1_E4.pt`（`:7`）；脚本 `:31-34` 从 manifest 读取，无 CLI 覆盖痕迹（日志 repeat 非 10）。当前实核 `git rev-parse HEAD=94302a85e…` 与 manifest 一致；`environment_manifest.json` 亦记 `triton_default_fp_fusion="0"`。运行期未回显实际 HEAD/env 与 `git_dirty`，只能由 manifest + 事后核对确认（见 §2） |
| 运行期改码 | **未发现** | 重读 `triadic_decode_two_pass.py`（112 行）与 `benchmark_operator.py`（84 行），与审计 #3/#4 所审内容逐行一致；时间戳：kernel `02:42:22`、benchmark 脚本 `02:45:16`、manifest `02:45:04`、profiler 脚本 `02:48:40`、profile 产物 `02:48:49`、结果/日志 `02:49:09`（均为本地时间），全部先于运行完成；HEAD 未变。无运行期改码证据 |
| 结果可复现 | **协议可复现；数值稳定性未单独验证** | 固定 seed=20261126、golden 文件、manifest、脚本、HEAD，协议可重跑；但仅有一次 full run，无第二次 full run/置信区间。`p50=97.28us`、`p90=179.01us`、`p95=280.77us`（`two_pass.json:7-9`），p95/p50≈2.9×，波动明显；`effective_bandwidth=64.67GB/s` 由 p50 与 6MiB 流量算出（审计 #4 公式），自洽。建议 DA 阶段补重复运行或明确标注方差，不得把单次 p50 当稳定值 |
| Profiling 真实性 | **通过（真实 Triton 编译元数据，非 ncu）** | `profile_two_pass.py:13` 直接 import `_pass1_delta/_pass2_update`，`:35-38` 用与 manifest 相同的 constexpr 与 grid 启动并拿到 kernel handle，`:40-47` 读取 `n_regs/n_spills/metadata.shared/metadata.num_warps`；产物 `two_pass_profile.json`：pass1 62 regs/0 spills/2048B shared/4 warps，pass2 94 regs/0 spills/2048B shared/4 warps，并如实写明 “SM86 occupancy not directly exposed”（`:10`）。这是真实 JIT 编译资源统计，不是推测；但不含 ncu 带宽/停顿/占用率，后续 fused 加速仍需补充 profiler |
| 是否存在把 smoke 值当基线 | **未发现** | `347.648us` 仅出现在 `benchmark_two_pass_smoke.log:7` 与 `two_pass_smoke.json:7`；`EXPERIMENT_LOG.md:35` 明确把其标为“前置 Smoke”；正式基线为 `two_pass.json` 的 `97.28us`（repeat=300）。全仓未见用 smoke 值做加速比 |
| 仍只有 two-pass、无 fused | **通过** | `src/kernels/` 仅 smoke 与 two-pass；`benchmark_operator.py:19,43` 只 import/调用 two-pass；grep `fused` 在本项目产物中仅命中 `golden_manifest.json` 的 `unlock_condition`（E4 fused ≥1.2× 且 EA/PS 批准）与 vendored FLA；`EXPERIMENT_LOG.md:37` 明确 “E2/E8 与 fused BLOCK” |

## 2. 事后补录的证据缺口（不改变 PASS，但需主会话回填）

- `EXPERIMENT_LOG.md:36` 的 EA 条件要求“记录 git_dirty 与产物 hash”，`two_pass.json`/full log 中未含这两项。审计补录：HEAD=`94302a85e2615886ea13f5e4c57e9f480fdd65a9`（工作树 dirty：全部为本会话新增未跟踪文件）；SHA256 前 16 位——`triadic_decode_two_pass.py ED255D40C10506F4`、`benchmark_operator.py 29DD1F2B4E7E7998`、`profile_two_pass.py 47EDF50B6F5F400D`、`benchmark_manifest.json E9448C4C1FAAC33F`、`two_pass.json AE3D87090E010783`、`two_pass_profile.json 78AD078620197811`、`benchmark_two_pass_full.log A4F74AE3C4B7758B`。后续 full run 必须在日志内自记录。
- 运行期 `TRITON_DEFAULT_FP_FUSION` 与 HEAD 未在 full log 回显；建议脚本在 result JSON 中写入 `git_head/git_dirty/fp_fusion/command`，使单条产物即可复现。
- `EXPERIMENT_LOG.md:41` 将 RM 记为 N/A（数秒、单配置），DA 仍 PENDING（`:42-43`）；本审计只判代码与产物一致性，不替代 DA 结论。

## 3. 结论

**PASS（有条件）— 仅限 E3 的 manifest 执行一致性、无运行期改码、产物与 profiling 真实性。**

- 六项核对全部通过：按 50/300、E4、fp_fusion=0、HEAD=94302a8 执行；无运行期改码；协议可复现；profiling 为真实 Triton 编译元数据；smoke 值未被用作基线；仍只有 two-pass、fused 保持 BLOCK。
- 条件：①后续 fused 对照前按同一 manifest 再跑一次 full run 或由 DA 给出方差/置信区间（p95/p50≈2.9×）；②把 `git_dirty`/产物 hash/env 回显写入运行产物与 `EXPERIMENT_LOG.md` E3 记录；③fused 加速结论仍需 ncu 级 profiler，不能只用 regs/spills。
- 本 PASS 不授权 fused 实现进入性能结论，也不构成 DA 签字；正式基线为 `two_pass.json` 的 p50≈97.28us（repeat=300），非 smoke 的 347.65us。
- 下次复审触发：fused 代码 + 三方正确性对照 + 同 manifest 同协议的 fused benchmark + profiler；若出现运行期改码、拿 smoke/reference 当基线或 fused 未过 T=1 即调优，判 BLOCK。

---

# 代码审计记录 #6 — Stage 5 Single-read Fused kernel

- 日期：2026-11-26
- 范围：`triadic-gdn-inference/src/kernels/triadic_decode_fused.py`、`scripts/check_fused.py`、`tests/test_fused.py`；证据 `results/fused_alignment_diag.log`、`results/fused_smoke.log`；旁证 `triadic_decode_two_pass.py`、`golden_*`、审计 #3–#5。
- 方式：只读；未改源码/数据；本文件唯一写入（追加）。HEAD 实核仍为 `94302a8`。

## 1. 六项重点核对

| # | 重点 | 判定 | 证据 |
|---|---|---|---|
| 1 | 精确恒等公式 | **通过** | 文档 `:6-11` 与代码一致：`sbar=s*exp(g)`（`:42`）、`kappa=k2*k`（`:48`）、`rho=q2*q`（`:49`）、`c_k=Σ_ek sbar*kappa`（`:50`）、`c_q=Σ_ek sbar*rho`（`:51`）、`delta=β(v−c_k)`（`:64`）、`o=c_q+qk*q2k2*delta`（`:65`）、`s_new=sbar+kappa*delta`（`:66`）；`qk=Σ_j q_j k_j`（`:53-56`）、`q2k2=Σ_e q2_e k2_e`（`:57-60`），即 §6.7 的因子分解。q 预乘 `K**-0.5` 在 `:46` 与 `:54` 各一次，默认 scale `:84`，同 FLA `naive.py:59-63`，未重复缩放；state 更新用 decayed `sbar` 而非原 `S`，读取用更新前 decayed state，符合恒等式 |
| 2 | 一次 state 读/一次写/一次 launch、无 delta scratch | **通过** | 内核中唯一 `tl.load(S + addr)`（`:40`，注释 “The ONLY state read”）、唯一 `tl.store(S + addr)`（`:69`，“The ONLY state write”），二者同在一个 kernel；宿主仅一次 `_fused_recurrent_decode[grid]` launch（`:87`）。`:85` 只分配 `out`，无 `torch.empty` 的 delta/scratch；`delta` 为寄存器值（`:64`）。`test_fused.py:57-63` 以源码计数静态守卫（1 load/1 store/1 launch） |
| 3 | 不物化 joint key/query | **通过** | κ/ρ 仅在 `BLOCK_EK` 寄存器中计算（`:48-49`）并立即用于两次 contraction（`:50-51`）与 state 更新（`:66`）；无 `[E,K]`/`[E*K,V]` 全局张量分配，无 joint 常量内存 |
| 4 | mask / stride / CTA / E×K reduction | **通过** | `grid=(B*H,cdiv(V,BLOCK_V))`（`:86`），`bh=program_id(0)`、`voff=program_id(1)*BLOCK_V+arange`（`:30-31`）；state 地址 `bh*E*KD*VD+ek*VD+voff`（`:37`），`e=ek//KD,kk=ek%KD`（`:33-34`）正确展开 `[E,K,V]`；`m_ek=ek<E*KD`、`m_v=voff<VD`（`:35-36`），load/store 同 mask（`:40,:69-70`）；g/k/k2/q/q2/v/beta 加载均按 `m_ek`/`m_v`/`kidx<KD`/`eidx<E` 掩码（`:41-47,:53-62`）。CTA 间 V tile 不重叠、状态写唯一；同 CTA 先算 `o/s_new`（`:65-66`）再 store（`:69`），无读后写污染。`BLOCK_EK=next_power_of_2(E*K)=512`（`:90`）对 E4 无冗余掩码 |
| 5 | 是否误称架构创新 | **通过** | `:3` 仅称 “Research contribution candidate: one state read, one state write, one launch”，限定为算子/算法候选；`:13` 明确 “exact algebraic rearrangement of FLA's recurrence”。`src/kernels/` grep `novel|invent|首次|发明|架构创新` 无命中；two-pass/smoke 也自述非贡献。无新架构、首次提出高阶线性注意力等表述 |
| 6 | bitwise identity 是否不实 | **通过（附措辞限定）** | `:13-14` 明确对 FLA “reduction order may differ, so bitwise equality is NOT claimed”——未对 oracle 宣称逐位相同。日志 12 行 `fused_vs_2p (0.0, 0.0)`：fused 与 two-pass 在 `block_v=8,num_warps=4` 下输出与 state 逐位相同；这与两者使用**完全相同的 `tl.sum(...,axis=0)` 表达式与 FP32 累加**的结构一致（two-pass `:39/:68` vs fused `:50/:51`），故该断言不是伪造。但 `test_fused.py:51-53` 注释 “identical results prove … did not change the numerics” 应避免被解读为跨 `num_warps`/`block_v` 或跨 FLA 的普遍保证，建议改为“同配置下实测一致；对 FLA 仍有归约顺序差异”（非阻断） |

## 2. 数值证据与风险说明

- `fused_smoke.log`：`13 passed in 3.96s`，对应 `test_fused.py` 的 12 个三方参数化 + 1 个结构守卫。
- `fused_alignment_diag.log`：12 个 E4 golden 全 `finite True`，逐项 `fused_o` 与 `two_pass_o` 完全相同；稳定域对 FLA 的 MaxAE：output ≤2.38e-7、state ≤1.86e-8（同审计 #3）；default-scale 域对 FLA 的 MaxAE：output ≤9.77e-4、state ≤4.27e-4，落在 `test_fused.py:41` 的 `2e-3/1e-3` 容差内。**重要**：default-scale 的较大偏差由两条 Triton 路径共同产生（fused 与 two-pass 逐位相同），不是融合引入的新误差；该容差仅适用于此输入域，不能外推为“全输入域与 FLA 高精度一致”。

## 3. 非阻断提示

1. 本审计只判正确性；**尚无 fused benchmark 结果**（`results/microbench/` 只有 two-pass 三项），不得声称 ≥1.2× 或 TPOT 收益。
2. 官方 frozen 基线仍是 `two_pass.json` 的 p50≈97.28us（审计 #5）；fused 计时必须同 manifest、同 block_v/num_warps/state 协议，并补 profiler。
3. E=2/E=8 golden 已存在但 fused 仅在 E4 取证；E=8 的 `E*K=1024` 寄存器压力需在 fused 上单独测，不能沿用 two-pass 的 62/94 regs 结论。
4. `test_fused.py:57-63` 的字符串计数守卫对源码格式敏感，未来改格式会误报，建议保留但理解其性质。
5. `PROJECT_STATUS.md`/`EXPERIMENT_LOG.md` 阶段状态仍滞后（同审计 #1–#5）。

## 4. 结论

**PASS（有条件）— 仅限 fused kernel 的数学/结构正确性。**

- 六项重点全部通过：精确恒等、一次读一次写一次 launch、无 scratch、无 joint 物化、mask/stride/CTA 安全、未误称架构创新、未对 FLA 虚报 bitwise；`13 passed` 且 12 组三方对照全 finite、误差在分离容差内。
- 条件：①性能声明前先跑同 manifest 的 fused benchmark 并用 frozen two-pass（97.28us）对照 + profiler；②将“fused==two-pass”表述限定在同配置实测，勿泛化；③E2/E8 与 register/spilling 单独取证后方可泛化结论。
- 本 PASS 不构成加速结论、不构成模型质量结论，也不进入框架集成；按 §7 门槛，E4 fused 未稳定优于 two-pass 前停止投入 framework。
- 下次复审触发：fused benchmark + 同条件 p50/p90/p95/state traffic + profiler；若出现 fused 写成两次 state 读、对 FLA 宣称 bitwise 一致、或拿 smoke/reference 当基线，判 BLOCK。

---

# 代码审计记录 #7 — benchmark_operator.py 增加 `--kernel` 与样本落盘

- 日期：2026-11-26
- 范围：`triadic-gdn-inference/scripts/benchmark_operator.py`（现 93 行）；证据 `results/benchmark_fused_smoke.log` 与 `results/microbench/fused_smoke.json`；旁证 `benchmark_manifest.json`、`two_pass.json`、`triadic_decode_fused.py`。
- 方式：只读；未改源码/数据；本文件唯一写入（追加）。HEAD 实核仍 `94302a8`；manifest SHA256 前 16 位仍 `E9448C4C1FAAC33F`（与审计 #5 一致，未改）。

## 1. 五项重点核对

| 核对项 | 判定 | 证据 |
|---|---|---|
| 未改变 two-pass 路径行为 | **通过** | 新增 `:20` 仅 import fused；`:31` 新增 `--kernel`，默认 `two_pass`；`:43` `kernel_fn = fused if args.kernel=="fused" else two_pass`。two-pass 时仍走 `triadic_decode_two_pass`、同 block_v/num_warps（`:47-49`）、同 CUDA Event 计时循环（`:51-62`）、reads 取 manifest 的 2（`:65`）、launches=2（`:67`）。`:69-84` 只新增 `kernel`/`samples_us` 两个输出字段，不改指标计算 |
| state traffic / launch 计算 | **通过** | fused：`reads=1`（`:65`）、`writes=1`（`:66`）、`launches=1`（`:67`），与审计 #6 的“唯一 state load/store + 一次 launch”一致；`st=2097152`（manifest `:39`），读=2,097,152B、写=2,097,152B、总 4,194,304B，日志字段吻合；带宽 `4,194,304/(61.904e-6)/1e9=67.755 GB/s`，与日志 `67.75498` 一致。two-pass：`reads=2,writes=1,launches=2` → 读 4MiB/写 2MiB，仍与审计 #4/#5 一致 |
| 样本落盘可用于 DA 方差分析 | **通过（注意排序）** | `:82` 落盘 `samples_us`，日志含完整 10 个值（59.33→158.72us），可算方差/分位/离群；`p50=61.904` 与样本中位数一致，`p90/p95=81.92` 取排序索引（`:76-77`）。**注意**：`:63` 先 `times.sort()` 再落盘，故 `samples_us` 是升序而非采集时序，DA 可分析离散度但不能看时间漂移；建议同时保留原始顺序或注明“已排序” |
| 无隐藏计时偏差 / 未把 smoke 当结论 | **通过** | 计时循环与审计 #4/#5 完全相同：`warmup` 后 `torch.cuda.synchronize()`（`:53`），每轮 `start.record→step→end.record→end.synchronize`（`:56-61`）；`kernel_fn` 在循环外选择（`:43`），不引入计时区额外开销；JIT 编译在 warmup 内。日志 `label=fused_smoke, repeat=10, warmup=5`，明确是 smoke；`results/microbench/` 尚无 full fused 结果，未见用 61.9us 与 97.28us 计算加速比。样本含一个 158.72us 离群值（中位数的 2.6×），进一步说明必须用 50/300 全量，不能据此下结论 |
| 仍仅 E4 / Windows | **通过** | manifest 未改（hash 一致），shape B1/H8/K=V128/E4、`fp_fusion=0`、scope “Windows only; no WSL2, vLLM, SGLang or mini-SGLang”；`--kernel` 仅二选一，无模型/框架 import；golden 仍取自 manifest 的 `golden_T1_E4.pt` |

## 2. 必改项（阻止下一阶段 full fused run）

1. **默认 `--label="two_pass"` 与 `--kernel fused` 组合会覆盖冻结基线**（`:30,:31,:85-86`）：若执行 `python benchmark_operator.py --kernel fused` 而未显式传 `--label`，输出路径为 `results/microbench/two_pass.json`，将用 fused 结果覆盖审计 #5 冻结的 two-pass 基线（97.28us），直接破坏对照有效性。必改：令 `label = args.label or args.kernel`，或在 `kernel=="fused" and label=="two_pass"` 时报错/拒绝写入；改后重跑一次 fused smoke 并核对产物 label。本次日志显式用了 `--label fused_smoke`，故现有产物未被污染，但隐患必须在 full run 前消除。

## 3. 其他非阻断提示

- `writes = 1` 与 `launches = 2` 为硬编码（`:66-67`），未读 manifest；当前值与代码/审计一致，但后续若改 baseline 结构会静默失配，建议加来源注释或断言。
- two-pass 的 frozen `two_pass.json` 由旧版脚本生成（无 `samples_us`）；测量逻辑未变，但仍建议用新版脚本按 50/300 重跑一次 two-pass，使两侧都有样本供 DA 做同协议方差分析。
- `--repeat/--warmup` 仍可 CLI 覆盖（`:34-35`），full run 须不传这两个参数以严格用 manifest 的 50/300。

## 4. 结论

**需修改（仅第 2 节一项必改；五项核对全部通过）。**

- 本轮改动本身正确：two-pass 路径未变、traffic/launch 与 fused 内核结构吻合、`samples_us` 可支撑 DA 方差分析、计时无隐藏偏差、未把 smoke 当结论、仍限 E4/Windows。
- 必改：`--label` 默认值会导致 `--kernel fused` 覆盖 `two_pass.json` 冻结基线；修复并重跑 smoke 后方可进入 full fused benchmark。
- 本次 `p50=61.9us` 仅为 `repeat=10` 的 smoke 观测，**不得**与 full two-pass 的 97.28us 计算加速比，也不得作为 go/no-go 依据；正式对照须两侧同 manifest（50/300）、同协议、带 samples 与 profiler。
- 下次复审触发：修正后的脚本 + 重跑 fused smoke 日志 + full two-pass/fused 同条件产物；任何覆盖冻结基线或拿 smoke 做加速结论的行为判 BLOCK。

---

# 代码审计记录 #8 — 审计 #7 必改项复审

- 日期：2026-11-26
- 范围：`scripts/benchmark_operator.py`（现 102 行）、`results/microbench/two_pass_smoke_r2.json`、`results/microbench/fused_smoke_r2.json`；旁证 `two_pass.json`、`benchmark_manifest.json`。
- 方式：只读；未改源码/数据；本文件唯一写入（追加）。

## 1. 必改项确认：已修

| 项 | 判定 | 证据 |
|---|---|---|
| `--label` 默认派生，避免 fused 覆盖 `two_pass.json` | **已修** | `:32-33` 改为 `default=None` 并注明用途；`:36-37` `if args.label is None: args.label = args.kernel`；输出路径 `:94-95` 用派生后的 label。`--kernel fused` 且未传 `--label` 时写 `fused.json`，不再写 `two_pass.json`。冻结基线 `two_pass.json` 的 SHA256 前 16 位仍为 `AE3D87090E010783`（与审计 #5 一致），未被覆盖；manifest hash 仍 `E9448C4C1FAAC33F`，HEAD 仍 `94302a8` |
| `samples_us` 排序说明 | **已修** | `:91` 新增 `"samples_sorted_ascending": True`；两份 r2 产物均含该字段（`two_pass_smoke_r2.json:30`、`fused_smoke_r2.json:30`），DA 可正确解读为升序样本而非采集时序 |
| 运行时 fingerprint | **已修** | `:79-81` 新增 `git_head`/`git_dirty`/`runtime_fp_fusion`（`subprocess.check_output` 与 `os.environ`，均在计时循环之外，无计时偏差）；r2 产物均记 `git_head=94302a8…`、`git_dirty=true`（本会话全部为新增未跟踪文件，如实记录）、`runtime_fp_fusion="0"`，与 manifest 的 `fp_fusion="0"` 一致 |

## 2. 新风险检查

- 未发现：`--out` 仍可显式指定路径（`:31,:94`），但那是显式意图，不再是默认覆盖陷阱；计时循环（`:56-67`）、traffic/launch 计算（`:69-73`）、指标（`:83-89`）与审计 #7 核验版本一致，无新偏差。
- 轻微提示（非阻断）：两次 r2 都显式给了 label（`two_pass_smoke_r2`/`fused_smoke_r2`），故“默认派生”路径由代码审查确认，未由产物直接演示；如需产物级证据，可跑一次无 `--label` 的 `--kernel fused` 并确认输出为 `fused.json`。`git_dirty=true` 是因为全部成果未提交，非运行期改码（审计 #5 已核 mtime/内容一致）。
- 数值边界：r2 均为 `repeat=10/warmup=5` smoke；p50 分别 96.43us（two-pass）与 65.39us（fused），样本各含 182.46us/178.18us 离群值。**不得**据此计算加速比或 go/no-go；正式对照仍须两侧无 CLI 覆盖、按 manifest 的 50/300 跑全量并补 profiler。

## 3. 结论

**PASS — 审计 #7 的唯一必改项已修复，无新风险。**

- 冻结基线 `two_pass.json` 与 manifest 均未被改动；两份 r2 产物带回样本、排序标记与运行时 fingerprint，协议一致（同 HEAD、同 fp_fusion、同 manifest）。
- 下一步：按 manifest 50/300 跑 full two-pass 与 full fused（label 用默认派生或显式区分），以 full two-pass 为唯一性能基线做同条件对照，并补 profiler；smoke 值仅作运行健全性检查。

---

# 代码审计记录 #9 — E4 fused 全量实验后审计

- 日期：2026-11-26
- 范围：`triadic_decode_fused.py`、`benchmark_operator.py`、`profile_fused.py`、`fused.json`、`fused_profile.json`、`benchmark_fused_full.log`、`EXPERIMENT_LOG.md` 的 E4/E5 段；旁证 manifest、`two_pass_rerun.json`、`two_pass_frozen_E3.json`。
- 方式：只读；未改源码/数据；本文件唯一写入（追加）。HEAD 实核 `94302a8`。

## 1. 逐项核对

| 核对项 | 判定 | 证据 |
|---|---|---|
| 严格按 manifest（50/300、E4、fp_fusion=0、HEAD） | **通过** | `fused.json`：`repeat=300`（`:9`）、`warmup=50`（`:10`）、`kernel=fused/label=fused`（`:2-3`）、`runtime_fp_fusion="0"`（`:8`）、`git_head=94302a8…`（`:6`）、`git_dirty=true`（`:7`，如实记录未提交状态）；golden 取自 manifest 的 `golden_T1_E4.pt`，E4/B1/H8/K=V128 未变（manifest SHA 前 16 位仍 `E9448C4C1FAAC33F`）。`EXPERIMENT_LOG.md:54-56` 命令不传 `--repeat/--warmup`，与审计 #8 的 harness 修复一致；full log 与 fused.json 内容一致 |
| 运行期改码 | **未发现** | mtime（本地）：`triadic_decode_fused.py 02:52:31`、`benchmark_operator.py 02:56:37`，均早于 `fused.json 03:00:55` 与 `benchmark_fused_full.log 03:00:55`；`profile_fused.py 03:01:30` 与 `fused_profile.json 03:01:40` 属跑后独立 profiling 步骤，不构成运行期改码；HEAD 未变、manifest 未变；`two_pass_frozen_E3.json` SHA 前 16 位仍 `AE3D87090E010783`（归档未覆盖） |
| profiling 真实 | **通过** | `profile_fused.py:13` import `_fused_recurrent_decode`，`:29-36` 用同一 manifest 的 constexpr/grid 启动并取 kernel handle，`:38-41` 读 `n_regs/n_spills/metadata.shared/metadata.num_warps`；`fused_profile.json`：96 regs、0 spills、2048B shared、4 warps，occupancy_note 如实说明 SM86 未直接暴露。真实 Triton 编译元数据，非推测；未声称 ncu 级带宽/占用率 |
| 是否把算子 1.729× 写成系统加速 | **通过（明确区分）** | `EXPERIMENT_LOG.md:61`：`p50=58.912us`、门槛 `≤84.907us`（E5 基线 101.888/1.2）、`1.729×` 明确标为**算子门槛通过**，并写明“系统门槛（真实模型 TPOT）尚未验证，**不得宣称系统加速**”；`:60` DA=PENDING；未见把 1.729× 写成端到端加速的产物 |
| 是否仍未做真实模型 TPOT | **通过** | 项目目录无 models/ 或 serving/ 源码，无 checkpoint/模型加载与推理脚本；`EXPERIMENT_LOG.md` E4/E5 仅算子 benchmark，E4 为 fused operator latency，E5 为 two-pass 同 harness 重跑；无 TTFT/TPOT/tokens/s 端到端结果，`:61` 明确系统门槛未验证 |
| E2/E8 与框架是否仍冻结 | **通过** | `EXPERIMENT_LOG.md:26`：16 个 E2/E8 golden 标 `PRE_GENERATED_FROZEN_UNUSED`，“E4 fused ≥1.2× 且 EA/PS 批准前禁止使用”；`:37` E3 阶段 E2/E8 与 fused BLOCK；当前虽算子 1.729× 已过，但 EA/PS 批准与 DA 结论未完成（`:60`），故 E2/E8 仍冻结。`golden_manifest.json` 中 16 条 `unlock_condition` 仍在；项目树无任何 nano-vLLM / vLLM / SGLang / 模型接入文件，scope 仍 Windows only |

## 2. 结论

**PASS — 仅限 E4 全量算子实验的执行合规性与产物真实性。**

- 六项全部通过：按 manifest 50/300/E4/fp_fusion=0/HEAD=94302a8 执行；无运行期改码；profiling 为真实 Triton 元数据；1.729× 被明确限定为算子加速且明令禁止宣称系统加速；真实模型 TPOT 未做；E2/E8 与框架仍冻结。
- 本 PASS **不是** go/no-go 最终判定，也不是 DA 签字：E4 DA 仍 PENDING（`EXPERIMENT_LOG.md:60`），系统门槛未验证；不得据此推进模型/框架集成或宣称论文级加速。
- 后续硬门槛：DA 分析 p90/p95 与双峰分布（参照 E5 的 DA 做法）→ 真实模型 TPOT 验证 → 才是 E2/E8 解禁与框架讨论的前提。
- 下次复审触发：模型 TPOT 对照产物、E2/E8 解禁审批、或任何把 1.729× 外推为系统/端到端加速的表述（后者直接 BLOCK）。

---

# 代码审计记录 #10 — 消融参数扫描（block_v / num_warps）

- 日期：2026-11-26
- 范围：`scripts/benchmark_operator.py`（现 109 行）、`tests/test_ablation_params.py`；证据 `results/ablation_params_smoke.log`（10 passed）；旁证 manifest 与全部冻结产物。
- 方式：只读；未改源码/数据；本文件唯一写入（追加）。HEAD 实核仍 `94302a8`。

## 1. 五项核对

| 核对项 | 判定 | 证据 |
|---|---|---|
| 默认路径（无参数）仍等于 manifest 的 8/4 | **通过** | `:35-38` 新增 `--block-v/--num-warps` 默认 `None`；`:53-54` `args.block_v or m["kernel"]["block_v"]`、`args.num_warps or m["kernel"]["num_warps"]`；`step()` 用派生值（`:56-59`）。无参数时即 manifest 的 `block_v=8,num_warps=4`，与审计 #4/#8/#9 的冻结配置一致。计时循环、traffic/launch（`:65-78`）与指纹（`:86-88`）未变 |
| 是否影响已冻结 two_pass/fused 结果 | **本次未影响；存在覆盖隐患（见 §2）** | 实核 SHA256 前 16 位未变：`fused.json 8D2052C06B8CA140`、`two_pass_rerun.json E732E291C6D5A86E`、`two_pass.json AE3D87090E010783`、`benchmark_manifest.json E9448C4C1FAAC33F`；两个 kernel 文件 hash 也与审计 #9 一致（`27C5DC38…`/`ED255D40…`），manifest mtime 未变。结果新增 `block_v`/`num_warps` 字段（`:82-83`），仅记录配置 |
| 正确性测试是否覆盖所有消融组合 | **部分通过（缺 1 组）** | `test_ablation_params.py:16` 参数化 `(4,4),(8,4),(8,8),(16,4),(16,8)` 共 5 组 × `:17` 的 `T1_E4_nz/T2_E4_nz` = 10 用例，`ablation_params_smoke.log` 为 `10 passed`。但计划 §5.8 的消融网格是 `BLOCK_V∈{4,8,16} × num_warps∈{4,8}` = 6 组，**缺 `(block_v=4, num_warps=8)`**；该组合经 CLI 合法可达却无正确性门禁 |
| 是否只是参数扫描而非新算法 | **通过** | 新增仅 harness 参数透传（`:53-59`）与结果字段（`:82-83`）；测试只调用原有 `triadic_decode_fused`（`test:24-27`），传不同 `block_v/num_warps`；两个 kernel 源码 hash 未变。无新公式、新路径、新贡献声明 |
| 是否仍 Windows / E4 | **通过** | manifest 未改（scope “Windows only”、shape E4、B1/H8/K=V128、`fp_fusion=0`）；测试只用 `golden_T1/T2_E4_nz`，未触碰冻结的 E2/E8 golden；无模型/框架源码 |

## 2. 必改项（阻止正式消融全量运行）

1. **默认 label 会在消融时覆盖冻结结果**：审计 #8 把默认 label 派生为 kernel 名，但 `--kernel fused --block-v 16 --num-warps 8` 未传 `--label` 时仍写入 `results/microbench/fused.json`，覆盖审计 #9 冻结的 full fused 基线（同样 `--kernel two_pass` 会覆盖 `two_pass.json`）。必改：当 `block_v`/`num_warps` 与 manifest 不同时，要求显式 `--label` 或把参数并入默认 label（如 `fused_bv16_w8`）；本次 smoke 未传消融参数到 benchmark，冻结产物 hash 未变，但隐患须在全量消融前消除。
2. **补齐 `(block_v=4, num_warps=8)` 正确性用例**，或在消融计划中明确排除该组合并禁止 CLI 使用；否则该配置可能未经数值门禁就直接产出延迟结论。

## 3. 非阻断提示

- 消融结果必须与 baseline 同 manifest/同 golden/同 `TRITON_DEFAULT_FP_FUSION=0`，并保留 `block_v/num_warps`、`samples_us`、fingerprint；不得用 smoke 的 10 样本做参数优劣结论。
- `--repeat/--warmup` 仍可 CLI 覆盖（`:43-44`）；正式消融要么不传（50/300），要么在结果中显式记录并在 DA 中说明与 baseline 不等价。
- 消融只改变 tile/warp，不动数学；`register spilling` 需从各配置的 profiler 补证（现仅有 `block_v=8,num_warps=4` 的 `fused_profile.json`）。

## 4. 结论

**需修改（仅 §2 两项；五项核对其余通过）。**

- 默认路径仍为 8/4，kernel 与冻结产物未被改动，消融确为参数扫描且仍限 Windows/E4，`10 passed` 覆盖 5 组配置；无新算法、无系统加速宣称。
- 必改：①消融参数非默认时防止默认 label 覆盖 `fused.json`/`two_pass.json`；②补 `(4,8)` 正确性用例或明确排除。
- 修复并重跑消融 smoke 后方可进入全量消融；未过数值门禁的配置不得报告延迟；E2/E8 与框架仍冻结，系统 TPOT 仍未验证。
- 下次复审触发：修正后的 harness + 6 组全覆盖 smoke + 各配置独立 label 的消融产物；若发现冻结基线被覆盖或消融结果冒充新算法/系统收益，判 BLOCK。

---

# 代码审计记录 #11 — CA #10 两项必改复审

- 日期：2026-11-26
- 范围：`scripts/benchmark_operator.py`、`tests/test_ablation_params.py`、`results/ablation_params_smoke_r2.log`；旁证 manifest 与冻结产物。只读，本文件唯一写入。

## 1. 闭环确认

| 必改项 | 判定 | 证据 |
|---|---|---|
| 消融参数非默认时 label 派生，避免覆盖冻结结果 | **已修** | `benchmark_operator.py:40-45`：无 `--label` 时先取 kernel 名，若 `--block-v` 或 `--num-warps` 非空则改为 `f"{kernel}_bv{block_v or 8}_w{num_warps or 4}"`（如 `fused_bv16_w8`），输出路径 `:101-102` 用该 label；默认无参数路径仍为 `fused.json`/`two_pass.json`，不触发派生。实核冻结产物 SHA256 前 16 位未变：`fused.json 8D2052C06B8CA140`、`two_pass_rerun.json E732E291C6D5A86E`、`two_pass.json AE3D87090E010783`、`benchmark_manifest.json E9448C4C1FAAC33F`；HEAD 仍 `94302a8` |
| 补齐 `(block_v=4, num_warps=8)` 正确性用例 | **已修** | `test_ablation_params.py:16` 现含 6 组：`(4,4),(4,8),(8,4),(8,8),(16,4),(16,8)`；`:17` T1/T2_E4_nz；`ablation_params_smoke_r2.log`：`12 passed in 2.49s`（6×2），即计划 §5.8 的完整 BLOCK_V×num_warps 网格均有数值门禁 |

## 2. 新风险检查

- 未发现阻断性新风险：kernel 源码 hash 未变（`triadic_decode_fused.py 27C5DC38…`），计时循环/traffic/指纹逻辑未改，默认 8/4 仍来自 manifest。
- 轻微提示（非阻断）：`:45` 的 label 回退值硬编码 `8/4` 而非读 manifest；当前与 manifest 一致，若 manifest 变更会导致 label 字符串与实际参数不符（不影响正确性，只影响命名）。建议改为 `m["kernel"]` 派生。
- 边界重申：smoke 仅 12 用例/2 个非零 E4 golden，未含 T=16/128 或 default-scale；正式消融须用独立 label、50/300、样本与指纹留档，不得用 smoke 下参数优劣结论。E2/E8 与框架仍冻结，系统 TPOT 未验证。

## 3. 结论

**PASS — CA #10 两项必改均已闭环，可进入正式消融全量运行。**

- 冻结产物与 manifest/kernel 均未被覆盖或改动；默认路径仍 8/4；6 配置 × T1/T2 非零 state 全过，数值门禁完整。
- 后续：按 50/300、同 manifest/同 golden/同 `fp_fusion=0` 跑各配置，结果用派生 label 独立落盘并附 profiler；若出现覆盖冻结基线或把消融参数扫描冒充新算法/系统收益，判 BLOCK。

---

# 代码审计记录 #12 — E6 参数消融全量后审计

- 日期：2026-11-26
- 范围：`benchmark_operator.py` 参数分支、6 个 `fused_bv*_w*.json`、`ablation_sweep_r2.log`（旁证 `ablation_sweep.log`）、`EXPERIMENT_LOG.md` E6、`DECISIONS.md` 偏离记录、`reviews/runtime_monitor_e6_r2.md`。
- 方式：只读；未改源码/数据；本文件唯一写入（追加）。HEAD 实核仍 `94302a8`。

## 1. 逐项核对

| 核对项 | 判定 | 证据 |
|---|---|---|
| 按 manifest/golden/50/300/E4 执行 | **通过** | 6 份 JSON 均为 `repeat=300,warmup=50`、同一 `benchmark_manifest.json`、`manifest` 指向 `golden_T1_E4.pt`、E4/B1/H8/K=V128、HEAD=`94302a8…`、git_dirty=true；`EXPERIMENT_LOG.md:84` 明示不传 repeat/warmup、显式 `fp_fusion=0`、派生 label。`ablation_sweep_r2.log` 6 组 START/END 配对、全部 `exit=0` |
| 重跑全部 fp_fusion=0 | **通过** | 6/6 JSON 的 `runtime_fp_fusion="0"`；r2 日志 START 行均带 `fp_fusion=0`，`UNSET` 计数 0；`reviews/runtime_monitor_e6_r2.md:35` 逐项核过；首轮 `ablation_sweep.log` 顶部含 “TRITON_DEFAULT_FP_FUSION is unset” 告警与 `NativeCommandError`，与偏离记录相符 |
| 首轮作废是否留痕 | **部分通过：文字留痕充分，但“归档文件”不存在** | 留痕：`DECISIONS.md:17` 明确首轮 UNSET 作废并声明保留为 `*_invalid_fpfusion.json`；`EXPERIMENT_LOG.md:87` 同述；RM 报告 `:4,:54-55` 记录首轮作废并**如实注明“在工作区及临时目录未检索到 `*_invalid_fpfusion.json` 归档文件”**；首轮日志保留。**但实测全仓（含递归）无任何 `*_invalid_fpfusion.json` 文件**，首轮 6 份数值结果不可复核（`ablation_sweep.log` 中无 JSON 正文，`runtime_fp_fusion` 计数 0）。故 DECISIONS/EXPERIMENT_LOG 中“结果归档为 …”的表述与实物不符，见 §2 必改 |
| 冻结 hash 未变 | **通过** | 实核 SHA256 前 16 位：`fused.json 8D2052C06B8CA140`、`two_pass.json AE3D87090E010783`、`two_pass_rerun.json E732E291C6D5A86E`、`benchmark_manifest.json E9448C4C1FAAC33F`、`triadic_decode_fused.py 27C5DC38…`，与审计 #9/#11 一致；`benchmark_operator.py` mtime `03:05:19` 早于重跑首 START `03:08:32`，无运行期改码；HEAD 未变 |
| 参数扫描是否被当新算法/加速宣称 | **通过** | 改动仅为 harness 参数透传与派生 label，kernel hash 未变；6 份 JSON 仅记录各自 p50/traffic/label，`EXPERIMENT_LOG.md` E6 未声称新算法或把扫描写成加速贡献；`:91` 明确 DA=PENDING、结论 PENDING_AUDIT。消融结果均 `launch=1`、读/写各 2MiB，未改变 state traffic 语义 |
| E2/E8 与框架是否仍冻结 | **通过** | `DECISIONS.md:12,16` 与 `golden_manifest.json` 的 16 条 `unlock_condition` 仍标记 `PRE_GENERATED_FROZEN_UNUSED`；项目树无模型/serving/框架源码；`EXPERIMENT_LOG.md:60-61,89` 明确系统 TPOT 未验证、不得宣称系统收益；本轮仅参数扫描，不涉及 E2/E8 或框架 |

## 2. 必改项（文档一致性，不否定 R2 数值结果）

- 更正 `DECISIONS.md:17` 与 `EXPERIMENT_LOG.md:87` 中“6 个首轮结果归档为 `*_invalid_fpfusion.json`”的表述：实际无该归档文件。可选两种处置：①若首轮 JSON 仍可恢复则补归档并记录 hash；②否则改写为“首轮结果未归档、已作废；仅保留首轮日志、DECISIONS 偏离记录与 RM 报告作为留痕”，与 RM 报告 `:55` 一致。R2 的 6 份产物本身有效，不受影响。

## 3. 结论

**需修改（仅 §2 一项文档留痕不一致；其余五项通过）。**

- E6 重跑执行合规：6/6 配置齐全、manifest/golden/50/300/E4、全部 `fp_fusion=0`、有限样本、独立 label、冻结 hash 与 kernel 未变；参数扫描未被冒充新算法或系统加速；E2/E8 与框架继续冻结。
- 必改：把“首轮结果已归档”的失真表述改为事实（或补归档）。在更正完成前，首轮作废的可核查证据只有日志与两套文字记录，不能声称有归档产物。
- 更正后本轮消融可作为参数选择依据；DA 仍 PENDING，系统 TPOT 未验证；不得据消融表宣称新算法或端到端收益。
- 下次复审触发：更正后的 DECISIONS/EXPERIMENT_LOG 文本；若发现有人引用不存在的归档文件或把消融 p50 当系统加速，判 BLOCK。

---

# 代码审计记录 #13 — CA #12 必改闭环与新增消融 profiling 复审

- 日期：2026-11-26
- 范围：`DECISIONS.md:17`、`EXPERIMENT_LOG.md` E6 段、`scripts/profile_fused.py`、`results/microbench/fused_profile.json`、`results/microbench/fused_bv16_w8_profile.json` 及两份 profile 日志。只读，本文件唯一写入。

## 1. 闭环与新产物核对

| 项 | 判定 | 证据 |
|---|---|---|
| CA #12 必改：首轮作废留痕表述更正 | **已闭环** | `DECISIONS.md:17` 改为“首轮结果**作废并删除**（曾尝试复制为 `*_invalid_fpfusion.json`，但清理命令的 glob 误删了该副本，磁盘上不存在归档，不再声称保留）”；`EXPERIMENT_LOG.md:87` 同述并注明“已更正 DECISIONS”，`:90` DA 记录“首轮作废留痕但无实体归档”，`:91` “首轮 UNSET 结果已作废删除”。与实测（全仓无该归档文件）及 RM 报告 `:55` 一致，不再声称存在不存在的产物 |
| profiling 真实性 | **通过** | `profile_fused.py:19-21` 新增 `--block-v/--num-warps/--label`，`:34-35` 无参数时取 manifest 的 8/4，`:36-44` 用该配置启动 `_fused_recurrent_decode` 并取 kernel handle，`:49-53` 读真实 `n_regs/n_spills/metadata.shared/metadata.num_warps`。`fused_bv16_w8_profile.json`：label/block_v=16/num_warps=8、91 regs、0 spills、2048B shared、8 warps；`fused_profile.json`：label=fused、block_v=8、num_warps=4、96 regs、0 spills、2048B、4 warps。两份日志与 JSON 逐字段一致，非推测 |
| 默认路径是否仍写 fused_profile.json | **通过** | `:46` `args.label or "fused"`、`:55-56` `f"{args.label or 'fused'}_profile.json"`；无参数时输出 `fused_profile.json`。该文件被带新字段重生成（hash 由旧 `F51E8833…` 变为 `C088C56B…`），但核心指标 96 regs/0 spills/2048B/4 warps 未变，属格式扩展而非覆盖污染 |
| 冻结产物未变 | **通过** | 实核 SHA256 前 16 位：`fused.json 8D2052C06B8CA140`、`two_pass.json AE3D87090E010783`、`two_pass_rerun.json E732E291C6D5A86E`、`benchmark_manifest.json E9448C4C1FAAC33F`、`triadic_decode_fused.py 27C5DC38…`；HEAD 仍 `94302a8` |

## 2. 非阻断提示（不构成新风险阻断）

1. `profile_fused.py` 若用非默认 `--block-v/--num-warps` 但**不传 `--label`**，label 仍默认 `fused`，会覆盖 `fused_profile.json`。本次两份产物均显式 label（`fused`、`fused_bv16_w8`），未发生；建议后续沿用显式 label 或令脚本按参数派生（与 benchmark 脚本一致）。
2. profile JSON/日志未记录 `runtime_fp_fusion`/HEAD，故“fp_fusion=0”依赖运行命令而非产物自证；benchmark 全量产物已带该字段，profiling 可后续补齐。
3. E6 DA 记录曾指出“缺逐配置 profiling”（`EXPERIMENT_LOG.md:90`），目前仅补 bv16/w8；其余 5 配置的寄存器/spilling 仍缺，若要把推荐配置归因于资源占用，需补测。
4. 参数扫描仍非新算法；推荐 bv16/w8 的 1.809× 仅为算子级，`:91` 明确不得外推为系统/TPOT 加速；E2/E8 与框架继续冻结。

## 3. 结论

**PASS — CA #12 必改闭环，新增 profiling 真实，无阻断性新风险。**

- 首轮作废记录已改为事实（作废并删除、无实体归档、不再声称保留），与磁盘和 RM 报告一致；profiling 为真实 Triton 编译元数据，默认路径仍 `fused_profile.json`，冻结产物与 kernel 未变。
- 后续：若继续逐配置 profiling，使用显式/派生 label 并补 `fp_fusion`/HEAD 指纹；不得把 bv16/w8 的算子收益外推为系统加速，E2/E8 与框架仍冻结。

---

# 代码审计记录 #14 — 模型加载与 SM86 回退

- 日期：2026-11-26
- 范围：`src/models/sm86_fallback.py`、`scripts/load_e4_model.py`、`results/manifests/model_manifest.json`；证据 `results/model_load_smoke_r3.log`、`model_load_smoke.log`、`model_download.log`、`reviews/runtime_monitor_model_download.md`、`results/correctness/model_load_bfloat16_L128.json`。
- 方式：只读；未改源码/数据；本文件唯一写入（追加）。HEAD 实核仍 `94302a8`。

## 1. 五项重点核对

| 核对项 | 判定 | 证据 |
|---|---|---|
| 回退仅替换作者 SM90 专用 kernel，未改数学/未当创新 | **通过** | `sm86_fallback.py:3-5` 明确 “NOT a new algorithm and NOT a performance contribution”，只是让真实 383M checkpoint 能在 RTX 3050 Ti 上跑、便于 fused decode 集成；`:21-25` 直接调用 FLA 已有 `chunk_triadic_gdn`（透传 q/k/v/k2/q2/g/beta/scale/cu_seqlens，`output_final_state=False`），未重写递推；`:30-32` 仅当 `cap[0]<9` 时把 `model_module.gdn_joint_call` 换为该 fallback，SM90+ 不替换。原失败日志实证必要性：`ValueError: gdn_joint_call requires sm90 or sm100 and E=1/2/4/8/12/16`。作者调用点 `model.py:170-171` 只用单个返回值 `o`，与 fallback 返回 tensor 一致 |
| checkpoint 用作者 GPT/GPTConfig + safetensors，非 AutoModel | **通过** | `load_e4_model.py:37-43`：`import model as author_model`，取 `GPT, GPTConfig`，`load_file(str(CKPT), device="cpu")`，`GPT(GPTConfig(**cfg))`，`load_state_dict(state, strict=False)` 且 missing/unexpected 非空即报错；脚本头 `:3-5` 明确 “Does not use AutoModel”；`:19-21` 路径指向 vendored 作者代码/CuTe/FLA |
| CPU 转 BF16 再上 GPU | **通过** | `:41` `load_file(..., device="cpu")`；`:47-48` 注释 “never put the FP32 weights on the 4GB GPU first” 并执行 `gpt.to(dtype).to("cuda").eval()`；`--dtype` 默认 `bfloat16`（`:32`）。实测 r3 日志 `dtype=bfloat16`、`peak_memory_mb=1029.786`（4GB 内）、`param_count_m=383.04512`、`logits_shape=[1,1,32000]` 且 finite |
| manifest 固定 checkpoint/config/tokenizer 来源与下载哈希 | **部分通过（tokenizer 未 pin）** | `model_manifest.json`：模型名 `:3`、完整 config `:5-18`、checkpoint 文件/字节 `1532214360`/SHA256 `295ECD66…`/tensor_count 315/F32 `:19-25`、FLA commit 与 load_method `:31-36`、CPU 转换策略与误差检查要求 `:37-40`、scope `:41`。实核本地 checkpoint 字节与 SHA256 与 manifest 完全一致，且 RM 报告 `:37,:47-49` 与 HuggingFace LFS oid 交叉一致。**但 tokenizer 仅写 “type=Llama-2 tokenizer, source=model card / config vocab_size=32000”，并自注 “No tokenizer files in model repo; must source and pin revision before quality evaluation”（`:26-30`），未固定 revision/哈希**；质量评测前必须补齐 |
| 是否把加载 smoke 当质量或 TPOT 结论 | **通过（未发现）** | r3 日志与 `model_load_bfloat16_L128.json` 仅含参数量、shape、finite、峰值显存、fp_fusion=0，无 PPL/accuracy/TTFT/TPOT/tokens/s；`EXPERIMENT_LOG.md` 无模型质量或 TPOT 结论段；`sm86_fallback.py:5` 仅称“便于集成”。**须继续禁止**把该 smoke 当作质量或系统加速证据 |

## 2. 非阻断提示

1. `load_e4_model.py:56` 的 `checkpoint_sha256_prefix` 是硬编码常量，不是运行时计算；本次值与 manifest/RM 实测一致，故无当前失真，但脚本自报不能自证。建议改为运行时 `hashlib` 计算或与 manifest 比对。
2. fallback 目前 `output_final_state=False`（`:24`），只覆盖 prefill；decode 集成仍需处理 final state 与作者 causal conv 尾部状态（`DEV-EXECUTION-PLAN.md:383`），尚未实现，不得声称模型级 decode 已通。
3. `--length` 默认 128（`:31`），仅短序列加载健全性；不能据此断言 64K 上下文或长上下文数值稳定。
4. `install()` 用 `cap[0]<9` 判断，`cap=(0,0)`（无 CUDA）时也会 patch；该分支下无法运行模型，影响可忽略。
5. manifest 明确 `conversion_error_check_required: true`（`:39`），但本次 smoke 未做 FP32→BF16 输出误差对照，质量评测前须补。

## 3. 结论

**PASS（有条件）— 仅限模型加载 smoke 与 SM86 回退的实现合规。**

- 五项核对中 4 项通过、1 项部分通过（tokenizer 未 pin，manifest 已自述并延后）。回退仅换算子、作者 GPT/GPTConfig + safetensors、CPU 转 BF16 后上 GPU、checkpoint 哈希与上游一致、加载 smoke 未被当质量/TPOT 结论。
- 条件：①质量评测前固定 tokenizer 来源与 revision/哈希；②FP32→BF16 转换误差对照；③final state + 卷积尾部状态贯通后才可声称模型级 prefill/decode 衔接；④脚本哈希改为运行时计算。
- 本 PASS 不构成模型质量、长上下文或 TPOT 结论，也不授权进入框架集成；E2/E8 与框架仍冻结。
- 下次复审触发：tokenizer pin + 转换误差报告，或把 fused decode 接入作者模型后的 logits 三方对照；若把加载 smoke 写成质量/系统收益，判 BLOCK。

---

# 代码审计记录 #15 — 真实模型 prefill/decode 桥接 smoke

- 日期：2026-11-26
- 范围：`src/models/triadic_gdn_decode.py`、`scripts/check_model_decode.py`、`scripts/load_e4_model.py`（运行时 hash）、`results/model_decode_smoke_r9.log`、`results/end_to_end/decode_check_L16_S4.json`；旁证作者 `model.py`、CuTe `conv_split_act.py`、EA 报告。
- 方式：只读；未改源码/数据；本文件唯一写入（追加）。HEAD 实核仍 `94302a8`。

## 1. 六项重点核对

| 核对项 | 判定 | 证据 |
|---|---|---|
| prefill 用 FLA chunk、final state FP32、conv 尾部 3 token 与 decode 重建 | **通过** | `triadic_gdn_decode.py:75-79` 调用 `chunk_triadic_gdn(..., output_final_state=True)`（CuTe 仅 SM90/100，见前审计）；`:80-82` 注释明确 state 必须 FP32 并 `S.detach().float()`；保存 `proj[:, -3:, :]` 作为 `conv_hist`（`CONV_SIZE=4`，`:28`）。decode `:95-100` 用 `[hist(3), 当前 proj]` 构成 4 步窗口、`w=weight.T` 逐通道求和，`:100` 对前 `act_channels` 做 SiLU；`:130` 更新 `conv_hist=hist[:,1:]`。与作者 `CausalConv`/`conv_split_act_call` 逐项核对：CuTe `_fwd_kernel:45-50` 对输出 t 取 `x[t-3..t]` 且权重索引 `k=0..3` 与 `weight[:,k]` 对应，bridge 的 `weight.T` 与求和顺序一致；SiLU 通道 `:51-52` 与 bridge `:100` 一致；gate/k2/q2 与作者 `model.py:163-171` 一致（softplus+L2norm、`A_log.exp()*softplus`、beta sigmoid） |
| 三路径输入一致（reference q/k 未归一化 79% 已修） | **通过** | `:109-113` 先算 `qn/kn/vn`（q/k `normalize(dim=-1).to(bfloat16)`）、`k2e/q2e/ge/be`，再按 mode 分支；fused/two_pass/reference 均用同一 `qn/kn/vn`，reference 仅再 `.float().unsqueeze(1)` 后交给 FLA naive（其内部自带 scale），无重复缩放。r9 日志三方全 finite；`logits_error.relative_max`：fused_vs_reference=1.08%、fused_vs_two_pass=1.23%、two_pass_vs_reference=1.35%（量级与 BF16 舍入/累加顺序一致，非 79%）；fused 与 two_pass 因 tile 配置不同**非逐位相同**，须如实表述 |
| fused/two_pass 使用已验证 kernel 与推荐参数 | **通过** | fused `:118-119` `block_v=16,num_warps=8`（E6 推荐 bv16/w8），two_pass `:121-122` `block_v=8,num_warps=4`（manifest 默认）；两者均为审计 #3/#6 验证过的 kernel，且这两配置在 CA #12/#13 的 6 组数值门禁内。scale 统一 `D**-0.5`（`:119,:122,:127`） |
| 是否把 1.23× smoke TPOT 当正式结论 | **通过（严格限定）** | `check_model_decode.py:55-73` 的计时是每模式 `repeat` 次、每次跑 `steps` 个 token 的 standalone 步进；r9 每模式**仅 1 个样本**、L=16、steps=4、无 warmup 记录、随机 token；`relative_max=1.23%` 是 logits 误差而非 TPOT。日志与 `decode_check_L16_S4.json` 只有原始 p50 样本与峰值显存，无“系统加速/go/no-go”字样；EA 报告明确“每模式仅 1 样本…只是单点观测，不得作为系统加速或 go/no-go 结论”“manifest/JSON 未记录 seed 与各模式 kernel 配置，须补记”。**须继续禁止**把 585.811us/718.313us 的 1.226× 外推为正式 TPOT |
| 是否仅 Windows、无框架集成 | **通过** | 文件头 `:8` “framework-free standalone model integration on Windows”；无 nano-vLLM/vLLM/SGLang import；`install()`（`:143-154`）只给 GPT 实例加 `decode_step` 并替换 `TriadicGDN.forward`；`model_manifest.json` scope 仍 Windows only；E2/E8 仍 `PRE_GENERATED_FROZEN_UNUSED` |
| debug 代码是否已移除 | **通过（源码已清；注意证据版本）** | 当前 `src/models/` grep `[DEBUG]|pdb|breakpoint|debug` 无命中；`check_model_decode.py` 仅 `:118` 合法 JSON 输出 `print`。**但 r9 日志顶部仍有 3 行 `[DEBUG] mode=… states=24`**，来自运行版本；`check_model_decode.py` mtime `03:32:23` 晚于 r9 日志 `03:31:53`，说明调试输出在 r9 之后删除。调试 print 不影响数值，但正式证据宜用清理后源码重跑（r10）或注明该差异 |

## 2. 非阻断提示 / 后续条件

1. `prefill_forward:59` 调用 `self.qkv_conv1d(proj, None)`，未把外部 `cu_seqlens` 传给卷积（chunk 算子 `:79` 已传）。当前 smoke 单文档无影响；**文档边界/打包批处理前必须改为传 `cu_seqlens`**（CuTe `conv_split_act_call` 会在文档边界重置卷积）。
2. 正式模型 TPOT 尚缺：同 prompt/生成长度/dtype/batch 的 warmup+多次重复、每模式独立 `reset_states()`、seed 与 kernel 配置登记、TTFT/tokens/s；须按 EA/PS 条件建立 E7 台账并启用 RM（多配置多模式不得 RM=N/A）。
3. tokenizer revision 与 FP32→BF16 转换误差仍未补（CA #14 条件）；`PROJECT_STATUS.md:22` 仍写阶段 6“IN_PROGRESS/获取中”，台账滞后需主会话回填。
4. `time_mode` 把 Python 逐 token 循环计入 us/token；这是 standalone stepping，不等同 serving TPOT，正式对照须固定协议并披露。

## 3. 结论

**PASS（有条件）— 仅限桥接正确性与连通性 smoke。**

- 六项全部通过：prefill/decode state 与 conv 尾部语义经源码级核对正确、FP32 state、三路径输入一致（q/k 归一化修复生效）、使用已验证 kernel 与推荐参数、1.23× 未被写成正式 TPOT、Windows standalone 无框架、源码 debug 已移除。
- 条件：①正式 TPOT 协议与 E7 台账（含 seed/配置/RM）完成后才可判定系统门槛；②文档边界前把 `cu_seqlens` 传入 prefill 卷积；③用清理后源码重跑或注明 r9 的 debug 版本差异；④tokenizer pin 与转换误差仍须补。
- 本 PASS 不构成模型质量、正式 TPOT 或系统加速结论；E2/E8 与框架集成继续冻结。
- 下次复审触发：正式 E7 模型 TPOT/质量产物（含 teacher-forcing）或修复后的多文档 prefill；若把 smoke 的 1.226× 写成系统加速、或重新引入 debug 输出而未清理，判 BLOCK。

---

# 代码审计记录 #16 — E7 全量模型 TPOT / 三方 logits 后审计

- 日期：2026-11-26
- 范围：`scripts/check_model_decode.py`、`src/models/triadic_gdn_decode.py`、`results/end_to_end/decode_check_L128_S16.json`、`decode_check_L512_S16.json`、`results/e7_formal.log`、`EXPERIMENT_LOG.md` E7、`model_manifest.json`。只读，本文件唯一写入（追加）。

## 1. 逐项核对

| 核对项 | 判定 | 证据 |
|---|---|---|
| 按 L128/512、steps16、repeat5、seed、fp_fusion、BF16/FP32 state 执行 | **通过** | 两份 JSON：`length=128/512`（`:18`）、`steps=16`（`:19`）、`dtype=bfloat16`（`:20`）、`fp_fusion="0"`（`:21`）、`seed=20261126`（`:22`）、`state_count_per_mode=24`（`:35`）、每模式 `samples` 恰 5 个（`:63-89`）、checkpoint SHA 与 manifest 一致（`:3`）、`kernel_config` 记录 fused(bv16/w8)/two_pass(8/4)/reference FLA naive/prefill FLA chunk（`:23-34`）；`e7_formal.log` 两段 START 均带 `fp_fusion=0`、END 均 `exit=0`；`EXPERIMENT_LOG.md:99-106` 逐项登记。`triadic_gdn_decode.py:82` 仍 `S.detach().float()`（FP32 state），prefill chunk 返回 final state |
| 运行期改码 | **未发现** | `check_model_decode.py` mtime `03:34:10`、`triadic_gdn_decode.py` mtime `03:32:14`，均早于 E7 首 START `03:42:30`；e7 日志无 `[DEBUG]`/Traceback/异常行，两份产物 `created_utc` 落在对应 START–END 区间；HEAD 实核仍 `94302a8` |
| 是否把 1.03× 写成系统加速 | **通过（如实记为 FAIL）** | `EXPERIMENT_LOG.md:107-109`：L128 fused/two_pass p50=2459.06/2539.36us → 1.033×；L512=2468.25/2533.37us → 1.026×，明确“未达 1.2×”；结论写明“**系统门槛 FAIL**：算子级 1.809× 未传递为模型级 ≥1.2×；按 §9.5 定位瓶颈，禁止宣称系统加速/贡献”。JSON 仅含原始样本与 p50，无加速/贡献字样。本审计复核计算：2539355/2459060=1.033、2533368/2468247=1.026，与台账一致 |
| 三方误差 <5% | **通过** | L128 `logits_error.relative_max`：fused_vs_reference=1.30%、fused_vs_two_pass=0.64%、two_pass_vs_reference=1.17%；L512：1.20%、1.42%、1.80%；全部 <5%（EA/PS 门槛），三方 `finite=true`（`:36-40`）。fused 与 two_pass 因 tile 配置不同非逐位一致，已如实记录 |
| 仍无框架集成 | **通过** | 仓库无 nano-vLLM/vLLM/SGLang/mini-SGLang 源码；`check_model_decode.py` 与 `triadic_gdn_decode.py` 仍是 standalone Windows 模型调用（`decode_step` 手工前向）；`model_manifest.json:41` scope “Windows only; no WSL2, vLLM, SGLang or mini-SGLang”；`EXPERIMENT_LOG.md:109` 因系统门槛 FAIL 明确按 §9.5 定位瓶颈而非堆框架 |
| E2/E8 与 tokenizer 边界 | **通过** | E2/E8 仍 `PRE_GENERATED_FROZEN_UNUSED`（`DECISIONS.md:12,16`、`golden_manifest.json` 的 16 条 unlock_condition），本轮只用 E4；tokenizer 仍未 pin（manifest `:26-30`），但 `EXPERIMENT_LOG.md:105` 明确本实验用 token-id、不受影响，且质量评测（PPL/RULER）前必须 pin——边界未被越过。转换误差已落盘（`EXPERIMENT_LOG.md:104`：315 tensors、max_rel 0.386%，仅权重级，logits 级待补） |

## 2. 非阻断提示

1. `triadic_gdn_decode.py:59` 仍 `self.qkv_conv1d(proj, None)`，未把 `prefill_forward` 的 `cu_seqlens` 传给卷积；E7 用 `cu_seqlens=None` 故无影响，但多文档/打包批处理前必须修复（CA #15 条件仍未闭环）。
2. E7 的 DA 仍 PENDING（`EXPERIMENT_LOG.md:108`）；本审计只判执行合规与数据真实性，不替代 DA 判定。
3. 计时把 Python 逐 token 循环计入 us/token，standalone stepping 非 serving TPOT；L128/L512 间差值（约 8.4us）在样本方差内，应与算子 1.809× 分开表述。
4. tokenizer pin、logits 级转换误差仍是质量评测前置条件。

## 3. 结论

**PASS — 仅限 E7 全量实验的执行合规与结果真实性。**

- 六项全部通过：配置与协议一致（L128/512、S16、5 样本、seed、fp_fusion=0、BF16 权重/FP32 state、24 层 state）；无运行期改码；1.03× 被如实标为系统门槛 FAIL，未写成系统加速；三方误差 0.64%–1.80% <5%；无框架集成；E2/E8 与 tokenizer 边界守住。
- **研究结论层面：系统门槛 FAIL**——kernel 算子收益未传递到真实模型 TPOT；按 `DEV-EXECUTION-PLAN.md` §7 停止继续堆 tile 参数，进入瓶颈定位（§9.5），禁止框架适配与系统/论文加速宣称。
- 后续：DA 签字、多文档 conv 修复、tokenizer pin 与 logits 级转换误差；E2/E8 与框架继续冻结。
- 下次复审触发：瓶颈定位报告（linear projection/MLP/norm/launch overhead 等证据）或任何把 1.03× 写成系统加速、越过框架/E2E8 边界的行为（后者 BLOCK）。

---

# 代码审计记录 #18 — E7 TPOT 单位 P0 修复

- 日期：2026-11-26；只读；本文件唯一写入。HEAD 已由主会话推进至 `427a84f2…`。
- 对象：`scripts/check_model_decode.py`（`per_token_us` helper 与 `time_mode` 分母）、`scripts/correct_e7_tpot.py`；证据 `results/e7_tpot_correction.log`、`results/end_to_end/decode_check_L*_S16*.json`。

| 核对项 | 判定 | 证据 |
|---|---|---|
| 分母修复正确 | **通过** | `check_model_decode.py:55-63` `per_token_us(total_us, n_tokens)` 做 `total_us / n_tokens` 并校验正数，docstring 明确 `len(tokens)` 是 batch 维、须传 `tokens.shape[1]`；`:83-84` `samples.append(per_token_us(elapsed*1000, tokens.shape[1]))`；`:79` 循环也用 `tokens.shape[1]`。用户给的 smoke 例（16000/16=1000、16000/1=16000）与实现一致（仓库内未见独立 helper smoke 日志，属非阻断留痕缺口） |
| 离线重算保留原始 JSON、不覆盖 | **通过** | `correct_e7_tpot.py:20-21` 读原 `decode_check_L{L}_S16.json`；`:27-32` 保留 `total_loop_us_samples` 与 `recorded_p50_was_total_loop_us`；`:44-45` 写新文件 `*_corrected.json`。实核原 JSON mtime 仍 `03:43:59/03:45:30`、sha16 `C5C60D13…/2BE1CC7C…`（与审计 #16 一致），新 corrected 文件 mtime `05:43:17`，未被覆盖 |
| speedup 不变 | **通过（复核算术）** | correction log：L128 fused/two_pass/reference=153.691/158.710/196.112 ms/token、speedup 1.03265；L512=154.265/158.335/194.025、speedup 1.02638。复算：2,539,355.22/16=158,709.7us→158.710ms，2,459,060.30/16=153,691.3us→153.691ms，比值 1.03265；与 `EXPERIMENT_LOG.md:107`、`DECISIONS.md:18` 的 1.03265/1.02638 完全一致。三模式同除以 16，比值必然不变 |
| 未重跑 GPU 实验 | **通过** | 产物只新增两份 `*_corrected.json` 与 `e7_tpot_correction.log`；无新 E7 full log/新原始 JSON，原始 mtime 未动；脚本纯 `json/statistics/pathlib`，无 torch/CUDA 调用 |
| 仅文档/度量修正 | **通过** | 两个 kernel 的 sha16 仍为审计 #9/#6 记录的 `27C5DC38…`（fused）与 `ED255D40…`（two-pass），mtime 未变；改动只在计时单位换算与离线单位重算，未触及数学、state、scale、tile 或模型桥接 |
| NO-GO 未翻转 | **通过** | `DECISIONS.md:18` 保持 Go/No-Go = NO-GO（系统门槛），speedup 仍 1.03265/1.02638 远低于 1.2×；`FINAL_REPORT.md:3,5` 仍为 NO-GO、不得宣称系统加速或 NLP 贡献；本轮只修正单位，不改变比值与结论 |

## 结论

**PASS — 仅限 P0 单位修复的正确性与证据保全。**

- 分母由 batch 维改为 token 数正确；原始 E7 JSON 未被覆盖且新 JSON 保留原样本与根因说明；speedup 1.03265/1.02638 不变；无 GPU 重跑、无 kernel/数学改动；NO-GO 未翻转。
- 非阻断：helper smoke 无独立落盘日志；建议在结果 JSON 中记录 `steps`/分母与命令行以便自证。
- 边界不变：本 PASS 不把 153.691us/token 写成系统加速（仍 1.03× FAIL）；不得解禁 E2/E8、框架集成或宣称 NLP 贡献。
- 下次复审触发：正式报告/台账把 `us_per_token` 旧单位值替换为修正值并保留原始证据；任何用修正值重算加速比或翻转 NO-GO 的表述判 BLOCK。

---

# 代码审计记录 #19 — E7 统计离线重算与报告纠错（基线 362ed120…）

- 日期：2026-11-26；只读；本文件唯一写入。HEAD 实核 `362ed120fee5f746332e67e222b96bde81c332fc`，与脚本声明的 `baseline_commit` 一致。
- 对象：`scripts/recompute_e7_stats.py`、`results/end_to_end/e7_recomputed_stats.json`、`results/e7_stats_recompute.log`、`reviews/data_analyst_e7.md`、`EXPERIMENT_LOG.md` E7、`FINAL_REPORT.md` profiler 行、`PROJECT_STATUS.md` Stage4/模块6。

| 核对项 | 判定 | 证据 |
|---|---|---|
| 只读原始 JSON、无 GPU/新实验 | **通过** | `recompute_e7_stats.py:8-11` 仅 `json/statistics/pathlib`，无 torch/CUDA；`:36` 读取 `decode_check_L{L}_S16.json`，`:54-55` 只写派生 `e7_recomputed_stats.json`。原始 JSON mtime 仍 `03:43:59/03:45:30`、sha16 `C5C60D13…/2BE1CC7C…`（与审计 #16/#18 一致）；无新 E7 full log；脚本 mtime `05:57:11` 早于产物 `05:57:21`，无运行期改码 |
| 分母=steps=16、单位换算正确 | **通过** | `:30-33` 明确 `steps=16 = tokens.shape[1]`、`elapsed_ms*1000/16=us/token`；`:37` `steps=int(raw["steps"])`，`:41` `[v/steps for v in samples]`，`:44` `p50_us/1000` 得 ms/token；`:21-26` 双层统计原始 loop 与 per-token 的 p50/p90/p95/min/max/mean/sd。复算：L128 fused 2,459,060.30/16=153,691.27us→153.691ms、two_pass 158.710ms、reference 196.112ms；L512 154.265/158.335/194.025ms，与 log 逐项一致。speedup 1.032653/1.026383（同除 16 不变），p90 speedup 0.986528/1.053852、transfer 4.04%/3.26% 均落盘 |
| 未改 kernel/模型 | **通过** | `triadic_decode_fused.py 27C5DC38…`、`triadic_decode_two_pass.py ED255D40…`、`triadic_gdn_decode.py 96BE7C0A…`，与审计 #9/#6/#15 记录一致、mtime 未变；本轮只新增离线统计脚本与报告文本 |
| 旧 recurrent 2.3%/4.0% 已撤销 | **通过** | `data_analyst_e7.md:3` 声明为 corrective audit 权威版、取代旧错误单位/错误 recurrent 占比正文；`:14` 明确“撤销旧版 recurrent 占 decode 2.3%/4.0% 与瓶颈在其余层/MLP 的残差推断”；`:41-52` 标为 UNCONFIRMED、三套口径未交叉校准，禁止断言 MLP/projection/host 是瓶颈；`:73` 一句话结论同步。`FINAL_REPORT.md` 不再出现 2.3%/4.0% |
| profiler 层次分离且不可相加 | **通过** | `data_analyst_e7.md:54-65`：op-level `aten::mm` 54.85%，kernel-level GEMV 35.03%/CUTLASS 11.15%/`_fused_recurrent_decode` 6.49%；`:63` 明确“四者相加 107.52% 无物理意义，不能当瓶颈分解表”；`:65` “归零最多 ~1.07×”仅为 GPU CUDA-time 条件估计、非端到端上限；`:64` 数据仅 L128/S8 单次 torch.profiler、未 profile two-pass。`FINAL_REPORT.md:22` 同口径逐字声明 |
| NO-GO / E2/E8 / 框架边界不变 | **通过** | `EXPERIMENT_LOG.md:109` 系统门槛 FAIL / NO-GO、停止 tile、禁止框架、并列 1.809× 与 1.03×；`:107` 用修正 per-token 值且保留原始样本；`FINAL_REPORT.md:3,45` 仍 NO-GO、不宣称系统加速或 NLP 贡献；`PROJECT_STATUS.md:23,28` 阶段 6 DONE(FAIL)、阶段 8 CLOSED_NO_GO，模块6仅文档调研（`:26,45`）；E2/E8 仍 `PRE_GENERATED_FROZEN_UNUSED`，仓库无框架集成源码 |

## 非阻断提示

1. `recompute_e7_stats.py:52` 的 transfer_rate 分母硬编码 `1.809`（E6 算子 speedup），若基准变更需同步；当前值与 FINAL_REPORT/DA 一致。
2. `q()` 用 `int(frac*n)-1` 索引，n=5 时 p90 取第 4 个值，与早期 benchmark 口径一致；报告若跨实验比较分位数须注明该定义。
3. `EXPERIMENT_LOG.md:108` DA 仍 PENDING；本审计只判代码与产物一致性，不替代 DA 签字。

## 结论

**PASS — 仅限本轮离线统计纠错与报告口径修正。**

- 六项全部通过：只读取原始 JSON 且无 GPU/新实验、分母与单位换算正确、kernel/模型未改、旧 recurrent 2.3%/4.0% 推断已撤销、profiler op/kernel 两层分离且明确不可相加、NO-GO/E2/E8/框架边界不变。
- 权威数值：L128 153.691/158.710/196.112 ms/token，L512 154.265/158.335/194.025；speedup 1.032653/1.026383（远低于 1.2×），p90 speedup 方向不一致（0.986528/1.053852）。
- 边界：修正只改变单位与统计量表达，不改变系统门槛 FAIL/NO-GO；不得把修正后的绝对延迟或 ~1.07× 条件估计写成系统加速，E2/E8 与框架继续冻结。
- 下次复审触发：DA 签字与最终报告一致性复核；任何恢复 2.3%/4.0% 旧推断、把 op/kernel 百分比相加、或用修正值翻转 NO-GO 的表述判 BLOCK。

---

# 代码审计记录 #20 — Phase 0 文档/脚本口径修正（基线 7de49d37…）

- 日期：2026-11-27；只读；本文件唯一写入。HEAD 实核 `7de49d37fbf4493814a0fde2b4a2a872252c7ba0`，与用户给定基线一致。
- 对象：`scripts/recompute_e7_stats.py`、`results/end_to_end/e7_recomputed_stats.json`、`results/e7_stats_recompute_r2.log`、`FINAL_REPORT.md`、`reviews/data_analyst_e7.md`、`EXPERIMENT_LOG.md`、`TASK_LOG.md`、`AUDIT_CLOSURE.md`；旁证 `reviews/data_analyst_phase0.md`、`reviews/plan_supervisor_init.md` §38/§39。

| 核对项 | 判定 | 证据 |
|---|---|---|
| 仅离线重算，无 GPU/新 benchmark | **通过** | 脚本 `:8-11` 仍只 `json/statistics/pathlib`，无 torch/CUDA；`:43` 只读原始 `decode_check_L{L}_S16.json`，`:61-62` 只写 `e7_recomputed_stats.json`。原始 JSON mtime 仍 `11-26 03:43:59/03:45:30`、sha16 `C5C60D13…/2BE1CC7C…`（与 #16/#18/#19 一致）；无新 GPU 日志；脚本 mtime `02:34:10` 早于产物 `02:34:24`。`e7_stats_recompute_r2.log` 与 r1 日志 sha16 同为 `FBB134BA…`，输出逐项不变 |
| 传递率改为描述性派生量 | **通过** | `FINAL_REPORT.md:8`“净增量比值 4.04%/3.26%…描述性派生量，不是实测的因果收益传递效率，不写进论文核心贡献”；`EXPERIMENT_LOG.md:108` 同口径；`data_analyst_e7.md:38`“描述性派生量，不是实测的因果收益传递效率；不得据此断言收益传递”；`data_analyst_phase0.md:14-22` 三处一致 PASS。脚本 `:58-59` 仍为 `(speedup−1)/(1.809−1)`，未改算法 |
| p90/p95 自定义顺序统计量命名 | **通过** | 函数由 `q` 更名 `custom_order_statistic`（`:17-24`），docstring 明确 `int(frac*n)-1`、**NOT nearest-rank**、n=5 时 p90=p95 取第 4 个值、仅为复现历史数字、不可作可靠尾延迟或跨方法横比；`:29-30` 调用点同步；JSON 新增 `quantile_definition` 字段含同样限定；`AUDIT_CLOSURE.md:38` 与 `data_analyst_phase0.md:26-30` 同步。数值未变：speedup 1.0326526851682796/1.0263832374112531、p90 speedup 0.986528/1.053852、transfer 0.040361786/0.032612160 |
| TASK_LOG §36→§38/§39、AUDIT_CLOSURE 基线链与 pytest CI | **通过** | `TASK_LOG.md:22` 记“PASS §38 Post-Commit Audit Review（§39 Phase0 重新批准）”，未覆盖历史；`AUDIT_CLOSURE.md:4` 基线链 `427a84f→a134217→34b4a32→362ed12→56ea93f→7de49d3`，与 HEAD 链相符；`:22-23` §38/§39 与 TASK_LOG 对应；`:48` 明确 `pytest 37 passed` 是**本地归档记录**、远端无可见 CI status checks、不可由 GitHub 独立验证，最终 HEAD/clean/synced 以实际命令为准——未把本地 pytest 冒充 CI 通过 |
| kernel / 模型 / NO-GO / E2/E8 / 框架未动 | **通过** | `triadic_decode_fused.py 27C5DC38…`、`triadic_decode_two_pass.py ED255D40…`、`triadic_gdn_decode.py 96BE7C0A…` 与审计 #9/#6/#15 完全一致；`FINAL_REPORT.md:3,45` 仍 NO-GO、不宣称系统加速/NLP 贡献、LAMBADA/RULER 未评测；`AUDIT_CLOSURE.md:44` 永久边界 Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、E2/E8 `PRE_GENERATED_FROZEN_UNUSED`；仓库无框架集成源码 |

## 非阻断提示

1. JSON 的 `baseline_commit` 仍为 `362ed120`（数据基线），与当前 HEAD `7de49d37` 不同，属有意保留、不是过期快照；报告引用时须区分“数据基线”与“当前提交”。
2. 工作树有 8 个已跟踪文件 modified 与 4 个新增报告/日志未提交（Phase 0 预期状态），由主会话按 §39 提交；本审计不改动。
3. `speedup`、绝对延迟与 p90 方向在 Phase 0 前后完全一致，本轮只改说明文字，无新结论。

## 结论

**PASS — 仅限 Phase 0 说明文字/统计命名的口径修正。**

- 五项全部通过：纯离线重算、无 GPU/新实验；传递率已改描述性派生量；p90/p95 明确命名为自定义顺序统计量（非 nearest-rank、不作尾延迟结论）；TASK_LOG/AUDIT_CLOSURE 的 §38/§39 基线链与 pytest 本地/CI 区分如实；kernel、模型、NO-GO、E2/E8 与框架边界未动。
- 权威数值不变：L128 153.691/158.710/196.112 ms/token、L512 154.265/158.335/194.025；speedup 1.032653/1.026383，系统门槛 FAIL/NO-GO。
- 边界：不得把 4.04%/3.26% 写成因果传递效率，不得用自定义 p90/p95 作可靠尾延迟或与 300 样本分位数横比；E2/E8、框架、系统加速宣称继续冻结。
- 下次复审触发：Phase 0 提交后的最终一致性复核；若恢复传递率因果表述、把自定义分位数当尾延迟结论或翻转 NO-GO，判 BLOCK。

---

# 代码审计记录 #17 — 瓶颈定位 profiling

- 日期：2026-11-26
- 范围：`scripts/profile_model_decode.py`、`results/end_to_end/model_decode_profile.txt/.json`、`results/model_decode_profile_run.log`；旁证 `FINAL_REPORT.md`、`reviews/plan_supervisor_init.md`、`DECISIONS.md`。
- 方式：只读；未改源码/数据；本文件唯一写入（追加）。HEAD 实核仍 `94302a8`。

## 1. 逐项核对

| 核对项 | 判定 | 证据 |
|---|---|---|
| torch.profiler 真实采集 | **通过** | `profile_model_decode.py:16` `from torch.profiler import ProfilerActivity, profile`；`:55` `with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof`，`:59` `prof.key_averages().table(sort_by="self_device_time_total", row_limit=25)`，`:64-68` 把 `self_device_time_total/self_cpu_time_total/count` 落 JSON；run log 含 Kineto `profiler_start`/`profiler_stop`（PowerShell 把 stderr 包装成 NativeCommandError，非运行失败）。JSON `top_events` 与 txt 表格逐项一致：`aten::mm` 45099.59us、`gemv2T` 28800.11us、`aten::copy_` 6617.16us、`_fused_recurrent_decode` 5336.81us（192 calls），Self CUDA total 82.223ms、self CPU total 1.486s。是真实 torch profiler 采集，不是推测 |
| fp_fusion=0 | **通过** | `model_decode_profile.json:7` `"fp_fusion": "0"`；脚本 `:73` 从 `os.environ` 读取并记录；运行命令显式设置由 E7/收口阶段沿用（run log 未回显 env，但产物有值，且无 UNSET）；checkpoint SHA 与 manifest 一致（`:3`） |
| 只解码不训练 | **通过** | `:50` `with torch.inference_mode()`；`:51` prefill `gpt._hidden(...)` 在 profiler 之外；`:52-53` 2 步 warmup 解码；`:55-58` 仅在 profiled 区段跑 16 个 `decode_step`（实际产物 `steps=8`，192=8×24 层调用）；无 loss/backward/optimizer/梯度，纯 decode |
| 6.49% 的正确解读（归零上限 ~1.07×） | **通过** | `FINAL_REPORT.md:22` 明确 “`_fused_recurrent_decode` 仅占 self CUDA **6.49%**（5.337/82.223ms）；`aten::mm` 54.85% + GEMM 35.03%；即使完全归零也最多 ~1.07×”；复核：82.223/(82.223−5.337)=1.0694≈1.07×，远低于 1.2×，与 `reviews/plan_supervisor_init.md:522` 的“recurrent 不是主瓶颈、停投正确”一致。未把它写成可达加速 |
| 是否写成新贡献 | **通过** | 结果只有 top-events 表与指纹，无“贡献/创新/加速”字段；`DECISIONS.md:18` 明确 NO-GO、不得宣称系统加速或 NLP 贡献；`FINAL_REPORT.md:22` 定性为“瓶颈定位”。profiling 仅服务于 §9.5 归因，不是新方法 |
| 仍无框架 | **通过** | 脚本头 `:3` “Windows only, standalone model (no serving framework)”；无 nano-vLLM/vLLM/SGLang import；仓库仍无框架集成源码；E2/E8 仍 `PRE_GENERATED_FROZEN_UNUSED`（未因 profiling 解锁） |

## 2. 非阻断提示

1. 本次 profiling 产物 `steps=8`（JSON `:5`）而非 E7 的 16；192 次 fused 调用与 8×24 一致。若要把占比外推到 E7 的 16 步场景，须注明差异或按 16 步重采。
2. `self_cpu_us` 合计约 1.486s 远大于 CUDA 82.223ms，说明 host/算子发射也占显著时间；但本表按 `self_device_time_total` 排序，不能仅凭此表定量拆分 host gap（需 CUDA Graph/时间线另证）。
3. run log 的 `NativeCommandError` 源自 Kineto 的 stderr 包装，非失败；无 Traceback、产物完整。
4. 该数据不是 ncu 全量（无带宽/占用率/停顿），与前面 Triton 元数据 profiling 的定位不同，不应混称“完整 profiler 证据”。

## 3. 结论

**PASS — 仅限瓶颈定位 profiling 的真实性与解读正确性。**

- 六项全部通过：torch.profiler 真采、fp_fusion=0、纯 decode 无训练、6.49% 被正确解读为“归零上限 ~1.07× < 1.2×”、未写成新贡献、仍无框架集成。
- 该证据支持 E7 系统门槛 FAIL 后的 §9.5 结论：recurrent state read 不是主瓶颈，停止堆 tile 与框架适配是正确的收口方向。
- 边界：不得把 ~1.07× 当作可达加速或新贡献；E2/E8、框架、系统加速宣称继续冻结；tokenizer pin 与 logits 级转换误差仍未补。
- 下次复审触发：按 E7 同协议（16 步）重采或跨层时间线证据；若把 6.49%/1.07× 写成系统收益或新算法，判 BLOCK。

## Corrective note (post-commit; does not delete historical audit records)
此前审计记录中把 profiler 的 35.03% 写成 GEMM 属分类错误。原始 model_decode_profile.txt 中该项为 _Z17gemv2T_kernel_val...（cuBLAS GEMV），CUTLASS wmma GEMM kernel 为 11.15%，aten::mm 为 54.85%，_fused_recurrent_decode 为 6.49%。仅来自 length=128、steps=8 的单次 torch.profiler 记录，无逐层 timeline，不能据此断言 MLP 是实际瓶颈；只能支持 recurrent decode 非主瓶颈、归零上限约 1.07×。FINAL_REPORT.md 已按此更正。

---

# 代码审计记录 #21 — Phase 1 T2 实际 diff（基线 7fcba5c6…）

- 日期：2026-11-27；只读；本文件唯一写入。HEAD 实核 `7fcba5c65f7aee09ae7068782db3cbf926443f8f`，与授权基线一致；授权仅 PS §41（T2 code+Smoke，禁止 T3/T4/T5）。
- 对象：`scripts/profile_model_decode.py`、`src/models/triadic_gdn_decode.py`、`scripts/analyze_profile.py`、`tests/test_profile_tool.py`；证据 `results/t2_logic_smoke.log`（3 passed）。

| 核对项 | 判定 | 证据 |
|---|---|---|
| 未改 kernel/math/state 语义 | **通过** | `src/kernels/triadic_decode_fused.py 27C5DC38…`、`triadic_decode_two_pass.py ED255D40…` 与审计 #9/#6 一致、mtime 未变。bridge 唯一新增 `get_state_snapshot()`（`triadic_gdn_decode.py:47-54`）：对 `_STATE` 每条 `S`/`conv_hist` 做 `.detach().clone()` 深拷贝，docstring 明确只读、不改 `_STATE`、不得在计时区调用；调用点 `profile_model_decode.py:81` 在 profiled 区（`:76-79`）及 `torch.cuda.synchronize()`（`:79`）之后。prefill/decode 公式未动（`:80-143` 与审计 #15 一致），`_STATE` 写入仍仅在 `prefill_forward:92` 与 `decode_forward:139-140` |
| 未实施 T3 阶段计时、未跑 benchmark/TPOT/质量 | **通过** | `profile_model_decode.py:105-106` `stage_table: []` 且 `stage_status="unavailable (stage ranges belong to T3, not authorized here)"`；文件头 `:1-6` 明示 scope、无 speedup/benchmark/kernel 改动；产物仅 top events/finite/state_count/peak memory，无 TPOT/PPL/EM/速度比；`results/end_to_end/` 无新 `profile_*` GPU 产物，本轮只有逻辑 smoke |
| trace 回退与 abort 字段符合 §5/§9/§11 | **部分通过（两字段缺失）** | 回退：`trace_status()`（`:42-44`）含 `requested/active/error/nsight`，`:92-96` chrome 失败转 `torch_structured` 且不中止，`nsight="unavailable (not attempted)"`；meta 含 `baseline_commit/mode/length/steps/batch/fp_fusion/instrumented/finite/state_count/peak_memory_mb`（`:97-111`），`state_count=len(snap)` 预期 24（每个 block 一个 `TriadicGDN` 实例）。**缺** `abort_reason`（§11:119）与 `mode_order`（§2:34/§11:119）；correctness sidecar 的 `rel_logits/S_max_abs/conv_hist_max_abs` 属 T3，T2 不涉及 |
| 无 speedup/bootstrap 计算 | **通过** | 四个文件无 `speedup`/`bootstrap`/CI/显著性/`transfer`；`analyze_profile.py:29-30` note “T2 smoke only: no speedup, bootstrap or bottleneck claim”；profile 脚本 `:36` 同述；测试无性能断言 |
| 测试覆盖 mode/smoke/fallback/analyzer | **部分通过（mode 未覆盖）** | `t2_logic_smoke.log` 3 passed 对应 `test_normalize_smoke`（`:9-12`）、`test_trace_fallback`（`:15-20`）、`test_analyzer_empty`（`:23-25`）；无 `--mode`/`MODES`/`set_mode` 合法与非法值的纯逻辑测试。mode 只能在 GPU Smoke 的两次 CLI 中体现，不能替代可复核单测 |

## 必改项（运行 T2 GPU Smoke 前）

1. 在 `profile_mode()` 的 `meta` 补 `abort_reason`（无中止时为 `None`/空串）与 `mode_order`（单次调用记 `[args.mode]`，或由 `analyze_profile.py` 汇总两次调用顺序），满足 §11:119 最小 schema 与 §2:34 交错顺序约定；否则 §9 中止条件无法在产物中自证。
2. `tests/test_profile_tool.py` 增加 mode 纯逻辑用例（至少覆盖 `MODES==("fused","two_pass")`、非法 mode 被 `set_mode` 拒绝），使 mode/smoke/fallback/analyzer 覆盖齐全；重跑 pytest 并保留新 smoke 日志。

## 非阻断提示

- `finite` 取自 warmup 阶段（`:73-74`）logits 而非 profiled 段末位置；smoke 够用，T3 sidecar 应另存末位置 logits（§6:66）。
- `--mode` 默认 `fused` 与原 `profile_model_decode.py` 默认行为一致；`normalize_args` 仅在 `--smoke` 压缩到 L128/S4，符合 §7。
- `get_state_snapshot()` 在 GPU 上深拷贝 24 层 state，关注峰值显存（§12 `>3600MB` 中止）。
- 工作树改动未提交；PS §41.3 第 3 条要求以已提交审批包/审计基线为准，提交时确认 diff 不越出 §10 清单。

## 结论

**需修改（两项必改；其余三项通过）—— 暂不允许运行 T2 GPU Smoke（L128/S4 fused/two_pass）。**

- diff 未触碰 kernel/math/state 语义、未实施 T3 阶段计时、未跑任何性能实验、无 speedup/bootstrap；两项必改仅涉及 schema 字段与纯逻辑测试，修复后复审即可，不需重新设计。
- 允许条件：补 `abort_reason`/`mode_order`、补 mode 单测并重跑逻辑 smoke（新日志），CA 复审 PASS 后按 §7 命令（显式 `fp_fusion=0`、L128/S4、fused/two_pass 各一次）跑 GPU Smoke；Smoke 只验连通/trace/snapshot/有限性，不出性能结论。
- 永久边界不变：NO-GO、系统 FAIL、算子 1.809× 与模型 1.03× 并列、E2/E8 冻结、无框架/CUDA Graph、不宣称 NLP 贡献。
- 下次复审触发：修正后的 diff + 新逻辑 smoke 日志；若发现 T3 阶段计时、benchmark/TPOT 或 kernel 改动，判 BLOCK。

---

# 代码审计记录 #22 — CA #21 两项必改闭环（基线 7fcba5c6…）

- 日期：2026-11-27；只读；本文件唯一写入。HEAD 仍 `7fcba5c65f7aee09ae7068782db3cbf926443f8f`。
- 对象：`scripts/profile_model_decode.py`、`tests/test_profile_tool.py`、`results/t2_logic_smoke_r2.log`；旁证 bridge/kernel hash。

| 必改项 | 判定 | 证据 |
|---|---|---|
| meta 补 `abort_reason` / `mode_order` | **已闭环** | `profile_model_decode.py:35-38` 新增 `validate_mode()`；`:71` 在 `profile_mode()` 入口校验，`:139` 主流程调用；`:140` `mode_order=[args.mode]`，`:109` 写入 meta `mode_order`，`:112` `"abort_reason": None`。字段满足 §11:119 最小 schema 与 §2:34 单模式调用的记录约定 |
| mode 纯逻辑测试覆盖 | **已闭环** | `tests/test_profile_tool.py:9-16` `test_mode_validation`：`validate_mode("fused")=="fused"`、`validate_mode("two_pass")=="two_pass"`、`MODES==("fused","two_pass")`，且 `with pytest.raises(ValueError): validate_mode("reference")`；`t2_logic_smoke_r2.log` 为 `4 passed`（原 3 + 新增 1），mode/smoke/fallback/analyzer 四项覆盖齐全 |

## 无新增越界核对

- **无 T3 阶段计时**：`stage_table` 仍为空、`stage_status="unavailable (stage ranges belong to T3, not authorized here)"`（`:115-116`）。
- **无性能结论**：脚本与 analyzer 仍无 speedup/bootstrap/CI/瓶颈措辞，文件头 `:1-6` 与 `analyze_profile.py:29-30` 限定 T2 smoke；本轮无 benchmark/TPOT/质量产物。
- **无 kernel/math 改动**：`triadic_decode_fused.py 27C5DC38…`、`triadic_decode_two_pass.py ED255D40…` 不变；bridge mtime `03:23:52` 早于本轮修复（profile `03:39:40`、test `03:39:52`），其新增内容仅为审计 #21 已核的只读 `get_state_snapshot()`，无新改动。
- **范围未越出 §10**：本轮只改 profile 工具与测试，未触及模型更新路径、state 语义、E2/E8 或框架。

## 结论

**PASS — CA #21 两项必改闭环，无新增越界。允许运行 §7 的 T2 GPU Smoke。**

- 授权范围：按 `PHASE1_APPROVAL_PACKET.md:76-82` 命令，显式 `TRITON_DEFAULT_FP_FUSION=0`，`--mode fused --length 128 --steps 4 --smoke` 与 `--mode two_pass --length 128 --steps 4 --smoke` 各一次；仅验证工具连通、`--mode` 生效、trace/JSON 生成、snapshot 与输出有限性，**不计算 speedup、不做 bootstrap、不出任何性能结论**。
- 运行前置：短 Smoke 的 RM 可 N/A 但须登记命令/日志与理由（PS §41.3 第 2 条）；跑后须 EA SIGN_OFF 与 PS 再次签字才允许讨论 T3，T3 必须重新审批并启用 RM。
- 永久边界不变：NO-GO、系统 FAIL、算子 1.809× 与模型 1.03× 并列、E2/E8 冻结、Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、无框架/CUDA Graph、不宣称 NLP 贡献。
- 下次复审触发：T2 Smoke 产物（`profile_<mode>_L128*.txt/_stages.json` 等）与 EA/PS 签署；若出现 T3 阶段计时、性能结论或 kernel 改动，判 BLOCK。

---

# 代码审计记录 #23 — T2 GPU Smoke 后复审（基线 7fcba5c6…）

- 日期：2026-11-27；只读；本文件唯一写入。HEAD 仍 `7fcba5c65f7aee09ae7068782db3cbf926443f8f`。
- 证据：`results/t2_smoke_fused.log`、`results/t2_smoke_two_pass.log`、`results/t2_smoke_analyze.log`、`results/end_to_end/profile_t2_summary.json`、`profile_{fused,two_pass}_L128{,_stages}.json/.txt/.trace.json`；旁证 `reviews/rm_t2_smoke.md`。

| 核对项 | 判定 | 证据 |
|---|---|---|
| 实际运行符合 #22 审计对象、无代码 drift | **通过** | 四文件 mtime/sha16：`profile_model_decode.py 4ABA9A34…`（03:39:40）、`test_profile_tool.py 9ED04076…`（03:39:52）、`analyze_profile.py 95677A51…`（03:24:16）、bridge `0B30C057…`（03:23:52），均早于两次 Smoke `03:46:12/03:47:11`；与 #22 审计时一致，无后续改动。两个 kernel hash 仍 `27C5DC38…`/`ED255D40…` |
| Smoke 协议字段 | **通过** | 两份日志 JSON：`mode=fused/two_pass`、`length=128`、`steps=4`、`smoke=true`、`finite=true`、`state_count=24`、`trace_backend=chrome`、`stage_status="unavailable (stage ranges belong to T3, not authorized here)"`；stage JSON 另含 `abort_reason=null`、`trace.active=chrome`、`trace.error=null`、`instrumented=true`、`fp_fusion="0"`、`baseline_commit=7fcba5c6…`、`mode_order=[mode]`、`stage_table` 空。两次 `exit=0` 由主会话给定且 RM 以产物完整/无残留进程佐证（`rm_t2_smoke.md:17,38`），日志本身无 START/END/exit 行（RM `:32` 已标为非阻断缺口，T3 必须按 §12 写全） |
| 无越界（T3/性能/kernel） | **通过** | `stage_table=[]` 且 `stage_status=unavailable`，未实施阶段计时；analyzer 产物 `t2_smoke_analyze.log` 与 `profile_t2_summary.json`（n=2）仅含 mode/length/steps/fp_fusion/instrumented/trace_backend/stage_status/finite/state_count/top_event，note 明确 “T2 smoke only: no speedup, bootstrap or bottleneck claim”；无 speedup/bootstrap/CI/TPOT/PPL 字段；无 benchmark 或质量产物；kernel 未改 |
| 工具连通性与产物 | **通过** | 两份 chrome trace（14.65MB/14.81MB）、两份 `.txt`（op table）、两份 `_stages.json` 齐全；analyzer 成功汇总两行；日志中 Kineto `profiler_start/profiler_stop` 与 PowerShell `NativeCommandError` 是 stderr 包装，非运行失败；`state_count=24` 与 `snapshot_tensors=24` 一致，snapshot 只读getter 生效且有限性成立 |

## 结论

**PASS — T2 Smoke 行为符合 CA #21/#22 审计边界，无越界、无新性能结论。**

- 实际 diff 与 #22 审计对象逐文件一致；两次 Smoke 均按 §7（显式 `fp_fusion=0`、L=128/S=4、fused/two_pass 各一次）运行，只验证工具连通、`--mode`、trace/JSON、snapshot 与有限性。
- 非阻断：日志缺显式 `exit=`/PID 标记（RM 已登记理由，T3 须按 §12 写全）；Kineto stderr 包装非失败；`abort_reason=null` 表示本轮无中止。
- **T3/T4/T5 仍禁止**：T3 最小矩阵（L128/L512×fused/two_pass×S16）需重新审批并按 §12 启用完整 RM，Smoke 的 RM=N/A 不得沿用；T4/T5、任何 benchmark/TPOT/质量全量、bootstrap/CI、kernel/math/state 更新语义改动、框架/E2E8/CUDA Graph 均不在授权内。
- 下一步仅可为：EA SIGN_OFF + PS 再次签字后才允许讨论 T3；永久边界 NO-GO / 系统 FAIL / 算子 1.809× 与模型 1.03× 并列 / E2E8 冻结 / 不宣称 NLP 贡献不变。
- 下次复审触发：EA/PS 签署或 T3 重新审批包；若出现把 Smoke 当性能结论、自行开 T3、或改动 kernel/bridge 更新语义，判 BLOCK。
