# CA 方案审查（A 步，修改前）— OPT-4 隔离 GEMV/GEMM 权重流 microbench（新五角色闭环 #2）

- 审查对象：`OPT4_GEMV_MICROBENCH_PLAN.md`（L1-L44）+ 拟新增 `triadic-gdn-inference/scripts/gemv_microbench.py`（scripts/ 20 项实列**无此名** ✓，确为新增）+ `tests/test_profile_tool.py` 追加（现 214 行纯逻辑无 GPU ✓，追加 classify/bytes/聚合测试与既有模式一致）。
- 审查方式：只读取证（read/grep/只读 shell；safetensors header 只读解析）；未运行 GPU、未改任何源码/数据/其他报告；本报告为唯一写入。核对文件：`reviews/da_opt3_verdict.md` §2/§5、`reviews/plan_supervisor_init.md` §51、`reviews/ca_opt3_plan.md`、`reviews/plan_opt3_closure.md`、`BOTTLENECK_HYPOTHESES.md`（H6/E14b）、`results/end_to_end/e14_kernel_census.json`（G_ub/家族份额/roofline 原值）、`results/end_to_end/opt3_L128_fused_r1.json`（`a_step_k16_us`=144,926.75µs 逐位核实，与计划 L8 的 144,927 一致）、`third_party/TriadicLinearAttention/model.py:148-184,214`（七 family 线性层逐行实读）、`src/models/triadic_gdn_decode.py:84-196`（调用路径实读）、`checkpoints/original/config.json` + `model.safetensors` header（key/shape 逐项实读：`transformer.h.0.attn.gate_proj.weight` [168,1024]、`gate_out.weight` [1024,128] + `gate_out.bias` [1024]、`lm_head.weight` [32000,1024]）、`logs/48h/frozen_before_formal.txt`（**21 行实数**）、`results/end_to_end/` 全列（无 `opt4_*` 冲突 ✓）。
- 日期：2026-12-01。**结论：PLAN CHANGES REQUIRED（5 项必修，全部计划文本级；不动代码、不跑 GPU）。**

## 1. 授权链 — 架构成立，授权行引用精度两处失真（必修 1）

- 结构核对 ✓：评审者顺序指令（OPT-3 → OPT-4 → artifact 打包 → ACL 差距再闭合）经 `da_opt3_verdict.md` §2 与 `plan_opt3_closure.md` L41（"逐字引用为唯一授权源"）双源在档；OPT-3 已 CLOSED（`OPT3_DONE_LAUNCH_BOUND_CONFIRMED_JOINT`，RESEARCH_STATUS L198 同步）且 DA §2 钉死 OPT-4 为顺序第 2 位 + 新文件链（ca_opt4_plan → ca_opt4_diff → ea_opt4_signoff → PS §52 → ea_opt4_smoke → ea_opt4_results）✓；计划 §4 闭环含 **PS §52 授权签**，位置 = EA 签署后、smoke 前，镜像 §51 ✓（§51.2 体例条款——范围限定 YES、边界清单、越界自动失效、基线提交在先生效——留作 PS §52 签时核验项，OPT-3 CA 同款非阻塞处置）。
- **必修 1（两处失真）**：① **L3 未逐字引用**——现文为括号内转述，无引号原文、无权威来源标注（"所有者指定闭环监督方"）；DA `da_opt3_verdict.md` 下一任务指针明令"新计划 `OPT4_GEMV_MICROBENCH_PLAN.md`（**L3 逐字引用**评审者顺序指令为唯一授权源）"，OPT-3 CA 必修①先例同款。② **DA 节号错引**——L3 "DA `da_opt3_verdict.md` §4 预告钉死" 与 L4 "核心价值（DA §4）"实指 **§5**（"OPT-4 计划要点预告"）；该裁定 §4 是"偏离裁定：无越权"。授权行自身指针必须精确修正（§4→§5，两处）。
- 无越权项 ✓：未借"严禁等我审批"作授权源（§50.3/§50.4.5 红线保持）；不解禁 T4/T5/T6/框架/E2E8/CUDA Graph；L44 "artifact 打包与 ACL 差距再闭合为纯 CPU 收尾"与评审者顺序一致且不混入本闭环 ✓。

## 2. 随机 vs 真实权重（核心方法论）— 声明基本诚实，但"真实值"标签配随机权重构成可撤销攻击面（必修 2）

### 2.1 值敏感性技术评估（BF16 GEMV）

- **一阶不敏感成立**：GEMV 内层无值依赖控制流（tiling 循环由 shape 决定，分支不随权重值发散）；cuBLAS/aten kernel 选择由 shape+dtype 驱动（E14 top kernel gemv2T/CUTLASS 按形状族出现 ✓）；DRAM 流时序值无关（GDDR6 无值压缩路径）；无 2:4 结构稀疏路径 ⇒ 零权重/稀疏不早退。
- **NaN/Inf**：本仓 checkpoint 已间接验 finite——`results/correctness/conversion_error.json` 315 tensors max_abs=0.01555（若有 NaN/Inf 必传播为 NaN）、E7 logits finite、模型可正常 decode ⇒ 排除。**denormal**：BF16 指数域=FP32（8 bit），denormal 门 <2^-126；真实权重 ~|N(0,0.02)| ⇒ 物理不可达，排除。
- **不可除外的残余——动态功耗/时钟调制**：随机张量与真实权重的位翻转率不同 ⇒ SM 功耗与时钟漂移不同；本 GPU（RTX 3050 Ti Laptop 4GB，census `bandwidth_note` 原文"vendor spec; not measured"）有 E14 r3 时钟 confound 排除先例，该效应量级通常 ~1-3%，但端点 0.60/0.30 附近足以翻支（util 0.59 vs 0.61）。隔离设计无法消除此类效应，只能换真权重消除。
- **定性结论**：L26"形状驱动执行路径性能、如实声明不冒充模型行为测量"在一阶意义上**诚实且已披露，方法论不构成否决**；但 L4 所购结论是"权重流路径的**真实** GPU 执行时间"（DA §5 原文"真实 GPU 执行时间与可达带宽利用率……真实值侧证据"）——随机权重使该标签永久带星号，是 reviewer 的第一攻击点。

### 2.2 成本/收益 — 建议改用真实权重（必修 2）

- **成本（可行，实核）**：per-family 单层 lazy 读（`safetensors.safe_open`，header 已实核 key：`transformer.h.{i}.attn.{qkv_proj,gate_proj,gate_out,o_proj}.weight`、`transformer.h.{i}.mlp.{gate_up_proj,down_proj}.weight`、`lm_head.weight`）共 7 张量 ≈183MB F32 读 + `.to(torch.bfloat16)`（与 `load_e4_model.py:48` 转换路径一致）≈ CPU 数秒、GPU 零成本；"不加载全部权重、不落盘"仍成立（1532MB 中仅读 ~183MB）。
- **收益**：一次消除 §2.1 全部残余质疑（功耗/时钟、分布、稀疏、denormal/NaN）；L36 finite 检查从近空洞（随机权重）变为真实护栏（cast 后逐 family `isfinite`）；白名单不变（仍 2 文件、checkpoint 只读）。
- **必修 2**：L23 白名单行改"按 family 索引 lazy 读真实单层权重（F32→BF16，转换路径同 load_e4_model）+ 输出 `weights_source` 字段（file/key/layer/dtype path）"，层索引预注册钉死（如 layer 0；同形层任取等价，写明即可）；L26 披露句同步改写（真实权重单层取样、值域仍不涉模型输出正确性如实声明）；L36 finite 检查对象改为 cast 后真实权重张量。

## 3. family/shape 表与 author model 三处不符（必修 3）

author `model.py:148-157,179-184,214` + config + safetensors header 实读，计划 L11 有两处错误一处不完整：

| family | 计划 L11 | 实际（实核） | 差异 |
|---|---|---|---|
| qkv_proj | 1024→3136 ✓ | `nn.Linear(1024,3136,bias=False)`（3·1024+2·32） | 无 |
| gate_proj | "rank 相关" | 1024→**168**（H·E 32+H 8+gate_rank 128），bias=False | 不完整（168 定值可写死） |
| gate_out | **缺失** | 128→1024，**bias=True**（全模型唯一带 bias 线性层，header 实核 weight[1024,128]+bias[1024]） | 缺 family（纳入或显式排除+理由） |
| o_proj | 1024→1024 ✓ | bias=False | 无 |
| MLP "fc1" | "1024→**2816**" **错** | `gate_up_proj` 1024→**5632**（2×2816 融合 SwiGLU），bias=False | bytes 2× 差 + in-situ dispatch 不同（in-situ 为单枚 5632 GEMV 后 chunk/silu/mul；按两枚 2816 GEMV 测既错 bytes 又错 kernel 选择） |
| MLP "fc2" | 2816→1024 ✓ | `down_proj` bias=False | 无 |
| lm_head | 1024→32000 ✓ | bias=False，**1 次/step**（`decode_step` 末单次） | 调用数见下 |

- **调用形式钉死**（L11 补一句）：`F.linear(x, W, bias=family 实际 bias)`——模型侧 `self.qkv_proj(x)` 等 nn.Linear.__call__ → F.linear → aten::linear（`triadic_gdn_decode.py:95,133` 及 author `model.py:162-184,287` 实读），microbench 用 `F.linear` **同 aten::linear dispatch** ✓；六大主 family 均 bias=False ⇒ bias=None 同路径；gate_out 若纳入须带 bias。输入**全部 BF16**（decode 路径实测：GatedRMSNorm 返回 `y.to(x.dtype)`、ln_1/ln_2/lm_head 输入均 BF16）——L8 "FP32/BF16 输入按模型实际路径"的含糊表述应收窄为"全 BF16"。
- **L17 份额公式错误（必修）**：`× 每 step 调用数 24` 对 lm_head 误乘 24（单步 1 次；65.5MB 为单枚最大 GEMV，24× 高估份额）——改为**逐 family 调用数**（六 per-layer family=24，lm_head=1）；并把 Σ(family bytes×calls)（≈700MB/step 量级）与 census `weight_mb_per_token`=730.6MB / 全模型 383,053,590×2B=766.1MB 的差异**如实披露**（描述性，不裁定——census 口径为 E14 冻结产物，不为 microbench 重算）。

## 4. 三分支端点与裁定量 — 端点合格，裁定量三要素未钉死 + DA §5 建议项被静默丢弃（必修 4）

- 端点 0.60/0.30 预注册 ✓ 先写死 ✓ 开闭归属无歧义 ✓ 三支物理可达 ✓（in-situ 家族有效带宽按 census 中位换算仅 ~12-13GB/s——qkv 24×538.7µs≈12.9ms/154MB、MLP 42.9%×73,983µs≈31.7ms/415MB，CUPTI 膨胀上界语义；隔离预期可达 ~50-150GB/s ⇒ 聚合 util 大概率落 0.26-0.78，三支均可能着陆，**非 OPT-3 式解析不可达**）；spec 分母标注 ✓（L8/L13/L42 三处 "vendor spec 未实测"，与 census `bandwidth_note`、H6/E14b "写死数据来源不引入未测参数"先例一致）；wall/event 双轨"分开报告不相加" ✓（L12）。
- **裁定量未钉死（预注册漏洞，OPT-3 必修⑤"裁定基准 K 未钉死"同病）**：L13 "bandwidth utilization = 实测吞吐 ÷ 192GB/s spec" 未写明 (a) **逐 family 还是聚合**裁定（逐 family 读法下 gate_proj/gate_out 等微小 family 必然 FAR_OFF 噪声）；(b) **时间基**——wall 含主机发射（host-bound 小 family 下 wall≫event，util 失真）；(c) **bytes 定义**（仅权重流 vs 权重+输入+输出）。三项留给实现/EA 事后选择即事后裁量空间。**钉死建议**：主裁定 = bytes 加权聚合利用率 Σ(bytes×calls)/Σ(µs_event×calls) ÷ 192GB/s spec，端点 0.60/0.30 作用于此；时间基 = CUDA event（隔离 GPU 执行语义）；bytes = 权重字节（weight-stream 语义，定义披露）；逐 family util/分支 = 描述性表。
- **DA §5 建议项被静默丢弃**：`da_opt3_verdict.md` §5 明文"**建议加 memcpy/triad 参考实测**，防'厂商理论峰值'单一分母，H6 注记先例"——计划未采纳也未声明理由。必修补**描述性** D2D memcpy 参考（≥256MB buffer，同双轨计时），与 spec-util 并列报告；**裁定端点仍钉死在 spec 分母**（禁事后换分母迁移端点，H6/E14b 先例保持）。
- **预注册 family 级 sanity 锚**：isolated µs/call ≤ census 同家族 in-situ 中位 µs/call（CUPTI 膨胀 + 干扰单向性 ⇒ 预期成立；违例 → 调查不硬解释）——同时兑现 `T7_CLOSURE_MATERIAL.md` §6 OPT-4 行登记的"**含 mlp 反差复核**"交付（isolated vs in-situ 逐 family 对照表），当前计划未提此项。

## 5. 混淆因素 — warmup 条款完全缺失（必修 5 之一），其余成立/预注册补写

- **首 rep init/JIT 污染——计划无 warmup 条款（必修）**：L12 仅"N=200 reps 热循环 + 前后 sync"；cuBLAS 首调 handle/workspace 初始化与逐 shape heuristic 选择可 ms 级（先例：E7 warmup 2 步、OPT-3 warmup 4 步、benchmark manifest warmup=50/repeat=300）；qkv 级 family 200 reps 的 GPU 总时间仅 ~10-60ms ⇒ 首调污染可达两位数 %，对小 family 是系统性偏置。必修：逐 family 计时外 **warmup reps（≥25-50，wall/event 双轨均排除）** + family 间 sync/settle。
- **队列深度 ✓（预注册补一句）**：单 family 单核 launch/rep，200 reps ~200-400 pending ≪ ~1,024 经典上限（"未在本仓实测"标注沿用 OPT-3 F3 先例），稳态吞吐不受影响——须写入计划（OPT-3 必修⑤同款，当前缺失）。
- **LM head 时长 ✓ 安全**：65.5MB/调用（32000×1024×2B），隔离即使低至 ~20GB/s ≈3.3ms×200+warmup ≈ 0.7s；全 7 family + memcpy 参考单 run 估 <5min ≪ 10min 中止阈 ✓（计划 N=200 量级全部安全）。
- **fp_fusion/拒覆盖/RM 日志路径（必修补齐）**：microbench 路径无 Triton kernel（建议实现不 import 桥接/FLA，仅 config+safetensors+F.linear，隔离更干净且免任何 state 污染）；但 DA opt3 §5 "协议要素沿用"明列 **fp_fusion=0 硬断言** + 拒覆盖——L23 仅"记录 fp_fusion"未写硬断言（abort if unset），L36 未写 RM 日志路径与 append-only 模式（OPT-3 `phase1_profile_rm.log` append-only 且 Gate A 原始行保留先例，或另立 `opt4_rm.log` 登记，二选一写死）。

## 6. 白名单/红线/冻结清单 — PASS

- 恰 2 文件 ✓（scripts/ 实列无 gemv_microbench.py；tests/test_profile_tool.py 纯逻辑追加）；不改 src/kernel/模型/冻结产物 ✓；`opt4_*` 新文件、run_id 唯一、`results/end_to_end/` 实列零冲突 ✓；smoke `smoke:true` 不入聚合 ✓（OPT-3 先例）；隔离≠in-situ、随机/真实权重定性声明、无 bootstrap/CI、不宣称 speedup/门槛翻转、192GB/s spec 未实测标注、单模型/单 GPU、E7/E13/E14/E15 产物不覆盖、打包/差距闭合为纯 CPU 收尾 ✓（L42 全列）。
- **冻结清单 21→22 正确执行 ✓**：`logs/48h/frozen_before_formal.txt` 实数 **21 行**、`e14_kernel_census.json` **不在其中**（OPT-3 轮已知缺口，EA 披露② + DA §3 建议本轮纳入），计划 L36 "→22 项"与 DA 建议逐字一致 ✓。
- RM 中止条件（pid/exit 直捕、>10min/3600MiB/OOM/Traceback、append-only、finite）镜像 §48.3/§51 ✓（缺日志路径一项已入必修 5）。

## 必修清单（均计划文本级，不动代码、不跑 GPU；修毕 CA 快速复核后放行实现+纯逻辑测试）

1. **授权行修正**（L3/L4）：评审者顺序指令加引号**逐字引用** + 权威来源标注（所有者指定闭环监督方）+ 日期；DA 引用 §4→**§5**（L3、L4 两处）。
2. **改用真实单层权重**（L23/L26/L36）：per-family lazy safetensors 读（key 清单如 §2.2）+ F32→BF16（同 load_e4_model 转换）+ 层索引预注册 + `weights_source` 字段 + cast 后逐 family finite 真护栏；"不加载全部权重、不落盘"语义保持。
3. **family/shape 表对齐 author model**（L11/L17）：`gate_up_proj` 1024→**5632**（非 "fc1 1024→2816"）、`gate_proj` 1024→**168**、补 `gate_out` 128→1024(bias=True) 或显式排除+理由；`F.linear(x,W,bias)` 调用形式与逐 family 实际 bias 钉死；输入收窄为全 BF16；L17 改**逐 family 调用数**（六 per-layer=24、lm_head=1）替换统一 ×24，并披露与 census 730.6MB/全模型 766.1MB 的字节核算差异（描述性）。
4. **裁定量钉死**（L13-L17）：主裁定 = bytes 加权聚合 util（**event 时间基**、权重 bytes 定义披露）作用 0.60/0.30 端点；逐 family 表描述性；补 DA §5 memcpy 可达带宽**描述性**参考（端点仍钉 spec 分母，禁换分母迁移）；预注册 isolated ≤ census in-situ 中位 sanity 锚 + T7 §6 "mlp 反差复核"对照表。
5. **协议要素补齐**（L12/L36）：逐 family warmup reps（计时外，双轨均排除）+ family 间 sync/settle；队列 ~200-400≪~1,024（"未在本仓实测"标注）一句预注册；fp_fusion=0 loader **硬断言** + 拒覆盖 + RM 日志路径与 append-only 二选一写死。

## 非阻塞提示（实现/diff/落账阶段核对）

- 输出字段建议补 `git_dirty`、`warmup_reps`、`weights_source`、`time_basis`、`bytes_definition`；`opt4_*` 字段落账时登记 `DATA_CONTRACT_FIELDS.md`（文档层，不违 2 文件代码白名单，OPT-3 先例）。
- PS §52 签时按 §51.2 体例核验（范围限定/边界清单/越界自动失效/基线提交在先生效）+ 评审者指令权威来源引用原文（OPT-3 PS §51 签同款核验项）。
- RM 记录 GPU 时钟/温度（E14 r3 时钟 confound 排除先例）；r1/r2 复本间漂移与执行窗描述性披露（OPT-3 两窗执行披露先例）。
- 建议实现不 import 桥接/FLA（config+safetensors+F.linear 即可），隔离声明更干净、免 stage-marker 依赖。

## 结论

**PLAN CHANGES REQUIRED** — 授权链架构（评审者顺序 + DA 预告 + PS §52 前置镜像 §51）、三分支端点预注册与可达性、spec 分母诚实标注、wall/event 双轨、白名单（恰 2 文件/不覆盖/默认不变）、冻结清单 21→22、红线框架全部合格；但**授权行引用精度**（转述非逐字 + DA 节号错引）、**随机权重 vs"真实值"标签的方法论攻击面**（功耗/时钟残余不可除外，真实单层 lazy 读成本仅 ~183MB/数秒）、**family/shape 表与 author model 不符**（MLP fc1 形状错 2× bytes、gate_proj 不完整、gate_out 缺失、lm_head 调用数误乘 24）、**裁定量三要素未钉死且静默丢弃 DA §5 memcpy 参考建议**、**warmup 完全缺失 + fp_fusion 硬断言/拒覆盖/RM 日志路径未沿用**——五项必修先行修订计划文本。修毕经 CA 快速复核即可放行实现+纯逻辑测试。

报告路径：`reviews/ca_opt4_plan.md`（本报告为本次审查唯一写入）。

---

# 复审（B 步）— v2 五项必修闭环核验（2026-12-01，只读，未跑 GPU，唯一写入为本追加节）

复审对象：修订版 `OPT4_GEMV_MICROBENCH_PLAN.md` v2（L1-L53，就地更新）。核对基准：本报告 A 步必修 1-5；事实锚：`model.safetensors` header（key 逐项实核）、author `model.py:148-157,179-184,214`、`opt3_L128_fused_r1.json`（`a_step_k16_us`=144,926.75µs）、`logs/48h/frozen_before_formal.txt`（21 行实数）。

| 必修 | v2 核验 | 判定 |
|---|---|---|
| ① 授权行 | L3 引号**逐字引用** + 日期 ✓；DA 引用改 **§5** 且自记"v1 误引 §4，本版更正" ✓；PS §52 位置不变（EA 签后、smoke 前）✓ | **闭环 ✓**（权威来源标注按 OPT-3 先例留 PS §52 签时核验，非阻塞） |
| ② 真实权重 | L4/L6/L33/L36：lazy 真实张量、~183MB 量级、只读不落盘、gate_out 兼取 bias ✓ | **实质闭环**，残留 (A)：L33 key 前缀 `blocks.N.<proj>.weight` 与 safetensors header 实核**不符**（实为 `transformer.h.{i}.attn.{qkv_proj,gate_proj,gate_out,o_proj}.weight`、`transformer.h.{i}.mlp.{gate_up_proj,down_proj}.weight`、`lm_head.weight`），且**层索引未钉死**（~183MB 语义=单层；须一句写死如 layer 0） |
| ③ family 表 | L8-16 七 family 形状/调用数/bytes **逐项算术复核全对**（3136×1024×2=6,422,528 ✓、168→344,064 ✓、gate_out 262,144+2,048 ✓、5632→11,534,336 ✓、2816→5,767,168 ✓、lm_head 调用数 **1** ✓）；L18 来源行 model.py/config 引用正确 | **实质闭环**，残留 (B)：**调用形式未钉死**——A 步必修③明列"`F.linear(x,W,bias)` 同 aten::linear dispatch"，v2 静默丢失；须一句补：`F.linear(x, W, bias=表列 bias)` + 输入全 BF16 `(1,in_features)` + F32→BF16 cast 同 `load_e4_model.py:48` 转换路径 |
| ④ 裁定量 | L24 三要素钉死 ✓：强标签=聚合 util（Σbytes÷Σµs per-family 加权）、**wall 为裁定基准**（保守方向：host 开销只会压低 util、强标签更难挣得——与 A 步建议 event 不同但属合法钉死，event 降为并列描述不相加不替换 ✓）、bytes=权重+bias 且 activation 流不计已声明 ✓；L26 memcpy 参考带补入 ✓ | **实质闭环**，残留 (C)：L26 "**D2D 或 H2D**"须钉死 **D2D**——H2D 走 PCIe、非 DRAM 经验上限，留该选项会使参考带失真；残留 (D)：L18 算术滑误——24×26,427,392B=634,257,408B≈**634MB**（非 653MB）、合计≈**700MB/step**（非 719MB）；修正后可写干净核对 700+65.5（wte）≈765.5≈766.1MB（现"表观差"句被滑误数字失真，且 wte 非 GEMV family 属正当排除项） |
| ⑤ 协议要素 | L33 warmup 20 reps/family **逐步 sync** ✓（先例 E7=2/OPT-3=4，20 充分）、fp_fusion 硬断言 ✓、拒覆盖 ✓、L38 RM 日志沿用 `phase1_profile_rm.log` append-only ✓ | **实质闭环**，残留 (E)：队列 ~200-400 pending ≪ ~1,024（"未在本仓实测"标注）一句预注册被 v1→v2 静默丢弃（OPT-3 必修⑤先例）；残留 (F)：isolated ≤ census in-situ 中位 sanity 锚 + T7 §6 登记"含 **mlp 反差复核**"对照表，现仅由 L49"与 E14/E15 一致性"含糊覆盖，须一句显式化（违例→调查不硬解释） |

另核 ✓：L45 冻结 **22 项**（21 实数 + `e14_kernel_census.json` 入列）执行正确；L27 份额公式改逐 family 调用数且 144,927µs 与 opt3 JSON 逐位一致；L53 红线（wall 裁定/Event 描述、bytes 口径、spec 未实测、隔离≠in-situ、不覆盖 E7/E13/E14/E15/Gate A）全部钉死；smoke 改 `gate_up_proj` N=20 ✓（最大 per-layer family，路径验证更佳）。

## 复审结论

**PLAN CHANGES REQUIRED（仅剩一句话级钉死 6 处：(A) key 前缀+层索引、(B) F.linear 调用形式+输入 BF16+cast 路径、(C) memcpy 钉死 D2D、(D) L18 数字 653→634/719→700、(E) 队列句预注册、(F) sanity 锚+mlp 反差复核显式化）** — 五项必修头部全部实质闭环：真实权重 lazy 读、family 表逐字节算术全对、聚合裁定 + wall 保守基准 + bytes 口径钉死、memcpy 参考带、warmup/硬断言/拒覆盖/RM 日志、授权逐字引用 + §5 更正、冻结 22 项。残留均为一句话文本修订，不动代码、不跑 GPU；其中 (A) 为 key 事实错误、(B)/(C) 触及测量效度主张（dispatch 同路径与参考带语义），不得省略。修毕无需重走完整 A 步，CA 快速确认即可放行实现+纯逻辑测试（OPT-3 B/C 步同款先例）。

报告路径：`reviews/ca_opt4_plan.md`（复审追加节）。

---

# 终审（C 步）— v3 六处一句话级必修 (A)-(F) 闭环判定（2026-12-01，只读，未跑 GPU，唯一写入为本追加节）

对象：`OPT4_GEMV_MICROBENCH_PLAN.md` v3 就地更新（L18/L24/L25/L26/L27/L33）。事实锚：`model.safetensors` header（逐张量 `"dtype":"F32"` 实核）、`results/end_to_end/e14_kernel_census.json` **全文重读**（configs + traces + top_kernels 结构逐项）、`opt3_L128_fused_r1.json`、`frozen_before_formal.txt` 21 行。逐项：

| 项 | 核验 | 判定 |
|---|---|---|
| (A) key + 层索引 | L18 key 钉死 `transformer.h.{i}.attn.{qkv_proj,gate_proj,gate_out,o_proj}.weight`、`transformer.h.{i}.mlp.{gate_up_proj,down_proj}.weight`、`lm_head.weight`——与 safetensors header 实核逐项一致 ✓；L33 同步 ✓；层索引钉为 **i=0..23**（全 24 层逐张量）。方法论可行：per-family µs = 24 张真实张量均值，聚合 util 因 bytes 抵消不变；~1.4GB F32 读 + 逐张量上 GPU 释放，时长/显存仍远低于 10min/3600MiB 阈 ✓ | **实质闭环**，残留 (A*)：L4 头注仍写"lazy **单层**读，~183MB/数秒"——与 L18/L33 的 i=0..23 直接矛盾（陈旧句未同步；"不加载全部权重"旧语义已被 24 层读实质取代，应如实改写而非留旧文） |
| (B) 调用形式/dtype | L24/L33：`torch.nn.functional.linear(x, W, bias)` 与模型 `nn.Linear.__call__` 的 aten 路径同构 ✓；输入 x BF16 ✓；gate_out bias 上 GPU ✓ | **未闭环**，残留 (B*)：L24/L33 "**权重 BF16 原样（不 cast**，从 checkpoint lazy 读后 `.cuda()`）"与事实矛盾——checkpoint 315 张量**全 F32**（safetensors header `"dtype":"F32"` 实核、PS §22.2"315 tensors 全 F32"、`conversion_error.json` 即 F32→BF16 转换误差检查，三证）；F32 权重配 BF16 输入字面实现即 aten dtype 报错，配 F32 输入则实际 bytes 2× 于表列（2B/entry）且 dispatch 与模型 BF16 decode 路径不同。**一句话修正**：F32 lazy 读 → `.to(torch.bfloat16)`（同 `load_e4_model.py:48` 转换路径）→ `.cuda()`，gate_out bias 同 cast（"同 BF16 上 GPU"句已隐含 cast，与"不 cast"自相矛盾须一并消解） |
| (C) memcpy | L25 钉死 **D2D**（≥256MB、torch `copy_()`）、"H2D 走 PCIe 非 DRAM 上限，**禁用**" ✓ | **闭环 ✓** |
| (D) 算术 | L18：24×26,427,392B=634,257,408B ≈ **634MB** 复算一致 ✓；634+65.5≈**700MB/step** ✓；700+65.5(wte)≈765.5 与 766.1 **干净核对** + "不做等式宣称" ✓ | **闭环 ✓** |
| (E) 队列句 | L27：pending ~200 ≪ ~1,024（"未在本仓实测"标注）+ "无 OPT-3 的 run-ahead 问题" ✓（24 层逐张量结构下每轮 pending 仍 ~200 ✓） | **闭环 ✓** |
| (F) sanity 锚 + mlp 反差表 | L26：锚方向（isolated ≤ CUPTI 膨胀）、违例→调查不硬解释 ✓；mlp 反差对照表 + census 42.5-45.2% + T7 §6 引用 ✓ | **未闭环**，残留 (F*)：锚引用量"对应 stage 内**该 family 核**的 CUPTI 中位时长"在冻结 census JSON 中**仅 qkv 存在**（qkv_projection 为单核/层 stage，中位 337-740µs 实有）；MLP/o_proj/gate/lm_head **无 per-family 拆分**——census 只有 stage 混合中位（MLP 15-16µs 系 7 核/层混合中位、非 GEMV 本核；lm_head 在 unattributed）与 top_kernels 聚合 exec_us/count。按 stage 中位字面实现则 MLP（isolated 预期 10²µs 量级 vs 中位 16µs）**每次必假阳性触发**（OPT-3 B 步 (B) 护栏语义同病）。**一句话修正（二选一）**：①family 级钉到存在的量——qkv 用 stage 中位、gate_up/down 用 top_kernels CUTLASS 均值（exec_us÷count，r1 fused 351/198µs 量级）、其余 family 标 N/A+理由；②（推荐，更简）改**聚合锚**：Σ(family isolated µs×调用数) ≤ config-matched **G_ub 四常数**（73,983/75,903/84,891/76,706µs，`kernel_sum_us_per_step_mean` 已在冻结 census、DA 已逐值核验）——语义健全、免 per-family 拆分 |

## 终审结论

**PLAN CHANGES REQUIRED（仅剩 3 处一句话级：(A*) L4 陈旧句同步、(B*) dtype 路径短语、(F*) sanity 锚钉到存在的量）** — (C)(D)(E) 全闭环；(A) 实质闭环仅余头注陈旧句；(B)(F) 文本存在但各含一处硬伤："不 cast"对全 F32 checkpoint 为**字面执行阻断级**（不可能得 BF16 权重，且与 2B/entry bytes 表自相矛盾）；per-family 中位对 5/7 family **不存在于冻结产物**、stage 中位字面实现为**必假阳性护栏**。三处均一句话修订（不动代码、不跑 GPU），修毕 CA 快速确认即 **PLAN PASS** 放行实现+纯逻辑测试（OPT-3 C 步同款先例），无需重走 A/B 步。

报告路径：`reviews/ca_opt4_plan.md`（终审追加节）。

---

# 快速确认（D 步）— 最后 3 处一句话级 (A*)(F*)(B*) 闭环判定（2026-12-01，只读，未跑 GPU，唯一写入为本追加节）

对象：`OPT4_GEMV_MICROBENCH_PLAN.md` v4 就地更新（L4/L26/L33 等）。逐项：

| 项 | 核验 | 判定 |
|---|---|---|
| (A*) L4 陈旧句 | L4 "单层读 ~183MB" 已删、改写为 F32→BF16 路径说明 ✓；L33 "**全 24 层逐 family 加载**" 与 L18 "i=0..23" 一致 ✓；全文档无残留 "单层/~183MB" | **闭环 ✓** |
| (F*) sanity 锚 | L26 改**聚合锚**：Σ(family isolated µs/call × 每 step 调用数) ≤ E14 **G_ub 四 config 常数**（73,983-84,891µs/step，与 census `kernel_sum_us_per_step_mean` 逐值一致 ✓）；逐 family 中位锚**明示不可实现 + 原因**（冻结 census 仅 qkv 有 kernel 名拆分——与 CA 终审核实一致 ✓）；mlp 反差对照表保留且标"描述性、不作裁定" ✓；L33 同步 ✓ | **闭环 ✓**（非阻塞注：聚合锚比较形式宜写死"≤ 每一常数（以最小 73,983µs 为判）"；现文自然读法已保守、且锚仅触发调查不入裁定，不构成必修） |
| (B*) dtype 路径 | L4 ✓（"F32 lazy 读 → `.to(torch.bfloat16)`（同 `load_e4_model.py:48` 的加载路径）→ `.cuda()`；checkpoint 全 315 keys 为 F32，**不存在'BF16 原样'**——转换后与 bytes 表 2B/entry 口径一致"）；L33 ✓（同路径写死） | **未闭环——剩 1 处半句话级**：**L24 仍保留陈旧括注"权重 BF16 原样（不 cast，从 checkpoint lazy 读后 `.cuda()`；gate_out 的 bias 同 BF16 上 GPU）"**——与 L4 "不存在'BF16 原样'"、与 L33 cast 路径在**同一文档内直接矛盾**，且恰位于"裁定量三要素钉死"这一 EA/PS §52 签署锚定段。修法：将该括注替换为 L33 同款（"权重 F32 读 → `.to(torch.bfloat16)`（同 `load_e4_model.py:48`）→ `.cuda()`，gate_out bias 同 cast"）或径直引用 L33 |

## 快速确认结论

**PLAN CHANGES REQUIRED（仅剩 1 处半句话级：L24 陈旧 "不 cast" 括注未删）** — (A*)(F*) 闭环 ✓；(B*) 的两处新路径（L4/L33）正确且与 bytes 表、模型 BF16 decode 路径一致，但 C 步点名的两个位置之一（L24）未同步，造成同文档 "cast（L4/L33）vs 不 cast（L24）" 的 dtype 语义自相矛盾——签署方不应在含矛盾语义的"钉死"段上签认。删除/替换该半句后即 **PLAN PASS**，无需再走任何审查轮；CA 下次接触（diff 审查）直接按 PASS 基线执行，实现须以 L33 cast 路径为准。

报告路径：`reviews/ca_opt4_plan.md`（快速确认追加节）。
