# OPT-4 隔离 GEMV/GEMM 权重流 microbench 执行计划 v2（新五角色闭环 #2）

> 授权依据：评审者 2026-11-30 指示顺序（"随后对 OPT-4（GEMV微基准）执行相同操作，然后进行制品打包和ACL差距重新闭合"）+ DA `reviews/da_opt3_verdict.md` **§5** OPT-4 预告（v1 误引 §4，本版更正）。按 §51 先例：EA 签署后加 **PS §52 授权签**方运行矩阵。
> v2 修订（CA `reviews/ca_opt4_plan.md` 五项必修）：①引用改 §5；②**改用真实 checkpoint 权重**（F32 lazy 读 → `.to(torch.bfloat16)`（同 `load_e4_model.py:48` 的加载路径）→ `.cuda()`；checkpoint 全 315 keys 为 F32，不存在"BF16 原样"——转换后与 bytes 表的 2B/entry 口径一致；消除"随机权重配真实值标签"的可撤销攻击面）；③family/shape 表按 author model 实核修正；④裁定量三要素钉死 + 补 DA memcpy 参考带；⑤warmup 条款 + fp_fusion 硬断言 + 拒覆盖 + RM 日志路径沿用。

## 1. 测点（真实 shape，逐 family；权重=真实 checkpoint 张量 lazy 读）

| family | shape（in→out, bias） | 每 step 调用数 | bytes/call（2B/entry 权重） |
|---|---|---|---|
| `qkv_proj` | 1024→3136, bias=False | 24 | 6,422,528 |
| `gate_proj` | 1024→168, bias=False | 24 | 344,064 |
| `gate_out` | 128→1024, **bias=True** | 24 | 262,144+2,048 |
| `o_proj` | 1024→1024, bias=False | 24 | 2,097,152 |
| `gate_up_proj`（MLP 1/2） | 1024→5632, bias=False | 24 | 11,534,336 |
| `down_proj`（MLP 2/2） | 2816→1024, bias=False | 24 | 5,767,168 |
| `lm_head` | 1024→32000, bias=False | **1** | 65,536,000 |

来源：safetensors 实核（315 keys，前缀 `transformer.h.{i}.attn/mlp.*`、`lm_head.weight`）+ `model.py` L148-180/L214 + `config.json`（H=8, E=4, ffn=2816, gate_rank=128）。层索引钉死：attn family 取 `transformer.h.{i}.attn.{qkv_proj,gate_proj,gate_out,o_proj}`、MLP 取 `transformer.h.{i}.mlp.{gate_up_proj,down_proj}`（i=0..23）、lm_head 取 `lm_head.weight`。每 step 总权重流 ≈ 24×(6,422,528+344,064+262,144+2,097,152+11,534,336+5,767,168)+65,536,000 ≈ **634MB+65.5MB ≈ 700MB/step**（与 roofline 766.1MB/token 的差 ≈ wte embedding 65.5MB + 非投影组件，**修正后 700+65.5(wte)≈765.5MB 与 766.1 干净核对**；如实标注，不做等式宣称）。

## 2. 研究问题与预注册裁定

无 profiler、隔离热循环下，权重流路径的真实执行时间与相对 vendor spec 带宽（~192GB/s，未在本仓实测）的利用率；其占 OPT-3 A/step 的份额是否支持"GPU 级堵塞点=权重流"。

- **裁定量三要素钉死（先于测量）**：①**裁定用逐 family 判定 + 聚合表并列呈现，强标签以聚合 util（Σbytes ÷ Σ真实µs，per-family 加权）为准**；②**裁定基准 = wall 计时**（perf_counter，同步首尾），CUDA Event 双轨只作并列描述，不相加、不替换；③bytes 定义 = 权重 bytes + bias bytes（输入/输出 activation 流不计数——如实声明这是"权重流"口径）。**调用形式钉死**：`torch.nn.functional.linear(x, W, bias=None/bias)`——与模型 `nn.Linear.__call__` 的 aten 路径同构；**输入 x 为 BF16**（与模型 decode 路径一致）、**权重 F32 lazy 读 → `.to(torch.bfloat16)`（同 `load_e4_model.py:48`）→ `.cuda()`**（checkpoint 全 315 keys 为 F32，不存在"BF16 原样"；转换后与 2B/entry bytes 口径一致）、gate_out 的 bias 同路径上 GPU。
- **memcpy 参考带（DA §5 建议）**：并列测一次大块 **D2D** `cudaMemcpy`（≥256MB device→device，torch 张量 `copy_()`；**H2D 走 PCIe 非 DRAM 上限，禁用**）作为设备经验上限参考（描述性，不作 spec 替代）。
- **sanity 锚（预注册，钉到实际存在的量）**：**聚合锚**——Σ(family isolated 真实 µs/call × 每 step 调用数) 应 ≤ E14 G_ub 四 config 常数（73,983-84,891µs/step，CUPTI 膨胀上界）；超上界即异常、触发调查。逐 family 中位对照不可实现（冻结 census 仅 qkv 有 kernel 名拆分，MLP/o/gate/lm_head 无 per-family 核级中位），故**不做逐 family 中位锚**；另输出与 T7 §6 备忘"mlp 核执行 ~45-47% vs span 13% 反差"的**描述性对照表**（mlp family isolated µs/step ÷ A/step vs census 42.5-45.2%——展示 isolated 与 in-situ 的差距，不作裁定）。
- **三分支（聚合 util 端点先写死）**：`util ≥ 0.60` → `WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED`；`0.30 ≤ util < 0.60` → `WEIGHT_STREAM_SUB_ROOFLINE`；`util < 0.30` → `WEIGHT_STREAM_FAR_OFF_ROOFLINE`（张力大→调查不硬解释）。**队列深度预注册**：每 family 热循环 N=200 次单核 launch，pending 队列 ~200 ≪ ~1,024（CUDA 文档默认，未在本仓实测），无 OPT-3 的 run-ahead 问题。

## 3. 代码改动白名单（仅 2 个工具文件）

| 文件 | 改动 |
|---|---|
| `triadic-gdn-inference/scripts/gemv_microbench.py`（新增） | `safetensors` lazy 索引读**真实权重张量**（key 钉死：`transformer.h.{i}.attn.{qkv_proj,gate_proj,gate_out,o_proj}.weight`、`transformer.h.{i}.mlp.{gate_up_proj,down_proj}.weight`、`lm_head.weight`、gate_out 兼取 `.bias`；**全 24 层逐 family 加载**）；F32 读 → `.to(torch.bfloat16)`（同 `load_e4_model.py:48`）→ `.cuda()`；输入 BF16，调用 `torch.nn.functional.linear(x, W, bias)`；**fp_fusion 硬断言 =0**；warmup（每 family 20 reps 逐步 sync）；N=200 热循环无逐步 sync、首尾 sync 的 perf_counter wall + Event 双轨；聚合 sanity 锚（Σ ≤ G_ub 四常数）；D2D memcpy 参考；输出 `results/end_to_end/opt4_<run_id>.json`（**拒覆盖**） |
| `tests/test_profile_tool.py`（追加） | 三分支 classify 端点（0.60/0.30）、bytes/bias 计算、聚合 util 纯函数、份额推断纯函数测试 |

不改 `src/`、kernel、模型、冻结产物；真实权重张量**不落盘、不修改**（只读）。

## 4. 运行矩阵（3 次，exit 直捕；RM 日志沿用 `phase1_profile_rm.log` append-only）

| 顺序 | run_id | 说明 |
|---|---|---|
| 0 | `smoke_opt4` | 单 family（gate_up_proj）N=20，`smoke: true` 不入聚合 |
| 1–2 | `r1_full`/`r2_full` | 全 family N=200，复本 |

- RM：START/END pid+exit 直捕；**冻结 22 项**（21 + `e14_kernel_census.json` 本轮起入列）前后比对；单次 >10min/显存 >3600MiB/OOM/Traceback/输出非有限 中止。

## 5. 审计闭环

CA 方案（本文）→ 实现+逻辑测试 → CA diff → EA 签署 → **PS §52** → smoke → EA smoke 复审 → 2 次全量 → EA 结果（三分支 + util + 与 E14/E15 一致性）→ DA → Plan → E16 + PAPER_DRAFT v0.5 → 提交。

## 6. 红线

隔离 microbench ≠ in-situ（如实声明；in-situ GPU 级占比仍以 E14 census 为结构证据）；真实权重=只读不落盘；wall 为裁定基准、Event 仅描述；bytes=权重+bias 口径声明；192GB/s spec 未实测、memcpy 仅经验参考；无 bootstrap/CI；不宣称 speedup/门槛翻转；单模型/单 GPU；E7/E13/E14/E15 产物与 Gate A 原始行不覆盖；OPT-4 后 artifact 打包与 ACL 差距再闭合为纯 CPU 收尾。
