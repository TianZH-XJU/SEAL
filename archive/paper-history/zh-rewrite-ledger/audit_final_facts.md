# ACL 系统论文事实核查（最终轮）

- **审阅对象**：`acl-zh/paper-zh.html`（v7，8 页；`paper-zh.pdf` SHA256 `71E84E1486FF0AE07C1E4B5728EC862DF522DA36503432363AA3D8A12C776D7F`）
- **对照材料**：`submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`、`E34_KESTREL_RUNTIME_EVIDENCE.md`、`E36_REAL_REQUEST_EVIDENCE.md`；`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V6.md`；`triadic-gdn-inference/results/phase_iii/` 下 confirmatory / gate / full-state / amortization / real-request JSON；`triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py`、`p8_gdn340m_real_request.py`。
- **结论**：**REVISE**。**无 P0**。主数字、四臂路径、正确性链、捕获语义、请求协议、表 1–4 的数值与单位均已对上；剩余问题集中在 7 个 P1（口径 / 证据范围 / 治理）和若干 P2 文字问题。
- 说明：已修问题（capture “执行/改写状态”、FLA oracle 的 GDN/Kestrel 数值归属、A0–A2“只关闭图捕获”、`TRITON_DEFAULT_FP_FUSION=0`“同一数值路径”等）不再重复。

---

## 0. 六个重点的核对结果

| 重点 | 结果 | 关键证据 |
|---|---|---|
| 四臂定义与内核路径 | **通过** | `p8_gdn340m_four_arm.py:41-46`：A0 `two_pass`+reference conv+eager；A1 `fused`+reference conv+eager；A2 `fused`+fused conv+eager；A3 与 A2 同路径，仅 `use_graph`。A0–A2 均不调用 `capture()`；A2→A3 的 `ARMS` 元组完全相同。A0 是 two-pass Triton，不是朴素 eager（`gdn340m_arena.py:127-135`）。 |
| 主数字 | **通过** | 2.62109 [2.59384, 2.65044] / 2.78156 [2.74816, 2.81729]；A1 1.05646/1.05913；A2 1.12590/1.12692；A3/A2 2.32800 [2.30593, 2.35142] / 2.46829 [2.44307, 2.49522]；中位数 25.9201/24.5283/22.8505/9.9316 与 27.2778/25.9248/24.3172/9.9393；2.60473/2.74466；50/50、5/5、200/200；1,658 MiB；E36 1.007–1.386、1.349；prefill 4.24–4.34/16.89–17.33/33.94–34.12 s；91–99%（仅 N=16，见 P1-2）；0.251–0.304 s；20.6–24.5 ms；CV 0.127–0.146%。 |
| 正确性 | **通过** | 1/50 分歧：GDN A0 seed 20266841；Kestrel A0/A1 seed 20266448。50/50 为 tokens + 17 个 state-chain 摘要 + first-logit SHA（`p8_gdn340m_four_arm.py:214-218`）。5/5 为 GDN 20266902–06、Kestrel 20266502–06，steps 1/2/4/8/16，600 S + 600 C + 25 logits，SHA 全等、rel-L2=0。17 个摘要 = 初始 + 16 步。FLA oracle：GDN 1.83e-6/9.46e-7/5.85e-7；Kestrel 6.26e-7/8.11e-7/5.12e-7，top-1 100%，32 tokens，tolerance 1e-2。 |
| 捕获语义 | **通过（有一处证据范围问题，见 P1-6）** | `capture()` 在 `torch.cuda.graph(g)` 内记录一次 `decode_step`，不执行、不改写 S/C；捕获前后各 `load_cache`。四臂均 3 个基础 + 3 个预热 = 6 个计时前解码步；A3 的捕获前向不计入 6 个预热。 |
| 请求实验协议 | **通过（治理与口径见 P1-1/P1-2/P1-4）** | `p8_gdn340m_real_request.py:118-126`：A2 `fused+conv` eager vs A3 同路径 graph；`run_seq(..., 2, ...)` 每侧 2 次预热；每 cell 一次 `run_seq`；单文本 `PAPER_DRAFT.md`；无 CI。 |
| 表 1–4 与正文 | **数值/单位通过** | 表 1 的几何、SHA、种子、状态池、峰值；表 2 的 4 臂 ms/词元与 5 组比值/CI；表 3 的 1/50、50/50、5/5、200/200；表 4 的 12 个单元均与 JSON/正文一致。仅 P1-7 的舍入写法与 P2 的 SHA 后缀长度需修。 |

---

## 1. P1 剩余问题（按重要性排序）

### P1-1 E36 仍是 §5/表 4/§7 的探索性 finding，治理未完全闭合

- **原文位置**：`paper-zh.html` L160（§5 请求段）、L162–171（表 4）、L179（§7）。
- **证据**：
  - `E36_REAL_REQUEST_EVIDENCE.md:4` 明确写 **“exploratory; not gate-bearing; not a paper claim.”**
  - `reviews/` 中没有以 E36 为对象的 CA/EA/DA/RM/NP 签署；现有 WP7 签署只覆盖 Kestrel runtime（`ca/ea/da/rm/np_phase_iii_wp7_20261209.md`），不覆盖 E36。
  - `PAPER_DRAFT.md` 红线 8 的例外只列 E28/E29/E35；E35 amendment (viii) 允许 “WP6 request-level evidence is reported separately and does not convert the decode ratio into a request-level speedup”，但 E36 是另一次 real-text 请求实验，证据文档本身仍自标 “not a paper claim”。
  - 论文已从摘要和 §6 移除 E36（这点已修），但 §5 仍写 “完整请求只获得 1.007–1.386×”，§7 仍写 “也显示了这一稀释”，表 4 仍放在主结果区；语气是 finding，不是纯边界说明。
- **问题**：不是 gate-bearing claim，但也不是“仅作探索性观察”的干净状态；审稿人若查 E36 状态，会问“为什么一个 not a paper claim 的实验进入结果表和局限段的定量结论”。
- **改法**（二选一）：
  1. **补治理**：给 E36 补 CA/EA/DA/RM/NP 签署，并把 E36 状态改为 “exploratory case study, reported as such”；或
  2. **收紧文字**：在 §5/表 4 caption 明写 “表 4 仅作探索性边界说明，不构成 paper claim；请求数字不用于结论”，并把 §7 的 “也显示了这一稀释” 改为 “与这一稀释一致”。这样与 E35 (viii) 的 “reported separately, does not convert” 完全对齐。

### P1-2 §5 “预填充占请求总时间约 91–99%” 未限定 N=16，表 4 的 N=128 行不成立

- **原文位置**：`paper-zh.html` L160。
- **证据**：
  - N=16：GDN/Kestrel 的 prefill 占比为 90.66–98.76%，写 “约 91–99%” 成立。
  - N=128：L=128 为 **55.05%/55.73%**，L=512 为 **83.04%/83.42%**，L=1024 为 **91.14%/90.91%**；表 4 同时报告 N=128，因此 §5 若不写 N=16，按字面读会覆盖 N=128 行并与这些值冲突。
  - §7 L179 已正确写 “在 N=16 时仍占请求延迟的 91–99%”，说明作者知道该限定；§5 漏了。
- **问题**：口径不明确；按字面读是“所有 N”，而表 4 的 N=128 行只有 55–91%。
- **改法**：把 §5 改为 “在 N=16 的请求中，预填充占请求总时间约 91–99%；N=128 时降至约 55–91%。” 或至少写 “16 个生成词元时，预填充占 91–99%”。

### P1-3 §4 计时边界仍把 `.item()` 写成在计时区间内，与代码和 §3 冲突

- **原文位置**：`paper-zh.html` L107（§4 实验设计）。
- **证据**：`p8_gdn340m_four_arm.py:109-127` 的顺序是：
  ```text
  t0 -> fill_ -> replay/decode -> argmax -> e_ev.record()
  -> torch.cuda.synchronize() -> t1 -> cur = int(nxt.item())
  ```
  `.item()` 在 `t1` 之后调用；计时区间内只有 `torch.cuda.synchronize()`，没有 `.item()` 的 D2H 标量拷贝。§3 L70 已正确写 “每词元仍有一次主机同步在计时区间内，`.item()` 取值在计时结束之后”，§4 却写 “计时区间内包含 … `.item()` 主机同步”，前后不一致。
- **改法**：§4 改为 “计时区间包含 `fill_`、图外 `argmax` 与 `torch.cuda.synchronize()`；`.item()` 在计时结束后调用（其 GPU 工作已由同步完成），不计入 wall time。” 同时把 “图恢复” 改成 “图实例化/加载”，或直接删除，避免与 replay 混淆。

### P1-4 表 4 的 “一次性张量暂存” 实际是首次 prompt H2D + CUDA context 初始化，不是每请求 staging

- **原文位置**：`paper-zh.html` L160、L163（表 4 caption）。
- **证据**：`p8_gdn340m_real_request.py:97-99`：
  ```python
  t0 = time.perf_counter()
  prompt = torch.tensor([ids], dtype=torch.long, device="cuda")
  tensor_ms = (time.perf_counter() - t0) * 1000.0
  ```
  这段在 `load_gdn340m()` **之前**执行，`tensor_ms` 为 577–1294 ms，包含首次 CUDA context 初始化与首次 H2D；它不是 runtime 每请求的 “张量暂存”，也不是常规 staging 成本。把它同时加到 eager/graph 两侧是保守敏感性，不是生产请求的固定开销。
- **问题**：读者会以为运行时每请求要花 0.6–1.3 s 做 tensor staging；这会把 1.349× 的敏感性误读成真实请求成本。
- **改法**：把 “一次性张量暂存” 改为 “首次 prompt H2D / CUDA context 初始化（一次性，约 0.6–1.3 s）”；表 4 caption 的 “加回一次性张量暂存后的值” 改为 “加回一次性首次 H2D/上下文初始化开销后的值”，并注明这不是每请求运行时成本。

### P1-5 §3 “状态池 eager 与原始基于字典的 eager 实现的 logits SHA 完全一致” 只由单 token smoke 支持

- **原文位置**：`paper-zh.html` L68（§3 第一段末）。
- **证据**：
  - `gdn340m_arena_smoke_aligned_20261209_015941.json`：`prompt_len=128`、`token=3429`，只做一个 decode；`dict_eager.logits_sha256 == arena_eager.logits_sha256`，`state_match_vs_dict=true`。
  - `kestrel_arena_smoke_20261209_034611.json`：`token=11599`，同样只做一个 decode，logits/state SHA 相等。
  - `gdn340m_isolation_20261209_020949.json` 的 C2 只比较 logits，且 `state_max_S_rel_l2=null`，note 明确 “State may differ by FP32 conv reduction order”。
  - 没有多 token / 多 seed 的 arena-vs-dict logits 检查。
- **问题**：“完全一致” 是普遍性措辞，但证据只是 WP2 smoke 的两个单 token 点；审稿人若追问 “50 个种子上也一致吗”，没有 artifact。
- **改法**：限定为 “WP2 aligned smoke 在单个词元（GDN 3429 / Kestrel 11599）上给出 dict vs arena 的 logits SHA 相同”；或补一个多 token/多 seed 的 arena-vs-dict logits 检查。不要用 “完全一致” 暗示全种子。

### P1-6 §6 “捕获前后词元输入、logits 输出与每层 S/C 的 data_ptr 逐一相等” 只有 S/C 被实际校验

- **原文位置**：`paper-zh.html` L175（§6 结论）。
- **证据**：
  - `p8_gdn340m_four_arm.py:145` 的 `pointer_stable()` 只检查 `StaticStateArena` 的 24 层 `S`/`conv_hist` 的 `id()` 与 `data_ptr()`；不检查 `static` 词元缓冲或 `gout` logits 张量。
  - `gdn340m_graph_stress_20261209_015906.json` 的 `pointers` 也只记录 layer 0/23 的 `S`/`hist`；没有 token/logits 指针字段。
  - `static` 与 `gout` 在 `run_arm()` 中确实只创建一次、按设计地址固定，但论文写的是 “data_ptr 逐一相等”，这是校验语气；没有任何 JSON/日志记录 token/logits 的前后指针。
- **问题**：结论句比 artifact 多说了 “词元输入、logits 输出”；审稿人可能要求给出证据。
- **改法**：二选一：
  1. 在 `run_arm`/`capture` 输出中补 `static.data_ptr()` 与 `gout.data_ptr()` 的 before/after 记录；
  2. 把句子改为 “每层 S/C 的 data_ptr 保持不变（`pointer_stable`）；词元缓冲与输出张量在捕获时固定，未逐一记录前后指针”。

### P1-7 §5 “1.127×2.468=2.782” 用显示值计算不闭合（精确值才闭合）

- **原文位置**：`paper-zh.html` L128。
- **证据**：
  - 显示值相乘：`1.127 × 2.468 = 2.781436`，按三位小数应写 **2.781**，不是 2.782。
  - 未舍入值相乘：`1.126919... × 2.468290... = 2.781564...`，才舍入到 2.782。
  - 同句的 `1.126 × 2.328 = 2.621328` 舍入到 2.621 没有问题；问题只在第二组。
- **问题**：句子是 “两级比值相乘 … 分解闭合”，用页面上的三位小数验算会得到 2.781，读者会认为分解不闭合。
- **改法**：写成 “1.1269×2.3280≈2.621，1.1269×2.4683≈2.782（按未舍入值相乘；用三位小数显示值会有 0.001 的舍入差）”，或把等号改成 “≈”。

---

## 2. P2 剩余小问题（不影响主结论，建议顺手修）

| 位置 | 问题 | 证据 / 改法 |
|---|---|---|
| §4 L107 | v1–v5 隔离原因写 “预填充错位、顺序/门槛缺陷或并发审计负载”，漏了 v3 的 “pre-finite hardening”。 | `phase_iii_gdn340m_manifest_v4.json` 的 quarantine：v3 为 “v3 pre-finite hardening”；v4 为 “post-freeze gate fix”。建议加 “或有限性检查加固前”，或直接按 manifest 的 5 类写。 |
| §5 L160 | “1.007× 已在单次测量的分辨力边缘” 把单次测量不确定性说成 timer resolution。 | 1.007 是 0.7%，在 34 s 请求上约 240 ms；不是计时器分辨率，而是单次测量无法与 1.0 区分。建议改 “在单次测量下无法与 1.0 区分”。 |
| §5 L160 | “冷启动（含模型加载与图捕获）” 只有 graph cold 含 capture；eager cold 不含。 | `p8_gdn340m_real_request.py:144-147`：`eager_cold_ms` 不含 capture，`graph_cold_ms` 含 capture。建议写 “graph cold 含模型加载与图捕获；eager cold 含模型加载”。 |
| §3 L68 | “约占 1,658 MiB 峰值分配的 1.5%” 未限定确认实验；E36 峰值为 1,681/1,733/1,860 MiB。 | 表 1/表 3 已写 “确认实验峰值”；§3 建议同样写 “确认实验的 1,658 MiB 峰值分配”。 |
| §5 L143 | “每层 S/C 摘要几乎每个种子都不同” 实际是 50/50 全不同。 | `state_chain` 与 A3 比较：A0/A1 均 50/50 不同；建议写 “50/50 不同”。 |
| §4 L103 | “每个运行用固定种子” 实际是每个种子生成一条 128-token prompt，四臂共享。 | 建议 “每个种子” 而不是 “每个运行”。 |
| §4 L105 | “两者是各自稳定的 tile 配置”：仓库只有 fused 的 bv16/w8 vs bv8/w4 微基准，没有 two-pass bv16 对照。 | 建议 “各自固定的 tile 配置；fused 的 bv16/w8 在微基准中优于 bv8/w4，two-pass 未做 bv16 对照”，并保留 “A0→A1 同时改变状态读取次数与 tile 配置” 的披露。 |
| 表 1 L115 | Kestrel SHA 后缀 5 位（`…65f52`），GDN 6 位（`…e41551`），不一致。 | 统一为 6 位或 8 位；纯风格，不影响哈希核对。 |
| §1 L56 | “A1 只融合递推” 与 §4 的 “A0→A1 同时改变 tile 配置” 有轻微张力。 | 建议 “A1 只改变递推内核（并换 tile 配置）”，或保留 “只融合递推” 但在同段加 “tile 配置见 §4”。 |

---

## 3. 结论

- **无 P0**。主数字、四臂因果阶梯、正确性链、捕获语义、请求协议与表 1–4 的数值/单位均与 artifact 一致；未发现需要重跑 confirmatory/gate/full-state/amortization 的事实错误。
- 需要修的是 **7 个 P1**：E36 治理、N=16 的 91–99% 限定、`.item()` 计时边界、tensor staging 标签、arena-vs-dict 单 token 证据范围、token/logits data_ptr 证据、`1.127×2.468` 的舍入写法。
- 这些 P1 主要是**口径与证据范围**，不是主结果错误；修完后可把 verdict 改为 PASS。若保留 P1-6 的 data_ptr 原句，建议补一次 pointer 记录，而不是只改文字。
