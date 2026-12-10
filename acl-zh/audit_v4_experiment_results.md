# ACL-zh v4 实验与结果审稿报告

**日期**：2026-12-10  
**角色**：ACL 实验设计与结果分析审稿（只读；未改动论文）  
**对象**：`acl-zh/paper-zh.html` §4、§5、表 1–4（v4 稿，8 页）  
**对照**：`research/ACL_100_WRITING_STYLE.md`；`submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`、`E34_KESTREL_RUNTIME_EVIDENCE.md`、`E36_REAL_REQUEST_EVIDENCE.md`；`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V6.md`；`triadic-gdn-inference/results/phase_iii/` 下 confirmatory / gate / full-state / amortization JSON；`triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py`、`p8_gdn340m_isolation.py`、`p8_gdn340m_real_request.py`。

**结论：REVISE**。  
主数字是干净的：2.621/2.782、A1 1.056/1.059、A2 1.126/1.127、A3/A2 2.328/2.468、50/50、5/5、200/200、1,658 MiB、2.605/2.745、E36 1.007–1.386、1.349、prefill 4.2–4.3/16.9–17.3/33.9–34.1 s、0.25–0.30 s、20–25 ms、CV 0.13–0.15% 全部可复核。问题不在数字本身，而在 **3 个 P0 事实/因果描述错误** 和 **8 个 P1 事实/口径问题**；其中两个 P0（capture 机制、Kestrel oracle 数字）会被审稿人直接拿 artifact 对出来。

---

## 0. 总评

这一版的骨架是对的，而且比 v3 明显更接近 ACL 的“因果链”写法：

- §5 第 1 段（主结果）先给主结果和绝对 TPOT，再解释“中位数之比 vs 配对几何平均”，避免了绝对量/比值混淆；
- §5 第 2 段（四臂分解）用 A1/A2 的 1.06–1.13× 排除 kernel-only，并把 A2→A3 单独拆成 2.328/2.468，正是 style guide §5/§9.4 要的因果证据；
- §5 第 3 段（正确性）把 50/50 摘要检查与 5/5 全张量检查分开，并明确“状态链是 17 个摘要，不是全张量”，这是正确且必要的；
- §5 第 4 段（跨 checkpoint）明确两个 checkpoint 同家族、不平均、不做架构级泛化；
- §5 第 5 段（E36）明确 E36 是 A2 vs A3、单文本、n=1/cell、无 CI，并承担“prefill 是下一个瓶颈”的叙事功能。

但 §5 第 2 段（四臂分解）的因果句里仍有一句会毁掉整个四臂分解；§4/§5 对 CUDA Graph capture 的机制描述与代码相反；FLA oracle 的 state/conv 数字把 GDN 的值写成了两个模型的共同值。这些必须修。§3 的 state SHA 声明本身有 aligned smoke artifact 支持（`state_match_vs_dict=true`），只需要把证据来源写清，不要让读者误以为它依赖 C2（见 P2-15）。

---

## 1. P0 事实错误（先修）

### P0-1 §3 第 74 行、§4 第 107 行、图 1 说明：捕获“执行”前向并“改写状态”

**论文原句**：

> “A3 在捕获区内会多执行一次前向，但捕获后重新装载规范缓存，因此不影响计时状态。”  
> “A3 在捕获区内另执行一次 forward，但捕获后重载规范缓存，不计入 6 个预热。”  
> 图 1：“捕获会执行一次解码步并改写状态，图中省略捕获前后的规范缓存重载。”

**证据**：

- `triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py:67-78` 的 `capture()`：先做 3 个 warmup decode，`load_cache`，然后 `with torch.cuda.graph(g): gout = sess.decode_step(static)`，再 `load_cache`。
- CUDA Graph capture 记录 kernel，不执行 kernel；`torch.cuda.graph` 的 capture 阶段不会写 S/C。代码在 capture 前后都 `load_cache`：捕获前是因为前面的 3 个 warmup 步确实改写了状态；捕获后是防御性重载，不表示 capture 本身写了状态。
- `reviews/ca_phase_iii_wp5_v6_20261209.md:12` 也明确写：“the capture at `:74-75` records, it does not execute the forward”。
- `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md:44` 的原文是 “Graph capture **records** one additional forward inside the graph capture”，不是 “executes”；论文把 evidence doc 的 “records” 写成了 “执行”。

**问题**：把“记录”写成“执行并改写状态”，会误导读者以为捕获本身有额外计算/状态污染，也会让“捕获后重载”显得像在补救一次实际发生的写入。结论（不影响计时状态）仍成立，但机制描述错误。这是 P0 级事实错误，因为 capture 的语义是方法的一部分。

**建议改法**：

> A3 在捕获区内**记录**一次前向（不执行、不改写 S/C）；`run_arm` 的 3 个基础步 + `capture()` 内的 3 个捕获预热步完成后，捕获前后各重载一次规范缓存，因此计时起点为规范状态。

图 1 说明改为：

> “捕获只记录一次解码步，不执行；图中省略捕获前后的规范缓存重载。”

这样“6 个计时前解码步”对四臂都成立，不需要再解释 A3 多一次前向。

---

### P0-2 §3 第 74 行、§4 第 105 行：FLA oracle 的 state/conv 数字被写成两个 checkpoint 共用

**论文原句**：

> “GDN 最大 positional logits rel-L2 1.83e-6、Kestrel 6.26e-7，24 层状态 9.46e-7，卷积历史 5.85e-7，top-1 100%，容差 1e-2。”

**证据**：

- GDN：`gdn340m_oracle_parity_state_20261209_021055.json` → `state_parity.max_rel_l2 = 9.463080939709097e-07`，`max_conv_rel_l2 = 5.848034636191162e-07`。
- Kestrel：`kestrel_oracle_parity_20261209_034455.json` → `state_parity.max_rel_l2 = 8.108058270834802e-07`，`max_conv_rel_l2 = 5.116151885128513e-07`。

**问题**：9.46e-7/5.85e-7 是 GDN 的值；Kestrel 是 8.11e-7/5.12e-7。句子没有限定“GDN”，读者会把它当成两个 checkpoint 的共同值。这属于 P0 数字归属错误。

**建议改法**：

> 32-token FLA oracle：GDN logits 1.83e-6 / state 9.46e-7 / conv 5.85e-7；Kestrel logits 6.26e-7 / state 8.11e-7 / conv 5.12e-7；top-1 100%，tolerance 1e-2。

---

### P0-3 §1 第 54 行、§5 第 128 行：“A0–A2 只关闭图捕获”

**论文原句**：

> “四个执行臂共享这套运行时，A0–A2 只关闭图捕获，A3 才加入回放；因此本文分离内核融合与图回放，但不单独消融状态所有权。”  
> “四个执行臂都运行在同一固定地址状态池上；A0–A2 只关闭图捕获，A3 在 A2 的同一内核路径上只增加捕获与回放。”

**证据**：

`triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py:41-46` 的 ARMS 是：

| Arm | Recurrent | Conv | Runtime |
|---|---|---|---|
| A0 | two-pass | reference | eager |
| A1 | fused | reference | eager |
| A2 | fused | fused | eager |
| A3 | fused | fused | CUDA Graph |

A0/A1/A2 不是只差图；A0→A1 换了递推内核，A1→A2 换了卷积路径。

**问题**：这是本文最关键的因果句之一。写成“只关闭图捕获”会让读者以为 A0/A1/A2 的内核相同，从而把 A3/A0 的全部增益误读为 graph；也直接否定了 A1/A2 作为 kernel-only 上限的作用。它与后文“A1/A2 只到 1.06–1.13×”自相矛盾。摘要和结论的写法是对的（“A2→A3 只加入图回放”），只需改 §1/§5 这两句。P0 级因果/事实错误。

**建议改法**：

> 四个执行臂共享这套固定地址运行时；A0–A2 **均不使用图捕获**，其中 A0→A1→A2 逐步改变内核路径（two-pass→fused recurrent；reference conv→fused conv），A3 在 A2 的同一内核路径上只增加图捕获/回放。因此本文分离的是内核融合与图回放；state ownership 是四臂的共同前提，不单独消融。

删掉“只关闭图捕获”里的“只”，并补上 A0→A1→A2 的 kernel ladder。

---

## 2. P1 精确性问题（应修）

### P1-1 §5 第 143 行：A1 的 first-logit 分歧被写成“大多不同”

**论文原句**：

> “A0/A1 使用不同的归约顺序，因此每层 S/C 摘要几乎每个种子都不同，首 logit 也大多不同，但词元序列仍在 49–50/50 上一致。”

**复核**（逐 seed 比较 `first_logit_sha256` 与 `state_chain`）：

| 对比 | GDN first-logit 不同 | Kestrel first-logit 不同 | state chain 不同 |
|---|---:|---:|---:|
| A0 vs A3 | 48/50 | 40/50 | 50/50 |
| A1 vs A3 | **13/50** | **14/50** | 50/50 |

A1 的 first-logit 只有少数不同，不是“大多不同”。这句话把 A0 和 A1 混在一起，审稿人一旦重算就会发现。

**建议改法**：

> 只有 A2/A3 在报告的检查上逐位一致；A0/A1 的 S/C 摘要均 50/50 不同，A0 的首 logit 48/50、40/50 不同，A1 仅 13/50、14/50 不同；词元序列仍在 49–50/50 上一致。

---

### P1-2 §4 第 107 行：计时边界写成包含 `.item()`

**论文原句**：

> “计时区间内包含 `fill_` 写词元、图外 `argmax`、`.item()` 主机同步与下一词元回写；不含预填充、模型加载、图捕获与图恢复。”

**证据**：

`p8_gdn340m_four_arm.py:110-127`：

```python
t0 = time.perf_counter()
s_ev.record()
static.fill_(cur)
# replay / decode_step
nxt = logits.argmax(dim=-1)
e_ev.record()
torch.cuda.synchronize()
t1 = time.perf_counter()
...
cur = int(nxt.item())
```

`.item()` 在 `t1` 之后；计时区间包含 `torch.cuda.synchronize()`，但不包含 `.item()` 调用本身。

**问题**：计时边界是实验设计的关键口径；把 `.item()` 写成“在内”会让复现者以为 wall time 包含 D2H 标量拷贝，实际不包含。P1。

**建议改法**：

> 计时区间包含 `fill_`、图外 `argmax` 与 `torch.cuda.synchronize()`；`.item()` 在计时结束后调用（其 GPU 工作已由同步完成），不计入 wall time。

---

### P1-3 §4 第 107 行：“`TRITON_DEFAULT_FP_FUSION=0` 确保四臂走同一数值路径”

**论文原句**：

> “并强制 `TRITON_DEFAULT_FP_FUSION=0`，确保四臂走同一数值路径。”

**问题**：这句话与论文自己的 §5 第 3 段（正确性）矛盾：A0/A1/A2/A3 使用 different recurrent kernels / different conv paths，state digest 50/50 不同，first logit 也不同。`TRITON_DEFAULT_FP_FUSION=0` 只固定 Triton 不做额外 FP 融合，不会让不同 kernel 走同一数值路径。

**建议改法**：

> 强制 `TRITON_DEFAULT_FP_FUSION=0`，固定 Triton 不做额外 FP 融合；各臂仍因实现不同而有归约顺序差异（见 §5 的 A0/A1 首 logit 与状态摘要差异）。

---

### P1-4 §5 第 160 行：“预填充占请求总时间约 91–99%”只对 N=16 成立

**论文原句**：

> “16 个生成词元只节省 0.25–0.30 s，预填充占请求总时间约 91–99%。”

**复核**（E36 `prefill_ms / request_ms`）：

| 场景 | 预填充占比 |
|---|---:|
| N=16, L=128–1024 | 90.66–98.76% |
| N=128, L=128 | 55.05%（GDN）/ 55.73%（Kestrel） |
| N=128, L=512 | 83.04% / 83.41% |
| N=128, L=1024 | 91.14% / 90.91% |

表 4 同时报告 N=16 和 N=128；不限定 N 的“91–99%”对 N=128 的 L=128/512 行是错的。P1 口径错误。

**建议改法**：

> 在 N=16 的请求中，预填充占 91–99%；N=128 时降至 55–91%。

这样既保留“prefill 主导”的结论，也不会被审稿人用表 4 的 N=128 行反例抓住。§7 的“仍占请求延迟的 91–99%”也建议加“短生成（N=16）”限定；现在的“尤其在长提示、短生成”只是语气上的限定，不是数字口径。

---

### P1-5 §5 第 160 行：“下一项必须优化的是预填充”过强

**论文原句**：

> “因此下一项必须优化的是预填充，而不是继续在解码上堆图技巧。”

**问题**：E36 明确是 exploratory、n=1/cell、单文本、无 CI；机制结论（prefill 主导）稳健，但“必须”是政策级强断言，超出了单次探索性实验能支撑的范围。且论文自己说“若换成分块预填充，请求图景可能改变”。

**建议改法**：

> 因此下一步应优先检验预填充优化；在当前 correctness-first 预填充下，它是请求级瓶颈，而不是继续在解码上堆图技巧。

---

### P1-6 表 3 标题：“逐层状态摘要”容易被读成全张量

**论文原句**：

> “图路径对 A2 为 50 个种子的词元、逐层状态摘要与首 logit 检查；全状态为以 A2 为参照的独立五种子张量检查。”

**证据**：

`p8_gdn340m_four_arm.py:54-64` 的 `state_digest` 是每层 8 个标量（S/C 的 norm/mean/max/min）拼成一个 SHA；50/50 检查是 17 个摘要（初始 + 16 步），不是全张量。全状态 5/5 才是 600 S + 600 C + 25 logits 的逐张量比较。

**问题**：表 3 同时有“图路径与 A2 一致 50/50”和“全状态 5/5”，但标题里的“逐层状态摘要”不够明确，读者可能以为 50/50 也是全张量。P1 清晰度问题。

**建议改法**：

> 图路径对 A2 为 50 个种子的词元、**17 个状态摘要（初始 + 16 步；每层 8 个标量，非全张量）**与首 logit 检查；全状态为以 A2 为参照的独立五种子全张量检查。

---

### P1-7 §5/表 4：“一次性张量暂存”的实际含义需要说清

**论文原句**：

> “加回一次性张量暂存（约 0.6–1.3 s）后，最大请求比值从 1.386× 降到 1.349×。”  
> 表 4：“加回公式为 `(eager_request+tensor)/(graph_request+tensor)`。”

**证据**：

`p8_gdn340m_real_request.py:97-99`：

```python
t0 = time.perf_counter()
prompt = torch.tensor([ids], dtype=torch.long, device="cuda")
tensor_ms = (time.perf_counter() - t0) * 1000.0
```

`tensor_ms` 是首次把 prompt 张量搬到 GPU 的时间，包含首次 CUDA context 初始化；它不是每请求的“张量暂存”成本，也不是 runtime 的常规 staging。值 577–1294 ms。

**问题**：1.349× 这个数字本身可复现，但“一次性张量暂存”这个标签会让读者误以为 runtime 每请求要 staging 0.6–1.3 s。P1 口径问题。

**建议改法**：

> `tensor_ms` 是首次将 prompt 张量搬到 GPU 的时间（含首次 CUDA 上下文初始化，约 0.6–1.3 s，一次性）；把它同时加到 eager/graph 两侧是保守敏感性，不是每请求运行时成本。

表 4 标题把“加回一次性张量暂存后的值”改为“加回一次性首次 H2D/上下文初始化开销后的值”。

---

### P1-8 §7 第 179 行：“未报告基于字典的状态与固定地址状态池的对照”与 smoke artifact 冲突

**论文原句**：

> “本文也未报告朴素图捕获的失败对照，或基于字典的状态与固定地址状态池的对照……”

**问题**：aligned smoke test 正是 **单步 dict-vs-arena 的 logits/state parity**（`gdn340m_arena_smoke_aligned...json`、`kestrel_arena_smoke...json` 的 `dict_eager` vs `arena_eager`，`state_match_vs_dict=true`）。§7 说“未报告……对照”会让读者以为连这个单步 parity 都没有；它与 smoke artifact 冲突。C2 是另一个只比 logits 的 isolation，不是唯一证据。

**建议改法**：

> 本文未报告 dict-vs-arena 的**性能**或**多步全状态**对照；aligned smoke test 只做单步 logits/state parity（`state_match_vs_dict=true`）。C2 只比较 logits，其 note 是保守说明。

这样既保留 §7 的边界，也不会否认 smoke test 的存在。

---

## 3. P2 一致性与润色（可选，但建议顺手修）

1. **§4 第 103 行**：“确认输入是每个运行用固定种子……”——这里实际是“每个种子”生成一条 128-token prompt，四个 arm 共享；建议改为“每个种子”。
2. **§4 第 105 行**：“两者是各自稳定的 tile 配置”——仓库只有 fused 的 bv16/w8 vs bv8/w4 微基准（`results/microbench/fused_bv16_w8.json` 56.32 µs vs `fused_bv8_w4.json` 58.53 µs），没有 two-pass bv16 对照。建议改为“各自固定的 tile 配置；fused 的 bv16/w8 在微基准中优于 bv8/w4；two-pass 未做 bv16 对照”，并明确 A0→A1 是融合与 tile 配置的合并效应。这条是 P2；如果审稿人追问“A0 是否被弱化”，建议补 A0 bv16 对照，或明确说“A1 的 1.056 是融合 + tile 的合并上界，因此对 kernel-only 的排除是保守的”。
3. **§4 第 107 行**：v1–v5 的隔离原因写“预填充错位、顺序/门槛缺陷或并发审计负载”，漏了 v3 的 “pre-finite-hardening”。建议加“或有限性检查加固前”。
4. **§4 第 107 行**：“报告运行约 4%”——GDN baseline CV 4.01%，Kestrel 4.66%；建议写“4–5%”。
5. **§3 第 68 行**：“约占 1,658 MiB 峰值分配的 1.5%”——1,658 是确认实验峰值；E36 峰值为 1,681/1,733/1,860。建议写“确认实验的 1,658 MiB 峰值分配”。
6. **§3 第 68 行**：“生命周期是……16 步原位更新”——实际每个会话还有 3+3 个预热步；建议写“16 个计时解码步（另含预热步）”。
7. **§5 第 128 行**：“1.127×2.468=2.782”——用三位小数算是 2.781436，严格写应为 2.781；用精确值 1.126919×2.46829=2.78156，才舍入到 2.782。建议写“1.1269×2.4683=2.7816（三位小数 2.782）”或“乘积在舍入误差内与 2.782 一致”。
8. **§5 第 143 行**：“每层 S/C 摘要几乎每个种子都不同”——实际是 50/50；建议写“每个种子都不同（50/50）”。
9. **§5 第 160 行**：“1.007× 已在单次测量的分辨力边缘”——1.007 是 0.7%，在 34 s 的请求上约 240 ms，不是 timer resolution 问题，而是单次测量无法与 1.0 区分。建议写“在单次测量下无法与 1.0 区分”。
10. **表 4 标题**：“真实文本”——实际是项目草稿 `PAPER_DRAFT.md`；建议写“真实文档（项目草稿）”或“单文档”，避免被读成 benchmark。
11. **§5 第 160 行**：“冷启动（含模型加载与图捕获）”——只有 graph cold 含 capture；eager cold 不含。建议写“graph cold 含模型加载与图捕获；eager cold 含模型加载”。
12. **§4 第 107 行**：“不含……图捕获与图恢复”——“图恢复”含义不清；如果是指 graph restore/load，建议写“图捕获与图实例化/加载”；如果是指 replay，replay 是在计时区间内的，不能写成不含。
13. **表 1 的 SHA 后缀**：GDN `…e41551` 是 6 位，Kestrel `…65f52` 是 5 位；建议统一为 6 位或 8 位，纯风格问题。
14. **重复数字**：1,658 MiB 在 §3、表 1、§5 第 3 段、表 3 出现四次；200/200 在 §5 与表 3 重复；50/50 在摘要、§5、表 3 重复。建议 1,658 与 200/200 只在表 3 保留一处，§5 用“见表 3”或直接省略；§5 第 2 段不重复 2.621/2.782，用“上段的 2.621×/2.782×”。
15. **§3 第 68 行 / 第 74 行（state SHA 与正确性链的 provenance）**：`gdn340m_arena_smoke_aligned_20261209_015941.json` 与 `kestrel_arena_smoke_20261209_034611.json` 的 `state_match_vs_dict=true`，且 `dict_eager.state_sha256 == arena_eager.state_sha256`；这支持“状态池 vs dict 的 logits/state SHA 完全一致”。建议在 §3 明确写“aligned smoke test”，并说明 `gdn340m_isolation...` 的 C2 只比较 logits、其 note 是保守说明。正确性链“原模型 → 状态池 → 图回放”也可以保留，但建议点名三段证据：FLA oracle → canonical prefill；arena-vs-dict smoke → 状态池；A2/A3 full-state → 图回放。

---

## 4. 按 §3 / §4 / §5 / 表 1–4 的修改清单

### §3（第 68–74 行，与实验口径相关的 correctness 段落）

| 位置 | 优先级 | 动作 |
|---|---|---|
| 第 68 行 | P2 | 保留“logits/state SHA 完全一致”，但点名证据是 aligned smoke test（`gdn340m_arena_smoke_aligned...` / `kestrel_arena_smoke...`：`state_match_vs_dict=true`）；说明 C2 只比较 logits、其 note 是保守说明。1,658 加“确认实验”限定；16 步加“另含预热步”。 |
| 第 74 行 | **P0-1** | “A3 在捕获区内会多执行一次前向” → “记录一次前向（不执行、不改写 S/C）”。 |
| 第 74 行 | **P0-2** | FLA oracle 的 state/conv 数字分模型写：GDN 9.46e-7/5.85e-7；Kestrel 8.11e-7/5.12e-7。 |
| 第 74 行 | P2 | “原模型 → 状态池 → 图回放”不必删；建议点名三段证据：FLA oracle、arena-vs-dict smoke、A2/A3 full-state。 |

### §4（第 103–107 行）

| 位置 | 优先级 | 动作 |
|---|---|---|
| 第 105 行 | **P0-2** | FLA oracle 的 state/conv 数字分模型写：GDN 9.46e-7/5.85e-7；Kestrel 8.11e-7/5.12e-7。 |
| 第 107 行 | **P0-1** | “A3 在捕获区内另执行一次 forward” → “A3 在捕获区内记录一次前向（不执行）”。 |
| 第 107 行 | **P1-2** | 计时边界改为“包含 `fill_`、`argmax`、`torch.cuda.synchronize()`；`.item()` 在计时后”。 |
| 第 107 行 | **P1-3** | “确保四臂走同一数值路径” → “固定 Triton 不做额外 FP 融合；各臂仍有归约顺序差异”。 |
| 第 103 行 | P2 | “每个运行” → “每个种子”。 |
| 第 105 行 | P2 | “各自稳定的 tile 配置” → “各自固定的 tile 配置；two-pass 未做 bv16 对照”。 |
| 第 107 行 | P2 | v1–v5 原因补“或有限性检查加固前”；“约 4%” → “4–5%”。 |

### §5（第 126–160 行）

| 位置 | 优先级 | 动作 |
|---|---|---|
| 第 128 行 | **P0-3** | “A0–A2 只关闭图捕获” → “A0–A2 均不使用图捕获；A0→A1→A2 逐步改变内核路径”。 |
| 第 143 行 | **P1-1** | “A1 首 logit 也大多不同” → “A0 48/50、40/50 不同；A1 仅 13/50、14/50 不同”。 |
| 第 160 行 | **P1-4** | “91–99%” → “N=16 时 91–99%；N=128 时 55–91%”。 |
| 第 160 行 | **P1-5** | “必须优化” → “应优先检验预填充优化”。 |
| 第 160 行 | **P1-7** | 解释 `tensor_ms` 是首次 H2D/上下文初始化，不是每请求 staging。 |
| 第 128 行 | P2 | 1.127×2.468 的乘积用四位有效数字，避免 2.781 的舍入疑问。 |
| 第 143 行 | P2 | “几乎每个种子” → “50/50”。 |
| 第 160 行 | P2 | “分辨力边缘” → “单次测量下无法与 1.0 区分”。 |

### 表 1（第 109–122 行）

| 位置 | 优先级 | 动作 |
|---|---|---|
| 第 120 行 | P2 | “确认实验峰值”已限定，保留；§3 的 1,658 也要加同样限定。 |
| 第 115 行 | P2 | Kestrel SHA 后缀补齐到 6 位（`…c65f52`，与 GDN 的 `…e41551` 对齐），纯风格。 |
| 全表 | P2 | 可在表注说明“S/C 与峰值均为单会话、确认实验口径”。 |

### 表 2（第 130–141 行）

| 位置 | 优先级 | 动作 |
|---|---|---|
| 表注 | P2 | 已说明 ms 是中位数、加速比是配对几何平均；建议再加一句“A3/A2 行没有 ms 列，因为它是相对 A2 的比值，不是另一条绝对 TPOT”。 |
| A3/A2 行 | P2 | 与 §5 的 1.127×2.468 舍入问题联动；表本身数字正确。 |

### 表 3（第 145–156 行）

| 位置 | 优先级 | 动作 |
|---|---|---|
| 标题第 146 行 | **P1-6** | “逐层状态摘要” → “17 个状态摘要（初始 + 16 步；每层 8 个标量，非全张量）”。 |
| 第 154 行 | P2 | 1,658 MiB 与表 1 重复；可只在表 3 保留，或只在表 1 保留。 |
| 第 153 行 | P2 | 200/200 与 §5 重复；可只在表 3 保留。 |

### 表 4（第 162–171 行）

| 位置 | 优先级 | 动作 |
|---|---|---|
| 标题第 163 行 | **P1-7** | “一次性张量暂存” → “一次性首次 H2D/上下文初始化开销”。 |
| 标题第 163 行 | P2 | “真实文本” → “真实文档（项目草稿）”。 |
| 全表 | P2 | 可在表注写“N=16 时 prefill 占 91–99%；N=128 时 55–91%”，与 §5 的修正同步。 |

### §7（第 179 行）

| 位置 | 优先级 | 动作 |
|---|---|---|
| 第 179 行 | **P1-8** | “未报告 dict-vs-arena 对照”与 aligned smoke artifact 冲突；改为“未报告性能/多步全状态对照；aligned smoke 只做单步 parity；C2 只比较 logits”。 |

---

## 5. 数字逐项核对（附录）

### 5.1 主结果与分解

| 论文主张 | 证据 | 复核值 | 判定 |
|---|---|---|---|
| GDN 2.621× [2.594, 2.650] | `gdn340m_confirmatory_v6_50seed_20261209_030655.json` → `aggregate.decode_tpot_ratio_vs_baseline.graph_fused_conv` | 2.621092 [2.593837, 2.650437] | ✅ |
| Kestrel 2.782× [2.748, 2.817] | `kestrel_confirmatory_50seed_20261209_034848.json` 同字段 | 2.781564 [2.748161, 2.817290] | ✅ |
| A1 1.056× / 1.059× | 两 JSON → `fused_eager` | 1.056458 / 1.059135 | ✅ |
| A2 1.126× / 1.127× | 两 JSON → `fused_conv_eager` | 1.125899 / 1.126919 | ✅ |
| A3/A2 2.328× [2.306, 2.351] / 2.468× [2.443, 2.495] | 逐 seed `decode_wall_ms_per_token` 重算；E32/E34 同值 | 2.328000 [2.305929, 2.351417] / 2.468290 [2.4428, 2.4950] | ✅ |
| 中位数敏感性 2.605× [2.564, 2.641] / 2.745× [2.704, 2.806] | 两 JSON → `median_ratio_vs_baseline` | 2.604731 [2.564496, 2.641127] / 2.744660 [2.703641, 2.806248] | ✅ |
| 25.92→9.93 / 27.28→9.94 ms；比值 2.610/2.744 | 逐 seed TPOT 中位数 | 25.920/9.932；27.278/9.939；2.6099/2.7444 | ✅ |
| 1.126×2.328=2.621；1.127×2.468=2.782 | 精确值 1.125899×2.328000=2.62109；1.126919×2.468290=2.78156 | 三位小数乘积分别为 2.621/2.781（用四舍五入的 1.127×2.468） | ⚠️ P2 舍入 |

### 5.2 正确性

| 论文主张 | 证据 | 复核值 | 判定 |
|---|---|---|---|
| 图路径 vs A2 50/50 | 两 JSON 每个 seed 的 `correctness_graph_vs_conv` | tokens/state_chain/first_logit 全 true，50/50 | ✅ |
| 状态池 vs dict 的 logits/state SHA | `gdn340m_arena_smoke_aligned...json`、`kestrel_arena_smoke...json` | `dict_eager.state_sha256 == arena_eager.state_sha256`，`state_match_vs_dict=true`（单步 smoke） | ✅（smoke；C2 只比 logits） |
| FLA oracle（32 tokens） | `gdn340m_oracle_parity_state...json`、`kestrel_oracle_parity...json` | GDN logits 1.83e-6 / S 9.46e-7 / C 5.85e-7；Kestrel 6.26e-7 / 8.11e-7 / 5.12e-7 | ✅（须分模型写） |
| A0 分歧 1/50（GDN 20266841；Kestrel 20266448） | 逐 seed `generated` 比较 | 精确匹配 | ✅ |
| A1 分歧 0/50（GDN）；1/50（Kestrel 20266448） | 同上 | 精确匹配 | ✅ |
| full-state 5/5，rel-L2 0 | `gdn340m_full_state_v6_...json`、`kestrel_full_state_wp5_...json` | `n_seeds=5`, `n_pass=5`, `all_pass=true`, max 0.0 | ✅ |
| 600 S + 600 C + 25 logits | 5 seeds × 5 steps × 24 layers；5×5 logits | 精确匹配 | ✅ |
| 17 个摘要，每层 8 个标量 | `p8_gdn340m_four_arm.py:54-64, 106, 134` | 初始 + 16 步；S/C 各 norm/mean/max/min | ✅ |
| 200/200 健康行 | 50 seeds × 4 arms | 全部 pointer/logits/all-steps finite，`pass=true` | ✅ |
| A1 first-logit “大多不同” | A1 13/50（GDN）、14/50（Kestrel） | 少数不同，不是“大多” | ❌ P1 |

### 5.3 设计、内存与运行选择

| 论文主张 | 证据 | 复核值 | 判定 |
|---|---|---|---|
| 127 prefill + 128th token + 16 decode | `p8_gdn340m_four_arm.py:198-207`；protocol v6 | 精确匹配 | ✅ |
| 6 个计时前步骤（3 基础 + 3 额外） | `p8_gdn340m_four_arm.py:85-99` | 6 个解码步；capture 额外记录 1 次前向（不执行） | ✅（P0-1 修正措辞后） |
| 静态 token buffer | `:87, 114` | 每臂一个 `[1,1]` long buffer，`fill_` 写入 | ✅ |
| 随机臂序 | `:203-204` | `random.Random(seed).shuffle(order)` | ✅ |
| 50 seeds / 5 full-state | JSON metadata | 20266802–51 / 20266902–06；20266402–51 / 20266502–06 | ✅ |
| 上中位数（第 9/16） | `:135-138` | sort 后 `wall[8]` | ✅ |
| 10k paired bootstrap | `:169-180` | 10,000 次，percentile 250/9750 | ✅ |
| 1.2 gate；A2 上界 1.141/1.145 | `gdn340m_gate_v6...json`；confirmatory aggregate | CI lower 2.594/2.748；A2 upper 1.141/1.145 | ✅ |
| 1,658 MiB | 两 confirmatory JSON `peak_memory_mib` | 1,658（仅确认实验；E36 为 1,681–1,860） | ✅（需限定） |
| S 24 MiB + C 0.84 MiB；约 1.5% | 24×1 MiB；24×3×3072×4 B；24.84/1658 | 1.498% | ✅ |
| 48 个每层缓冲 | `StaticStateArena.__init__` | 24 layers × 2 | ✅ |
| 200 步压力测试 1/2/8/32/200 | E32 §3 | pointer-stable | ✅ |
| 图路径 TPOT CV 0.13–0.15% | 逐 seed graph TPOT 的 mean/sd | 0.147%（GDN）/0.128%（Kestrel） | ✅ |
| v5 A0 CV 29%；报告 ~4% | v5 JSON；v6 JSON | 29.49%；4.01%/4.66% | ✅（建议写 4–5%） |
| v1–v5 隔离原因 | E32 §7 | v1 预填充错位；v2 顺序/门槛；v3 pre-finite；v4 门槛修复；v5 并发负载 | ⚠️ P2 漏 v3 |

### 5.4 E36

| 论文主张 | 证据 | 复核值 | 判定 |
|---|---|---|---|
| 1.007–1.386× | 六个 `*_real_request_L*.json` | 最小 1.00735（GDN L1024/N16）；最大 1.38645（GDN L128/N128） | ✅ |
| 加回 tensor 后最大 1.349× | `(eager+tensor)/(graph+tensor)` | GDN L128/N128 = 1.3486 | ✅ |
| prefill 4.2–4.3 / 16.9–17.3 / 33.9–34.1 s | `prefill_ms` | 4.243–4.340 / 16.895–17.335 / 33.936–34.123 | ✅ |
| 16 tokens 节省 0.25–0.30 s | `eager_decode – graph_decode` | 250.6–304.1 ms | ✅ |
| 预填充占 91–99% | `prefill/request` | N=16：90.66–98.76%；N=128：55.05–91.14% | ⚠️ P1 仅 N=16 |
| capture 20–25 ms | `capture_ms` | 20.77–24.54 ms | ✅ |
| tensor 0.6–1.3 s | `tensor_ms` | 577–1294 ms | ✅（P1 标签） |
| cold 1.006–1.198× | `graph_cold_speedup` | 1.0058–1.1981 | ✅ |
| 单文本、n=1/cell、无 CI、A2 vs A3、warm 不含 capture/model load | E36 §2–§3；`p8_gdn340m_real_request.py` | 全部成立 | ✅ |

---

## 6. 最终判定

**REVISE**，不是 PASS。  
主数字全部可复核，四臂分解的方向也正确；但 P0-1（capture 机制写反）、P0-2（Kestrel state/conv 数字错归属）、P0-3（A0–A2 “只关闭图捕获”）必须在投稿前修。P1-1/P1-4/P1-7 是审稿人最容易在 artifact 里对出来的三处事实/口径问题，也建议一并修。

修完这 3 个 P0 和 8 个 P1 后，这一节可以达到 ACL 效率论文的结果分析标准：主结果有 CI、有四臂因果阶梯、有 50/50 摘要与 5/5 全张量的分层正确性、有跨 checkpoint 复现、有 E36 的边界与下一个瓶颈。论文的贡献不需要靠过度声明来支撑；把“state ownership 是前提、graph replay 是直接增量”这条线写准，反而更强。
