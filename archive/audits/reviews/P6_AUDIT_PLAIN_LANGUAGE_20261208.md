# P6 审核人话版：现在到底证明了什么，还差什么

**审核快照**：`d4d5ba6`（你给的 main）
**当前仓库 HEAD**：`ee17855`（之后完成了 E30 组审计整改；P6 v4 artifact 未变）
**日期**：2026-12-08

---

## 一句话结论

P6 已经证明：在 **E4 / RTX 3050 Ti Laptop / batch=1 / 16-token decode** 这个特定设置里，
把 **fused recurrent + fused short-conv + CUDA Graph** 叠起来，decode TPOT 相对 two-pass eager
baseline 有 **4.838× [4.647, 5.024]** 的加速，预注册的 1.2× system gate 被支持。

但这还不是“实验部分最终闭环”。P6 有两个严谨性缺口：

1. **prompt 对齐错了**：128 个 prompt token 已经全部 prefill，最后一个 token 又被当成第一次 decode 输入喂了一遍。
2. **多步状态证据不够硬**：现在的 correctness 主要靠 state 摘要 hash + 生成 token 一致，不是逐步 full-tensor 对照。

另外，**跨模型 Graph+runtime 还没做**；INT8 Direction C 已经按预注册规则 **STOP**。

---

## 已经站得住的结果

| 实验 | 结论 | 说明 |
|---|---|---|
| P3 Graph correctness / replay | **PASS** | 50/50 seed，logit rel-L2=0，state 50/50 一致，200 步 finite；C0–C4 isolation 三套 seed 全过 |
| P4 fused short-conv kernel | **PASS** | 18/18 correctness，最坏 rel-L2 2.58e-8，C=3136 约 2.93× |
| P5 50-seed model-level fusion | **PASS** | fused 1.044×、fused+conv 1.115×、conv 单独 1.068× |
| P6 v4 四臂 runtime | **SUPPORTED** | Graph+fused-conv vs baseline 4.838× [4.647, 5.024]；graph 层 4.511×；conv 层 1.042×；50/50 correctness |

这些结果只在上述 E4/3050 Ti/batch=1/16-token 范围内成立，不能直接外推到其他 checkpoint 或硬件。

---

## 问题一：P6 把最后一个 prompt token 喂了两次

### 现在代码实际做了什么

```python
prefill()                              # 吃掉完整 128 个 prompt token
idx = input_ids[:, -1:].clone()        # 又把第 128 个 token 当 decode 输入
for step in range(16):
    logits = gpt(idx)                  # 模型第二次看到第 128 个 token
    idx = argmax(logits)
```

所以它不是严格的“128-token prompt 后生成 16 个 token”，而是：

- 128 token 全部参与 prefill；
- 第 128 个 token 又被 decode 一次；
- 再生成 16 个 token。

四个 arm 都犯同样的错，所以**相对比较**仍然有意义；但工作负载描述与实际执行不一致，ACL 级审稿会抓这个。

### 怎么修（推荐方案 A）

**方案 A：prefill 127 个 token，第 128 个 token 作为第一次 decode 输入。**

```python
prefill_ids = input_ids[:, :-1]        # 127
prefill(prefill_ids)
idx = input_ids[:, -1:]                # 第 128 个 prompt token
for step in range(16):
    logits = gpt(idx)                  # 第一次 decode 消费第 128 个 token
    idx = argmax(logits)
```

这样：
- prompt 的 128 个 token 都被模型看过；
- 第一次 decode 合法地消费第 128 个 token；
- 仍然有 16 个 timed decode steps、16 个生成 token；
- 与“128-token prompt + 16 generated tokens”的描述一致（prefill 127 + decode 消费 1 个 prompt token）。

**方案 B**：prefill 完整 128 token，用 prefill 最后位置 logits 产生第一个生成 token，然后只 decode 15 次。这样 timed step 数与 16-token 循环不一致，gate 口径要改，不如 A 干净。

### 修完要做什么

- 保留 v4 artifact，不覆盖；
- 新协议 v5，新 seeds，新 run ID；
- 重新跑 **50-seed confirmatory**；
- 新 artifact 单独门控，不把 v4 和 v5 混在一起。

---

## 问题二：多步 correctness 还只是“状态摘要”

现在 P6 的 correctness gate 检查：

- 每层 S / conv_hist 的 norm、mean、max、min 再 SHA256；
- 生成 token 序列；
- step-0 full-vocabulary logits 的 SHA。

这能抓住大问题，但不是最强的数值对照。缺的是：

- step 1/2/4/8/16 的 **full-vocabulary logits FP32** 对照；
- 24 层 **完整 S / conv_hist** 的逐层 hash；
- 关键步的 **full-tensor rel-L2 / max abs error**。

### 建议补的实验

在 **5–10 个独立 seed** 上，比较：

- `graph_fused_conv`
- `fused_conv_eager`

记录：

- step 1/2/4/8/16 的 full logits（FP32）；
- 每层 S、conv_hist 的完整 tensor SHA256；
- 对应 rel-L2、max abs error；
- 生成 token 序列。

目标不是刷一个更大的 speedup，而是把“摘要一致”升级为“实际多步状态数值一致”。

---

## 跨模型：最大的外部有效性缺口

E30 的跨模型 session 数据：

| Checkpoint | fused vs two-pass | 95% percentile CI | 判断 |
|---|---|---|---|
| GDN-340M | 1.079× | [1.028, 1.130] | 边界性正向 |
| Kestrel | 1.039× | [0.990, 1.077] | 不显著 |

但这是：

- n=6；
- FP32 adapter；
- stepwise prefill；
- **不是** P6 的 BF16 arena + CUDA Graph runtime。

340M 的 t-CI 下界只有 **1.0063**，所以不能把 percentile CI 当成强确认性证据。

### 需要补的

在 GDN-340M 或 Kestrel 上真正做一次与 P6 对应的 runtime：

- 固定地址 state arena；
- 固定输入 buffer；
- Graph + fused conv；
- eager + fused conv；
- 30–50 个独立 prompt/seed；
- 真实 checkpoint，不用 synthetic geometry 代替模型级结果。

如果 4GB 显存或结构限制导致做不了，要给出代码审计 + GPU smoke 的具体阻塞点，不能只说“not implemented”。

---

## INT8 Direction C：保持 STOP

- lm_head GEMV 稳定约 **1.75×**；
- 其他 shape 不稳定，部分更慢；
- eager 全模型约 **0.98×**；
- NLL +0.00068 nats，NLL margin 过；
- 首调用 logit drift **0.00556 > 1e-3**，预注册门控失败。

所以 Direction C 仍然 **STOPPED**。Graph 下的 1.45× 只是局部计时，不能推翻质量门控。除非有新量化方案能过 drift gate，否则不建议继续烧 GPU。

---

## 优先级清单

### 必须补

1. **P6 prompt 对齐修正 + 新 50-seed confirmation**（v5，新 run ID，保留 v4）。
2. **P6 多步 full-state correctness**（5–10 seeds，full logits + 全层 S/conv_hist）。
3. **第二个真实 checkpoint 的 runtime 验证**（优先 GDN-340M / Kestrel；做不了就给具体阻塞点）。

### 强烈建议

4. Graph capture amortization / break-even（1/4/8/16/32/64/128 token）。
5. 更长真实生成序列（32–128 token），观察 greedy divergence。
6. P3 C5 独立 autoregressive isolation 真正跑并保存 artifact。

---

## 最终判断

现在可以正式把系统路线的主正向结果锚定在 **P6 v4**，但实验部分还不能封最终版：
**先把 prompt 协议修对，再把多步 full-state 证据补齐，最后在第二个真实 checkpoint 上复现 runtime。**


---

## 后续修复结果（2026-12-08）

- **P0 prompt 对齐已修**：v5 协议改为 prefill 127 token，第 128 个 prompt token 作为第一次 decode 输入，再跑 16 步；v4 保留未覆盖。
- **v5 50-seed 结果**：graph_fused_conv **4.774× [4.603, 4.940]**；correctness 50/50；gate `SYSTEM_GATE_SUPPORTED`。
- **P1 full-state 已补**：5 个新 seeds，step 1/2/4/8/16，full logits + 24 层完整 S/conv_hist，全部 SHA 相等、rel-L2/max-abs 0。
- **P3 C5 已补**：3 个新 seeds，autoregressive isolation 3/3 PASS。
- **v5 审计**：协议 PASS；统计 PASS（canonical LF v2 packaging）；full-state PASS；流程审计仅剩 CRLF/LF hash packaging，已在 v2 中改为 canonical LF 并验证 10/10 对应 Git blob，复检中。
- **论文**：仍保留 v4 4.838×；v5 四项独立审计已 PASS，五角色已 SIGN，论文已替换为 4.774× [4.603, 4.940]。
