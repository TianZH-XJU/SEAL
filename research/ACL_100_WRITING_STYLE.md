# 100 篇 ACL / EMNLP / NAACL / EACL 论文的写作与故事线分析

**目的**：为 StateArena 论文的大改提供可操作的文风、结构与故事线模板。不是泛泛的“写作建议”，而是从 100 篇真实论文中统计、归纳、拆解出来的写法。

---

## 1. 语料与方法

- **100 篇长文**：ACL 2025（25 篇）、EMNLP 2025（25 篇）、NAACL 2025（25 篇）、EACL 2024（25 篇）。每个会议从 long paper 卷中按等距抽样选取，覆盖不同主题，避免只取同一方向。
- **数据来源**：用 Chrome MCP 打开 ACL Anthology 的会议卷页面，读取每篇论文的标题与链接；随后抓取论文页摘要、下载 PDF，并抽取前 3 页文本。100 篇全部成功，0 个下载/解析错误。
- **分析方式**：对 100 篇摘要与前 3 页做统计（句数、词数、功能词、gap/method/result 标记、章节出现频率）；对 8 篇做逐段精读（EcomScriptBench、CheckEval、PEARL、GloCOM、HARP、zFLoRA、Cross-MoE、Diversity Explains Inference Scaling Laws）。这不是“逐字读完 100 篇全文”，而是“100 篇摘要+引言的结构统计 + 8 篇精读”，足以支撑文风与故事线判断。
- **语料文件**：`research/acl100/corpus.json`（100 篇元数据、摘要、前 3 页），`research/acl100/analysis.json`（统计），`research/acl100/exemplars.txt` 与 `efficiency_exemplars.txt`（精读片段）。

---

## 2. 量化画像：ACL 家族论文的“平均长相”

### 2.1 摘要

| 指标 | 均值 | 中位数 | 10%–90% |
|---|---:|---:|---:|
| 词数 | 164.9 | 166.5 | 122–206 |
| 句数 | 7.1 | 7 | 4–9 |
| 平均句长 | 25.8 词 | 23.2 词 | — |
| 含 “we” | 97% | — | — |
| 含显式 gap 句 | 74% | — | — |
| 含方法句 | 72% | — | — |
| 含结果句 | 74% | — | — |
| 含数字 | 54% | — | — |
| 含 novel/first/new | 55% | — | — |

**结论**：ACL 家族摘要不是“背景+方法+结果”的三句模板，而是 **6–8 句、160–170 词、第一人称、包含一个明确的 gap 句和一个结果句**。数字不是越多越好；只有约一半摘要有数字，且通常只放 1–2 个 headline number。

### 2.2 引言

| 指标 | 均值 |
|---|---:|
| 句数 | 29.3 |
| 词数 | 663 |
| 平均句长 | 23.0 词 |
| “we” 次数 | 6.2 |
| gap 标记（however/remains/challenge/limited/...） | 3.5 |
| 方法标记（we propose/introduce/present/...） | 1.2 |
| 结果标记（achieve/improve/outperform/...） | 3.2 |

**结论**：引言平均约 660 词、29 句，通常 5–6 段；不是“越长越好”，而是 **每一段承担一个功能，段首句就是该段的论点**。引言中 “we” 出现约 6 次，说明作者主动讲自己的判断，而不是被动综述。

### 2.3 章节结构

前 3 页中出现的章节关键词频率（只说明这些章节在论文开头就被建立）：

| 关键词 | 出现篇数/100 |
|---|---:|
| Introduction | 98 |
| Method/Approach | 91 / 85 |
| Experiment | 71 |
| Results | 69 |
| Related Work | 62 |
| Analysis | 53 |
| Limitations | 32（多数在文末，前 3 页不一定出现） |

**结论**：ACL 家族论文的“厚度”主要不在 Introduction，而在 **Method + Experiment + Results/Analysis**。Introduction 与 Related Work 通常只占 1–1.5 栏；方法、实验、结果分析占主体。这与用户的直觉一致：不要头重脚轻。

---

## 3. 摘要的六种功能句

100 篇摘要中反复出现六种功能句。它们的顺序不固定，但大多数摘要至少包含前四种。

1. **场景句（Setting）**：这个任务/系统为什么存在。
   - 例：zFLoRA 开头讲“LLM 越来越多地部署多个 task-specific adapters”，先建立真实部署场景。
2. **具体进展句（Prior progress）**：已有方法做到了什么，用来证明问题不是空白。
   - 例：CheckEval 开头承认 LLM-as-a-Judge 已经出现，但“rating inconsistencies”仍然存在。
3. **转折/gap 句（Gap）**：However / yet / remains / is limited by / suffers from。
   - 74% 的摘要有一句显式 gap。gap 必须具体：不是“效果还不够好”，而是“在什么条件下、因为什么机制、失败在哪里”。
4. **方法句（Method）**：We propose / introduce / present / develop + 方法名 + 一句机制。
   - 72% 的摘要有一句方法句。方法句不是“我们提出一个框架”，而是“我们通过什么机制解决哪个 gap”。
5. **结果句（Result）**：一个最强、最有边界的数字或结论。
   - 74% 的摘要有一句结果句；通常 1–2 个数字，带数据集/设置。
6. **意义/边界句（Implication / Scope）**：这说明什么、不说明什么。
   - 例：PEARL 最后说“a first step towards…”，既给意义也限范围。

**摘要模板（适合我们的论文）**：
> 场景（batch-1 循环解码的状态更新）→ 已有方法（kernel/serving 各自优化）→ 具体 gap（状态每步重绑定，CUDA Graph 无法获得稳定地址）→ 方法（固定地址状态池 + 原位更新 + 图回放）→ 结果（两个 checkpoint 的 2.62×/2.78×，50 seeds，50/50，5/5）→ 边界（decode-only；prefill 是下一个瓶颈）。

---

## 4. 引言的五段式：每段只做一件事

精读的 8 篇论文，引言几乎都遵循下面的“功能链”，只是段数在 4–6 之间变化。

### 段 1：具体场景，不写泛泛背景

- 先给一个真实的工作负载或失败场景，再给数字/约束。
- 例：zFLoRA 先说“多个 adapter 同时部署，adapter 参数 <1% 却带来 up to 2.5× latency”；Cross-MoE 先说“时间序列预测需要外部文本，但现有多模态融合过于简化”。
- **不要**从“随着大模型规模增长”开始。要从“在我们的场景里，哪一个具体操作/瓶颈最贵”开始。

### 段 2：已有进展，但只选与 gap 直接相关的

- 不是 related work 的压缩版；只写“已有工作解决了哪一半问题”。
- 例：CheckEval 先承认 LLM-as-a-Judge 已有多种方法，然后指出它们都忽略 rating reliability。
- 每提一类工作，最后都要落到“它没有解决什么”。

### 段 3：具体 gap，解释为什么现有做法不够

- gap 必须是机制性的：不是“性能还不够好”，而是“现有方法把 X 当作 Y，导致 Z”。
- 例：PEARL 的 gap 是“CoT 不适合长文档，因为分解与中间步骤都难以获得”；Cross-MoE 的 gap 是“现有融合没有系统评估模态间相关性与贡献权重”。
- 这一段通常会出现 however / yet / remains / is not well-suited。

### 段 4：观察 + 方法，从 gap 推导设计

- 先写一个可复述的观察（insight），再写方法如何从观察而来。
- 例：HARP 的观察是“不同 token 的计算需求不同”，于是“在不确定处暂停并 reframe”；PEARL 的观察是“长文档需要先分解动作再执行”。
- 方法段不是组件清单；每个组件都要回答“它消除了哪一个 failure mode”。

### 段 5：证据 + 贡献，先给最强结果，再给边界

- 先给 1–2 个 headline numbers，再给 correctness/robustness；最后用一句话限定范围。
- 例：zFLoRA 先给“zero/negligible latency on NPU/GPU”，再说跨 1B/3B/7B、18 tasks；HARP 先给“up to +5.16%”，再说“2× faster than beam search”。
- 贡献通常 2–3 条，不要 5 条；每条贡献对应正文一个 section。

**关键**：五段之间要有“因为→所以”的链：
> 场景里的具体瓶颈 → 已有方法只解决了别的一半 → 所以还剩这个 gap → 我们的观察给出新切法 → 证据证明这个切法有效。

每个段落的最后一句，最好能自然引出下一段的问题。

---

## 5. 正文的“故事线”不是形容词，是因果链

100 篇论文里，强故事线的论文都有同一条“论证骨架”：

> **问题（什么在真实场景中失败）→ 现有解释（为什么已有方法不够）→ 新观察（我们把问题看成什么）→ 机制（设计如何从观察而来）→ 因果证据（消融/对照证明机制）→ 边界（什么没解决）**

对应到我们的论文：

1. **问题**：batch-1 GDN 解码每 token 都要更新 S 与 conv history；eager 路径反复分配/绑定，CUDA Graph 无法稳定回放。
2. **现有解释**：kernel 工作让单算子更快，serving 工作让请求调度更好；但它们都把 state 当作“每步可重新绑定的临时张量”，没有把 state 当作 runtime 的持久对象。
3. **新观察**：state 的形状/容量不变，变的只是数值；因此可以把 state 变成固定地址对象。
4. **机制**：固定地址 arena、常驻 token buffer、原位更新、融合短卷积、capture/replay。
5. **因果证据**：A1（只融合 recurrent）1.06×；A2（再加 conv）1.13×；A3（状态生命周期改造后 graph）2.62×/2.78×。如果收益只来自 kernel，A1/A2 就应该很大；事实不是。这个消融就是“机制解释”。
6. **边界**：decode-only；prefill 仍是请求瓶颈；两个 checkpoint；一个 GPU。

**这就是“厚度”**：不是加更多形容词，而是把每个实验变成因果链上的一环。A1/A2 不是“更多结果”，而是“排除 kernel-only 解释”的证据；E36 不是“又一个 speedup”，而是“指出下一个瓶颈”。

---

## 6. 各章节的段落功能模板

### 6.1 Introduction（5 段，约 0.9–1.1 栏）

| 段 | 功能 | 段首句必须包含 | 段尾必须落到 |
|---|---|---|---|
| 1 | 具体场景与瓶颈 | 一个真实工作负载 + 一个具体开销 | “所以问题不是算得慢，而是状态如何被执行” |
| 2 | 已有进展 | 两类直接相关工作 + 它们解决了什么 | “它们都没有改变 state 的生命周期” |
| 3 | 机制 gap | however/remains + 为什么简单 capture/fusion 不够 | “需要把 state 变成稳定对象” |
| 4 | 观察与设计 | “我们的观察是…” + 四个设计动作 | “每个动作对应一个 failure mode” |
| 5 | 证据与贡献 | 两个 headline numbers + 消融逻辑 | “本文用这条因果链组织实验” |

### 6.2 Related Work（4 段，约 0.5–0.7 栏）

不要按“论文列表”写，按“他们解决了哪一半问题”写：

1. 架构线：改变了 recurrence，但没有改变 runtime 的 state ownership。
2. kernel 线：让算子更快，但没有消除 state rebinding；我们的 A1/A2 量化了这条边界。
3. serving/graph 线：优化请求调度/KV/attention workspace，不处理 dense recurrent state。
4. 最接近的 stateful graph/state alternatives：逐项写“目标/状态生命周期/硬件/指标”的不同，不写“prior work does not consider X”这种空话。

### 6.3 Methods（5–6 段，约 1.5–2 栏）

每个组件段落都按“failure mode → mechanism → property”写：

1. **Task/preliminaries**：模型、S/conv 形状、decode step 的计算链；最后一句点出“state 是固定形状、变化数值的对象”。
2. **Failure mode 1：动态分配/重绑定** → 固定地址 arena；property：地址不变、指针稳定。
3. **Failure mode 2：token 张量每步分配 + state 别名** → 常驻 token buffer + 原位更新；property：graph 的内存契约成立。
4. **Failure mode 3：conv history 的窗口平移与多 kernel** → 融合短卷积；property：保留同一因果窗口，减少地址/启动变化。
5. **Failure mode 4：capture 合法性与正确性** → warmup/capture/replay + 正确性契约；property：graph 是结果，不是前提。
6. **资源/复杂度**：arena ~25 MiB；峰值 1,658 MiB；不要写没有 profile 支撑的带宽/launch 断言。

### 6.4 Experiment（3 段，约 0.8–1 栏）

- **Dataset**：模型/checkpoint/geometry/输入来源；最后一句“这是受控 token 序列，不是自然语言质量评测”。
- **Baseline**：A0–A3 的因果阶梯；最后一句“A0→A1→A2→A3 分别检验 math、conv、graph”。
- **Experiment Design**：硬件、协议、warmup、统计、gate；最后一句“gate 检验 graph 是否是真实系统效应，correctness 防止数值捷径”。

### 6.5 Results（5–6 段，约 1.5–2 栏）

每段以**结论**开头，然后证据，最后解释：

1. 主结果：2.621/2.782，绝对 TPOT，median sensitivity；最后一句“这是 decode-only，不是 request throughput”。
2. 消融：A1 1.06、A2 1.13、A3 2.62/2.78；最后一句“所以收益不能只归因于 kernel”。
3. 正确性：50/50、1/50、full-state 5/5；最后一句“graph 不是数值捷径”。
4. 跨 checkpoint：两个独立 pin、独立种子；最后一句“这不是单次偶然”。
5. E36：1.007–1.386，prefill 4.2–34.1 s；最后一句“下一个瓶颈是 prefill”。
6. 分析：什么会推翻结论/什么没解决；不要重复数字。

### 6.6 Conclusion + Limitations

- Conclusion 回答引言的问题，重申 2–3 个数字和边界；不要写展望清单。
- Limitations 只写局限：decode-only、prefill、两个 checkpoint、单 GPU、E36 n=1/cell、质量未证明。不要加新结果/新方法。

---

## 7. 词汇与句式：ACL 家族常见写法

### 7.1 高频动词

- 讲问题：suffer from, remain challenging, is limited by, fail to, overlook, is not well-suited for
- 讲方法：we propose, we introduce, we present, we design, we build, we isolate
- 讲证据：we find, we observe, we show, results show, experiments reveal, we attribute
- 讲边界：we do not claim, remains unexplored, is orthogonal, we leave … to future work

### 7.2 句式

- **转折句**：`However, this comes at a cost:` / `Yet, it remains unclear whether…` / `This is problematic because…`
- **观察句**：`Our key observation is simple:` / `We observe that…` / `This suggests that…`
- **机制句**：`This matters because…` / `As a result, …` / `This removes the need to…`
- **证据句**：`We isolate this effect by…` / `The gap between A and B shows…` / `This rules out the alternative explanation that…`
- **边界句**：`This is not a claim that…` / `We scope the result to…`

### 7.3 避免

- 泛泛开头：“随着大模型的发展”“has attracted increasing attention”
- 空泛形容词：“novel”“powerful”“significant”没有具体机制/数字
- 组件清单：“第一个组件…第二个组件…”没有 failure mode
- 结果堆砌：连续给数字，不解释“这个数字排除了什么解释”
- 过度声明：“all linear attention”“state-of-the-art”“lossless quality”

---

## 8. 对当前中文稿的诊断

当前 `acl-zh/paper-zh.html` 的主要问题不是数字，而是“论证结构”：

1. **引言像背景介绍，不像问题陈述**：前两段在讲模型与已有工作，第三段才出现 gap；读者不知道“为什么现在必须解决这个问题”。
2. **Methods 像组件说明书**：四个“第一个/第二个/第三个/第四个组件”，每个都从“是什么”开始，而不是“它消除哪个 failure mode”。读者看不到设计推导。
3. **Results 像表格解释**：先说数字，再解释 50/50、full-state；缺少“这个结果排除了什么解释”的句子。A1/A2 的 1.06/1.13 没有被用作“排除 kernel-only 解释”的证据。
4. **E36 像附录**：没有承担“指出下一个瓶颈”的叙事功能。
5. **每段没有“点题”**：段落结尾很少回到中心问题“如何让 stateful decode 成为 graph-safe runtime”。
6. **头重脚轻**：Introduction/Related Work 占比偏高，Methods/Experiment 的机制与实验设计不够厚。

---

## 9. 新论文的故事线蓝图

### 9.1 中心问题

> 在 batch-1 Gated DeltaNet 解码中，为什么 CUDA Graph 不能直接工作？要让逐 token 变化的 recurrent state 成为可回放的固定执行图，runtime 需要改变什么？

### 9.2 中心论点

> 瓶颈不是单个 kernel 的算术速度，而是 **state ownership**：现有系统把 S/conv history 当作每步可重新分配的临时张量；把 state 变成固定地址、原位更新的持久对象后，graph replay 才能成立，decode TPOT 才能从 kernel-only 的 1.06–1.13× 提升到 2.62–2.78×。

### 9.3 五段引言（可直接按此写）

1. **场景**：batch-1 GDN 每 token 更新 S/conv；一长串小操作重复启动；问题不是 FLOPs，而是 state 如何被执行。
2. **已有进展**：架构线改变 recurrence；kernel 线让算子更快；serving 线让请求调度更好；但它们都把 state 当临时张量。
3. **gap**：CUDA Graph 需要稳定地址；eager decode 每步重绑定 S/conv/token/logits；融合一个 kernel 不能解决多层 state 生命周期。PyGraph/Execution-State Capsules/FlashInfer 各解决了什么，但都不是 GDN 稳态 decode 的 state ownership。
4. **观察与设计**：state 形状/容量不变，只有数值变；固定地址 arena、常驻 token buffer、原位更新、融合短卷积、capture/replay；canonical prefill 只是控制。
5. **证据**：A1 1.06×、A2 1.13× 说明 kernel-only 不够；A3 2.62/2.78 说明 state ownership + graph 才是杠杆；50/50、5/5、双 checkpoint；E36 指出 prefill 是下一个瓶颈。

### 9.4 每个 Results 段落的“点题句”

- 主结果段末：`这说明收益不是来自某个 kernel 的偶然加速，而是来自 state 生命周期的改变；下一段用四臂分解排除 kernel-only 解释。`
- 消融段末：`A1/A2 的上限只有 1.06–1.13×，因此 2.62–2.78× 不能被解释为“kernel 更快”；它只能来自 graph 与 state ownership 的组合。`
- 正确性段末：`如果 graph 只是跳过计算，它不会在 50/50 与 full-state 5/5 上精确一致；因此速度不是数值捷径。`
- 跨 checkpoint 段末：`两个独立 pin 的 checkpoint 都复现同一分解，说明这不是单次调参的偶然。`
- E36 段末：`请求级增益被 4.2–34.1 s 的 prefill 稀释；这正好指出下一个必须解决的瓶颈，而不是否定 decode 的贡献。`

---

## 10. 大改检查表

每改完一个章节，用下面 6 个问题审：

1. 这一节的第一段是否在回答“为什么这个问题重要”？
2. 每一段的第一句是否是一个 claim/question，而不是“第 X 个组件”？
3. 每个方法组件是否对应一个 failure mode，并说明 property？
4. 每个结果段是否先给结论，再给证据，再解释“排除了什么解释”？
5. 每个段落最后一句是否回到中心问题/引出下一段？
6. Introduction + Related Work 是否 ≤1.5 栏，Methods + Experiment + Results 是否占主体？

---

## 11. 参考的精读样例（用于模仿结构，不抄句子）

- **EcomScriptBench（ACL 2025）**：场景→已有 LLM 能力→具体三难→任务定义→方法→数据集/实验；gap 句非常具体（不能同时规划与检索、语义不匹配、缺少 benchmark）。
- **CheckEval（EMNLP 2025）**：已有 LLM-as-a-Judge→rating inconsistency→归因于主观标准 + Likert→CheckEval 的 binary checklist→相关性/一致性/方差结果。
- **zFLoRA（EMNLP 2025）**：多 adapter 部署→参数 <1% 但 latency 不成比例→融合低秩 adapter→跨模型/任务/硬件 latency。
- **Cross-MoE（EMNLP 2025）**：文本+时序融合→现有方法 oversimplified→Cross-Ranker + MoE→MSE/计算开销/参数。
- **PEARL（EACL 2024）**：长文档推理→CoT 不适合→action mining/plan/execute→QuALITY 上的对比与消融。
- **HARP（NAACL 2025）**：不同 token 计算需求不同→统一计算浪费→不确定处 pause/reframe→性能与 2× 速度。

这些样例的共同点：**先让读者看到一个具体失败，再让方法成为对那个失败的直接回答；每个结果都回答一个“所以呢”。**
