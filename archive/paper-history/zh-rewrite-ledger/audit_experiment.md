# ACL 实验设计审稿 — §4 实验 + 表 1

**Verdict: REVISE**（大改 §4 的因果归因与计时边界；主实验不需要重跑）

**Scope**: `acl-zh/paper-zh.html` §4（第 123–140 行）与表 1；对照 `paper-new/main.tex` §4、`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V6.md`、`PHASE_III_KESTREL_PROTOCOL.md`、`E32`、`E34`、`E36`，以及 `triadic-gdn-inference/` 的 harness、arena 与 v6/Kestrel 原始 JSON。
**Read-only**: 未修改论文、协议或 artifact；只写本报告。

---

## 0. 总结论

主数字是干净的：2.621×/2.782×、A1 1.056×、A2 1.126×、A3 vs A2 2.328×/2.468×、50/50、5/5、200/200、1,658 MiB 都与 E32/E34 和原始 JSON 一致。§4 的问题不是“数字不对”，而是**它讲了一个四臂实验并没有完全支撑的因果故事**。

最核心的三点：

1. **A0–A2 已经共用固定地址 arena**。`GDN340MArenaSession` 在每个臂里都创建 `StaticStateArena`；A0/A1 也把 `S` 原位写入、把 conv 历史 `copy_` 回同一缓冲（`src/models/gdn340m_arena.py:21-40, 101-110, 127-142`）。A3 相对 A2 只增加 CUDA Graph。因此 **A2→A3 的 2.328×/2.468× 是 graph replay 的增量，不是“state ownership”的增量**；state ownership 是四个臂的共同前提。
2. **A0 不是 Fig. 1 左侧那条“每 token 重分配/绑定”的 eager 路径**。A0 是 arena 上的 two-pass Triton kernel + eager launch（`src/kernels/triadic_decode_two_pass.py:1-11`）。“eager”在这里只指“没有 CUDA Graph”，不是“纯 PyTorch/torch eager”。文字写成“eager Torch 执行”会让审稿人误以为基线是朴素实现。
3. **Kestrel 是同一家族 340M GDN 的微调**（E34:9 称其为 GDN-340M fine-tune；`checkpoints/gdn340m_kestrel/README.md` 的 `base_model` 是 `linear-moe-hub/Gated-Deltanet-340M`，同属 340M GDN），不是独立训练的第二个模型。“两个独立检查点/相互独立的证据”是过度声明；它至多是“同一家族、独立 pin 的第二次复现”。

### 0.1 已经做得好的地方

- 数据集明确写了模型、几何、checkpoint SHA、受控 token，并明确说“不是自然语言 benchmark”（`paper-zh.html:125`）。
- 基线显式写成 A0–A3 阶梯，而不是四个孤立配置；FLA 只作语义 oracle、不作速度基线（`:127`）。
- 设计厚度在 ACL 系统论文里是少见的：50 seeds、5 full-state、6 warmups、static input、randomized order、upper median、10k bootstrap、median sensitivity、1.2 gate、correctness/health 都在（`:129`）。
- 结果段披露了 baseline 的 1/50 token 分歧，并区分了 state-chain digest 与 full-state；但对 A1 的分歧与 A0/A1 的 state/logit 差异说得不够（见 §5）。
- 请求实验明确标注 exploratory、单测量、tensor staging 敏感性（`:177`）。

### 0.2 逐项核对

| 检查项 | 结论 | 关键证据 |
|---|---|---|
| 模型、checkpoint SHA、几何、tokenizer、受控 token | **部分通过**：模型/SHA/几何/token 来源说清；tokenizer/config SHA 只在 artifact，未进正文/表 1；prompt 未落哈希 | E32:6；E34:6-8；`gdn340m_wp0_geometry_v2...json`；v6 JSON 只有 `seed`/`first_token` |
| A0–A3 是否因果阶梯、每臂差异 | **部分通过/需重写**：形式上阶梯；但 A0 描述错、arena 是共同前提、A0/A1 kernel 配置不同 | `p8_gdn340m_four_arm.py:41-46`；`gdn340m_arena.py:21-40`；`triadic_decode_two_pass.py:1-11` |
| 实验设计厚度 | **形式通过，理由不足**：127+1+16、6 warmups、static、random、50、5、upper median、10k、median sensitivity、1.2、health 全在，但多数只是 protocol 复述 | `paper-zh.html:129`；V6:16-39；Kestrel:25-38 |
| 计时边界（argmax/static token write/prefill/capture） | **部分通过**：decode-only 说清；argmax、`fill_`、host sync、capture 的冷/热边界未说 | `p8_gdn340m_four_arm.py:110-128`；E36:13-17 |
| 是否仍像 protocol 复述 | **是**：Dataset/Baseline/Design 三段都以“我们用了什么”为主，缺“这排除了什么替代解释” | `paper-zh.html:125-129` |
| 正确性 | **需补锚点**：graph==A2 是自指的；FLA oracle 数字没进论文；A0/A1 分歧被严重低估 | `paper-zh.html:161`；E32:26-30；v6 JSON |
| 表 1 | **需补强**：缺 tokenizer/config SHA、vocab、precision、seed ranges；peak 与表 3 重复；SHA 前缀歧义 | `paper-zh.html:131-140`；E32/E34 |
| 请求实验 | **边界需补**：未说 A2 vs A3、warm/cold capture、prefill 是 stepwise FP32 fallback、text source | E36:13-17；`gdn340m_real_request_L128...json` |

**不在本报告范围**：语义质量/下游任务、prefill 性能优化、Kestrel WP6 的完整 L×N 矩阵、v1–v5 quarantine 的完整性。这些需要单独的 quality/prefill/artifact 审计；本报告只审 §4 的实验设计与表 1 的可核验性。

---

## 1. §4.1 数据集（`paper-zh.html:125`）— 8 条

**1. 把“两个独立检查点”改成“两个分别 pin 的检查点（同家族 340M GDN + 一个微调）”。**
现状：`:125` 写“两个独立固定检查点”，`:175` 写“相互独立的证据”。E34:9 称 Kestrel 是 GDN-340M fine-tune；Kestrel README 的 `base_model` 是 `linear-moe-hub/Gated-Deltanet-340M`，同属 340M GDN。建议改为：“两个分别 pin 的检查点：GDN-340M 与同家族 340M GDN 的微调 Kestrel；两者共享同一模型家族，但权重、tokenizer 与 pin 独立。”结果段把“independent evidence”改为“a second replication on a separately pinned fine-tune”。不要用“independent”形容训练独立性——这会把一个诚实的复现实验变成容易被攻击的过度声明。

**2. 把 tokenizer 与 config SHA 放进正文/表 1，而不是只说“见清单”。**
WP0 geometry JSON 与 E34 已有值：GDN tokenizer `1d5b9634c23bdd4540f633d327120e1fa4b57a2a723a56d7a92debfc4d15c061`，config `23021837…`；Kestrel tokenizer `a2699839c243202a04a90537576fc719283f638e90fe80feb469888275289575`，config `69958e38…`。建议表 1 加两行（前缀即可，全文放 artifact）。数据集属性不应只存在于“随文发布的清单”里；ACL 审稿人通常不会去翻 artifact 才能确认 tokenizer。

**3. 记录每个 seed 的 128-token prompt 哈希，而不只是 seed 和 first token。**
v6 JSON 的每条结果只有 `seed`、`arm_order`、`first_token`，没有完整 prompt 的 SHA；`torch.randint(0, 32000, (1, 128), device="cuda")` 依赖 CUDA RNG（`p8_gdn340m_four_arm.py:198-202`）。建议：每个 seed 写入 prompt SHA256（或把 50×128 token 数组作为 artifact），并优先用 CPU generator；正文加一句“the same 128-token sequence is used for all four arms”。否则“fixed seed”只在同一 CUDA/driver 版本内可复现。

**4. 定义“相同精度”到底是什么。**
实际是 S/C 为 FP32，q/k/v 在 recurrent kernel 内 cast 到 BF16，logits 为 FP32（`gdn340m_arena.py:23, 118-137`）。建议明确写：“S/C FP32; q/k/v cast to BF16 inside both recurrent kernels; logits FP32; `TRITON_DEFAULT_FP_FUSION=0` in all arms.” 这既解释“same precision”，也告诉复现者哪些 dtype 不能改。

**5. 解释“为什么随机 token 对 runtime 比较是有效的”，而不只是“这不是 NL benchmark”。**
建议加一句机制理由：“decode 的控制流与 token 值无关；token 值只改变数值，且四个臂使用同一序列，因此配对比较测的是 runtime path，而不是语言质量或数据分布。” 这句话把免责声明变成设计理由，也预先回答“随机 token 是否会让模型走不同分支”的质疑。

**6. 解释 340M 名字与 380.68M 参数的口径。**
正文写“GDN-340M 具有 3.8068 亿参数”，读者会以为名字和数字矛盾。建议脚注：“340M is the family name; the instantiated model has 380.68M parameters including embeddings/lm_head. Kestrel ties `lm_head` to the embedding, so its instantiated count is also 380.68M (the tied copy is materialized by the adapter).” 如果论文想报“唯一权重”，需要另给口径；不要混用。

**7. 点名请求实验的文本来源。**
E36 用的是 `PAPER_DRAFT.md`（SHA `dcc3acac111415a90b8707fddd3a4a695445574f4cb00bc00e8fce0513b7dcea`），不是泛泛的“单一文档”。建议在 §4.1 或 §5 写：“one English Markdown document (the project draft; SHA …), truncated to L tokens; a convenience sample, not a benchmark and not the Kestrel multi-hop task format.” 否则审稿人从 artifact 发现“真实文本”是论文自己的草稿，会觉得不自然。

**8. 给出每个检查点的 seed 范围。**
E32：GDN confirmatory `20266802–20266851`，full-state `20266902–20266906`；E34：Kestrel confirmatory `20266402–20266451`，full-state `20266502–20266506`。建议在 §4.3 或表 1 写明；这能支持“fresh seeds / no reuse”的主张，也方便审稿人核对。

---

## 2. §4.2 基线（`paper-zh.html:127`）— 8 条

**1. 改写 A0：它不是“eager Torch”，而是 two-pass Triton kernel + eager launch。**
`triadic_decode_two_pass.py:1-11` 的 docstring 明确写：“Two-pass Triton baseline … performs two full state reads per token: pass 1 decayed-state key contraction → delta scratch; pass 2 decayed-state query contraction, output, state update/writeback.” 建议改为：“A0 is the two-pass Triton recurrent baseline in eager launch mode: pass 1 computes the decayed-state key contraction; pass 2 computes the query/output and writes state. The short-conv path is the reference `torch.cat` implementation. ‘Eager’ here means no CUDA Graph, not pure PyTorch.” 这句话同时解释“two-pass”和“eager”，否则 A0 看起来像一个被弱化的基线。

**2. 明确写出：A0–A2 已经共享固定地址 arena，A3 只加 graph。**
`GDN340MArenaSession.__init__` 对所有臂都创建 `StaticStateArena`（`gdn340m_arena.py:21-40`）；A0 的 two-pass kernel 与 A1 的 fused kernel 都把 `S` 原位写回，conv 历史通过 `buf.conv_hist.copy_` 写回（`:101-110, 127-142`）。因此四臂阶梯实际隔离的是：(i) recurrent kernel，(ii) short-conv path，(iii) graph replay。建议把 `:127` 的“A2→A3 检验 state ownership 改造后的图回放”改为：“A2→A3 isolates graph replay on an already fixed-address state; state ownership is a common precondition of all four arms, not a separate treatment arm.” 这是本审稿的 P0。

**3. 披露 A0/A1 的 kernel tile 配置差异。**
A0 调 `triadic_decode_two_pass(..., block_v=8, num_warps=4)`；A1/A2/A3 调 `triadic_decode_fused(..., block_v=16, num_warps=8)`（`gdn340m_arena.py:118-137`）。所以 A0→A1 同时改变了“两次 state read vs 一次”和 tile/warp 配置；1.056× 不能完全归因于单次 state read。建议披露两者配置，并说明它们是各自的最佳稳定配置；如果可能，补一个 A0 bv16 的敏感性（或引用 E6 sweep）。否则审稿人会问“基线是否被弱化”。

**4. 把 A1→A2 的机制说全：既融合短卷积，也去掉每步 conv 临时张量。**
A0/A1 的 `hist = torch.cat([buf.conv_hist, p.unsqueeze(1)], dim=1)` 每步生成 `[B,W,C]` 临时张量，再 `copy_` 回 arena（`:107-110`）；A2 的 `fused_conv_update` 原位写。建议写：“A1→A2 removes both the multi-kernel conv and its per-step temporary window allocation.” 这不是削弱结果，而是让“短卷积”这个 rung 的机制完整。

**5. 给 state ownership 加一个负对照，或者改写主张。**
现在四臂里没有“有 graph、无 arena”或“有 arena、无 graph”的独立对照：A2 是 arena 无 graph，A3 是 arena + graph；“无 arena、有 graph”要么 capture 失败，要么回放到 stale address，这正是负对照要验证的。建议二选一：
- (a) 跑一个负对照：用 dict/list state 直接 capture，报告 capture 失败/地址失效/输出错误。这是“为什么必须固定地址”的最直接证据。
- (b) 如果来不及，改写为：“graph replay is only feasible/stable on the fixed-address arena; the measured 2.33×/2.47× is the graph increment on top of an already state-owned path. The experiment excludes kernel-only, not state-ownership-only.”
不要保留 `:146` 的“只能来自 state ownership 改造与 graph 回放的组合”，也不要在 Related Work `:66` 写“用四臂分解证明它是收益的主要来源”。四臂分解证明的是 graph replay 的增量，不是 state ownership 的加性贡献。

**6. 解释为什么 A3 加在 A2 上，而不是 A0 上。**
这是一个好设计，但论文没解释。建议加一句：“We add graph replay to A2 rather than A0 so that the A2→A3 contrast changes only the launch mode, not the recurrent or conv kernels; this is the clean graph increment.” 这句话把“四个配置”变成“一条有控制的阶梯”。

**7. 把 FLA oracle 的数字放进 §4，而不是只留一个引用。**
现在 `:127` 只说 FLA 是 semantic oracle，`:161` 只证明 graph == A2；读者无法判断 A2 本身是否实现了目标 recurrence。E32:26-30 有完整数字：32-token FLA reference，**GDN** max positional logits rel-L2 **1.83e-6**、24 recurrent states **9.46e-7**、conv histories **5.85e-7**；**Kestrel** max logits rel-L2 **6.26e-7**、top-1 agree；两者 top-1 **100%**，tolerance **1e-2**。建议在 §4.2 或 §4.3 加一句：“A 32-token FLA oracle check anchors the semantics; the graph-vs-A2 checks then test capture/replay fidelity.” 没有这句，“graph 不是数值捷径”只是“graph == A2”，不是“A2 == 模型”。

**8. 把“因果阶梯/因果证据”降级为“机制阶梯/执行路径分解”。**
四臂只对三个执行路径因素做因果识别；state ownership 没有被单独变化。建议用“mechanism ladder”或“execution-path decomposition”；如果保留“causal”，限定为“causal for the execution-path factors we vary”。这比现在的“整篇论文的因果证据”（`:146`）更经得起审稿。

---

## 3. §4.3 实验设计（`paper-zh.html:129`）— 8 条

**1. 把 protocol 清单改成“控制 → 排除什么”的写法。**
现在 `:129` 是一串事实：硬件、127+1+16、6 warmups、static、random order、50 seeds、5 full-state、upper median、10k bootstrap、median sensitivity、1.2 gate、health。建议每句加一个“this rules out …”：
- static token buffer + cache reload → per-step input allocation / stale state between arms；
- randomized arm order → fixed-order thermal/clock drift；
- 50 paired seeds → prompt luck / run-to-run drift；
- upper median of 16 → a single slow step driving TPOT；
- 10k paired bootstrap → sampling noise without normality assumptions；
- 1.2 gate → kernel-only explanation（见第 6 条）；
- full-state 5 seeds → capture/replay drift accumulating over steps；
- two checkpoints → single-checkpoint artifact。
每句只需 8–12 个词，但整段的性质会从“protocol 复述”变成“设计论证”。

**2. 补全硬件/软件栈。**
现在只有 RTX 3050 Ti Laptop 4GB、SM86、PyTorch 2.14.1+cu130、Triton 3.9.0、Windows。建议补：Python 3.12.16、CUDA 13.0、Windows 11 build 26100、FLA commit `7e68f3d9ae3a511884eb82b29d5b4f15ef632e10`、`TRITON_DEFAULT_FP_FUSION=0`。最后一项不是可选项：所有脚本都强制它（`p8_gdn340m_four_arm.py:25-26`），它保证四个臂走同一数值路径；不写，复现者可能得到不同的 Triton 融合行为。

**3. 把计时边界写成一句/一张小表。**
建议明确四件事：
- prefill：不 capture、不计时；canonical stepwise FP32，所有臂共享；
- capture：不计入 decode TPOT；capture 成本约 20–25 ms，只在请求实验的 cold 行出现；
- token write：`static.fill_(cur)` 在计时区间内，但在 captured graph 外；
- argmax：`logits.argmax` 在计时区间内，也在 graph 外；`nxt.item()` 在 `t1` 之后，host sync 计入 wall；
- wall-clock 是主指标；CUDA-event 比值 2.633×（DA:17）与 wall 2.621× 一致。
这段能直接消除“graph 是不是只赢在 host overhead / 是否把 argmax 算进去”的疑问。`p8_gdn340m_four_arm.py:110-128` 是准确依据。还有一个措辞后果：graph 步仍有 `fill_` + graph launch 两次 launch，graph 不是“零 launch”；说清这一点，避免读者把“消除重复启动”误读成“消除所有启动”。

**4. 主动说明 A3 的“额外一次 forward”。**
`capture()` 在 3 次 warmup 后，在 `torch.cuda.graph(g)` 内再执行一次 `sess.decode_step(static)`（`p8_gdn340m_four_arm.py:67-78`）。所以 A3 实际做了 7 次 forward（3 base + 3 capture warmups + 1 captured），eager 臂 6 次。E32:44 已解释 captured forward 不计入 6 次、且 capture 后 reload cache；论文只写“六个计时前步骤”，审稿人会怀疑 A3 多一次预热。建议加脚注：“A3 executes one additional forward inside capture; the canonical cache is reloaded after capture and before timing, so it cannot affect the timed state; it is not counted among the six.” 这是公平性问题，主动说比被问出来好。

**5. 把统计量说清楚：per-seed upper median、across-seed median、median sensitivity 是三件事。**
建议写：“For each seed and arm, the 16 step wall times are sorted and the 9th (upper median) is that seed’s TPOT. Table values are the median of the 50 per-seed TPOTs. The ‘median sensitivity’ is the median of the same 50 per-seed ratios — an aggregation check, not a different per-seed statistic.” 然后加一个真正检验 upper-median 选择的敏感性：reviewer 从现有 `wall_ms_all` 重算，per-seed median-of-16 的几何平均是 **2.606×（GDN）/ 2.762×（Kestrel）**；mean-of-16 是 **2.725×/2.875×**。这说明 9th-of-16 是保守选择，不是结果来源。若采用，需 DA 复核后再入论文。

**6. 给 1.2 gate 一个设计理由。**
1.2 不是随便的门槛：A2 的 95% CI 上界是 1.141/1.145，1.2 在 fusion-only 上限之上。建议写：“The gate is set above the fusion-only ceiling (A2 upper CI 1.141/1.145), so a pass cannot be explained by kernel fusion alone.” 这样 gate 从“任意阈值”变成“排除 kernel-only 的设计工具”。如果 1.2 原本是别的预注册理由，照实写；不要事后补一个听起来合理的理由。

**7. 给 127+1+16、50、5 以设计理由，而不只是数字。**
- 127 prefill + 128th as first decode：把计时起点放在 prefill/decode 边界，所有臂从同一 127-token state 出发；
- 16 decode steps：给 upper median 16 个样本，并匹配短生成场景；capture 成本不计入；
- 50 paired seeds：CI 半宽约 0.03×，配对消除 prompt 难度方差；
- 5 full-state seeds：这是 exactness check，不是统计估计；任何 mismatch 都会是确定性的。
这几句能把“厚度”从“我们做了很多”变成“每个数字都有功能”。

**8. 把 quiet run 与 CV 写进来。**
EA:12 记录了 03:06:55–03:12:35 的 quiet run；DA:24 给出 baseline CV **4.0%**（v5 污染时 **29.2%**）。reviewer 从 JSON 重算：baseline CV **3.97%/4.61%**，graph CV **0.15%/0.13%**（GDN/Kestrel）。建议加一句：“Timing runs had no concurrent GPU jobs or heavy I/O; one prior run with concurrent audit load was discarded (baseline CV 29% vs 4% in the reported run). Graph TPOT CV is 0.13–0.15%, so the ratio is not baseline jitter.” 这直接排除“机器抖动造成 2.6×”的替代解释。若不想进正文，至少放 artifact footnote。

---

## 4. 表 1（`paper-zh.html:131-140`）— 6 条

**1. 加 tokenizer SHA 与 config SHA，删掉 peak allocation。**
表 1 现在有 checkpoint SHA 与 peak allocation，却没有 tokenizer/config SHA；peak allocation 又在表 3 出现，重复且不是 checkpoint 属性。建议：表 1 加 `Tokenizer SHA`（GDN `1d5b9634…`，Kestrel `a2699839…`）与 `Config SHA`（`23021837…` / `69958e38…`）；peak 只留表 3。

**2. 加 vocab、precision 与 seed ranges。**
表 1 应能独立回答“这是哪个模型、什么精度、跑了哪些种子”。建议加 `Vocab 32k`、`Precision: S/C FP32, kernel BF16, logits FP32`、`Confirmatory seeds` 与 `Full-state seeds`（或放 caption）。现在这些信息散在正文/artifact，表 1 不能自足。

**3. 把 SHA 标成前缀，不要看起来像完整哈希。**
`57845cde` 只有 8 hex；正文是 `57845cde...e41551`。建议表 1 写 `57845cde…e41551` / `9a4ef958…65f52`，并在 caption 注明“full 64-hex SHA256 in the released manifest”。否则审稿人可能把 8 hex 当成完整 SHA。

**4. 加一行 provenance，明确 Kestrel 是微调。**
建议 `Provenance` 行：`GDN-340M: base checkpoint`；`Kestrel: fine-tune of a same-family 340M GDN; tied embeddings`. 这与 §4.1 的修正一致，也解释为什么两个模型同几何但 tokenizer/config SHA 不同。

**5. 说明参数计数口径与 tied copy。**
表 1 两列都写 380.68M；Kestrel 的 `lm_head` 是 TIED_COPY，实例化时仍占一份拷贝（E34:20），所以峰值与 GDN 相同。建议脚注：“380.68M is the instantiated count; Kestrel’s tied `lm_head` is materialized as a copy, so the runtime footprint matches GDN-340M.” 如果论文要报唯一权重，另给数字；不要两种口径混用。

**6. 让表 1 体现论文的核心对象：state arena。**
现在表 1 只有“Peak allocation 1,658 MiB”，却没有 `S`/`C` 的 footprint。建议加一行：`State arena: S 24 MiB + C 0.9 MiB`（按 24 层、S 1×4×1×256×256、C 1×3×3072 计算），或至少写 per-layer shapes。state ownership 是论文的中心，表 1 应该让读者一眼看到“固定地址池有多大”，而不是只看到峰值显存。

---

## 5. §5 正确性段（`paper-zh.html:161`）— 7 条

**1. 消除“baseline 与 fused eager 各有 1/50 token 分歧”的歧义。**
从 v6 JSON 重算（reviewer，不是论文数字）：
- GDN：A0 token 1/50；A1 token **0/50**；A2 0/50。
- Kestrel：A0 1/50；A1 1/50；A2 0/50。
这句话有两种读法：(a) per-checkpoint，则 GDN A1 是 0/50，“各有 1/50”不成立；(b) 跨两个 checkpoint，则 baseline 的 1 次在 GDN、fused eager 的 1 次在 Kestrel，“各有 1/50”成立但极易误读。无论哪种，建议给出 per-arm 计数：“GDN: A0 1/50 (seed 20266841), A1 0/50, A2 0/50; Kestrel: A0 1/50 (20266448), A1 1/50 (20266448), A2 0/50.” 表 3 加一行 `A1 分歧` 或脚注。另可补一句：GDN 的 token 分歧发生在 decode index 10，首个 token 四臂一致（DA:28）——这能把“1/50”从模糊的“有时会错”变成“晚一步的数值分歧”，对论文有利。

**2. 披露 A0/A1 的 state digest 与 first-logit 分歧，而不只是 token。**
同一重算：GDN A0 state 50/50、first-logit 48/50；A1 state 50/50、first-logit 13/50；Kestrel A0 50/50、40/50；A1 50/50、14/50；A2 全部 0/50。也就是说，**只有 A2/A3 是逐位一致的；A0/A1 在 state digest 上每个 seed 都不同，first logit 也大多不同**。这不是错误，而是 A0/A1 与 A2/A3 在 recurrent 和/或 conv 的 reduction order 不同所导致的预期结果；但现在的“1/50 token 分歧 + 不把四臂描述为逐位完全相同”严重低估了差异。建议写：“Only A2 and A3 are bitwise-identical on the reported checks; A0/A1 differ from A2/A3 in the recurrent and/or conv reduction order, so their state digests differ on every seed and their first logits on most seeds. Token sequences still agree on 49–50/50. This is expected and is why the exactness claim is scoped to graph-vs-A2.” 这样审稿人不会在 artifact 里发现“50/50 state divergence”后怀疑论文藏了东西。

**3. 加 FLA oracle 作为语义锚点。**
见 §2 第 7 条。把 oracle 放在正确性段开头：“The arms implement the intended recurrence: a 32-token FLA oracle check gives GDN logits rel-L2 1.83e-6, 24-state 9.46e-7, conv 5.85e-7; Kestrel logits rel-L2 6.26e-7; both top-1 100%, tolerance 1e-2. The graph-vs-A2 checks then establish capture/replay fidelity.” 没有这个锚点，“graph 不是数值捷径”只是“graph 复制了 A2”。

**4. 说明 full-state 的比较对象、步骤与张量。**
现在只说“步骤 1/2/4/8/16 的完整 logits、完整 S 与完整卷积历史，五个种子全部通过”。应写：“graph vs fused-conv eager (A2), 5 seeds, 24 layers, full logits + full S + full C at steps 1/2/4/8/16; 600 S + 600 C + 25 logits comparisons, all SHA equal, max rel-L2 0.0.” 这样读者知道它不是“五个种子 vs 参考模型”，而是“graph vs A2 的捕获/回放保真度”。

**5. 拆开 health 行，不要把 run-level exit code 写成 per-row。**
`paper-zh.html:129` 说“进程正常退出时，该执行臂行才记为健康”，但 `exit_code` 是 run-level；per-row 检查是 `pointer_stable`、`logits_finite`、`all_steps_finite`。表 3 的“健康 / 指针行 200/200”把两件事混在一起。建议拆成 `Pointer-stable rows 200/200`、`Finite rows 200/200`、`Run exit 0`；并区分 `first-logit finite` 与 `all-step finite`。

**6. 统一术语：runtime-path equivalence、capture/replay fidelity、numerical correctness。**
`paper-zh.html:129` 已经说“上述检查建立的是运行时路径等价性，不构成质量结论”，这是对的；但 `:161` 又说“图路径不是数值捷径”，把三件事混在一起。建议：
- graph vs A2 50/50 + full-state 5/5 = **capture/replay fidelity**；
- FLA oracle = **semantic correctness**；
- 两者都不等于 **quality**。
这样“不是数值捷径”才有准确含义。

**7. 补一句 state-chain digest 的构成。**
DA:29 指出 50-seed `state_chain` 是每层 8 个 summary scalar（S/C 的 norm、mean、max、min）的 17 项 digest，不是 full tensor。论文说“逐层摘要”还不够；建议写“per-layer 8-scalar digest, 17 entries”，并明确 full-tensor equality 只来自 5-seed full-state。否则“50/50 state-chain”容易被读成“50/50 全状态相等”。

---

## 6. §5 两个检查点段（`paper-zh.html:175`）— 5 条

**1. 把“相互独立的证据”改成“同一家族、独立 pin 的第二次复现”。**
`:175` 写“两个检查点是相互独立的证据”。E34:9 称 Kestrel 是 GDN-340M fine-tune；README 的 `base_model` 是 `linear-moe-hub/Gated-Deltanet-340M`，同属 340M GDN。它不是独立训练的第二个模型。建议改为：“The two checkpoints are separately pinned members of the same 340M GDN family, one of which is a fine-tune. This is a second replication, not independent training evidence.” 这样既保留“不是单次偶然”的结论，又不把“独立 pin”偷换成“独立训练”。

**2. 删除“不同初始状态哈希”作为独立性证据。**
不同 prompt/seed/checkpoint 自然会得到不同初始状态哈希；这不是独立性的证据，反而会让审稿人觉得论据在凑数。建议改成可核验的差异：不同 checkpoint SHA、不同 seed ranges、tied vs untied embeddings、不同 tokenizer/config SHA、独立 pin。初始状态哈希可以留在 artifact，不必写进正文。

**3. 明确 Kestrel 能排除什么、不能排除什么。**
它能排除“2.62× 只是 GDN-340M 某一个 pin 的偶然”和“tied embeddings 会破坏 runtime”的担心；它不能排除同架构家族共性、训练数据效应、或两个 checkpoint 共享的 runtime bug。建议写：“Kestrel rules out a single-pin artifact and shows the decomposition survives tied embeddings; it does not establish cross-architecture generality or quality.” 这与 Limitations 的 scope 一致。

**4. 把“state ownership 的收益”改为“graph replay/runtime 的收益”。**
`:175` 最后一句说“state ownership 的收益不是某一个 checkpoint 的偶然”。这与 §4 的归因问题相同：两个 checkpoint 复现的是 A3 相对 A2 的 graph increment，不是 state ownership 的独立效应。建议改为“the graph-replay benefit replicates on both checkpoints”，或“the runtime decomposition replicates”。

**5. 保留“不 average”，并解释为什么两个 checkpoint 足以支持这个有限结论。**
现在的“分开报告、不做平均”是对的；但需要一句“为什么两个就够”：两个 checkpoint 的 embedding tying、tokenizer/config SHA、seed range 都不同，足以检验“分解是否依赖单一 pin”；它们不是随机样本，所以不能做总体推断。建议写：“We report the two separately and do not average: they are two fixed pins, not a sample. Their agreement supports a checkpoint-robust decomposition, not a population claim.” 这句话把“两个 checkpoint”从数量问题变成推断范围问题。

---

## 7. §5 请求段（`paper-zh.html:177`）— 6 条

**1. 说明请求实验比较的是 A2 vs A3，不是 A0 vs A3。**
E36:15 明确：“Decode: fused short-conv eager (A2) vs CUDA Graph (A3).” 因此 1.007–1.386× 是 **graph replay 在请求级的增量**，不是 StateArena 相对 A0 的 2.62×。建议写：“Both arms share tokenizer and prefill; only the decode path differs (A2 vs A3). The request ratios therefore measure the graph increment, not the full StateArena speedup.” 否则读者会把 1.386× 误读成端到端 2.62× 的稀释版。

**2. 写清 warm vs cold、capture 的边界。**
E36 的 warm request 不含 capture；cold request 含 model load + capture。capture 约 20–25 ms（E36:17）。E36 只用 **2 次 decode warmup**，不是 confirmatory 的 6 次；每个 cell 一次测量。建议：“Warm requests exclude capture; cold requests include model load and capture and gain only 1.006–1.198×. The warm request total includes tokenizer, prefill, and decode; the request study uses 2 decode warmups and one measurement per cell, unlike the 6-warmup confirmatory protocol.” 这样“请求总时间包含分词、prefill 与解码”不会让读者以为 capture 也被摊进去，也不会误以为请求实验复用了 confirmatory 的 warmup。

**3. 把 prefill 是 stepwise FP32 fallback 说清楚，并把“prefill 是下一个瓶颈”改成条件句。**
E36:14 明确 prefill 是 canonical stepwise FP32 reference；E36:59 说它是 SM86 shared-memory limit 下的 correctness-first fallback。也就是说，4.2/16.3–17.3/33.9–34.1 s 的 prefill 不是优化过的 prefill。建议在请求段直接写：“Under this correctness-first stepwise prefill, request-level gain is prefill-bound; an optimized chunked prefill could change this picture. We do not claim prefill is intrinsically this slow.” 现在 Limitations 有类似意思，但 Results 的“下一项必须优化的是 prefill”说得太绝对，容易被审稿人抓成“用未优化的 prefill 证明 prefill 是瓶颈”。

**4. 点名文本来源，并说明它不是任务评测。**
见 §1 第 7 条。请求段应写：“one English Markdown document (project draft; SHA …), truncated to L tokens; a convenience sample, not a benchmark and not the Kestrel multi-hop task format.” 这对 Kestrel 尤其重要：它是 multi-hop fact-lookup 微调，而请求实验用的是论文草稿文本；不说明会显得任务不匹配。

**5. 解释 tensor staging 为什么可以排除，并给量级。**
`gdn340m_real_request_L128...json` 的 `tensor_ms` 是 **604.13 ms**；请求总时间约 4.68 s，staging 约占 13%。论文只说“脚本单独记录”，没说它是 harness artifact 还是 runtime 的一部分。建议：“Tensor staging (≈0.6 s at L=128) is a script-recorded harness term, not part of the runtime; adding it back lowers the largest request ratio from 1.386× to 1.349×. The lower end (≈1.01×) is within the resolution of a single measurement, so we do not claim it as a real request-level gain.” 如果 staging 其实是 runtime 的一部分，就不能排除，必须计入；先把性质说清。最后一句很重要：现在“所有比值仍大于 1.0”听起来像证据，但 1.01× 在单测量下没有分辨力。

**6. 去掉正文里的“E36”内部编号。**
`:144` 和 `:196` 出现“E36”；ACL 读者不知道 E36 是什么。建议改成“the exploratory request study in Section 5”或“Appendix X”。同理，正文里的“E32/E34”如果出现，也应改为 section/appendix 引用；内部实验编号只适合 artifact。

---

## 8. 哪些段落仍像 protocol 复述

按 `research/ACL_100_WRITING_STYLE.md` §6.4 的三段模板，Dataset 的收束句（“受控 token 序列，不是自然语言质量评测”）已经做到；Baseline 的收束句把 A2→A3 写成“state ownership 改造后的图回放”，应改为 graph；Design 的收束句只说了 gate/correctness，没有说它们排除什么。下面按段落列。

| 段落 | 现在像什么 | 缺什么 | 一句改法 |
|---|---|---|---|
| §4.1 数据集（`:125`） | 模型/几何/SHA/受控 token 的清单 | 为什么随机 token 对 runtime 有效；为什么两个 checkpoint 算“复现”而不是“独立”；tokenizer/config 值 | “Because decode control flow is token-independent and all arms share the same sequence, random tokens isolate the runtime path; the two checkpoints are separately pinned members of the same 340M GDN family, one a fine-tune, so this is a second replication, not independent training evidence.” |
| §4.2 基线（`:127`） | “A0→A1 检验 recurrent，A1→A2 检验 conv，A2→A3 检验 state ownership” | A0 的真实实现；arena 是共同前提；A0/A1 配置差异；每个 rung 固定了什么 | “All arms share the arena; the ladder isolates recurrent kernel, conv path, and graph replay. A2→A3 is the clean graph increment; state ownership is a precondition, not a measured arm.” |
| §4.3 设计（`:129`） | 硬件、127+1+16、6 warmups、static、random、50、5、upper median、10k、1.2、health 的清单 | 每个控制排除什么；计时边界；A3 额外 forward；1.2 的理由；quiet run/CV | “Each control targets a specific alternative explanation: static input removes allocation, randomized order removes drift, paired seeds remove prompt luck, upper median removes single-step outliers, and the 1.2 gate removes kernel-only.” |
| §5 正确性（`:161`） | 50/50、1/50、5/5、200/200 的清单 | oracle 锚点；A0/A1 的 50/50 state divergence；full-state 比较对象；health 的 run-level 性质 | “The oracle anchors semantics; graph-vs-A2 anchors capture/replay. A0/A1 are algebraically equivalent but not bitwise; only A2/A3 is exact.” |
| §5 两个检查点（`:175`） | “相互独立的证据” | Kestrel 是微调；“不同初始状态哈希”不是独立性证据；它能/不能排除什么 | “Kestrel is a separately pinned fine-tune in the same family; this is a second replication against checkpoint-specific quirks, not independent training evidence.” |
| §5 请求（`:177`） | 1.007–1.386 的解释 | A2 vs A3；warm/cold；prefill fallback；text source；staging 量级 | “Against A2, with shared tokenizer/prefill and capture excluded from warm requests, the graph increment is 1.007–1.386×; under a correctness-first stepwise prefill, request gain is prefill-bound.” |

**核心判断**：§4.3 是“protocol 复述”最严重的一段；它把该有的控制都列了，但没有把“为什么这样设计能排除什么替代解释”写出来。ACL 审稿人不会因为“我们做了 50 seeds”就给分，而会因为“50 seeds 排除了 prompt luck”给分。

---

## 9. 优先级

### P0（投稿前必须改；不需要重跑主实验）

1. **改写 state ownership 的因果主张**：A0–A2 共享 arena；A2→A3 是 graph increment；删除“只能来自”“主要来源”“证明它是收益的主要来源”等表述。摘要 `:42`、引言 `:56`、Related Work `:66` 也复用了同一归因，需同步；否则 §4 改完会和摘要冲突。英文稿 `paper-new/main.tex:126` 的措辞比中文 `:146` 克制（“not a single graph effect” vs “只能来自”）；两版需统一，建议以英文的谨慎版本为基础再精确化。
2. **改写 A0**：two-pass Triton + eager launch，不是 eager Torch；同时披露 A0/A1 的 `block_v`/`num_warps` 差异。
3. **消除 1/50 的歧义**：per-checkpoint 读法下 GDN A1 是 0/50；跨 checkpoint 读法下 baseline 的 1 次在 GDN、fused eager 的 1 次在 Kestrel。给出 per-arm 计数，并披露 A0/A1 的 50/50 state digest / 多数 first-logit 分歧，明确“只有 A2/A3 逐位一致”。
4. **加 FLA oracle 数字**：否则正确性链是自指的。
5. **把“两个独立检查点”改为“两个分别 pin 的检查点（同家族 + 微调）”**；删除“相互独立的证据”。
6. **补计时边界**：argmax、`fill_`、host sync、prefill、capture；A3 额外一次 captured forward。

### P1（强烈建议）

7. **重做表 1**：tokenizer/config SHA、vocab、precision、seed ranges；删 peak；加 provenance；SHA 标前缀。
8. **1.2 gate 的理由 + median sensitivity 的澄清 + median-of-16 敏感性**。
9. **请求实验边界**：A2 vs A3、warm/cold、prefill fallback、text source、tensor staging 量级。
10. **硬件/软件栈补全**：Python/CUDA/Windows build/FLA commit/`TRITON_DEFAULT_FP_FUSION=0`；quiet run/CV。

### P2（写作清理）

11. 删除正文“E36”内部编号。
12. 340M vs 380.68M 的脚注；Kestrel tied copy 的计数口径。
13. SHA 前缀加省略号；表 1/表 3 去重。
14. 把“因果证据”改为“机制证据/执行路径分解”。

---

## 10. 复核记录（reviewer recompute，不作为论文数字）

以下数字由审稿人从原始 JSON 直接重算，仅用于判断论文表述是否准确；若作者采用，需 DA 复核后再入论文。

- **Per-arm divergence vs graph**（v6 GDN / Kestrel）：
  - GDN A0：token 1/50、state digest 50/50、first-logit 48/50；A1：token 0/50、state 50/50、first-logit 13/50；A2：0/0/0。
  - Kestrel A0：token 1/50、state 50/50、first-logit 40/50；A1：token 1/50、state 50/50、first-logit 14/50；A2：0/0/0。
- **Per-seed TPOT ranges**：GDN baseline 24.48–28.44 ms，graph 9.89–9.97 ms；Kestrel baseline 25.82–31.06 ms，graph 9.91–9.98 ms。
- **CV**：GDN baseline 3.97%，graph 0.15%；Kestrel baseline 4.61%，graph 0.13%。
- **Median-of-16 sensitivity**：GDN geo 2.6057× / median 2.5879×；Kestrel geo 2.7616× / median 2.7247×。**Mean-of-16**：GDN 2.7245×，Kestrel 2.8752×。upper median 相对 mean 是保守的。
- **主数字复核**：GDN 2.621092 [2.593837, 2.650437]，median 2.604731 [2.564496, 2.641127]；Kestrel 2.781564，median 2.74466；与 DA:11-17 一致。

### 关键文件

- `triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py:41-46`（ARMS）、`:67-78`（capture）、`:110-128`（timing）、`:198-207`（prompt/order）。
- `triadic-gdn-inference/src/models/gdn340m_arena.py:21-40`（arena）、`:101-110`（conv 非融合路径）、`:118-142`（fused/two-pass）。
- `triadic-gdn-inference/src/kernels/triadic_decode_two_pass.py:1-11`（two-pass docstring）、`:86-112`（wrapper）。
- `triadic-gdn-inference/src/kernels/triadic_decode_fused.py:73-93`（fused wrapper）。
- `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V6.md:16-18, 23-27, 31-39`。
- `PHASE_III_KESTREL_PROTOCOL.md:25-38`。
- `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md:26-30, 44-73`。
- `submission/artifacts/E34_KESTREL_RUNTIME_EVIDENCE.md:9, 20, 39-68`。
- `submission/artifacts/E36_REAL_REQUEST_EVIDENCE.md:13-17, 25-35, 59`。
- `triadic-gdn-inference/results/phase_iii/gdn340m_confirmatory_v6_50seed_20261209_030655.json`。
- `triadic-gdn-inference/results/phase_iii/kestrel_confirmatory_50seed_20261209_034848.json`。
- `triadic-gdn-inference/results/phase_iii/gdn340m_full_state_v6_20261209_031353.json`。
- `triadic-gdn-inference/results/manifests/environment_manifest.json`（`triton_default_fp_fusion=0`, `fla_commit`）。

---

**Final**: **REVISE**. 不是“数字有问题”，而是 §4 目前把“四臂执行路径分解”讲成了“state ownership 的因果证明”，并把 A0 讲成了它并不是的朴素 eager 基线。把 P0 的六条改完，数字和结论都可以保留；不改，审稿人会在“基线是否被弱化”“state ownership 到底被哪一臂识别”“两个 checkpoint 是否独立”这三个点上直接质疑。
