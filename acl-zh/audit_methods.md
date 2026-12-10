# §3 方法 审稿意见（acl-zh/paper-zh.html）

**结论：REVISE（major，框架与事实精度；不需要新 GPU 实验即可修）**

**一行诊断**：骨架是对的（每段都有“失败模式 → 机制 → 性质”的形状），但方法节把“四类失败模式”和“四个执行臂”混为一谈：固定地址 arena 与静态 token 缓冲其实已经是 A0–A3 的共同底座，四臂只隔离了 recurrent kernel（A0→A1）、短卷积（A1→A2）与图回放（A2→A3），没有隔离 ownership；同时 CUDA Graph 的地址语义、arena 的 48 个分配与生命周期、token 的 host sync、融合卷积的 5→1 启动、warmup 改写状态与捕获前后 reload 都没有写，导致机制读起来像概念图，而不是可复现的运行时。最危险的一句是 §5 的“只能来自 state ownership 改造与 graph 回放的组合”——四臂数据支持“graph 回放是杠杆”，但不支持“ownership 的增量被单独测到”。

---

## 0. 体检数据（可复核）

| 段 | 非空字符 | 汉字 | 现有机制点 | 主要缺口 |
|---|---:|---:|---|---|
| P1 preliminaries（L70） | 341 | 160 | 5 个形状、24 层、8 步计算链 | 未定义 ownership / graph-safe；未用“形状不变、只有数值变”推出 arena；`C` 同时指张量和通道数 |
| P2 arena（L72） | 272 | 188 | 24 层、24 MiB、<1 MiB、1,658 MiB | 48 个独立分配、会话生命周期、校验方式、graph 私有池 |
| P3 token/in-place（L74） | 280 | 194 | 1×1 token、原位写回、固定 logits | CUDA Graph 指针语义、token dtype、host sync、四臂共用 |
| P4 fused conv（L76） | 227 | 197 | 参考链 vs 融合链 | 5→1 启动、grid、移位顺序、SiLU 范围、逐位边界 |
| P5 capture/correctness（L78） | 370 | 247 | 3 预热、50 种子、5 种子、1/2/4/8/16 | 3+3 预热、warmup 改写状态/捕获前后 reload、单步原因、图内容、digest/pass 规则 |

**计数口径**：五段 `<p>` 去标签后的非空字符，不含图注/SVG；按 22 字/行 × 40 行/栏估算约 **1.7 栏**（中英混排计数会浮动）。总量并不少，问题是**分布**：P4 只有 227 字，却承担 A1→A2 的因果步；P2 的 272 字里约 90 字在讲显存，真正讲“所有权”的只有 2 句；P5 最长，但仍缺 capture 的关键动作。

---

## 1. 五项检查逐条判定

| # | 检查项 | 判定 | 证据 |
|---|---|---|---|
| 1 | 每段按 failure mode → mechanism → property 展开，而非组件清单 | **部分通过（5/5 有骨架，3/5 的性质是口号）** | P2/P3/P4/P5 都以“第 X 类失败模式”开头，段末都有“这个设计保证的是…”。但 P4 的“局部执行稳定性”、P5 的“graph 是结果不是前提”不是可检验性质；P1 没有 failure mode，只有 preliminaries。 |
| 2 | 把 state ownership 作为中心问题：S/C 形状固定、数值变化、地址/绑定为何破坏 CUDA Graph | **部分通过（命名了，未定义/未贯穿）** | P1 说“关键是 state ownership”，但没有定义 allocation/lifetime/writer/binding；P2/P3 讲分配与绑定，P4 讲卷积，P5 讲捕获，四段没有共同的不变量清单。“形状固定、数值变化”只在摘要/引言出现，方法里没有用它推出“一次分配、只做原位写”。 |
| 3 | 机制细节足以支撑“厚度” | **不通过（关键维度/顺序/边界缺失）** | arena 的 48 个分配、生命周期、frozen dataclass/事后校验、graph 私有池；token 的 int64/fill_/host sync；融合卷积的 5→1、6 个 program、低位到高位移位、SiLU 范围；capture 的 3+3 预热、warmup 改写状态/捕获前后 reload、单步原因；正确性 digest 与 pass 规则——全部缺失或只有一句带过。 |
| 4 | 无未经证据支持的带宽/launch/内存断言 | **部分通过（无带宽数字，但有 4 处过度推断）** | “主机端启动与状态绑定成为真实延迟的一部分”未分解；“卷积不再引入额外的地址变化”与 `empty_like` 不符；“模型权重与激活仍是显存的主要部分”没有 reserved/activation 证据；“graph 捕获到过期地址”没有失败 artifact。24 MiB / <1 MiB 可由几何复算，1,658 MiB 有 artifact 支撑。 |
| 5 | 与实验的因果链提前埋好（A0→A1→A2→A3） | **部分通过（引言有，方法没埋）** | 引言 P5 给了阶梯与数字；§3 直到 P4/P5 才出现 A2/A3，且从未说 arena 是四臂共同底座。A0 被写成“eager Torch”，实际是 two-pass Triton；读者无法判断 A2→A3 隔离的是 graph 还是 ownership。 |

---

## 2. 事实核查（方法与代码/artifact 对照）

| # | 现文 | 代码/artifact | 判定 | 建议 |
|---|---|---|---|---|
| 1 | “A0 是两遍递推参考路径，使用 eager Torch 执行”（L127） | `p8_gdn340m_four_arm.py:42,83-99`：`baseline_two_pass = ("two_pass", False)`，递推走 `triadic_decode_two_pass` Triton kernel；Torch 只负责短卷积/MLP 等外围 | **误导** | 改成“two-pass Triton 递推 + Torch 短卷积 + eager 调度”；并说明 FLA naive 只作 oracle。这不是弱化，反而说明基线已优化，2.62× 更可信。 |
| 2 | “四个设计分别消除四类失败模式”（L70） | `gdn340m_arena.py:37-41`：四个臂都构造 `GDN340MArenaSession`，都带 arena；`p8_gdn340m_four_arm.py:87,114`：四个臂都用静态 token 缓冲 | **与实验不符** | A0–A2 的**跨步状态**已由 arena/静态 token 固定；剩下的 transient 分配（参考卷积的 `hist`）正是 FM3 的对象。四臂只隔离 FM3（A1→A2）与 FM4（A2→A3）；把 FM1/FM2 写成“共同底座”，不要写成“四臂各自消融”。 |
| 3 | “会话构造时一次性为 24 层分配 S 与 C 缓冲”（L72） | `static_state_arena.py:51-54`：每层 2 次 `torch.zeros`，共 48 个独立分配；不是单个连续 arena | **需精确** | 写“每层一对，共 48 个固定地址缓冲”；如果保留“arena”一词，先定义它是 per-layer 缓冲池，不是一块连续显存。 |
| 4 | “只允许原位写入，不允许重新分配或重新绑定”（L72） | `LayerBuffer` 是 frozen dataclass（`static_state_arena.py:16-20`），属性赋值会抛错；但 `pointer_stable()` 是事后检查（L75-88），没有逐写保护 | **半真** | 写“frozen dataclass 阻止属性重绑；运行时不逐写保护，而是在 `load_cache` 后记录快照、每个执行臂结束时校验一次”。 |
| 5 | “指针稳定性检查在解码过程中反复验证”（L72） | `p8_gdn340m_four_arm.py:145`：每臂结束检查一次；`gdn340m_graph_stress_20261209_015906.json`：在 1/2/8/32/200 步记录 `data_ptr` | **“反复”不准确** | 写“50 种子计时在每个执行臂结束时校验一次；独立的 200 步压力测试在 1/2/8/32/200 步记录 `data_ptr`”。 |
| 6 | “规范 prefill 是逐步 FP32 参考实现”（L78） | `p8_gdn340m_canonical_prefill.py:84-110`：递推用 `kernel_dtype=torch.float32` 的 reference；模型权重/激活也是 FP32（p8 没有 bf16 cast） | **基本准确，但缺 decode 精度边界** | 补一句：“decode 臂在递推内核边界把 q/k/v cast 到 BF16，S 与累加保持 FP32；A3 与 A2 共享同一 decode 精度路径。”这能解释 1/50 分歧为何不等于图错误。 |
| 7 | “50 个种子比较生成 token、逐层状态与卷积摘要以及首 logit 的 SHA”（L78） | `p8_gdn340m_four_arm.py:54-64`：`state_digest` 是每层 S/C 的 norm/mean/max/min，再对拼接结果做 SHA；不是全张量 SHA | **需精确** | 写“每层 S/C 的 norm/mean/max/min 摘要的 SHA；完整张量比较只在 5 种子全状态检查中进行”。这正是 §5 已经承认的边界，方法节要提前说。 |
| 8 | “计时前运行三个预热解码步”（L78） | `p8_gdn340m_four_arm.py:85-100`：3 个基础预热 + 图臂 3 个捕获前预热 = 6；§4 也写 6 | **前后矛盾** | 统一为“3 个基础预热 + 3 个捕获前/eager 预热（共 6 个）”。 |
| 9 | “图只包含模型计算，不包含采样循环”（L74） | `p8_gdn340m_four_arm.py:114-125`：图内是 `decode_step`；图外是 `argmax`、`.item()`、`torch.cuda.synchronize()`；这些都在计时区间内 | **半真，容易被误读** | 补一句：“TPOT 含每步 argmax、`.item()` 同步与 token 回写；因此 9.93 ms 不是纯 graph replay，而是在保留采样往返的条件下测得的。” |
| 10 | “state ownership 改造后的 graph 回放”（摘要 L42、§4 L127、§5 L146） | A2 已经是 arena + 静态 token + 融合 kernel；A2→A3 只加 capture/replay | **因果归属过强** | 改成“在固定地址状态池之上加入 graph 回放”；ownership 是前提，不是 A2→A3 的差值。 |

---

## 3. 逐段修改建议

### P1（L70，341 字）preliminaries

1. **加 definition，而不是只说“关键是 ownership”**。在“这里的关键不是某个公式”之后加：
   > 我们把 state ownership 定义为四个决策：在哪分配、活多久、谁写、何时绑定。一个解码步是 graph-safe 的，当且仅当：(i) 跨步存活张量（token、S、C、logits）的 `data_ptr` 在捕获与回放间不变；(ii) 捕获区内没有 host sync、`.item()`、动态形状或新的状态分配；(iii) 回放后的数值与 eager 路径一致。
   这三条是全文的骨架；后面的四个设计分别对应 (i)/(ii) 的不同条件。现在读者只能从“四个组件”里猜中心问题。

2. **用“形状不变、只有数值变”推出 arena**。在形状定义之后加：
   > 解码期间 S/C 的形状与容量不变，只有数值变化；因此可以在会话开始时为 24 层各分配一对缓冲，之后只做原位写。
   这句话把摘要/引言里的 observation 变成方法的第一步推导；现在 P1 只列形状，没有用它。

3. **量化状态对象，给“厚度”一个抓手**。加：
   > 24 层 × 每层 2 个跨步状态 = 48 个状态对象；每层每步只有短卷积与 delta 更新读写它们，其余算子无跨步状态。
   这既解释了问题为什么可 tractable，也解释了为什么“把 state 变成对象”不是泛泛而谈。

4. **定义 H/E/D/W，别让 E=1 悬空**。加：
   > H 为头数，D 为每个头的通道数，W 为短卷积宽度，E 为 second-key 维度；E=1 时 second-key 分支退化为标量，模型即标准 GDN delta 规则。
   现在 E 只出现一次“E=1”，读者不知道它是什么；这也会影响对 `S ∈ ℝ^{1×H×E×D×D}` 的理解。

5. **修符号冲突：C 既是卷积历史，又是通道数**。把卷积历史张量改名为 `H_t`（或 `conv_t`），通道数保留 `C=3072`。现在“C 为 1×3×3072”和“C=3072”同时出现，`S/C` 的 C 指哪个不清楚；这是读者第一段就会卡住的地方。

6. **补 decode 精度边界**。加：
   > 权重/激活与 S/C 为 FP32；递推内核在边界把 q/k/v cast 到 BF16，状态读写与累加保持 FP32。
   这能解释为什么 A3 vs A2 可以逐位一致，而 A0 vs A3 有 1/50 分歧；现在“相同精度”在 §4 出现，但从未定义。

7. **删掉/改写“下面的四个设计分别消除四类失败模式，而不是四个平行组件”**。这句话本身是对的，但它让读者期待“四臂分别消融四个设计”；实际四臂只消融后两个。改成：
   > 前两类失败模式由四臂共享的 arena 与静态 token 缓冲消除；后两类由 A1→A2→A3 隔离。第 4 节给出完整的臂构造。

### P2（L72，272 字）arena

1. **把“一次性分配”写实**。改成：
   > 会话构造时为 24 层各分配一对 S/C 缓冲，共 48 个独立分配；它们是 per-layer 的固定地址缓冲，不是单个连续 arena。
   “arena”在系统论文里通常指一块连续池；不定义会被问“你的 arena 到底是一块还是 48 块”。48 个分配不影响图回放，但影响读者对“池”的理解。

2. **补生命周期**。加：
   > 生命周期：分配 → `load_cache` 初始化 → N 步原位更新（本文 N=16）→ `reset`/释放；一个 arena 对应一个会话/序列。
   现在只有“构造时分配”，没有“活多久、何时复用”。state ownership 的核心就是 lifetime；不写 lifetime，ownership 只剩 allocation。

3. **把“只允许”改成“如何维持”**。改成：
   > `LayerBuffer` 是 frozen dataclass，禁止属性重绑；运行时不提供逐写保护，而是在 `load_cache` 后记录 `id`/`data_ptr` 快照，并在每个执行臂结束时校验一次。独立的 200 步压力测试在 1/2/8/32/200 步记录 `data_ptr`。
   这是方法节最需要的一句“诚实细节”：审稿人会问“你怎么保证”，现在的“只允许”没有机制支撑。

4. **加 arena-vs-dict 的语义桥**。加：
   > 在 WP2 smoke 中，arena eager 与原始 dict-based eager 的 logits/state SHA 完全一致（rel-L2 = 0），因此 arena 不改变语义，只改变生命周期。
   这一句解决“四个臂都用 arena，那 arena 到底做了什么”的质疑；它证明 arena 是语义保持的底座，而不是偷偷换了模型。证据：`gdn340m_arena_smoke_aligned_20261209_015941.json` 的 `arena_eager.logits_sha256 == dict_eager.logits_sha256`、`state_match_vs_dict=true`。

5. **把显存段落换成可核算的占比**。改成：
   > S 缓冲 24 MiB，短卷积历史缓冲 0.84 MiB，合计约 25 MiB，占 1,658 MiB 峰值分配的约 1.5%；峰值是 `max_memory_allocated`，不含 reserved/驱动开销。
   现在“模型权重与激活仍是显存的主要部分”是推断，且没有 reserved 证据；1.5% 是从已报告数字直接算出的，更硬。若保留“权重/激活为主”，要补 `max_memory_reserved` 或删掉。

6. **加 graph 私有池的边界**。加：
   > 捕获区内仍有临时分配（`empty_like`、dtype cast、`ones`），它们进入 CUDA Graph 私有池并在回放中复用；arena 约束的是跨步存活状态，不是所有临时张量。
   这是系统审稿人一定会问的：“PyTorch 的 graph pool 已经固定了临时张量，为什么还需要 arena？”答案就是：图池管一次捕获内的 scratch，不管跨步存活的 S/C。现在方法节没有这句话，容易被认为不懂 graph pool。

7. **删掉“这个设计保证的是地址不变性，而不是新的状态表示”**。换成可检验的：
   > 不变量：S/C 的 `id` 与 `data_ptr` 在捕获前后不变；数值只通过 `copy_`/kernel `store` 更新。
   原句是防御性口号，不是性质。

### P3（L74，280 字）token / in-place

1. **把 CUDA Graph 的地址语义写对**。现在的“graph 的输入地址会变化 / graph 捕获到过期地址”是不准确的：图捕获的是 device pointer，回放按这些 pointer 读写，不会重新解析 Python 对象。改成：
   > 图记录的是捕获时的 device pointer；回放按该 pointer 读写，不会重新解析 Python 对象。若 Python 层新建 token 张量或把 S 指向新对象，图仍然读写旧缓冲，后续 eager 读取新对象就会看到陈旧状态。
   这句话是整节的“为什么”。不写它，读者会以为“地址会自己变”，而不是“Python 绑定与图捕获脱钩”。

2. **把 token 缓冲写具体**。改成：
   > token 缓冲是 1×1 `int64` device tensor；每步 `fill_` 写入当前 token；argmax 与 `.item()` 在图外，因此每 token 仍有一次 host sync。
   现在只写“1×1 常驻张量”，没有 dtype、写入方式、host sync；这三项决定了 9.93 ms 的边界。

3. **说明静态 token 缓冲是四臂共用的**。加：
   > 为保持输入地址一致，四个执行臂都使用同一设计的静态 token 缓冲（每个臂各一个，形状/写入方式相同）；A3 的增量是 graph capture/replay，而不是这个缓冲。
   现在 P3 把它写成 StateArena 对“token 抖动”的回应，但 A0/A1/A2 也用同样的缓冲；不澄清，读者会以为 baseline 每步新建 token，和 §4 的“token 输入缓冲为静态”矛盾。

4. **补“每元素一次读、一次写”**。加：
   > 融合递推内核对每个 S 元素在一步内只读一次、写一次，读写在同一 kernel 内完成；没有中间 S 物化。
   证据：`triadic_decode_fused.py:39-42`（“The ONLY state read”）与 `:68-69`（“The ONLY state write”）。这是“原位更新”最硬的机制细节；现在只有“读取并写回同一缓冲”一句。

5. **解释 `copy_` 为什么不是 rebinding**。加：
   > `load_cache` 用 `copy_` 把规范缓存的数值写入同一缓冲，而不是替换对象；因此地址不变、数值可重置。
   这是 arena 能跨 arm/seed 复用的关键；现在 `load_cache` 只在 P5 一笔带过。

6. **把“每个地址都相同”改成精确清单**。改成：
   > token 与 logits 由构造保证（静态张量 / 图池输出）；S/C 由 `pointer_stable()` 校验；四者的 `data_ptr` 在捕获前后不变。
   现在说“graph 看到的每个地址都相同”，但 `pointer_stable()` 只检查 S/C，不检查 token/logits；这是可被代码审查抓住的过度声明。

### P4（L76，227 字）fused conv

1. **补 5→1 的启动计数**。加：
   > 参考链每层每步约 5 次启动（cat、mul-reduce、SiLU、copy/shift；按实现注释），融合后 1 次；24 层合计每 token 减少约 96 次启动。
   这是 P4 最缺的“厚度”。注意标注“实现计数，不是 profiler 测量”；这样既具体，又不会变成未经测量的 launch 断言。证据：`fused_conv_update.py:3-14` 明确写 “5 kernel launches”。

2. **补 grid 与移位顺序**。加：
   > C=3072，`BLOCK_C=512` → 每层 6 个 program；历史按 k 从低到高移位，最后一行写入当前投影；SiLU 作用于全部 3HD=3072 个 QKV 通道；每个乘积先 round 到计算 dtype，再 FP32 累加。
   这四件事分别回答“并行度多大”“为什么原位移位安全”“激活范围”“为什么能与参考对拍”。现在 P4 只有“一个内核中原位更新历史”，太抽象。

3. **把 property 从口号改成三条可检验性质**。删“局部执行稳定性”，改成：
   > 历史缓冲地址不变；卷积输出在 A2 eager 中由 caching allocator 管理（通常复用同一块），在 A3 中由 graph 池固定；启动次数从 5 降到 1。
   原句“卷积不再引入额外的地址变化与启动抖动”与 `out = torch.empty_like(proj)` 不符——输出仍然分配，只是历史原位。

4. **补逐位边界**。加：
   > 融合卷积保留同一因果窗口与逐乘积 rounding，因此与参考卷积语义一致；但不承诺与 A1 逐位一致。A2→A3 的比较在同一融合路径内进行，图回放的正确性不受该差异影响。
   这是因果链的关键：A2→A3 的 2.33×/2.47× 不能被“A2 与 A3 算术不同”解释，因为两者用同一融合路径。现在方法节没有这句，§5 的 1/50 分歧看起来像孤立的免责声明。

5. **把“为什么这是失败模式”讲清楚**。加：
   > 参考路径的窗口物化与历史平移会产生中间张量和额外启动，使每步的捕获节点更多；融合后每层只留下一个状态读写点。
   这样 P4 不只是“更快”，而是“更适合图捕获”；否则读者会问“卷积融合与 state ownership 有什么关系”。

6. **补 A0/A1 用参考卷积、A2/A3 用融合卷积的映射**。现在这句在段末，但太靠后；建议在段首就说“A1→A2 是这一段的实验对应”，让读者知道这段不是孤立优化。

### P5（L78，370 字）capture / correctness

1. **修正预热数**。改成：
   > 每个执行臂 3 个基础预热；图臂再加 3 个捕获前预热（共 6 个），eager 臂再加 3 个（共 6 个）。
   现在写“三个预热”，§4 写“六个”，前后不一致；这是编辑一眼能看见的硬伤。

2. **解释“为什么捕获前后要 reload”**。加：
   > 捕获前的 3 步 warmup 会改写 S/C，随后 `load_cache` 撤销 warmup 的状态推进；捕获后再 `load_cache` 一次作为防御性重置，确保计时起点是规范状态。
   这是 P5 最关键的机制细节：不写它，读者会以为 capture 只是“录一下”，不知道 warmup 已经推进了状态。注意不要把话说成“捕获本身改写了 S/C”——CUDA Graph capture 记录的是节点，真正改写状态的是预热/回放；正文只应声称“warmup 改写、捕获前后 reload”。

3. **解释“为什么只捕获一个解码步”**。加：
   > 贪心采样需要主机端 argmax 与 token 回写；本文把采样留在图外，因此图只覆盖一个解码步，而不是 16 步。
   这是审稿人一定会问的“为什么不 capture 整个循环”。现在只写“图只覆盖一个解码步”，没有理由；加上理由，边界就站得住。

4. **写清图里有什么**。加：
   > 图包含词嵌入、24 层 attention/MLP 与 lm_head；输入是 1×1 token 缓冲，输出是固定 logits 张量；捕获区内无 `.item()`/host sync。
   现在“图只包含模型计算”太抽象；列出三段，读者才能判断图的边界。

5. **写清 50 种子检查的 digest 与 pass 规则**。改成：
   > 50 种子检查比较 generated tokens、首 logit SHA、每层 S/C 的 norm/mean/max/min 摘要；通过条件为三者全等。5 种子全状态检查比较步骤 1/2/4/8/16 的完整 logits、S、C，通过条件为 token 序列一致、SHA 相等且 rel-L2 = 0。
   现在“比较…SHA”没有说 digest 是什么、什么算通过；这是正确性契约最该具体的地方。

6. **补 arena-vs-dict 的最后一环**。加：
   > arena eager 与 dict eager 的 logits/state SHA 一致；因此正确性契约的最后一环是 arena 语义不变，而 A3 vs A2 检验图回放不改变该语义。
   这样正确性链是“原模型 → arena → graph”，而不是只有“graph vs A2”一段；也回应了“四臂都用 arena”的质疑。

7. **把最后一句从口号改成契约**。删“graph 是 state ownership 改造的结果，而不是绕过检查的捷径”，改成：
   > 捕获合法性（指针稳定、无 host sync）与数值等价性（50/50、5/5）共同排除“图跳过计算”的解释；它不证明模型质量，只证明运行时路径等价。
   原句是结论，不是 property；而且“结果/捷径”的修辞在方法节出现，会让审稿人觉得在提前辩护。

### 图 1（L80–121）

1. **左图现在不是 A0**。图左写“eager 解码：每步新建/重绑 S、conv 张量”，但实验里的 A0 也用 arena + 静态 token；这是方法图与实验的第一个矛盾。二选一：
   - 把左图标成“未改造 eager（概念对照，不是 A0）”，并在图注说明 A0 已共享 arena；或
   - 把左图改成“A2 eager（arena + 融合 kernel）”，右图改成“A3 graph（同一 kernel + replay）”，直接把 A2→A3 画出来。
   后者更贴合论文的因果链，也更诚实。

2. **图注补 capture 时间线**。现在图只画“捕获的解码图 → 回放”，没有 warmup 与 reload。建议在图注加一句：
   > 捕获前的 warmup 会改写 S/C，捕获前后各重新装载一次规范缓存；图中省略预热与重载。
   这能避免读者把“捕获”误解为“只记录、不执行”，也避免把 warmup 造成的状态推进误归因给 capture。

---

## 4. 因果链：把 A0–A3 的底座写清楚

方法节最需要的不是更多形容词，而是一张 4 行的臂构造表。建议放在 P1 末尾或 P5 之后：

| 臂 | recurrent | short conv | state | execution | 隔离的因子 |
|---|---|---|---|---|---|
| A0 | two-pass Triton | Torch | arena + static token | eager | —（基线） |
| A1 | fused Triton | Torch | arena + static token | eager | recurrent kernel |
| A2 | fused Triton | fused Triton | arena + static token | eager | short conv |
| A3 | fused Triton | fused Triton | arena + static token | graph replay | graph replay |

注：每个臂各自构造一个 `GDN340MArenaSession`（各自一个 arena、各自一个静态 token 张量），但设计、形状与生命周期相同；表中“arena + static token”指同一底座，不是同一个对象。

然后加一句：

> arena 与静态 token 缓冲是四臂的共同底座；A0→A1 隔离 recurrent kernel，A1→A2 隔离短卷积，A2→A3 隔离图回放。因此 A3/A2 的 2.328×/2.468× 是图回放的增量，不是 arena 的增量；arena 的作用由 capture 合法性、WP2 的 dict-vs-arena 等价性与指针稳定性建立，而不是由四臂差值建立。

这句话是整篇论文因果归属的“安全阀”。没有它，§5 的“只能来自 state ownership 改造与 graph 回放的组合”会被审稿人直接反驳：“你的 A0–A2 也有 arena，你根本没有测 ownership 的增量。”

**如果不想改口径，就必须加一个负控制**：用 `GDN340MSession`（dict-based）尝试 `torch.cuda.graph` 捕获，记录失败/回放错位的具体错误；否则“ownership 是前提”只是断言。加负控制的成本不高（一个 smoke），但需要新的 artifact 和审计；如果时间不够，采用上面的重述，并明确说“本文不把 arena 作为独立加速臂”。

---

## 5. 未经证据支持的断言（逐句）

1. **“主机端的启动与状态绑定成为真实延迟的一部分”（L48）**
   现在把 launch 与 binding 混在一起，且没有分解。四臂只能说明“剩余成本不在算子算术”，不能说明 launch vs binding 各占多少。改法：加 5→1 的实现计数（P4），并写“本文不进一步分解 launch 与 binding 的相对份额”；或直接改成“A2→A3 表明剩余成本主要不在算子算术”。

2. **“卷积不再引入额外的地址变化与启动抖动”（L76）**
   融合卷积仍会 `out = torch.empty_like(proj)`（`fused_conv_update.py:105`），输出地址仍由 allocator/graph pool 决定；只有历史缓冲是原位。改法：写“历史缓冲地址不变；输出在 A2 由 caching allocator 复用，在 A3 由 graph 池固定；启动 5→1”。

3. **“模型权重与激活仍是显存的主要部分”（L72）**
   只有 `max_memory_allocated=1,658 MiB`，没有 `max_memory_reserved`，也没有 activation 分解。改法：用 25 MiB / 1,658 MiB ≈ 1.5% 的占比；如果要保留“权重为主”，补 reserved 或权重字节数（380.68M × 4 B ≈ 1.52 GB ≈ 1.42 GiB，需先确认 dtype）。

4. **“graph 捕获到过期地址 / graph 无法安全表达这个状态生命周期”（L52）**
   没有失败 artifact；而且“过期地址”不是 CUDA Graph 的准确说法。改法：用 P3 的指针语义句（图记录旧 pointer，Python 绑定新对象）；如果保留“捕获失败”，补一个负控制或引用具体错误日志。

5. **“A0 是两遍递推参考路径，使用 eager Torch 执行”（L127）**
   A0 的递推是 `triadic_decode_two_pass` Triton kernel，不是 Torch reference。改法见 §2 第 1 条。这是事实错误，不是措辞问题。

6. **“规范 prefill 是逐步 FP32 参考实现”（L78）**
   基本准确（S/hist 都是 FP32），但 decode 臂在递推边界 cast q/k/v 到 BF16；不写这个边界，“相同精度”无法复核。改法：加“prefill FP32；decode 边界 BF16；S/累加 FP32”。

7. **“指针稳定性检查在解码过程中反复验证”（L72）**
   50 种子计时每臂只查一次；压力测试查 5 个点。改法见 §2 第 5 条。

8. **“50 个种子…逐层状态与卷积摘要…SHA”（L78）**
   digest 是 norm/mean/max/min，不是全张量 SHA。改法见 §2 第 7 条；这也与 §5 的“不是全张量比较”保持一致。

9. **“进程正常退出时，该执行臂行才记为健康”（L129）**
   CA 审计的版本中，采集脚本 `p8_gdn340m_four_arm.py` 的 `exit_code` 是硬编码 0（CA 报告 H1）；当前工作区版本已把 `pass` 与 `exit_code` 绑定（`p8_gdn340m_four_arm.py:253-260`）。改法：以最终 artifact 对应的脚本 SHA 为准；如果 v6 用的是旧版，正文应写“gate 脚本后验检查 exit code”，而不是说采集脚本自己保证。这不是方法节的核心，但会被代码审查抓住。

10. **“2.621× 是唯一报告的 50-seed 结果”这一印象需要主动澄清**
   同一个 GDN-340M 检查点还有 v1–v5 的 50-seed 结果（几何平均约 2.85–3.05×；见 `gdn340m_confirmatory_{50seed,v2..v5}_50seed_*.json`），v6 是其中最低的一次；`EXPERIMENT_LOG.md` L495–513 说 v1–v5 被 quarantined，但正文没有给选择规则。若 v1–v5 因协议/代码修正被隔离，应在 §4 用一句说明“v6 是唯一满足最终协议与代码冻结的确认运行，早期运行仅作探索”；否则审稿人会问“为什么六个 50-seed 里只报最低的”。这不是方法节的机制问题，但会直接影响读者对 2.621× 的信任。

---

## 6. 加什么、删什么（字数配额）

**总量**：五段正文约 1,490 非空字符（≈1.7 栏）。目标不是更长，而是把 ~170 字的空话换成机制。下表是菜单，不必全加；建议至少加第 1–6 项（约 450 字），删 170 字，净增 ~280 字，方法节约 2.0 栏。

**优先加（must-add，按性价比排序）**

| 优先级 | 位置 | 加什么 | 约增字 |
|---|---|---|---|
| 1 | P1 | ownership 定义 + graph-safe 三条件 | 120 |
| 2 | P2/P3 | arena 48 个分配 + 生命周期 + frozen/事后校验 | 80 |
| 3 | P3 | CUDA Graph 指针语义（图记录旧 pointer） | 60 |
| 4 | P4 | 5→1 启动 + 6 个 program + 移位顺序 | 70 |
| 5 | P5 | 3+3 预热 + warmup 改写状态/reload 原因 | 70 |
| 6 | P5 | 50 种子 digest / 5 种子 pass 规则 | 60 |
| 7 | P2 | arena-vs-dict 语义桥（WP2 smoke） | 45 |
| 8 | P3 | 每元素一次读/一次写；token dtype + host sync | 55 |

**优先删（must-cut）**

| 位置 | 删什么 | 理由 | 约省字 |
|---|---|---|---|
| P2 末 | “这个设计保证的是地址不变性，而不是新的状态表示” | 口号；换成不变量 | 28 |
| P3 末 | “这个设计保证的是内存契约：graph 看到的每个地址在捕获前后都相同” | 抽象；换成四张量清单 | 35 |
| P4 末 | “这个设计保证的是局部执行稳定性：卷积不再引入额外的地址变化与启动抖动” | 与 `empty_like` 不符 | 40 |
| P5 末 | “这个设计保证的是：graph 是 state ownership 改造的结果，而不是绕过检查的捷径” | 结论/修辞；换成契约 | 38 |
| P2 | “模型权重与激活仍是显存的主要部分” | 无 reserved 证据；换成 1.5% | 18 |
| P1 | “这里的关键不是某个公式，而是 state ownership” | 保留 thesis，但后半句可压成“关键在于 state ownership” | 10 |

**不要加**：不要加带宽数字（没有 profile）；不要加“所有线性注意力”一类泛化；不要把 §5 的 2.621/2.782 搬进方法节（引言已有，方法节只需前向引用“第 5 节检验”）。

---

## 7. 不要做的改动（红线）

1. **不要把四臂说成“四个设计的消融”**。A0–A3 都使用 arena 与静态 token 的同一设计（每个臂各自一个实例）；四臂只隔离 recurrent kernel、短卷积、图回放。把 ownership 写成“前提”，不要写成“被四臂单独测到的增量”。
2. **不要把 A0 说成 naive PyTorch 基线**。它是 two-pass Triton + Torch 短卷积的 eager 基线；把它写弱了，2.62× 反而不可信。
3. **不要声称“decode 期间没有任何分配”**。scratch 分配存在（`empty_like`、dtype cast、`ones`），它们进入 graph 私有池；正确说法是“没有状态分配或状态重绑”。
4. **不要声称“与原始模型逐位一致”**。50/50 是 Graph vs A2；A0 vs A3 有 1/50 分歧。保留 §5 的披露，不要在方法节把它说成“完全一致”。
5. **不要删“不证明模型质量”的边界**。正确性契约只建立运行时路径等价性；这句是论文可信度的一部分。
6. **不要为了加机制而把方法节写成代码注释**。每个机制细节后面要跟一句“所以它保证了哪个 graph-safe 条件”；否则只是把代码翻译成中文，仍然不是 ACL 的方法节。

---

## 8. 核对来源

- `research/ACL_100_WRITING_STYLE.md` §5（因果链）、§6.3（Methods 5–6 段）、§7.3（避免组件清单/空泛形容词）、§10（六问检查表）。
- `acl-zh/paper-zh.html` §3（L68–121，含图 1）、§4（L125–129）、§5（L144–177，用于核对数字与已披露边界）。
- 代码：`triadic-gdn-inference/src/models/static_state_arena.py`（48 个分配、frozen dataclass、`pointer_stable`）、`gdn340m_arena.py`（arena 构造、`load_cache`、融合/参考卷积分支）、`src/kernels/fused_conv_update.py`（5→1、grid、移位顺序、SiLU）、`src/kernels/triadic_decode_fused.py`（S 一次读/一次写）、`scripts/p8_gdn340m_four_arm.py`（A0–A3、静态 token、3+3 预热、计时区间、digest）、`scripts/p8_gdn340m_canonical_prefill.py`（FP32 参考 prefill）、`scripts/p8_gdn340m_full_state.py`（全状态 1/2/4/8/16、pass 规则）。
- Artifact：`results/phase_iii/gdn340m_arena_smoke_aligned_20261209_015941.json`（arena vs dict 精确一致）、`gdn340m_confirmatory_v6_50seed_20261209_030655.json`（2.621×、1,658 MiB）、`gdn340m_full_state_v6_20261209_031353.json`（5/5、rel-L2 0）、`gdn340m_graph_stress_20261209_015906.json`（1/2/8/32/200 步指针）、`kestrel_confirmatory_50seed_20261209_034848.json`（2.782×）。
- 审计：`reviews/ca_phase_iii_wp2_wp4_20261209.md`（M3：捕获路径仍有 scratch 分配；M4：只有 allocated、没有 reserved；H2：`data_ptr` sweep 的执行边界）；`EXPERIMENT_LOG.md` L495–513（v6 quiet run、v1–v5 quarantined）。
