# 通用化 Phase G 执行计划（用户全授权解锁：泛化 + T4 统计 + 质量评测 + 新堵点/即插即用探索）

> 授权依据：项目所有者 2026-12-01 明确指示——"授权本机GPU的全部使用，泛化问题请你自主调研各种huggingface模型 选择适合的同一架构的模型，自主使用MCP上网调研，允许T4统计增强和质量评测解冻，同时你还要继续调研其他可能堵点，以及其他可以即插即用的方法，每个方向再进行探索和验证，选择最终有用的部分……严禁等我审批"。
> 授权覆盖：GPU 全权（本机 RTX 3050 Ti）、HuggingFace 模型自主选型（同架构 Triadic/GDN 家族）、T4 统计增强（30 paired + CI）、质量评测解冻（LAMBADA/RULER）、新堵点探索、即插即用方法验证。
> 不变边界（DA 终裁钉死，本授权不解冻）：kernel/state 数学语义不改、E2/E8 golden 冻结不动、系统 FAIL/NO-GO 翻转仍需证据、1.809× 与 1.03× 并列报告、不伪造不覆盖、五角色逐步审计留痕。
> 日期：2026-12-01。

## G1. 泛化（第二/第三模型——同架构）——选型已落定（2026-12-01）

**调研结论**（chrome-devtools/MCP 实取）：
1. **作者仓库无 checkpoint 发布**（github.com/OliverSieberling/TriadicLinearAttention 实读：仅训练代码+config，README 明示 Python 3.12/H100/sm90，无 released weights）——Triadic 原文 checkpoint 路线不可达。
2. **NVlabs/GatedDeltaNet 官方不发布权重**（README 明示 "No, we only provide..."）——排除。
3. **选定：`m-a-p/340M-20B-GatedDeltaNet-pure-baseline`**（HuggingFace，公开可下载，1.6GB F32 safetensors + Llama-2 32k tokenizer 与我们 E4 同 tokenizer 家族）：
   - **同架构判定成立**：Gated DeltaNet = Triadic 的 **E=1 特例**（Triadic 论文 §2.2 原文确认 "E=1 is Gated DeltaNet"）；同为 gated delta 递归、仅第二 key 维为零——**这是"同一架构不同实例"的最严格可得形式**。
   - 规模 340M（vs E4 383M）：同量级、不同实例/不同训练数据（20B tokens FineWeb-Edu）。
   - **桥接形态**：HuggingFace `GatedDeltaNetForCausalLM`（FLA gated_deltanet 配置：24 层、hidden 1024、4 heads×head_dim 256、conv_size 4、use_beta/use_gate/use_output_norm/use_short_conv 全开、vocab 32000、Llama-2 tokenizer）——**与作者 codebase 不同桥接**，需新适配器（不改 kernel 数学，只写权重加载+decode 桥接）。
   - 已下载 config.json（在案），model.safetensors 1.6GB 下载中。
4. 备选（若 m-a-p 加载失败）：`m-a-p/340M-20B-DeltaNet-pure`（DeltaNet 无门控变体）与 `m-a-p/340M-20B-DeltaNet-hybrid-3-1`。

**泛化判定协议**（下载完成后五角色链）：
- 新适配器（HF FLA GDN → 我们 fused/two_pass kernel 桥接）→ CA 审 diff
  - **权重映射表**（新增，CA 必审）：HF safetensors → 我方模块 24 层逐一对应表（q/k/v/gate/up/o/conv/norm + lm_head/tied embedding），落盘为 `src/models/gdn340m_weight_map.md`；漏映射/形状不符 = 适配器 FAIL。
  - **E=1 特例界定**：我方 kernel 若需对第二 key 维做 squeeze/广播适配，属"decode 桥接层"允许改动；kernel 数学本体（递归式/状态更新）仍禁改。桥接层改动须在 diff 中单列。
  - **验收数值判据（预注册，缺一不可）**：(a) 固定 512-token 序列上，我方 fused/two_pass 对 FLA 官方 fused_recurrent 的逐位置 logits 相对 L2 距离 ≤ 1e-2；(b) 200-token greedy decode 逐 token match 率 ≥ 95%（对官方 FLA 参照）；(c) finite=true 且 state 形状 = 官方状态形状。任一不达 = 适配器 FAIL，不得进入计时。
- OPT-3 直测（A/step vs G_ub 该模型口径）→ 两级堵塞点跨模型复现判定
  - **跨模型复现门槛（预注册）**：GDN 340M 上 (i) 两级堵塞点定性共现（top-2 kernel 占比 > 50% 且 A/step > G_ub_该模型 × 1.5）= `CROSS_MODEL_REPLICATED`；(ii) 堵塞点结构不同但 A/step > G_ub × 1.5 = `PARTIAL_REPLICATION`；(iii) A/step ≤ G_ub × 1.5 = `NOT_REPLICATED`。三方（fused/two_pass/官方 FLA）A/step 对齐容差：差异 ≤ 10% 报 `CONSISTENT`，>10% 报 `DIVERGENT` 并先查正确性护栏再解释。
- 若 FLA fused_recurrent GDN kernel（**`fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule`**，E=1 时官方存在；注意：vendored FLA 无 `fla/ops/gdn/` 目录，勿引用该不存在路径）可直接对照——**这是 E>1 时不可得的官方 kernel 对照机会**，泛化实验将获三方（fused/two_pass/官方 FLA fused_recurrent）

**技术预检（已落实，全 CPU/只读）**：
- FLA vendored 实核：**`fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule` 存在**（E=1 官方 fused_recurrent——Triadic E>1 时不可得的官方对照，泛化实验可得三方）；`fla.models.gated_deltanet.GatedDeltaNetForCausalLM` 可加载（AutoConfig 直读通过）。
- HF config 实读：24 层/hidden 1024/**4 heads × head_dim 256**/conv_size 4/use_beta+use_gate+qk_norm l2+use_output_norm——与作者 GDN block 语义同族（L2/beta/gate/output norm/short conv）。
- 显存预算：BF16 权重 ≈680MB + FP32 state ≈25MB + lm_head 64MB ≈ **0.77GB——4GB 卡可行**。
- 下载：config.json 在案；model.safetensors 1.6GB 后台下载中（完成后 SHA256 登记、五角色链启动）。

## G2. T4 统计增强（30 paired blocks + bootstrap CI）

**协议**（沿用 T4 草案）：L128/L512 × fused/two_pass，每 config 30 独立 paired blocks（各自 reset+prefill、AB/BA 随机 seed），主指标 paired log(speedup) + geometric mean + bootstrap 95% CI；CI 跨 1.2× 最多扩 50；Smoke 3–5 对不入统计。**意义**：把 E7 n=5 相关样本升级为正式统计判定——这是 ACL 主会竞争力的核心解锁项。

## G3. 质量评测解冻（LAMBADA + RULER）

**协议**：tokenizer 已 pinned（`d02ad6cb…`）。LAMBADA（准确率）、RULER（S-NIAH 1/2/3，短上下文 1K-4K 以内即可——不做 64K 长上下文，因 prefill 显存 4GB 限）。三方对比 fused/two_pass/reference：**质量非劣性受控检查**（不做"成功"宣称，只报 delta）。

## G4. 新堵点探索（用户要求"继续调研其他可能堵点"）

**候选假设**（基于已有 census 数据可立即验证的）：
- H9：lm_head 64MB GEMV 每 token 只用最后一位置但流全 vocab——是否 decode wall 的隐藏大项（census 显示 unattributed 主体即它）。
- H10：wte embedding gather 在 decode 的开销被低估。
- H11：24 层循环的 Python dispatch 顺序锁（decode_step 无批间并行机会）——已由 OPT-3 证实方向，但"每层多少"未拆。

## G5. 即插即用方法验证（用户要求"即插即用的方法"）

**候选**（不改 kernel 数学、可在现有桥接上试的）：
- P1：`torch.set_float32_matmul_precision` / TF32——BF16 权重下可能无差，1 行试。
- P2：CUDA Graph capture decode step（需授权——用户"GPU 全权"含此项；但 state 每步变化，需验证 capture 是否合法）。
- P3：`torch.compile` decode_step（eager→reduce-overhead）——不动数学，1 行试。
- P4：MLP fc1/fc2 合并为单 GEMV（SwiGLU 门在中间——数学等价重构，不改 kernel 语义但改 Python 调用图）。
- 判定：**每个候选先 OPT-3 直测 A/step 对比基线**——A/step 显著下降即"即插即用收益"证据。

## 统一运行封装规范（三计划共用，2026-12-01 Plan Auditor 阻断项①）

所有 G 系 GPU/CPU 运行一律遵守（与 T3/OPT-3/T4 先例一致）：
- **退出码直接捕获**：启动进程后 PassThru→WaitForExit→Refresh→**读取真实 ExitCode**，落日志 `START ... pid=<pid>` / `END ... exit=<code>` 成对 append-only；**禁止事后回填或推断 exit**。
- **abort 规则**：exit≠0、显存超限（G3: >3.5GB）、护栏失败（finite/state_count/rel_logits 超阈）→ 立即中止该 run 并记 `abort_reason`，半成品文件标记 `.partial` 不入统计。
- **retry 规则**：重试必须换新 run_id（时间戳后缀）且不得覆盖既有产物；同一 arm 连续 2 次瞬态失败 → 停线报告。
- 每次运行显式 `TRITON_DEFAULT_FP_FUSION=0` 并在输出 JSON 记 `env` 字段。

## 审计闭环

每个 G 子项独立走五角色链（CA 方案→实现→CA diff→EA 签→PS 复签→运行（RM）→EA 结果→DA→Plan）；共享基线提交一次。
