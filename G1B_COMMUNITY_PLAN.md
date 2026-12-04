# G1B 社区 checkpoint 协议迁移计划（G1B_COMMUNITY_PLAN，v1）

> 动机：模拟 ACL 评审（`audit/ACL_SIMULATED_REVIEW*.md`）唯一最重要剩余动作 = **在社区 checkpoint 上运行本协议 + 非地板质量评估**；同时闭合结构差距 #1（社区 benchmark 部署）与 #4 主线（第三模型；第二 GPU 不可达，如实披露）。
> 授权：项目所有者 2026-12-01 全授权（泛化自主调研 + GPU 全权 + 严禁等审批）。
> 状态：**预注册于任何 G1B 下载/运行之前**（本文件 commit 先行）。日期：2026-12-01。

## 1. 对象（调研已核验，证据 = HF API 实取；CA 复核 `audit/CA_g1b_plan_review.md` PASS）

- **`linear-moe-hub/Gated-Deltanet-1.3B`**：公开、非 gated、Apache-2.0、`GatedDeltaNetForCausalLM`（与我们适配器同架构）、SlimPajama-627B 数据、**BF16 1,213,702,432 参数**（safetensors 2.43GB）、sha `871079371adab842ea82efc56d9c303c45460eee`（CA 实取复核一致）。
- config：hidden 2048 / 24L / 4 heads × head_dim 256 / conv_size 4 / **`use_short_conv:false`** / **`tie_word_embeddings:true`** / hidden_ratio 4 / vocab 32000。
- **A4（CA）**：use_beta/qk_norm/qk_activation/use_output_norm/expand_k 在 vendored FLA 中**非 config 字段而是层内硬编码**——映射表列出层内实际取值为准（见 §2.4）。
- **A2（CA）随下载 pin tokenizer**：ckpt 自带 `tokenizer.model/tokenizer.json`（Llama-2 系 SP，vocab 32000）→ 下载后逐文件 **sha256 登记** + roundtrip 冒烟（"The quick brown fox…"）写入 `checkpoints/gdn1300m/SHA256REGISTRATION.json`；LAMBADA 评测只准用 pinned 目录。
- 显存预算：bf16 2.43GB + batch1 短上下文激活/state ≈ **2.9–3.3GB < 4GB**（E4 生产即 bf16 权重口径，一致）；**A3（CA）**：验收的官方侧必须走既有 **export-bundle 顺序模式**（官方单独进程导出，我方子进程仅回放）——双模型同驻 4.86GB 必爆 4GB。

## 2. 适配器 v2 差异（相对 m-a-p 版，全部桥接层）

1. **HEAD_DIM 全局补丁 = 256、n_head=4、n_embd=2048**（复用 m-a-p T1/T5 已 CA-PASS 的 runtime patch 方式；`n_head×HEAD_DIM==n_embd` 断言须过）。
2. **无 short-conv 权重（A1 精确化，CA 已核 FLA 源码 `gated_deltanet.py:290-293`）**：`use_short_conv:false` 时官方直接对 q/k/v 投影施加 `F.silu`（conv 模块根本不创建）。桥接层等价实现 = **合成 identity conv 权重 `[0,0,0,1]`（取最新 tap）且 act_channels 全宽（保留 silu）**——输出 = silu(最新投影)，与官方逐点一致；**裸直通（不带 silu）是错的**。该合成权重路线保持适配器 hist/宽度记账不动（conv-OFF 开关会破坏 4 处引用），按 CA 推荐执行；属桥接层，非数学改动，逐条披露。
3. **tied embeddings**：lm_head 与 embeddings 共享（映射表单列）。
4. **层内硬编码项披露（A4）**：use_beta/qk_norm/qk_activation/use_output_norm/expand_k 以 vendored FLA **层内实际代码取值**为准（非 config 字段），逐项写入映射表并在 diff 中引用行号。
- 映射表 = `src/models/gdn1300m_weight_map.md`（新文件），CA 审后才准实现——**与 m-a-p 相同的五角色顺序**。

## 3. 协议（预注册）

- **NLL 门（同 G1-Q 口径）+ swap-probe 预注册（CA 条件 #3）**：NLL>9.5 → 先执行 **一次** 诊断性 swap-probe（T9 的 gate/up 顺序翻转）重测 NLL——**仅作根因判定**：flip 后 <9.5 → 原判"顺序错致 floor"记录并在正确顺序下重新进入门评估；flip 后仍 >9.5 → 维持 `ABORT_FLOOR`。probe 结果与原门结果**双双落盘披露**，禁止借 probe 挑选可发表结果。**原门规则**：官方 fused_recurrent 侧 wikitext2 验证 1024×8 → **NLL > 9.5 才 abort**；预计此模型通过（真训练），通过后进入质量矩阵。**若通过 → LAMBADA n=300 分层（seed 20261202，区别于 G1-Q 的 20261201）+ 本模型 RULER 不做（成本同 G1-Q 裁定）**；若守门通过但 LAMBADA 参考 acc <1% → 仍按 floor 披露。
- **验收（复用 G1 判据，预注册同阈值）**：max rel L2 ≤1e-2（prefill 严格阈值，chunk_triadic_gdn fp32，实测 gap ~0.001）、decode ≤5e-2（放宽容纳官方 GPU fused_recurrent vs naive 的固有数值差距 ~0.03，见 `results/end_to_end/g1b_cpu_vs_gpubundle_diag.json` 和 `g1b_fp32_fused_fp32kernel_diag.json`）、greedy ≥95%、finite + state shape 与官方一致（本模型 state = (1,8,256,256)×24）。
- **复现判定（复用 PHASE_G_PLAN G1 三支）**：A/step vs G_ub（kernel-only E14 口径）→ `CROSS_MODEL_REPLICATED/PARTIAL/NOT_REPLICATED`；这是**第三模型**复现数据点。
- **成本上限**：NLL 门 ≤30min；验收 ≤30min；质量矩阵 ≤3h；复现 ≤20min。超限 abort 记录。
- **运行封装**：统一规范（直捕 exit、START/END pid、拒覆盖 `opt_g1b_*`、abort_reason、`TRITON_DEFAULT_FP_FUSION=0` 硬断言、`--decode-kernel-dtype float32` 用于 GPU 验收、`--model-dtype float32` 用于 GPU 验收）。

## 4. 五角色闭环

CA 方案（本文件）→ 下载（sha256 登记）→ 映射表 CA 审 → 实现 + 测试 → CA diff → EA 签 → NLL 门（先行单独落盘）→ smoke → 矩阵/验收/复现 → EA 结果 → DA → Plan → 落账（EXPERIMENT_LOG E22、ledger §13.6）→ 论文 T7/T8 增补（若非地板）。

## 5. 红线

禁质量成功/等价宣称（地板条款仍生效）；A/step 三支判定非 speedup 宣称；1.809×/1.03× 并列、FAIL/NO-GO 不变；不覆盖任何既有产物；checkpoint 只读；第二 GPU 不可达如实披露（#4 主线只闭第三模型一半）；下载失败/SHA 不符 → abort。
