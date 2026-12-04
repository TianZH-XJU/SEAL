# NEXT-PHASE 执行计划审计（Plan Auditor，五角色链第 1 环）

- 对象：`PHASE_G_PLAN.md`（G1–G5）、`G3_QUALITY_EVAL_PLAN.md`（v2）、`G5_PLUGGABLE_PLAN.md`，附时序与退出码要求专项。
- 审计方式：只读；未改源码/数据/报告；未占用 GPU。交叉核对：`scripts/quality_eval.py`、`scripts/download_quality_data.py`、`tests/test_profile_tool.py`、`reviews/ca_g3_quality_plan.md`、vendored FLA（`third_party/flash-linear-attention`）、全仓 `TRITON_DEFAULT_FP_FUSION` 记录。
- 背景态：T4 L128 = INCONCLUSIVE（geo mean 1.14, CI [0.96,1.37]）；L512 矩阵运行中（独占 GPU）；GDN 340M 下载中（仅 config.json 在案）；质量评测 smoke 未跑。
- 日期：2026-12-01。审计者：Plan Auditor（并行 subagent）。

---

## A. PHASE_G_PLAN.md（G1–G5 总计划）

### A1. GDN 340M 适配器步骤规范度 — **FAIL**
- 桥接只有一句："新适配器（HF FLA GatedDeltaNet → 我们 fused/two_pass kernel 桥接），不改 kernel 数学，只写权重加载+decode 桥接"。缺失以下必须实现物的明确定义：
  1. HF safetensors → 我方模块的**权重命名映射表**（24 层 q/k/v/gate/up/o/conv/norm 逐一对应，lm_head/tied embedding 处理）；
  2. **E=1 特例路径**：我方 fused/two_pass kernel 是否接受第二 key 维为零/1 的输入（`src/` 内 grep `second_key|expand E` 无命中，未见 E=1 支持证据）——若 kernel 端需要 squeeze/广播适配，属于"decode 桥接"还是"改数学"，计划未界定；
  3. **验收判据缺失**：适配器正确性必须有数值判据（例：与 FLA 官方 `fused_recurrent_gated_delta_rule` 在固定 token 序列上逐 logits rel diff ≤ 阈值、greedy decode 逐 token match 率），计划**一个数字都没写**。
- 结论：适配器步骤是 G1 里最重的工程件，却只有方向描述、无 acceptance criterion → FAIL。

### A2. G1 缺失的预注册判定规则 — **FAIL**
- "OPT-3 直测（A/step vs G_ub 该模型口径）→ 两级堵塞点跨模型复现判定"——**"复现"的数值门槛未定义**（T4 有 1.2× CI 门槛，G1 什么都没有）：A/step/G_ub 达到多少算跨模型复现？多少算不复现？三方（fused/two_pass/官方 FLA）对比的判定规则（谁对齐谁、容差多少）也未预注册。
- 下载完成后"SHA256 登记、五角色链启动" ✓（有门），但**下载失败/部分文件/SHA 不匹配的 abort-retry 规则缺失**。
- 备选模型（m-a-p DeltaNet 变体）启用条件写了"若 m-a-p 加载失败" ✓。

### A3. FLA 模块路径引用错误 — **CONDITION**
- PHASE_G_PLAN 第 23 行写 `fla.ops.gdn.fused_recurrent`——vendored FLA **不存在 `fla/ops/gdn/` 目录**（glob 无命中）；第 26 行 `fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule` **正确存在**（`fla/ops/gated_delta_rule/fused_recurrent.py:321`）。同一文件两个路径互相矛盾，错的那条出现在"泛化实验将获三方"的关键论证里，须改正后再送 CA。

### A4. G2/G3/G4 摘要段 — **PASS（G2）/ 见 B、C** ；G4 H9–H11 仅为假设清单，无判定门槛（可接受，属探索性条目，但每条开跑前须补"何为证实"）。

### A5. 审计闭环声明 — **PASS**
- "每个 G 子项独立走五角色链" ✓ 与项目惯例一致。

---

## B. G3_QUALITY_EVAL_PLAN.md（v2）

### B1. CA 5 项必修在计划文件内落实情况 — **PASS（文件层）/ FAIL（实现层）**
计划文件层（逐条对 `reviews/ca_g3_quality_plan.md` §7 验证）：
1. LAMBADA 末词多 token 协议（§2.1）✓
2. RULER 查询/答案/位置（§2.2：去 `[:-64]`、完整答案 EM、3 位置分桶、合成声明）✓
3. 四分支判定 + 5pp margin + bootstrap 预注册（§2.4）✓
4. 纯函数与 GPU 分离（§3）✓
5. 运行时追溯 + 旧脚本冻结（§5）✓
→ 计划文件内 5 项**均在**。

实现层（对 `scripts/quality_eval.py` 实测核验，发现计划承诺与代码严重脱节）：
- **(a) bootstrap/CI 完全没有实现**：全文件无 bootstrap、无 CI 计算、`classify_quality_outcome` 定义了但 **main 从未调用** → 四分支判定目前**产不出来**。计划 §2.4 的核心裁决机器缺失。
- **(b) RULER 三个"任务"是同一份数据**：`s_niah_1/2/3` 全部用 `ruler_needle_sample(20261126+i, L)` 同种子同函数生成 → 450 样本实为 **150 唯一样本 ×3 复制**，伪重复使 n≈450 的功效论证（margin 5pp 依据）失效。
- **(c) 位置 3 分桶（前/中/后）未实现**：采样范围 `range(L//4, L-10)` 直接排除前 1/4，"前"桶不存在，无分桶字段输出。
- **(d) `prefill_mode_invariant: True` 是硬编码**，不是三模式断言——计划 §2.3 承诺"三模式断言一致"，实现是写死的 True（追溯性造假风险，须改为真实校验或删字段）。
- **(e) `input_ids_sha256` 逐样本 id 输出未实现**（计划 §2.3 承诺）。
- **(f) >3.5GB 中止条件未实现**（计划 §2.2 承诺，代码只记录 `memory_peak_mb` 无 abort 分支）。
- **(g) pinned revision 未实现**：`download_quality_data.py` 调 `load_dataset("lambada", split="test")` **无 revision 参数**；`TOKENIZER_REVISION` 常量定义后从未使用；计划/CA 承诺的"复用/校验 dataset_manifest.json 的 tokenizer 与 LAMBADA 哈希"**代码里完全没有 manifest 读取**（CA review 第 35 行打了 ✓，实际未实现——CA diff 环节须重开）。
→ 计划文本 PASS，但按此计划写出的代码**不满足计划本身**；CA diff 必须以本清单为复审要点。

### B2. RULER 合成规格（50 × 3 tasks × 3 lengths）— **CONDITION**
- 代码默认 `--n-samples 50`、tasks 3、lengths 默认 [1024,2048,4096]（download 脚本）✓ 数字对得上 n≈450。
- 但计划**正文从未写出 50/3/3 规格**（只在功效段间接出现 n≈450）；且 `quality_eval.py --length` 是**单值参数**，一次运行只产一个长度 → 全矩阵 = 3 lengths × 3 modes = 9 次 ruler 运行 + 3 次 lambada 运行，**编排方式与总输出路径计划未规定**。预注册文件应写死规格与编排。

### B3. LAMBADA HF auth 与 fallback — **CONDITION（偏 FAIL）**
- 计划 §2.1 只写"（HF，pinned revision）"——**未声明 LAMBADA 是否 gated/HF token 要求，未写 fallback**。
- 代码 fallback = 打印手工下载 URL，**然后带着缺失文件继续跑**：`lambada_openai.jsonl` 不存在 → `passages=[]` → `valid=0` → 输出 `exact_match_acc=0.0, n_valid=0` **照样落盘不报错**（静默假结果风险）。fallback 必须改为 fail-fast（非零退出），且计划须明写 auth 缺失时的处置分支。

### B4. 指标定义与非劣性 margin 预注册 — **PASS（计划层）**
- LAMBADA：teacher-forced 全末词 exact match 主指标、first-token 仅诊断、覆盖率披露 + <5% 降级 ✓。
- RULER：完整答案 EM、synthetic 声明 ✓。
- margin = 5pp 预注册、四分支、bootstrap（≥10,000、seed、percentile/BCa、分层键）预注册 ✓。
- **CONDITION 点**：5pp margin 只按 RULER 功效论证，LAMBADA n≈5k 半宽 1.4pp 却共用 5pp（过宽、方向性偏松）；建议 LAMBADA 单列更紧 margin 或明文说明"两任务共用 5pp 为有意选择"。分支完备性（穷举）✓。

### B5. 红线与产物保护 — **PASS**
- 拒覆盖 ✓（代码 `refusing to overwrite` 实测存在）、tokenizer pinned、旧 `run_quality_eval.py` 冻结、E7/E13–16 不覆盖 ✓。
- **小 CONDITION**：代码 `os.environ.setdefault("TRITON_DEFAULT_FP_FUSION","0")` 静默补环境变量，而项目先例是"启动命令显式设置 + UNSET 即 fail"（t4_paired_blocks.py 是纯断言式）——建议与先例对齐，避免掩盖启动错误。

---

## C. G5_PLUGGABLE_PLAN.md（P1–P4）

### C1. P3（TF32）与 `TRITON_DEFAULT_FP_FUSION=0` 是否矛盾 — **CONDITION**
- **不是同一旋钮**：fp_fusion=0 关的是 Triton kernel 的 FMA 融合（精度保真/复现性，EA 2026-11-26 钉死、所有脚本硬断言）；TF32（`set_float32_matmul_precision('high')`）动的是 cuBLAS fp32 matmul 的精度。二者作用对象不同，**无直接机制冲突**。
- **但意图相反**：一个为保精度禁融合，一个为提速降精度。G5 计划**全文未提 `TRITON_DEFAULT_FP_FUSION`**，未写 P3 运行时是否仍强制 =0、TF32 开关是否记入输出 JSON/环境指纹、TF32 结果是否允许与冻结基线（144.9–161.8ms 档）并排比较。按项目"每次运行显式设置并记录"的规矩，G5 计划缺这一行即为缺口。
- 另注：E4 权重 BF16，主流 matmul 已走 BF16 tensor core，TF32 预期 no-op（计划已自认"可能无差"）——若 no-op 须按 `NO_EFFECT` 如实落账，不得含糊。

### C2. 测量协议是否如 T4 成对 — **FAIL**
- T4：30 独立 paired blocks、AB/BA 随机序、配对 log ratio、bootstrap CI。
- G5："每候选独立运行 OPT-3 K=16 A/step 直测"——**单次测量、无成对、无重复、无 CI**；判定阈值 >=10% 有效 / 5–10% 边缘 / <5% 无效虽已预注册（好），但**基线是 144.9–161.8ms 的区间（跨度 ≈11.7%）**，即基线自身波动 ≥ 判定阈值 → `PLUGGABLE_GAIN_CONFIRMED` 假阳性风险高。
- 必修：每候选与基线**背靠背成对交替采集（≥5–10 对，AB/BA 随机）**，用配对差分而非单点对区间。

### C3. 冻结产物风险 — **PASS（有小条件）**
- `opt_p<method>.json` 拒覆盖 ✓、E7/E13–E16 不覆盖 ✓、correctness 护栏（finite + state_count=24 + rel_logits ≤5%）✓、P2 capture 不合法如实报不可行 ✓。
- **CONDITION**：rel_logits ≤5% 容差极大，足以吞掉 TF32/P1 融合引入的真实数值漂移——建议对 P3/P1 用更严档（如 ≤1%）单列；另 P4 标题写"逐项独立判定"，执行顺序却写"P4 归入 P1 效果归因""与 P1 合并判定"，**自相矛盾**，须择一（建议 P4 仅作 P1 归因子项并明写）。
- `scripts/pluggable_probe.py` 尚不存在（计划阶段可接受），其 `--method` 枚举与三分支 classify 测试与计划一致 ✓。

---

## D. 时序审查（单 GPU、审计并行）

硬阻塞关系：
- **GPU 互斥**：L512 矩阵（运行中）→ 质量评测（smoke+全量 ≈4h+）→ G1 泛化跑 → G5 探针，四者串行。
- **G1 跑前阻塞**：checkpoint 下载完成 + SHA256 登记 + 适配器 spec 修正（A1/A2/A3）+ CA diff PASS。
- **G3 跑前阻塞**：LAMBADA 数据在案（且 fallback/fail-fast 修正）+ bootstrap/CI 补实现 + 位置分桶/任务去重修正 + smoke PASS + EA smoke 复审。
- **T4 收口阻塞**：L512 矩阵完成（分析本身 CPU）。
- **无 GPU 需求**：五角色补课（并行 subagent）、H9–H11 CPU 探索、T4 L128 分析、G1 适配器实现与 CA、数据下载、commit/issue 同步。

**推荐执行序**：
1. **（立即，并行、零 GPU）五角色审计补课**（并行 subagent）——它是后续所有签署的前置，最先补。
2. **（并行、零 GPU）T4 L128 分析先出**（`analyze_t4.py`），L512 完成后合入 → T4 正式 CI 判定（INCONCLUSIVE 如实结账）。
3. **（并行、零 GPU）H9–H11 CPU 探索**（census 重分析）+ **G3 数据准备**（`download_quality_data.py`，修 fail-fast 后跑）+ GDN 下载继续 + **G1 适配器实现/spec 修正/CA diff**（CPU 作业）。
4. **L512 跑完（GPU 解锁）→ T4 收口分析与结账**（CPU）。
5. **G3 smoke（GPU，每任务 5 样本×3 模式）→ EA smoke 复审 → G3 全量（GPU ≈4h）**——G3 审计链已闭（CA PASS），只欠 smoke，且数据/代码修正量小，排 G1 前。
6. **G1：下载完成 + SHA256 + 适配器验收判据补齐 → CA diff PASS → 三方泛化跑（GPU）**。
7. **G5 探针（GPU）**：先补 C2 成对协议；顺序按计划 P3→P1→P4→P2。
8. **commit/issue 同步**：每个 GPU 阶段收口时做一次（CPU、廉价），不阻塞也不推迟到最后一把梭。
9. 每阶段收口按 G 计划走完各自五角色链再进下一阶段。

理由：GPU 串行且 G3/G1 均被非 GPU 前置卡住 → 先把所有 CPU/网络作业与审计补课铺满等待窗，GPU 一空出先做已闭环的 G3，再做依赖下载+spec 的 G1，G5 垫后（协议尚需返工）。

---

## E. 中止/重试规则与退出码捕获专项（要求：直接捕获退出码，禁止事后补记）

| 计划 | abort 规则 | retry 规则 | 退出码捕获方法 | 判定 |
|---|---|---|---|---|
| PHASE_G_PLAN（G1/G2/G4） | 无（仅下载 SHA256 门） | 无 | 未声明 | **FAIL** |
| G3_QUALITY_EVAL_PLAN | 部分（RULER >3.5GB 中止；代码未实现） | 无 | 未声明 | **CONDITION** |
| G5_PLUGGABLE_PLAN | 部分（P2 不合法即止、rel_logits>5% 护栏） | 无 | 未声明 | **CONDITION** |

- 项目先例（T3/OPT-3）是 **.NET Process 直捕 `pid/exit`（PassThru→WaitForExit→Refresh→ExitCode，超时击杀记 `exit=<非零>`）**；三份计划**没有任何一份写出退出码捕获方法**，与"直接捕获、禁止回填"的项目要求相抵触。
- 必修：三份计划各补一段统一的运行封装规范——直接捕获 exit、非零即中止并记 `abort_reason`、重试换新 run_id 且不得覆盖既有产物、日志 append-only。

---

## 结论

**逐项判定汇总**
- A1 适配器规范：FAIL｜A2 G1 预注册判定：FAIL｜A3 FLA 路径笔误：CONDITION｜A5 审计闭环：PASS
- B1 CA 5 项（文件层 PASS / 实现层 FAIL：bootstrap 缺失、三任务伪重复、分桶缺失、invariant 硬编码、manifest/revision 未实现）｜B2 RULER 规格：CONDITION｜B3 LAMBADA fallback：CONDITION（偏 FAIL）｜B4 指标与 margin：PASS（CONDITION：5pp 两任务共用）｜B5 红线：PASS
- C1 TF32×fp_fusion：CONDITION｜C2 成对协议：FAIL｜C3 冻结风险：PASS（CONDITION：容差与 P4 矛盾）
- E 退出码/中止重试：FAIL（三计划均缺退出码捕获声明）

**修复优先级（阻断级）**：①三计划补"直接退出码捕获 + abort/retry"统一段；②G1 补适配器验收数值判据 + 跨模型复现门槛 + 改正 FLA 路径；③G3 实现层补 bootstrap/CI 调用链、任务去重、位置分桶、去硬编码、LAMBADA fail-fast 与 revision pin；④G5 补成对测量协议与 fp_fusion/TF32 环境声明。

PLAN_VERDICT: FAIL (三份计划均未声明项目强制的直接退出码捕获与 abort/retry 规则；G1 适配器与跨模型复现缺任何数值验收判据且引用不存在的 FLA 模块路径；G3 计划承诺的 bootstrap/四分支调用、位置分桶、任务独立性、revision pin 在实现中缺失或伪实现；G5 测量协议未按 T4 成对化且判定阈值小于基线自身波动，TF32 与 fp_fusion=0 环境规约的共存未预注册)
