# 正式 T3 归因实验执行计划（已获项目所有者授权）

> 授权：项目所有者 2026-11-30 明确指示原文——"完成全部的归因设计实验并跑完，请你在找到为什么 1.89会变成1.03之前不要停止。……严禁等我审批，必须你自己持续运行"。此为 P0（PS YES）的用户级授权；PS 复签以 §48 记录。
> 范围：**仅正式 T3 归因矩阵**（L128/L512 × fused/two_pass × S=8 × 3 次短采集）。T4 paired TPOT、T5/T6 优化仍为独立阶段，不在本授权内。
> 研究问题：**1.809× 的算子收益在模型 decode 中损失到哪里**——用同协议阶段时间分布做归因。
> 永久边界不变：1.809× 与 1.03× 并列；系统 FAIL/NO-GO；Stage7/8；E2/E8 冻结；质量非劣未证；LAMBADA/RULER 未评测。

## 1. 代码改动白名单（修改前先交 CA 方案审查）

| 文件 | 改动 |
|---|---|
| `scripts/profile_model_decode.py` | 新增 `--formal`（不钳制 L/S；开启只读阶段标记；独立 correctness run；sidecar 落盘；`formal_` 前缀；`purpose=formal_t3_diagnostic`、`independent=false`） |
| `scripts/analyze_profile.py` | 新增 `summarize_formal`：按 (mode,L) 聚合 3 次采集的 stage 均值/稳定性，输出 fused vs two_pass 阶段分布对照与 Amdahl 实测占比核对；保留 `unavailable`；不做 speedup/TPOT 宣称 |
| `tests/test_profile_tool.py` | 新增：`--formal` 不钳制 L/S、前缀分离、`summarize_formal` 玩具数据、归因比例计算 |

不改 kernel/模型/state 语义/冻结产物。

## 2. 运行矩阵（12 次，run_id 唯一不覆盖）

| 顺序 | run_id | 说明 |
|---|---|---|
| 0 | `smoke_r0` | L128/S2 fused，验证 `--formal` 新代码路径；meta 标 `"smoke": true`，**不进任何聚合** |
| 1–3 | `L128_fused_r1..r3` | L128/S8 fused |
| 4–6 | `L128_two_pass_r1..r3` | L128/S8 two_pass |
| 7–9 | `L512_two_pass_r1..r3` | L512/S8 two_pass |
| 10–12 | `L512_fused_r1..r3` | L512/S8 fused |

- 产物 stem 统一为 `formal_<run_id>`（run_id **不得**以 `formal_` 开头，避免 `formal_formal_*` 双前缀）：如 `formal_L128_fused_r1_meta.json`、`formal_smoke_r0_meta.json`。
- `summarize_formal` **钉死排除** `smoke==true` 的行（S=2 样本不得混入 (fused,L128) 聚合），并按 (mode,L) 只聚合 r1–r3。

- 固定：E4 checkpoint、tokenizer `d02ad6cb…`、BF16/FP32 state、batch=1、`TRITON_DEFAULT_FP_FUSION=0`、seed=20261126、同 prompt/token（每 run 内部重置+重新 prefill；3 次采集仅看时间线稳定性，**非独立 TPOT 样本，不做 bootstrap**）。
- 模式顺序按 T3_APPROVAL_PACKET §2：L128 fused→two_pass；L512 two_pass→fused，写入各 meta 的 `mode_order`。

## 3. 编排与 RM（修复 Gate A 的 exit 缺口）

- PowerShell `Start-Process -PassThru` → `WaitForExit()` → **`$p.Refresh()` 后读 `$p.ExitCode`（直捕，禁止 NOT_CAPTURED）**。
- UTF-8 RM 日志 `results/end_to_end/phase1_profile_rm.log`：**追加写（append-only，禁止截断/覆盖——该文件现存 Gate A 的原始 `NOT_CAPTURED` 记录，属原始产物）**，格式 `START <mode> L<L> run=<k> pid=<pid> <iso8601>` / `END ... exit=<n> ...`。
- 阈值：单次 >10 min、总窗口 >40 min、显存 >3600 MiB、非零退出、OOM、Traceback、非有限、state≠24、rel_logits>5%、trace 双丢、**冻结文件 hash 变化** → 中止并保存现场。
- 新代码路径先跑**一次最小 Smoke**（L128/S2 fused，run_id `smoke_r0`）验证 `--formal`，再进全矩阵。

## 4. 归因分析方法（EA 依据）

1. 每 (mode,L)：3 次采集的各 stage `self_device_us` 均值与极差（稳定性检查）。
2. 6 个 record_function stage 的 device-time 和为分母，算各 stage 占比（**不用 wall-clock、不跨层级相加、profile 时间不作 TPOT**）。
3. fused vs two_pass 逐 stage 对照：找出 recurrent 缩小的比例与其余 stage 是否近似不变。
4. **Amdahl 实测核对**：设 two_pass 中 recurrent stage 占 6-stage device-time 和的比例 r，其余 1−r；若算子级 1.809× 在模型内成立，则预测的 **fused 相对 two_pass 的 device 总量加速比（= two_pass 总时间 ÷ fused 总时间，>1 表示 fused 更快，与 E7 口径同向）** 为 `1/(r/1.809 + (1−r))`。将该预测值与 E7 实测 1.032653×/1.026383× 对照（同为 fused/two_pass 方向），解释差值来源（host/launch、非 stage 操作、插桩失真等），并明示各层证据等级。**方向约定写死：任何报告不得把该比值写成 two_pass/fused 延迟比。**
5. 出口仅三种：`DIAGNOSTIC_COMPLETE_WITH_MECHANISM` / `DIAGNOSTIC_NO_SINGLE_DOMINANT_STAGE` / `DIAGNOSTIC_INCONCLUSIVE`；recurrent 占比更新须 7 阶段可识别 + 同协议 + 配对口径。

## 5. 审计闭环（五角色，逐步执行）

CA 方案审查 → 实现+逻辑测试 → CA 实际 diff → EA 协议签署 → Smoke → EA Smoke 复审 → 全矩阵（RM 全程监视）→ EA 归因分析 → CA 执行版本复核 → DA 主线裁定 → 下一步计划（Plan）→ 台账/checkpoint/提交。

## 6. 禁止

不得宣称 speedup/TPOT 改善/系统门槛翻转；不得把 12 次采集当独立样本做 bootstrap/CI；不得伪造阶段数值或补写缺失 stage；不得覆盖 Gate A/E7 原始产物；不得改动 kernel/state 数学或解禁 E2/E8/框架/CUDA Graph。
