# PS §54 授权签 — T4 统计增强（主进程代签）

- 日期：2026-12-01；角色 Plan Supervisor（主进程代审，subagent 平台不可用，如实记录）。
- 授权链：项目所有者 2026-12-01 "允许T4统计增强" + CA 方案 PLAN PASS + CA diff DIFF PASS + EA 执行前 SIGN_OFF（`reviews/ea_t4_signoff.md`）。
- 基线：HEAD `ca33ec5`（T4 代码尚未提交，未跟踪文件：`t4_paired_blocks.py`、`analyze_t4.py`、测试追加）。

## 裁定

**T4_AUTHORIZED**：30 paired blocks × 4 configs（L128/L512 × fused/two_pass），AB/BA 随机化，bootstrap 95% CI，三分支预注册。

## 边界

- 仅 T4 矩阵与白名单 2 文件；无 kernel/model/冻结产物改动；E7 原始产物不覆盖。
- 预期落点 `GATE_12X_NOT_SUPPORTED`（CI 上界 < 1.2×）——这是**正向证据**（强化负面结果统计强度），不是失败。
- T5/T6/OPT-4 不在签署内；系统 NO-GO、E2/E8 与框架集成继续冻结。
- 跑后门槛：EA 结果审计（CI 判定 + 与 E7/E13/E14 一致性）→ DA → Plan → E17 落账 + PAPER_DRAFT 升级。

## 永久边界不变

算子 1.809× 与模型 1.03× 并列；系统 FAIL/NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结；质量非劣未证；LAMBADA/RULER 未评测。

## §55 PS 复签：G3 质量评测收口（2026-12-01）

- 依据：项目所有者 2026-12-01 全授权（"授权本机GPU的全部使用……严禁等我审批"）——本签署为**代行记录**，非用户逐条审批。
- 事实：G3 全量 12 run + 8 summary 全 exit=0；LAMBADA n=5153 三模式 0.0448/0.0448/0.0450、配对 CI [-0.06,0.0]pp；RULER 1K/2K/4K 全模式 0/50（地板）。EA full PASS(conditional)、DA PASS(conditional)、Plan G3 数据 PASS/正式收口条件已整改（CA 代码复审并行）。
- 口径：**仅"受控检查未见可测差异；受地板效应限制不构成质量非劣性证据"**；禁"质量成功/等价/无退化/受控检查通过"；永久边界"质量非劣性未证"保持。
- 判定：`G3_CLOSED_FLOOR_PARITY_DISCLOSED`（数据/协议层）；正式发布仍需 CA 代码复审 + E18/PAPER_DRAFT 升级条目。

## §56 PS 复签：G5 探针预运行（2026-12-01）

- 依据：同上全授权。
- 范围：P3(tf32) → P1(compile) → P4(仅 P1 CONFIRMED 作归因) → P2(graph，诚实不可行即记录)。成对协议 ≥10 对 AB/BA、bootstrap CI、rel_logits 1%/1%/5%/5%、env 记录 fp_fusion+tf32。
- 门：CA F1–F7 已 PASS（含 F7 修复重审）；EA 预运行签署进行中；**2 对 dry-run 通过后才跑正式 10 对**；每候选独立五角色收口。
- A/step 只回答"方法是否减少 wall"，不宣称 speedup/门槛翻转；E7/E13–E16 不覆盖。
