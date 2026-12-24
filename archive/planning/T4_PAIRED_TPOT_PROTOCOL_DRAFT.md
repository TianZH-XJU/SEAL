# T4 优化前独立配对 TPOT 协议草案（PLANNING ONLY / NOT AUTHORIZED）

> 状态：**草案，未授权，不得执行**。来源：`NEXT_PHASE_EXECUTION_TREE.md` §6。前置：正式 T3 完成且获新 PS YES。
> 目的：在优化前建立模型级独立基线，使优化前后可比，不把"发现瓶颈"与"优化后更快"混为一事。

## 1. 测量单位

一个独立 paired block：fused 与 two_pass 两个 arm **各自** `reset_states()`、重新 prefill，再对同一 token 序列 decode。AB/BA 随机化并记录 seed；两 arm 不共享 recurrent state 轨迹。禁止复用 E7 的 n=5 相关样本，禁止用同一 state 轨迹连续计时充当独立重复。

## 2. 主矩阵

| 项 | 值 |
|---|---|
| 长度 / steps | L128/L512 × S16/S32，batch=1 |
| 主配置 | 须**预先声明**，不得事后挑最好一格 |
| 每主配置配对数 | 30 个独立 paired blocks |
| 扩样 | 95% CI 跨越 1.2× 且满足预注册精度条件时，最多扩至 50 对；到上限停止 |
| Smoke | 3–5 对，只验证 harness，**不纳入正式统计** |
| 环境 | E4 checkpoint、BF16/FP32 state、fp_fusion=0、同 tokenizer/prompt hash |

## 3. 统计

- 主指标：paired `log(speedup)` 分析、geometric mean speedup、bootstrap 95% CI。
- 另报 median paired speedup、paired difference、全部原始点。
- CUDA Event 与 CPU wall-clock 分开报告；不以 p95/p99 作 n=30 主结论。
- 多重比较：预先声明主配置与处理方式，禁止事后择优。

## 4. 判定

- CI 下界 >1.2×：在该实测范围支持系统门槛。
- CI 上界 <1.2×：确认该配置未达门槛。
- CI 跨门槛：按预注册上限扩样，之后 `INCONCLUSIVE`。
- correctness/state continuity 系统性失败：停止并回 CA，不允许静默丢弃失败样本。

## 5. 审计与边界

- 执行前：PS YES → CA 预审 → EA 设计签署 → Smoke → CA Smoke 后复审 → EA SIGN_OFF → PS 放行 → RM 完整启用。
- E7 的 1.03265×/1.02638× 仅作历史观察（n=5 相关样本、顺序固定），不得构造独立 bootstrap CI。
- 算子 1.809× 与模型 TPOT 并列；质量非劣未证；系统 FAIL/NO-GO、Stage7/8、E2E8 冻结不变。
- 本草案不授权任何 GPU 运行、样本采集、bootstrap 或 CI 计算。
