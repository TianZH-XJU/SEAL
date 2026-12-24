# 实验审计 — Phase 1 审批包协议审查（设计评审，非实施授权）

- 角色：Experiment Auditor（角色 B）；只读；本文件为唯一写入，不改 `PHASE1_APPROVAL_PACKET.md` 或其他文件。
- 对象：`D:\experiment-tzh\PHASE1_APPROVAL_PACKET.md`（v1，`PLANNING ONLY`，基线 `b4271a9f2ca06143adab973292ed165359d99f17`，日期 2026-11-27）。
- 性质：PLANNING ONLY——未实施 `--mode`、未改 `profile_model_decode.py`/bridge/kernel、未运行 Smoke/GPU/benchmark；本审查只评协议，不产生任何实验结论。

## 1. 协议逐项核对

| 核对项 | 判定 | 证据/说明 |
|---|---|---|
| 公平对照合同 | PASS | §2 固定同一 E4 checkpoint（SHA `295ECD66…`）、pinned tokenizer `d02ad6cb…`、同一 prompt/token 序列、BF16 权重、FP32 state、`fp_fusion=0`、batch=1；每单元 `reset_states()`→相同 prefill→相同 decode token；只比 fused(bv16/w8) 与 two_pass(8/4)，FLA reference 仅作 correctness oracle；profile run 与非 instrument timing 分文件/标签。 |
| 模式交错 | PASS（有歧义，见 §2 残留） | §8 明确 L128: fused→two_pass、L512: two_pass→fused；§2 另称“可用固定 seed 决定顺序并写入 JSON”，两种表述需择一或明确优先级。 |
| Smoke 最小规模 | PASS | §7 `L=128, S=4, batch=1`，fused/two_pass 各一次，仅验工具连通、`--mode` 生效、trace/JSON、state/conv snapshot 与有限性；**不计算 speedup、不做 bootstrap、不出性能结论**；命令显式 `TRITON_DEFAULT_FP_FUSION='0'`。 |
| Phase 1 矩阵 | PASS | §8 L128/L512 × fused/two_pass，S 统一 16，profile 与 correctness 分开跑，batch=1；输出 trace/structured JSON、阶段表、correctness sidecar。 |
| 阶段标签 | PASS | §3 固定 7 个标签 `qkv_projection`/`short_conv`/`gate_projection`/`recurrent_kernel`/`output_norm_projection`/`residual_mlp_rmsnorm`/`host_dispatch_launch_gap`；host gap 标 derived 而非 kernel；不可拆标 `stage_status="unavailable"`、保留 aggregate/unknown、不得猜数。 |
| 计量层级不可相加 | PASS | §4 分 CPU op-level、CUDA op-level、CUDA kernel-level、区间级、launch；明令 op-level 与 kernel-level 百分比不得相加，不以单次聚合表定瓶颈。 |
| Trace 回退 | PASS | §5 首选 Chrome trace → structured Torch JSON（`trace_backend="torch_structured"`）→ 带标签聚合 JSON（缺项 unavailable）→ Nsight 标 `unavailable` 不作 blocker；§9 逐级降级且“trace 与 fallback 均丢失”才中止。 |
| Correctness sidecar 与中止 | PASS（口径需明确，见 §2 残留） | §6 独立 run、不落入计时区间，保存末位置 logits、每层最终 S 与 conv_hist，fused/two_pass 各存，比较 MaxAE/相对误差；中止条件非有限、state≠24、相对误差>5%；§9 另有 OOM 缩小 Smoke 至 L=64/S=2、仍 OOM 则 STOP，以及非零退出/Traceback/超时/冻结 hash 变化等中止。 |
| 边界与禁止 | PASS | §14 不实施 code/Smoke/benchmark、不解禁 E2/E8、不启动框架、不做 CUDA Graph；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`、系统 FAIL/NO-GO 不变；`37 passed` 明确为历史归档、远端无 CI status 可验。 |
| EA/CA/DA/RM/PS 审批链 | PASS（设计层） | §13 明确各角色审什么与拒绝返修；§15 PS 决定 `PENDING_PS_REVIEW`，若 YES 仅限 code+Smoke（T2），不含 T3/T4/T5。 |

## 2. 残留设计风险（实施前须澄清，非阻断本设计评审）

1. **交错顺序口径冲突**：§8 表格固定顺序与 §2“固定 seed 决定顺序”并存；建议以表格为准、seed 仅记录且不改变顺序，或明确二者优先级，避免不同实现跑出不同顺序却都声称合规。
2. **correctness 比较口径未定义**：§6 只说 fused 与 two_pass 各自保存并比较 MaxAE/相对误差，未明确“与谁比”（须包含 FLA reference 三方对照，且定义 `rel_logits` 为 E7 同款 `max/|ref|max`），也未说明 `conv_hist_max_abs` 的比较基准；须在 schema 中写死。
3. **`host_dispatch_launch_gap` 公式未定义**：§3 称由 CPU wall 与 CUDA Event 差值推导，未给符号约定、单位与是否取均值；须写进 schema，否则可能出现负值或误读为 kernel 时间。
4. **Smoke 与 Phase 1 的授权边界**：§7/§8 均写“获批后”；本 EA 决定不构成对 code+Smoke 或 T3 的授权，须 PS §15 明确 YES 且 Smoke 通过、CA/EA/RM 各自签字后方可执行。
5. **profile 与非 instrument timing 隔离**：§2 要求分文件/标签，§11 schema 应显式包含 `instrumented` 标志与对应产物路径，避免把带 hook 的时间当 TPOT。
6. **历史 pytest**：`37 passed` 为归档记录，不得在本阶段作为新回归证据。

## 3. 适用实验风险评估（当前 PLANNING ONLY）

- 无 GPU 运行、无显存压力、无长跑、无 OOM/超时事件；未产生新正确性/性能/质量结论；未改任何 kernel/模型/冻结产物；NO-GO 与永久边界不变。
- 未来风险由 §9/§12 的中止条件与 RM 阈值控制；届时按实验类型重新启用 RM（见下）。

## 4. RM 与授权状态

- **RM=N/A（当前阶段）**：本轮只有协议审查、无进程/PID、无 GPU/长跑/显存风险；Phase 1 code+Smoke 获批后按 §12 启用（每 profile >10 min、总 >30 min、非零退出/OOM/非有限/state≠24 即中止；短 Smoke 可 N/A 并写明理由），由届时 RM 签署。
- **EA 授权状态：`PENDING_DESIGN_REVIEW` / `N/A`**——协议设计层面可执行性已核对并提出残留项；未实施 Smoke/GPU，故 EA SIGN_OFF 为 N/A，**不授权任何全量实验、不授权 Phase 1 code+Smoke 或 T3/T4/T5**；待 PS §15 明确 YES、代码 diff 经 CA、Smoke 通过并经 EA 另行签字后再评估。

## 5. 决定

**DESIGN REVIEW COMPLETE（PENDING_DESIGN_REVIEW；实验授权 N/A）。** §2 残留六项须在 code+Smoke 审批前澄清；永久边界（算子 1.809× 与模型 1.03× 并列、系统 FAIL/NO-GO、Stage7/Stage8、E2/E8 冻结、LAMBADA/RULER 未评测、已读全文=0、不宣称 NLP/系统贡献）持续不变。
