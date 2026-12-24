# RM 审查报告 —— Phase 1 审批包 §12 监视计划（PLANNING ONLY）

- **角色**：运行监视智能体（RM），只读；本报告为唯一新建文件，未改源码/数据/日志/其他报告。
- **审查对象**：`D:\experiment-tzh\PHASE1_APPROVAL_PACKET.md`（8,912 B，mtime 2026-11-27 03:14:50 +08:00），重点 §12「RM 阈值（本包仅计划；届时启用）」，并交叉 §6/§8/§9/§11/§13。
- **本轮判定**：**RM = N/A**（PLANNING ONLY，无长跑、无实验、无进程、无日志增长）。这是协议审查而非运行监视，不是漏监。

## 1. N/A 取证（当前无运行实体）

| 项 | 实测 |
|---|---|
| 进程 / GPU | `python / pytest / benchmark / nvidia-smi` 进程 0 命中；GPU **9 MiB / 4096 MiB、util 0%** |
| 日志增长 | 最新结果日志为 `e7_stats_recompute_r2.log`（382 B，11-27 02:34:24，属上一 Phase 0 轮）；**无任何结果文件 mtime 晚于审批包 03:14:50**；`e7_formal.log` 仍 9,358 B / 11-26 03:45:32 |
| Phase 1 产物 | `profile_<mode>_L<L>.trace.json` / `*_stages.json` / `profile_correctness_*` / `profile_summary.json` **均不存在** |
| 代码状态 | `scripts/profile_model_decode.py` 仅有 `--length` / `--steps`，无 `--mode`，且 `set_mode("fused")` 写死 —— 与包内 §4/§14「未实施」自述一致 |
| git | HEAD `b4271a9f2ca06143adab973292ed165359d99f17`，与包内基线行一致 |

## 2. §12 阈值可执行性评估

总体：**数值阈值可执行，协议落地为「条件可执行」**；按现状**不可直接启用**，需补 §3 的 6 项输入。

| §12 条目 | 判定 | 分析 / 所需补足 |
|---|---|---|
| 每个 profile 墙钟 >10 min | 条件可执行 | 需定义「profile 单元」边界：§8 为 L128/L512 × fused/two_pass 共 4 个 profile 单元，另有 4 个 correctness sidecar；须明确 sidecar 是否单独计时、Smoke 是否豁免。日志 START/END 须含 `L`、`mode`、`PID`、时间戳 |
| 总 >30 min | 条件可执行 | 需定义总窗口（建议首 START→末 END），并明确是否含 correctness sidecar / 失败重试 |
| 非零退出 | 可执行（需约定） | 需 END 行带 `exit=`；建议统一包装 `python -u … 2>&1 \| Tee-Object -Append -FilePath <log> -Encoding utf8; exit $LASTEXITCODE` |
| OOM | 可执行（需注意编码） | E7 日志曾出现 ASCII START/END + UTF-16LE JSON 混合；建议固定 UTF-8 无 BOM，RM 侧按多编码解码扫描 `CUDA out of memory / OOM / Failed to allocate` |
| 非有限值 | **部分不可执行** | §11 最小 schema 只有 `max_abs_logits / rel_logits / state_count / conv_hist_max_abs`，无显式 `finite` 布尔；且 Python `json.dumps` 默认可写非标准 `NaN`，RM 解析器可能直接失败。建议补 `finite_logits / finite_state / finite_conv` 布尔并要求 `allow_nan=False` |
| state≠24 | 可执行（有风险） | schema 含 `state_count`；但 §10 的只读 `get_state_snapshot()` 尚未实现，字段缺失时不得静默判 PASS，须标 `unavailable` 并上报 |
| 记录编排 PID / 每模式子 PID | 可执行（需启动前输入） | 包内未给 PID/命令；启用时须由主会话登记编排 PID、每模式子 PID 与父子关系 |
| 日志 START/END | 可执行（需约定） | 包内只规定 JSON 输出路径（§11），未规定 Phase 1 统一日志绝对路径与标记格式；须补齐 |
| 显存峰值 | **不可直接执行** | §11 schema 无 `peak_memory_mb`；§12 只说「记录」而未给告警阈值；§9 仅提「4GB OOM」建议补 `peak_memory_mb` 字段并以 **>3600 MiB** 为警戒阈值，采样 `nvidia-smi` 或脚本内 `torch.cuda.max_memory_allocated()` |
| 短 Smoke 可 N/A | 可执行 | §7 Smoke 仅 L128/S4 ×2、只验连通性，符合 N/A 条件；须写明理由（本轮即范例）。**T3 正式 4+4 矩阵必须启用 RM，不得 N/A** |

**协议对齐缺口**：§9 的 `logits 相对误差 >5%`、`trace 与 fallback 均丢失`、`冻结 hash 变化` 未进入 §12 阈值清单，§13 RM 行也未列；§6 的 >5% 属 sidecar 中止条件。建议 RM 至少报告这三项，或由 §13 明确移交 DA/CA，避免出现「中止条件存在但无人监视」。

## 3. 未来启用条件（RM activation checklist）

1. **授权前置**：PS 明确 YES 签字（仅 T2 code+Smoke）且 EA SIGN_OFF；未授权则不开监视、不跑实验（§15）。
2. **代码前置**：`--mode fused|two_pass`、每模式独立 `reset_states()`+prefill、只读 state snapshot 实现，并经 CA 报告 PASS（当前脚本无 `--mode`）。
3. **运行输入**：主会话提供编排命令、编排 PID、每模式子 PID、统一日志绝对路径、START/END 标记格式（含 L/mode/PID/exit/时间戳utf-8）与固定 seed/交错顺序。
4. **schema 补齐**：§11 增 `finite_*` 布尔、`state_count`、`peak_memory_mb`、`abort_reason`；JSON 写盘 `allow_nan=False`。
5. **阈值定义**：profile 单元与总窗口边界、显存警戒值（建议 3600 MiB）、冻结 hash 基线（含 checkpoint/脚本/manifest）、§9 三项对齐归属。
6. **执行规则**：Smoke 短跑可 N/A+理由；正式 T3 矩阵必须启用 RM；任一阈值触发立即报告并建议中止、保存日志/产物/进程现场；RM 默认不擅自 kill，需主会话授权。

## 4. 结论

**本轮 RM = N/A**：无长跑、无进程、无日志增长，§12 处于「仅计划」状态，无可监视对象。§12 阈值设计方向正确且多数可执行，但需补足上述 6 项输入后方可启用；当前请勿据本包直接声称「RM 已就绪」。历史 E3–E9 长跑 RM 报告结论仍有效，本轮未改动。
