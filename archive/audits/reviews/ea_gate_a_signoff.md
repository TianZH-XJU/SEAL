# EA 执行签署 — T3 Gate A Smoke（L64/S2，只读签署）

- **性质**：执行前签署（授权执行），非事后结果判定。EA 本轮只读核对，**未运行 GPU、未改代码**；本报告为唯一写入文件。命令的实测门槛须在执行后由 EA/DA/RM 再次复核，本签署不替代事后判定。
- **执行目标**：工作目录 `D:\experiment-tzh\triadic-gdn-inference`，PowerShell，UTF-8 日志，`$env:TRITON_DEFAULT_FP_FUSION='0'`；4 条命令按给定顺序执行。
- **基线/前置实核**：`git rev-parse HEAD` = `c8c645ead4ec98d94be1a0826250f62c5380b1d1`；工作树仅 4 个 §10 白名单文件 modified + 2 份未跟踪审查记录；CA 实际 diff = **DIFF PASS**（`reviews/ca_gate_a_diff.md`）；纯逻辑测试 `9 passed`（CA 报告/执行记录一致，EA 未重跑）；PS §43 仅授权 Gate A。
- **冻结 hash 实核（未变化）**：`T3_APPROVAL_PACKET.md` = `0CFD485054A57B1CD565D12ED63CAC554B062B21FCD124394BC0D0D3531B2D2A`；`NEXT_PHASE_EXECUTION_TREE.md` = `A54EC0D52A063E2A1E5CF6B444EFFB5950A69B7E1DA780ED79DE4E9C0DECCDEE`；checkpoint `model.safetensors` = `295ECD6605855B3BED9A6BE6291064003B6A74BF97C8FCA1B64BDC1CB9BDF9D5`（与包 §2 一致）。

## 1. 命令与同输入合同逐项核对

| 核对项 | 证据 | 判定 |
|---|---|---|
| 两模式各一次、fused 先 | 命令1 `--mode fused`；命令2 `--mode two_pass`；`--mode-order fused,two_pass` 显式传入并写入两 meta 的 manifest；执行顺序 1→2 | PASS |
| L64/S2 | `--gate-a` → `normalize_args` 无条件返回 `(64,2)`（L46-52），命令未传 `--length/--steps` 亦不影响 | PASS |
| 同 checkpoint/token/seed | `CKPT` 固定路径+SHA 实核；seed=20261126；prompt/token 每个 run 内同序生成；meta 记录 `token_hash` | PASS |
| BF16 权重 / FP32 state / batch=1 | `gpt.to(torch.bfloat16)`；`prefill_forward` 中 `S.detach().float()`；prompt `(1,L)`、tokens `(1,S)`、meta `batch=1` | PASS |
| fp_fusion=0 | `load_model` L88-89 强制校验 env，非 `0` 直接 RuntimeError（非零退出，不会静默污染） | PASS（须执行前显式设置） |
| 同 prompt/token hash | 同 seed/长度/生成顺序确定性一致；meta 有 `token_hash` 但无独立 `prompt_hash` 字段（非阻断，见条件 C3） | PASS（附核对条件） |
| 唯一 run_id / 不覆盖 | `--run-id fused_r1` / `two_pass_r1` → 产物 `gateA_fused_r1.*` / `gateA_two_pass_r1.*`；执行前实核 `results/end_to_end/` 无 `gateA_*` 与 `phase1_correctness_state_snapshot.json`；历史 `profile_*` 不被 glob 命中 | PASS |
| trace-backend / UTF-8 | `--trace-backend chrome`，Chrome 失败才写 `_events.json` 并标 `torch_structured`，双失败标 `unavailable`；各脚本写文件均 `encoding="utf-8"` | PASS（附日志编码条件 C2） |
| 命令3 `analyze_profile.py --gate-a` | glob `gateA_*_meta.json` 聚合两 meta，输出 `gateA_summary.json`，仅阶段可识别性、不宣称 TPOT/瓶颈 | PASS |
| 命令4 `--compare` | 显式指向命令1/2 的两个 sidecar；分母=two_pass 末位置完整词表 logits（非 FLA），阈值 5%；输出 `phase1_correctness_state_snapshot.json` | PASS |

## 2. 通过门槛（执行后逐项判定，任一不满足即中止）

1. 四条命令 `exit=0`，无 Traceback、无 CUDA OOM、无 timeout；产物均可解析。
2. 两 meta `stage_status="available"` 且 `missing_stages=[]`；7 canonical 标签全可识别，含派生量 `host_dispatch_launch_gap`（`status="derived"`）；`gateA_summary.json` 的 `all_stages_identifiable=true`；不可识别一律逐项 `unavailable`，不得补写/猜测数值。
3. `meta["finite"]=true`（sidecar `all_finite` 同时覆盖末位置 logits 与每层 `S`/`conv_hist`）。
4. 两 meta/sidecar `state_count=24`。
5. `compare_sidecars` → `correctness_pass=true`，`rel_logits<=0.05`，`reference_denominator` 明示 two_pass 末位置完整词表 logits。
6. `trace.active ∈ {chrome, torch_structured}` 且对应产物**实际存在并可解析**：chrome → `gateA_<run_id>.trace.json`；structured → `gateA_<run_id>_events.json` 且 `trace.events_path` 指向它。若 `active="unavailable"` 或 trace 与 fallback 双丢 → 中止。
7. `peak_memory_mb_profile < 3600 MiB`（同时回读 `peak_memory_mb_load`，分列不混算；不做外推）。

## 3. 中止 / 禁止事项

- 非零退出、Traceback、OOM、非有限 logits 或 state、`state_count!=24`、`rel_logits>5%`、trace+fallback 双丢、冻结 hash 变化 → `DIAGNOSTIC_INCONCLUSIVE` 或立即中止并保存现场。
- 禁止伪造阶段数值、禁止把 `unavailable`/`aggregate`/`unknown` 写成 ok、禁止外推瓶颈/speedup/TPOT、禁止把 Gate A 样本当正式 T3 数据。
- 任何重跑须换新的唯一 `--run-id` 并同步改写命令4 的两个 sidecar 路径，禁止同 ID 覆盖。

## 4. RM 条件

- 本次短 Smoke（预计 <10 min）允许 **RM=N/A + 理由**，但执行记录必须登记：编排 PID 与两个子进程 PID、每条 START/END（UTC+08:00）、exit、峰值显存（load/profile 分列）、无残留进程核查、UTF-8 日志路径；N/A 理由写明“短跑、无长跑风险”。
- 正式 T3 采集必须按包 §9 启用完整 RM（START/END、PID、超时/显存/OOM 阈值）；**本次 N/A 不得沿用到正式 T3**。

## 5. 执行条件（不改动命令，须执行方满足）

- **C1**：PowerShell 中用 `$env:TRITON_DEFAULT_FP_FUSION='0'` 显式设 env；脚本自带校验，未设即失败，不得以其它方式绕过。
- **C2**：stdout 重定向为 UTF-8（如 `Out-File -Encoding utf8` / `Tee-Object` 指定编码），避免 PowerShell 5.1 `>` 默认 UTF-16 破坏日志编码。
- **C3**：跑后比对两 meta 的 `token_hash`、`seed=20261126`、`length=64`、`steps=2`、`fp_fusion="0"`、`checkpoint_sha256`、`baseline_commit` 一致；`prompt_hash` 无独立字段，以同 seed/长度/生成顺序的确定性作为同 input 依据并在执行记录中说明。
- **C4**：命令3/4 也须捕获 exit；命令3 的 `n` 应为 2（仅本次两份 meta）。

## 6. 授权边界（永久有效）

本签署**仅授权 Gate A**：L64/S2、fused/two_pass 各一次的阶段标记可用性 Smoke。明确**不授权** L128/L512 正式 T3、T4/T5、benchmark/TPOT/质量评测/bootstrap、kernel/state/框架/E2E8/CUDA Graph 任何改动或解禁；系统 FAIL/NO-GO、Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO` 不变。Gate A 通过仅表示可另案申请正式 T3，不代表瓶颈已确认。

## 7. 结论

**SIGN_OFF（执行前签署，附上述 C1–C4 条件）**。理由：4 条命令与工具实现逐项对应全部通过门槛；基线、冻结 hash、CA diff PASS、9 passed 逻辑测试与 PS §43 前置均实核一致；所有需实测项目（阶段可识别性、sidecar、有限性、state_count、rel_logits、trace 产物存在性、峰值显存）已明确列为执行后判定条件，无越界授权、无伪造口径。
