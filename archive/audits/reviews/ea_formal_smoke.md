# EA Smoke 复审硬门 — `--formal` 新代码路径（attempt1 ABORT / attempt2 PASS）

- 角色/性质：SEAL 主循环 Experiment Results Auditor（EA）。本报告为 **§48.3.1 次序门的 Smoke 复审硬门**（C6：循环内 EA 动作，非用户审批）：Smoke 未过不得开展矩阵；同时裁定 attempt1 异常退出是否须先修代码。
- 只读声明：本轮仅只读核对（read/grep/glob/git 只读）+ CPU 纯逻辑验证（`formal_smoke_r0b.trace.json` 的 `json.load` 解析、冻结/Gate A 文件 SHA256 实算）；**唯一写入即本文件**；未运行 GPU、未改源码/数据/其他报告。
- 基线实核：HEAD=`2e922451c9b2ed81e4a0775c25509d010e2cdd12`（K2 提交：计划 + PS §48 复签 + 白名单 3 文件 + R6 报告 + checkpoint 台账）；`git status` 仅 `phase1_profile_rm.log` modified（按设计追加写）+ 8 个未跟踪运行产物/日志；**白名单 3 文件零未提交改动 → attempt2 实跑代码与 CA diff PASS 所覆盖代码全等**；`formal_smoke_r0b` meta/sidecar 的 `baseline_commit` 与 HEAD 逐位一致。

## 1. Attempt1（smoke_r0，PID 48008）处置 — §48.4 合规：PASS

| §48.4 要求 | EA 实核 |
|---|---|
| exit 未直捕 → 按阈值中止并保存现场 | RM 日志三行如实：`START fused L128 run=smoke_r0 pid=48008 06:02:29.079` → `END fused L128 run=smoke_r0 exit= 06:04:02.992`（**exit 字段留空的原始行原样保留**）→ `ABORT fused L128 run=smoke_r0 pid=48008 reason=exit_not_captured_no_artifacts_no_stdout_flush 06:05:00.793`。 |
| 禁止以产物 mtime 回填伪 exit | 无任何回填/推断；未重演 Gate A 旧坏实践（"exit inferred (not directly read)" 的 mtime 恢复式记录）；exit 留空即如实披露未捕获。 |
| 零产物按失败处置 | `results/end_to_end/` 实查（30 项清单）**无任何 `formal_smoke_r0_*` 产物**；`logs/48h/formal_smoke_r0.out.log` 0 字节（stdout 未 flush）；`formal_smoke_r0.err.log` 仅 Kineto USDT 两行（profiler_start/stop 06:03:57/59）、**无 Traceback/OOM**。 |
| 不得就地重跑同 run_id | 复跑改用新 run_id `smoke_r0b`，未沿用 `smoke_r0`。 |
| 历史 Gate A 记录不回改、不升格 | RM 日志顶部 Gate A 原始 `NOT_CAPTURED` 行字节级保留在前缀、未被截断（追加写在尾部）；未把任何历史行升格为「直接观测 exit=0」。 |

时间线旁证：START→END 差 93.9s（任务书秒表口径 93.6s，属 END 行写入时点差、非实质）；Kineto 显示 profiler 已跑完而产物全无——进程在产物写出窗口（r0b 同段约 20s）前即被终止/失去读出。**失败发生在捕获/编排层，非脚本数学/逻辑层**（详见 §4）。

## 2. Attempt2（smoke_r0b，PID 45380）— C5 Smoke 门槛逐项：9/9 全过

| C5 门槛 | EA 实核值 | 判定 |
|---|---|---|
| exit=0 直捕 | RM `END fused L128 run=smoke_r0b exit=0 06:06:43.920`（前台 `$LASTEXITCODE` 直捕）；ABORT 行→END 行差 103.1s 与 103s 口径吻合 | PASS |
| stage 全识别 | meta `stage_status=available`、`missing_stages=[]`；stage_table 7 项 = 6×`status=ok count=96`（qkv/short_conv/gate/recurrent/output_norm/residual）+ `host_dispatch_launch_gap status=derived`（cpu_wall−cuda_event=315.52us，`host_gap_clamped=false` 未插补） | PASS |
| finite=true | meta `finite=true`（L329：取自计时外独立 correctness run 的 all_finite；sidecar `logits_finite=true`/`all_finite=true`、24 层逐层有限） | PASS |
| state_count=24 | meta `state_count=24`、`snapshot_tensors=24`；sidecar 24 states | PASS |
| trace 实存且可解析 | `formal_smoke_r0b.trace.json` 实存 **7,463,457 字节**；EA 亲测 `json.load` 成功，`traceEvents` 23,029 条，chrome 头部字段完整；meta `trace.active=chrome`、`error=null`、`events_path=null`（未走降级，无 schema 复用披露义务） | PASS |
| peak<3600 MiB | load 1029.79 / profile 820.32 MiB，分列不混算（`peak_memory_note` 在位：load 峰值读于 reset 前、profile 峰值读于 reset 后） | PASS |
| 无 OOM/Traceback | `formal_smoke_r0b.log` 32 行全文检索：无 Traceback/OOM/RuntimeError；仅 Kineto USDT 触发的 PowerShell `NativeCommandError`（EA 签署 §4.3 已登记为信息项，非失败） | PASS |
| smoke:true 必被 summarize_formal 排除 | meta/sidecar `"smoke": true`（`profile_model_decode.py` L274/L317 落 `smoke_run`）；`analyze_profile.py` L146-147 `if d.get("smoke"): continue` 为**字段制排除**（不依赖 run_id 拼写）；聚合 glob `formal_*_meta.json`（L144）**非递归**，不会吸入 `formal_cmp_*` 子目录 | PASS |
| 附属一致性 | `baseline_commit=2e922451`（=HEAD）、`fp_fusion="0"`（L106-107 强制校验生效）、`purpose=formal_t3_diagnostic`、`independent=false`、`seed=20261126`、`mode_order=[fused,two_pass]`（L128 口径）、`token_hash` 落盘、full-vocab `final_logits` 32,000 项 | PASS |

字段语义澄清（防误读）：r0b 控制台 JSON 的 `"smoke": false` 是 `--smoke`（Gate A 旧旗标，main L377 打印 `args.smoke`）；本 run 用 `--smoke-run`（L346），meta/sidecar 的 `"smoke"` 字段落 `smoke_run=true`——**排除逻辑读 meta 字段，语义闭环正确**。`--smoke --formal` 互斥（L52-53）未被触碰。

## 3. 任务书事实陈述与实核差异（披露，均不改变结论）

1. **RM 日志新增行为 4 行非 3 行**：`START r0` / `END r0（exit 留空）` / `ABORT r0` / `END r0b exit=0`——全部如实、零回填；唯一缺口是 **r0b 无 START 行**（END 无配对：103s 只能由 ABORT→END 差值旁证，不能由 START 直接复算）→ 矩阵必须恢复完整配对（M2）。
2. **r0b 日志编码为 UTF-16LE**（首字节 `FF FE`，PowerShell 5.1 默认重定向），C2 要求 UTF-8——文件带 BOM 可读、内容完整，非阻塞，但矩阵重定向必须改 UTF-8（M3）。
3. **冻结快照覆盖面**：`logs/48h/frozen_before_formal.txt` 8 条经 EA **全值（64 位十六进制）逐一比对 = 现行文件全部一致**，快照有效、开跑后无漂移；其中 `two_pass.json` 与 R6 §4 冻结项 `two_pass_frozen_E3.json` **字节同值**（`AE3D8709…FA0A9973`），即 R6 冻结八项的 7 项已被实质覆盖；**未含 `T3_APPROVAL_PACKET.md`、`NEXT_PHASE_EXECUTION_TREE.md` 两项，亦未含 C7 口径的 Gate A 11 项**（EA 本轮已实核二者及 Gate A 项全部未变，hash 见 §6）→ run 1 前须补齐快照（M1）。

## 4. 判定：attempt1 异常退出**无需修代码**（明确理由）

1. **同码同参干净通过**：attempt2 与 attempt1 是同一份代码（HEAD `2e922451`，白名单 3 文件零未提交改动）、同一参数（`--formal --smoke-run`、fused、L128/S2，normalize_args L58 不钳制）、同一环境；前台直捕下 exit=0、四产物齐、trace 7.46MB 可解析、finite/state/显存全过。
2. **失败签名指向捕获层而非脚本**：ExitCode 读出为空 + stdout 0 字节 + 零产物 + stderr 无 Traceback。脚本自身故障模式均为「响亮失败」：fp_fusion 未设即 RuntimeError（L106-107，会落 stderr 且退出非零）、trace 导出失败会写入 meta `trace.error`（L245-254）——attempt1 中均未出现；且 Kineto 表明 profiler 阶段已完整跑完，失败点在产物写出窗口之前/之初，与包装器提前终止或读出失败一致。无论包装器确切故障机制为何，证据均不指向脚本缺陷。
3. **修复在编排层闭环且等效满足 §48.4**：改前台 `python -u` + `$LASTEXITCODE` 直捕。§48.4 的实体要求是「直捕 exit + 显式 pid=/exit= + 未直捕即中止 + 禁回填」——`$LASTEXITCODE` 属等效（且更少中间层）的直捕机制，替代 C3 字面的 `Start-Process -PassThru` 表述（该机制在本环境已实测失效）；其余 C3 义务不变：超时击杀路径 END 写实际非零 exit、禁 NOT_CAPTURED/留空。
4. **无缺陷证据不得改码、不触发回 CA 分支**：无可复现脚本缺陷即改码，将无必要地触发 §48.2.1 白名单/CA 重审循环。C5 的「未过 → 修复后从 CA 重新开始」分支针对代码/产物层未过；本次为捕获机制事故（§48.4 自身处置路径 = 中止保存现场，已正确执行）、代码零改动、CA diff PASS 覆盖的代码与实跑代码全等，故 Smoke 阶段内换新 run_id 重试合规，无需重走 CA。

## 5. K1：矩阵 `--compare` 重定向 — 必须且已就绪

- `analyze_profile.py` L223-224 硬编码写 `args.root/phase1_correctness_state_snapshot.json`；默认 root（`results/end_to_end`）下该文件为 **Gate A 原始 correctness 产物**（EA 实读：`gate_a_correctness_v1`、fused_r1/two_pass_r1、`rel_logits=0.0`、`correctness_pass=true`、`state_count=24`；SHA256 `62F33D5E…5223DA82`）——默认 root 跑 compare 将**直接覆盖它**，同时触发「冻结 hash 变化」中止条件的自相矛盾执行。**以默认 root 调用 `--compare` 一律禁止。**
- EA 实查 `results/end_to_end/formal_cmp_L128` 与 `formal_cmp_L512` **已建且为空**（零文件、无覆盖对象）；两次 compare 必须分别 `--root results/end_to_end/formal_cmp_L128` 与 `--root results/end_to_end/formal_cmp_L512`，按 C4 时机：L128 于 run 6 后、L512 于 run 10 后（two_pass_r1=run 7、fused_r1=run 10 齐后），配对 fused_r1↔two_pass_r1、分母 two_pass 末位置 full-vocab logits、5% 阈值、state_count==24（`compare_sidecars` 逻辑 CA 签署零改动）。
- `summarize_formal` 聚合 glob（L144）非递归，`formal_cmp_*` 子目录不会被吸入聚合（EA 复核 glob 语义，与 EA 签署 §4.4 一致）；smoke sidecar 亦不进入 compare（C4 配对不含 smoke）。

## 6. 永久边界不变 — C7/§48.5 实核（2026-11-30，矩阵开跑前 EA 基准）

- **R6 §4 冻结八项全部未变**（EA SHA256 实算，首/尾 8 位）：`T3_APPROVAL_PACKET.md 0CFD4850…531B2D2A`、`NEXT_PHASE_EXECUTION_TREE.md A54EC0D5…0DECCDEE`、`model.safetensors 295ECD66…B9BDF9D5`、`e7_recomputed_stats.json 5CB32741…F6B0C0EF`、`two_pass_frozen_E3.json AE3D8709…FA0A9973`、`fused_bv16_w8_profile.json D03DF51E…37D09F88`、`decode_check_L128_S16.json C5C60D13…41BDCB52`、`decode_check_L512_S16.json 2BE1CC7C…09760A3D`（快照内另两项 `fused.json 8D2052C0…BD2C4F03`、`two_pass_rerun.json E732E291…7D7B002A` 亦一致；meta `checkpoint_sha256` 与 model.safetensors 全等）。
- **Gate A 11 项现行 hash**（M1 补齐与跑后复比的 EA 基准）：`gateA_fused_r1.trace.json 38746930…68CECFE9`、`gateA_fused_r1.txt AEAD190B…6B8244D3`、`gateA_fused_r1_meta.json 970FEF23…A08DF930`、`gateA_fused_r1_sidecar.json 9DA1FFB8…BC152474`、`gateA_two_pass_r1.trace.json C656287E…E6FE3A96`、`gateA_two_pass_r1.txt 9E025CBF…1A859267`、`gateA_two_pass_r1_meta.json 3AE668AF…C1A4DF5C`、`gateA_two_pass_r1_sidecar.json D0310706…9F7A4515`、`gateA_summary.json 2A2160D7…D5D8A2AF`、`gateA_manifest.json F88A9B00…3F1B5288`、`phase1_correctness_state_snapshot.json 62F33D5E…5223DA82`；`phase1_profile_rm.log` 按 C7 以「Gate A 原始记录字节前缀完整保留 + 尾部追加」替代全文件 hash（EA 实查前缀完整）。
- §48.5 逐项在位：1.809× 与 1.03×（1.032653/1.026383）并列；系统 FAIL/NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结（decode_check 两文件未动）；质量非劣未证、LAMBADA/RULER 未评测、已读全文=0；`checkpoints/seal_48h_checkpoint.json` 在 K2 提交内无未提交改动。Smoke 产物自身零 speedup/TPOT/门槛宣称（meta `overhead_note`="profile is NOT TPOT"、`purpose=formal_t3_diagnostic`、`independent=false`）。

## 7. 矩阵放行（12 次，run_id 唯一不覆盖）+ 硬性前置

放行顺序（计划 §2 / T3_APPROVAL_PACKET §2 逐项一致）：`L128_fused_r1..r3` → `L128_two_pass_r1..r3` → `L512_two_pass_r1..r3` → `L512_fused_r1..r3`，S=8；全部命令前台 `python -u` + `$LASTEXITCODE` 直捕（§4.3 等效机制）、`$env:TRITON_DEFAULT_FP_FUSION='0'`（C1）、RM 日志追加写（C2）。**硬性前置 M1–M3（缺一不得启动 run 1）**：
- **M1**：把 C7 缺项（`T3_APPROVAL_PACKET.md`、`NEXT_PHASE_EXECUTION_TREE.md` + Gate A 11 项，hash 见 §6）追加进 `logs/48h/frozen_before_formal.txt`，使跑后复比覆盖 C7 全口径；
- **M2**：12 跑全部 START/END 配对直捕（不重现 r0b 缺 START）；超时击杀路径 END 行写实际非零 exit；
- **M3**：stdout 重定向一律 UTF-8（不重现 r0b 的 UTF-16LE）。
非阻塞登记：RM 阈值照旧（单次>10 min、窗口=run 1 START→run 12 END>40 min、>3600 MiB、非零退出、OOM、Traceback、非有限、state≠24、rel_logits>5%、trace 双丢、冻结 hash 变化 → 中止保存现场）；attempt1 ABORT 与 attempt2 通过须在 §5 流程末的台账/checkpoint 同步中如实登记（含 failed_attempts 与 PID/时长）；T4/T5/T6、benchmark/TPOT/质量、bootstrap/CI、kernel/state 数学、框架/E2E8/CUDA Graph 均仍在本授权之外；修复性重跑一律重回 CA→EA 链。

## 8. 结论

**SMOKE_PASS_ALLOW_MATRIX** — §48.3.1 次序门通过：attempt1 按 §48.4 正确中止且零回填、留痕完整；attempt2 全过 C5 九项（EA 逐项亲核，trace 亲测可解析）；异常退出归因于捕获层，无需修代码、无需重走 CA；K1 重定向就绪（默认 root compare 禁令有效）；冻结基线与永久边界经 hash 实核未变。12 次矩阵按 §7 顺序与 M1–M3 前置开跑，RM 全程监视。本裁定不构成任何 speedup/瓶颈/TPOT/门槛结论；跑后实测门槛与 C7/C8 一致性仍由 EA/RM/DA 复核判定。
