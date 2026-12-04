# RM 跑后资源与安全审计 — 正式 T3 归因矩阵（12 runs + smoke_r0b，2026-11-30）

- 角色/性质：SEAL 主循环 Runtime & Experiment Monitor（RM）。本报告为正式 T3 **跑后资源与安全审计**（§5 审计闭环的 RM 事后环节；EA 已判 `DIAGNOSTIC_COMPLETE_WITH_MEANISM`，CA 跑后版本复核 PASS 见 `reviews/ca_formal_post.md`）。
- 只读声明：仅只读取证（nvidia-smi、Win32_Process、文件 hash/mtime/编码、git status/diff 只读）+ CPU 纯逻辑抽查；**唯一写入即本文件**；未运行 GPU、未改源码/数据/其他报告、未触碰任何冻结/Gate A/正式产物。
- 审计基线：`git status` 仅 2 个已跟踪文件改动——`phase1_profile_rm.log`（按设计追加写，§2 实证）与 `checkpoints/seal_48h_checkpoint.json`（§5 流程末台账同步，§7 实证为合规内容）；其余全部为未跟踪运行产物/日志/报告。白名单 3 文件零未提交改动，源码未被触碰。

## 1. 资源释放 — PASS

| 项 | 实测 | 期望 | 判定 |
|---|---|---|---|
| GPU 显存 | `nvidia-smi` 两次读数 **9 MiB / 4096 MiB** | ~9 MiB/4096 | ✅ |
| 温度/功耗/状态 | 42–44 °C、P8、6.0–6.5 W / 60 W | 低温低功耗 | ✅ |
| GPU util | 0%（无计算进程持有显存；进程表仅 ChatGPT.exe PID 5876，C+G 图形类、N/A 显存，**越界项按任务书排除**） | util 0 | ✅ |
| SEAL 残留 python | `Win32_Process` 全表扫描 `experiment-tzh|triadic-gdn|profile_model_decode`：**零命中**（仅本审计自带查询进程） | 无残留 | ✅ |
| 越界进程甄别 | 仅 D:\ccar-lab\acl_root\estar_survival.py ×2（PID 46464/51696）与 ChatGPT.exe，均非 SEAL，按任务书排除 | — | ✅ |

## 2. RM 日志完整性（追加式/无回填/无截断）— PASS

- 文件：`triadic-gdn-inference/results/end_to_end/phase1_profile_rm.log`，3,147 字节、36 行、全 CRLF（36 CRLF / 0 裸 LF / 尾随换行）。
- **追加式铁证（git diff，HEAD=K2 `2e922451`）**：工作副本 = 已提交的 Gate A 原始 8 行（含头部 NOTE 与两行 `exit=NOT_CAPTURED` 恢复记录，字节级保留）**+ 追加 28 行、零删除零修改**。时间戳全程严格单调（2026-11-27T06:42 → 2026-11-30T06:39:55.88）。**无回填、无截断迹象**。
- 行结构核对：Gate A 原始行（L1–8）✅；smoke_r0 三行 `START pid=48008 06:02:29.079` / `END exit=（留空）06:04:02.992` / `ABORT pid=48008 reason=… 06:05:00.793`（L9–11）✅；smoke_r0b `END exit=0 06:06:43.921`（L12）✅；**12 对 START/END（L13–36）全部 pid+exit=0 配对**，pid 逐一唯一：44020/51880/50196/41220/45672/38316/46256/42528/46060/8412/48388/47336，与 checkpoint 台账逐位一致 ✅。

## 3. 运行窗口、显存峰值、日志清洁 — PASS

- 总窗口：run 1 START 06:13:25.0388557 → run 12 END 06:39:55.8763275 = **1590.8s ≈ 26min31s < 40min** ✅；顺序执行无重叠（run 间空隙 0.03–14.33s）。
- 单次 START→END：**91.07s（L512_two_pass_r1）…185.72s（L512_fused_r3），全部 <10min**（最大值仍留 3.2× 裕度）✅。
- 显存峰值：`peak_memory_mb_profile` 12 runs 全部 **820.316/820.320 MiB**（L128/L512）≪3600 ✅；`peak_memory_mb_load` 1029.79–1035.89 MiB 同样 ≪3600（披露：L512_fused_r3 的 load 峰 1035.89 略超任务书 "~820–1030" 上沿约 6 MiB，阈值为 3600，不影响判定）。
- 日志清洁：12 份 `formal_*.err.log` + `formal_smoke_r0.err.log`（319–321 字节）逐份扫描，**仅 Kineto USDT profiler_start/stop 两行，零 Traceback/OOM/CUDA/RuntimeError** ✅；`.out.log` 各 472 字节、stdout 已 flush（对照 smoke_r0 的 0 字节 stdout）、UTF-8 无 BOM（M3 已在矩阵落实；smoke_r0b 的 UTF-16LE 已由 EA 登记为非阻塞 M3 项）。
- C4 compare 时机实证：cmp_L128 落盘 06:26:18.98（run 6 END 06:26:18.67 之后）✅；cmp_L512 落盘 06:34:24.27（run 10 END 06:34:23.93 之后、run 11 START 06:34:24.71 之前）✅。

## 4. 产物完整性 — PASS

- **12×4 份 `formal_L*_r*`（trace/txt/meta/sidecar）全部存在**，另 smoke_r0b×4 与 `formal_t3_summary.json` 齐备；`formal_smoke_r0_*` 零产物（与 ABORT 记录一致）。
- trace 体量：29,889,940–30,272,596 字节（**28.51–28.87 MiB，≈29.9–30.3 MB 十进制**），同 config 内极差 ≤0.13%；抽样头/尾为合法闭合 chrome JSON（无截断），EA 亦已 12 份逐事件重算解析。**口径披露**：任务书 "trace 7.4–7.5MB" 为 **S=2 smoke 尺度**（`formal_smoke_r0b.trace.json` = 7,463,457 字节 = 7.46MB）；正式 runs 为 S=8，体量恰为 smoke 的 4×，与 steps 缩放及 Gate A（7.12–7.19MiB）/T2 profile（13.97–14.12MiB）一致——**完整且自洽，无 trace 双丢**。
- correctness：`formal_cmp_L128/`（5,391B，rel_logits 0.0079365）与 `formal_cmp_L512/`（5,388B，rel_logits 0.0128205）两份 snapshot 存在，`correctness_pass=true`、state_count=24、均 <5% 阈值；cmp 日志 UTF-8。
- **Gate A 原始 `phase1_correctness_state_snapshot.json` 未被覆盖**：SHA256 `62F33D5E…5223DA82` 与冻结清单及 EA 跑前 §6 基准逐位一致，mtime 2026-11-27 06:44:48 早于本次窗口。
- meta 附属一致（抽查 L512_fused_r3）：`baseline_commit=2e922451`（=HEAD）、`checkpoint_sha256` 与冻结 model.safetensors 全等、steps=8、seed=20261126、fp_fusion="0"、mode_order 按 §2（L512 two_pass→fused）、`purpose=formal_t3_diagnostic`、`independent=false`。

## 5. 冻结基线独立复核 — PASS（21/21，0 mismatch）

- `logs/48h/frozen_before_formal.txt` 共 **21 条**；RM **独立实算 SHA256 全 21 条逐一比对：全部一致，0 mismatch**。
- 任务书指定两件重点独立复核：**checkpoint `model.safetensors` = `295ECD66…B9BDF9D5` ✅**（1,532,214,360 字节，mtime 2026-11-26）；**E7 `e7_recomputed_stats.json` = `5CB32741…F6B0C0EF` ✅**。其余 19 条（decode_check×2、microbench×4、T3_APPROVAL_PACKET、FORMAL_T3_RUN_PLAN、Gate A×11）亦全部 MATCH。
- 附带独立补核：`NEXT_PHASE_EXECUTION_TREE.md` 当前 SHA256 `A54EC0D52A06…0DECCDEE` 与 EA 跑前记录一致，且 git 显示自 K2 提交未改动——D2 覆盖缺口由此闭合。

## 6. 异常披露 — PASS（如实、无伪 exit、无原始行丢失）

- **smoke_r0（PID 48008）如实**：END 行 `exit=` 留空原样保留，未回填伪 exit、未以 mtime 推断（未重演 Gate A 旧坏实践）；ABORT 行含 pid 与 reason 全文；零产物按失败处置；checkpoint 台账 `failed_attempts` 同步登记（含 PID 与 mitigation）。
- **smoke_r0b 无 START 行**：经查 EA Smoke 复审 §3.1，该行**从未写入**（前台 `$LASTEXITCODE` 重试仅记 END，103s 由秒表口径旁证），**非追加写丢失**；矩阵按 M2 恢复 12/12 完整配对。
- **追加写是否丢行**：git diff 铁证（+28/−0，单调时间戳，Gate A 前缀字节级不变）——**无任何原始行丢失**。
- 台账同步合规：`seal_48h_checkpoint.json` diff 仅含 R7→R8 状态推进、16 个 run_ids、12 pids/exit=0、两条 cmp rel_logits、smoke_r0 failed_attempts——与 RM 日志及产物逐位互证，无夹带改动。

## 7. 披露项（均非阻塞，不改变任何门槛结论）

1. **D1（M1 时机）**：冻结文件 CreationTime 06:02:28.373（核心 8 条先于一切 runs ✅），但扩至 21 条的 M1 追加发生在 **06:20:08.104（run 3 后、run 4 前）**，晚于 EA "run 1 前补齐" 的硬性前置。完整性仍闭环：后补 13 条与 EA 跑前 §6 基准 hash（跑 1 前记录）逐位一致，且与现行文件一致（本审计 21/21 实算）。
2. **D2（M1 构成）**：文件含 `FORMAL_T3_RUN_PLAN.md` 而非 EA M1 点名的 `NEXT_PHASE_EXECUTION_TREE.md`（后者不在 21 条内）；经本审计独立 hash + git 只读核验其未变，覆盖缺口已闭合。
3. **D3（trace 体量口径）**：任务书 "7.4–7.5MB" 为 smoke 尺度，正式 S=8 为 ~30MB（4×），见 §4。
4. **D4（单次时长口径）**：EA 阈值表 "单次 89–134s" 与 RM 日志实测 **91.1–185.7s** 不符——185.7s 恰为 EA 独立标记为 ~1.7× 背景失真的 `L512_fused_r3`；两者均 ≪10min，合规结论不变，仅口径记录差异提请 DA 知悉。
5. **D5（环境事件）**：越界 D:\ccar-lab 进程于 06:27:53（窗口中段、L512_two_pass 批次内）启动；EA 已在归因审查中登记背景负载 confound（L128_two_pass_r3 的 CUPTI 污染发生更早，说明另有背景负载；L512_fused_r3 均匀偏慢 ~1.7×）并作相应降权/标注处理。该时段 L512_two_pass 各 stage 极差反而最紧（2.8–6.0%），无计时污染迹象；当前 GPU 完全空闲。

## 8. 结论

**PASS** —— 六项核对全部通过：资源已完全释放（GPU 回落 9 MiB/4096、低温低功耗、util 0、无 SEAL 残留进程）；RM 日志纯追加且 Gate A 原始记录字节级保留；12 runs 窗口 26min31s/单次 ≤185.7s、显存峰值 820.32 MiB，全部阈内、无 OOM/Traceback；12×4 产物齐备完整、两份 cmp correctness snapshot 在位且 Gate A 原始快照未被覆盖；冻结基线 21/21 独立复算 0 mismatch（checkpoint 与 E7 重点复核一致）；smoke_r0 ABORT 如实无伪 exit、追加写零丢行。披露项 D1–D5 均为口径/时机/环境记录差异，不构成完整性或安全缺陷。

**正式 T3 的 RM 职责已履行完毕**：① 12 runs inline 监视完成——RM 日志即为在线监视记录（12/12 对 START/END 直捕 pid+exit=0、窗口/显存/日志全程阈内、唯一 abort 事件 smoke_r0 按 §48.4 中止并保存现场、C4 compare 时机均落位），事后无需补记；② 本跑后资源与安全审计随本文件完成。RM 不对归因机制本身表态（EA/DA 职权）；本报告不改变任何 speedup/TPOT/门槛边界。
