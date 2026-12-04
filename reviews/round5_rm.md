# Round 5 — Runtime & Experiment Monitor（RM）审计报告（2/4，CA → RM → EA → DA 串行，只读）

- 角色/顺序：SEAL 主循环 RM；在 CA PASS（`reviews/round5_ca.md`，误引修正后复审 PASS）之后、EA/DA 之前完成；本报告为唯一允许写入。
- 只读声明：仅用只读命令（`nvidia-smi`、`Get-CimInstance Win32_Process`、`Get-FileHash/Get-Item`、`git status/diff/rev-parse/log`、递归文件枚举、`Get-Content`/`Select-String`）；**未改源码/数据/其他报告，未运行任何 GPU 实验或 benchmark，未终止任何进程**。
- 审计时刻：2026-11-27（UTC+08:00，约 15:08），工作目录 `D:\experiment-tzh`，HEAD=`04fec2c0c6a5ccf296ad27c3a7ecabe470cfd981`（local/remote 一致，与 R5 CA 一致；`c8c645e`→`04fec2c` 之间为 Gate A 白名单 4 文件提交及两次 phase report 提交，合法）。
- 本轮范围：主进程经 chrome-devtools 检索 PyTorch 2.15 profiler 文档，**仅改 `PROFILING_GUIDANCE_NOTES.md`**（文档级；mtime 15:07:30），无 GPU、无源码改动。工作树唯一未跟踪为该笔记 + `round5_ca.md`，`git diff`/`git diff --cached` 均空。

## 1. 未授权运行扫描 — PASS

- 全仓递归 `formal_*` 命中仅规划文档 `FORMAL_T3_APPROVAL_REQUEST.md` 与 archive 历史日志；`results/end_to_end/formal_*` **不存在**，无正式结果产物。
- `results/`、`logs/`、`triadic-gdn-inference/checkpoints/` 递归核查：**无任何文件 mtime > 2026-11-27 06:46:00**（Gate A 末产物 06:45:44 之后零新增）。**无新 trace / benchmark / TPOT / 质量产物**，新 TPOT/质量日志（`quality_smoke_r5.log` 等）均为 06:46 之前的既有历史产物，mtime 未变。

## 2. GPU 与进程 — PASS

- `nvidia-smi`：GPU0 RTX 3050 Ti Laptop，**9 MiB / 4096 MiB，44 °C，6.56 W，util 0%，P8 空闲态**（与 R4 回落态一致，低温低功耗）。唯一 GPU 上下文进程为 `ChatGPT.exe`（PID 5876，桌面应用，非 SEAL、非 `D:\ccar-lab`，属越界进程不纳入 SEAL 残留）。
- `Get-CimInstance Win32_Process` 关键词（python/pytest/torchrun/benchmark/profile_model_decode/analyze_profile/seal/triadic/ccar-lab）命中仅本审计自身 PowerShell 查询进程；Gate A PID 23416/32752/42956 及越界 `D:\ccar-lab` PID 41492/43032 均不存在。**无 SEAL 残留实验进程，无越界工作区进程**。

## 3. Gate A 产物与 logs/48h 保持 — PASS（与 R2–R4 逐项一致）

- 9 个 `gateA_*`（2 trace / 2 txt / 2 meta / 2 sidecar / 1 summary）+ `gateA_manifest.json` + `phase1_correctness_state_snapshot.json` + `phase1_profile_rm.log` 共 12 项全部存在。
- 大小/mtime 与 `round4_rm.md` §2 一致：fused trace 7,461,560 B@06:42:46、two_pass trace 7,542,196 B@06:44:29、meta 7,654/7,735 B、sidecar 492,814/492,820 B、summary 2,187 B@06:44:47、snapshot 5,361 B@06:44:48、manifest 1,392 B / RM log 872 B@06:45:44。
- `logs/48h/` 8 文件大小/mtime 与 R4 §1 完全一致（0/5363/321/418/0/2189/321/424 B，06:42:34–06:44:48），**无长跑日志增长**。

## 4. 冻结产物与原始 E7 — PASS（hash/mtime 与 R2–R4 一致）

| 文件 | SHA256（首/尾） | mtime |
|---|---|---|
| `T3_APPROVAL_PACKET.md` | 0CFD4850…B2D2A（全值匹配） | 06:07:06 |
| `NEXT_PHASE_EXECUTION_TREE.md` | A54EC0D5…E9C0DEE（全值匹配） | 06:24:18 |
| `checkpoints/original/model.safetensors` | 295ECD66…BDC1CB9BDF9D5（全值匹配） | 11-26 03:14:02 |
| `results/end_to_end/e7_recomputed_stats.json`（原始 E7） | 5CB32741…0C0EF（全值匹配） | 11-27 02:34:24 |
| `results/microbench/two_pass_frozen_E3.json` | AE3D8709…A9973（全值匹配 R1） | 11-26 02:49:09 |
| `results/microbench/fused_bv16_w8_profile.json` | D03DF51E…F88（全值匹配 R1） | 11-26 03:11:54 |
| `decode_check_L128_S16` / `decode_check_L512_S16` | C5C60D13…BDCB52 / 2BE1CC7C…760A3D | 11-26 03:43:59 / 03:45:30 |

## 5. 台账 / checkpoint 指针 — PASS

- `checkpoints/seal_48h_checkpoint.json`：`current_round=4`、`current_phase=BLOCKED_PENDING_PS_YES`、`next_task=WAIT_FOR_PS_YES_THEN_ROUND5_T3`；`task_status.formal_t3=BLOCKED_PENDING_PS_YES`、`t4_baseline_tpot=BLOCKED_PENDING_PS_YES_DESIGN_READY`、`t5b_implementation/t6_post_opt_tpot=NOT_AUTHORIZED` 均未变。
- `run_ids_used=["fused_r1","two_pass_r1"]`；`completed_runs` 两跑 PID 23416/32752、`exit=NOT_CAPTURED`、elapsed 105.7/107.0 s、finite=true、state_count=24；`failed_attempts` 一条（orchestrator 路径写错），与 R2–R4 逐项一致。
- `SEAL_48H_LEDGER.md` L27（R4 行 PASS 链）、L36（正式 T3 `BLOCKED_PENDING_PS_YES`，需新 CA/EA/PS/RM）未变；笔记未写入任何台账，未把「检索/设计提示」标记为进度或 DONE，无「规划当进度」。`prerequisites.full_rm_required_for_formal=true`、`exit_must_be_directly_captured=true`、`ps_formal_t3=NOT_YES` 保持。

## 6. 正式 T3 的 RM 前置 — PASS（条款齐备且保持，本轮未启用）

`FORMAL_T3_APPROVAL_REQUEST.md` §1/§6、`DATA_CONTRACT_FIELDS.md` §5/§7、`plan_supervisor_init.md` §47.3 与 checkpoint `prerequisites`/`abort_conditions` 中条款完整且未被削弱：① 修 orchestrator 路径、**直接捕获子进程 `exit=`**（禁 `NOT_CAPTURED` 沿用）；② **N/A 禁止沿用**、不升格「直接观测 exit=0」；③ 单次 >10 min / 总窗口 >40 min / 显存 >3600 MiB（含非零退出、OOM、非有限、state≠24、rel_logits>5%、trace+fallback 双丢、冻结 hash 变化）→ 报告并中止；④ UTF-8 日志 `START <mode> L<L> run=<k> pid=<pid> <iso8601>` / `END ... exit=<n> ...` 显式 `pid=`/`exit=`，逐跑登记 PID/显存/温度/util/残留/产物哈希前后对比。本轮仅文档级检索，未启用正式 T3。

## 7. 记录缺口 `exit=NOT_CAPTURED` 判定 — PASS（未被当作已满足）

`gateA_manifest.json`（L16/23 `exit="NOT_CAPTURED"`、L36 `logging_gap`）、`phase1_profile_rm.log`（L2 NOTE、L4/6 `END ... exit=NOT_CAPTURED`）与 checkpoint `completed_runs` 仍如实标注缺口，**未回填伪造值、未升格为「直接观测 exit=0」、未沿用 N/A**。该缺口仅对 Gate A 短 Smoke 登记为非阻塞可观测性缺陷，明确不得沿用到正式 T3（正式 T3 必须完整 RM + exit 直捕）。

## 结论

**PASS** — 只读文档轮：无未授权运行与 `formal_*` 结果产物、无新 trace/benchmark/TPOT/质量产物、无长跑日志增长；Gate A 12 项产物与 logs/48h 完整未变；GPU 9/4096 MiB、低温低功耗、util 0%，无 SEAL 或越界残留进程；冻结产物与原始 E7 hash/mtime 与 R2–R4 一致；台账/checkpoint 指针仍 `BLOCKED_PENDING_PS_YES`，run_ids/completed_runs/failed_attempts 未变；正式 T3 RM 前置条款齐备且保持未启用；`exit=NOT_CAPTURED` 缺口如实保留、未被当作已满足。不声称直接观测到 Gate A 子进程 `exit=0`。允许按序进入 EA → DA。报告路径：`reviews/round5_rm.md`。
