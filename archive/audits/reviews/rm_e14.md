# RM 运行与实验监控 — E14 kernel census（纯 CPU 分析轮）验证

- 监控对象：E14 kernel census（解析既有 8 份 formal trace，零 GPU、零新采样）；EA 结果审计已完成（`reviews/ea_e14_results.md` = E14_VERDICT_STAND + 6 项记录性修正）。
- 监控方式：只读取证（nvidia-smi / 进程枚举 / 文件 mtime·CreationTime·SHA256 / git status·diff --stat / 全树写窗扫描）；**未运行 GPU、未改任何源码/数据/其他报告**（唯一写入为本报告）。
- 取证时刻：2026-11-30 16:42 (UTC+08:00)。RM 结论：**PASS**（6 项核对全部通过；2 项记录性观察，非阻塞）。

## 1. 本轮确无 GPU 运行 — PASS

- GPU 状态（16:42:43 实测）：**9 MiB / 4096 MiB、42°C、6.45 W、util 0%**，进程表仅 ChatGPT.exe（C+G 图形进程），无任何 python/CUDA 计算进程占用 ✓（与期望 ~9 MiB、低温低功耗、util 0 一致）。
- python 进程枚举：仅 PID 52612 / 53852（均 16:23:15 启动，`D:\ccar-lab\acl_root\e14_nonloop.py`）。已核验为**外部工作区**（ccar-lab ACL 论文，脚本自declare "CPU FP32、No training"），与 `D:\experiment-tzh` 无路径/产物关联，GPU 零占用 → **非 SEAL 残留进程**。无任何命令行引用 `D:\experiment-tzh` 的 python 进程 ✓。其名 "e14" 系巧合（另库同名实验编号），经文件头取证排除串扰（非 checkpoint 记载的"wrong base path"复发情形）。
- `results/end_to_end/phase1_profile_rm.log`：mtime **2026-11-30 06:39:55**，36 行，末行即第 12 次矩阵 `END fused L512 run=L512_fused_r3 exit=0`；**12 对 START/END 之后零新增行** ✓。
- 口径确认（如实）：**E14 为纯 CPU 脚本，不入 RM 运行日志** —— 该日志按既有约定仅记录 GPU profile/矩阵运行；census 脚本仅 import stdlib（argparse/bisect/json/pathlib/statistics，CA diff §1 已核验无 torch/cuda），物理上无 GPU 路径，故不产生 START/END 行为正确约定而非遗漏 ✓。

## 2. 新增产物仅两件、零覆盖 — PASS

- `results/end_to_end/e14_kernel_census.json`：**新文件**（CreationTime = LastWriteTime = 16:31:14，65,914 字节，git untracked；CA diff 运行前已实测该文件不存在）→ 纯新增、未覆盖任何既有产物 ✓。
- `logs/48h/e14_census.log`：新文件（created 16:30:11、最终写 16:31:14，2,688 字节，59 行，单份干净 JSON 摘要，无 Traceback/错误）✓。
- 全树写窗扫描（mtime > 07:00，排除 .git/.pytest_cache）：E14 窗口（16:17-16:39）写入仅为 —— 预注册文档 `BOTTLENECK_HYPOTHESES.md`、新增 CPU 脚本 `scripts/analyze_formal_traces.py`、审计链报告（ca_e14_plan/diff、ea_e14_results）、自动 __pycache__、及上述两件新产物。**既有实验产物（trace/meta/sidecar/results/logs/checkpoints）零修改** ✓。
- `git status`：唯一 tracked 修改 = `tests/test_profile_tool.py`（**+54 行纯追加、0 删改**，CA plan §4 预授权的测试扩展，属源码非产物）；其余全为 untracked 新文件 ✓。

## 3. 资源合理性 — PASS（附 1 项观察）

- CPU-only：stdlib 解析 8 份 ~30MB trace（formal r1+r2，与 EA 口径一致），无模型加载、无 GPU 路径。
- 磁盘新增：census JSON 65,914 B + 日志 2,688 B ≈ **66.6 KB**（含文档/脚本合计 ~120 KB 量级，可忽略）✓。
- 耗时：census JSON 写于 16:31:14；运行前 pytest 复跑 pycache 时间戳 16:31:12 → 成功运行跨度 ≈2-3 s，**与申报 ~2.8 s 相符**；无任何残留进程。
- 观察a（非阻塞）：e14_census.log 文件创建于 16:30:11（早于最终运行 ~1 分钟），提示重定向句柄先开（首轮启动或前置步骤），但日志内容为单份干净最终输出、无半截/重复内容，产物一次性写入无覆盖既有文件 —— 无实质影响。

## 4. 冻结产物与 Gate A/E13 产物不变 — PASS

- 对 `logs/48h/frozen_before_formal.txt` 全部 **21 项**逐一重算 SHA256：**21/21 精确匹配**（含 model.safetensors 1.53GB、gateA_*×8、e7_recomputed_stats.json、decode_check×2、microbench×4、T3 两 packet、correctness snapshot、gateA_manifest）✓。
- E13（formal T3）产物：写窗扫描证实 07:00 后零触碰；抽查 mtime 均为今晨矩阵时段（formal_L128_fused_r1.trace.json 06:15:27、formal_L512_fused_r3.txt 06:39:47、formal_t3_summary.json 06:40:05）✓。

## 5. 台账 / checkpoint 指针 — 尚未记入（非阻塞，按预期）

- `checkpoints/seal_48h_checkpoint.json`（mtime 07:03:33）：current_phase 仍为 FORMAL_T3_CLOSED_MECHANISM，**无 E14 条目**；`SEAL_48H_LEDGER.md` 无 "E14" 字样；`EXPERIMENT_LOG.md` mtime 07:00:39（E13 轮末写入，早于 E14 窗口）。
- EA 报告 §F 亦明示 6 项记录性修正"落 EXPERIMENT_LOG/后续台账时执行" → **应由主进程在本轮末补记 E14 状态与 §F 六项**；RM 判非阻塞（五角色顺序中 RM 先于落账属正常时序）。

## 6. 后续 GPU microbench 前置 — 保持未启用待命 — PASS

- 本轮零 GPU 运行、零 GPU 产物、零 RM 日志新行 → 不存在需沿用的 exit=N/A（formal 12 次矩阵均 exit=0 已直捕，`failed_attempts` 保留 "NOT_CAPTURED 不得沿用" 缓解项）。
- checkpoint `abort_conditions` 仍含 peak>3600MiB；10min 预警 / 40min 硬超时 / 3600MiB 上限及 exit 直捕纪律均在档**未被触发、未启用**。
- 任何 GPU microbench 须待 DA 指示并另走五角色闭环（EA §G 边界重申）；RM 前置条款完好待命 ✓。

## 结论

**PASS** —— E14 为纯 CPU 只读分析轮：GPU 全程空闲（9 MiB/4096、42°C、6.45 W、util 0）、无 SEAL 残留进程、RM 运行日志无新增且"CPU 脚本不入 RM 日志"口径属实；新增产物仅 `e14_kernel_census.json`（新文件）与 `e14_census.log`，零既有产物修改；冻结 21/21 hash 不变、Gate A/E13 产物 mtime 不变；资源足迹温和（~66.6 KB 磁盘、秒级 CPU 解析）；台账/checkpoint 待主进程轮末补记（非阻塞）；GPU microbench 前置保持未启用待命。两项记录性观察（log 创建时刻早于最终运行 ~1 分钟；~2.8 s 为推断相符而非工件直读）均不影响裁定。
