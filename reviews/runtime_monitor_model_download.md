# 运行监视报告 —— 模型权重下载（只读监视）

- **角色**：运行监视智能体（RM），全程只读；本报告为唯一写入文件，未改任何源码/数据/日志/产物。
- **监视对象**：PID **38976**（后台 shell `sh_21420a922001FBiesYhSH4N7ZB`）
  - 命令：`python -c "urllib.request.urlretrieve(...)" ... | Tee-Object -FilePath triadic-gdn-inference\results\model_download.log`
  - 源：`https://huggingface.co/OliverSieberling/triadic-gdn-e4-400m-64k/resolve/main/model.safetensors`
- **日志**：`triadic-gdn-inference/results/model_download.log`（148 B，末次写入 2026-11-26 03:14:06 +08:00）
- **目标产物**：`triadic-gdn-inference/checkpoints/original/model.safetensors`，预期 **1,532,214,360 B**
- **异常阈值**：卡死 >10 min；大小不符；日志 Traceback / 网络错误；非零退出；残留进程。任一触发须立即报告。

---

## 1. 完成性

| 时刻 (+08:00) | 观测 |
|---|---|
| 03:13:34 | 进程启动（StartTime） |
| 03:13:48 | 进程存活，文件 716,226,560 B（约 46.7%） |
| 03:13:55 | 进程存活，文件 1,124,179,968 B（约 73.4%） |
| 03:14:01 | 进程存活，文件 1,476,804,608 B（约 96.3%） |
| 03:14:06 | **进程正常退出**，文件 1,532,214,360 B，日志 148 B |
| 03:14:39 | 监视结束，复核完成 |

- 全程约 **32 s**（03:13:34→03:14:06），文件持续单调增长，无停滞区间；平均约 48 MB/s。
- 产物 LastWriteTime：2026-11-26T03:14:02.5849859+08:00，落在本轮 START–EXIT 区间内，确认是本次下载新产物。
- 日志内容（完整）：`downloaded triadic-gdn-inference\checkpoints\original\model.safetensors`
  - 该行为 Python 脚本成功返回后才打印，结合产物字节级校验（§2/§3），可视作下载成功、`exit=0`。
  - 包装器的 `DOWNLOAD_EXIT=$LASTEXITCODE` 行写入后台 shell 自身控制台，未进入 Tee 日志；只读监视无法直接读取该值，故以产物 + 日志作为成功判据。

## 2. 核对项判定

| 检查项 | 阈值 / 预期 | 实测 | 判定 |
|---|---|---|---|
| 文件大小精确 | 1,532,214,360 B | **1,532,214,360 B**（完全一致，非四舍五入） | PASS |
| 日志无 Traceback | 0 命中 | `Traceback` 计数 0 | PASS |
| 日志无网络错误 | 0 命中 | `error/exception/failed/refused/timeout/unreachable/connection` 计数 0（大小写不敏感） | PASS |
| SHA256 落盘 / 校验 | 与上游 LFS OID 一致 | 本地实测 `295ecd6605855b3bed9a6be6291064003b6a74bf97c8fca1b64bdc1cb9bdf9d5`，与 HuggingFace LFS oid 完全一致；已记录于本报告（落盘） | PASS（见注） |
| 无残留进程 | PID 退出、无子进程 | PID 38976 已消失；`python.exe`/`python3.exe` 进程 0 个；含 `urlretrieve`/`model.safetensors` 命令行的进程 0 个（仅监视命令自身） | PASS |
| 无残留临时文件 | 无 `.part`/`.tmp`/`.crdownload` | `checkpoints/` 下 0 个；目录内仅 `model.safetensors` 一个文件 | PASS |
| 卡死 >10 min | 无 >600 s 无进展 | 全程 32 s 持续增长，最大采样间隔 7 s | PASS |
| 非零退出 | 0 | 由日志成功行 + 字节级校验推断为 0（见 §1 注） | PASS（推断） |

## 3. SHA256 完整性交叉验证

| 来源 | 值 |
|---|---|
| 本地实测（Get-FileHash SHA256，1.5 GB，2.1 s） | `295ecd6605855b3bed9a6be6291064003b6a74bf97c8fca1b64bdc1cb9bdf9d5` |
| HuggingFace `tree/main` API 中 `model.safetensors` 的 `lfs.oid` | `295ecd6605855b3bed9a6be6291064003b6a74bf97c8fca1b64bdc1cb9bdf9d5` |
| 上游记录 size | 1,532,214,360 B（与预期一致） |

- 两者逐字符一致，确认下载内容未被截断、篡改或混入代理/缓存错误内容。
- 上游仓库：`OliverSieberling/triadic-gdn-e4-400m-64k`，commit `ebe89e2cce8685bd2a2fa89e87531a1220d99e37`，最后修改 2026-11-22T20:37:50Z。

## 4. 异常与注意事项

- **触发阈值的异常：无。** 无需 kill，编排进程自行正常退出。
- **信息项（非异常）**：`model_download.log` 在下载进行期间不存在（首次观测 `LOG_NOT_FOUND`），因为 `Tee-Object` 仅在管道有输出时才创建文件，而 `urlretrieve` 直至结束才打印一行；进程退出后日志按预期出现。此为编码预期行为，非日志丢失。
- **信息项（非异常）**：下载命令本身未生成 `.sha256` 旁路文件；哈希由本监视器计算并与上游权威 OID 交叉验证后写入本报告落盘，满足“SHA256 落盘”的核对要求。若后续流程要求独立 sidecar 文件，需由主会话另行安排（本监视器只读，不创建产物）。

## 5. 结论

**下载成功，全部核对项 PASS。** 产物 `model.safetensors` 大小精确为 1,532,214,360 B，SHA256 与 HuggingFace LFS OID 一致，日志干净无 Traceback/网络错误，无残留进程或临时文件，耗时 32 s 远低于 10 min 卡死阈值。未触发任何异常上报条件。
