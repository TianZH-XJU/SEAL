# Runtime Monitor 初始化声明与监视方案

- 角色：运行监视智能体（RM），只读；不改源码/数据，仅新建本报告。
- 依据：`DEV-EXECUTION-PLAN.md` §4–§5、`PROJECT_STATUS.md`（2026-11-26）。
- 环境：仅 Windows 11；RTX 3050 Ti 4GB SM86；Windows 侧 Triton；FLA 未安装。
- 当前状态：无长跑实验；阶段 1（环境核验 + 最小 Triton kernel）NOT_STARTED。

## 1. 关于“每 15 分钟自动唤醒”的诚实声明

**结论：工具层提供了真正的定时调度原语，但本会话/本项目当前并没有启用任何每 15 分钟循环唤醒，因此“已实现每 15 分钟自动唤醒”的说法不成立，不得声称已实现。**

工具事实（已核验）：
- `tools.automation.create` 支持 `trigger = {type:"cron", cron:"*/15 * * * *"}` 或 `{type:"every", every:"15 minutes"}`。
- 其 `action` 可为 `{type:"prompt", prompt, to:{session}}`（向存活会话投递提示 = 真正唤醒带模型的智能体）、`{type:"code"}`（无模型的无人值守 Code Mode）、`{type:"shell"}`（固定命令）。
- `tools.automation.list/pause/resume/delete` 可管理生命周期；状态 active/paused/done，`lastOutcome` 可为 fired/late/skipped/failed/expired。

已核验的当前自动化清单（3 条，全部为一次性 `at` 型、全部 `status:done`、均已 fired）：
- `aut_20ffd750a001c7Dsh6MRIjVaXD` P7 v3 30分钟监控复核
- `aut_21223c51c001vfYUYANDTXb9DG` Effective backend monitor recheck
- `aut_212296078001pL919RiV1QIo1W` Effective backend final commit recheck

这证明“按时间向会话投递提示并使其继续执行”在 harness 层是可行的；但：
1. 现有 3 条均为单次 `at`，**没有任何 `*/15` 或 `every 15 minutes` 的循环任务**；
2. 循环唤醒必须被显式创建且保持 active，不是本会话的默认行为；
3. 依赖 OpenCode 宿主/server 进程持续运行、目标 session 存活；宿主关闭或会话销毁则不会触发；
4. 触发可能 late/skipped，并非严格精确的 15:00 边界；
5. 本 RM 为只读子智能体，不擅自创建/修改自动化；是否创建循环监控应由主会话决定并拥有其所有权。

因此本报告的立场是：**机制支持、当前未实现、本角色未启用、不谎称已实现。**

## 2. 当前可用机制下的监视方案

可用原语：
- 后台 shell：`shell` 工具 `background:true`，命令立即返回，完成时被动通知；输出落在 `C:\Users\zyc\.local\share\opencode\shell\<session>\sh_<id>.out` 一类日志文件（现有自动化提示中即引用了该路径）。
- 日志文件：长任务的唯一权威进度来源；要求脚本以无缓冲方式输出结构化标记。
- 轮询式检查：每次唤醒（人工触发或 automation 触发）主动读取日志与系统状态。
- 被动通知：后台 shell 完成事件、automation 触发、MCP 事件推送（当前无相关 MCP 事件）。被动通知只能提示“去看”，不能替代持续轮询。

推荐包装（Windows PowerShell）：
- `python -u <script>.py 2>&1 | Tee-Object -FilePath <abs_log>; exit $LASTEXITCODE`（`-u` 保证日志实时增长；保留退出码）。
- 脚本标记约定：`[START]`、`[STEP i/N]`、`[DONE] <item>`、`[METRIC ...]`、`[ERROR ...]`、`ALL DONE`；长跑每个工作单元打印一次 `[DONE]`，便于计数比对。

每次轮询的检查项：
- 进程：`Get-Process -Id <pid>`（含子进程），记录 CPU/内存；PID 消失或退出码非 0 → 进程退出事件。
- 进展：日志 mtime/字节数/尾部 N 行；`[DONE]` 计数 vs 预期；标记是否推进。
- 显存：`nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw --format=csv`；显存接近 4GB 或单调增长 → OOM 风险。
- GPU 利用率：结合进展判断卡在 CPU/IO（利用率≈0）还是计算/错误配置（利用率持续≈100% 但无进展）。
- 错误：`grep -i "Traceback\|Error\|Exception\|OOM\|CUDA\|NaN\|Inf\|assert\|FAILED\|non-zero"`。

异常判定规则：
- 死循环/卡死：PID 存活，但日志连续 ≥2 次检查（长跑取 30 分钟）零增长且 GPU 利用率≈0%；或某一步耗时远超预期。
- 无进展：`[DONE]` 计数在两次检查间不增加。
- 显存异常：`memory.used > 90% * 4096MB (≈3.6GB)` 或持续增长；日志出现 CUDA OOM。
- 进程退出：PID 不存在 / 后台通知完成 / 日志出现非零退出码。
- 错误日志：任意 Traceback/Exception/CUDA error/NaN/Inf/FAILED。

## 3. 发现异常时的处置

1. 取证：立即记录 UTC/本地时间、PID 与启动时间、日志绝对路径、最后 50 行、GPU 快照、`Get-Process` 快照；写入 `reviews/runtime_monitor_<run>.md`（本报告为初始化，后续逐跑一份）。
2. 保留：复制/保留原始 `.out` 日志与产物目录，禁止清理或覆盖，直到主会话确认。
3. 通知：经主会话把异常摘要投递给代码智能体（定位/修复）与数据分析（判定结果是否可用/作废）；需要时可用 `automation.create` 的 `prompt` action 定向投递。
4. 停止：先尝试优雅停止；涉及 OOM/过热/持续破坏产物时可先停后报。执行 `Stop-Process -Id <pid>`（连同子进程）需主会话/负责人授权；本 RM 角色默认只提出停止建议，不擅自杀进程。
5. 复跑：修复后按 §5.7 的数值正确性协议（Reference vs Two-pass vs Fused、逐 token output/state）重验，未过 T=1 不对齐不做性能优化。

## 4. 阶段 1 Smoke 的监视配置建议（当前无长跑）

- 对象：最小 Triton kernel（向量加、reduction、二维矩阵读写）+ SM86 编译/数值正确性（DEV-EXECUTION-PLAN §4 阶段 A）。
- 运行方式：后台 shell + `python -u ... | Tee-Object -FilePath logs\smoke_<date>.log; exit $LASTEXITCODE`。
- 预期：3 个 `[PASS]` 标记 + 结尾 `SMOKE OK`，退出码 0；预期时长数分钟。
- 轮询间隔：60–120 秒（Smoke 很短，不用 15 分钟）；无需创建 automation。
- 检查：PID 存活、日志增长、`[PASS]` 计数 vs 3、`nvidia-smi` 显存/利用率、grep 错误关键字、最终 `SMOKE OK` + exit 0。
- 停止判据：任意 Traceback/CUDA error；日志 5 分钟零增长；显存 >3.6GB；进程退出非 0。
- 记录：结果写入 `results/` 下 smoke 日志；阶段门槛见 §4A（两侧编译成功、数值正确、无随机 CUDA error），Windows 侧确认 SM86。

## 5. 后续每次长跑所需最小输入（请主会话/代码智能体提供）

1. PID 与启动时间（或精确命令 + 进程名）；如尚未启动，给出启动命令由后台 shell 拉起并回报 PID。
2. 日志绝对路径 + 标记约定 + 预期 `[DONE]`/总步数。
3. 产物绝对路径（CSV/JSON/图/checkpoint 等）+ 预期行数/条数。
4. 预期总时长与单步时长（用于判定卡死阈值）。
5. 显存上限与利用率画像（本项目默认 4GB，警戒 ≈3.6GB）。
6. 成功/失败判据（含数值容差、硬停止条件）。
7. 停止授权人与授权后的 kill 命令（含子进程）；未授权时 RM 只报告不杀进程。
8. 基线 commit/SHA 与环境清单，保证可复现。
