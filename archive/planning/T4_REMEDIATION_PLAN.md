# T4 五角色补救方案（T4_REMEDIATION_PLAN，2026-12-01）

> 触发：五角色并行审核全部 FAIL。审计报告：`audit/T4_L128_CA_review.md`、`audit/T4_L128_RM_review.md`、`audit/T4_L128_EA_review.md`、`audit/T4_L128_DA_review.md`、`audit/NEXT_PHASE_Plan_review.md`。
> 本方案为修复计划（CA 先审后行）。所有既有产物只读保留，不覆盖、不删除。

## 1. 五角色 FAIL 根因归并

| # | 根因 | 来源 | 后果 |
|---|---|---|---|
| R1 | **并发双胞胎**：`dst.exists()` 只在进程启动时检查（TOCTOU），重复 launcher 造成 ≥17 组同臂并发（block 21–29 窗口 05:19–05:42），2 个 START 无 END，block20_two_pass 来自完全未记录的进程 | CA#2, RM#4, EA#2/EA#7 | 计时污染（10× 墙钟离散）、证据链断口 |
| R2 | **AB/BA 顺序未实现**：CA diff/EA 签署打 ✓ 但代码无顺序逻辑，L128 30/30 fused-first | DA#3, CA#5 | 违反预注册红线 |
| R3 | **预注册 `--plan` 编排器缺失**：矩阵由未版本化的外部 launcher 驱动 | CA#6 | 不可复现 |
| R4 | **n=30 提前宣告 INCONCLUSIVE**：预注册规则是"CI 跨 1.2× → 扩至 50 对"，未执行扩样 | DA#2 | 判定程序违规 |
| R5 | **3 文件尾括号手工修复 + batch-1 删除重跑**：无事前记录 | DA#4, EA#5, CA#7 | 需披露（CA 已裁定：cosmetic，可接受+披露，无需为修复本身重跑） |
| R6 | **退出码覆盖**：END 行无 pid；incident 未落档 | EA#2/EA#4, CA#3 | 需补披露文档 |

**CA 已裁定（不需重跑）**：3 文件括号修复 = 序列化竞态的外观修复，非数据污染；block0–2 删除重跑 = git 可恢复，披露即可。
**CA/RM/EA 要求重跑的窗口**：block 20–29（并发污染区）。

## 2. 整改动作（A 系列）

### A1. harness 根因修复（已完成，CA B1–B8 阻断项已闭环，待 re-diff）
`scripts/t4_paired_blocks.py`：
- **O_EXCL 独占 claim 文件**（`<output>.json.claim`，内容 = 持有者 pid）：同臂双胞胎不可能同时通过（修 R1/CA#2）。
  - **B5 stale-claim 恢复流程（钉死）**：claim 冲突 → 子进程 exit≠0 并在 stderr 打印持有者 pid + 恢复指引（随 ERTAIL 入日志/summary）；**活着的 pid → 阻断（并发重复被拒）**；**死 pid（stale）→ 一律不自动删除**——操作者 `Get-Process -Id <pid>` 核实不存在 → 手动删 claim → 在 `T4_INCIDENT_LOG.md` 记 I-xx → 才可重跑。防 pid-reuse 竞态由人/审计裁定。
- **`--plan` 编排器内建**：AB/BA = `random.Random(seed_base+block).shuffle`（预注册函数）；严格串行；START/END append-only **带真实 pid**；**exit = `subprocess.run().returncode`（现 Popen `.returncode`），运行时 OS 直捕，禁回填**；瞬态重试仅限"输出未写入"（atomic publish 保证），有输出的失败 → `failed_output_present_*` 行停线送裁（B7）。
- **B2 atomic publish**：子进程写 `*.partial` 后 `os.replace` —— 部分字节永不以最终名出现；`skip_exists` 先过 `_json_ok`（finite+state_count=24 结构校验），损坏文件 → `skip_exists_INVALID_ABORT` 停线。
- **B3 唯一 summary**：plan summary 文件名带 UTC 时间戳 —— A2→A3 扩样同 suffix 二次调用、abort 后重跑，均可各自落 summary 不冲突。
- **B4 suffix 钉死**：`--suffix r2` 自动归一为 `_r2` → 产物 `opt_t4_<cfg>_block<i>_<arm>_r2.json`、日志 `phase1_profile_rm_r2.log`、与验收命名逐字一致。
- **B1 配平 attempt 键控**：`_reconcile` 按 (cfg, block, arm, **attempt**) 匹配 + orphan END 检测；不配平/有悬空 → plan exit=1；RECONCILE 关闭程序写入 `_reconcile` docstring（裁定 → I-xx → 隔离或恢复 → skip_exists 续跑）。
- **B6 seed 勘误**：`T4_EXECUTION_PLAN.md` 已 append-only 勘误（实际 `2026112600+block`，r2 以 `--seed-base 2026112600` 显式钉死）。
- **B8**：见 A10（粒度 = 每 plan 2 采样，start/end）。
- `TRITON_DEFAULT_FP_FUSION=0` 在 plan 模式强制注入 + 子进程 assert（双保险）。

### A2. 污染区重跑（GPU，`--plan --suffix r2 --blocks 30`）
- 范围：L128 全 30 对**整段重跑**（不止 20–29：AB/BA 要求 block 序完整，且 RM 指出 10× 离散全矩阵待查；整段重跑让 r2 数据集内部协议一致、可独立成集）。
- 模式：`--plan` 编排器串行 + AB/BA + 直捕 exit + **独立 append-only 日志 `phase1_profile_rm_r2.log`**（EA#4：与 r1 的 89/87 混账无法验收，计数按日志文件分域）+ **Popen 真实 pid 进 START/END** + **child stderr 尾部随 `ERRTAIL` 行进日志与 plan summary**（claim 冲突/断言/覆盖拒绝原因可区分、可审计，EA#1/#3）+ **plan 结束自动生成 reconciliation 块**（START/END 配平 + 未配对 START 列表，计数不平 → plan exit=1，EA#1）。
- **r2 预注册（RM#1，r2 启动前生效）**：
  1. **r2 = 唯一 confirmatory 分析集**；r1 归档为 exploratory，**最终报告 r1 与 r2 无条件并报，禁止合并池化（pooling）、禁止按结果选集**。
  2. **一次性 QC 规则**：r2 若 QC 不过（护栏失败/配平失败），动作 = 记入 incident log + **另行预注册 r3**（新 suffix、新 commit）；**任何情形下不得因 CI/离散"不好看"重跑**；r3 启动同样先 commit 声明。
  3. 披露：声明时 r1 数值已知（geo 1.14）。
- 验收（预注册，RM#4 补充为**按臂**口径；CA B7 措辞校准）：
  - 30/30 对 finite=true、state_count=24、`fp_fusion=="0"`（分析代码内 assert）、token_hash 配对一致；
  - **exit 口径**：plan summary `rows[].attempts` 记录**每次尝试的真实 OS exit**；正常态 = 每行 `attempts=[0]`（首次即 0，一次通过）。允许的重试仅限"**输出未写入**的瞬态失败"（atomic publish 保证有输出即完成，attempt 2 不会撞覆盖拒绝）；重试后的行 `attempts=[非0, 0]` 须逐行披露。**不满足"全 exit=0"的情形**（`failed_output_present_*` 行 / `skip_exists_INVALID_ABORT`）→ plan exit=1 停线 + 送 CA 裁定，绝不静默通过、绝不自动重跑；
  - `phase1_profile_rm_r2.log` 内 START/END **按 (cfg,block,arm,attempt) 配平**且 reconciliation 块 `counts_equal=true`、`unmatched_start=[]`；
  - **claim 冲突 = 0**（ERRTAIL 无 `claim held by LIVE pid` 行；STALE claim 走 B5 人工恢复流程并记 I-xx）；
  - **离散度（仅披露，永不构成重跑许可）**：per-arm max/min<3×、per-arm median/MAD/robust-CV、臂内外点清单（wall 出臂中位数 0.5–2× 者列出）、speedup∉[0.5,2] 配对清单；超 3× → 如实披露 + 截尾敏感性并报，**不触发重跑**。
- 分析：`analyze_t4.py --suffix r2`（需加 suffix 参数），r2 集跑预注册扩样判定。

### A3. 扩样至 50 对（DA#2，预注册规则强制）
- r2 集若 CI 仍跨 1.2× → 追加 block 30–49（`--plan --blocks 50`），上限 50 即停。
- **"精度条件"定义（RM#2：原文 `T4_EXECUTION_PLAN.md:13` 引用但从未定义——r2 前预注册解决）**：扩样仅在**当 config 的 r2 30 对全部通过 correctness 护栏（finite + state_count=24 + fp_fusion=0）且离散度披露完成**时执行；若 30 对中护栏失败块 ≥3 或 START/END 不配平 → 不扩样，走 A2 的一次性 QC（incident + 预注册 r3）路径。
- **扩样范围**：预注册按 config 独立——**L128 必须扩至 50**（DA 收口项 i）；**L512 同规则独立判定**（其 r1 CI 若跨 1.2× 同样扩至 50；L512 的 n 与 L128 的 n 互不相加，RM#2 已确认"两组独立判定"）。L512 r1 全 two_pass-first 的 AB/BA 偏差见 A9 预声明。
- 若 n=50 后 CI 上界仍 >1.2（几乎必然，RM 功效估算 n≈377 才可能 NOT_SUPPORTED）→ **如实落 `INCONCLUSIVE` 终局**，披露 RM 功效分析（**n≈58 排除 1.0 / n≈117 达 80% 功效 / n≈377 达 NOT_SUPPORTED / GATE_12X_SUPPORTED 在点估 1.14 下任何 n≤50 均不可达——四数全报**），停止加样——上限是预注册红线。

### A4. 证据链补强（EA#2/#4）
- plan 模式 END 行带 pid（改进：START 行记录 `pid=` 由父进程写子进程 pid——subprocess.run 不易取 pid，改 Popen 取 `proc.pid`；**列为 CA diff 必审项**）。
- Incident 披露文档 `T4_INCIDENT_LOG.md`：block0–2 删除重跑（git 恢复路径）、block20 未记录进程、block24 exit 顺序倒置、2 个悬空 START、3 文件括号修复（含"前置镜像不存在，无法独立复核仅删 1 个 `}`"的诚实声明）、**I-07 AB/BA 错误✓签署更正、I-08 n=30 提前终局判定**（共 8 事件 I-01…I-08，DA 复核枚举完整性）。
- **A4b（源文件勘误）**：`reviews/ca_t4_diff.md:19` 与 `reviews/ea_t4_signoff.md:10` 的 AB/BA ✓ 为错误签署——在这两份源文件就地追加勘误行（`ERRATUM 2026-12-01: AB/BA ✓ 属失实签署，见 T4_INCIDENT_LOG.md I-07`，append-only，不改原行），使历史审计记录自带更正指针。

### A5. 分析口径固化（RM#2/#3 警告）
- `analyze_t4.py` 改动清单：
  - 加 `--suffix`；
  - `load_pairs` 对缺失 block 输出 `n_blocks_missing` 字段 + 警告（**报告而非静默丢弃**）；
  - 加硬断言：配对 seed 相同、token_hash 相同、`state_count==24`、`fp_fusion=="0"`（任一失败 → 该块 invalid 并记录，非静默）；
  - **判定永远在全集上算**；截尾子集（0.5<sp<2.0）仅作敏感性披露，不参与判定。
- 报告须并列：全集 geo mean、截尾敏感性、中位数——RM 指出 1.14 由 4 个离群点驱动。
- **最终 T4 报告必报功效四数（RM#3）**：n≈58（排除 1.0）、n≈117（80% 功效）、n≈377（NOT_SUPPORTED）、GATE_12X_SUPPORTED 在点估 1.14 下 n≤50 任何点不可达。

### A10. GPU 时钟记录或披露（RM 先前报告 (b) 项，曾被漏掉——RM#6 FAIL；CA C10 粒度钉死）
- **采样粒度（钉死）**：**每 plan 调用 2 次**——plan 启动后、全部子进程结束后各采一次 nvidia-smi（`clock_samples.start` / `clock_samples.end`），落 plan summary。非逐 arm（逐 arm 会引入额外开销扰动计时窗口）；两次采样的漂移即披露信号：start/end SM 时钟差 >10% → 最终报告注明"运行窗内时钟漂移 >10%，离散度含时钟成分"。
- 采样字段：`clocks.sm, clocks.mem, temperature.gpu, power.draw`（**记录而非锁频**——Windows 桌面卡无权限锁频属已知环境限制，如实披露为 limitation；仓库先例 E14 r3 即 record-or-disclose 口径）。
- 若采样不可用 → summary 记 `clock_samples: unavailable(<原因>)` 并在最终报告披露"未记录时钟，离散度含时钟漂移成分"。

### A6. 边界绑定落账条目（DA 判 FAIL 的收口项 iv，预注册）
在 r2 启动**前**预写 E17/`SEAL_48H_LEDGER` 条目骨架（A2/A3 数值回填），条目必须携带：
1.809×（operator）与 1.03×（model）**并列且 1.14/1.137 不得替代 1.03× 锚点**；系统 gate FAIL/NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 冻结；质量非劣性未证（G3 完成前口径）；LAMBADA/RULER 状态（G3 完成后改"受控检查"口径，禁"成功"）；全文精读=10；r1=exploratory / r2=pre-declared analysis set、**r1+r2 无条件并报、禁止数据集切换**。

### A7. r2 声明入 git（DA 收口条件，反污染守卫）
r2 任何进程启动前，先 commit：`T4_REMEDIATION_PLAN.md` + `T4_INCIDENT_LOG.md` + `audit/*.md`（五角色补救审核）+ A4b 勘误后的 reviews。commit 时间戳 = r2 声明的不可变先证。
**披露义务**：声明作出时 r1 的数值（geo 1.14/CI [0.96,1.37]）**已被知晓**——r2 是预注册的洁净重测，非盲重抽；该披露写入条目。
**无条件并报承诺（写入 A6 条目）**：最终 T4 报告必须同时呈现 r1 与 r2 的 geo mean/CI/中位数/截尾敏感性与判定，不得只报其一。

### A8. A4 枚举补全
见 A4 更新（I-07/I-08 已纳入枚举）——DA 复签项。

### A9. 时序钉死 + L512 偏差预声明
- **G3 起点 = A2/A3 GPU 段一结束立即开始**，不等 A4/A5/A6/A8 文档工作（文档与 GPU 并行）；A6/A7（commit、账目）在 r2 启动前完成，属 A2 的前置而非后置。
- **L512 AB/BA 偏差预声明**：L512 30 对在旧 launcher 下跑完（全 two_pass-first，与 L128 fused-first 相反）——该偏差在 r2 启动前即如实声明，其后续审计不得再出现"未实现却打 ✓"模式；缓解事实（两配置顺序相反而 geo mean 几乎相同 1.140/1.0333）并列记录。

## 3. 执行顺序（与在跑任务协调；Plan Auditor 修订）

**GPU 串行队列（单卡）**：
1. **L512 后台矩阵收尾**（0–29，进行中）→ 完成后接受五角色审计。
2. **A1 CA diff 复审（子智能体）**——GPU 队列的门。
3. **A2 r2 重跑**（`--plan --suffix r2 --blocks 30`，≈60–90 min）。
4. **A5 分析（CPU）** → 若 CI 跨 1.2× → **A3 扩样 block 30–49**（≈1 h）→ 终局判定。
5. **G3 smoke（12 小运行）→ EA smoke 复审 → G3 全量**（`run_quality_matrix.py`，≈4 h）→ **G3 一结束立即开始**，不等文档工作（A9）。
6. G1 三方泛化跑（下载完成 + 适配器验收 + CA diff PASS 后）→ G5 探针（成对协议修复后）。

**CPU 并行轨道（不占 GPU、不排队，立即并行铺满）**：
- A4/A4b incident log + 源文件勘误（T4_INCIDENT_LOG.md 已草）
- A6/A7 r2 声明 commit（**A2 启动前必完成**，属 A2 前置门）
- GDN 340M 适配器实现 + 权重映射表 + 验收判据（等下载）
- H9–H11 census 重分析（纯 CPU）
- G3/G5 补丁与测试（进行中）
- **commit/Issue 同步点（Plan CONDITION 补）**：L512 收口、r2 收口、G3 收口、T4 结账——每阶段 GPU 段结束即 commit（当前 20+ 文件未入库，须尽快首次同步）。

**五角色再审计门（§3.6）**：r2 集 + 扩样 + 分析全部完成并过 CA/RM/EA/DA/Plan 复签后，T4 才允许结账。

## 4. 不变边界

1.809×/1.03× 并列、FAIL/NO-GO、Stage7/8 状态、E2/E8 冻结、质量非劣性未证、LAMBADA/RULER 未评（G3 进行中后改"受控检查"口径）、全文精读=10、五角色链、exit 直捕禁回填、run_id 唯一、冻结 22 项只读。
