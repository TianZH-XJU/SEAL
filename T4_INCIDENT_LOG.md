# T4 事件披露日志（T4_INCIDENT_LOG，2026-12-01）

> 目的：五角色审计（CA/RM/EA/DA）发现的全部证据链事件的**如实披露**。所有涉及产物**只读保留**，无删除、无回填。每条含：事实、证据位置、裁定、是否需重跑。
> 证据源：`results/end_to_end/phase1_profile_rm.log`（append-only，git diff 260+/0−）、git 历史、文件 mtime、`audit/T4_L128_{CA,RM,EA,DA}_review.md`。

## I-01 batch-1 结果删除重跑（CA#9, EA#4, RM#5 修订版）

- **事实（RM 修订，两段）**：
  1. **04:23–04:34 batch-1**：block0–2 的**成功** JSON（`exit=0`）随后被删除并以新 run 重跑，**删除前无文字记录**；两代量级差异重大——**390,098 vs 168,201 µs/step**（约 2.3×），说明 batch-1 处于异常时钟/状态 regime。
  2. **04:49:24 block0/1/2 fused 首轮 `exit=1`**（log L74/76/78），重跑于 `04:50–04:55` 全 `exit=0`。
- **证据与恢复**：首轮文件随 commit `ad714b8` 入库，任意路径可恢复：`git show ad714b8:<path> > <recovery>.json`（如 `results/end_to_end/opt_t4_L128_block0_fused.json`）；`git show --stat ad714b8` 列全部首轮日志（`logs/48h/opt_t4_L128_block0_*.log`）。
- **裁定**：删除动机（失败件/异常 regime 不入统计）合理，但**未记录**（EA 判 FAIL 点）；2.3× 代际差异本身是离散度证据。
- **处置**：披露；不单独重跑（04:50 段最终文件与 END 行成对；且整体已由 A2 r2 整段重跑覆盖）。

## I-02 并发双胞胎污染窗口（CA#2, RM#4, EA#7 — 核心事件）

- **事实**：`05:19:31–05:42:31` 窗口内，block 14/16/20–29 出现 **≥17 组同臂双 PID 并发**（外部 launcher 重复启动 + `dst.exists()` 启动时一次性检查的 TOCTOU 竞态），另有 18 组跨臂并发。同一输出文件被双胞胎非原子 `write_text` 竞写。
- **证据**：log 行序交错、L235/L236 字节级重复行；JSON mtime 与 END 行漂移；RM 复算 10× 墙钟离散（0.59–5.94s）、4 个离群点驱动 geo mean 1.14（截尾子集 1.055）。
- **裁定**：block 20–29 计时**不可信**（RM/EA/CA 一致）；根因是 harness 缺陷而非数据造假。
- **处置**：**整段 L128 30 对以 `--plan` 编排器重跑为 r2 集**（`T4_REMEDIATION_PLAN.md` §A2），r1 集原样归档只读、定性为 exploratory。

## I-03 block20 two_pass：存在无日志成功运行（EA#3）

- **事实**：log 中 block20 two_pass 唯一 END 为 `exit=1`（L165, 05:28:19），但 `opt_t4_L128_block20_two_pass.json` 的 `created_utc`=05:32:13——存在一次**完全没有 START/END 记录**的成功运行（其 stdout/exit 未被任何捕获器收集）。
- **裁定**：违反"exit 直捕禁回填"的可追溯要求——该文件**没有配对的 exit 捕获证据**，不可作为正式证据。
- **处置**：该文件归档为 exploratory；r2 重跑覆盖其统计角色（文件本身不删）。

## I-04 block24 fused exit 顺序倒置（EA#4）

- **事实**：log 显示 `exit=0`（L192, 先）后 `exit=1`（L195, 后）——失败尝试发生在成功之后（后者为拒绝覆盖的第二次尝试）。当前 JSON 来自 L192 的成功运行。
- **裁定**：数据本身有效（成功件先写入），但重试语义与"先失败后重试"叙述相反，此前口头记录有误。
- **处置**：披露；r2 消除。

## I-05 两个悬空 START（EA#2）

- **事实**：L136（block14 fused, pid=56092, 05:19:31）、L145（block16 fused, pid=55408, 05:22:31）有 START 无 END。START/END 计数 89 vs 87。
- **裁定**：子进程可能被双胞胎赢家挤出或 launcher 被中断，END 未写。证据链缺口成立。
- **处置**：披露；`--plan` 模式通过串行 + 直捕 + plan 汇总文件（每个 arm 的 exit 都在 `opt_t4_plan_*_log.json` 结构化落账）修复。

## I-06 3 文件尾括号手工修复（DA#4, EA#5, CA#7 — 已裁定）

- **事实**：`opt_t4_L128_block26_fused.json`、`block27_two_pass`、`block29_two_pass` 于 `05:43:06.019/.021/.023`（同一毫秒级编辑）被主进程剥除尾部多余 `}`——成因为双胞胎对同一路径的非原子竞写留下重复右括号。
- **CA 终裁（audit/T4_L128_CA_review.md #7）**：**外观序列化修复，非数据污染**；3 文件均为单一合法对象、无重复键、22 键 schema 与 57 个未触碰文件逐一相同、`wall_us=16×step_wall_us` 精确、`created_utc` 落在已记录的 `exit=0` 窗口内、seed/token_hash 与配对臂一致 → **可接受，须披露；无需为修复本身重跑**。
- **必须同时披露的限制**：修复前镜像已不存在，"仅删除 1 个 `}`"**无法独立复核**（CA 原话要求披露此点）。
- **处置**：披露 + r2 集使该修复退出统计路径。

## I-07 AB/BA 预注册顺序未实现而 CA/EA 签署打 ✓（DA#3, CA#5）

- **事实**：`T4_EXECUTION_PLAN.md` 与 `reviews/ca_t4_diff.md:19`、`reviews/ea_t4_signoff.md:10` 均记载 AB/BA 随机序 ✓，但 `t4_paired_blocks.py`（v1）无顺序逻辑，实跑 L128 30/30 fused-first、L512 30/30 two_pass-first。
- **裁定**：**签署记录失真**——两份历史审计的 ✓ 属错误签署，本文件即对其更正留痕（DA 要求的"correction"落点）。
- **缓解事实**（如实并列）：两配置顺序相反而 geo mean 几乎相同（1.140 vs 1.137），且判定 CI 同时跨 1.0 与 1.2，方向性结论不依赖顺序假设。
- **处置**：r2 以 `--plan` seeded AB/BA 执行；历史 ✓ 在此更正为 ✗（未实现）。

## I-08 n=30 提前宣告 INCONCLUSIVE（DA#2）

- **事实**：预注册规则为"CI 跨 1.2× → 扩至 50 对；仍跨 → INCONCLUSIVE"，正确状态是 **expansion-required**，而前次分析直接落了终局 INCONCLUSIVE。
- **裁定**：程序违规（判定本身的方向无误，RM/DA 均独立复算数值一致）。
- **处置**：`T4_REMEDIATION_PLAN.md` §A3——r2 集执行扩样至 50 对后才允许落终局判定；上限 50 为预注册红线。

## I-09 第 6 个 `exit=1`（EA 补列）与 blocks 3–29 无原始 stdout 日志

- **事实**：`phase1_profile_rm.log` 共 6 个 `exit=1`：L74/76/78（block0–2 fused 首轮，= I-01）、L165（block20 two_pass，= I-03）、**L167（block20 fused `05:28:20`，第 2 次尝试失败——当前 JSON 来自此后的第 3 次成功运行）**、L195（block24 fused，= I-04）。
- **单源披露（EA Finding 2a）**：`logs/48h/*.out.log/.err.log` 仅覆盖 blocks 0–2；**blocks 3–29 的唯一运行证据是 `phase1_profile_rm.log`**（append-only，git 260+/0− 可核），无第二独立源。
- **处置**：全部如实披露；r2 以 `phase1_profile_rm_r2.log` + plan summary JSON + ERTAIL 行三重记录消除单源问题。

## I-10 L128 r2 扩样 30→50（2026-12-01，CA 扩样审计要求补录）

- **事实**：r2 n=30 分析 CI [1.0299,1.2301] 跨 1.2× → 按预注册规则（T4_EXECUTION_PLAN.md:19）一次性扩样至 50。`opt_t4_plan_L128_r2_20261130T235548Z_log.json`：**100 行 = 60 `skip_exists`（blocks 0–29 原样复用，零重测）+ 40 `ran`（blocks 30–49，attempts 全 `[0]`、exit=0、0 abort）**；reconciliation 100/100；时钟采样 210→210 MHz（空闲边界采样，非负载锁频，按 A10 披露）。
- **数据**：100/100 r2 JSON 有效（finite/state=24/fp_fusion="0"），50/50 配对 seed+token_hash 一致；AB/BA 与 seeded shuffle 0 mismatch；cap 50 未被突破；r1 60 文件字节不变。
- **窗口披露**：base 窗口 geo 1.1145 [1.0299,1.2301] vs 扩样窗口 geo 1.0437 [0.9720,1.1163]（p≈0.26，晚窗绝对墙钟低 27–30%）；gate 判定对窗口稳健（晚窗上界 1.1163<1.2），终局 n=50 geo 1.0856 CI [1.0255,1.1577] `GATE_12X_NOT_SUPPORTED`。
- **更正**：本文件早前"60/60 fp_fusion"指 r1 集；r2 完整集为 **100/100**（本节为准）。

## 未违反项（审计确认，留档）

- 冻结 22 项 SHA256 全数复核一致（CA#8）；E7/E13–E16/Gate A mtime 均早于 T4 窗口。
- `opt_t4_*` 命名空间无 pre-T4 文件被覆盖（CA#9 PASS 条件段）。
- `TRITON_DEFAULT_FP_FUSION=0`：60/60 JSON `fp_fusion="0"` + 硬断言 `t4_paired_blocks.py:56-57`（缺日志回显属披露项）。
- 无任何文档对 T4 声称统计显著性（DA#5 grep PASS）；永久边界全部完好。
- git append-only：T4 段 log 只增不改（260+/0−）。
