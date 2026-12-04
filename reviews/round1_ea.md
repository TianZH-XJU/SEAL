# R1 EA 审计 — Gate A 执行前实验设计独立签署（48h 循环 Round 1 第 3/4 审计，只读）

- 顺序：CA（`reviews/round1_ca.md`，PASS）→ RM（`reviews/round1_rm.md`，条件 PASS，强制前置 TRITON_DEFAULT_FP_FUSION=0）→ **本 EA** → DA。本审计只读：未改源码/数据/其他报告、未运行 GPU 或任何 benchmark；仅用 git/Get-FileHash/glob 只读命令与源码逐行核对。本文件为唯一写入。
- 独立实核：`git rev-parse HEAD`=`c8c645ead4ec98d94be1a0826250f62c5380b1d1`，ahead/behind=`0 0`；工作树仅 4 个 §10 白名单工具文件 + `plan_supervisor_init.md` modified，其余为未跟踪审查记录/台账/checkpoint，无源码/kernel/冻结产物越界改动。冻结 hash 实核一致：`T3_APPROVAL_PACKET.md`=`0CFD4850…B2D2A`、`NEXT_PHASE_EXECUTION_TREE.md`=`A54EC0D5…E9C0DEE`、`model.safetensors`=`295ECD66…9D5`（Get-FileHash）。`results/end_to_end/` 下无任何 `gateA_*` 产物；checkpoint `run_ids_used=[]`、`gate_a=AUTHORIZED_NOT_RUN`。

## 1. 授权与范围 — PASS
PS §43.2（`plan_supervisor_init.md` L981）、§46.1–46.2（L1057–1064）与 checkpoint 一致：YES **仅授权 Gate A**（L64/S2，fused/two_pass 各一次），未扩权；正式 T3/T4/T5、benchmark/TPOT/质量/bootstrap、kernel/math/state 语义、框架/E2E8/CUDA Graph 均 `NOT_AUTHORIZED`，永久边界（系统 FAIL/NO-GO、Stage7 BLOCKED_BY_ENV、Stage8 CLOSED_NO_GO、E2/E8 FROZEN、已读全文=0）不变。EA 签署为放行前置（§46.2-5），Gate A 通过后方可另案申请正式 T3，不自动跑 L128/L512。

## 2. 同协议 — PASS
E4 checkpoint SHA（`profile_model_decode.py` L32/L249，`model.safetensors` 实核一致）；tokenizer revision `d02ad6cb…fef0`（L36/L256，硬编码常量，见观察 a）；BF16 权重（L92 `to(torch.bfloat16)`）+ FP32 state（decode bridge L119 `S.detach().float()`）；batch=1（prompt `(1,L)`/tokens `(1,S)`，meta L254）；`fp_fusion=0` 由 `load_model` L88-89 强制校验（非 0 直接 RuntimeError，不静默污染）；seed=20261126（L164）、`token_hash`=张量 sha256（L167）、同 prefill `gpt._hidden(prompt,None,None,None)`（L171/198）保证两模式同 token 同 prefill；`--mode-order fused,two_pass` 显式解析（L331-332）写入两 meta 的 manifest 字段 `mode_order`（L253），analyzer 逐行回读（L47）。

## 3. 数据合同 — PASS
唯一 run_id `fused_r1`/`two_pass_r1`（`--run-id`，L321/L327-330）→ 产物 `gateA_<run_id>.*`（L339-342），与历史 `profile_*` 前缀隔离、不覆盖；执行前 glob 实核无 `gateA_*` 产物。meta 字段齐备（L246-279）：schema_version、baseline_commit、created_utc(UTC)、checkpoint_sha256/token_hash、mode/mode_order/length/steps/batch/fp_fusion/seed、trace、stage_table/stage_status/missing_stages、abort_reason、cpu_wall_us/cuda_event_us（分层时间）、instrumentation_overhead_us、peak_memory_mb_load/peak_memory_mb_profile(分列)+peak_memory_note（显存口径）、finite/state_count。sidecar（L290-304）含 final_logits/logits_finite/all_finite/逐层 S+conv_hist 审计。dirty 以 baseline_commit + CA 工作树实核 + checkpoint `dirty_expected_files` 在证据层覆盖（包 §7 未要求 meta 独立 dirty 字段，见观察 b）。

## 4. correctness — PASS
独立 run 在计时/profile 区间之外：`cuda_end.synchronize()` 之后、`with profile(...)` 之外、无 profiler（L187–201：reset_states→_hidden→S 步→get_state_snapshot）；`final_logits=corr_logits.float().cpu().flatten().tolist()`（L300，decode_step 返回末位置完整词表 lm_head logits，bridge L187-196）；`all_finite` 从末位置 logits 起逐层对 S/conv_hist 的 tensor_audit 做 AND（L283-289），meta.finite=all_finite（L305）；`rel_logits` 分母=two_pass（analyzer L86 `denom=max(abs(x) for x in lt)`，`reference_denominator` 明示 "two_pass final-position full-vocab logits (NOT FLA reference)"，L113），阈值 5%（L108/L117）；`state_count=24` 双端校验（L107）。

## 5. 计量与回退 — PASS
7 标签与包 §3 逐字一致（bridge L36-44 / analyzer L10-13 / 测试 L45-52），含末位派生量 `host_dispatch_launch_gap`（`max(0,cpu_wall_us−cuda_event_us)`+clamped 标记，L135-142）；op/kernel/区间分表、不同层级不相加（包 §4，脚本以注释与 note 明示）；`instrumentation_overhead_us=None` + "not measured separately" 明示未单独测（L269-270）；三级回退：Chrome 导出→失败才实际写 `_events.json` 并标 `torch_structured`（仅写盘成功后）→再失败标 `unavailable`（L221-243），`nsight="unavailable (not attempted)"`（L62）。

## 6. 判定门槛与失败处置 — PASS
既有设计签署（`ea_gate_a_signoff.md` §2）与 checkpoint abort_conditions 列明执行后七门槛：exit=0、stage_status=available 且 missing_stages=[]、finite=true、state_count=24、correctness_pass 且 rel_logits≤5%、trace.active∈{chrome,torch_structured} 且对应产物实际存在可解析、peak_memory_mb_profile<3600MiB（load/profile 分列不混算）。任一不满足或非零退出/Traceback/OOM/非有限/显存超限/冻结 hash 变化 → `DIAGNOSTIC_INCONCLUSIVE` 或立即中止（包 §8 L90-95、签署 §3）；`_stage_table` 未命中一律 `unavailable` 不补写数值（L149），note/purpose 明示非 speedup/瓶颈/TPOT，无外推。

## 7. 样本性质 — PASS
Gate A 仅验证阶段标记可用性：`purpose="stage_marker_availability"`（L272）、note "not a TPOT/bottleneck measurement"（L220）、analyzer note（L69-70）；每模式 n=1、仅 L64/S2（包 §6 L75，不与正式 T3 L128/L512/S=8 混用），无 bootstrap/CI/独立样本宣称。

## 观察（非阻断）
(a) tokenizer_revision 为硬编码常量、Gate A 用合成 token，两模式同 seed 同 token，属记录项而非真实 tokenizer 校验；(b) meta 无独立 `dirty` 布尔字段，已由 baseline_commit + CA/RM + checkpoint 覆盖；(c) `trace_status` 默认参数保留 `error→torch_structured`（T2 兼容），真实 Gate A 路径均显式传 `active`/`events_path`；(d) `compare_sidecars` 输出路径固定，仅派生分析文件、不覆盖原始产物。

## 强制前置与执行条件（放行时随命令落实）
C1：Gate A 启动前同一 shell 显式 `$env:TRITON_DEFAULT_FP_FUSION='0'`（RM 条件 PASS 的强制项，脚本自带校验）；C2：stdout 重定向为 UTF-8；C3：传 `--mode-order fused,two_pass` 与唯一 `--run-id`（fused_r1/two_pass_r1），跑后比对两 meta 的 token_hash/seed/length/steps/fp_fusion/checkpoint_sha256/baseline_commit；C4：命令3/4 亦捕获 exit。RM：短跑可 N/A+理由但须登记 PID/START-END/exit/Peak 显存/无残留；正式 T3 必须完整 RM，N/A 不得沿用。

## 结论
**SIGN_OFF（允许运行 Gate A Smoke）**。7 项执行前设计核对全部 PASS；源码逐行核对与 CA diff PASS、RM 条件 PASS、冻结 hash、PS §43/§46 授权一致，无越界授权、无伪造口径、无样本外推。所有需实测项（7 阶段可识别性、sidecar/finite、state_count、rel_logits、trace 产物存在性、峰值显存）已列为跑后门槛，须由跑后 CA 产物复审 + DA sidecar/schema 检查 + EA SIGN_OFF + PS 再裁定确认，本签署不替代事后判定。报告路径：`reviews/round1_ea.md`。
