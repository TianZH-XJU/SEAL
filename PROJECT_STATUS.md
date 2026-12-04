# PROJECT_STATUS — Triadic GDN Fused Decode

- 更新时间：2026-11-26
- 仓库 HEAD：以 `git rev-parse HEAD` 为准（本快照在 corrective commit 后复核；远端 main 与本地 HEAD 已用 `git ls-remote` 对齐，工作树以 `git status` 为准）。提交时间按 UTC 记录（例：2026-11-25 20:39 UTC = 2026-11-26 04:39 UTC+08:00），报告日期为 UTC+08:00 本地日期。
- 数据目录：`triadic-gdn-inference/data/` 由 `.gitignore` 排除、未入库；可用 `scripts/prepare_datasets.py` 按 pinned revision/seed 重建，逐文件 SHA256 见 `results/manifests/dataset_manifest.json`。
- 主线文档：`CORE-THINKING.md`、`DEV-EXECUTION-PLAN.md`
- 环境约束：**仅 Windows 11**；WSL2 / vLLM / SGLang / mini-SGLang 不在本会话范围。
- 硬件：RTX 3050 Ti Laptop GPU，4GB，SM86（8,6），CUDA 13.0。
- 软件：Python 3.12.16，PyTorch 2.14.1+cu130，triton-windows 3.9.0。
- FLA：源码本地克隆 `triadic-gdn-inference/third_party/flash-linear-attention`，commit `7e68f3d9...`；`naive_recurrent_triadic_gdn` 导入成功。
- `TRITON_DEFAULT_FP_FUSION=0` 已显式固定并写入 `results/manifests/environment_manifest.json`。

## 阶段状态（DEV-EXECUTION-PLAN.md）

| 阶段 | 状态 | 证据 |
|---|---|---|
| 0 文档/仓库/审计角色 | DONE | 5 角色初始化报告在 `reviews/` |
| 1 Windows 最小 Triton kernel | DONE | `results/stage_a_smoke.log` 4 passed；CA PASS、EA SIGN_OFF(条件)、PS CONTINUE(条件) |
| 2 FLA Reference + golden | DONE(正确性 smoke) | golden_manifest 28 行：E4 12 行可用（T=1/2/16/128 zero/nonzero + default-scale 短 T sanity），E2/E8 16 行标记 `PRE_GENERATED_FROZEN_UNUSED` 禁止使用；`stage_b_reference_smoke_r3.log` |
| 3 Two-pass Triton baseline | DONE(正确性 smoke) | `two_pass_smoke.log` 8 passed；MaxAE o≤2.38e-7、S≤1.86e-8，T=128 无累积；CA PASS、EA SIGN_OFF、PS CONTINUE |
| 4 Single-read Fused kernel | DONE(算子门槛通过) | `fused_smoke.log` 13 passed；E4 full p50=58.912us vs two-pass rerun 101.888us = **1.729×**（E6 推荐 bv16/w8 为 56.320us/1.809×）；launch=1、读写各 2MiB、0 spills；CA #6/#11、EA、DA `data_analyst_e4/e6`、PS §17/§21 均已闭环，**仅为算子级，不是系统加速** |
| 5 E4 算子优化/消融 | DONE | 6 配置×300，全部 ≥1.2×，推荐 bv16/w8 p50=56.320us/1.809×；DA/RM/CA/PS 全部闭环；E2/E8 16 行仍冻结 |
| 6 E4 真实模型接入 | DONE（系统门槛 FAIL） | 模型加载/转换/桥接完成；E7 L128/L512 fused vs two-pass speedup 仅 1.033×/1.026×，未达 1.2×；下一步仅瓶颈定位与如实收口 |
| 补：数据集与 tokenizer | DONE | Llama-2 tokenizer revision `d02ad6cb…` 固定；5 数据目录、168,862,321B<5GB、verify 17/17 无失败；详见 `results/manifests/dataset_manifest.json` |
| 补：质量评测 | DONE（仅保持性） | E9 三模式 WikiText NLL 极差 0.018%、relative_to_oracle≈0.993；LAMBADA/RULER EM 协议不可答标未评测；NO-GO 不变，不宣称 NLP 贡献 |
| 补：论文与代码调研（模块 6） | DONE | `RELATED_WORK.md`：核心论文 1 篇经 MCP chrome-devtools 核实，相关工作 9 篇经 arXiv abs 核实元数据/摘要（合计 10 篇）；FLA triadic_gdn 无 fused_recurrent、CuTe 仅 SM90/100/103；无全文阅读，不支撑创新宣称 |
| 7 nano-vLLM 集成 | BLOCKED_BY_ENV | Windows-only 指令；不得启动 |
| 8 长上下文实验与最终报告 | CLOSED_NO_GO — report archived; planned NLP evaluation incomplete | E7 算子 1.809× vs 模型 1.03×（系统门槛 FAIL）；E9 仅模式间质量保持，LAMBADA/RULER 未评测；`FINAL_REPORT.md`/`RELATED_WORK.md`/台账/审计已归档；框架集成被 NO-GO 与环境约束阻断 |
| Phase 1 T1/T2 | DONE（仅工具+Smoke） | T1 审批包 `PHASE1_APPROVAL_PACKET.md`；T2 `--mode`/只读 snapshot/trace fallback/Smoke 连通验证，CA #23 + EA SIGN_OFF + DA PASS + RM N/A + PS §42 |
| Phase 1 T3 审批 | PLAN_READY / GATE_A_AUTHORIZED | `T3_APPROVAL_PACKET.md` 将 `stage_status=unavailable` 设为第一准入；CA/EA/DA/RM 设计审查通过、DA R1 闭环、PS §43 仅授权 Gate A；正式 T3/T4/T5 仍 BLOCKED |

## 已发现并处置的问题

- 首轮 oracle 输入使用 beta≈O(1) 与单位尺度 joint key，T=16 时 FLA reference 自身发散为非有限值（`stage_b_reference_smoke.log`）。已改为小 key、负 log decay、小 beta；重跑后 T≤128 全 finite。**只是稳定化 oracle 输入，未改动 FLA 算法**。

## 硬停止条件

- E4 上 fused kernel 未稳定优于合理 Two-pass Triton baseline（内部目标 ≥1.2×）→ 停止框架集成。
- 收益未传递到真实模型 TPOT → 停止继续堆 tile 参数，先定位瓶颈。
- T=1 output/final state 未与 FLA 对齐前不做性能优化。

## 强制流程状态

- 各阶段 CA/EA/DA/PS/RM 结论逐项见 `TASK_LOG.md`、`EXPERIMENT_LOG.md` 与 `reviews/`（20+ 份落盘报告）。
- Stage A/B：CA PASS、EA SIGN_OFF、PS CONTINUE，均已闭环。
- E3–E9：latency/消融/模型/数据/质量全量实验均已跑 Smoke + EA + PS + RM + DA + CA；算子门槛通过，系统门槛 FAIL/NO-GO。
- 模块 6 为文档调研（无 kernel/实验代码）：CA/EA/DA N/A（理由：无代码变更、无全量实验）；PS 核对已签，见 `reviews/plan_supervisor_init.md` §34 与 §37。

## 48 小时自主执行轮（2026-11-27）

- Gate A = DONE_GATE_A_PASS（R1/R2 四审计 + PS §47）；正式 T3/T4/T5b/T6 = BLOCKED_PENDING_PS_YES。
- 审批材料：FORMAL_T3_APPROVAL_REQUEST.md、DATA_CONTRACT_FIELDS.md、T4_PAIRED_TPOT_PROTOCOL_DRAFT.md、T5A_OPTIMIZATION_PROPOSAL_SKELETON.md（均 NOT AUTHORIZED）。
- 持久状态：SEAL_48H_LEDGER.md、checkpoints/seal_48h_checkpoint.json、SEAL_48H_PHASE_REPORT.md、logs/48h/。
