# DECISIONS — 决策与偏离控制

| 时间 | 决策 | 依据 | 影响 |
|---|---|---|---|
| 2026-11-26 | 本会话仅使用 Windows 环境，不启动 WSL2 / vLLM / SGLang / mini-SGLang | 用户明确指令「此外只要windows环境，其他的不要」 | DEV-EXECUTION-PLAN 第 3 节分层中只执行第一层（Windows + triton-windows）；其余框架集成阶段在 Windows 上不可执行，须在最终报告标注为环境阻塞，而非宣称完成 |
| 2026-11-26 | 主模型固定 E4；E2/E8 只做 operator benchmark | DEV-EXECUTION-PLAN §1.1 | 不扩展第二条研究主线 |
| 2026-11-26 | 唯一算法主线为 single-read fused recurrent decode | CORE-THINKING.md §2、§6 | 不实现其他架构或新 scan |
| 2026-11-26 | 未安装 FLA 前不开始性能基准 | DEV-EXECUTION-PLAN §2.6、§7 阶段顺序 | 先获取官方 correctness oracle |
| 2026-11-26 | FLA 以本地源码克隆方式引入，不改其源码 | 仅 Windows；FLA pip 依赖可能破坏 torch/triton 锁版 | 用 `PYTHONPATH`/sys.path 引用 `third_party/flash-linear-attention`；oracle 直接调用官方 `naive_recurrent_triadic_gdn` |
| 2026-11-26 | 固定 `TRITON_DEFAULT_FP_FUSION=0` | EA 条件签署：3.9 默认开、3.10 将改；避免 golden 与 kernel 不一致 | 所有 golden/benchmark 运行显式设置；写入 `environment_manifest.json` |
| 2026-11-26 | oracle 输入改为小 joint key、负 log decay、小 beta | 首轮 beta≈O(1) 时 FLA 自身在 T=16 发散 | 只稳定化输入，不修改 FLA 算法；重跑 T≤128 全 finite，记录于 EXPERIMENT_LOG E1 |
| 2026-11-26 | **偏离记录**：PS 第 9 章要求「暂不生成 E2/E8 golden」，主会话仍提前生成 16 个 E2/E8 golden | PS 第 10 章裁定 | 不撤销、不删除；改判为「已生成、冻结、禁止使用」；E4 fused 稳定优于 two-pass（≥1.2×）前 BLOCK 一切 E2/E8 使用；manifest 行加 `PRE_GENERATED_FROZEN_UNUSED` 标记，解锁条件写入 EXPERIMENT_LOG |

## 偏离记录

- 2026-11-26：PS 第 9 章要求「暂不生成 E2/E8 golden」，主会话提前生成 16 个 E2/E8 golden。PS 第 10 章裁定为程序性偏离；不删除，改判为「已生成、冻结、禁止使用」，manifest 行标记 `PRE_GENERATED_FROZEN_UNUSED`，E4 fused ≥1.2× 优于 two-pass 且 EA/PS 批准前禁止使用。
- 2026-11-26：首次 E6 消融扫描命令漏设 `TRITON_DEFAULT_FP_FUSION=0`，6 个结果 `runtime_fp_fusion="UNSET"`，违反 EA E6r2 条件。首轮结果**作废并删除**（曾尝试复制为 `*_invalid_fpfusion.json`，但清理命令的 glob 误删了该副本，磁盘上不存在归档，不再声称保留）；以显式 `=0` 重跑 6 配置；冻结产物 hash 未变；RM 监视重跑 PASS。
- 2026-11-26：**Go/No-Go = NO-GO（系统门槛）**：E7 真实模型 fused vs two-pass speedup 1.03265×(L128)/1.02638×(L512)，远低于 1.2×；算子 1.809× 未传递。按 DEV-EXECUTION-PLAN §9.5 停止堆 tile、停止 nano-vLLM/SGLang/vLLM 框架适配；仅允许瓶颈定位与如实收口。不得宣称系统加速或 NLP 贡献；ACL 适配性按 CORE-THINKING §11 重评（偏 MLSys/ASPLOS/PPoPP）。
- 2026-11-26：PS §29：补全数据与 tokenizer 模块后进行的质量评测（WikiText PPL / LAMBADA EM / PG-19 / RULER）仅用于**质量保持性/退化检查**，不得翻转 NO-GO、不得宣称 NLP 贡献；框架/E2/E8/tile 调参继续 BLOCK。
- 其他偏离由研究计划监督智能体记录于此并阻止继续推进。
