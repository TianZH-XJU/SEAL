# Artifact 打包计划（纯 CPU，copy-only）

> 状态：**计划文档**。评审者指示的最后两项主线的第一项。性质：只读整理 + 新增打包产物；不改任何源码/数据/冻结产物；无 GPU。
> 目标：ACL 可复现性维度（差距表 #9）从 ◐ → ✅——一键复现说明、环境指纹、数据表索引、审计链索引。

## 1. 交付物（全部新增文件，不覆盖任何既有产物）

| 文件 | 内容 |
|---|---|
| `ARTIFACT_PACKAGE.md` | 一键复现说明：环境（python/torch/CUDA/GPU）、checkpoint/tokenizer 获取与校验（SHA256 前缀）、命令序列（逻辑测试→Gate A→正式 T3→E14 census→OPT-3→OPT-4→分析脚本）、预期输出与核对点（exit=0、finite、state=24、各 verdict）、审计链索引（per-阶段五角色报告路径表） |
| `triadic-gdn-inference/results/ENVIRONMENT_FINGERPRINT.json` | OS/python/torch/CUDA/GPU/驱动/TRITON/fp_fusion 逐项实采（新文件） |
| `triadic-gdn-inference/results/DATA_TABLE_INDEX.json` | 全部结果文件的 schema_version/run_id 数量/裁决字段机器可读索引（e14 census 4 config、opt3 9 run、opt4 3 run、gateA 2+1、formal 12+1 smoke、correctness snapshot 3 处）（新文件，只读索引不复制数据） |

## 2. 执行步骤

1. 环境指纹实采（`python -c` 读 torch/CUDA 驱动/GPU 名）。
2. 索引脚本（纯读 glob + JSON 元数据抽取，新文件 `scripts/artifact_index.py` + 测试）→ `DATA_TABLE_INDEX.json`。
3. `ARTIFACT_PACKAGE.md` 编写（全部引用既有文件路径与已裁定数值，不新增数据）。
4. 五角色审计（CA/RM/EA/DA/Plan，全 CPU）→ 提交。

## 3. 红线

copy-only：不重跑任何实验、不改冻结 22 项、不覆盖任何 `results/` 文件；索引只读；无 speedup/门槛宣称；单模型/单 GPU 局限保持；OPT-1/2 仍旁挂。
