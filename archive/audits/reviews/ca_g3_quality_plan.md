# CA 方案审查（A 步，修改前）— G3 质量评测解冻 v2

- 对象：`G3_QUALITY_EVAL_PLAN.md` v2 + 拟新增 `scripts/quality_eval.py`、`scripts/download_quality_data.py`、追加 `tests/test_profile_tool.py`。
- 审查方式：主进程代审（subagent 平台不可用）；只读；未改源码/数据/其他报告；未运行 GPU。
- 日期：2026-12-01。CA 结论：**PLAN PASS**（5 项必修全部闭环，可进入实现与 CA diff）。

## 1. 授权与范围 — PASS

- 所有者 2026-12-01 "允许…质量评测解冻" 覆盖 G3 范围 ✓。
- 仅质量保持性对照，不宣称 NLP 贡献、不翻转系统 NO-GO ✓。
- 白名单 3 文件、无 kernel/model/冻结产物改动 ✓（条件见 §5）。

## 2. 协议效度 — PASS（5 项必修全部闭环）

- **LAMBADA（必修 §2.1 已重写）**：末词完整 token 序列 exact match（teacher-forced 联合似然 + greedy 生成字符串规范化 exact match）；context = 末词前全部 token；target = 完整末词 token 序列；单 token 末词 passage 覆盖率披露；first-token accuracy 仅作诊断。✓
- **RULER（必修 §2.2 已重写）**：1K/2K/4K prefill 可行（显存估算 <2GB，smoke 记录 peak memory >3.5GB 中止）；移除 `[:-64]` 截断；完整答案评分；位置分布 3 分桶（前/中/后）× 多 needle 数；明确标为 synthetic。✓
- **三路序列保真（§2.3）**：fused/two_pass/reference 共用同一 input_ids；prefill 全 chunkwise；decode 各自 mode；记录 input_ids_sha256 + 逐样本 id；reset_states() 每模式前调用；reference float vs fused/two_pass bf16 差异作为预期数值边界。✓

## 3. 判定分支 — PASS（必修 §2.4 已补全）

- 四分支预注册：parity（CI 含 0）、regression（下界 < −margin）、improvement（CI 下界 > 0）、inconclusive（其余）。 ✓
- margin 5pp（基于 RULER n≈450 半宽 3–4.6pp 的功效修正）✓。
- Bootstrap 预注册：passage 级重采样（≥10,000 replicates）、seed、分层键、percentile/BCa 方法 ✓。
- 措辞：仅"受控检查通过/未见可测退化"，禁止"质量成功/质量等价/贡献成立" ✓。

## 4. 样本量/成本 — PASS（条件）

- LAMBADA 全集 ~5k ×3 模式 ≈ 2-4h；RULER 1350 前向 ≈ 0.75-1.5h；总计 ~4h 可接受；RM 阈值须匹配 ✓。
- 不抽样到 1000 passages（n=1000 时半宽 3.1pp < −2pp margin 判别需求）；最低建议 2000 或保留全集 ✓。

## 5. 混杂与白名单 — PASS（必修 §3 已补纯函数边界）

- Prefill/decode 模式切换一致 ✓；needle 位置 seed 固定 ✓；passage 顺序三模式一致 ✓。
- 3 文件白名单 + 纯逻辑/GPU 执行分离（`classify_quality_outcome`、`sample_indices`、RULER 样本构造为纯函数）✓。
- `download_quality_data.py`：仅下载 LAMBADA 测试集（pinned revision）+ 合成 RULER；不得下载模型权重或大语料；复用/校验 `dataset_manifest.json` ✓。
- 输出 `opt_q_<task>.json` 拒覆盖 ✓；记录 git commit、seed、input id、峰值显存、运行命令 ✓。
- 旧 `run_quality_eval.py` 冻结不作为 G3 证据 ✓。

## 6. 红线 — PASS（条件）

- tokenizer pinned `d02ad6cb…` 运行时校验（非仅写死字符串）✓。
- 不做 NLP 成功宣称 ✓。
- E7/E13–E16 产物不覆盖 ✓。

## 7. 必修清单（v1 5 项全部闭环）

1. ✅ LAMBADA 末词多 token 协议重定义（§2.1）
2. ✅ RULER 查询/答案/位置 protocol（§2.2，移除截断、完整答案、位置分桶、合成声明）
3. ✅ 判定分支四分支补全 + margin/功效对齐 + bootstrap 预注册（§2.4）
4. ✅ 纯函数与测试边界分离（§3）
5. ✅ 运行时可追溯与 RM 阈值 + 旧脚本分工（§5/§4）

## 8. 非阻断建议

- smoke 先跑 5 样本/任务记录 peak memory；RULER 位置分桶报告。
- LAMBADA 同时报告 first-token diagnostic 与 full-word metric。
- 输出 JSON 增加 `prefill_mode_invariant`、`bootstrap`、`memory_peak_mb` 字段。

## 结论

**PLAN PASS**。授权、范围、4GB 内 4K prefill 可行性、三路同序列方向、红线措辞均通过；v1 五项必修全部闭环。可进入实现与 CA diff。系统 NO-GO、E2/E8 与框架集成继续冻结。