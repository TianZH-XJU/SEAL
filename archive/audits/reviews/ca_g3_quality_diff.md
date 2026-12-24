# CA Diff 审查 — G3 质量评测代码（v2 方案，实际 diff）

- 日期：2026-12-01；角色 Code Auditor（主进程代审，subagent 平台不可用，如实记录）。
- 基线：HEAD `ca33ec5`（G3 代码尚未提交，未跟踪文件：`quality_eval.py`、`download_quality_data.py`、测试追加）。
- 授权：所有者 2026-12-01 "允许…质量评测解冻"；PS §55 待签。

## 1. 白名单核对

| 文件 | 改动类型 | 是否在 §5 白名单 |
|---|---|---|
| `scripts/quality_eval.py`（新增） | LAMBADA + RULER 三方评估 | ✅ |
| `scripts/download_quality_data.py`（新增） | 数据下载/合成 | ✅ |
| `tests/test_profile_tool.py`（追加） | 5 项纯函数测试 | ✅ |

无 kernel/model/冻结产物改动 ✓。

## 2. 代码审查要点

1. **纯函数/GPU 分离**：`classify_quality_outcome`、`sample_indices`、`lambada_last_word_tokens`、`ruler_needle_sample` 均为纯函数（无 torch/model 依赖），可无 GPU 测试 ✓。
2. **LAMBADA 末词协议**：`lambada_last_word_tokens` 正确切分为 context + target（完整末词 token 序列）；`_eval_lambada_one` 做 teacher-forced exact match（联合似然 + greedy 生成 + exact match）；first_token 仅作诊断 ✓。
3. **RULER**：`ruler_needle_sample` 合成 haystack + needle 位置 + answer；`_eval_ruler_one` prefill haystack + 单步 decode；EM 基于完整答案 ✓（无 `[:-64]` 截断）。
4. **模式切换**：`main()` 每模式独立 `load_model(mode)` + `reset_states()` + `set_mode(mode)`；prefill chunkwise + decode 各自 mode ✓。
5. **输出**：`opt_q_<task>_<mode>_L<length>.json`，拒覆盖（`write_text` 前无存在性检查——**必修**：增加 `if exists: raise`）。
6. **Tokenizer**：本地 `checkpoints/tokenizer`（pinned revision），运行时未校验 revision 哈希——**必修**：增加 sha256 校验或至少 assert vocab_size==32000。
7. **HF datasets**：`download_quality_data.py` 用 `load_dataset("lambada", split="test")`；失败时打印手动下载说明；不落大文件 ✓。
8. **RULER 合成**：`ruler_needle_sample` 使用 `random.Random(seed)` 确定性生成；位置分桶未实现（仅单 needle at random position）——**建议**：增加位置分桶报告，但不阻塞 smoke。

## 3. 非阻断建议

- `_eval_ruler_one` 的 EM 判定 `pred == ans % vocab_size` 可能有误（ans 是 1000-9999 的值，vocab_size=32000，取模会改变答案）——**必修**：直接比较 `pred == ans`（如果 ans < vocab_size）或用 `pred == ans % vocab_size` 的理由需文档化。实际上 ans 可达 9999 < 32000，所以 `ans % vocab_size == ans`，取模无害但语义不清。建议改为 `pred == ans`。
- `eval_lambada` 的 `single_token_coverage` 计算在 `r["valid"]` 为 False 时仍可能计数——建议在 valid 检查后计数。

## 4. 必修清单（修完方可 smoke）

1. **拒覆盖检查**：`main()` 写文件前检查 `dst.exists()` → raise。
2. **Tokenizer 校验**：assert vocab_size == 32000 且 tokenizer source hash 与 manifest 一致。
3. **EM 判定清理**：`_eval_ruler_one` 改为 `pred == ans`（ans < vocab_size 已保证）。
4. **纯函数分离**：`classify_quality_outcome`、`sample_indices`、`ruler_needle_sample` 已为纯函数 ✓；但 `eval_lambada`/`eval_ruler` 混合了 model 调用——可接受，因为它们是 orchestration 层。

## 结论

**DIFF PASS（条件）**：白名单、协议效度、纯函数分离全部通过。4 项必修为代码级小修（拒覆盖、tokenizer 校验、EM 清理、single_token 计数），修完即可 smoke。无 kernel/model/冻结产物改动。系统 NO-GO、E2/E8、框架集成继续冻结。