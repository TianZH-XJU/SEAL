# P6 跨模型 Runtime：具体阻塞点与下一步

**日期**: 2026-12-08  
**范围**: E30 跨模型 session（GDN-340M / Kestrel）与 P6 E4 runtime 的差距  
**结论**: 不是“Graph 在 D=256 不可行”，而是 adapter 路径还没有完成 P6 所需的固定地址/固定输入改造。

## 已经有的

- E30 adapter session：fused vs two-pass，n=6，12 tokens，FP32/stepwise prefill。
- GDN-340M 1.079× [1.028, 1.130]（t-CI 下界 1.0063，borderline）。
- Kestrel 1.039× [0.990, 1.077]（不显著）。
- 这是 session-level 证据，不是 P6 的四臂 runtime 证据。

## 为什么还不能直接做 P6 等价实验

1. **动态 CPU→CUDA token tensor**
   - `triadic-gdn-inference/src/models/gdn340m_adapter.py:772` 附近，每一步用 Python int 构造新 tensor 再 `.to(device)`。
   - CUDA Graph 要求输入地址固定；动态 copy 会破坏 capture/replay。
   - 修复：预分配 `static_idx`，每步只 `copy_`，capture/replay 只读固定 buffer。

2. **state rebinding**
   - adapter 的 `GDN340MSession` 用 dict/list 保存 `st`、`hist`，并在 decode 中 `st.update(...)` / `hist.clone()`。
   - Graph 需要所有 state 固定地址、原地更新。
   - 修复：把 `StaticStateArena` 移植到 adapter：每层 S/conv_hist 预分配，decode kernel 原地写。

3. **arena 驱动仍假设 K=V=128**
   - `p6_end_to_end_system.py:128`、`p4_model_level_experiment.py:104`、`p5_three_way_validation.py:122`、`p5_census.py:106` 都写死 `K=128, V=128`。
   - GDN-340M/Kestrel 的 head_dim=256，需要 K=V=256；显存估算仍应可放进 4GB，但必须显式分配并验证。
   - 修复：从 `qkv_sizes[0] // n_head` 推导 K/V，而不是 hardcode。

4. **prefill 路径**
   - 340M adapter 目前是 FP32/stepwise prefill；P6 的 E4 arena 使用 BF16 + 特定 chunk prefill。
   - FLA chunk 在 D=256 时 shared memory 需求超过 SM86 的 101,376 B（CA 已记录 132,612 B），不能直接复用 E4 的 chunk 配置。
   - 修复：D=256 使用 stepwise prefill 或改 chunk 配置；必须给出实际 GPU smoke 证据。

5. **正确性/统计口径**
   - 跨模型 runtime 必须复用 P6 的四臂定义、seed 数 30–50、decode TPOT 口径、graph-vs-eager correctness gate。
   - 不能用 synthetic width probe 代替真实 checkpoint；也不能把 n=6 session 数字升级成 runtime gate。

## 建议的执行顺序

1. 在 GDN-340M adapter 上加固定 `static_idx`，用 eager 路径验证 token 序列与现有 session 一致。
2. 把 `StaticStateArena` 接入 adapter（先 1 层/全 24 层，K=V=256），跑 1-seed eager smoke。
3. 尝试 capture 单步 decode；失败就记录具体 CUDA 错误和占用，不写“infeasible”。
4. capture 成功后跑 5-seed graph vs eager full-state smoke。
5. 通过后再跑 30–50 seeds 的四臂 runtime；gate 仍为 CI lower >1.2，且 correctness/full-state 全过。

## 验收标准

- 真实 GDN-340M 或 Kestrel checkpoint；
- 固定输入 buffer + 固定地址 arena；
- graph_fused_conv vs fused_conv_eager，token/state/logits 一致；
- decode TPOT CI lower >1.2（或诚实记录失败）；
- 不覆盖 P6 v4/v5 E4 artifact，不把跨模型结果与 E4 4.838× 组合。
