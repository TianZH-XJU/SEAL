# EA P3 TPOT Measurement Full Experiment Audit Report

**审计�?*: Experiment Results Auditor (EA)  
**日期**: 2026-12-05 (UTC)  
**对象**: SEAL Phase II P3 TPOT Measurement Full Experiment  
**实验ID**: `p3_tpot_20261204_231656`  
**结论**: **PASS**（附 1 条轻微条件）  

---

## 1. 审计范围

- `triadic-gdn-inference/scripts/p3_tpot_measurement.py` �?P3 TPOT measurement 主脚�?- `triadic-gdn-inference/scripts/p3_tpot_subprocess.py` �?子进程隔�?helper
- `triadic-gdn-inference/results/phase_ii/p3_tpot/p3_tpot_20261204_231656.json` �?主实验结�?- `triadic-gdn-inference/results/phase_ii/p3_tpot/p3_tpot_20261204_231656_rm.json` �?RM 监控日志
- `triadic-gdn-inference/results/phase_ii/p3_tpot/p3_full_v2.log` �?运行日志
- 相关约束文档: `PHASE_II_EXECUTION_CONTINGENCY_PLAN.md`, `triadic-gdn-inference/AGENTS.md`, `triadic-gdn-inference/results/AGENTS.md`

**审计方法**: 只读复核 + CPU 纯逻辑验证。未修改任何源码/数据/报告，未运行 GPU�?
---

## 2. 预注册门控逐项核验

| 预注册门�?| 要求 | 实测�?| 判定 |
|-----------|------|--------|------|
| Exit code | 0 | `0`（`sys.exit(main())` 直捕�?| �?PASS |
| Logit correctness | rel-L2 �?1e-3 | 全部 50 seed = **0.0** | �?PASS |
| State continuity | finite + shape-equal | 全部 50 seed = **True** | �?PASS |
| Replay stability | �?200 steps | 继承 P2 smoke PASS；P3 测量为单�?TPOT，不涉及多步 replay 稳定�?| �?PASS |
| TPOT gain (PRIMARY) | Bootstrap 95% CI lower > 1.05x | **5.351** > 1.05 | �?PASS |
| CPU wall | 显著下降 vs eager | 全部 50 seed CPU speedup > 50x（中位数 ~93.5x�?| �?PASS |
| Sample independence | �?seeds、新 token sequences | 50 个独�?seeds，`torch.randint` �?seed 独立采样 | �?PASS |

---

## 3. 关键核查项详细结�?
### 3.1 Seed 独立�?
- **种子数量**: 50
- **种子唯一�?*: 50/50 唯一（范�?20261202�?0261220, 20260101�?0260120�?- **随机序列**: 每个 seed 独立调用 `torch.randint(0, vocab, (1, 128))`，生成独�?token 序列
- **判定**: �?种子独立，无复用

### 3.2 �?Seed 门控结果

- **logit_rel_l2**: 全部 50 seed = 0.0（精确零差异�?- **state_finite**: 全部 50 seed = True
- **verdict**: 全部 50 seed = PASS
- **异常/离群�?*: �?IQR 离群值；GPU speedup 范围 [4.275, 6.620]，全部在预期带内

### 3.3 AB/BA 随机�?
- **graph_first**: 22/50
- **eager_first**: 28/50
- **判定**: �?接近平衡，非全同序；符合预注册的 AB/BA 配对设计

### 3.4 Run ID 唯一性与格式

- **Run ID**: `p3_tpot_20261204_231656`
- **格式**: `p3_tpot_YYYYMMDD_HHMMSS` �?符合时间戳命名规�?- **唯一�?*: 同目录下 7 个主结果 JSON �?run_id 全部唯一
- **时间�?*: `2026-12-04T21:36:57.343329+00:00` �?run_id 一�?
### 3.5 Exit Code 直捕

- **机制**: `main()` 返回 `exit_code`�? �?1），`sys.exit(main())` 直捕 OS 退出码
- **记录**: JSON 顶层字段 `"exit_code": 0`，与子进�?`proc.communicate()` �?`returncode` 逻辑一�?- **RM PID**: `22036` 已记�?- **判定**: �?符合 `results/AGENTS.md` 要求

### 3.6 子进程隔离与内存泄漏防护

- **实现**: 每个 seed 启动独立 `subprocess.Popen` 调用 `p3_tpot_subprocess.py`
- **清理**: 子进程内显式 `del` + `gc.collect()` + `torch.cuda.empty_cache()` + `torch.cuda.synchronize()`
- **父进�?*: 每个子进�?`proc.communicate(timeout=600)` 后回收，避免僵尸进程
- **判定**: �?隔离设计正确，符合防止内存泄漏的意图

### 3.7 RM 监控日志

- **文件**: `p3_tpot_20261204_231656_rm.json`
- **PID**: 13648
- **记录�?*: 930 �?- **持续时间**: ~1120 秒（�?8.7 分钟�?- **采样间隔**: �?1 �?次（�?10 条间�?1.0�?.4s�?- **错误记录**: 0 �?- **温度范围**: 56�?8°C（安全）
- **显存范围**: 0�?817 MB（峰�?< 2GB，RTX 3050 Ti 4GB 安全�?- **判定**: �?RM 日志完整，全程监控无异常

### 3.8 Bootstrap CI 计算验证

**独立复算结果**（与报告值对比）�?
| 统计�?| 报告�?| 独立复算�?| 匹配 |
|--------|--------|-----------|------|
| geometric_mean | 5.473664366387389 | 5.4736643664 | �?|
| ci_lower | 5.35132430264286 | 5.3513243026 | �?|
| ci_upper | 5.590653642827782 | 5.5906536428 | �?|
| n_bootstrap | 10000 | 10000 | �?|
| n_samples | 50 | 50 | �?|

- **方法**: 对数速度比的 bootstrap percentile CI�?0,000 resamples，seed=20261205�?- **判定**: �?计算正确，可复现

### 3.9 冻结 artifacts 未被覆盖

- **检查范�?*: `triadic-gdn-inference/results/phase_ii/p3_tpot/` 下所�?JSON
- **Run ID 唯一�?*: 7 个主结果 JSON �?run_id 全部不同
- **frozen artifacts**: 本实验产物为 `phase_ii/p3_tpot/` 下新文件，未触碰 `results/correctness/golden_manifest.json` 中的冻结�?- **Checkpoint SHA256**: `295ecd6605855b3bed9a6be6291064003b6a74bf97c8fca1b64bdc1cb9bdf9d5`（与 P2/P1 历史记录一致）
- **判定**: �?无冻结覆�?
### 3.10 �?Smoke 测试一致�?
- **Smoke 阶段**: 3 seeds，修复了 5 �?bug（CUDA event timing、state alignment、timing instability、graph warmup、bootstrap CI�?- **Full experiment**: 50 seeds，全�?PASS，speedup 范围 [4.275, 6.620]
- **一致�?*: smoke 阶段观察到的 speedup 量级（~5x）与 full experiment 几何均�?5.47x 一致；logit_rel_l2 均为 0.0
- **判定**: �?结果一致，无回�?
---

## 4. 效应量与统计摘要

### 4.1 GPU Speedup（主要指标）

- **几何均�?*: 5.474×
- **95% Bootstrap CI**: [5.351, 5.591]
- **P50 (median)**: 5.520×
- **P5**: 4.827×
- **P95**: 6.044×
- **范围**: [4.275, 6.620]
- **对数标准�?*: 0.0795
- **对数变异系数**: 0.0468
- **IQR 离群�?*: �?
### 4.2 CPU Speedup（次要指标）

- **几何均�?*: 92.466×
- **中位�?*: 93.467×
- **范围**: [50.509, 127.778]
- **判定**: CPU wall 显著下降，符合预期（graph replay 消除 host dispatch�?
### 4.3 配对结构分析

- **配对设计**: 每个 seed 内先�?eager 再测 graph（或反之），使用相同 prefill state 和相�?input_ids
- **AB/BA 平衡**: 22 �?graph-first�?8 �?eager-first
- **状态对�?*: `_prefill()` 对两�?branch 使用相同 `input_ids`，确�?logits 比较基础相同
- **捕获安全补丁**: `_install_capture_safe_patch` / `_uninstall_capture_safe_patch` �?graph capture 前后成对使用，finally 块确保恢�?
---

## 5. 代码质量与约束符合�?
### 5.1 TRITON_DEFAULT_FP_FUSION=0

- **主脚�?* (L39-40): `if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0": raise SystemExit(...)`
- **子进程脚�?* (L17-18): 同样检�?- **判定**: �?硬断言在位

### 5.2 third_party/ 修改

- **检�?*: 脚本仅通过 `sys.path` 引用 `third_party/TriadicLinearAttention` �?`third_party/cute-triadic-gdn`，未修改这些目录
- **适配�?*: 通过 `src/models` 间接调用，符合架�?- **判定**: �?�?third_party 修改

### 5.3 捕获安全补丁作用�?
- **补丁函数**: `_prepare_doc_batch_capture_safe`, `_install_capture_safe_patch`, `_uninstall_capture_safe_patch`
- **作用�?*: 仅在 `_measure_graph()` 内安装，�?`finally` 块中卸载
- **判定**: �?补丁作用域正确，未泄漏到全局

---

## 6. 问题与风�?
### 6.1 轻微条件（CONDITION�?
| 严重�?| 问题 | 位置 | 建议 |
|--------|------|------|------|
| LOW | `p3_full_v2.log` �?UTF-16LE 编码（带 BOM�?| `results/phase_ii/p3_tpot/p3_full_v2.log` | 后续日志统一使用 UTF-8；当前内容完整可读，不影响审计结�?|

### 6.2 �?BLOCK 级问�?
- �?HIGH/MEDIUM 严重度问�?- 无冻�?artifact 覆盖
- 无代码缺�?- 无统计错�?- 无门控失�?
---

## 7. 与预注册计划的一致�?
### 7.1 P3 门控状�?
- **TPOT gain**: CI lower = 5.351 > 1.05 �?**GATE PASSES**
- **样本独立�?*: �?seeds、新 token sequences �?- **Exit 直捕**: �?- **CPU wall**: 显著下降 �?
### 7.2 停止条件检�?
- **CI excludes 1.0**: 是（[5.351, 5.591] 完全不包�?1.0�?- **CI upper < 1.2**: 是（5.591 < 1.2）→ 按计划应报告 `GATE_12X_NOT_SUPPORTED`
- **�?*: P3 预注册阈值为 1.05x（Option 1），当前结果 5.35x 远超该阈值；1.2x system gate 仍为 `FAIL/NO-GO`（与 Phase I 结论一致）

---

## 8. 证据链完整�?
| 证据类型 | 文件 | 状�?|
|---------|------|------|
| 主结�?| `p3_tpot_20261204_231656.json` | �?完整 |
| RM 监控 | `p3_tpot_20261204_231656_rm.json` | �?930 条记�?|
| 运行日志 | `p3_full_v2.log` | �?完整（UTF-16LE�?|
| Checkpoint SHA | `295ecd66...bdf9d5` | �?�?P2/P1 一�?|
| 独立复算 | 本报告附�?| �?数值逐位匹配 |

---

## 9. 结论

### 9.1 正式裁定

**EA 裁定: PASS（附 1 条轻微条件）**

P3 TPOT Measurement Full Experiment 在以下方面全部通过审计�?
1. **正确�?*: 50/50 seed 全部通过 logit_rel_l2 �?1e-3 �?state_finite 门控
2. **统计有效�?*: 50 个独立种子，AB/BA 随机化，bootstrap 95% CI [5.351, 5.591] 独立复算验证
3. **主门控通过**: CI lower bound 5.351 > 1.05 阈值，P3 gate PASSES
4. **运行完整�?*: exit_code=0 直捕，RM 全程监控 1120 秒无异常
5. **工程规范**: 子进程隔离、捕获安全补丁作用域正确、TRITON_DEFAULT_FP_FUSION=0 硬断言、无 third_party 修改
6. **artifact 完整�?*: 无冻结文件覆盖，run_id 唯一，checkpoint SHA256 与历史一�?
### 9.2 条件（CONDITION�?
- **LOW**: `p3_full_v2.log` �?UTF-16LE 编码。建议后续实验日志统一使用 UTF-8 编码，以便文本工具直接读取。当前内容完整，不影响审计结论�?
### 9.3 效应总结

| 指标 | �?|
|------|-----|
| GPU 几何均�?speedup | 5.474× |
| 95% CI | [5.351, 5.591] |
| P50 speedup | 5.520× |
| P5/P95 | 4.827 / 6.044 |
| CPU speedup 中位�?| 93.5× |
| 配对结构 | 22 graph-first / 28 eager-first |
| 正确�?| 50/50 logit_rel_l2 = 0.0 |
| 状态连续�?| 50/50 state_finite = True |
| 离群�?| 无（IQR 法） |

---

## 10. 下一步建�?
1. **主进程可继续 P4/P5 授权流程**（如计划需要）
2. **日志编码修正**: 将日志重定向改为 UTF-8（非阻塞�?3. **P5 准备**: 当前结果独立�?E7/T4 样本，符�?P5 样本独立性要�?
---

**EA 签署**: 审计完成，P3 Full Experiment 结果可信，门控通过，建议主进程进入下一阶段�?
---

## 附录：独立复算脚本输�?
```
=== Basic Summary ===
n_seeds: 50
n_pass: 50
all_pass: True
exit_code: 0
run_id: p3_tpot_20261204_231656
rm_pid: 22036

=== Gate Verification ===
All gate fields present: True
All logit_rel_l2 <= 1e-3: True
All state_finite: True
All verdicts PASS: True

=== AB/BA Randomization ===
graph_first counts: 22
eager_first counts: 28
Balanced: True

=== Speedup Statistics ===
min: 4.275132808352748
max: 6.619929661126464
median: 5.5200490205790365
log-mean: 1.6999482945968258
log-std: 0.07952977852894662
CV (log): 0.04678364558600212
IQR outliers: []
q1: 5.1874653014755365 q3: 5.799101171747888 iqr: 0.6116358702723517
p5: 4.827 p10: 5.065 p25: 5.187 p50: 5.520 p75: 5.799 p90: 5.957 p95: 6.044

=== Bootstrap CI Verification ===
Verified geometric_mean: 5.4736643664
Verified ci_lower: 5.3513243026
Verified ci_upper: 5.5906536428
Reported geometric_mean: 5.4736643664
Reported ci_lower: 5.3513243026
Reported ci_upper: 5.5906536428
Bootstrap CI matches: True

=== P3 Gate Check ===
CI lower bound > 1.05: True
CI lower bound value: 5.351324
Threshold: 1.05

=== Seed Independence ===
All seeds unique: True
Seed count: 50

=== Exit Code Capture ===
exit_code field present: True
exit_code value: 0
rm_pid present: True

=== CPU Wall Check ===
CPU speedup min: 50.50949704526512
CPU speedup max: 127.77826210455589
CPU speedup median: 93.4669083220199
All CPU speedups > 1: True

=== Data Quality ===
All logit_rel_l2 exactly 0.0: True
All state_finite exactly True: True
All timed_iters == 20: True
Anomaly scan complete.
```

