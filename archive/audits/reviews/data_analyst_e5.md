# 数据分析报告 — E5 Two-pass 同 harness 重跑（300 样本，只读对照基线）

> 角色 C（Data Analyst），**只读声明**：未修改任何源码、配置、数据或实验结果；仅新建本报告 `reviews/data_analyst_e5.md`。
> 分析对象：`results/microbench/two_pass_rerun.json`（含 `samples_us[300]`）、`results/benchmark_two_pass_rerun_full.log`、`results/microbench/two_pass_frozen_E3.json` / `two_pass.json`、`EXPERIMENT_LOG.md` E3/E4/E5；旁证 `results/microbench/fused_smoke*.json`、`two_pass_smoke_r2.json`、`results/fused_alignment_diag.log`。
> 依据：`DEV-EXECUTION-PLAN.md` §5/§7/§9、`CORE-THINKING.md` §10/§13、`reviews/data_analyst_e3.md`（A1–A5 待补证项）、P1–P5 判定规则。

---

## 0. 最终结论

**DA 结论：PASS（条件通过）**。E5 完成了 E3 报告要求的全部补证：旧基线归档未覆盖、300 原始样本落盘、运行时指纹齐全、同 harness 差异在重尾噪声范围内。**E5 可作为 fused 的唯一公平基线，旧 E3 的 97.28us 退为历史参考，不再作为 go/no-go 分母。**

**是否允许 fused full：允许**（E4 前置 Smoke/审计已齐：fused_smoke.log 13 passed、fused_alignment_diag.log 中 `fused_vs_2p` 全 0、CA #6/#8 PASS、EA SIGN_OFF、PS CONTINUE；fused full 须按第 5 节口径执行）。

**fused p50 硬门槛必须更新为：**
> 101.88800096511841 / 1.2 = **84.906667470932 us/token ≈ 84.91 us**（旧门槛 81.07us **作废**）。
> 建议护栏：p90 ≤ 162.99us、p95 ≤ 198.83us；launch=1；读=写=2MiB；finite=true；数值对齐 oracle。

---

## 1. 旧基线归档完整性（未被覆盖）

| 文件 | SHA256（DA 只读复核） | 判定 |
|---|---|---|
| `two_pass_frozen_E3.json` | `AE3D87090E0107830D5B650DF27338CDCD1944DF4B7DC0A0CD2CC8C8FA0A9973` | 与 `EXPERIMENT_LOG.md` E5 记录的前缀 `AE3D8709…A9973` 一致 |
| `two_pass.json`（E3 原件） | `AE3D87090E0107830D5B650DF27338CDCD1944DF4B7DC0A0CD2CC8C8FA0A9973` | 与归档逐字节相同，旧 p50=97.28us 完整保留 |
| `two_pass_rerun.json`（E5） | `E732E291C6D5A86EB4E7498A9BBD2C372923CCBF2DF008E6694CC7EE7D7B002A` | 与 E5 记录前缀 `E732E291…B002A` 一致 |
| `benchmark_two_pass_rerun_full.log` | `472274D186726A95BF2D7DE71C38C0EED659A31DC65DC4A071D0E9721D5A1EA4` | 与 E5 记录前缀 `472274D1…A1EA4` 一致 |

**PASS**：无无痕覆盖，E3 A2（产物 hash 缺失）已闭环；原始日志与产物 JSON 内容一致。

---

## 2. 同 harness 差异核对：97.28 → 101.888us 是否在重尾范围内

### 2.1 差异量级

- Δp50 = 101.888 − 97.280 = **+4.608us / +4.74%**（以旧值为分母；以新值为分母 +4.52%）。
- p90：179.008 → 195.584（**+9.26%**）；p95：280.768 → 238.592（**−15.02%**）。**尾部指标双向大幅波动，比 p50 差异更不稳定**，正是 E3 A1 所述重尾特征。
- 旧 p50=97.280us 在新样本中**实际出现 7 次**，首次出现在第 94 位（300 样本中前 1/3）；新分布 p25=96.256us、MAD=7.68us、IQR=78.08us。旧值完全落在同一低延迟模态内，Δp50 远小于 MAD 与 IQR。

### 2.2 判定

**PASS**：4.74% 的 p50 漂移处于同 harness 的 run-to-run 噪声内，不构成性能倒退（P1）；p90/p95 的 ±9%~15% 波动进一步证明不能用单次分位数做绝对结论。E3 的 81.07us 门槛若沿用，会把基线漂移误算成 fused 收益（虚增 ~3.4 个百分点），必须按第 0 节更新。

---

## 3. 300 样本分布可用性

- 样本数 300，`samples_sorted_ascending=true`，`finite=true`；min=80.896us、max=508.864us；p5=94.208、p25=96.256、p50=101.888、p75=174.336、p90=195.584、p95=238.592、p99=433.152；mean=138.657、stdev=66.947。
- **严重双峰**：193/300 样本 ≤125.8us（低模态），125.8–161.6us 区间 **0 个样本**，107/300 样本 ≥161.6us（高模态）；mean 比 median 高 36.2%，p95/p50=2.35。
- 可用性结论：**p50/p90/p95 可估计，但 p50 是“低模态统计量”，不能代表单次 decode 的典型均值**；禁止用 mean 做门槛；fused full 必须同样落盘 300 样本并报告高模态占比，比较时优先看同模态下的分位数与模态占比，避免把“fused 少一次 launch 导致高模态占比下降”误判为纯 kernel 收益。
- 低模态集中度很高（min80.9~p25=96.3 仅 15us 跨度），说明去除 host 调度长尾后的 kernel 侧信号是可分辨的；这支持 1.2× 门槛在**同 harness、同模态占比**下仍有判别力。

---

## 4. manifest / 指纹 / traffic 一致性

- `manifest` 仍指向同一 `benchmark_manifest.json`（E4/B1/H8/K=V128、E=4、dtype Q/K/V FP16、q2/k2/g/beta/state FP32、block_v=8、num_warps=4、warmup=50、repeat=300、golden_T1_E4.pt），未改动 → 配对条件与 E3/E4 一致。
- `git_head=94302a85…` 与 E3 相同；`git_dirty=true`；**`runtime_fp_fusion='0'` 已由运行脚本记录，E3 A4（运行时证据缺失）闭环**。
- `state_read_bytes_per_token=4194304`（2×2MiB）、`write=2097152`（1×2MiB）、`launch_count=2`；带宽核算 `6291456/(101.888e-6)/1e9 = 61.75GB/s` 与记录一致 → state traffic 理论/实测一致，PASS。
- `finite=true`；无 NaN/Inf。RM=N/A 理由（数秒短跑、PID 26200 与日志已登记）成立。
- 遗留 PARTIAL：SM86 occupancy 仍未由 triton-windows 3.9 暴露（工具限制，如实记录，不阻塞）。

---

## 5. fused full 执行口径与反馈规则

1. **必须更新门槛**：`EXPERIMENT_LOG.md` E4 段“p50 ≤ 81.07us（97.28/1.2）”已过期，须改为 **≤84.91us（101.888/1.2）**；否则 go/no-go 判定错误。DA 只读，反馈代码智能体/EA/PS 修正。
2. fused full 必须使用同一 manifest、同一 golden T1 E4、warmup=50/repeat=300、`--kernel fused --label fused`，并输出 `git_head/git_dirty/runtime_fp_fusion/samples_us/samples_sorted_ascending/launch_count/finite`。
3. 判定项：p50 ≤84.91us（硬门槛）、launch=1、读/写各 2MiB、finite、三方数值对齐（`fused_vs_2p` 应继续保持全 0），并报告 p90/p95 与高模态占比；未达即停止，不堆 tile 参数、不进框架适配。
4. 旁证（非判定）：fused smoke p50=61.90us 与 r2=65.39us（repeat=10）、launch=1、读写各 2MiB、`fused_vs_2p` 全 0，方向上支持达标，但**样本太少，不能代替 full 结果**。
5. 按 `reviews/data_analyst_init.md` §3：DA 不改源码/数据；第 1 项与门槛更新已反馈代码智能体与代码审计/PS，修正后 fused full 才可进入最终 go/no-go 判定。

---

## 6. 一句话总判定

**E5 PASS：归档未覆盖、运行时指纹与 300 样本齐全、97.28→101.888 的 +4.74% 属重尾噪声，E5 成为 fused 唯一公平基线；允许 fused full，硬门槛更新为 p50 ≤84.91us（旧 81.07us 作废），须同步报告分布/模态占比，未达即停。**
