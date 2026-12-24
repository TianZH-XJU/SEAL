# CA 方案审查（A 步，修改前）— E14 堵塞点假设分析与 kernel census 脚本

- 审查对象：`BOTTLENECK_HYPOTHESES.md`（H1-H8 + E14a/b/c + 预注册裁定规则）；拟新增纯 CPU 脚本 `triadic-gdn-inference/scripts/analyze_formal_traces.py`（解析 4 份 `formal_L{128,512}_{fused,two_pass}_r1.trace.json` → `results/end_to_end/e14_kernel_census.json`）+ 测试扩展。
- 审查方式：只读；CPU 侧对 4 份 r1 trace 做了**规划可行性抽检**（下称"探针"，方法见附录；非 E14 结果、不预裁 EA）。
- 日期：2026-11-30。CA 结论：**PLAN CHANGES REQUIRED**（3 项必修，均可先改文档/脚本设计再实现；无越界、无授权缺口）。

## 1. 授权与范围 — PASS

- 所有者 P0（2026-11-30 原文"提出 5-10 个假设并分析……严禁等我审批"）已覆盖"CPU 只读 trace 分析 + 新增纯 CPU 脚本 + 测试"（`BOTTLENECK_HYPOTHESES.md:3-4`）；首轮判别全部 CPU 只读、复用既有 12 份 trace，无 GPU、不改 kernel/model/state/冻结产物 ✓。
- T4（`RESEARCH_STATUS.md:134` OPTIONAL_PENDING_OWNER_DECISION）、T5（`:135` SCIENTIFICALLY_INFEASIBLE）、T6/CUDA Graph/框架集成均未被本方案触碰 ✓；补充 GPU 实验明确另走五角色闭环（`:4`）✓。
- 五角色闭环安排（`:38-40`）完整：CA 方案审查（本文）→ 实现+逻辑测试 → CA diff → 运行 E14 → EA → RM（CPU-only 轮）→ DA → Plan → 落账。
- 只读性核验：`results/end_to_end/` 无任何既有 `e14_*` 文件，输出为纯新增，无覆盖 ✓；`analyze_profile.py` 只读 meta.json，新脚本不改动既有产物 ✓。

## 2. 假设质量与 roofline 先验 — PASS（含标注性小疵）

- H1-H8 均给出可证伪预测与判别证据来源；E14a/b/c 证据全部可从既有产物获得（4 份 r1 trace 存在、约 30MB、可解析，探针实证）。
- **roofline 算术核验通过**：参数量 383,053,590（= `FINAL_REPORT.md:18` checkpoint FP32 1,532,214,360 B ÷ 4，与 383.05M 一致）×2B=766.1MB；÷192GB/s（RTX 3050 Ti Laptop GDDR6 128-bit 理论峰值，`environment_manifest.json` 确认显卡型号）=3.99ms；对 fused TPOT 153.69/154.27ms（`EXPERIMENT_LOG.md:107`）→38.5-38.7×，"约 38×"成立。
- 小疵（不阻塞）：① "TPOT ≈153.7-154.3" 是 fused 口径，two_pass 为 158.34-158.71ms，双模式对照时应按模式取分母并标注；② 192GB/s 为理论峰值（实际可达 ~70-85%），作为下界先验方向保守，可用但需在 E14b 输出中写明来源与"理论峰值"属性。
- 提示：H1 的 kernel 数预测 400-600/step、H2 120-200、H3 72-168 均已被探针初值超出（实际 ~1347、336、264/step，见附录）。这不是缺陷——§3 裁定规则不以计数为门槛（正确设计），计数预测应作为"被检验的预测"如实报告，不得事后放宽预测区间来"保真"假设。

## 3. 预注册裁定规则 — **缺陷，必修 §3.2/§3.3**

- 预注册形式 ✓（`:30-36` 在运行前成文，且"不可事后放宽"已自declare）。
- **§3.2 必修（度量定义未钉死 → 事后可选口径 = 预注册漏洞）**：
  - busy fraction 分母未指定。探针示例（L128_fused_r1）：kernel-sum 62.2ms/step；对**profile wall** 820.8ms/step（=meta `cpu_wall_us`/8）busy=7.6% <20% **过**；对 **E7 TPOT** 154ms busy=40.5% **不过**。两个分母给出相反裁定，规则未声明用哪个。
  - kernel-sum 用原始值还是去噪值未指定。E13 自证 in-situ 核时长比隔离 microbench 慢 2-3×（`EXPERIMENT_LOG.md:185`），CUPTI/profiler 污染使分子偏高；若按 2-3× 折减，比值将从 40-59% 区落到 13-29%，**跨越 25% 阈值**——裁定结果取决于此选择。
- **§3.3 必修（裁定区间缺口）**：探针显示 4 份 r1 的原始 kernel-sum/TPOT = 40.5% / 55.8% / 58.7% / 41.8%（L128_fused / L128_two_pass / L512_fused / L512_two_pass），**全部落在 H1 阈值（<25%）与反证分支（"kernel-sum ≈ TPOT"同量级）之间的未注册区间**。当前规则下 E14 最可能的产出是无法裁定的灰区。必须在运行前增补一条中间分支（例：25% ≤ 原始比值 < 同量级 且 busy<20% → 判"launch 主导混合机制，H1 部分成立但不单独判为根本堵塞机制，按 exec 重排并标注 host-launch 结构"——具体措辞由主循环定，但必须先注册）。运行后再决定分支 = 事后放宽，违反方案自身红线。
- 建议口径（非强制，择一并预注册）：以**原始未折减** kernel-sum 为主裁定口径（对 H1 保守：分子被污染放大只会更难过 25% 线，通过则证据更强；不过则如实落中间分支），折减值仅作明确标注的辅助展示，不参与裁定。

## 4. 新脚本设计 — **缺陷，必修 §4.1；其余 PASS**

- **§4.1 必修（trace 结构锚错误）**：方案称 record_function 阶段标记 cat='cpu_op'——**实测不成立**。4 份 r1 trace 中：6 个阶段名是 **cat='user_annotation'**（CPU 线程，各 192 次 = 24 层 × 8 steps）+ **cat='gpu_user_annotation'**（GPU 线程，各 192 次）；'cpu_op'（43,576 条）只含 `aten::` 算子，无任何阶段名。按方案原描述实现将**找不到任何阶段锚**。另需注意：同一阶段名在 CPU/GPU 两条 track 各出现一次，不按 pid/tid 分轨会双计（探针初跑即踩到此坑）。可行路径（探针实证）：按 `gpu_user_annotation` span 在同 (pid,tid) 轨上做包含归组，kernel 归组率 92.2%（exec 口径），未归组 51 kernels/step 保留为 unattributed 桶 ✓（与方案"不硬拆"一致）；或经 `cuda_runtime` 事件 `args.correlation` → kernel `args.correlation` 映射做交叉校验（trace 内 10008 条 cudaLaunchKernel 均带 correlation）。
- r1 选用理由 ✓：E13 confound 披露（`EXPERIMENT_LOG.md:187`）记录 L128_two_pass_r3 命名核时长 CUPTI 污染 ~10×、L512_fused_r3 均匀偏慢 ~1.7×；4 份 r1 结构与计数抽检均干净、阶段实例数 192 精确匹配 24×8，窗口内无 warmup 混入。
- 只读不覆盖 ✓：输出 `e14_kernel_census.json` 为新文件；不写任何既有 trace/meta/sidecar。
- step 数建议：从 trace 自身推导（阶段实例 192 ÷ 24 层 = 8 steps）并与 meta `steps=8` 交叉核对，两处不一致时报错而非静默取一。
- 测试扩展方向 ✓：沿用 `tests/test_profile_tool.py` 纯逻辑模式，用**合成 mini-trace fixture**（不依赖 28MB 真实 trace、无 GPU），覆盖：user_annotation/gpu_user_annotation 锚、CPU/GPU 分轨、unattributed 保留、step 推导、双分母输出、输入文件不被写。

## 5. 口径红线 — PASS（条件于 §3 修复）

- profile wall ≠ TPOT（失真 ~5.3×，探针复核：6566ms 窗 /8 = 820.75ms/step ÷ 153.69 = 5.34×，与 E13 `EXPERIMENT_LOG.md:190` 一致）在 E14c 与边界条款贯彻 ✓；§3 明确"不做 speedup/TPOT/门槛宣称" ✓。唯一隐患即 §3.2 的分母歧义——修复后红线闭合。
- H8 双模式 <5% 阈值**合理**：探针显示非 recurrent 各 stage kernel 数在 fused/two_pass 完全一致（qkv 24、short_conv 336、gate 264、o_norm 336、mlp 168/step，差异 0%），仅 recurrent 按预期不同（168 vs 192/step）——H8 排除 recurrent 的设计与数据结构吻合；exec 一致性建议用中位/p50 而非均值比较（p90 对离群敏感）。

## 6. 越界/伪造风险 — PASS

- 不给缺失数据补值：E14b 写死 383.05M/BF16/192GB/s 且要求在 JSON 内注明来源（建议补：参数量源 `model_manifest.json`/`FINAL_REPORT.md:18`、带宽源为厂商理论峰值）；E14c 只作结构性判断 ✓。
- unattributed 不硬拆 ✓（§"kernel 事件若无法归组则保留 unattributed"，探针实证该桶非空：~7.8% exec、51 kernels/step，主要由 memcpy/memset 与少量 track 外核构成——**禁止**把它们摊派进 6 阶段）。
- 12 次采集与 E7 样本边界沿用 E13 ✓；不新增任何 GPU 采样。

## 7. 运行稳健性 — 必修 §7.1（条件性）

- **§7.1**：每 config 仅 r1 单 run，而裁定可能落在阈值邻域（§3.2/§3.3 修复后仍存在 25% 线邻域情形）。处置二选一并预注册：(a) 把 r2（E13 未记污染，4 份齐全）纳入作 replicate，CPU 成本可忽略、仍在授权复用范围内；(b) 坚持 r1-only，则必须在 census JSON 中写入 `n_runs=1, single_run_disclosure` 字段。若 §3 采用"原始值主裁定"（40-59% 距 25% 线远），(b) 可接受；若采用任何折减口径（比值将贴近 25%），必须 (a)。

## 8. 结论

**PLAN CHANGES REQUIRED**。必修清单（修改后方可进入实现）：
1. §4.1 脚本锚改为 `user_annotation`/`gpu_user_annotation`（或 correlation 映射），CPU/GPU 分轨，unattributed 桶显式保留。
2. §3.2 预注册 H1 度量定义：busy 分母、kernel-sum 原始/折减口径，二选一并写死（建议原始值主裁定）。
3. §3.3 增补预注册中间分支（25% ≤ 原始比值 < 同量级 且 busy<20% 的裁定语义），连同 §7.1 的 r1-only/r2 复本选择，全部在 E14 运行前落文。
非阻塞建议：TPOT 按模式标注分母；step 数 trace 自推导+meta 交叉核对；E14b 在 JSON 记录参数量与带宽来源；H8 用中位比较；文档 "~28MB、2.3 万事件" 改为 ~30MB、~9.2 万事件（2.3 万仅为 kernel+cuda_runtime 合计）。
授权、范围、只读性、roofline 算术（766MB/4ms/38×）、r3 污染回避、H8 阈值合理性均核验通过。

## 附录：探针方法与数据（规划可行性抽检，非 E14 结果）

- 方法：python json 只读解析 4 份 r1 trace；对每条 cat='kernel' 事件在同 (pid,tid) 轨的 `gpu_user_annotation` span 内取最深包含者归组；未含任何 span 者计入 unattributed。单测脚本临时运行，未落盘、未改任何文件、未运行 GPU。
- 结构（4 份一致）：events 92,074-93,034；cat 分布 cpu_op 43,576 / ac2g 23,090 / cuda_runtime 11,162 / kernel 10,768-10,968 / user_annotation+gpu_user_annotation 各 1,152 / gpu_memcpy 384 / cuda_driver 768；kernel 与 cuda_runtime 均带 `args.correlation`。
- 计数（/step，除以 8）：总 kernel 1,347-1,371（fused/two_pass），其中 short_conv 336、gate 264、o_norm 336、mlp 168、qkv 24、recurrent fused 168 / two_pass 192、unattributed 51。
- exec（L128_fused_r1）：kernel 总 62.2ms/step；mlp 25.9ms/step ≈ 41.7%（探针粗算，与 E13 "mlp ~45-47%" 先验同向）；busy ÷ profile wall = 7.6%；kernel-sum ÷ TPOT = 40.5%。4 份原始比值 40.5/55.8/58.7/41.8%。
- 上述数字仅用于：验证解析可行性（§4）、验证归组与 unattributed 非空（§6）、验证 H8 计数结构（§5）、暴露 §3 裁定区间缺口（§3.3）。**不得作为 E14 结果引用**；正式数值以脚本产出 + EA 审计为准。

---

# 复审（r2）：必修项闭环核验 — 2026-11-30

复审对象：修改后的 `BOTTLENECK_HYPOTHESES.md`（H1/E14a/E14b/E14c/§3 三分支/口径预注册条款）。只读，未跑 GPU，未改其他文件。

| 原必修项 | 修正位置 | 核验结果 |
|---|---|---|
| ① trace 锚错误（cat='cpu_op'） | `:26` | **闭环**。锚改为 `user_annotation`（CPU）+`gpu_user_annotation`（GPU，各 192 条/8 步），明示"不是 cpu_op（后者仅含 aten:: 算子）"——与 CA 探针实测一致；pid/tid 分轨防双计；unattributed 不硬拆；并要求 E14 自行复算归组率披露（92.2% 仅作探针参照，不直接沿用）。与探针结构核验（4 份 r1 user_annotation/gpu_user_annotation 各 192×6 条、cpu_op 无阶段名）完全吻合。 |
| ② H1 度量未钉死 | `:26/:29` | **闭环**。主裁定=原始 kernel-sum/TPOT 不折减（CA 建议的保守口径）；profile-wall busy 降为副口径仅描述，分母歧义从裁定中移除；膨胀方向语义正确（CUPTI 膨胀 → 原始比值为 GPU 份额**上界**、launch 份额**下界**）；并明令"不得写折减值强行支持 H1"。E14b 采纳按模式标注 TPOT 分母。 |
| ③ 裁定区间缺口 | `:33-37` | **闭环**。对称三分支 <25% / 25-75% / ≥75% 覆盖全值域（CA 探针提示的 40-59% 落点落入已注册的 MIXED 分支，不再灰区）；中间分支补注册时序如实披露（CA 探针提示后、E14 正式测量前，探针数字不可引用）；分支语义方向诚实（MIXED 中 launch 份额=1−比值且为下界，CUPTI 膨胀使真实 GPU 份额可能更低须明示）。H1 kernel 数改为描述性观测、不参与裁定（`:15`）✓。 |
| 附条件项（r1-only 脆弱） | `:26` | **闭环**。样本改为 r1+r2 共 8 份，r2 复本用于披露 run 间一致性；r3 全部排除且写明已知理由（L128 two_pass CUPTI、L512 fused 时钟）。 |

核验补充（非阻塞，实现/diff 阶段处理）：
1. `:4` "~28MB、2.3 万事件" 表述仍为旧值（实测 ~30MB、~9.2 万事件；2.3 万仅 kernel+cuda_runtime 合计）——描述性小疵，不影响裁定。
2. r3 排除理由仅点名 2/4 份；L128_fused_r3、L512_two_pass_r3 系按统一规则一并排除（偏保守、两模式对称，无定向风险），建议 census JSON 里补一句统一排除说明。
3. 三分支边界 "<25% / 25-75% / ≥75%" 的端点归属（25% 与 75% 落哪支）实现时钉死一个约定即可，建议写入输出 JSON 的 `adjudication_conventions` 字段。
4. E14b 的 383,053,590 参数量已改精确值 ✓；建议 JSON 输出内补带宽 192GB/s 的"厂商理论峰值"属性与来源字段（实现细节）。
5. 多个 gpu_user_annotation 区间重叠时的 tie-break（建议取最深/最晚起点者）留待 CA diff 审；归组率自复算披露要求已可兜底该风险。

授权、范围、只读性、五角色闭环、边界条款（`:3-4`、`:43`、`:45-47`）复核未变，无越界。

## 复审结论：**PLAN PASS（允许实现）**

三项必修 + 附条件项全部闭环；未发现新越界或预注册漏洞。下一步按 `:43` 实现 `analyze_formal_traces.py` + 纯逻辑测试（合成 mini-trace fixture，无 GPU），实现后走 CA diff。剩余 5 条均为非阻塞实现期建议，不构成再次方案返工的条件。
