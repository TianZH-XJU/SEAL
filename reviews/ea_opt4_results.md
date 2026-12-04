# EA 结果审计 — OPT-4 隔离 GEMV/GEMM 权重流 microbench（smoke + r1_full/r2_full）

- 复审对象：`results/end_to_end/opt4_*.json` 3 份 + `phase1_profile_rm.log` opt4 段（55-60 行）+ `logs/48h/frozen_before_opt4_full22.txt` + `logs/48h/opt4_*.out/.err.log`；对照合同 = `OPT4_GEMV_MICROBENCH_PLAN.md` v2 + EA 签署六项钉死（`ea_opt4_signoff.md`）+ PS §52.1.3 跑后门槛（含 mlp 反差对照表与 765.5 vs 766.1MB/token 措辞落账）。
- 复审方式：只读取证 + **纯 CPU 独立重算**（aggregate GB/s/util/per_step/逐 family bytes 与 gb_s 从 JSON 原始字段逐位重算；冻结 22 项 SHA256 全量重算含 3GB checkpoint 与 census 预登记 hash；G_ub 对 census 原值重读；25 项逻辑测试独立复跑 = **25 passed**（68.8s，无 GPU）；RM 日志 3 对解析；git 实核）。未运行 GPU、未改任何源码/数据/其他报告；本文件为唯一写入。日期：2026-12-01。
- 基线实核：HEAD = `6c464bd`（= 3 份 JSON `baseline_commit` 逐位一致；授权链已提交在先生效）；`git status` 恰为运行产物白名单（3 JSON + RM log append + frozen22 + 6 个 .out/.err 日志），无 src/kernel/model/冻结产物漂移。

## 结论：**OPT4_VERDICT_STAND**（两 run 均有效、全硬门通过；**聚合强标签跨 0.60 端点 run 敏感 ⇒ 双分支并报、端点跨越披露、不声明单一强标签**；附 4 项披露，其中 2 项为流程签认缺口，无一项触及算术有效性或红线）

---

## §A 算术与产物完整性重算（逐位复现）

- **r1**：Σbytes×reps=91,965,440B×200 ÷ Σwall 842.8996µs×200 → 109.106040 GB/s、util **0.568261** → `WEIGHT_STREAM_SUB_ROOFLINE`；per_step=**12,012.519µs** ≤ G_ub 四常数 **4/4 pass**。**r2**：Σwall 766.0417µs → 120.052781 GB/s、util **0.625275** → `WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED`；per_step=**10,184.156µs** 4/4 pass。逐 family `gb_s_wall`/`bytes_per_call`（=权重+bias 2B/entry）/`util_vs_spec` 全部重算逐位一致；sanity 合计 **8/8 pass**（+smoke 4/4，描述性）。`fp_fusion=0`、`finite_guard=true`、`isolated_not_in_situ=true`、`correctness_rel_logits=N/A+理由`、`spec_note` 五字段 3/3 在案 ✓。
- **smoke 正确排除**：`smoke:true`、单 family N=20、`memcpy_d2d_reference:null`（smoke 跳过 ✓）、其 FAR_OFF 标签仅验路径、不入任何聚合 ✓。
- **RM 3/3 配对**：START/END 各带 pid + `exit=0`；时长 16.7s/7.1s/6.5s ≪ 10min；日志 60 行、Gate A 头与全部历史行保留（append-only ✓）。r1/r2 同窗背靠背（02:25:09-02:25:23 +08，n=2 非独立如实）。
- **冻结 22/22 = 0 mismatch（EA 独立全量重算）**：21 项（含 3GB+ checkpoint `295ECD66…`、E7 `5CB32741…`）+ 第 22 项 `e14_kernel_census.json` sha256 = `EEC5B7EDE4C9C37C75ECEA233B83170F0B2B87DF592653CB99D20A4F2E7B1B20` 与签署 §6 预登记逐字一致；4 个 microbench 归档文件亦逐一核对。E7/E13/E14/E15 产物与 opt3_* 产物零触碰 ✓。
- **G_ub 四常数对 census 原值重读**：73,982.63/75,902.84/84,891.48/76,706.26 → 脚本取整常数一致 ✓。finite guard 先验（`conversion_error.json` 315 tensors、max_abs 0.015554、同 checkpoint sha）复验 ✓。
- **mlp 反差对照表（PS §52.1.3 交付物，描述性不作裁定）**：mlp（gate_up+down）isolated µs/step = r1 5,935.2 / r2 4,702.5 → **A/step 的 2.91-4.10%**（A16=144,926.8-161,844.8µs，E15/EA opt3 §A）vs census mlp exec **42.5-45.2%**（GPU exec 份额，CUPTI 膨胀上界）——反差 ~10-15×，方向与 T7 §6 备忘一致。**700MB+65.5(wte)=765.33 vs floor 隐含 766.11MB/token（0.10%）"干净核对、不做等式宣称"措辞按签署 §5.3 落账** ✓（记录性：census 自身 `weight_mb_per_token`=730.6MB 与其 floor×192 隐含 766.1MB 差 4.9%，预存 E14 工件字段口径差、不触本轮任何量，建议随 E14 台账注记）。

## §B 分支落点裁定（问题 1）：**选项 A —— 双分支并报 + 端点跨越披露 + 不做单一强标签声明**

- 两 run 按预注册每 run 判定各自成立：r1 util 0.5683 → `WEIGHT_STREAM_SUB_ROOFLINE`、r2 0.6253 → `WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED`（端点 0.60 归强标签，测试钉死两侧 ✓）。**聚合级单一强标签不予声明**：两 run 跨 0.60 端点 ⇒ 结论在端点处 run 敏感（此句为**描述性披露**，非新增裁定分支——三分支无 inconclusive 注册支，选项 C 作裁定属无据造支，但其诚实语言必须写明）。
- **否决选项 B**：两 run 均值 util=0.5968 为**未预注册的事后聚合量变更**——签署 §1 "不得事后换加权迁移端点" + PS §52.2 "换加权迁移端点＝授权自动失效"；且其落点静默选中保守标签（0.5968<0.60 → SUB），属事后择利。
- **主因归因（EA 独立反事实重算）**：gate_up_proj 单族交换即消除跨越——r1 配 r2 的 gate_up wall → util 0.5996（<0.60）；r2 配 r1 的 gate_up wall → 0.5913（<0.60）。即端点跨越**完全**由 gate_up 0.547→0.914（wall/call 109.73→65.72µs，1.67× run 间漂移）驱动；漂移机制未定位（无 GPU 时钟/温度记录，按 E14 r3 先例如实登记）。其余 6/7 family 两 run 同支稳定：lm_head 0.955/0.957 与 qkv 0.815/0.751 两 run 均 MEMORY_BOUND、down/o_proj/gate_proj/gate_out 均 FAR_OFF——"大 family 达/近带宽、小 family 远离 roofline"的结构结论**两 run 稳健**（问题 3 成立，见 §D）。
- **稳定性披露双口径如实登记**：r1/r2 util 相对差 |Δ|/mean=**9.55%**（门内）但 |Δ|/r1=**10.03%**（名义超 10%）——"差异<10%"的成立与否取决于未钉死的分母约定，两口径并列披露；任一口径均为描述性（签署 §3：超差如实标注、不中止、不重跑凑数）——执行侧未重跑 ✓、两 run 均入账 ✓。

## §C 份额反差表述裁定（问题 2）：**方向成立、标签须更正后落账**

- 提议句中 "E14 GEMV/GEMM 家族 **span** 占 75-78%" **标签错误**：75.0-77.6%（EA 重算 0.7495-0.7761）是该家族占 **GPU kernel exec 总和的 exec 份额**（CUPTI 膨胀上界口径），非 span 份额；家族 span 份额为 ~44-47%（mlp 13.0-13.6 + qkv 14.7-15.9 + o/gate 16.5-17.8，E14/E13 台账口径）。
- **钉死表述**："isolated 热循环下 GEMV/GEMM 家族真实执行 ≈ **A/step 的 6.3-8.3%**（r1 7.42-8.29%、r2 6.29-7.03%，两 run 稳健），远小于同族 in-situ exec 读数（GPU exec 的 75.0-77.6%，折合 A/step 的 ~36-41%、即 56.0-65.9ms/step 膨胀上界）——**佐证（非证明）** in-situ exec/span 读数被非执行因素（CUPTI 逐核膨胀 + launch 交错/冷效应）主导"。红线保持：isolated 为暖缓存、无交错的**乐观下界**性质，isolated ≠ in-situ，in-situ 占比仍以 E14 census 为结构证据；与 E15 的 A/step > 1.86×G_ub 联合裁定同向自洽（isolated 10.2-12.0ms ≈ G_ub 的 12-16%，即 census 膨胀上界对同族真实执行放大约 5-6×）。

## §D 大小 family 分层（问题 3）：**成立、两 run 稳健**

lm_head 65.5MB→0.955/0.957、gate_up r2 11.5MB→0.914、qkv 6.4MB→0.815/0.751 达/近带宽；小 family 纯字节时间仅 1.4-3.8µs（89.5-192GB/s 口径）而 wall/call 24-50µs——固定 host dispatch/launch 开销主导；且 isolated 小 family 属 host-bound（签署 §4.1 预注册的"队列浅、保守 wall"情形），其 FAR_OFF 为签署 §1 预期噪声、仅描述性。中档 down 0.218/0.231、o_proj 0.099/0.104 介于两者。与 E14 小核链图景（336/step、median 9-12µs、exec≪span）同向；机制口径差异（isolated 为 host dispatch 吞吐、in-situ 为 launch 间隙）如实披露。

## §E memcpy 分母口径裁定（问题 4）：**spec 分母不变；"真实带宽上限≈89.5GB/s"为口径错误，否决**

- **预注册分母 192GB/s spec 不变**（PS §52.2：换分母＝授权自动失效）；memcpy 仅经验参考、不作 spec 替代（note 字段在案）✓。
- 89.42/89.48GB/s 是 **D2D 拷贝载荷率（bytes-copied/s）**，DRAM 总流量 2×（一读一写）= **178.8/179.0GB/s ≈ spec 的 93%**（签署 §4.3 已钉死该口径）。故：①"实测仅达 spec ~47%"只在载荷口径下为真，落账必须双口径并列；②**"真实带宽上限 ≈89.5GB/s ⇒ aggregate 1.22-1.40× 超上限、不可能"的推断不成立**——把单向读吞吐除以双向拷贝载荷率是口径错误（EA 复算实际为 1.219-1.342×，且该比值无意义）；③以 2× 流量为描述性参考时 aggregate 落 0.610/0.671——仍在端点邻域，**强化端点敏感性而非消除**。
- **成立且钉死的表述**："lm_head（183.4/183.8GB/s）与 gate_up r2（175.5）的有效单向读吞吐已达 D2D 拷贝隐含总 DRAM 流量率（~179GB/s）同量级（0.98-1.03×）、qkv r2（144.2）达其 ~81%——大 GEMV 运行于设备**可实现读带宽近上限**"；copy ≠ GEMV（双向 vs 单向读+少量激活写、无计算），故只作描述性同量级表述，**不得写"已证实触及带宽上限"**。经验证据显示 spec 仅温和偏松（可实现总流量 ~179-184 ≈ spec 的 93-96%），非"过松 47%"。

## §F 红线、CA 非阻塞处置与流程发现（问题 5/6）

- **红线全保持**：isolated≠in-situ（3/3 JSON 声明）✓；无 bootstrap/CI 字段 ✓；无 speedup/门槛翻转宣称（verdict 仅回答带宽利用率分支）✓；单模型（唯一 checkpoint sha `295ecd66`）/单 GPU ✓；spec 未实测注记 ✓；192GB/s 口径如上 ✓。
- **CA 非阻塞 4 项处置核验**：①队列深度披露（~4,800 pending 良性背压，账面披露）✓；②finite guard 先验（315 tensors 复验 + 3 run finite_guard=true）✓；③memcpy 有效值口径 → §E 钉死表述 ✓；④**拒覆盖复跑验证未留痕 ← 唯一处置缺口**：RM 日志无第 4 对、`opt4_*.err.log` 全空（无 "refusing to overwrite" 痕迹）、无任何 .md 记录。处置 = **披露级、不翻转裁定**（三 run_id 唯一、全部新文件零覆盖、拒覆盖代码路径 L193-194 经 CA diff 行级核验在案），但签署 §4.4 钉死的 "smoke 后重复 --run-id 复跑验证" 未兑现须如实落账，交 DA/Plan 登记为流程偏离。
- **流程签认缺口第二项**：闭环第 6 环 **EA smoke 复审签（`ea_opt4_smoke.md`）未见落盘**——本审计已实质复核 smoke 产物全部门槛（exit=0 直捕、stdout JSON 可解析、wall finite、smoke:true 不入聚合、memcpy=null 跳过），内容层面无缺陷；签认缺失由 DA/Plan 落账时补正说明，不得追溯性伪造签署。
- **账面披露（沿签署非阻塞提示）**：baseline_commit 无 git_dirty 字段（OPT-3 同款，运行时 untracked 脚本属预期）；GPU 时钟/温度态未记录（E14 r3 先例）；`opt4_*` 字段未入 `DATA_CONTRACT_FIELDS.md`（落账时 DA/Plan 执行，非本轮违规）。
- **永久边界（问题 6）：全部不变**——算子 1.809× 与模型 1.03×（1.032653×/1.026383×）并列；系统 FAIL/NO-GO；Stage7 `BLOCKED_BY_ENV`、Stage8 `CLOSED_NO_GO`；E2/E8 16 行 `PRE_GENERATED_FROZEN_UNUSED`；质量非劣未证、LAMBADA/RULER EM 未评测；已读全文=6。**OPT-4 任一分支落点（含 r2 `WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED`）均不得用于翻转上述任何一项**（PS §52.1.4 逐字保持）。

## 与 E13/E14/E15 一致性判定：**自洽同向，零冲突**

E14 G_ub/家族份额原值重读一致 ✓；E15 A/step（144,926.8-161,844.8µs）作分母引用一致 ✓；isolated 6.3-8.3% ≪ in-situ 同族 exec 36-41%（膨胀上界）佐证 E14「exec/span 读数被非执行因素主导」与 E13「stage span 由 host 节奏主导」；与 E15 联合裁定（A/step > 1.86×G_ub，launch-bound）方向相容。唯一"张力"来自把 E14 的 75-78%（exec-of-GPU-exec）误读为时间占比——§C 已按正确口径更正，E14 原裁定不受影响。

**EA 终裁：`OPT4_VERDICT_STAND`** — 两 run 算术逐位可重算复现、sanity 8/8、冻结 22/22、RM 3 对 append-only、25 测试独立复跑通过、红线与永久边界全保持。分支处置 = 双分支并报（r1 SUB_ROOFLINE / r2 MEMORY_BOUND_CONFIRMED）+ 端点跨越披露 + 不做单一强标签（主因 gate_up 1.67× run 漂移，反事实证其充分）；分母口径 = spec 不变、memcpy 双口径披露、"89.5 为真实上限/超上限不可能"的推断否决；4 项披露（拒覆盖复跑未留痕、EA smoke 复审签缺失、<10% 双口径 9.55%/10.03%、时钟温度未记录）均为流程/描述性，无一项触及算术有效性。DA/Plan 落 E16 + PAPER_DRAFT v0.5 时按 §B/§C/§E 钉死措辞引用，两流程缺口先补正说明。

报告路径：`reviews/ea_opt4_results.md`（本文件，本次审计唯一写入）。
