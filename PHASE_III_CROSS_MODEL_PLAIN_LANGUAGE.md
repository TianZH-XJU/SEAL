# Phase III 人话版：跨模型 runtime 到底要证明什么

**日期**: 2026-12-09  
**基准**: `TianZH-XJU/SEAL` main / `v1.9` at `ba7ef977…`  
**状态**: GDN-340M WP0–WP5 已完成（v6，五角色 SIGN）；WP6 全矩阵与 Kestrel WP7 进行中；未改 v1.9 论文。

---

## 一句话

P6 v5 已经在 **E4 一个 checkpoint** 上证明：固定状态 arena + fused short-conv + CUDA Graph 能把 decode TPOT 做到 **4.774× [4.603, 4.940]**，并且 50/50 correctness、5/5 full-state 都过。

Phase III 要回答的是：**同一套 runtime，能不能在另一个真实 checkpoint（GDN-340M，然后 Kestrel）上跑通，并且仍然有系统级收益？**

不是把 4.774× 再做大，也不是说“所有 linear-attention 模型都适用”。

---

## 现在到底证明了什么

### 已经成立

- E4 / RTX 3050 Ti / batch=1 / BF16 / 16-token decode；
- graph+fused-conv vs two-pass：**4.774× [4.603, 4.940]**；
- graph 层单独：4.336×；
- conv 层单独：1.058×；
- fused-only：1.041×，本身没过 1.2× gate；
- Graph vs 自己的 fused-conv eager：50/50 token、state 摘要、首步 logits 一致；
- 5 个 seed 在 step 1/2/4/8/16 的 full logits 和 24 层完整 S/conv_hist：SHA 一致、rel-L2 0；
- 论文已按 v5 写，五角色签完。

### 还没有成立

- 另一个真实 checkpoint 上的 Graph+runtime；
- 跨模型四臂公平比较；
- cold-start / 长上下文 / 长生成；
- Graph capture 的摊销和 break-even；
- Kestrel 复现；
- 跨模型 `SYSTEM_GATE_SUPPORTED`。

---

## 为什么不能直接说“跨模型也成立”

E4 的 geometry 和 GDN-340M 不一样：

| | E4 | GDN-340M |
|---|---|---|
| head_dim | 128 | **256** |
| heads | 8 | 4 |
| qkv width | 3136 | 3072 |
| state per layer | 小 | **1 MiB 量级** |
| layers | 24 | 24 |

D=256 会带来三个实际问题：

1. **state arena 尺寸变了**：K=V=256，每层 S 是 `[1,4,1,256,256]`，四个 arena 约 96 MiB（只是估算）。
2. **prefill 的 shared memory 超了**：现有 D=256 chunk prefill 约需 132,612 B，SM86 每 block 只有约 99 KiB / 101,376 B，不能假设能跑。
3. **adapter 路径不是 P6 的 arena 路径**：现在有动态 token tensor、dict/list state rebinding、history clone，Graph 不能直接 capture。

所以必须真正移植，而不是拿 synthetic width probe 代替。

---

## 为什么先选 GDN-340M

- 它是真实 checkpoint，不是合成形状；
- H=4 / D=256 / E=1 / conv_size=4 / qkv=3072，正好是 P4/P6 路径的自然 D=256 目标；
- 比 Kestrel 少一层 tied embedding 的干扰；
- 1.3B 的 `use_short_conv=false`，不是同一个优化结构，先不混进来。

顺序：**GDN-340M → Kestrel**。1.3B 暂不做主线。

---

## 最容易踩的坑：四个 arm 的 prefill 初始状态可能不一样

这是 Phase III 最重要的公平性问题。

当前 D=256 的 prefill 在 shared memory 不够时会走 stepwise fallback，而 fallback 使用当前 session 的 `decode_mode` 做 recurrent update。结果可能是：

- two-pass session 的初始 state；
- fused session 的初始 state；
- 两者不是同一份。

后面 decode 计时再稳，四臂比较也不是从同一个状态开始。

### 正确做法

1. 每个 prompt 只做 **一次 canonical prefill**；
2. 用同一个实现、同一个精度；
3. 得到最终的 logits、每层 S、conv_hist；
4. 把这份 state **复制到四个独立 arena**；
5. 验证四个 arm 的初始 state hash 完全一致；
6. 再开始 decode 计时。

第一版建议直接用 **共享的 stepwise FP32 reference prefill**。它慢，但 prefill 可以单独计时，不影响 steady-state decode TPOT 的公平性。chunk prefill 以后作为独立优化再研究。

---

## D=256 的 shared memory 问题

现有 D=256 chunk prefill 约需 **132,612 B** shared memory，SM86 上限约 **101,376 B**。这不是“打开动态 shared memory”就能解决的，是硬件上限。

所以第一版：

- 用 stepwise prefill 跑通；
- 不假设 chunk kernel 一定能跑；
- 后续再把 `chunk_size=32/16` 当独立 prefill 优化，单独审计。

---

## 需要改的三件事

### 1. 固定地址 state arena

用现有 `StaticStateArena`，但按真实模型推导：

```
n_layers=24, B=1, H=4, E=1, K=256, V=256, C=3072, conv_size=4
```

S 用 FP32；conv_hist 的 dtype 要和 convolution 路径完全一致。所有更新必须 in-place，不能 `st.update` / `clone()` 重新绑定。

### 2. 固定输入 buffer

现在 `decode_one(token_id)` 每步用 Python int 新建 CUDA tensor。Graph 要求地址固定。

改成：

- 预分配一个 device `[1,1]` token buffer；
- 每步 argmax 在 device 上算；
- 用 device-to-device `copy_` 更新下一步输入；
- 计时区间外再取 Python token ID 做日志。

### 3. state 原地更新

把 `torch.cat`、history clone、dict rebinding 从 captured 路径里拿掉；capture 前后检查 `data_ptr()` 不变。

---

## 四个 arm 还是同一套

| Arm | Recurrent | Conv | Runtime |
|---|---|---|---|
| A0 | two-pass | Torch chain | eager |
| A1 | fused | Torch chain | eager |
| A2 | fused | fused conv | eager |
| A3 | fused | fused conv | CUDA Graph |

FLA/reference 只做语义 oracle，不混进四臂 speedup 分母。

---

## 分阶段做什么

### WP0：冻结 geometry

不跑长 GPU。固定 checkpoint SHA、config、tokenizer、权重映射、环境。用真实模块推导 H/E/K/V/C，不能 hardcode 128。

### WP1：canonical prefill

一个共享 prefill，产生同一份初始 state；和 reference 对 logits、24 层 S、conv_hist。四臂初始 state hash 一致才继续。

### WP2：D=256 arena + 固定输入

实现 in-place state、静态 token buffer、地址稳定检查、一层 decode correctness。

### WP3：Graph smoke + 多步 correctness

先单步 capture/replay，再 200 步 finite；跑 C0–C5；5 个 seed 在 step 1/2/4/8/16 做 full-state。Graph 只和 fused-conv eager 比，不和 two-pass 比 correctness。

### WP4：5-seed smoke + 10-seed pilot

四臂全流程试跑，检查 prompt 对齐、arm order、显存、日志、exit code。Pilot 不并入最终统计。

### WP5：GDN-340M 50-seed confirmatory

新 50 seeds，L=128，N=16，四臂随机顺序。CI lower >1.2 + correctness + full-state 才算 `SYSTEM_GATE_SUPPORTED`。

### WP6：full request + amortization

分别报：

1. warm steady-state decode；
2. warm request（prefill + decode，graph 已建好）；
3. cold first request（含 capture/warmup）。

再算 break-even：生成多少 token 才能抵消 capture 成本。

### WP7：Kestrel 复现

独立 checkpoint、tied embedding、独立 seeds、完整重复。两个真实 checkpoint 都过，才能说“同架构家族内两个 D=256 checkpoint 的 runtime 迁移证据”。

---

## 成功 / 失败怎么解读

- **CI lower > 1.2 + correctness + full-state**：`SYSTEM_GATE_SUPPORTED`。
- **CI upper < 1.2**：诚实的 negative，仍然是 valid runtime-port 结果。
- **CI 跨 1.2**：`INCONCLUSIVE`，不能临时加 seed 刷到显著；只能新预注册确认。

如果 GDN-340M 只过了 correctness、没过 1.2×，这依然有价值，只是不能写 system gate supported。

---

## 不要说什么

- 不要说“4.774× 跨模型复现”；
- 不要把 steady-state TPOT 说成 cold-start 加速；
- 不要把 graph 层收益和 conv 层收益混成一个数；
- 不要把 Phase I 1.809× / model 1.03× 和 P6 4.774× 相乘；
- 不要用 synthetic width probe 代替真实 checkpoint；
- 不要说“所有 linear-attention 模型都适用”。

---

## 下一步

先做 **WP0–WP1 的 code/design review**：

1. 冻结 GDN-340M checkpoint/config/mapping；
2. 写 canonical prefill，验证四臂初始 state 完全一致；
3. 再移植 arena 和 fixed input；
4. 先跑 correctness smoke，不要直接开 50-seed 大实验。

一句话：**Phase III 的第一关不是性能，是“四个 arm 是否从同一个 state 出发”。**
