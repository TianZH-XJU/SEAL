# -*- coding: utf-8 -*-
"""CA gdn1300m weight-map 4 blocking conditions (idempotent)."""
import io

p = "triadic-gdn-inference/src/models/gdn1300m_weight_map.md"
s = io.open(p, encoding="utf-8").read()

# --- condition #1: gate_out shape (three spots: 2048 -> 1024) ---
n = s.count("(2048,128)")
s = s.replace("`(2048,128), (2048,) — present, **unread by G1 bridge** (T3)`",
              "`(1024,128), (1024,) — present, **unread by G1 bridge** (T3); "
              "shape = H·D=1024, NOT n_embd (CA spot-check corrected)`")
s = s.replace("(2048,128) / (2048,) — zero-init", "(1024,128) / (1024,) — zero-init")
s = s.replace("(2048,128) / (2048,)", "(1024,128) / (1024,)")
s = s.replace("`gate_out.weight` (2048,128) / `.bias` (2048,)",
              "`gate_out.weight` (1024,128) / `.bias` (1024,)")
print("gate_out spots left with 2048:", s.count("(2048,128)"))

# --- condition #2: T7 bypass mechanism statement ---
if "T7 BYPASS 机制（CA 条件 #2）" not in s:
    anchor = "## "
    # insert after the first heading block (top header) — put before section A
    idx = s.find("## A.")
    assert idx != -1, "section A not found"
    block = """
**T7 BYPASS 机制（CA 条件 #2，冻结件零编辑）**：`model.py:205` 的 `assert n_head*HEAD_DIM==n_embd` 位于 `GPT.__init__` 构造期。绕行 = **先以 n_head=8 构造 GPT（满足断言 8×256=2048），构造后逐层把 `attn.n_head` 与 `qkv_sizes` 重写为非方几何（4 头、q/k/v 1024、o_proj 1024→2048）**——断言只在构造期运行一次，运行期 forward 不再校验（三条执行路径残差加法已由 CA 逐行核过：`o_proj` 输出 H·D=1024→n_embd 与残差同维）。该胶水全部位于适配器侧（桥接层），third_party 零字节改动；实现时须以测试锁定（构造后 n_head/qkv_sizes 断言值 + 一次 forward 冒烟）。

"""
    s = s[:idx] + block + s[idx:]

# --- condition #4: CA-gated / frozen header ---
if "CA 审状态" not in s:
    header_end = s.find("\n", s.find("#"))
    add = ("\n> **CA 审状态（条件 #1–#4 已修）**：`audit/CA_gdn1300m_weight_map_review.md` "
           "PASS with conditions；本表 CA 门控，**冻结件（third_party/checkpoints）只读**，"
           "实现仅限适配器侧；gate_out 形状已按 CA 实测更正为 (1024,128)/(1024,)。\n")
    s = s[:header_end] + add + s[header_end:]

io.open(p, "w", encoding="utf-8").write(s)
print("md conditions #1/#2/#4 applied")

# --- condition #3: NLL swap-probe pre-registration in the plan ---
p2 = "G1B_COMMUNITY_PLAN.md"
s2 = io.open(p2, encoding="utf-8").read()
old = "- **NLL 门（同 G1-Q 口径）**"
if "swap-probe" not in s2 and old in s2:
    s2 = s2.replace(old, (
        "- **NLL 门（同 G1-Q 口径）+ swap-probe 预注册（CA 条件 #3）**：NLL>9.5 → 先执行 **一次** "
        "诊断性 swap-probe（T9 的 gate/up 顺序翻转）重测 NLL——**仅作根因判定**：flip 后 <9.5 → "
        "原判 '顺序错致 floor' 记录并在正确顺序下重新进入门评估；flip 后仍 >9.5 → 维持 `ABORT_FLOOR`。"
        "probe 结果与原门结果**双双落盘披露**，禁止借 probe 挑选可发表结果。**原门规则**：", 1))
    io.open(p2, "w", encoding="utf-8").write(s2)
    print("plan swap-probe added")
else:
    print("plan swap-probe present or anchor missing:", "swap-probe" in s2)
