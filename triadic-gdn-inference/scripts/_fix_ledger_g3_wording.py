# -*- coding: utf-8 -*-
"""Fix ledger G3 row wording conflicts (Plan condition)."""
import io

p = "SEAL_48H_LEDGER.md"
s = io.open(p, encoding="utf-8").read()

# row 163 (G3 口径联动 in §13): stale "G3 完成前"
s = s.replace(
    "| G3 口径联动 | G3 完成后 LAMBADA/RULER 状态改\"受控检查\"，仅\"受控检查通过/未见可测退化\"措辞，禁\"质量成功/等价/贡献成立\"；CI 含 0 不推出等价 |",
    "| G3 口径联动 | **G3 已完成（见 §13.3）：LAMBADA 地板平行、RULER 地板 → 仅可称\"受控检查未见可测差异，受地板效应限制不构成非劣性证据\"；禁\"质量成功/等价/无退化/受控检查通过\"式宣称；CI 含 0 不推出等价** |")

# row 164 (r2 数值/声明?) — find any "受控检查通过/未见可测退化" permission
s = s.replace(
    "仅\"受控检查通过/未见可测退化\"措辞",
    "仅\"受控检查未见可测差异（地板限制，非劣性未证）\"措辞")
s = s.replace(
    "禁\"质量成功/等价/贡献成立\"",
    "禁\"质量成功/等价/无退化/贡献成立\"")

io.open(p, "w", encoding="utf-8").write(s)
print("ledger wording updated")
