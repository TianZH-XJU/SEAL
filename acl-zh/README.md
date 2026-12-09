# acl-zh：StateArena 中文版（审阅稿）

本目录是 `paper-new/main.tex` 的中文对应版本，按中文论文的常见表达重新组织，供作者审阅。英文稿与旧论文均未改动。

## 文件

| 文件 | 说明 |
|---|---|
| `paper-zh.html` | 中文稿源文件（可直接编辑） |
| `paper-zh.pdf` | 审阅用 PDF，7 页，A4 |
| `README.md` | 本说明 |

## 当前 PDF

- 页数：7 页
- 大小：554,249 B
- SHA256：`E66542284F232D57D46157487205E9412D01CB0C37CC2DB96481B6BAB4686B6C`
- 结构：摘要、关键词、1 引言、2 相关工作、3 方法、4 实验、5 结果与分析、6 结论、7 局限性、参考文献
- 引用：37 条编号参考文献
- 图 1：eager 状态生命周期与 StateArena 固定地址状态池的对照
- 表 1–4：检查点、四臂解码 TPOT、正确性/健康、探索性真实文本请求

## 与英文稿的对应关系

- 数字与英文稿一致：GDN-340M 2.621× [2.594, 2.650]；Kestrel 2.782× [2.748, 2.817]；A1/A2/A3 分解；50/50；full-state 5/5；峰值 1,658 MiB。
- E36 仍定位为 exploratory single-text request case study；报告值和加回 `tensor_ms` 的敏感性值均保留。
- 不使用 E4 4.774× 或 Phase I 1.809×，不做组合。
- Limitations 仅陈述局限，不加入新结果或新方法。

## 生成方式说明

本机 MiKTeX 的 CJK 字库在 `xelatex`/`pdflatex` 下会卡在字体检查，未能稳定生成中文 LaTeX PDF。为保证可审阅，当前中文版采用 HTML 排版，并用 Chrome headless 打印为 PDF；`paper-zh.html` 是可编辑源文件。若需要中文 LaTeX 源（`ctexart`），可在可用的 TeX 环境或 Overleaf 中转换，正文内容与数字不用改。

## 审阅重点

1. 中文叙述是否符合目标期刊/会议的表达习惯。
2. 6 个主章节的顺序与无 subsection 结构是否合适。
3. 图 1 与四张表的可读性、表注与正文解释。
4. E36 的措辞是否足够克制：单文本、每单元一次测量、无提示级 CI、`tensor_ms` 边界。
5. 是否需要把 `StateArena` 改成更正式的方法名，或调整标题。
6. 参考文献格式是否要改成 GB/T 7714 或中文期刊的编号格式。
