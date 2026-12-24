# acl-zh — 论文中文稿（内部资料）

本目录是 SOAR 论文中文稿的工作区，用于打磨故事线与文风、并与英文稿互相校对。
**中文稿不属于投稿材料**，NAACL 2027 SRW 提交的只有英文稿：

- 英文稿（唯一权威版本）：`submission/paper/main.tex` 与 `submission/paper/main.pdf`
- 本目录的中文稿只作内部参考

> 说明：本项目早期曾用名 "StateArena"，论文最终定名为 **SOAR**（State-Owned
> Autoregressive Runtime）。若在本目录其他文件里看到 "StateArena"，那是旧称。

## 当前版本

| 文件 | 说明 |
|------|------|
| `paper-zh.html` | 当前 v4 源文件（完整 HTML，含表格、图 1 与参考文献） |
| `paper-zh.pdf` | Chrome headless 从 `paper-zh.html` 生成的 A4 单栏 PDF，9 页，781,914 字节，SHA256 `E33FDC5B49734ECC1382DC8AFA9761E89B500FB78010702D3EC3BD1E86292835` |
| `body-v4.html` | v4 正文片段（含 `[[cite-key]]` 占位符），由它生成 `paper-zh.html` |
| `build_zh_v4.py` | 由 `body-v4.html` 生成 `paper-zh.html` 的构建脚本 |
| `ref_map.json` | BibTeX key → v1 参考文献编号映射：v4 已按首次引用重新编号，不再直接使用旧编号 |

历史版本（`paper-zh-v1.html`、`body-v2/v3.html`）与 v2–v7 的章节审核记录已归档到
`../../paper-history/zh-rewrite-ledger/`。

## 构建

```powershell
# 1) 由 body-v4.html + 头部/参考文献 生成 paper-zh.html
python build_zh_v4.py

# 2) Chrome headless 生成 PDF
& "C:\Program Files\Google\Chrome\Application\chrome.exe" --headless --disable-gpu `
  --no-pdf-header-footer --print-to-pdf="paper-zh.pdf" `
  "file:///<仓库绝对路径>/acl-zh/paper-zh.html"
```

本机 MiKTeX 的 ctex/xelatex/pdflatex CJK 字体检查会挂起，因此中文 PDF 走 HTML + Chrome；
英文稿仍用 `submission/paper/main.tex` 走 pdflatex。

## 数字口径

中文稿必须与英文稿一致，不得自行改写数字。当前口径：

- 主结果：Triadic GDN（383M）4.774× [4.603, 4.940]；GDN-340M 2.621× [2.594, 2.650]；
  Kestrel 2.782× [2.748, 2.817]，各 50 个配对种子。
- 四臂（相对 `baseline_two_pass`）：`fused_eager` 1.041×、`fused_conv_eager` 1.101×、
  `graph_fused_conv` 4.774×；图回放单独增量 4.336×。
- 算子层 1.809×（fused block_v=16/8 warps 对比 two_pass 8/4）只在算子层成立，
  在模型层只兑现 1.041×。
- 不得把 4.774×、2.621×、2.782×、1.809× 相互组合，也不得外推到 E4 / RTX 3050 Ti /
  batch=1 之外。

核对依据：`../../../submission/artifacts/TRACEABILITY_REPORT.md`。

## 写作依据

- `../research/ACL_100_WRITING_STYLE.md`：ACL 2025 / EMNLP 2025 / NAACL 2025 / EACL 2024
  共 100 篇长文的摘要、引言、各章文风与故事线统计。
- `../research/acl100/`：语料元数据与统计 JSON。PDF 与抽取文本仅用于内部文风分析，
  不随仓库分发。
