# acl-zh — 中文 ACL 稿（StateArena）

本目录是 StateArena 论文的中文稿工作区，用于 ACL/EMNLP/NAACL/EACL 文风与故事线打磨。英文稿在 `paper-new/`，ACL 提交包在 `submission/`。

## 当前版本

- `paper-zh.html`：当前 v4 源文件（完整 HTML，含 4 张表、图 1、36 条参考文献）。
- `paper-zh.pdf`：Chrome headless 从 `paper-zh.html` 生成的 A4 单栏 PDF（v4，9 页，SHA256 `E33FDC5B49734ECC1382DC8AFA9761E89B500FB78010702D3EC3BD1E86292835`）。
- `paper-zh-v1.html`：v1 备份（7 页，37 refs），保留用于对比。
- `body-v4.html`：v4 正文片段（含 `[[cite-key]]` 占位符），由它生成 `paper-zh.html`。
- `ref_map.json`：BibTeX key → v1 参考文献编号映射；v4 已按首次引用重新编号，不再直接使用旧编号。

## 构建

```powershell
# 1) 由 body-v4.html + v1 的 <head>/refs 生成 paper-zh.html
python build_zh_v4.py

# 2) Chrome headless 生成 PDF
& "C:\Program Files\Google\Chrome\Application\chrome.exe" --headless --disable-gpu `
  --no-pdf-header-footer --print-to-pdf="paper-zh.pdf" `
  "file:///D:/experiment-tzh/acl-zh/paper-zh.html"
```

本机 MiKTeX 的 ctex/xelatex/pdflatex CJK 字体检查会挂起，因此中文 PDF 走 HTML + Chrome；英文 ACL 稿仍用 `submission/paper/main.tex`。

## 写作依据

- `research/ACL_100_WRITING_STYLE.md`：ACL 2025 / EMNLP 2025 / NAACL 2025 / EACL 2024 共 100 篇长文的摘要、引言、各章文风与故事线统计。
- `research/acl100/`：语料元数据、摘要+前 3 页文本、统计 JSON。PDF 与抽取文本仅用于内部文风分析，不随仓库分发。
- `audit_*.md`：v2 章节审核；`audit_v4_*.md`：v4 章节复核（真实性、文风、故事线、上下文连贯性）；`audit_final_*.md`：v7 全文事实与文风终审。

## 故事线（v4）

1. **场景**：batch=1 Gated DeltaNet 解码是长链、有状态执行；S/C 每词元被改写。
2. **已有工作只解决一半**：架构/内核/服务系统分别优化更新式、算子与调度，却默认状态可以每步重新分配。
3. **失效机制**：CUDA Graph 记录捕获时指针；Python 重绑 S/C 后，图仍读写旧缓冲。
4. **观察**：词元之间变化的是状态数值，不是形状/容量/所有权；据此定义状态所有权的四个决策。
5. **机制**：固定地址每层缓冲、常驻词元缓冲、原位更新、融合短卷积、捕获/回放。
6. **因果证据**：四臂共享同一固定地址运行时；A1/A2 只到 1.06×/1.13×，A2→A3 的图回放单独给出 2.328×/2.468×，总增益 2.621×/2.782×。
7. **边界**：仅解码、两个同家族 D=256 检查点、单张 4GB GPU、16 词元；质量非劣性未证明；探索性请求实验指出预填充是下一个瓶颈。

## 数字口径

- 主结果：GDN-340M 2.621× [2.594, 2.650]，Kestrel 2.782× [2.748, 2.817]，各 50 个配对种子。
- 四臂：A1 1.056/1.059，A2 1.126/1.127，A3/A2 2.328/2.468。
- 正确性：图路径 vs A2 50/50；全状态 5/5（600 S、600 C、25 logits）；200/200 健康行；峰值 1,658 MiB。
- 请求案例：1.007–1.386×；加回张量暂存后 1.007–1.349×；prefill 约 4.2/16.9–17.3/33.9–34.1 s。
- 不把 E4 4.774×、Phase I 1.809× 与 D=256 结果组合；不声称 all-linear-attention、跨架构或质量无损。
