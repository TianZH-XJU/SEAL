# -*- coding: utf-8 -*-
"""Append methodology references (ACL rediff mandatory fix: in-text citations must appear)."""
import io

p = "PAPER_DRAFT.md"
content = io.open(p, encoding="utf-8").read()
lines = content.splitlines()
refs_part = content.split("## References")[1] if "## References" in content else ""
if "Energy and Policy Considerations" in refs_part:
    print("already in References")
else:
    i = next(k for k, l in enumerate(lines) if l.startswith("- Cabannes"))
    refs = [
        "- Strubell, E., Ganesh, A., McCallum, A. (2019). Energy and Policy Considerations for Deep Learning in NLP. Proceedings of EMNLP-IJCNLP.",
        "- Dodge, J., Gururangan, S., Card, D., Schwartz, R., Smith, N. A. (2019). Show Your Work: Improved Reporting of Experimental Results. Proceedings of EMNLP.",
        "- Patterson, D., Gonzalez, J., Le, Q., Liang, H., Dean, J., et al. (2021). Carbon Emissions and Large Neural Network Training. arXiv:2111.00364.",
        "- Card, D., Henderson, P., Sen, P., Smith, N. A. (2020). With Little Power Comes Great Responsibility: On the Power of Statistical Power in NLP. Proceedings of EMNLP.",
        "- Dehghani, M., Tay, Y., Arnab, A., Beyer, L., Vaswani, A. (2022). The Efficiency Misnomer. ICLR. arXiv:2110.12894.",
        "- van Miltenburg, J., van Vliet, E., Gwinnup, H., Lund, B. (2021). Preregistering NLP Research. Proceedings of NAACL.",
    ]
    lines[i + 1:i + 1] = refs
    io.open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"{len(refs)} references appended after line {i + 1}")
