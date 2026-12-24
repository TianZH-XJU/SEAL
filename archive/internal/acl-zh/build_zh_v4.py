"""Build acl-zh/paper-zh.html from body-v4.html.

- Reuses the <head> (CSS) and reference <li> entries from paper-zh-v1.html.
- Assigns reference numbers by first citation order in body-v4.html.
- Drops uncited references (the v1 list had one orphan, fla2025).
- Sorts multi-key citations ascending.

Run from this directory: python build_zh_v4.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    old = (HERE / "paper-zh-v1.html").read_text(encoding="utf-8")
    body = (HERE / "body-v4.html").read_text(encoding="utf-8")
    head = old.split("<body>", 1)[0]
    ref_map = json.loads((HERE / "ref_map.json").read_text(encoding="utf-8"))
    refs_html = re.search(r'<ol class="refs">(.*?)</ol>', old, re.S).group(1)
    old_items = re.findall(r"<li>.*?</li>", refs_html, re.S)

    order: list[str] = []
    for match in re.finditer(r"\[\[([^\]]+)\]\]", body):
        for key in (part.strip() for part in match.group(1).split(",")):
            if key and key not in order:
                order.append(key)

    missing = [key for key in order if key not in ref_map]
    if missing:
        raise SystemExit(f"unknown citation keys: {missing}")

    numbers = {key: i + 1 for i, key in enumerate(order)}

    def replace_cite(match: re.Match[str]) -> str:
        keys = [part.strip() for part in match.group(1).split(",") if part.strip()]
        nums = sorted(numbers[key] for key in keys)
        return '<span class="cite">[' + ",".join(str(n) for n in nums) + "]</span>"

    body = re.sub(r"\[\[([^\]]+)\]\]", replace_cite, body)
    if "[[" in body:
        raise SystemExit("unresolved citation placeholder")

    refs = "\n".join(old_items[ref_map[key] - 1] for key in order)
    body = body.replace("<!--REFERENCES-->", refs)

    head = head.replace(
        "font-size: 10.8pt; line-height: 1.68;",
        "font-size: 10.5pt; line-height: 1.62;",
    )
    head = head.replace(
        ".refs { font-size: 8.8pt; line-height: 1.45; padding-left: 5mm; }",
        ".refs { font-size: 8.5pt; line-height: 1.36; padding-left: 5mm; }",
    )
    head = head.replace(
        ".refs li { margin-bottom: 1.1mm; text-align: justify; }",
        ".refs li { margin-bottom: 0.7mm; text-align: justify; }",
    )

    out = head + "<body>\n" + body + "\n</body>\n</html>"
    (HERE / "paper-zh.html").write_text(out, encoding="utf-8")
    print(f"wrote paper-zh.html with {len(order)} references")


if __name__ == "__main__":
    main()
