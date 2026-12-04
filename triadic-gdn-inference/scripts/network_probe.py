"""Stage 1: probe access to PyPI, Hugging Face and GitHub (Windows)."""
import time
import urllib.request

URLS = [
    "https://pypi.org/simple/flash-linear-attention/",
    "https://huggingface.co/OliverSieberling/triadic-gdn-e4-400m-64k/resolve/main/config.json",
    "https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/triadic_gdn/naive.py",
]
for url in URLS:
    t0 = time.time()
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            head = r.read(512)
            print(r.status, len(head), round(time.time() - t0, 2), url)
    except Exception as exc:
        print(type(exc).__name__, str(exc)[:120], round(time.time() - t0, 2), url)
