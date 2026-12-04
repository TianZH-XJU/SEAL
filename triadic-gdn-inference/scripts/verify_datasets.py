"""Post-download verification: every manifest entry with a path must match disk."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "triadic-gdn-inference"
MANIFEST = BASE / "results" / "manifests" / "dataset_manifest.json"


def walk(obj):
    if isinstance(obj, dict):
        if "path" in obj and "sha256" in obj and "bytes" in obj:
            yield obj
        for v in obj.values():
            yield from walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v)


def main() -> None:
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = list(walk(m))
    failures = []
    for rec in entries:
        p = BASE / rec["path"]
        if not p.exists():
            failures.append(f"missing {rec['path']}")
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != rec["sha256"] or p.stat().st_size != rec["bytes"]:
            failures.append(f"mismatch {rec['path']}: {h[:12]}/{p.stat().st_size} "
                            f"vs {rec['sha256'][:12]}/{rec['bytes']}")
    print(json.dumps({"checked": len(entries), "failures": failures,
                      "total_bytes_manifest": m["total_bytes"],
                      "within_5GB": m["within_5GB"],
                      "dataset_keys": sorted(m["datasets"])}, indent=2))
    if failures or not m["within_5GB"] or len(entries) < 15:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
