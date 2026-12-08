import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import triton

ROOT = Path(r"D:\experiment-tzh")
RES = ROOT / "triadic-gdn-inference/results/phase_iii"
MAN = ROOT / "triadic-gdn-inference/results/manifests"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def latest(prefix: str) -> Path:
    files = sorted(RES.glob(prefix))
    if not files:
        raise SystemExit(f"missing {prefix}")
    return files[-1]


def main() -> int:
    wp0 = latest("gdn340m_wp0_geometry_*.json")
    wp1 = latest("gdn340m_canonical_prefill_*.json")
    protocol = ROOT / "PHASE_III_GDN340M_PROTOCOL.md"
    scripts = {
        "p8_gdn340m_wp0_geometry.py": ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_wp0_geometry.py",
        "p8_gdn340m_canonical_prefill.py": ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_canonical_prefill.py",
    }
    entries = []
    for p, kind in [(wp0, "wp0_geometry"), (wp1, "wp1_canonical_prefill"),
                    (protocol, "protocol"), *[(v, "script") for v in scripts.values()]]:
        entries.append({"path": str(p.relative_to(ROOT)).replace("\\", "/"),
                        "sha256": sha(p), "bytes": p.stat().st_size,
                        "status": "current", "kind": kind})
    prov = {
        "schema": "phase_iii_gdn340m_wp01_provenance_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "ckpt": "triadic-gdn-inference/checkpoints/gdn340m/model.safetensors",
        "ckpt_sha256": sha(ROOT / "triadic-gdn-inference/checkpoints/gdn340m/model.safetensors"),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory // (1024 ** 2),
        "torch": torch.__version__, "triton": triton.__version__,
        "protocol": {"path": str(protocol.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(protocol)},
        "scripts": {k: sha(v) for k, v in scripts.items()},
        "artifacts": {e["path"]: e["sha256"] for e in entries},
    }
    prov_path = MAN / "phase_iii_gdn340m_wp01_provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    entries.append({"path": str(prov_path.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": sha(prov_path), "bytes": prov_path.stat().st_size,
                    "status": "current", "kind": "provenance"})
    manifest = {"schema": "phase_iii_gdn340m_wp01_manifest_v1",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "n_entries": len(entries), "entries": entries}
    man_path = MAN / "phase_iii_gdn340m_wp01_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"wp0": wp0.name, "wp1": wp1.name, "n_entries": len(entries)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
