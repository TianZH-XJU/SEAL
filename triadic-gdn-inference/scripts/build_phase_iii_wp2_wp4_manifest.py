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
    arts = [
        latest("gdn340m_arena_smoke_*.json"),
        latest("gdn340m_full_state_*.json"),
        latest("gdn340m_pilot_10seed_*.json"),
    ]
    scripts = {
        "gdn340m_arena.py": ROOT / "triadic-gdn-inference/src/models/gdn340m_arena.py",
        "p8_gdn340m_arena_smoke.py": ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_arena_smoke.py",
        "p8_gdn340m_full_state.py": ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_full_state.py",
        "p8_gdn340m_four_arm.py": ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py",
    }
    entries = []
    for p, kind in [(a, "artifact") for a in arts] + [(v, "script") for v in scripts.values()]:
        entries.append({"path": str(p.relative_to(ROOT)).replace("\\", "/"),
                        "sha256": sha(p), "bytes": p.stat().st_size,
                        "status": "current", "kind": kind})
    prov = {
        "schema": "phase_iii_gdn340m_wp2_wp4_provenance_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "ckpt": "triadic-gdn-inference/checkpoints/gdn340m/model.safetensors",
        "ckpt_sha256": sha(ROOT / "triadic-gdn-inference/checkpoints/gdn340m/model.safetensors"),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory // (1024 ** 2),
        "torch": torch.__version__, "triton": triton.__version__,
        "scripts": {k: sha(v) for k, v in scripts.items()},
        "artifacts": {e["path"]: e["sha256"] for e in entries},
    }
    pp = MAN / "phase_iii_gdn340m_wp2_wp4_provenance.json"
    pp.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    entries.append({"path": str(pp.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": sha(pp), "bytes": pp.stat().st_size,
                    "status": "current", "kind": "provenance"})
    man = {"schema": "phase_iii_gdn340m_wp2_wp4_manifest_v1",
           "created_utc": datetime.now(timezone.utc).isoformat(),
           "n_entries": len(entries), "entries": entries}
    mp = MAN / "phase_iii_gdn340m_wp2_wp4_manifest.json"
    mp.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(json.dumps({"artifacts": [a.name for a in arts], "n_entries": len(entries)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
