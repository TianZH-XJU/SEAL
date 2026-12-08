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


def _canon(p: Path) -> bytes:
    b = p.read_bytes()
    if p.suffix.lower() in {".py", ".json", ".md", ".txt", ".sha256", ".log"}:
        b = b.replace(b"\r\n", b"\n")
    return b


def sha(p: Path) -> str:
    return hashlib.sha256(_canon(p)).hexdigest()


def wt_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def latest(prefix: str) -> Path:
    files = sorted(RES.glob(prefix))
    if not files:
        raise SystemExit(f"missing {prefix}")
    return files[-1]


def main() -> int:
    wp0 = latest("gdn340m_wp0_geometry_*.json")
    wp1 = latest("gdn340m_canonical_prefill_*.json")
    oracle = latest("gdn340m_oracle_parity_*.json")
    pytest_log = RES / "gdn340m_wp0_pytest.log"
    protocol = ROOT / "PHASE_III_GDN340M_PROTOCOL.md"
    protocol_sha = ROOT / "PHASE_III_GDN340M_PROTOCOL.md.sha256"
    scripts = {
        "p8_gdn340m_wp0_geometry.py": ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_wp0_geometry.py",
        "p8_gdn340m_canonical_prefill.py": ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_canonical_prefill.py",
        "p8_gdn340m_oracle_parity.py": ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_oracle_parity.py",
    }
    entries = []
    for p, kind in [(wp0, "wp0_geometry"), (wp1, "wp1_canonical_prefill"),
                    (oracle, "wp1_oracle_parity"), (pytest_log, "wp0_pytest"),
                    (protocol, "protocol"), (protocol_sha, "protocol_freeze"),
                    *[(v, "script") for v in scripts.values()]]:
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        e = {"path": rel, "sha256": sha(p), "bytes": p.stat().st_size,
             "status": "current", "kind": kind}
        w = wt_sha(p)
        if w != e["sha256"]:
            e["worktree_sha256"] = w
        entries.append(e)
    prov = {
        "schema": "phase_iii_gdn340m_wp01_provenance_v3",
        "hash_mode": "canonical LF-normalized text bytes; worktree_sha256 records CRLF where different",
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
    pp = MAN / "phase_iii_gdn340m_wp01_provenance_v3.json"
    pp.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    entries.append({"path": str(pp.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": sha(pp), "bytes": pp.stat().st_size,
                    "status": "current", "kind": "provenance"})
    man = {"schema": "phase_iii_gdn340m_wp01_manifest_v3",
           "hash_mode": "canonical LF-normalized text bytes; worktree_sha256 is CRLF where different",
           "created_utc": datetime.now(timezone.utc).isoformat(),
           "n_entries": len(entries), "entries": entries}
    mp = MAN / "phase_iii_gdn340m_wp01_manifest_v3.json"
    mp.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(json.dumps({"wp1": wp1.name, "oracle": oracle.name, "n_entries": len(entries)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
