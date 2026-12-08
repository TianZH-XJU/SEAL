"""Build P6 v5 manifest/provenance v2 (reproducible packaging).

Includes the pinned gate generator and protocol sidecar, records run/build heads,
and emits all 10 entries deterministically from the committed artifacts.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import triton

ROOT = Path(r"D:\experiment-tzh")
RES = ROOT / "triadic-gdn-inference/results/phase_ii/p6_end_to_end"
MAN = ROOT / "triadic-gdn-inference/results/manifests"


def _canonical_bytes(p: Path) -> bytes:
    b = p.read_bytes()
    if p.suffix.lower() in {".py", ".json", ".md", ".txt", ".sha256"}:
        b = b.replace(b"\r\n", b"\n")
    return b


def sha(p: Path) -> str:
    return hashlib.sha256(_canonical_bytes(p)).hexdigest()


def wt_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    full = RES / "p6_full_v5_20261208_224416.json"
    state = RES / "p6_full_state_v5_20261208_224939.json"
    gate = RES / "p6_gate_derivation_v5_20261208_224416_pinned.json"
    protocol = ROOT / "PHASE_II_P6_V5_PROTOCOL.md"
    protocol_sha = ROOT / "PHASE_II_P6_V5_PROTOCOL.md.sha256"
    scripts = {
        "p6_end_to_end_system.py": ROOT / "triadic-gdn-inference/scripts/p6_end_to_end_system.py",
        "p6_full_state_correctness.py": ROOT / "triadic-gdn-inference/scripts/p6_full_state_correctness.py",
        "p6_gate_derivation.py": ROOT / "triadic-gdn-inference/scripts/p6_gate_derivation.py",
        "build_p6_v5_manifest_v2.py": ROOT / "triadic-gdn-inference/scripts/build_p6_v5_manifest_v2.py",
    }
    for p in [full, state, gate, protocol, protocol_sha, *scripts.values()]:
        if not p.exists():
            raise SystemExit(f"missing {p}")

    v = json.loads(full.read_text(encoding="utf-8"))
    run_id = v["run_id"]
    git_run = v["metadata"].get("git_head")
    git_build = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()

    artifacts = {
        str(full.relative_to(ROOT)).replace("\\", "/"): sha(full),
        str(state.relative_to(ROOT)).replace("\\", "/"): sha(state),
        str(gate.relative_to(ROOT)).replace("\\", "/"): sha(gate),
        str(protocol.relative_to(ROOT)).replace("\\", "/"): sha(protocol),
        str(protocol_sha.relative_to(ROOT)).replace("\\", "/"): sha(protocol_sha),
        **{str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in scripts.values()},
    }
    prov = {
        "schema": "p6_v5_provenance_v2",
        "hash_mode": "canonical LF-normalized text bytes; worktree_sha256 records the Windows CRLF form where different",
        "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_head_at_run": git_run,
        "git_head_at_build": git_build,
        "git_head_note": "v5 run used uncommitted v5 scripts; artifact code_sha256 and this manifest pin the exact bytes. git_head_at_run is the nearest tracked base.",
        "ckpt": "triadic-gdn-inference/checkpoints/original/model.safetensors",
        "ckpt_sha256": sha(ROOT / "triadic-gdn-inference/checkpoints/original/model.safetensors"),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory // (1024 ** 2),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "protocol": {"path": str(protocol.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(protocol)},
        "gate_generator": {"path": str(scripts["p6_gate_derivation.py"].relative_to(ROOT)).replace("\\", "/"), "sha256": sha(scripts["p6_gate_derivation.py"])},
        "scripts": {k: sha(p) for k, p in scripts.items()},
        "artifacts": artifacts,
    }
    prov_path = MAN / "p6_v5_provenance_v2.json"
    prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")

    entries = []
    for rel, h in artifacts.items():
        p = ROOT / rel
        entry = {"path": rel, "sha256": h, "bytes": p.stat().st_size, "status": "current"}
        w = wt_sha(p)
        if w != h:
            entry["worktree_sha256"] = w
        entries.append(entry)
    entries.append({"path": str(prov_path.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": sha(prov_path), "bytes": prov_path.stat().st_size, "status": "current",
                    "kind": "provenance"})
    manifest = {
        "schema": "p6_v5_manifest_v2",
        "hash_mode": "canonical LF-normalized text bytes; worktree_sha256 is the Windows CRLF form where different",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_entries": len(entries),
        "entries": entries,
    }
    man_path = MAN / "p6_v5_manifest_v2.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(man_path), "n_entries": len(entries),
                      "aux_gate": json.loads(gate.read_text(encoding="utf-8"))["verdict"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
