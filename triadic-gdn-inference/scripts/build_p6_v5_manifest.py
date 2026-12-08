"""Build P6 v5 manifest, provenance, and gate derivation from completed artifacts."""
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


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def latest(prefix: str) -> Path:
    files = sorted(RES.glob(prefix))
    if not files:
        raise SystemExit(f"no {prefix} under {RES}")
    return files[-1]


def main() -> int:
    full = latest("p6_full_v5_*.json")
    state = latest("p6_full_state_v5_*.json")
    v = json.loads(full.read_text(encoding="utf-8"))
    s = json.loads(state.read_text(encoding="utf-8"))
    protocol = ROOT / "PHASE_II_P6_V5_PROTOCOL.md"
    script = ROOT / "triadic-gdn-inference/scripts/p6_end_to_end_system.py"
    state_script = ROOT / "triadic-gdn-inference/scripts/p6_full_state_correctness.py"
    ckpt = ROOT / "triadic-gdn-inference/checkpoints/original/model.safetensors"
    run_id = full.stem.replace("p6_full_v5_", "")

    g = v["aggregate"]
    primary = g["decode_tpot_ratio_vs_baseline"]["graph_fused_conv"]
    correctness = bool(g.get("correctness_gate_graph_vs_eager"))
    full_state = bool(s.get("summary", {}).get("all_pass"))
    gate = bool(primary["ci_lower"] > 1.2 and correctness and full_state)
    gate_doc = {
        "schema": "p6_gate_derivation_v5",
        "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha(protocol),
        "seeds": v["metadata"]["seeds"],
        "n_seeds": v["n_seeds_completed"],
        "prompt_protocol": v["metadata"].get("prompt_protocol"),
        "prefill_tokens": v["metadata"].get("prefill_tokens"),
        "primary_arm": "graph_fused_conv",
        "baseline_arm": "baseline_two_pass",
        "decode_tpot": primary,
        "correctness_gate_graph_vs_eager": correctness,
        "full_state_gate": full_state,
        "full_state_summary": s.get("summary"),
        "gate_rule": "CI lower > 1.2 AND correctness gate AND full-state gate",
        "verdict": "SYSTEM_GATE_SUPPORTED" if gate else "SYSTEM_GATE_NOT_SUPPORTED",
    }
    gd_path = RES / f"p6_gate_derivation_v5_{run_id}.json"
    gd_path.write_text(json.dumps(gate_doc, indent=2), encoding="utf-8")

    entries = []
    for p, status, kind in [
        (full, "current", "run"),
        (state, "current", "full_state"),
        (gd_path, "current", "gate_derivation"),
        (protocol, "current", "protocol"),
        (script, "current", "script"),
        (state_script, "current", "script"),
    ]:
        entries.append({
            "path": str(p.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha(p),
            "bytes": p.stat().st_size,
            "status": status,
            "kind": kind,
        })
    manifest = {
        "schema": "p6_v5_manifest_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_entries": len(entries),
        "entries": entries,
    }
    MAN.mkdir(parents=True, exist_ok=True)
    (MAN / "p6_v5_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    prov = {
        "schema": "p6_v5_provenance_v1",
        "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "ckpt": str(ckpt),
        "ckpt_sha256": sha(ckpt),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory // (1024 ** 2),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "protocol": {"path": str(protocol.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(protocol)},
        "scripts": {
            "p6_end_to_end_system.py": sha(script),
            "p6_full_state_correctness.py": sha(state_script),
        },
        "artifacts": {e["path"]: e["sha256"] for e in entries},
    }
    (MAN / "p6_v5_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(json.dumps({"run_id": run_id, "gate": gate_doc["verdict"],
                      "ci_lower": primary["ci_lower"], "full_state": full_state}, indent=2))
    return 0 if gate else 1


if __name__ == "__main__":
    sys.exit(main())
