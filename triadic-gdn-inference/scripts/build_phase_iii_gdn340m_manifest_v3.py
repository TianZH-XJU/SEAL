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


def wt(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    current = [
        (RES / "gdn340m_wp0_geometry_v2_20261209_023628.json", "wp0_geometry"),
        (RES / "gdn340m_canonical_prefill_v3_20261209_023642.json", "wp1_canonical_prefill"),
        (RES / "gdn340m_oracle_parity_state_20261209_021055.json", "wp1_oracle_parity"),
        (RES / "gdn340m_wp0_pytest.log", "wp0_pytest"),
        (RES / "gdn340m_arena_smoke_aligned_20261209_015941.json", "wp2_smoke"),
        (RES / "gdn340m_graph_stress_20261209_015906.json", "wp3_stress"),
        (RES / "gdn340m_isolation_20261209_020949.json", "wp3_isolation"),
        (RES / "gdn340m_full_state_v4_20261209_024432.json", "wp3_full_state"),
        (RES / "gdn340m_confirmatory_v4_50seed_20261209_023746.json", "wp5_confirmatory"),
        (RES / "gdn340m_gate_v4b_20261209_024432.json", "wp5_gate"),
        (RES / "gdn340m_amortization_20261209_021844.json", "wp6_amortization"),
        (ROOT / "PHASE_III_GDN340M_PROTOCOL.md", "protocol_wp01"),
        (ROOT / "PHASE_III_GDN340M_PROTOCOL.md.sha256", "protocol_wp01_freeze"),
        (ROOT / "PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V4.md", "protocol_wp5_v4"),
        (ROOT / "PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V4.md.sha256", "protocol_wp5_v4_freeze"),
    ]
    scripts = [
        ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_wp0_geometry.py",
        ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_canonical_prefill.py",
        ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_oracle_parity.py",
        ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_arena_smoke.py",
        ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_full_state.py",
        ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py",
        ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_gate.py",
        ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_graph_stress.py",
        ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_isolation.py",
        ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_amortization.py",
        ROOT / "triadic-gdn-inference/src/models/gdn340m_arena.py",
    ]
    entries = []
    for p, kind in current + [(s, "script") for s in scripts]:
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        e = {"path": rel, "sha256": sha(p), "bytes": len(_canon(p)),
             "status": "current", "kind": kind}
        w = wt(p)
        if w != e["sha256"]:
            e["worktree_sha256"] = w
            e["worktree_bytes"] = p.stat().st_size
        entries.append(e)
    prov = {
        "schema": "phase_iii_gdn340m_manifest_v3_provenance",
        "hash_mode": "canonical LF-normalized text bytes; worktree_sha256 records CRLF where different",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "ckpt": "triadic-gdn-inference/checkpoints/gdn340m/model.safetensors",
        "ckpt_sha256": sha(ROOT / "triadic-gdn-inference/checkpoints/gdn340m/model.safetensors"),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory // (1024 ** 2),
        "torch": torch.__version__, "triton": triton.__version__,
        "scripts": {str(s.relative_to(ROOT)).replace("\\", "/"): sha(s) for s in scripts},
        "artifacts": {e["path"]: e["sha256"] for e in entries},
    }
    pp = MAN / "phase_iii_gdn340m_manifest_v3_provenance.json"
    pp.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    pe = {"path": str(pp.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(pp),
          "bytes": len(_canon(pp)), "status": "current", "kind": "provenance"}
    pw = wt(pp)
    if pw != pe["sha256"]:
        pe["worktree_sha256"] = pw
        pe["worktree_bytes"] = pp.stat().st_size
    entries.append(pe)
    quarantine = [
        ("gdn340m_arena_smoke_20261209_013617.json", "misaligned prefill"),
        ("gdn340m_full_state_20261209_013804.json", "misaligned prefill"),
        ("gdn340m_confirmatory_50seed_20261209_014959.json", "pre-fix v1 timing"),
        ("gdn340m_full_state_wp5_20261209_015559.json", "misaligned prefill"),
        ("gdn340m_gate_20261209_015559.json", "pre-fix gate"),
        ("gdn340m_confirmatory_v2_50seed_20261209_020250.json", "v2 order/gate defects"),
        ("gdn340m_full_state_v2_20261209_020847.json", "v2 historical"),
        ("gdn340m_gate_v2_20261209_020847.json", "v2 gate fail-open"),
        ("gdn340m_gate_v4_20261209_024432.json", "v4 health check pre-fix false; superseded by v4b"),
        ("gdn340m_confirmatory_v3_50seed_20261209_023057.json", "v3 pre-finite hardening"),
        ("gdn340m_pilot_10seed_20261209_014028.json", "pilot only, not gate-bearing"),
    ]
    man = {"schema": "phase_iii_gdn340m_manifest_v3",
           "hash_mode": prov["hash_mode"],
           "created_utc": datetime.now(timezone.utc).isoformat(),
           "n_entries": len(entries), "entries": entries,
           "quarantine": [{"path": "triadic-gdn-inference/results/phase_iii/" + n,
                            "status": "quarantined", "reason": r} for n, r in quarantine]}
    mp = MAN / "phase_iii_gdn340m_manifest_v3.json"
    mp.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(json.dumps({"n_entries": len(entries), "quarantine": len(quarantine)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
