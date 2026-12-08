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
TEXT = {".py", ".json", ".md", ".txt", ".sha256", ".log"}


def _canon(p: Path) -> bytes:
    b = p.read_bytes()
    if p.suffix.lower() in TEXT:
        if b.startswith(b"\xff\xfe") or b.startswith(b"\xfe\xff"):
            b = b.decode("utf-16").encode("utf-8")
        elif b.startswith(b"\xef\xbb\xbf"):
            b = b[3:]
        b = b.replace(b"\r\n", b"\n")
    return b


def sha(p: Path) -> str:
    return hashlib.sha256(_canon(p)).hexdigest()


def wt(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    current = [
        (RES / "kestrel_wp0_geometry_v2_20261209_034427.json", "wp0_geometry"),
        (RES / "kestrel_canonical_prefill_v2_20261209_034535.json", "wp1_canonical_prefill"),
        (RES / "kestrel_oracle_parity_20261209_034455.json", "wp1_oracle_parity"),
        (RES / "kestrel_arena_smoke_20261209_034611.json", "wp2_smoke"),
        (RES / "kestrel_graph_stress_20261209_034611.json", "wp3_stress"),
        (RES / "kestrel_isolation_20261209_034611.json", "wp3_isolation"),
        (RES / "kestrel_full_state_wp3_20261209_034726.json", "wp3_full_state"),
        (RES / "kestrel_confirmatory_50seed_20261209_034848.json", "wp5_confirmatory"),
        (RES / "kestrel_confirmatory_50seed_20261209_034848.log", "wp5_confirmatory_log"),
        (RES / "kestrel_full_state_wp5_20261209_035538.json", "wp5_full_state"),
        (RES / "kestrel_gate_20261209_035626.json", "wp5_gate"),
        (ROOT / "PHASE_III_KESTREL_PROTOCOL.md", "protocol_wp7"),
        (ROOT / "PHASE_III_KESTREL_PROTOCOL.md.sha256", "protocol_wp7_freeze"),
    ]
    scripts = [
        ROOT / "triadic-gdn-inference/scripts/p8_kestrel_wp0_geometry.py",
        ROOT / "triadic-gdn-inference/scripts/p8_kestrel_canonical_prefill.py",
        ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py",
        ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_full_state.py",
        ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_gate.py",
        ROOT / "triadic-gdn-inference/scripts/p8_gdn340m_amortization_v2.py",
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
        "schema": "phase_iii_kestrel_manifest_v1_provenance",
        "hash_mode": ("text files decoded as UTF-8/UTF-16LE (BOM-aware), newlines normalized to LF, "
                      "re-encoded UTF-8; binary raw; worktree_sha256 records raw bytes where different"),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "ckpt": "triadic-gdn-inference/checkpoints/gdn340m_kestrel/model.safetensors",
        "ckpt_sha256": sha(ROOT / "triadic-gdn-inference/checkpoints/gdn340m_kestrel/model.safetensors"),
        "config_sha256": sha(ROOT / "triadic-gdn-inference/checkpoints/gdn340m_kestrel/config.json"),
        "tokenizer_sha256": sha(ROOT / "triadic-gdn-inference/checkpoints/gdn340m_kestrel/tokenizer.json"),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory // (1024 ** 2),
        "torch": torch.__version__, "triton": triton.__version__,
        "scripts": {str(s.relative_to(ROOT)).replace("\\", "/"): sha(s) for s in scripts},
        "artifacts": {e["path"]: e["sha256"] for e in entries},
    }
    pp = MAN / "phase_iii_kestrel_manifest_v1_provenance.json"
    pp.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    pe = {"path": str(pp.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(pp),
          "bytes": len(_canon(pp)), "status": "current", "kind": "provenance"}
    pw = wt(pp)
    if pw != pe["sha256"]:
        pe["worktree_sha256"] = pw
        pe["worktree_bytes"] = pp.stat().st_size
    entries.append(pe)

    quarantine = [
        ("kestrel_wp0_geometry_20261209_034352.json",
         "first WP0 run used the GDN untied pass condition; superseded by v2"),
    ]
    superseded = [
        ("PHASE_III_KESTREL_PROTOCOL_DRAFT.md", "draft superseded by PHASE_III_KESTREL_PROTOCOL.md"),
    ]
    man = {"schema": "phase_iii_kestrel_manifest_v1",
           "hash_mode": prov["hash_mode"],
           "created_utc": datetime.now(timezone.utc).isoformat(),
           "n_entries": len(entries), "entries": entries,
           "quarantine": [{"path": "triadic-gdn-inference/results/phase_iii/" + n,
                            "status": "quarantined", "reason": r} for n, r in quarantine],
           "superseded": [{"path": p, "status": "superseded", "reason": r} for p, r in superseded]}
    mp = MAN / "phase_iii_kestrel_manifest_v1.json"
    mp.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(json.dumps({"n_entries": len(entries), "quarantine": len(quarantine),
                      "superseded": len(superseded)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
