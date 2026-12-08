"""Phase III WP5 gate derivation for GDN-340M."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirmatory", type=Path, required=True)
    ap.add_argument("--full-state", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--expected-confirmatory-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--expected-full-state-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    c = json.loads(args.confirmatory.read_text(encoding="utf-8"))
    f = json.loads(args.full_state.read_text(encoding="utf-8"))
    c_seeds = c.get("metadata", {}).get("seeds")
    f_seeds = f.get("metadata", {}).get("seeds")
    if c_seeds != args.expected_confirmatory_seeds:
        raise SystemExit(f"confirmatory seed mismatch: {c_seeds}")
    if f_seeds != args.expected_full_state_seeds:
        raise SystemExit(f"full-state seed mismatch: {f_seeds}")
    if len(c_seeds) != 50 or len(f_seeds) != 5:
        raise SystemExit("expected 50 confirmatory and 5 full-state seeds")
    primary = c["aggregate"]["decode_tpot_ratio_vs_baseline"]["graph_fused_conv"]
    numeric = bool(primary["ci_lower"] > 1.2)
    correctness = bool(c["aggregate"].get("correctness_graph_vs_conv_all"))
    full = bool(f.get("summary", {}).get("all_pass"))
    out = {
        "schema": "phase_iii_gdn340m_gate_v1",
        "protocol": {"path": str(args.protocol), "sha256": sha(args.protocol)},
        "confirmatory": {"path": str(args.confirmatory), "sha256": sha(args.confirmatory),
                         "run_id": c.get("metadata", {}).get("seeds")},
        "full_state": {"path": str(args.full_state), "sha256": sha(args.full_state),
                       "summary": f.get("summary")},
        "primary_arm": "graph_fused_conv",
        "baseline_arm": "baseline_two_pass",
        "decode_tpot": primary,
        "correctness_gate": correctness,
        "full_state_gate": full,
        "rule": "CI lower > 1.2 AND graph-vs-fused_conv correctness AND full-state 5/5",
        "verdict": "SYSTEM_GATE_SUPPORTED" if (numeric and correctness and full) else "GATE_12X_NOT_SUPPORTED",
    }
    if not (numeric and correctness and full):
        # distinguish honest negative from inconclusive
        if primary["ci_upper"] < 1.2:
            out["verdict"] = "GATE_12X_NOT_SUPPORTED"
        else:
            out["verdict"] = "INCONCLUSIVE"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("decode_tpot", "correctness_gate",
                                          "full_state_gate", "verdict")}, indent=2))
    return 0 if out["verdict"] == "SYSTEM_GATE_SUPPORTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
