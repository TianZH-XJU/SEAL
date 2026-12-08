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
    if c.get("metadata", {}).get("n_tokens") != 16:
        raise SystemExit("confirmatory n_tokens must be 16")
    if c.get("metadata", {}).get("warmup_steps_per_arm") != 6:
        raise SystemExit("confirmatory warmup_steps_per_arm must be 6")
    if c.get("metadata", {}).get("static_input") is not True:
        raise SystemExit("confirmatory static_input must be true")
    if "aligned" not in str(c.get("metadata", {}).get("protocol", "")):
        raise SystemExit("confirmatory protocol must be aligned")
    if f.get("metadata", {}).get("capture_steps") != [1, 2, 4, 8, 16]:
        raise SystemExit("full-state capture_steps must be [1,2,4,8,16]")
    arms = ("baseline_two_pass", "fused_eager", "fused_conv_eager", "graph_fused_conv")
    ckpt_ok = c.get("metadata", {}).get("ckpt_sha256") == f.get("metadata", {}).get("ckpt_sha256")
    n_seeds = c.get("n_seeds_completed")
    if n_seeds != 50:
        raise SystemExit(f"n_seeds_completed must be 50, got {n_seeds}")
    health = bool(c.get("pass") and c.get("exit_code") == 0 and f.get("exit_code") == 0
                  and n_seeds == 50
                  and all(r[a].get("pointer_stable") and r[a].get("logits_finite")
                          and r[a].get("all_steps_finite")
                          for r in c.get("results", []) for a in arms)
                  and ckpt_ok)
    primary = c["aggregate"]["decode_tpot_ratio_vs_baseline"]["graph_fused_conv"]
    numeric = bool(primary["ci_lower"] > 1.2)
    correctness = bool(c["aggregate"].get("correctness_graph_vs_conv_all"))
    fsum = f.get("summary", {})
    full = bool(fsum.get("all_pass") and fsum.get("n_seeds") == 5 and fsum.get("n_pass") == 5)
    out = {
        "schema": "phase_iii_gdn340m_gate_v6",
        "protocol": {"path": str(args.protocol), "sha256": sha(args.protocol)},
        "confirmatory": {"path": str(args.confirmatory), "sha256": sha(args.confirmatory),
                         "run_id": c.get("metadata", {}).get("seeds")},
        "full_state": {"path": str(args.full_state), "sha256": sha(args.full_state),
                       "summary": f.get("summary"),
                       "seeds": f_seeds},
        "primary_arm": "graph_fused_conv",
        "baseline_arm": "baseline_two_pass",
        "decode_tpot": primary,
        "median_sensitivity": c["aggregate"].get("median_ratio_vs_baseline", {}).get("graph_fused_conv"),
        "correctness_gate": correctness,
        "full_state_gate": full,
        "health_gate": health,
        "protocol_fields": {"n_tokens": c["metadata"].get("n_tokens"),
                            "warmup_steps_per_arm": c["metadata"].get("warmup_steps_per_arm"),
                            "aligned": "aligned" in str(c["metadata"].get("protocol", "")),
                            "capture_steps": f["metadata"].get("capture_steps"),
                            "static_input": c["metadata"].get("static_input"),
                            "confirmatory_exit_code": c.get("exit_code"),
                            "full_state_exit_code": f.get("exit_code"),
                            "n_seeds": n_seeds,
                            "ckpt_sha_match": ckpt_ok},
        "rule": "CI lower > 1.2 AND graph-vs-fused_conv correctness AND full-state 5/5 AND health/pointer/finite",
        "verdict": "SYSTEM_GATE_SUPPORTED" if (numeric and correctness and full and health) else "GATE_12X_NOT_SUPPORTED",
    }
    if not (numeric and correctness and full and health):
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
