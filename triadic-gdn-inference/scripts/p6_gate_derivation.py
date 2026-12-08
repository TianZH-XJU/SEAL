"""P6 gate derivation under the frozen pre-registered rule (v2).

Adds, per EA/CA residual conditions:
  - correctness gate includes the step-0 logit SHA (not just chain+tokens)
  - explicit cross-arm speedups (H-P6.2, H-P6.3) with bootstrap CIs
  - baseline-vs-fused disclosure aggregates
  - corrected total-loop note (restore-prefill is NOT in the timed loop)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap_geo_ci(values, n_boot=10000, seed=20261205):
    if not values:
        return {"geometric_mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "n_samples": 0}
    logs = [math.log(v) for v in values]
    geo = math.exp(sum(logs) / len(logs))
    rng = random.Random(seed)
    s = []
    for _ in range(n_boot):
        x = [rng.choice(logs) for _ in logs]
        s.append(math.exp(sum(x) / len(x)))
    s.sort()
    return {
        "geometric_mean": geo,
        "ci_lower": s[int(0.025 * n_boot)],
        "ci_upper": s[int(0.975 * n_boot)],
        "n_bootstrap": n_boot,
        "n_samples": len(values),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", type=Path, required=True)
    ap.add_argument("--full-state", type=Path, default=None)
    ap.add_argument("--protocol", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    j = json.loads(args.artifact.read_text(encoding="utf-8"))
    results = j["results"]

    ci_lower = j["aggregate"]["gate_primary_ci_lower"]
    numeric = bool(ci_lower > 1.2)

    chain_same = token_same = sha_same = 0
    for r in results:
        fc = r["fused_conv_eager"]
        g = r["graph_fused_conv"]
        chain_same += int(fc["state_chain"] == g["state_chain"])
        token_same += int(fc["generated"] == g["generated"])
        sha_same += int(fc["first_logit_sha256"] == g["first_logit_sha256"])
    n = len(results)
    correctness = bool(chain_same == n and token_same == n and sha_same == n)

    full_state = None
    full_state_pass = True
    if args.full_state is not None:
        fs = json.loads(args.full_state.read_text(encoding="utf-8"))
        full_state = {
            "path": str(args.full_state),
            "sha256": sha256(args.full_state),
            "summary": fs.get("summary"),
            "pass": bool(fs.get("summary", {}).get("all_pass")),
        }
        full_state_pass = full_state["pass"]

    # baseline-vs-fused disclosure
    rel_l2s = [r["graph_fused_conv"]["vs_baseline_first_logits"]["rel_l2"] for r in results]
    agreements = [r["graph_fused_conv"]["token_agreement"] for r in results]
    top1_agree = sum(1 for r in results if r["graph_fused_conv"]["vs_baseline_first_logits"]["top1_agree"])

    # cross-arm speedups (invert latency ratios per seed)
    def speedups(fast_arm, slow_arm):
        # speedup of fast over slow = slow_time / fast_time
        vals = [r[slow_arm]["decode_wall_ms_per_token"] / r[fast_arm]["decode_wall_ms_per_token"] for r in results]
        return bootstrap_geo_ci(vals)

    schema = "p6_gate_derivation_v5" if args.full_state is not None else "p6_gate_derivation_v2"
    out = {
        "schema": schema,
        "protocol_sha256": sha256(args.protocol) if args.protocol is not None else None,
        "source_artifact": str(args.artifact),
        "source_sha256": sha256(args.artifact),
        "rule": "PHASE_II_P6_AUTHORIZATION.md section 6 (frozen 2026-12-08T00:10:33Z)",
        "numeric_gate": {
            "metric": "graph_fused_conv vs baseline_two_pass decode TPOT",
            "ci_lower": ci_lower,
            "threshold": 1.2,
            "pass": numeric,
        },
        "correctness_gate": {
            "graph_vs_fused_conv_state_chain_identical": chain_same,
            "graph_vs_fused_conv_tokens_identical": token_same,
            "graph_vs_fused_conv_first_logit_sha_identical": sha_same,
            "n_seeds": n,
            "pass": correctness,
        },
        "cross_arm_speedups": {
            "H_P6_2_graph_vs_fused_conv": speedups("graph_fused_conv", "fused_conv_eager"),
            "H_P6_3_fused_conv_vs_fused": speedups("fused_conv_eager", "fused_eager"),
            "graph_vs_fused": speedups("graph_fused_conv", "fused_eager"),
        },
        "baseline_vs_fused_disclosure": {
            "first_step_top1_agree": top1_agree,
            "n_seeds": n,
            "n_nonzero_rel_l2": sum(1 for v in rel_l2s if v > 0),
            "max_rel_l2": max(rel_l2s),
            "min_token_agreement": min(agreements),
            "n_token_divergent": sum(1 for a in agreements if a < 1.0),
        },
        "full_state_gate": full_state,
        "total_loop_note": "descriptive only: prefill_ms is CPU-side unsynchronized; graph capture/restore setup is excluded from the timed decode loop.",
        "verdict": "SYSTEM_GATE_SUPPORTED" if (numeric and correctness and full_state_pass) else "GATE_12X_NOT_SUPPORTED",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
