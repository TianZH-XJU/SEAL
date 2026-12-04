"""OPT-3 uninstrumented launch-gap probe (new five-role loop, plan v2 CA-PASSed).

NO torch.profiler, NO record_function. Pure wall-clock timing in two regimes:
  S (sync-per-step):  each decode_step followed by torch.cuda.synchronize(), per-step
                      perf_counter walls.
  A (async block):    K steps launched with no per-step sync, one sync at block end;
                      A_step = block_wall / K. E7's timing loop is A-isomorphic.

Pre-registered JOINT verdict (adjudication baseline pinned to K=16):
  D = A_step(K=16) / G_ub(E14 config-matched kernel_sum_us_per_step_mean)
  D >= 1.5  -> LAUNCH_BOUND_CONFIRMED_JOINT
  0.8 <= D < 1.5 -> MIXED_CONFIRMED_JOINT   (D in [1.0,1.5) is strictly host-bound;
                                             strong label withheld only for <50% margin)
  D < 0.8   -> GPU_DOMINATED_JOINT          (conflicts with E14 -> investigate)
A/S ratio is DESCRIPTIVE ONLY (reachable domain (0.5,1.0]; cannot discriminate alone).
Block-end state hashes are RECORDED ONLY (never equality-aborted); the final-state
hash supports a cross-run r1/r2 determinism check via --compare-final-hash.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from profile_model_decode import (  # noqa: E402  (reuses the audited bridge loader)
    CKPT, CFG, OUTDIR, TOKENIZER_REVISION, load_model, subprocess_check, tensor_hash,
)

G_UB_US = {  # E14 kernel_sum_us_per_step_mean, CUPTI-inflated UPPER bounds
    ("fused", 128): 73_983.0, ("two_pass", 128): 75_903.0,
    ("fused", 512): 84_891.0, ("two_pass", 512): 76_706.0,
}
G_UB_SOURCE = "e14_kernel_census.json configs.kernel_sum_us_per_step_mean (raw, CUPTI upper bound)"
SCHEMA_VERSION = "opt3_launch_gap_v1"
BLOCK_ORDER = ("S", "A")  # per K: S,A,S,A,S,A (fixed order, drift control)
N_BLOCKS_PER_REGIME = 3


def classify_opt3(d: float) -> str:
    """Pre-registered joint branches; endpoints: 1.5 -> LAUNCH, 0.8 -> MIXED."""
    if d >= 1.5:
        return "LAUNCH_BOUND_CONFIRMED_JOINT"
    if d >= 0.8:
        return "MIXED_CONFIRMED_JOINT"
    return "GPU_DOMINATED_JOINT"


def a_step_us(block_wall_s: float, k: int) -> float:
    """Async per-step wall in microseconds from one K-step block."""
    return block_wall_s / k * 1e6


def adjudication_a_step_us(blocks: list[dict], k_list: tuple[int, ...],
                            adjudication_k: int = 16) -> float:
    """Mean A-step wall for the adjudication regime (K=16 by pre-registration);
    falls back to the largest available K only when 16 is absent (e.g. smoke)."""
    ks = [adjudication_k] if adjudication_k in k_list else [max(k_list)]
    a_vals = [b["a_step_us"] for b in blocks if b["k"] in ks and b["regime"] == "A"]
    if not a_vals:
        raise ValueError("no async blocks for adjudication K")
    return sum(a_vals) / len(a_vals)


def k_spread_pct(a_means: dict[int, float]) -> float:
    """Descriptive queue-saturation sensitivity: relative spread of A_step across K."""
    vals = list(a_means.values())
    mean = sum(vals) / len(vals)
    return (max(vals) - min(vals)) / mean * 100 if mean else 0.0


def _hash_state(snapshot: dict) -> str:
    import hashlib
    h = hashlib.sha256()
    for _mid, rec in snapshot.items():  # insertion order = block order, stable across runs
        h.update(tensor_hash(rec["S"]).encode())
        h.update(tensor_hash(rec["conv_hist"]).encode())
    return h.hexdigest()


def probe(mode: str, length: int, k_list: tuple[int, ...], smoke: bool) -> dict:
    import torch
    import triadic_gdn_decode as d

    gpt, cfg = load_model(mode)
    torch.manual_seed(20261126)
    prompt = torch.randint(0, cfg["vocab_size"], (1, length), device="cuda")
    # token budget: every K runs S+A x3 -> sum(k_list)*6 steps, +4 warmup +1 final logits.
    # (max(k_list)*6 would be wrong: K=16 blocks would run on empty slices -> T=0 prefill.)
    total_steps = sum(k_list) * len(BLOCK_ORDER) * N_BLOCKS_PER_REGIME + 5
    tokens = torch.randint(0, cfg["vocab_size"], (1, total_steps), device="cuda")
    assert tokens.shape[1] >= 5 + sum(k_list) * 6

    with torch.inference_mode():
        d.reset_states()
        gpt._hidden(prompt, None, None, None)
        for t in range(4):  # warmup, sync per step
            gpt.decode_step(tokens[:, t:t + 1])
            torch.cuda.synchronize()

        step_cursor = 4
        blocks = []
        for k in k_list:
            for rep in range(N_BLOCKS_PER_REGIME):
                for regime in BLOCK_ORDER:
                    if regime == "S":
                        walls = []
                        for _ in range(k):
                            piece = tokens[:, step_cursor:step_cursor + 1]
                            assert piece.shape == (1, 1), f"empty slice at step {step_cursor}"
                            t0 = time.perf_counter()
                            gpt.decode_step(piece)
                            torch.cuda.synchronize()
                            walls.append((time.perf_counter() - t0) * 1e6)
                            step_cursor += 1
                        blocks.append({"k": k, "regime": "S", "step_walls_us": walls})
                    else:
                        torch.cuda.synchronize()  # clean block start
                        t0 = time.perf_counter()
                        for _ in range(k):
                            piece = tokens[:, step_cursor:step_cursor + 1]
                            assert piece.shape == (1, 1), f"empty slice at step {step_cursor}"
                            gpt.decode_step(piece)
                            step_cursor += 1
                        torch.cuda.synchronize()
                        wall = (time.perf_counter() - t0) * 1e6
                        blocks.append({"k": k, "regime": "A",
                                       "block_wall_us": wall,
                                       "a_step_us": a_step_us(wall / 1e6, k)})
                    blocks[-1]["end_state_sha256"] = _hash_state(d.get_state_snapshot())

        logits = gpt.decode_step(tokens[:, step_cursor:step_cursor + 1])
        assert tokens[:, step_cursor:step_cursor + 1].shape == (1, 1)
        torch.cuda.synchronize()
        snapshot = d.get_state_snapshot()
        finite = bool(torch.isfinite(logits).all())
        state_count = len(snapshot)

    a_means = {}
    s_means = {}
    for k in k_list:
        a_vals = [b["a_step_us"] for b in blocks if b["k"] == k and b["regime"] == "A"]
        s_vals = [w for b in blocks if b["k"] == k and b["regime"] == "S" for w in b["step_walls_us"]]
        a_means[k] = sum(a_vals) / len(a_vals)
        s_means[k] = sum(s_vals) / len(s_vals)
    a16 = adjudication_a_step_us(blocks, k_list)
    g_ub = G_UB_US[(mode, length)]
    ratio_d = a16 / g_ub
    spread = k_spread_pct({k: a_means[k] for k in k_list})

    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_commit": subprocess_check(),
        "checkpoint_sha256_prefix": None,  # filled by main (kept light: prefix only)
        "mode": mode, "length": length, "run_id": None,
        "smoke": smoke, "seed": 20261126,
        "fp_fusion": __import__("os").environ.get("TRITON_DEFAULT_FP_FUSION", "UNSET"),
        "tokenizer_revision": TOKENIZER_REVISION,
        "token_hash": tensor_hash(tokens),
        "k_list": list(k_list),
        "blocks": blocks,
        "a_step_us_mean_by_k": a_means,
        "s_step_us_mean_by_k": s_means,
        "as_ratio_descriptive_k16": (a16 / s_means.get(16, a16)) if s_means.get(16) else None,
        "a_step_k16_us": a16,
        "g_ub_us": g_ub,
        "g_ub_source": G_UB_SOURCE,
        "d_ratio_k16": ratio_d,
        "verdict_joint": classify_opt3(ratio_d),
        "k_spread_pct": spread,
        "k_saturation_stable_lt5pct": spread < 5.0,
        "final_logits_finite": finite,
        "state_count": state_count,
        "final_state_sha256": _hash_state(snapshot),
        "correctness_rel_logits": "N/A (unpaired probe; guardrail = finite + state_count + cross-run final-hash determinism check)",
    }


def compare_final_hashes(p_a: Path, p_b: Path) -> dict:
    a = json.loads(p_a.read_text(encoding="utf-8"))
    b = json.loads(p_b.read_text(encoding="utf-8"))
    same = a["final_state_sha256"] == b["final_state_sha256"]
    return {"file_a": p_a.name, "file_b": p_b.name,
            "mode": a["mode"], "length": a["length"],
            "determinism_check": "pass" if same else "fail",
            "final_state_sha256_match": same}


def main():
    import hashlib
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("fused", "two_pass"), default="fused")
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--k-list", default="4,8,16")
    ap.add_argument("--compare-final-hash", nargs=2, type=Path, default=None)
    args = ap.parse_args()

    if args.compare_final_hash is not None:
        out = compare_final_hashes(args.compare_final_hash[0], args.compare_final_hash[1])
        print(json.dumps(out, indent=2))
        return

    k_list = tuple(sorted({int(x) for x in args.k_list.split(",")}))
    if args.smoke:
        k_list = (4,)
    result = probe(args.mode, args.length, k_list, args.smoke)
    result["run_id"] = args.run_id
    result["checkpoint_sha256_prefix"] = hashlib.sha256(CKPT.read_bytes()).hexdigest()[:16]
    OUTDIR.mkdir(parents=True, exist_ok=True)
    dst = OUTDIR / f"opt3_{args.run_id}.json"
    if dst.exists():
        raise SystemExit(f"refusing to overwrite {dst}")
    dst.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "run_id": args.run_id, "mode": args.mode, "length": args.length, "smoke": args.smoke,
        "a_step_k16_us": round(result["a_step_k16_us"], 1),
        "g_ub_us": result["g_ub_us"], "d_ratio_k16": round(result["d_ratio_k16"], 4),
        "verdict_joint": result["verdict_joint"],
        "k_spread_pct": round(result["k_spread_pct"], 2),
        "k_saturation_stable_lt5pct": result["k_saturation_stable_lt5pct"],
        "finite": result["final_logits_finite"], "state_count": result["state_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
