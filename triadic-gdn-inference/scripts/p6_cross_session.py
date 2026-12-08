"""Cross-model session decode: two_pass vs fused on GDN-340M / Kestrel.

Uses the adapter's GDN340MSession (D=256, E=1), measures 12-token greedy
decode wall latency (cited E30 runs; --n-tokens overrides), and attempts CUDA
Graph capture of one decode step.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

if __import__("os").environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
    raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0")

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "triadic-gdn-inference" / "src" / "models"
if str(MODELS) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(MODELS))

from gdn340m_adapter import load_gdn340m, GDN340MSession  # noqa: E402


def run_mode(gpt, model_dir, device, seeds, n_tokens, mode, warmup=0):
    vals = []
    tokens_match = 0
    per_seed = []
    for seed in seeds:
        torch.manual_seed(seed)
        input_ids = torch.randint(0, 32000, (1, 128), device=device)
        sess = GDN340MSession(gpt, device=device, decode_mode=mode)
        out = sess.prefill(input_ids)
        nxt = int(out["logits"][0, -1].argmax())
        for _ in range(warmup):
            nxt = int(sess.decode_one(nxt)["logits"][0, -1].argmax())
        gen = []
        walls = []
        for _ in range(n_tokens):
            gen.append(nxt)
            t0 = time.perf_counter()
            out = sess.decode_one(nxt)
            nxt = int(out["logits"][0, -1].argmax())
            walls.append((time.perf_counter() - t0) * 1000.0)
        walls.sort()
        vals.append(walls[len(walls) // 2])
        per_seed.append({"seed": seed, "median_ms": walls[len(walls) // 2], "generated": gen})
    return vals, per_seed


def graph_feasibility(gpt, device):
    """Attempt to CUDA-Graph capture one decode step of the session."""
    sess = GDN340MSession(gpt, device=device, decode_mode="fused")
    torch.manual_seed(20261208)
    ids = torch.randint(0, 32000, (1, 128), device=device)
    out = sess.prefill(ids)
    tok = int(out["logits"][0, -1].argmax())
    try:
        with torch.no_grad():
            for _ in range(3):
                sess.decode_one(tok)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out2 = sess.decode_one(tok)
        torch.cuda.synchronize()
        with torch.no_grad():
            g.replay()
        torch.cuda.synchronize()
        return {"feasible": True, "note": "capture and one replay succeeded"}
    except Exception as exc:
        return {"feasible": False, "error": f"{type(exc).__name__}: {exc}"[:400]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20264002, 20264012)))
    ap.add_argument("--n-tokens", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--prefill-impl", default="stepwise")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    gpt, cfg = load_gdn340m(args.model_dir)
    gpt = gpt.to(args.device).eval()  # keep FP32: the adapter session expects FP32 activations

    import math
    import subprocess
    run_id = time.strftime("%Y%m%d_%H%M%S")
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_head = None
    mode_order = ["two_pass", "fused", "reference"]
    res = {
        "schema": "p6_cross_session_v2",
        "run_id": run_id,
        "exit_code": 0,
        "git_head": git_head,
        "model_dir": str(args.model_dir),
        "seeds": args.seeds,
        "n_tokens": args.n_tokens,
        "warmup": args.warmup,
        "mode_order": mode_order,
        "arm_order": mode_order,
        "prefill_impl": args.prefill_impl,
        "kernel_dtype": "adapter kernels cast q/k/v to bf16 at the boundary; model weights/activations FP32",
        "measurement": "per-token wall clock (decode + argmax + token copy + sync); prefill excluded",
        "modes": {},
    }
    for mode in mode_order:
        vals, per = run_mode(gpt, args.model_dir, args.device, args.seeds, args.n_tokens, mode, args.warmup)
        vals_sorted = sorted(vals)
        upper = vals_sorted[len(vals_sorted) // 2]
        geo_ms = math.exp(sum(math.log(v["median_ms"]) for v in per) / len(per))
        res["modes"][mode] = {
            "median_ms_geomean_proxy": upper,
            "median_ms_upper": upper,
            "geomean_ms": geo_ms,
            "per_seed": per,
        }
        print(f"[X-SESS] mode={mode} upper={upper:.2f}ms geomean={geo_ms:.2f}ms", flush=True)
    tp = res["modes"]["two_pass"]["median_ms_upper"]
    fu = res["modes"]["fused"]["median_ms_upper"]
    res["speedup_fused_over_two_pass"] = tp / fu if fu > 0 else 0.0
    res["speedup_fused_over_two_pass_unpaired"] = res["speedup_fused_over_two_pass"]
    res["paired_analysis_required"] = True
    seq = {m: [v["generated"] for v in res["modes"][m]["per_seed"]] for m in mode_order}
    res["tokens_match"] = bool(seq["two_pass"] == seq["fused"] == seq["reference"])
    res["graph_feasibility"] = graph_feasibility(gpt, args.device)
    if not res["tokens_match"]:
        res["exit_code"] = 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"fused_speedup_unpaired": res["speedup_fused_over_two_pass"],
                      "tokens_match": res["tokens_match"],
                      "graph": res["graph_feasibility"]}, indent=2))
    return res["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
