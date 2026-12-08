"""Cross-model session decode: two_pass vs fused on GDN-340M / Kestrel.

Uses the adapter's GDN340MSession (D=256, E=1), measures 16-token greedy
decode wall latency, and attempts CUDA Graph capture of one decode step.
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


def run_mode(gpt, model_dir, device, seeds, n_tokens, mode):
    vals = []
    tokens_match = 0
    per_seed = []
    for seed in seeds:
        torch.manual_seed(seed)
        input_ids = torch.randint(0, 32000, (1, 128), device=device)
        sess = GDN340MSession(gpt, device=device, decode_mode=mode)
        out = sess.prefill(input_ids)
        nxt = int(out["logits"][0, -1].argmax())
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
    ap.add_argument("--n-tokens", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    gpt, cfg = load_gdn340m(args.model_dir)
    gpt = gpt.to(args.device).eval()  # keep FP32: the adapter session expects FP32 activations

    res = {"schema": "p6_cross_session_v1", "model_dir": str(args.model_dir),
           "seeds": args.seeds, "n_tokens": args.n_tokens, "modes": {}}
    for mode in ("two_pass", "fused", "reference"):
        vals, per = run_mode(gpt, args.model_dir, args.device, args.seeds, args.n_tokens, mode)
        vals_sorted = sorted(vals)
        res["modes"][mode] = {"median_ms_geomean_proxy": vals_sorted[len(vals_sorted) // 2],
                              "per_seed": per}
        print(f"[X-SESS] mode={mode} median={vals_sorted[len(vals_sorted)//2]:.2f}ms", flush=True)
    tp = res["modes"]["two_pass"]["median_ms_geomean_proxy"]
    fu = res["modes"]["fused"]["median_ms_geomean_proxy"]
    res["speedup_fused_over_two_pass"] = tp / fu if fu > 0 else 0.0
    res["graph_feasibility"] = graph_feasibility(gpt, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"fused_speedup": res["speedup_fused_over_two_pass"],
                      "graph": res["graph_feasibility"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
