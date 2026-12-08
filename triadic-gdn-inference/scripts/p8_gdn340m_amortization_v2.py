"""Phase III WP6 v2: GDN-340M request latency, context scaling and Graph amortization.

Exploratory (not gate-bearing). Compares A2 fused+conv eager vs A3 graph at
L=128/512/1024, N=16/64/128, over multiple prompts, with cold capture cost and
warm request cost separated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import torch

if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
    raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0")

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "triadic-gdn-inference" / "src" / "models",
          ROOT / "triadic-gdn-inference" / "src" / "kernels",
          ROOT / "triadic-gdn-inference" / "scripts",
          ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention",
          ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"):
    if str(p) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(p))

from gdn340m_adapter import load_gdn340m  # noqa: E402
from gdn340m_arena import GDN340MArenaSession  # noqa: E402
from p8_gdn340m_canonical_prefill import canonical_prefill  # noqa: E402

GRID = (16, 64, 128)


def capture(sess, cache, static):
    with torch.no_grad():
        for _ in range(3):
            sess.decode_step(static)
    torch.cuda.synchronize()
    sess.load_cache(cache)
    t0 = time.perf_counter()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gout = sess.decode_step(static)
    torch.cuda.synchronize()
    cap_ms = (time.perf_counter() - t0) * 1000.0
    sess.load_cache(cache)
    return g, gout, cap_ms


def run_seq(sess, cache, first, n, static, g=None, gout=None):
    sess.load_cache(cache)
    static.fill_(first)
    cur = first
    walls = []
    tokens = []
    with torch.no_grad():
        for _ in range(n):
            t0 = time.perf_counter()
            static.fill_(cur)
            if g is not None:
                g.replay()
                logits = gout
            else:
                logits = sess.decode_step(static)
            cur = int(logits.argmax(-1).item())
            torch.cuda.synchronize()
            walls.append((time.perf_counter() - t0) * 1000.0)
            tokens.append(cur)
    return tokens, walls


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path,
                    default=ROOT / "triadic-gdn-inference/checkpoints/gdn340m/model.safetensors")
    ap.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 1024])
    ap.add_argument("--prompts", type=int, default=5)
    ap.add_argument("--prompt-seed-base", type=int, default=20267000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    gpt, cfg = load_gdn340m(args.ckpt.parent)
    gpt = gpt.to("cuda").eval()
    eager = GDN340MArenaSession(gpt, device="cuda", decode_mode="fused", use_fused_conv=True)
    graph = GDN340MArenaSession(gpt, device="cuda", decode_mode="fused", use_fused_conv=True)

    rows = []
    all_match = True
    for L in args.lengths:
        for k in range(args.prompts):
            seed = args.prompt_seed_base + k
            torch.manual_seed(seed)
            prompt = torch.randint(0, 32000, (1, L), device="cuda")
            first = int(prompt[0, -1].item())
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _, cache = canonical_prefill(gpt, prompt[:, :-1], torch.device("cuda"))
            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t0) * 1000.0
            eager.load_cache(cache)
            graph.load_cache(cache)
            static = torch.tensor([[first]], dtype=torch.long, device="cuda")
            g, gout, capture_ms = capture(graph, cache, static)
            per_n = []
            for n in GRID:
                et, ew = run_seq(eager, cache, first, n, static)
                gt, gw = run_seq(graph, cache, first, n, static, g, gout)
                match = et == gt
                all_match = all_match and match
                eager_total = sum(ew)
                graph_total = sum(gw)
                per_n.append({
                    "n_tokens": n,
                    "tokens_match": match,
                    "eager_decode_ms": eager_total,
                    "graph_decode_ms": graph_total,
                    "eager_ms_per_token": eager_total / n,
                    "graph_ms_per_token": graph_total / n,
                    "warm_request_eager_ms": prefill_ms + eager_total,
                    "warm_request_graph_ms": prefill_ms + graph_total,
                    "cold_first_request_graph_ms": capture_ms + prefill_ms + graph_total,
                })
            best = per_n[-1]
            saving = best["eager_ms_per_token"] - best["graph_ms_per_token"]
            breakeven = (capture_ms / saving) if saving > 0 else None
            rows.append({
                "prompt_seed": seed, "prompt_len": L,
                "prefill_ms": prefill_ms, "capture_ms": capture_ms,
                "breakeven_tokens_at_n128": breakeven,
                "grid": per_n,
            })
            print(f"[P8-AM] L={L} seed={seed} prefill={prefill_ms:.0f}ms "
                  f"capture={capture_ms:.1f}ms match={all( r['tokens_match'] for r in per_n)}",
                  flush=True)

    summary = {}
    for L in args.lengths:
        rr = [r for r in rows if r["prompt_len"] == L]
        per_n = {}
        for n in GRID:
            vals = [next(x for x in r["grid"] if x["n_tokens"] == n) for r in rr]
            per_n[str(n)] = {
                "n_prompts": len(vals),
                "eager_ms_per_token_median": statistics.median(v["eager_ms_per_token"] for v in vals),
                "graph_ms_per_token_median": statistics.median(v["graph_ms_per_token"] for v in vals),
                "ratio_median": statistics.median(
                    v["eager_ms_per_token"] / v["graph_ms_per_token"] for v in vals),
                "warm_request_eager_ms_median": statistics.median(v["warm_request_eager_ms"] for v in vals),
                "warm_request_graph_ms_median": statistics.median(v["warm_request_graph_ms"] for v in vals),
                "cold_first_request_graph_ms_median": statistics.median(
                    v["cold_first_request_graph_ms"] for v in vals),
                "tokens_match_all": all(v["tokens_match"] for v in vals),
            }
        summary[str(L)] = {
            "n_prompts": len(rr),
            "prefill_ms_median": statistics.median(r["prefill_ms"] for r in rr),
            "capture_ms_median": statistics.median(r["capture_ms"] for r in rr),
            "breakeven_tokens_at_n128_median": statistics.median(
                r["breakeven_tokens_at_n128"] for r in rr if r["breakeven_tokens_at_n128"] is not None),
            "by_n": per_n,
        }

    out = {
        "schema": "phase_iii_gdn340m_amortization_v2",
        "run_id": time.strftime("%Y%m%d_%H%M%S"),
        "ckpt": str(args.ckpt),
        "ckpt_sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
        "lengths": args.lengths, "prompt_seed_base": args.prompt_seed_base,
        "n_prompts": args.prompts, "grid": list(GRID),
        "rows": rows, "summary": summary,
        "tokens_match_all": all_match,
        "peak_memory_mib": torch.cuda.max_memory_allocated() // (1024 ** 2),
        "note": ("Exploratory WP6 v2; prefill is synchronized canonical stepwise prefill; "
                 "capture includes graph warmup/capture; static input for both arms; no gate claim."),
        "exit_code": 0 if all_match else 1,
        "pass": bool(all_match),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"tokens_match_all": all_match,
                      "summary": {k: {"prefill_ms": v["prefill_ms_median"],
                                      "capture_ms": v["capture_ms_median"],
                                      "breakeven": v["breakeven_tokens_at_n128_median"]}
                                  for k, v in summary.items()}}, indent=2))
    return out["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
