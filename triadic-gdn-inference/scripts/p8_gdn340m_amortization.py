"""Phase III WP6: GDN-340M request latency and Graph amortization (exploratory)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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

GRID = (1, 4, 8, 16, 32, 64, 128)


def capture(sess, cache, token):
    static = torch.tensor([[token]], dtype=torch.long, device="cuda")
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
    return g, gout, static, cap_ms


def run_seq(sess, cache, first, n, g=None, gout=None, static=None):
    sess.load_cache(cache)
    cur = first
    walls = []
    tokens = []
    with torch.no_grad():
        for _ in range(n):
            t0 = time.perf_counter()
            if g is not None:
                static.fill_(cur)
                g.replay()
                logits = gout
            else:
                logits = sess.decode_step(torch.tensor([[cur]], dtype=torch.long, device="cuda"))
            cur = int(logits.argmax(-1).item())
            torch.cuda.synchronize()
            walls.append((time.perf_counter() - t0) * 1000.0)
            tokens.append(cur)
    return tokens, walls


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference/checkpoints/gdn340m/model.safetensors")
    ap.add_argument("--seed", type=int, default=20265001)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    torch.manual_seed(args.seed)
    gpt, cfg = load_gdn340m(args.ckpt.parent)
    gpt = gpt.to("cuda").eval()
    prompt = torch.randint(0, 32000, (1, 128), device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    logits_pre, cache = canonical_prefill(gpt, prompt[:, :-1], torch.device("cuda"))
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    first = int(prompt[0, -1].item())

    eager = GDN340MArenaSession(gpt, device="cuda", decode_mode="fused", use_fused_conv=True)
    graph = GDN340MArenaSession(gpt, device="cuda", decode_mode="fused", use_fused_conv=True)
    eager.load_cache(cache)
    graph.load_cache(cache)
    g, gout, static, capture_ms = capture(graph, cache, first)

    rows = []
    for n in GRID:
        eg, ew = run_seq(eager, cache, first, n)
        gg, gw = run_seq(graph, cache, first, n, g, gout, static)
        eager_total = sum(ew)
        graph_total = sum(gw)
        rows.append({
            "n_tokens": n,
            "tokens_match": eg == gg,
            "eager_decode_ms": eager_total,
            "graph_decode_ms": graph_total,
            "eager_ms_per_token": eager_total / n,
            "graph_ms_per_token": graph_total / n,
            "warm_request_eager_ms": prefill_ms + eager_total,
            "warm_request_graph_ms": prefill_ms + graph_total,
            "cold_first_request_graph_ms": capture_ms + prefill_ms + graph_total,
        })
    per_token_saving = rows[0]["eager_ms_per_token"] - rows[0]["graph_ms_per_token"]
    breakeven = (capture_ms / per_token_saving) if per_token_saving > 0 else None
    out = {
        "schema": "phase_iii_gdn340m_amortization_v1",
        "run_id": time.strftime("%Y%m%d_%H%M%S"),
        "ckpt": str(args.ckpt),
        "ckpt_sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
        "seed": args.seed,
        "prefill_ms": prefill_ms,
        "capture_ms": capture_ms,
        "grid": rows,
        "breakeven_tokens": breakeven,
        "peak_memory_mib": torch.cuda.max_memory_allocated() // (1024 ** 2),
        "note": "Exploratory WP6; prefill is synchronized canonical stepwise prefill; capture includes graph warmup/capture; no gate claim.",
        "exit_code": 0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"prefill_ms": prefill_ms, "capture_ms": capture_ms,
                      "breakeven_tokens": breakeven,
                      "peak_memory_mib": out["peak_memory_mib"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
