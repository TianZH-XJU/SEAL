"""Phase III exploratory: real-text end-to-end request latency (batch=1).

Measures tokenizer + prefill + decode (+ optional graph capture / model load)
for a real text prompt, eager vs graph. Exploratory; not gate-bearing.
"""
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

from tokenizers import Tokenizer  # noqa: E402
from gdn340m_adapter import load_gdn340m  # noqa: E402
from gdn340m_arena import GDN340MArenaSession  # noqa: E402
from p8_gdn340m_canonical_prefill import canonical_prefill  # noqa: E402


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
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--text-file", type=Path, default=ROOT / "PAPER_DRAFT.md")
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--n-tokens", type=int, nargs="+", default=[16, 64, 128])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    text = args.text_file.read_text(encoding="utf-8", errors="ignore")
    tok_path = args.ckpt.parent / "tokenizer.json"
    t0 = time.perf_counter()
    tokenizer = Tokenizer.from_file(str(tok_path))
    tokenizer_load_ms = (time.perf_counter() - t0) * 1000.0

    # Build a real text prompt of exactly prompt_len tokens.
    t0 = time.perf_counter()
    ids = []
    while len(ids) < args.prompt_len:
        ids.extend(tokenizer.encode(text, add_special_tokens=False).ids)
    ids = ids[: args.prompt_len]
    tokenizer_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    prompt = torch.tensor([ids], dtype=torch.long, device="cuda")
    tensor_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    gpt, cfg = load_gdn340m(args.ckpt.parent)
    gpt = gpt.to("cuda").eval()
    torch.cuda.synchronize()
    model_load_ms = (time.perf_counter() - t0) * 1000.0

    # Warm up prefill kernels (untimed); steady-state request uses the second run.
    with torch.no_grad():
        canonical_prefill(gpt, prompt[:, :-1], torch.device("cuda"))
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    _, cache = canonical_prefill(gpt, prompt[:, :-1], torch.device("cuda"))
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    first = int(prompt[0, -1].item())

    eager = GDN340MArenaSession(gpt, device="cuda", decode_mode="fused", use_fused_conv=True)
    graph = GDN340MArenaSession(gpt, device="cuda", decode_mode="fused", use_fused_conv=True)
    eager.load_cache(cache)
    graph.load_cache(cache)
    static = torch.tensor([[first]], dtype=torch.long, device="cuda")
    g, gout, capture_ms = capture(graph, cache, static)
    # Warm eager and graph decode kernels before timed rows.
    run_seq(eager, cache, first, 2, static)
    run_seq(graph, cache, first, 2, static, g, gout)

    rows = []
    for n in args.n_tokens:
        et, ew = run_seq(eager, cache, first, n, static)
        gt, gw = run_seq(graph, cache, first, n, static, g, gout)
        eager_decode = sum(ew)
        graph_decode = sum(gw)
        eager_total = tokenizer_ms + prefill_ms + eager_decode
        graph_total = tokenizer_ms + prefill_ms + graph_decode
        rows.append({
            "n_tokens": n,
            "tokens_match": et == gt,
            "eager_decode_ms": eager_decode,
            "graph_decode_ms": graph_decode,
            "eager_request_ms": eager_total,
            "graph_request_ms": graph_total,
            "request_speedup": eager_total / graph_total,
            "eager_cold_ms": model_load_ms + tokenizer_ms + prefill_ms + eager_decode,
            "graph_cold_ms": model_load_ms + tokenizer_ms + capture_ms + prefill_ms + graph_decode,
            "graph_cold_speedup": (model_load_ms + tokenizer_ms + prefill_ms + eager_decode)
                                  / (model_load_ms + tokenizer_ms + capture_ms + prefill_ms + graph_decode),
        })

    out = {
        "schema": "phase_iii_gdn340m_real_request_v1",
        "run_id": time.strftime("%Y%m%d_%H%M%S"),
        "ckpt": str(args.ckpt),
        "ckpt_sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
        "text_file": str(args.text_file),
        "text_sha256": hashlib.sha256(args.text_file.read_bytes()).hexdigest(),
        "prompt_len": args.prompt_len,
        "prompt_token_sha256": hashlib.sha256(prompt.cpu().numpy().tobytes()).hexdigest(),
        "tokenizer_load_ms": tokenizer_load_ms,
        "tokenizer_ms": tokenizer_ms,
        "tensor_ms": tensor_ms,
        "model_load_ms": model_load_ms,
        "prefill_ms": prefill_ms,
        "capture_ms": capture_ms,
        "rows": rows,
        "peak_memory_mib": torch.cuda.max_memory_allocated() // (1024 ** 2),
        "note": "Exploratory real-text request benchmark; prefill is canonical stepwise FP32; batch=1.",
        "exit_code": 0 if all(r["tokens_match"] for r in rows) else 1,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"prefill_ms": prefill_ms, "capture_ms": capture_ms,
                      "model_load_ms": model_load_ms, "tokenizer_ms": tokenizer_ms,
                      "rows": [{"n": r["n_tokens"], "request_speedup": r["request_speedup"],
                                "cold_speedup": r["graph_cold_speedup"]} for r in rows]}, indent=2))
    return out["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
