"""Direction C: INT8 weights under CUDA Graph replay (launch overhead removed).

Compares graph replay of the E4 decode step with BF16 vs INT8 weight-only
linear layers. If the launch-bound regime is the reason eager INT8 is neutral,
graph replay should expose the memory-bandwidth saving.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

if __import__("os").environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
    raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0")

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "triadic-gdn-inference" / "src" / "models",
          ROOT / "triadic-gdn-inference" / "src" / "kernels",
          ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention",
          ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"):
    if str(p) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(p))

import p6_end_to_end_system as p6  # noqa: E402
import p7_int8_model as p7  # noqa: E402


def run_graph(gpt, input_ids, idx, n_iters=50):
    p6.set_mode("fused")
    p6.set_fused_conv(True)
    p6.reset_states()
    with torch.no_grad():
        gpt(input_ids)
    op, of = p6._capture_safe_patch(gpt, 1)
    try:
        static = idx.clone()
        with torch.no_grad():
            for _ in range(5):
                gpt(static)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = gpt(static)
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        logits = out[0].detach().clone()
        times = []
        for _ in range(n_iters):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(); g.replay(); e.record(); torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        times.sort()
    finally:
        p6._unpatch(gpt, op, of)
    return times[len(times) // 2], logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20264102)
    ap.add_argument("--n-iters", type=int, default=50)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    torch.manual_seed(args.seed)
    vocab = 32000
    input_ids = torch.randint(0, vocab, (1, 128), device=args.device)
    idx = input_ids[:, -1:].clone()

    g_bf, _, _ = p7.build(args.ckpt, args.device, quantize=False)
    t_bf, lg_bf = run_graph(g_bf, input_ids, idx, args.n_iters)
    del g_bf; torch.cuda.empty_cache()

    g_q, _, nq = p7.build(args.ckpt, args.device, quantize=True)
    t_q, lg_q = run_graph(g_q, input_ids, idx, args.n_iters)

    import hashlib
    def _sha(t): return hashlib.sha256(t.float().cpu().contiguous().numpy().tobytes()).hexdigest()
    d = lg_q.float() - lg_bf.float()
    rel = torch.linalg.vector_norm(d).item() / torch.linalg.vector_norm(lg_bf.float()).clamp_min(1e-12).item()
    res = {
        "schema": "p7_int8_graph_v2", "ckpt": str(args.ckpt), "device": args.device,
        "seed": args.seed, "n_iters": args.n_iters, "quantized_linears": nq,
        "prompt_kind": "uniform-random 128 token ids (no natural text)",
        "n_state_steps": 6,
        "comparison": "sixth executed repeat (5 warmups + 1 replay); capture does not execute; constant final prompt token, not autoregressive",
        "claim_scope": "within-graph BF16->INT8 delta only; not end-to-end graph-vs-eager",
        "graph_bf16_ms": t_bf, "graph_int8_ms": t_q,
        "graph_speedup_int8": t_bf / t_q if t_q > 0 else 0.0,
        "first_logits_rel_l2": rel,
        "compared_logits_rel_l2": rel,
        "top1_agree": bool(lg_q.argmax() == lg_bf.argmax()),
        "bf16_logits_sha": _sha(lg_bf), "int8_logits_sha": _sha(lg_q),
        "bf16_norm": float(lg_bf.float().norm()), "int8_norm": float(lg_q.float().norm()),
        "exit_code": 0,
    }
    valid = bool(t_bf > 0 and t_q > 0 and rel == rel and res["bf16_norm"] > 0 and res["int8_norm"] > 0)
    if not valid:
        res["exit_code"] = 1
        res["invalid_reason"] = "non-positive timing, zero norm, or non-finite rel-L2"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
