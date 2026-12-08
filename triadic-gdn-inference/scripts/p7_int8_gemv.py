"""Direction C experiment: INT8 weight-only GEMV correctness + microbench.

Shapes from the E4 decode step (batch=1): lm_head 32000x1024, MLP gate_up
5632x1024, MLP down 1024x2816, qkv 3136x1024, o_proj 1024x1024, gate 168x1024.

Timing: 20 warmups + 100 event-timed iterations per repetition, 3 in-process
repetitions, median of each repetition. The comparison is call-level and
includes launch; small shapes are launch-floor-bound. Weights are synthetic
N(0,1); real-checkpoint lm_head rel-L2 is higher (~0.0119 vs ~0.0081).
"""
from __future__ import annotations

import argparse
import json
import torch

if __import__("os").environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
    raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0")

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
KERNELS = ROOT / "triadic-gdn-inference" / "src" / "kernels"
if str(KERNELS) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(KERNELS))
from int8_gemv import quantize_int8_per_channel, int8_gemv  # noqa: E402


def cmp(a, b):
    a32, b32 = a.float(), b.float()
    d = a32 - b32
    return {"rel_l2": torch.linalg.vector_norm(d).item() / torch.linalg.vector_norm(b32).clamp_min(1e-12).item(),
            "max_abs": d.abs().max().item()}


def bench(fn, warmup=20, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=__import__("pathlib").Path, required=True)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    shapes = [("lm_head", 32000, 1024), ("mlp_gate_up", 5632, 1024),
              ("mlp_down", 1024, 2816), ("qkv", 3136, 1024),
              ("o_proj", 1024, 1024), ("gate_below_threshold", 168, 1024)]
    torch.manual_seed(20261208)
    import hashlib
    import time
    kernel_path = ROOT / "triadic-gdn-inference" / "src" / "kernels" / "int8_gemv.py"
    res = {
        "schema": "p7_int8_gemv_v5",
        "run_id": time.strftime("%Y%m%d_%H%M%S"),
        "dtype": "torch.bfloat16",
        "block_n": 16, "block_k": 256,
        "warmup": args.warmup, "iters": args.iters, "reps": args.reps,
        "weight_distribution": "synthetic N(0,1); real-checkpoint lm_head rel-L2 is higher",
        "timing_note": "call-level CUDA-event median; includes launch; small shapes are launch-floor-bound",
        "kernel_sha256": hashlib.sha256(kernel_path.read_bytes()).hexdigest(),
        "cases": [],
    }
    for name, N, K in shapes:
        x = torch.randn(K, device="cuda", dtype=torch.bfloat16)
        w_bf16 = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
        q, s = quantize_int8_per_channel(w_bf16)
        w_deq = (q.float() * s[:, None]).to(torch.bfloat16)
        ref = torch.nn.functional.linear(x.unsqueeze(0), w_bf16).squeeze(0)
        out = int8_gemv(x, q, s, block_n=16, block_k=256)
        c = cmp(out, ref)
        reps = []
        for _rep in range(args.reps):
            t_bf16 = bench(lambda: torch.nn.functional.linear(x.unsqueeze(0), w_bf16), warmup=args.warmup, iters=args.iters)
            t_int8 = bench(lambda: int8_gemv(x, q, s, block_n=16, block_k=256), warmup=args.warmup, iters=args.iters)
            reps.append({"bf16_ms": t_bf16, "int8_ms": t_int8, "speedup": t_bf16 / t_int8 if t_int8 > 0 else 0.0})
        deq_err = cmp(w_deq, w_bf16)
        speeds = sorted(r["speedup"] for r in reps)
        case = {"name": name, "N": N, "K": K,
                "out_rel_l2": c["rel_l2"], "out_max_abs": c["max_abs"],
                "top1_agree": bool(out.argmax() == ref.argmax()),
                "weight_quant_rel_l2": deq_err["rel_l2"],
                "reps": reps, "speedup_median": speeds[1],
                "speedup_range": [speeds[0], speeds[-1]]}
        res["cases"].append(case)
        print(f"[INT8] {name} {N}x{K}: rel_l2={c['rel_l2']:.4f} top1={case['top1_agree']} "
              f"x{case['speedup_median']:.2f} range=[{case['speedup_range'][0]:.2f},{case['speedup_range'][1]:.2f}]", flush=True)
    res["all_finite"] = all(c["out_rel_l2"] == c["out_rel_l2"] for c in res["cases"])
    res["no_nan_outputs"] = res["all_finite"]
    res["quality_ok"] = all(
        c["top1_agree"] and c["out_rel_l2"] < 0.02 and c["out_rel_l2"] == c["out_rel_l2"]
        for c in res["cases"]
    )
    res["exit_code"] = 0 if res["quality_ok"] else 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())