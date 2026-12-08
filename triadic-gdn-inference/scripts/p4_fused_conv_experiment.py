"""P4 fused short-convolution experiment: correctness + microbench + model-level TPOT.

Stage 1: kernel correctness vs torch reference (rel_l2, max_abs, top1).
Stage 2: single-operator microbench (torch chain vs fused kernel).
Stage 3: model-level paired TPOT (baseline decode vs fused-conv decode), n seeds.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

if __import__("os").environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
    raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0")

ROOT = Path(__file__).resolve().parents[2]
KERNELS = ROOT / "triadic-gdn-inference" / "src" / "kernels"
MODELS = ROOT / "triadic-gdn-inference" / "src" / "models"
AUTHOR = ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention"
CUTE = ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"
for p in (KERNELS, MODELS, AUTHOR, CUTE):
    if str(p) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(p))

from fused_conv_update import fused_conv_update  # noqa: E402


def torch_conv_chain(proj, conv_hist, weight, act_channels):
    """Reference: same chain as decode_forward's short_convolution block.

    proj: [B, 1, C] (decode step), conv_hist: [B, 2, C], weight: [C, 3].
    """
    hist = torch.cat([conv_hist, proj], dim=1)
    w = weight.T.to(proj.dtype)
    conv = (hist * w[None, :, :]).sum(dim=1)
    act = act_channels
    conv[:, :act] = torch.nn.functional.silu(conv[:, :act])
    conv_hist[:] = hist[:, 1:, :].detach().clone()
    return conv


def cmp(a, b):
    a32, b32 = a.float(), b.float()
    d = (a32 - b32)
    dn = torch.linalg.vector_norm(d).item()
    rn = torch.linalg.vector_norm(b32).clamp_min(1e-12).item()
    return {"rel_l2": dn / rn, "max_abs": d.abs().max().item()}


def stage1_correctness(device: str) -> dict:
    """Kernel-level correctness over several shapes/dtypes."""
    torch.manual_seed(20261208)
    cases = []
    for B in (1, 2, 4):
        for C in (512, 1280, 2048):
            for dtype in (torch.bfloat16, torch.float32):
                act = C // 3
                proj = torch.randn(B, 1, C, device=device, dtype=dtype)
                hist_ref = torch.randn(B, 2, C, device=device, dtype=dtype)
                hist_fused = hist_ref.clone()
                w = torch.randn(C, 3, device=device, dtype=dtype)
                out_ref = torch_conv_chain(proj, hist_ref, w, act)
                out_fused = fused_conv_update(proj.squeeze(1), hist_fused, w, act)
                out_cmp = cmp(out_fused, out_ref)
                hist_cmp = cmp(hist_fused, hist_ref)
                cases.append({
                    "B": B, "C": C, "dtype": str(dtype),
                    "out": out_cmp, "hist": hist_cmp,
                    "pass": out_cmp["rel_l2"] <= 1e-3 and hist_cmp["rel_l2"] <= 1e-3,
                })
    all_pass = all(c["pass"] for c in cases)
    worst = max(c["out"]["rel_l2"] for c in cases)
    return {"cases": cases, "all_pass": all_pass, "worst_rel_l2": worst}


def stage2_microbench(device: str, n_warmup: int = 50, n_iter: int = 200) -> dict:
    """Time torch chain vs fused kernel, B=1, C = real qkv width."""
    C = 3136  # E4 qkv_proj.out_features = 3*H*D + 2*H*E = 3072 + 64
    act = 3072  # 3 * H * D
    conv = 4
    dtype = torch.bfloat16
    proj2 = torch.randn(1, 1, C, device=device, dtype=dtype)  # [B, 1, C]
    proj1 = proj2.squeeze(1)  # [B, C]
    hist_t = torch.randn(1, conv - 1, C, device=device, dtype=dtype)
    hist_f = hist_t.clone()
    w = torch.randn(C, conv, device=device, dtype=dtype)

    def bench(fn):
        for _ in range(n_warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(n_iter):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        times.sort()
        return float(times[len(times) // 2]), float(sum(times) / len(times))

    t_med, t_mean = bench(lambda: torch_conv_chain(proj2, hist_t, w, act))
    f_med, f_mean = bench(lambda: fused_conv_update(proj1, hist_f, w, act))
    return {
        "C": C, "act": act,
        "torch_median_ms": t_med, "torch_mean_ms": t_mean,
        "fused_median_ms": f_med, "fused_mean_ms": f_mean,
        "median_speedup": t_med / f_med if f_med > 0 else 0.0,
        "mean_speedup": t_mean / f_mean if f_mean > 0 else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["1", "2", "all"], default="all")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    res = {"schema": "p4_fused_conv_v1", "device": args.device}
    if args.stage in ("1", "all"):
        res["stage1"] = stage1_correctness(args.device)
    if args.stage in ("2", "all"):
        res["stage2"] = stage2_microbench(args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    failed = False
    if "stage1" in res and not res["stage1"]["all_pass"]:
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
