"""Cross-model Direction-B checks: fused short-conv kernel at three geometries.

All cases are synthetic random tensors (no checkpoint is instantiated):
E4 width C=3136/D=128, GDN-340M/Kestrel width C=3072/D=256, and a wide probe
C=6144/D=512. CONV=4, all channels SiLU; the comparison is against the
script's own torch_chain reference, not an independent numerical oracle.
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
from fused_conv_update import fused_conv_update  # noqa: E402


def torch_chain(proj, hist, weight, act):
    h = torch.cat([hist, proj], dim=1)
    w = weight.T.to(proj.dtype)
    conv = (h * w[None, :, :]).sum(dim=1)
    conv[:, :act] = torch.nn.functional.silu(conv[:, :act])
    hist[:] = h[:, 1:, :].detach().clone()
    return conv


def cmp(a, b):
    a32, b32 = a.float(), b.float()
    d = a32 - b32
    return {"rel_l2": torch.linalg.vector_norm(d).item() / torch.linalg.vector_norm(b32).clamp_min(1e-12).item(),
            "max_abs": d.abs().max().item()}


def bench(fn, warmup=30, iters=100):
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
    ap.add_argument("--geometries", default="3136:3072:4:128,3072:3072:4:256,6144:6144:4:512")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    import time
    res = {"schema": "p4_cross_model_conv_v2",
           "run_id": time.strftime("%Y%m%d_%H%M%S"),
           "dtype": "torch.bfloat16",
           "geometry_note": "all cases synthetic (no checkpoint); reference is the script's torch_chain",
           "timing_note": "30 warmups + 100 event-timed iterations; upper median; one run per width; reference arm benched first",
           "cases": []}
    torch.manual_seed(20261208)
    for spec in args.geometries.split(","):
        C, ACT, CONV, D = (int(x) for x in spec.split(":"))
        dtype = torch.bfloat16
        proj1 = torch.randn(1, C, device="cuda", dtype=dtype).unsqueeze(1)  # [B,1,C]
        p = proj1.squeeze(1)
        h_ref = torch.randn(1, CONV - 1, C, device="cuda", dtype=dtype)
        h_f = h_ref.clone()
        w = torch.randn(C, CONV, device="cuda", dtype=dtype)
        o_ref = torch_chain(proj1, h_ref, w, ACT)
        o_f = fused_conv_update(p, h_f, w, ACT)
        oc = cmp(o_f, o_ref); hc = cmp(h_f, h_ref)
        t_t = bench(lambda: torch_chain(proj1, h_ref, w, ACT))
        t_f = bench(lambda: fused_conv_update(p, h_f, w, ACT))
        case = {"C": C, "ACT": ACT, "CONV": CONV, "head_dim": D,
                "out": oc, "hist": hc, "pass": oc["rel_l2"] <= 1e-3 and hc["rel_l2"] <= 1e-3,
                "torch_ms": t_t, "fused_ms": t_f, "speedup": t_t / t_f if t_f > 0 else 0.0}
        res["cases"].append(case)
        print(f"[X-CONV] C={C} D={D}: rel_l2={oc['rel_l2']:.2e} torch={t_t:.4f}ms fused={t_f:.4f}ms x{case['speedup']:.2f}", flush=True)
    res["all_pass"] = all(c["pass"] for c in res["cases"])
    res["exit_code"] = 0 if res["all_pass"] else 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
