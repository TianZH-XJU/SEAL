"""Diagnostic: Two-pass Triton vs FLA golden (T=1/2, zero/nonzero state)."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "triadic-gdn-inference" / "src" / "kernels"))
from triadic_decode_two_pass import triadic_decode_two_pass  # noqa: E402


def run(golden):
    inp = golden["inputs"]
    B, T, H, K = inp["q"].shape
    V = inp["v"].shape[-1]
    E = inp["k2"].shape[-1]
    state = inp["initial_state"].clone()
    outs = []
    for t in range(T):
        o, state = triadic_decode_two_pass(
            inp["q"][:, t], inp["k"][:, t], inp["v"][:, t],
            inp["q2"][:, t], inp["k2"][:, t], inp["g"][:, t], inp["beta"][:, t],
            state, block_v=8, num_warps=4)
        outs.append(o)
    return torch.stack(outs, dim=1), state


def err(a, b):
    d = (a.float() - b.float()).abs()
    return float(d.max()), float(d.mean()), float(d.max() / b.float().abs().max().clamp_min(1e-12))


for stem in ("golden_T1_E4", "golden_T1_E4_nz", "golden_T2_E4", "golden_T2_E4_nz",
             "golden_T16_E4", "golden_T16_E4_nz", "golden_T128_E4", "golden_T128_E4_nz"):
    g = torch.load(ROOT / "triadic-gdn-inference" / "results" / "correctness" / f"{stem}.pt",
                   weights_only=False)
    o, s = run(g)
    print(stem, "o MaxAE/MAE/Rel", err(o, g["o"]), "S MaxAE/MAE/Rel", err(s, g["S"]),
          "finite", bool(torch.isfinite(o).all() and torch.isfinite(s).all()))
