"""Diagnostic: fused vs FLA golden and two-pass (E4, T=1/2/16/128, _def)."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "triadic-gdn-inference" / "src" / "kernels"))
from triadic_decode_fused import triadic_decode_fused  # noqa: E402
from triadic_decode_two_pass import triadic_decode_two_pass  # noqa: E402

STEMS = [
    "golden_T1_E4", "golden_T1_E4_nz", "golden_T2_E4", "golden_T2_E4_nz",
    "golden_T16_E4", "golden_T16_E4_nz", "golden_T128_E4", "golden_T128_E4_nz",
    "golden_T1_E4_def", "golden_T1_E4_nz_def", "golden_T2_E4_def", "golden_T2_E4_nz_def",
]


def run(golden, fn):
    inp = golden["inputs"]
    T = inp["q"].shape[1]
    state = inp["initial_state"].clone()
    outs = []
    for t in range(T):
        o, state = fn(inp["q"][:, t], inp["k"][:, t], inp["v"][:, t],
                      inp["q2"][:, t], inp["k2"][:, t], inp["g"][:, t],
                      inp["beta"][:, t], state, block_v=8, num_warps=4)
        outs.append(o)
    return torch.stack(outs, dim=1), state


def err(a, b):
    d = (a.float() - b.float()).abs()
    return float(d.max()), float(d.mean())


for stem in STEMS:
    g = torch.load(ROOT / "triadic-gdn-inference" / "results" / "correctness" / f"{stem}.pt",
                   weights_only=False)
    of, sf = run(g, triadic_decode_fused)
    ot, st = run(g, triadic_decode_two_pass)
    print(stem,
          "fused_o", err(of, g["o"]), "fused_S", err(sf, g["S"]),
          "two_pass_o", err(ot, g["o"]), "fused_vs_2p", err(of, ot),
          "finite", bool(torch.isfinite(of).all() and torch.isfinite(sf).all()))
