"""Ablation configurations must remain numerically correct."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "triadic-gdn-inference" / "src" / "kernels"))
from triadic_decode_fused import triadic_decode_fused  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
CORRECTNESS = ROOT / "triadic-gdn-inference" / "results" / "correctness"


@pytest.mark.parametrize("block_v,num_warps", [(4, 4), (4, 8), (8, 4), (8, 8), (16, 4), (16, 8)])
@pytest.mark.parametrize("stem", ["golden_T1_E4_nz", "golden_T2_E4_nz"])
def test_ablation_config_matches_golden(block_v, num_warps, stem):
    g = torch.load(CORRECTNESS / f"{stem}.pt", weights_only=False)
    inp = g["inputs"]
    state = inp["initial_state"].clone()
    outs = []
    for t in range(inp["q"].shape[1]):
        o, state = triadic_decode_fused(
            inp["q"][:, t], inp["k"][:, t], inp["v"][:, t],
            inp["q2"][:, t], inp["k2"][:, t], inp["g"][:, t], inp["beta"][:, t],
            state, block_v=block_v, num_warps=num_warps)
        outs.append(o)
    o = torch.stack(outs, dim=1)
    assert bool(torch.isfinite(o).all() and torch.isfinite(state).all())
    assert (o.float() - g["o"].float()).abs().max() <= 5e-7
    assert (state - g["S"]).abs().max() <= 3e-8
