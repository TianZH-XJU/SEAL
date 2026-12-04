"""Two-pass Triton baseline must match FLA golden output and final state."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "triadic-gdn-inference" / "src" / "kernels"))
from triadic_decode_two_pass import triadic_decode_two_pass  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
CORRECTNESS = ROOT / "triadic-gdn-inference" / "results" / "correctness"


def _run(golden):
    inp = golden["inputs"]
    T = inp["q"].shape[1]
    state = inp["initial_state"].clone()
    outs = []
    for t in range(T):
        o, state = triadic_decode_two_pass(
            inp["q"][:, t], inp["k"][:, t], inp["v"][:, t],
            inp["q2"][:, t], inp["k2"][:, t], inp["g"][:, t], inp["beta"][:, t],
            state, block_v=8, num_warps=4)
        outs.append(o)
    return torch.stack(outs, dim=1), state


@pytest.mark.parametrize("stem", [
    "golden_T1_E4", "golden_T1_E4_nz", "golden_T2_E4", "golden_T2_E4_nz",
    "golden_T16_E4", "golden_T16_E4_nz", "golden_T128_E4", "golden_T128_E4_nz",
])
def test_two_pass_matches_fla(stem):
    g = torch.load(CORRECTNESS / f"{stem}.pt", weights_only=False)
    o, s = _run(g)
    assert o.shape == g["o"].shape and s.shape == g["S"].shape
    assert o.dtype == g["o"].dtype
    assert bool(torch.isfinite(o).all() and torch.isfinite(s).all())
    assert (o.float() - g["o"].float()).abs().max() <= 5e-7
    assert (s - g["S"]).abs().max() <= 3e-8
