"""Fused single-read kernel: three-way correctness vs FLA golden and Two-pass."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "triadic-gdn-inference" / "src" / "kernels"))
from triadic_decode_fused import triadic_decode_fused  # noqa: E402
from triadic_decode_two_pass import triadic_decode_two_pass  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
CORRECTNESS = ROOT / "triadic-gdn-inference" / "results" / "correctness"

STABLE = [
    "golden_T1_E4", "golden_T1_E4_nz", "golden_T2_E4", "golden_T2_E4_nz",
    "golden_T16_E4", "golden_T16_E4_nz", "golden_T128_E4", "golden_T128_E4_nz",
]
DEFAULT_SCALE = [
    "golden_T1_E4_def", "golden_T1_E4_nz_def",
    "golden_T2_E4_def", "golden_T2_E4_nz_def",
]


def _run(golden, fn):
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


@pytest.mark.parametrize("stem,tol_o,tol_s", [
    *[(s, 5e-7, 3e-8) for s in STABLE],
    *[(s, 2e-3, 1e-3) for s in DEFAULT_SCALE],
])
def test_fused_three_way(stem, tol_o, tol_s):
    g = torch.load(CORRECTNESS / f"{stem}.pt", weights_only=False)
    of, sf = _run(g, triadic_decode_fused)
    ot, st = _run(g, triadic_decode_two_pass)
    assert of.shape == g["o"].shape and sf.shape == g["S"].shape
    assert bool(torch.isfinite(of).all() and torch.isfinite(sf).all())
    assert (of.float() - g["o"].float()).abs().max() <= tol_o
    assert (sf - g["S"]).abs().max() <= tol_s
    # Both Triton kernels implement the same algebra; identical results prove
    # the fused path did not change the numerics relative to the fair baseline.
    torch.testing.assert_close(of, ot, rtol=0, atol=0)
    torch.testing.assert_close(sf, st, rtol=0, atol=0)


def test_fused_uses_one_state_read_one_write():
    src = (ROOT / "triadic-gdn-inference" / "src" / "kernels"
           / "triadic_decode_fused.py").read_text(encoding="utf-8")
    # One tl.load of S and one tl.store of S inside the single kernel.
    assert src.count("s = tl.load(S + addr") == 1
    assert src.count("tl.store(S + addr") == 1
    assert "_fused_recurrent_decode[grid]" in src
