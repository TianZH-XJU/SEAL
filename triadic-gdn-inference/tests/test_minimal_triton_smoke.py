"""Stage A smoke: minimal Triton kernels must compile and be correct on SM86."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "kernels"))
from minimal_triton_smoke import row_reduce, tile_copy, vec_add  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_device_is_sm86():
    assert torch.cuda.get_device_capability(0) == (8, 6)


def test_vec_add():
    x = torch.randn(4097, device="cuda", dtype=torch.float32)
    y = torch.randn_like(x)
    torch.testing.assert_close(vec_add(x, y), x + y, rtol=1e-6, atol=1e-6)


def test_row_reduce():
    x = torch.randn(7, 513, device="cuda", dtype=torch.float32)
    torch.testing.assert_close(row_reduce(x), x.sum(-1), rtol=1e-5, atol=1e-4)


def test_tile_copy():
    x = torch.randn(33, 17, device="cuda", dtype=torch.float16)
    torch.testing.assert_close(tile_copy(x, bm=16, bn=16), x, rtol=0, atol=0)
