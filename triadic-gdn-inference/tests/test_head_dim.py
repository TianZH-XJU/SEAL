"""Pin the per-instance head_dim derivation used by the E4 bridge."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))
from triadic_gdn_decode import _head_dim  # noqa: E402


class _FakeAttn:
    def __init__(self, qkv_width, n_head):
        self.qkv_sizes = [qkv_width] * 3
        self.n_head = n_head


def test_e4_head_dim_is_128():
    assert _head_dim(_FakeAttn(1024, 8)) == 128


def test_gdn340m_head_dim_is_256():
    assert _head_dim(_FakeAttn(1024, 4)) == 256
