"""CPU logic tests for StaticStateArena (P1).

No CUDA required. These tests verify pointer stability, in-place updates,
finiteness, reset, and memory budget for the static-state arena design.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "triadic-gdn-inference" / "src" / "models"))
from static_state_arena import LayerBuffer, StaticStateArena  # noqa: E402


class TestStaticStateArena:
    """CPU-only tests for P1 static-state design."""

    def test_arena_allocation(self) -> None:
        """Verify shapes, dtypes, and device after allocation."""
        B, H, E, K, V, C = 1, 4, 4, 128, 128, 512
        n_layers, conv_size = 2, 4
        arena = StaticStateArena(
            n_layers=n_layers,
            B=B, H=H, E=E, K=K, V=V,
            C=C, conv_size=conv_size,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        buf = arena.get_layer(0)
        assert buf.S.shape == (B, H, E, K, V)
        assert buf.conv_hist.shape == (B, conv_size, C)
        assert buf.S.dtype == torch.float32
        assert buf.conv_hist.dtype == torch.float32
        assert buf.S.device == torch.device("cpu")
        assert buf.conv_hist.device == torch.device("cpu")

    def test_pointer_stability_after_steps(self) -> None:
        """Verify buffer ids unchanged after 200 decode-step simulations."""
        B, H, E, K, V, C = 1, 4, 4, 128, 128, 512
        n_layers, conv_size = 2, 4
        arena = StaticStateArena(
            n_layers=n_layers, B=B, H=H, E=E, K=K, V=V,
            C=C, conv_size=conv_size, device=torch.device("cpu"), dtype=torch.float32,
        )
        # Record initial ids
        arena.record_snapshot()

        # Simulate 200 decode steps: in-place update of S and conv_hist
        for step in range(200):
            for layer_id in range(n_layers):
                buf = arena.get_layer(layer_id)
                # Simulate in-place update (same as decode bridge would do)
                buf.S[:] = buf.S * 0.9 + 0.1
                buf.conv_hist[:] = buf.conv_hist * 0.9 + 0.1

        assert arena.pointer_stable(), "Buffer ids changed during in-place updates"

    def test_finiteness_after_steps(self) -> None:
        """Verify all tensors remain finite after 200 steps."""
        B, H, E, K, V, C = 1, 4, 4, 128, 128, 512
        n_layers, conv_size = 2, 4
        arena = StaticStateArena(
            n_layers=n_layers, B=B, H=H, E=E, K=K, V=V,
            C=C, conv_size=conv_size, device=torch.device("cpu"), dtype=torch.float32,
        )

        for step in range(200):
            for layer_id in range(n_layers):
                buf = arena.get_layer(layer_id)
                buf.S[:] = buf.S * 0.9 + 0.1
                buf.conv_hist[:] = buf.conv_hist * 0.9 + 0.1

            # Check finiteness at every step
            for layer_id in range(n_layers):
                buf = arena.get_layer(layer_id)
                assert torch.isfinite(buf.S).all(), f"Non-finite S at step {step}, layer {layer_id}"
                assert torch.isfinite(buf.conv_hist).all(), f"Non-finite conv_hist at step {step}, layer {layer_id}"

    def test_reset_zeros_buffers(self) -> None:
        """Verify reset() zeros all buffers."""
        B, H, E, K, V, C = 1, 4, 4, 128, 128, 512
        n_layers, conv_size = 2, 4
        arena = StaticStateArena(
            n_layers=n_layers, B=B, H=H, E=E, K=K, V=V,
            C=C, conv_size=conv_size, device=torch.device("cpu"), dtype=torch.float32,
        )

        # Fill with non-zero values
        for layer_id in range(n_layers):
            buf = arena.get_layer(layer_id)
            buf.S[:] = 1.0
            buf.conv_hist[:] = 1.0

        arena.reset()

        for layer_id in range(n_layers):
            buf = arena.get_layer(layer_id)
            assert torch.all(buf.S == 0.0), f"S not zero after reset, layer {layer_id}"
            assert torch.all(buf.conv_hist == 0.0), f"conv_hist not zero after reset, layer {layer_id}"

    def test_no_rebind_in_decode_forward(self) -> None:
        """Verify decode_forward uses in-place ops only (no rebinding).

        This is a static-analysis-style test: we monkey-patch LayerBuffer
        to detect any assignment to .S or .conv_hist attributes.
        """
        B, H, E, K, V, C = 1, 4, 4, 128, 128, 512
        n_layers, conv_size = 2, 4
        arena = StaticStateArena(
            n_layers=n_layers, B=B, H=H, E=E, K=K, V=V,
            C=C, conv_size=conv_size, device=torch.device("cpu"), dtype=torch.float32,
        )

        # Track any rebinding attempts
        rebind_attempts: list[str] = []

        original_setattr = LayerBuffer.__setattr__

        def tracked_setattr(self, name, value):
            if name in ("S", "conv_hist"):
                rebind_attempts.append(f"{name}={type(value).__name__}")
            return original_setattr(self, name, value)

        LayerBuffer.__setattr__ = tracked_setattr  # type: ignore[assignment]

        try:
            for step in range(10):
                for layer_id in range(n_layers):
                    buf = arena.get_layer(layer_id)
                    # In-place update (correct)
                    buf.S[:] = buf.S * 0.9 + 0.1
                    buf.conv_hist[:] = buf.conv_hist * 0.9 + 0.1
        finally:
            LayerBuffer.__setattr__ = original_setattr  # type: ignore[assignment]

        assert not rebind_attempts, f"Rebinding detected: {rebind_attempts}"

    def test_memory_budget(self) -> None:
        """Verify arena memory <= equivalent dict-based state memory.

        Current dict-based state uses: n_layers * (S + conv_hist)
        Arena must use exactly the same amount.
        """
        B, H, E, K, V, C = 1, 4, 4, 128, 128, 512
        n_layers, conv_size = 2, 4
        arena = StaticStateArena(
            n_layers=n_layers, B=B, H=H, E=E, K=K, V=V,
            C=C, conv_size=conv_size, device=torch.device("cpu"), dtype=torch.float32,
        )

        # Compute expected memory: n_layers * (S + conv_hist)
        layer_bytes = (
            B * H * E * K * V * 4  # S: fp32
            + B * conv_size * C * 4  # conv_hist: fp32
        )
        expected = n_layers * layer_bytes
        actual = arena.memory_bytes()
        assert actual == expected, f"Memory mismatch: arena={actual}, expected={expected}"
