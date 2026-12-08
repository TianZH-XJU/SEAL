"""Static-state arena for CUDA Graph capture compatibility.

Design: pre-allocate fixed-address buffers for recurrent state and conv history;
update in-place instead of rebinding. This enables legal CUDA Graph replay in P2.

This module does NOT modify kernel code. It only changes state management in the
decode bridge.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LayerBuffer:
    """Fixed-address buffers for one transformer layer."""
    S: torch.Tensor           # [B, H, E, K, V] recurrent state, fp32
    conv_hist: torch.Tensor   # [B, conv_size, C] convolution history, fp32


class StaticStateArena:
    """Pre-allocated, fixed-address state arena for all layers.

    Invariants:
    1. Buffer addresses never change after allocation.
    2. Updates must be in-place; rebinding raises RuntimeError.
    3. No new tensor allocations during decode (except scratch).
    """

    def __init__(
        self,
        n_layers: int,
        B: int,
        H: int,
        E: int,
        K: int,
        V: int,
        C: int,
        conv_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        conv_dtype: torch.dtype | None = None,
    ) -> None:
        self._device = device
        self._dtype = dtype
        self._conv_dtype = dtype if conv_dtype is None else conv_dtype
        self._layers: dict[int, LayerBuffer] = {}

        for layer_id in range(n_layers):
            S = torch.zeros(B, H, E, K, V, device=device, dtype=dtype)
            conv_hist = torch.zeros(B, conv_size, C, device=device, dtype=self._conv_dtype)
            self._layers[layer_id] = LayerBuffer(S=S, conv_hist=conv_hist)

        # Record initial ids and data pointers for pointer-stability verification
        self._snapshot_ids: dict[int, tuple[int, int]] = {}
        self._snapshot_ptrs: dict[int, tuple[int, int]] = {}
        for layer_id, buf in self._layers.items():
            self._snapshot_ids[layer_id] = (id(buf.S), id(buf.conv_hist))
            self._snapshot_ptrs[layer_id] = (buf.S.data_ptr(), buf.conv_hist.data_ptr())

    def get_layer(self, layer_id: int) -> LayerBuffer:
        """Return fixed-address buffers for one layer."""
        if layer_id not in self._layers:
            raise KeyError(f"layer_id {layer_id} not in arena")
        return self._layers[layer_id]

    def reset(self) -> None:
        """Zero all buffers (call when starting a new sequence)."""
        for buf in self._layers.values():
            buf.S.zero_()
            buf.conv_hist.zero_()

    def pointer_stable(self) -> bool:
        """Verify no rebinding occurred since last snapshot.

        Checks both Python object identity and underlying CUDA data_ptr,
        since CUDA Graph depends on the latter.
        """
        for layer_id, buf in self._layers.items():
            expected_s_id, expected_c_id = self._snapshot_ids[layer_id]
            expected_s_ptr, expected_c_ptr = self._snapshot_ptrs[layer_id]
            if id(buf.S) != expected_s_id or id(buf.conv_hist) != expected_c_id:
                return False
            if buf.S.data_ptr() != expected_s_ptr or buf.conv_hist.data_ptr() != expected_c_ptr:
                return False
        return True

    def record_snapshot(self) -> None:
        """Update pointer-stability snapshot (call after any re-init)."""
        for layer_id, buf in self._layers.items():
            self._snapshot_ids[layer_id] = (id(buf.S), id(buf.conv_hist))
            self._snapshot_ptrs[layer_id] = (buf.S.data_ptr(), buf.conv_hist.data_ptr())

    def memory_bytes(self) -> int:
        """Total allocated memory in bytes."""
        total = 0
        for buf in self._layers.values():
            total += buf.S.element_size() * buf.S.numel()
            total += buf.conv_hist.element_size() * buf.conv_hist.numel()
        return total
