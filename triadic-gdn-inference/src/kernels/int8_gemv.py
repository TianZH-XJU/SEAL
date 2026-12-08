"""Direction C: INT8 weight-only GEMV for batch-1 decode (SM86).

Per-output-channel symmetric INT8 weights, BF16/FP32 activations, FP32
accumulation, on-the-fly dequantization. Halves weight bytes versus BF16,
targeting the weight-streaming bottleneck identified in Phase I.

Layout:
  X:     [K] activations (bf16/fp16/fp32)
  W:     [N, K] int8 weights (row-major)
  SCALE: [N] fp32 per-output-channel dequant scale
  OUT:   [N] output
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _int8_gemv_kernel(
    X, W, SCALE, OUT,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    noff = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        koff = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(X + koff, mask=koff < K, other=0.0).to(tl.float32)
        w = tl.load(
            W + noff[:, None] * K + koff[None, :],
            mask=(noff[:, None] < N) & (koff[None, :] < K),
            other=0,
        )
        acc += tl.sum(w.to(tl.float32) * x[None, :], axis=1)
    s = tl.load(SCALE + noff, mask=noff < N, other=0.0).to(tl.float32)
    tl.store(OUT + noff, (acc * s).to(OUT.dtype.element_ty), mask=noff < N)


def quantize_int8_per_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT8 quantization of a [N, K] weight."""
    w32 = w.detach().float()
    scale = w32.abs().amax(dim=1).clamp_min(1e-12) / 127.0
    q = torch.round(w32 / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def int8_gemv(x: torch.Tensor, w_int8: torch.Tensor, scale: torch.Tensor,
              block_n: int = 8, block_k: int = 256) -> torch.Tensor:
    """x: [K] or [1, K]; returns [N] or [1, N] matching x's leading shape."""
    if x.dim() not in (1, 2) or (x.dim() == 2 and x.shape[0] != 1):
        raise ValueError(f"int8_gemv expects [K] or [1,K], got {tuple(x.shape)}")
    if w_int8.dim() != 2 or scale.dim() != 1:
        raise ValueError("int8_gemv expects int8 weight [N,K] and scale [N]")
    squeeze = x.dim() == 1
    x2 = x.reshape(-1)
    K = x2.numel()
    N = w_int8.shape[0]
    if w_int8.shape[1] != K or scale.numel() != N:
        raise ValueError(
            f"shape mismatch: x K={K}, w={tuple(w_int8.shape)}, scale={tuple(scale.shape)}"
        )
    if not x2.is_contiguous() or not w_int8.is_contiguous() or not scale.is_contiguous():
        raise ValueError("int8_gemv requires contiguous x, w_int8, scale")
    out = torch.empty(N, device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(N, block_n),)
    _int8_gemv_kernel[grid](
        x2, w_int8, scale, out,
        K=K, N=N, BLOCK_N=block_n, BLOCK_K=block_k,
    )
    return out if squeeze else out.unsqueeze(0)
