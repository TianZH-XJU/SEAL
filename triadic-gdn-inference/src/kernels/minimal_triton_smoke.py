"""Stage A smoke kernels: verify SM86 Triton compilation on Windows.

These are intentionally trivial: vector add, row reduction and a masked 2D
tile copy. They are NOT research contributions and are not Triadic GDN code.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _vec_add(X, Y, Z, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0)
    tl.store(Z + offs, x + y, mask=mask)


@triton.jit
def _row_reduce(X, Out, WIDTH, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    vals = tl.load(X + row * WIDTH + cols, mask=mask, other=0.0)
    total = tl.sum(vals.to(tl.float32), axis=0)
    tl.store(Out + row, total)


@triton.jit
def _tile_copy(X, Y, M, N, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    val = tl.load(X + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
    tl.store(Y + rows[:, None] * N + cols[None, :], val, mask=mask)


def vec_add(x: torch.Tensor, y: torch.Tensor, block: int = 256) -> torch.Tensor:
    out = torch.empty_like(x)
    assert x.numel() == y.numel() and x.is_cuda and y.is_cuda
    _vec_add[(triton.cdiv(x.numel(), block),)](x, y, out, x.numel(), BLOCK=block)
    return out


def row_reduce(x: torch.Tensor, block: int | None = None) -> torch.Tensor:
    assert x.ndim == 2 and x.is_cuda
    rows, width = x.shape
    block = block or triton.next_power_of_2(width)
    out = torch.empty((rows,), device=x.device, dtype=torch.float32)
    _row_reduce[(rows,)](x, out, width, BLOCK=block)
    return out


def tile_copy(x: torch.Tensor, bm: int = 16, bn: int = 16) -> torch.Tensor:
    assert x.ndim == 2 and x.is_cuda
    m, n = x.shape
    out = torch.empty_like(x)
    _tile_copy[(triton.cdiv(m, bm), triton.cdiv(n, bn))](x, out, m, n, BM=bm, BN=bn)
    return out
