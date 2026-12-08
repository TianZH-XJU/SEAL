"""P4: fused short-convolution + state-shift + SiLU kernel for Triadic GDN decode.

Replaces this per-layer chain (5 kernel launches):
    hist = torch.cat([conv_hist, proj], dim=1)       # copy
    conv = (hist * w[None, :, :]).sum(dim=1)         # elementwise mul + reduce
    conv[:, :act] = F.silu(conv[:, :act])            # elementwise silu
    conv_hist[:] = hist[:, 1:, :]                    # copy (shift)

with ONE Triton kernel that:
  - reads the (CONV-1) history rows + current projection + per-channel weights
  - computes the depthwise causal convolution
  - applies SiLU to the first `act_channels`
  - writes the convolution output
  - shifts the history buffer in place (hist[k] <- hist[k+1], last <- proj)

Semantics match `CausalConv.forward` for decode mode (T=1), including
per-product rounding to the compute dtype before the FP32 reduction.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_conv_update_kernel(
    HIST, PROJ, W, OUT,
    C: tl.constexpr,
    ACT: tl.constexpr,
    CONV: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C
    DT = OUT.dtype.element_ty

    # Accumulate products in FP32, but round each product to DT to match the
    # reference `(hist * w).sum(dim=1)` which rounds the elementwise product
    # tensor before reducing.
    conv_sum = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for k in tl.static_range(CONV - 1):
        hk = tl.load(HIST + b * (CONV - 1) * C + k * C + c, mask=mask, other=0.0).to(tl.float32)
        wk = tl.load(W + c * CONV + k, mask=mask, other=0.0).to(tl.float32)
        conv_sum += (hk * wk).to(DT).to(tl.float32)
    p = tl.load(PROJ + b * C + c, mask=mask, other=0.0).to(tl.float32)
    wlast = tl.load(W + c * CONV + (CONV - 1), mask=mask, other=0.0).to(tl.float32)
    conv_sum += (p * wlast).to(DT).to(tl.float32)

    # Reference rounds the sum to DT before applying SiLU.
    conv = conv_sum.to(DT).to(tl.float32)
    silu = conv * tl.sigmoid(conv)
    conv = tl.where(c < ACT, silu, conv)
    tl.store(OUT + b * C + c, conv.to(DT), mask=mask)

    # In-place history shift, low to high to avoid overwriting unread rows.
    for k in tl.static_range(CONV - 2):
        hk1 = tl.load(HIST + b * (CONV - 1) * C + (k + 1) * C + c, mask=mask, other=0.0)
        tl.store(HIST + b * (CONV - 1) * C + k * C + c, hk1, mask=mask)
    tl.store(HIST + b * (CONV - 1) * C + (CONV - 2) * C + c, p.to(DT), mask=mask)


def fused_conv_update(
    proj: torch.Tensor,
    conv_hist: torch.Tensor,
    weight: torch.Tensor,
    act_channels: int,
    block_c: int = 512,
) -> torch.Tensor:
    """Fused causal conv + SiLU + in-place history update.

    Args:
        proj: [B, C] current projection (bf16/fp16/fp32)
        conv_hist: [B, CONV-1, C] mutable history buffer (updated in place)
        weight: [C, CONV] depthwise conv weights
        act_channels: number of leading channels receiving SiLU
        block_c: channel block size

    Returns:
        out: [B, C] convolution output
    """
    if proj.dim() != 2 or conv_hist.dim() != 3 or weight.dim() != 2:
        raise ValueError(
            f"expected proj [B,C], conv_hist [B,CONV-1,C], weight [C,CONV]; "
            f"got {tuple(proj.shape)}, {tuple(conv_hist.shape)}, {tuple(weight.shape)}"
        )
    B, C = proj.shape
    CONV = weight.shape[1]
    if weight.shape[0] != C:
        raise ValueError(f"weight has {weight.shape[0]} rows, expected C={C}")
    if tuple(conv_hist.shape) != (B, CONV - 1, C):
        raise ValueError(
            f"conv_hist shape {tuple(conv_hist.shape)} != {(B, CONV - 1, C)}"
        )
    if conv_hist.dtype != proj.dtype or weight.dtype != proj.dtype:
        raise TypeError(
            f"fused_conv_update requires matching dtypes: proj={proj.dtype}, "
            f"conv_hist={conv_hist.dtype}, weight={weight.dtype}"
        )
    if not weight.is_contiguous():
        raise ValueError("fused_conv_update requires contiguous weight [C, CONV]")
    if not conv_hist.is_contiguous() or not proj.is_contiguous():
        raise ValueError("fused_conv_update requires contiguous proj and conv_hist")
    out = torch.empty_like(proj)
    grid = (B, triton.cdiv(C, block_c))
    _fused_conv_update_kernel[grid](
        conv_hist, proj, weight, out,
        C=C, ACT=act_channels, CONV=CONV, BLOCK_C=block_c,
    )
    return out
