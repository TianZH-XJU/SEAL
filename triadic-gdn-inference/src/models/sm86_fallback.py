"""SM86 fallback for the author's SM90/SM100-only CuTe GDN kernel.

Uses FLA's existing chunkwise Triadic GDN operator for prefill. This is NOT a
new algorithm and NOT a performance contribution; it only lets the real 383M
checkpoint run on RTX 3050 Ti so the fused decode kernel can be integrated.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
FLA = ROOT / "triadic-gdn-inference" / "third_party" / "flash-linear-attention"
if str(FLA) not in sys.path:
    sys.path.insert(0, str(FLA))


def gdn_joint_call_sm86(q, k, v, k2, q2, g, beta, scale, cu_seqlens=None, **_kwargs):
    from fla.ops.triadic_gdn import chunk_triadic_gdn
    out, _ = chunk_triadic_gdn(
        q, k, v, k2, q2, g, beta, scale=scale,
        output_final_state=False, cu_seqlens=cu_seqlens)
    # The author model casts q/k/v to BF16 for the kernel, but its o_proj follows
    # the model dtype (FP32 for the reference conversion check).
    return out.to(v.dtype)


def install(model_module) -> None:
    """Patch the author model module to use the FLA fallback on SM86."""
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    if cap[0] < 9:
        model_module.gdn_joint_call = gdn_joint_call_sm86
