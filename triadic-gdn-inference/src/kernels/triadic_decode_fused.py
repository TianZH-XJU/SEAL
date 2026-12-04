"""Single-read fused recurrent decode kernel for Triadic GDN (E4, SM86).

Research contribution candidate: one state read, one state write, one launch.

For each token:
  Sbar = exp(g) * S
  c^k_v = sum_{e,k} (k2_e k_k) Sbar_{e,k,v}
  c^q_v = sum_{e,k} (q2_e q_k) Sbar_{e,k,v}
  delta_v = beta (v_v - c^k_v)
  o_v = c^q_v + (q_scaled . k) (q2 . k2) delta_v
  S'_{e,k,v} = Sbar_{e,k,v} + (k2_e k_k) delta_v

This is an exact algebraic rearrangement of FLA's recurrence; reduction order
may differ, so bitwise equality is NOT claimed.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_recurrent_decode(
    S, Q, K, VIN, Q2, K2, G, BETA, OUT,
    E: tl.constexpr, KD: tl.constexpr, VD: tl.constexpr,
    SCALE: tl.constexpr, BLOCK_EK: tl.constexpr, BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_E: tl.constexpr,
):
    bh = tl.program_id(0)
    voff = tl.program_id(1) * BLOCK_V + tl.arange(0, BLOCK_V)
    ek = tl.arange(0, BLOCK_EK)
    e = ek // KD
    kk = ek % KD
    m_ek = ek < E * KD
    m_v = voff < VD
    addr = bh * E * KD * VD + ek[:, None] * VD + voff[None, :]

    # The ONLY state read.
    s = tl.load(S + addr, mask=m_ek[:, None] & m_v[None, :], other=0.0)
    g = tl.load(G + bh * E + e, mask=m_ek, other=0.0)
    sbar = s * tl.exp(g[:, None])

    k = tl.load(K + bh * KD + kk, mask=m_ek, other=0.0).to(tl.float32)
    k2 = tl.load(K2 + bh * E + e, mask=m_ek, other=0.0)
    q = tl.load(Q + bh * KD + kk, mask=m_ek, other=0.0).to(tl.float32) * SCALE
    q2 = tl.load(Q2 + bh * E + e, mask=m_ek, other=0.0)
    kappa = k2 * k
    rho = q2 * q
    c_k = tl.sum(sbar * kappa[:, None], axis=0)
    c_q = tl.sum(sbar * rho[:, None], axis=0)

    kidx = tl.arange(0, BLOCK_K)
    q_one = tl.load(Q + bh * KD + kidx, mask=kidx < KD, other=0.0).to(tl.float32) * SCALE
    k_one = tl.load(K + bh * KD + kidx, mask=kidx < KD, other=0.0).to(tl.float32)
    qk = tl.sum(q_one * k_one, axis=0)
    eidx = tl.arange(0, BLOCK_E)
    q2_one = tl.load(Q2 + bh * E + eidx, mask=eidx < E, other=0.0)
    k2_one = tl.load(K2 + bh * E + eidx, mask=eidx < E, other=0.0)
    q2k2 = tl.sum(q2_one * k2_one, axis=0)

    v = tl.load(VIN + bh * VD + voff, mask=m_v, other=0.0).to(tl.float32)
    beta = tl.load(BETA + bh).to(tl.float32)
    delta = beta * (v - c_k)
    o = c_q + qk * q2k2 * delta
    s_new = sbar + kappa[:, None] * delta[None, :]

    # The ONLY state write, in the same pass.
    tl.store(S + addr, s_new, mask=m_ek[:, None] & m_v[None, :])
    tl.store(OUT + bh * VD + voff, o.to(OUT.dtype.element_ty), mask=m_v)


def triadic_decode_fused(q, k, v, q2, k2, g, beta, state,
                         scale: float | None = None,
                         block_v: int = 8, num_warps: int = 4):
    """One fused recurrent decode step: [B,H,...] inputs, [B,H,E,K,V] state."""
    if not (q.is_cuda and state.is_cuda):
        raise ValueError("fused kernel requires CUDA tensors")
    B, H, K = q.shape
    V = v.shape[-1]
    E = k2.shape[-1]
    if state.shape != (B, H, E, K, V):
        raise ValueError(f"bad state shape {tuple(state.shape)}")
    scale = (K ** -0.5) if scale is None else float(scale)
    out = torch.empty_like(v)
    grid = (B * H, triton.cdiv(V, block_v))
    _fused_recurrent_decode[grid](
        state, q, k, v, q2, k2, g, beta, out,
        E=E, KD=K, VD=V, SCALE=scale,
        BLOCK_EK=triton.next_power_of_2(E * K), BLOCK_V=block_v,
        BLOCK_K=triton.next_power_of_2(K), BLOCK_E=triton.next_power_of_2(E),
        num_warps=num_warps)
    return out, state
