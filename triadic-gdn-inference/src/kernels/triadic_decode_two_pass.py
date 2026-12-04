"""Two-pass Triton baseline for Triadic GDN recurrent decode.

This is the FAIR performance baseline, not the research contribution. It
performs two full state reads per token:

  pass 1: decayed-state key contraction -> delta scratch
  pass 2: decayed-state query contraction, output, state update/writeback

Math is identical to FLA `naive_recurrent_triadic_gdn`; no joint key/query
tensor is materialised, but the state is read twice.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _pass1_delta(
    S, K, K2, G, BETA, VIN, DELTA,
    E: tl.constexpr, KD: tl.constexpr, VD: tl.constexpr,
    SCALE: tl.constexpr, BLOCK_EK: tl.constexpr, BLOCK_V: tl.constexpr,
):
    bh = tl.program_id(0)
    voff = tl.program_id(1) * BLOCK_V + tl.arange(0, BLOCK_V)
    ek = tl.arange(0, BLOCK_EK)
    e = ek // KD
    kk = ek % KD
    m_ek = ek < E * KD
    m_v = voff < VD
    addr = bh * E * KD * VD + ek[:, None] * VD + voff[None, :]
    s = tl.load(S + addr, mask=m_ek[:, None] & m_v[None, :], other=0.0)
    g = tl.load(G + bh * E + e, mask=m_ek, other=0.0)
    sd = s * tl.exp(g[:, None])
    k = tl.load(K + bh * KD + kk, mask=m_ek, other=0.0).to(tl.float32)
    k2 = tl.load(K2 + bh * E + e, mask=m_ek, other=0.0)
    kappa = k2 * k
    c_k = tl.sum(sd * kappa[:, None], axis=0)
    v = tl.load(VIN + bh * VD + voff, mask=m_v, other=0.0).to(tl.float32)
    beta = tl.load(BETA + bh).to(tl.float32)
    delta = beta * (v - c_k)
    tl.store(DELTA + bh * VD + voff, delta, mask=m_v)


@triton.jit
def _pass2_update(
    S, K, K2, Q, Q2, G, DELTA, OUT,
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
    s = tl.load(S + addr, mask=m_ek[:, None] & m_v[None, :], other=0.0)
    g = tl.load(G + bh * E + e, mask=m_ek, other=0.0)
    sd = s * tl.exp(g[:, None])
    k = tl.load(K + bh * KD + kk, mask=m_ek, other=0.0).to(tl.float32)
    k2 = tl.load(K2 + bh * E + e, mask=m_ek, other=0.0)
    q = tl.load(Q + bh * KD + kk, mask=m_ek, other=0.0).to(tl.float32) * SCALE
    q2 = tl.load(Q2 + bh * E + e, mask=m_ek, other=0.0)
    c_q = tl.sum(sd * (q2 * q)[:, None], axis=0)

    kidx = tl.arange(0, BLOCK_K)
    q_one = tl.load(Q + bh * KD + kidx, mask=kidx < KD, other=0.0).to(tl.float32) * SCALE
    k_one = tl.load(K + bh * KD + kidx, mask=kidx < KD, other=0.0).to(tl.float32)
    qk = tl.sum(q_one * k_one, axis=0)
    eidx = tl.arange(0, BLOCK_E)
    q2_one = tl.load(Q2 + bh * E + eidx, mask=eidx < E, other=0.0)
    k2_one = tl.load(K2 + bh * E + eidx, mask=eidx < E, other=0.0)
    q2k2 = tl.sum(q2_one * k2_one, axis=0)

    delta = tl.load(DELTA + bh * VD + voff, mask=m_v, other=0.0)
    o = c_q + qk * q2k2 * delta
    s_new = sd + (k2 * k)[:, None] * delta[None, :]
    tl.store(S + addr, s_new, mask=m_ek[:, None] & m_v[None, :])
    tl.store(OUT + bh * VD + voff, o.to(OUT.dtype.element_ty), mask=m_v)


def triadic_decode_two_pass(q, k, v, q2, k2, g, beta, state,
                            scale: float | None = None,
                            block_v: int = 8, num_warps: int = 4):
    """One recurrent decode step. All inputs are [B,H,...] / state [B,H,E,K,V]."""
    if not (q.is_cuda and state.is_cuda):
        raise ValueError("two-pass kernel requires CUDA tensors")
    B, H, K = q.shape
    V = v.shape[-1]
    E = k2.shape[-1]
    if state.shape != (B, H, E, K, V):
        raise ValueError(f"bad state shape {tuple(state.shape)}")
    scale = (K ** -0.5) if scale is None else float(scale)
    out = torch.empty_like(v)
    delta = torch.empty((B, H, V), device=v.device, dtype=torch.float32)
    grid = (B * H, triton.cdiv(V, block_v))
    _pass1_delta[grid](
        state, k, k2, g, beta, v, delta,
        E=E, KD=K, VD=V, SCALE=scale,
        BLOCK_EK=triton.next_power_of_2(E * K), BLOCK_V=block_v,
        num_warps=num_warps)
    _pass2_update[grid](
        state, k, k2, q, q2, g, delta, out,
        E=E, KD=K, VD=V, SCALE=scale,
        BLOCK_EK=triton.next_power_of_2(E * K), BLOCK_V=block_v,
        BLOCK_K=triton.next_power_of_2(K), BLOCK_E=triton.next_power_of_2(E),
        num_warps=num_warps)
    return out, state
