"""Real-model prefill/decode bridge for the E4 Triadic GDN checkpoint.

Prefill uses FLA chunk_triadic_gdn (author CuTe kernel is SM90/100 only).
Decode can select: fused (new single-read kernel), two_pass (fair baseline),
or reference (FLA naive recurrence). State layout [B,H,E,K,V]; short conv
history is carried explicitly so decode is a true one-token step.

This is framework-free standalone model integration on Windows.
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.profiler import record_function

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT / "triadic-gdn-inference" / "third_party" / "flash-linear-attention",
          ROOT / "triadic-gdn-inference" / "src" / "kernels"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fla.ops.triadic_gdn import chunk_triadic_gdn, naive_recurrent_triadic_gdn  # noqa: E402
from triadic_decode_fused import triadic_decode_fused  # noqa: E402
from triadic_decode_two_pass import triadic_decode_two_pass  # noqa: E402

CONV_SIZE = 4
_STATE: dict = {}
_MODE = {"value": "fused"}
_FUSED_CONV = {"enabled": False}  # P4 opt-in fused short-convolution kernel

# P1 Static-State Arena support
_ARENA = None  # StaticStateArena | None
_ARENA_LAYER_ID: dict[int, int] = {}  # id(self) -> layer_id in arena
_AUTHOR_MOD = {"mod": None}


def _head_dim(default: int = 128) -> int:
    """Runtime head dimension from the installed author module (128 for E4, 256 for GDN-340M)."""
    m = _AUTHOR_MOD.get("mod")
    return int(getattr(m, "HEAD_DIM", default)) if m is not None else default


# T3 Gate A canonical stage labels. Read-only profiler markers only: they never
# change state write order, tensor values, conv history or kernel math.
STAGE_LABELS = (
    "qkv_projection",
    "short_convolution",
    "gate_projection",
    "recurrent_kernel",
    "output_norm_projection",
    "residual_mlp_rmsnorm",
    "host_dispatch_launch_gap",  # derived in the profiler, not a record_function
)
_STAGE_MARKERS = {"enabled": False}


def enable_stage_markers(enabled: bool = True) -> None:
    """Enable read-only torch.profiler.record_function stage ranges (T3 Gate A)."""
    _STAGE_MARKERS["enabled"] = bool(enabled)


def _mark(stage: str):
    """Return a real trace marker when enabled, a no-op otherwise (T2 default)."""
    if _STAGE_MARKERS["enabled"]:
        return record_function(stage)
    return contextlib.nullcontext()


def set_mode(mode: str) -> None:
    if mode not in ("fused", "two_pass", "reference"):
        raise ValueError(mode)
    _MODE["value"] = mode


def get_mode() -> str:
    return _MODE["value"]


def set_fused_conv(enabled: bool = True) -> None:
    """Enable P4 fused short-convolution kernel (opt-in; default off)."""
    _FUSED_CONV["enabled"] = bool(enabled)


def get_fused_conv() -> bool:
    return _FUSED_CONV["enabled"]


def reset_states() -> None:
    _STATE.clear()


def get_state_snapshot() -> dict:
    """Read-only deep copy of recurrent state + conv history for audit.

    Never call inside a timed/profiled region. Does not mutate `_STATE`.
    """
    return {mid: {"S": rec["S"].detach().clone(),
                  "conv_hist": rec["conv_hist"].detach().clone()}
            for mid, rec in _STATE.items()}


# P1 Static-State Arena API

def set_arena(arena) -> None:  # StaticStateArena | None
    """Set the global static-state arena for decode bridge.
    
    When set, prefill/decode use fixed-address buffers with in-place updates.
    When None, fall back to dict-based state (current behavior).
    """
    global _ARENA, _ARENA_LAYER_ID
    _ARENA = arena
    _ARENA_LAYER_ID.clear()


def get_arena():  # StaticStateArena | None
    """Get the current static-state arena, or None if not set."""
    return _ARENA


def register_layer_in_arena(self, layer_id: int) -> None:
    """Register a TriadicGDN module with the global arena.
    
    Call this after creating the arena and before any prefill/decode.
    """
    if _ARENA is None:
        return
    _ARENA_LAYER_ID[id(self)] = layer_id


def _gate_parts(self, x, B, T):
    H, D, E = self.n_head, _head_dim(), self.E
    decay_in, beta_in, gate_in = self.gate_proj(x).split(self.gate_sizes, dim=-1)
    log_alpha = -(self.A_log.float().exp().view(H, E)
                  * F.softplus(decay_in.float().view(B, T, H, E)
                               + self.decay_bias.float().view(H, E)))
    return log_alpha, beta_in.sigmoid().float(), gate_in


def _project(self, x, B, T):
    H, D, E = self.n_head, _head_dim(), self.E
    proj = self.qkv_proj(x)
    conv = self.qkv_conv1d(proj, None)
    q, k, v, *second = conv.split(self.qkv_sizes, dim=-1)
    q, k, v = (t.reshape(B, T, H, D) for t in (q, k, v))
    if E > 1:
        k2, q2 = (torch.nn.functional.normalize(F.softplus(t).reshape(B, T, H, E).float(), dim=-1)
                  for t in second)
    else:
        k2 = q2 = torch.ones(B, T, H, 1, device=x.device, dtype=torch.float32)
    return proj, q, k, v, k2, q2


def prefill_forward(self, x, cu_seqlens=None, pos_ids=None, block_mask=None):
    B, T, _ = x.shape
    H, D = self.n_head, _head_dim()
    proj, q, k, v, k2, q2 = _project(self, x, B, T)
    log_alpha, beta, gate_in = _gate_parts(self, x, B, T)
    o, S = chunk_triadic_gdn(
        torch.nn.functional.normalize(q, dim=-1).to(torch.bfloat16),
        torch.nn.functional.normalize(k, dim=-1).to(torch.bfloat16),
        v.to(torch.bfloat16), k2, q2, log_alpha, beta,
        scale=D ** -0.5, output_final_state=True, cu_seqlens=cu_seqlens)
    # Persistent state must be FP32: BF16 state would accumulate rounding error
    # across decode steps and break the exact-recurrence equivalence.
    if _ARENA is not None and id(self) in _ARENA_LAYER_ID:
        layer_id = _ARENA_LAYER_ID[id(self)]
        buf = _ARENA.get_layer(layer_id)
        buf.S[:] = S.detach().float()
        buf.conv_hist[:] = proj[:, -(CONV_SIZE - 1):, :].detach().clone()
    else:
        _STATE[id(self)] = {"S": S.detach().float(), "conv_hist": proj[:, -(CONV_SIZE - 1):, :].detach().clone()}
    o = self.o_norm(o, self.gate_out(gate_in).view(B, T, H, D))
    return self.o_proj(o.reshape(B, T, H * D))


def decode_forward(self, x, cu_seqlens=None, pos_ids=None, block_mask=None):
    st = _STATE.get(id(self))
    if st is None and (_ARENA is None or id(self) not in _ARENA_LAYER_ID):
        raise RuntimeError("decode before prefill: no recurrent state")
    B, T, _ = x.shape
    if T != 1:
        raise ValueError(f"decode expects one token, got T={T}")
    H, D = self.n_head, _head_dim()
    with _mark("qkv_projection"):
        proj = self.qkv_proj(x)
    with _mark("short_convolution"):
        if _ARENA is not None and id(self) in _ARENA_LAYER_ID:
            layer_id = _ARENA_LAYER_ID[id(self)]
            buf = _ARENA.get_layer(layer_id)
            conv_hist = buf.conv_hist
            S = buf.S
        else:
            conv_hist = st["conv_hist"]
        if _FUSED_CONV["enabled"]:
            # P4: one Triton kernel for conv + SiLU + in-place history shift.
            from fused_conv_update import fused_conv_update
            conv = fused_conv_update(
                proj.squeeze(1), conv_hist, self.qkv_conv1d.weight,
                self.qkv_conv1d.act_channels,
            ).unsqueeze(1)
        else:
            hist = torch.cat([conv_hist, proj], dim=1)
            w = self.qkv_conv1d.weight.T.to(proj.dtype)
            conv = (hist * w[None, :, :]).sum(dim=1)
            act = self.qkv_conv1d.act_channels
            conv[:, :act] = F.silu(conv[:, :act])
        q, k, v, *second = conv.split(self.qkv_sizes, dim=-1)
        q, k, v = (t.reshape(B, 1, H, D) for t in (q, k, v))
        if self.E > 1:
            k2, q2 = (torch.nn.functional.normalize(F.softplus(t).reshape(B, 1, H, self.E).float(), dim=-1)
                      for t in second)
        else:
            k2 = q2 = torch.ones(B, 1, H, 1, device=x.device, dtype=torch.float32)
    with _mark("gate_projection"):
        log_alpha, beta, gate_in = _gate_parts(self, x, B, 1)
    with _mark("recurrent_kernel"):
        qn = torch.nn.functional.normalize(q, dim=-1).to(torch.bfloat16)[:, 0]
        kn = torch.nn.functional.normalize(k, dim=-1).to(torch.bfloat16)[:, 0]
        vn = v.to(torch.bfloat16)[:, 0]
        k2e, q2e = k2[:, 0], q2[:, 0]
        ge, be = log_alpha[:, 0], beta[:, 0]
        if _ARENA is not None and id(self) in _ARENA_LAYER_ID:
            S = _ARENA.get_layer(_ARENA_LAYER_ID[id(self)]).S
        else:
            S = st["S"]

        mode = get_mode()
        if mode == "fused":
            o, S = triadic_decode_fused(qn, kn, vn, q2e, k2e, ge, be, S,
                                        scale=D ** -0.5, block_v=16, num_warps=8)
        elif mode == "two_pass":
            o, S = triadic_decode_two_pass(qn, kn, vn, q2e, k2e, ge, be, S,
                                           scale=D ** -0.5, block_v=8, num_warps=4)
        else:
            o, S = naive_recurrent_triadic_gdn(
                qn.float().unsqueeze(1), kn.float().unsqueeze(1), vn.float().unsqueeze(1),
                k2, q2, log_alpha, beta,
                scale=D ** -0.5, initial_state=S, output_final_state=True)
            o = o[:, 0].to(torch.bfloat16)
        if _ARENA is not None and id(self) in _ARENA_LAYER_ID:
            _ARENA.get_layer(_ARENA_LAYER_ID[id(self)]).S[:] = S.detach()
            if not _FUSED_CONV["enabled"]:
                _ARENA.get_layer(_ARENA_LAYER_ID[id(self)]).conv_hist[:] = hist[:, 1:, :].detach().clone()
        else:
            st["S"] = S.detach()
            if not _FUSED_CONV["enabled"]:
                st["conv_hist"] = hist[:, 1:, :].detach().clone()
    with _mark("output_norm_projection"):
        o = o.unsqueeze(1)
        o = self.o_norm(o, self.gate_out(gate_in).view(B, 1, H, D))
        return self.o_proj(o.reshape(B, 1, H * D))


def dispatch_forward(self, x, cu_seqlens=None, pos_ids=None, block_mask=None):
    """Route prefill (T>1) through FLA chunkwise and decode (T=1) through the selected kernel."""
    if x.shape[1] == 1 and (id(self) in _STATE or (_ARENA is not None and id(self) in _ARENA_LAYER_ID)):
        return decode_forward(self, x, cu_seqlens, pos_ids, block_mask)
    return prefill_forward(self, x, cu_seqlens, pos_ids, block_mask)


def install(author_model_module, gpt_instance) -> None:
    _AUTHOR_MOD["mod"] = author_model_module
    author_model_module.TriadicGDN.forward = dispatch_forward
    def decode_step(idx):
        if idx.ndim == 1:
            idx = idx.reshape(1, 1)
        x = gpt_instance.transformer.wte(idx)
        for block in gpt_instance.transformer.h:
            x = x + block.attn(block.ln_1(x))
            with _mark("residual_mlp_rmsnorm"):
                x = x + block.mlp(block.ln_2(x))
        x = gpt_instance.transformer.ln_f(x)
        return gpt_instance.lm_head(x)
    gpt_instance.decode_step = decode_step
