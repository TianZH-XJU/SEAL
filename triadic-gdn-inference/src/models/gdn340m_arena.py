"""GDN-340M arena session for Phase III WP2/WP3.

Fixed-address recurrent state and conv history, device-resident token input,
in-place decode. This is the D=256 port of the P6 arena path, not a new model.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from static_state_arena import StaticStateArena
from fused_conv_update import fused_conv_update
from gdn340m_adapter import (
    _gated_norm_gated,
    _layer_gate_parts,
    _l2norm,
    second_keys,
)


class GDN340MArenaSession:
    def __init__(self, gpt, device: str = "cuda", decode_mode: str = "fused",
                 kernel_dtype: torch.dtype = torch.bfloat16, use_fused_conv: bool = True):
        if decode_mode not in ("fused", "two_pass", "reference"):
            raise ValueError(decode_mode)
        self.device = torch.device(device)
        self.gpt = gpt.to(self.device).eval()
        self.decode_mode = decode_mode
        self.kernel_dtype = kernel_dtype
        self.use_fused_conv = use_fused_conv
        attn = self.gpt.transformer.h[0].attn
        H = int(attn.n_head)
        E = int(attn.E)
        D = int(attn.qkv_sizes[0] // H)
        C = int(attn.qkv_proj.out_features)
        W = int(attn.qkv_conv1d.weight.shape[-1])
        self.arena = StaticStateArena(
            n_layers=len(self.gpt.transformer.h), B=1, H=H, E=E,
            K=D, V=D, C=C, conv_size=W - 1, device=self.device,
            dtype=torch.float32, conv_dtype=torch.float32,
        )
        self.arena.record_snapshot()
        self._loaded = False

    @torch.no_grad()
    def load_cache(self, cache: list[dict]) -> None:
        if len(cache) != len(self.gpt.transformer.h):
            raise ValueError("cache length mismatch")
        for i, st in enumerate(cache):
            buf = self.arena.get_layer(i)
            if tuple(buf.S.shape) != tuple(st["S"].shape):
                raise ValueError(f"layer {i} S shape {buf.S.shape} != {st['S'].shape}")
            if tuple(buf.conv_hist.shape) != tuple(st["hist"].shape):
                raise ValueError(f"layer {i} hist shape {buf.conv_hist.shape} != {st['hist'].shape}")
            buf.S.copy_(st["S"].to(buf.S.dtype))
            buf.conv_hist.copy_(st["hist"].to(buf.conv_hist.dtype))
        self.arena.record_snapshot()
        self._loaded = True

    def state_hashes(self) -> list[dict]:
        import hashlib
        out = []
        for i in range(len(self.gpt.transformer.h)):
            buf = self.arena.get_layer(i)
            s = buf.S.detach().float().cpu().contiguous()
            c = buf.conv_hist.detach().float().cpu().contiguous()
            out.append({
                "layer": i,
                "S_sha256": hashlib.sha256(s.numpy().tobytes()).hexdigest(),
                "hist_sha256": hashlib.sha256(c.numpy().tobytes()).hexdigest(),
                "S_finite": bool(torch.isfinite(buf.S).all().item()),
                "hist_finite": bool(torch.isfinite(buf.conv_hist).all().item()),
            })
        return out

    @torch.no_grad()
    def decode_step(self, token_tensor: torch.Tensor) -> torch.Tensor:
        if not self._loaded:
            raise RuntimeError("load_cache before decode")
        if token_tensor.shape != (1, 1) or token_tensor.dtype != torch.long:
            raise ValueError("token_tensor must be long [1,1]")
        x = self.gpt.transformer.wte(token_tensor)
        for block, i in zip(self.gpt.transformer.h, range(len(self.gpt.transformer.h))):
            buf = self.arena.get_layer(i)
            x_ln1 = block.ln_1(x)
            attn_out = _attn_decode_arena(block.attn, x_ln1, buf, self.decode_mode, self.device,
                                          self.kernel_dtype, self.use_fused_conv)
            x = x + attn_out
            x = x + block.mlp(block.ln_2(x))
        x = self.gpt.transformer.ln_f(x)
        return self.gpt.lm_head(x).float()


def _attn_decode_arena(attn, x_ln1, buf, decode_mode: str, device: torch.device,
                       kernel_dtype: torch.dtype = torch.bfloat16, use_fused_conv: bool = True):
    b, t, _ = x_ln1.shape
    H, E = attn.n_head, attn.E
    D = attn.qkv_sizes[0] // H
    proj = attn.qkv_proj(x_ln1)                       # [B,1,C]
    p = proj.squeeze(1)                                # [B,C]
    if use_fused_conv:
        conv = fused_conv_update(
            p, buf.conv_hist, attn.qkv_conv1d.weight,
            act_channels=3 * H * D,
        )                                              # [B,C], hist in-place
    else:
        hist = torch.cat([buf.conv_hist, p.unsqueeze(1)], dim=1)  # [B,W,C]
        conv = (hist * attn.qkv_conv1d.weight.T.to(hist.dtype)).sum(dim=1)
        conv[:, :3 * H * D] = F.silu(conv[:, :3 * H * D])
        buf.conv_hist.copy_(hist[:, 1:, :])
    conv = conv.unsqueeze(1)
    q, k, v = conv.split(attn.qkv_sizes, dim=-1)
    q, k, v = (z.reshape(b, t, H, D) for z in (q, k, v))
    qn, kn = _l2norm(q), _l2norm(k)
    q2 = k2 = second_keys(b, t, H, E, device, dtype=torch.float32)
    log_alpha, beta, gate_in = _layer_gate_parts(attn, x_ln1, b, t)
    S = buf.S
    if decode_mode == "fused":
        from triadic_decode_fused import triadic_decode_fused
        o, S = triadic_decode_fused(
            qn[:, 0].to(kernel_dtype), kn[:, 0].to(kernel_dtype),
            v[:, 0].to(kernel_dtype), q2[:, 0], k2[:, 0],
            log_alpha[:, 0], beta[:, 0], S,
            scale=D ** -0.5, block_v=16, num_warps=8,
        )
        o = o.float().unsqueeze(1)
    elif decode_mode == "two_pass":
        from triadic_decode_two_pass import triadic_decode_two_pass
        o, S = triadic_decode_two_pass(
            qn[:, 0].to(kernel_dtype), kn[:, 0].to(kernel_dtype),
            v[:, 0].to(kernel_dtype), q2[:, 0], k2[:, 0],
            log_alpha[:, 0], beta[:, 0], S,
            scale=D ** -0.5, block_v=8, num_warps=4,
        )
        o = o.float().unsqueeze(1)
    else:
        from fla.ops.triadic_gdn import naive_recurrent_triadic_gdn
        o, S_new = naive_recurrent_triadic_gdn(
            qn, kn, v, k2, q2, log_alpha, beta,
            scale=D ** -0.5, initial_state=S, output_final_state=True,
        )
        buf.S.copy_(S_new.to(buf.S.dtype))
    g = attn.g_proj(x_ln1).view(b, t, H, D)
    o = _gated_norm_gated(o, attn.o_norm.weight, g)
    return attn.o_proj(o.reshape(b, t, H * D))
