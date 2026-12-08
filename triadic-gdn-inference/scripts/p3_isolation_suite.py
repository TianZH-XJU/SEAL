"""P3 Graph correctness isolation suite (C0-C4).

C0: Eager-Eager parity (two independent instances, same input/state)
C1: Capture-safe patch parity (original eager vs patched eager)
C2: Arena parity (dict-state eager vs arena-state eager)
C3: Graph single-step (Graph first replay vs independent eager first decode)
C4: Multi-step parity (1/2/8/32/200 steps logits+state trajectory)

All comparisons use FP32 reductions. Results written to JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

if __import__("os").environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
    raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0")

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention"
CUTE = ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"
MODELS = ROOT / "triadic-gdn-inference" / "src" / "models"
for p in (AUTHOR, CUTE, MODELS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import model as author_model  # noqa: E402
from triadic_gdn_decode import (  # noqa: E402
    install, set_mode, enable_stage_markers, reset_states,
    set_arena, register_layer_in_arena, get_arena, _ARENA_LAYER_ID,
)
from static_state_arena import StaticStateArena  # noqa: E402


def _install_capture_safe_patch(gpt_module, total_tokens: int):
    """Same patch used by p3_tpot_subprocess.py."""
    _original_prepare = gpt_module.prepare_doc_batch
    _original_forward = gpt_module.forward

    def _prepare_doc_batch_capture_safe(self, cu_seqlens, total_tokens=None):
        device = cu_seqlens.device
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
        if total_tokens is None:
            total_tokens = int(lengths.sum().item())
        doc_start = cu_seqlens[:-1].long().repeat_interleave(lengths, output_size=total_tokens)
        pos_ids = torch.arange(total_tokens, device=device, dtype=torch.long) - doc_start
        if getattr(self.config, 'mixer', '') != 'softmax':
            return pos_ids, None
        BS = 128
        nb = (total_tokens + BS - 1) // BS
        doc_ids = torch.full((nb * BS,), -1, device=device, dtype=torch.int32)
        doc_ids[:total_tokens] = torch.arange(len(lengths), device=device, dtype=torch.int32).repeat_interleave(lengths)

        def doc_causal(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (doc_ids[kv_idx] >= 0) & (doc_ids[q_idx] == doc_ids[kv_idx])
        qb = torch.arange(nb, device=device)
        lo = doc_start[qb * BS] // BS
        kv_idx = (lo[:, None] + qb[None, :]).clamp_(max=nb - 1).to(torch.int32)
        from model import BlockMask
        block_mask = BlockMask.from_kv_blocks(
            (qb - lo + 1).to(torch.int32)[None, None], kv_idx[None, None],
            BLOCK_SIZE=BS, mask_mod=doc_causal, seq_lengths=(total_tokens, total_tokens)
        )
        return pos_ids, block_mask

    def _forward_safe(self, idx, targets=None, cu_seqlens=None, pos_ids=None, block_mask=None):
        b, t = idx.size()
        x = self._hidden(idx, cu_seqlens, pos_ids, block_mask)
        if targets is not None:
            return None, author_model.cross_entropy(x[0], targets.reshape(-1), self.lm_head.weight)
        hidden = x.view(b, t, -1)
        if t == 1:
            hidden = hidden[:, -1:, :]
        else:
            hidden = hidden[:, [-1], :]
        return self.lm_head(hidden), None

    gpt_module.prepare_doc_batch = lambda cu_seqlens, _t=total_tokens: _prepare_doc_batch_capture_safe(gpt_module, cu_seqlens, _t)
    gpt_module.forward = _forward_safe.__get__(gpt_module, type(gpt_module))
    return _original_prepare, _original_forward


def _uninstall_capture_safe_patch(gpt_module, original_prepare, original_forward):
    gpt_module.prepare_doc_batch = original_prepare
    gpt_module.forward = original_forward


def load_model(ckpt_path: Path, device: str):
    cfg = json.loads((ckpt_path.parent / "config.json").read_text(encoding="utf-8"))
    gpt = author_model.GPT(author_model.GPTConfig(**cfg))
    gpt.load_state_dict(load_file(str(ckpt_path), device="cpu"), strict=True)
    gpt = gpt.to(torch.bfloat16).to(device).eval()
    install(author_model, gpt)
    return gpt, cfg


def setup_arena(gpt, device: str):
    n_layers = len(gpt.transformer.h)
    B = 1
    H = gpt.transformer.h[0].attn.n_head
    E = gpt.transformer.h[0].attn.E
    K = V = 128
    C = gpt.transformer.h[0].attn.qkv_proj.out_features
    arena = StaticStateArena(
        n_layers=n_layers, B=B, H=H, E=E, K=K, V=V,
        C=C, conv_size=3, device=torch.device(device),
        dtype=torch.float32, conv_dtype=torch.bfloat16,
    )
    set_arena(arena)
    for i, block in enumerate(gpt.transformer.h):
        register_layer_in_arena(block.attn, i)
    return arena


def capture_state(gpt) -> dict:
    arena = get_arena()
    state = {}
    if arena is None:
        return state
    for i, block in enumerate(gpt.transformer.h):
        if id(block.attn) in _ARENA_LAYER_ID:
            layer_id = _ARENA_LAYER_ID[id(block.attn)]
            buf = arena.get_layer(layer_id)
            state[layer_id] = {
                "S": buf.S.detach().clone(),
                "conv_hist": buf.conv_hist.detach().clone(),
            }
    return state


def restore_state(gpt, state: dict):
    arena = get_arena()
    for i, block in enumerate(gpt.transformer.h):
        if id(block.attn) in _ARENA_LAYER_ID:
            layer_id = _ARENA_LAYER_ID[id(block.attn)]
            buf = arena.get_layer(layer_id)
            if layer_id in state:
                buf.S.copy_(state[layer_id]["S"])
                buf.conv_hist.copy_(state[layer_id]["conv_hist"])


def compare_tensors_fp32(a: torch.Tensor, b: torch.Tensor) -> dict:
    a32, b32 = a.float(), b.float()
    diff = (a32 - b32)
    dnorm = torch.linalg.vector_norm(diff).item()
    ref = torch.linalg.vector_norm(b32).clamp_min(1e-12).item()
    return {
        "rel_l2": dnorm / ref,
        "max_abs": diff.abs().max().item(),
        "top1_agree": bool(torch.equal(a32.argmax(dim=-1), b32.argmax(dim=-1))),
    }


def compare_states(state_a: dict, state_b: dict) -> dict:
    out = {"max_rel_S": 0.0, "max_rel_conv": 0.0, "max_abs_S": 0.0, "max_abs_conv": 0.0, "layers": 0}
    for layer_id in state_a:
        if layer_id not in state_b:
            continue
        sa = state_a[layer_id]["S"].float()
        sb = state_b[layer_id]["S"].float()
        ca = state_a[layer_id]["conv_hist"].float()
        cb = state_b[layer_id]["conv_hist"].float()
        dS = (sa - sb).abs().max().item()
        dC = (ca - cb).abs().max().item()
        out["max_abs_S"] = max(out["max_abs_S"], dS)
        out["max_abs_conv"] = max(out["max_abs_conv"], dC)
        out["max_rel_S"] = max(out["max_rel_S"], dS / max(sa.abs().max().item(), 1e-12))
        out["max_rel_conv"] = max(out["max_rel_conv"], dC / max(ca.abs().max().item(), 1e-12))
        out["layers"] = layer_id + 1
    return out


def _prefill(gpt, input_ids):
    reset_states()
    set_mode("fused")
    enable_stage_markers(False)
    with torch.no_grad():
        out = gpt(input_ids)
        logits = out[0].detach().clone() if isinstance(out, tuple) else out.logits.detach().clone()
    return logits


def c0_eager_eager(ckpt: Path, device: str, seed: int) -> dict:
    """Two independent instances, same input/state, one eager step."""
    torch.manual_seed(seed)
    cfg = json.loads((ckpt.parent / "config.json").read_text(encoding="utf-8"))
    vocab = cfg.get("vocab_size", 32000)
    input_ids = torch.randint(0, vocab, (1, 128), device=device)
    idx = input_ids[:, -1:].clone()
    total_tokens = idx.shape[1]

    results = []
    for _ in range(2):
        gpt, _ = load_model(ckpt, device)
        setup_arena(gpt, device)
        _prefill(gpt, input_ids)
        orig_p, orig_f = _install_capture_safe_patch(gpt, total_tokens=total_tokens)
        try:
            with torch.no_grad():
                out = gpt(idx)
            logits = out[0].detach().clone()
            state = capture_state(gpt)
        finally:
            _uninstall_capture_safe_patch(gpt, orig_p, orig_f)
        results.append((logits, state))
        del gpt
        torch.cuda.empty_cache()

    logit_cmp = compare_tensors_fp32(results[0][0], results[1][0])
    state_cmp = compare_states(results[0][1], results[1][1])
    return {"test": "C0_eager_eager", "logits": logit_cmp, "state": state_cmp,
            "pass": logit_cmp["rel_l2"] <= 1e-3 and state_cmp["max_rel_S"] <= 1e-3 and state_cmp["max_rel_conv"] <= 1e-3}


def c1_patch_parity(ckpt: Path, device: str, seed: int) -> dict:
    """Same instance: original eager vs capture-safe patched eager, from saved state."""
    torch.manual_seed(seed)
    cfg = json.loads((ckpt.parent / "config.json").read_text(encoding="utf-8"))
    vocab = cfg.get("vocab_size", 32000)
    input_ids = torch.randint(0, vocab, (1, 128), device=device)
    idx = input_ids[:, -1:].clone()
    total_tokens = idx.shape[1]

    gpt, _ = load_model(ckpt, device)
    setup_arena(gpt, device)
    _prefill(gpt, input_ids)
    s0 = capture_state(gpt)

    # Original eager
    with torch.no_grad():
        out = gpt(idx)
    logits_orig = out[0].detach().clone()
    state_orig = capture_state(gpt)

    # Restore and repeat with patch
    restore_state(gpt, s0)
    orig_p, orig_f = _install_capture_safe_patch(gpt, total_tokens=total_tokens)
    try:
        with torch.no_grad():
            out = gpt(idx)
        logits_patched = out[0].detach().clone()
        state_patched = capture_state(gpt)
    finally:
        _uninstall_capture_safe_patch(gpt, orig_p, orig_f)

    logit_cmp = compare_tensors_fp32(logits_patched, logits_orig)
    state_cmp = compare_states(state_patched, state_orig)
    return {"test": "C1_patch_parity", "logits": logit_cmp, "state": state_cmp,
            "pass": logit_cmp["rel_l2"] <= 1e-3 and state_cmp["max_rel_S"] <= 1e-3 and state_cmp["max_rel_conv"] <= 1e-3}


def c2_arena_parity(ckpt: Path, device: str, seed: int) -> dict:
    """dict-state eager vs arena-state eager, same input/prefill."""
    torch.manual_seed(seed)
    cfg = json.loads((ckpt.parent / "config.json").read_text(encoding="utf-8"))
    vocab = cfg.get("vocab_size", 32000)
    input_ids = torch.randint(0, vocab, (1, 128), device=device)
    idx = input_ids[:, -1:].clone()
    total_tokens = idx.shape[1]

    # Dict-state path: no arena
    gpt_d, _ = load_model(ckpt, device)
    set_arena(None)
    _prefill(gpt_d, input_ids)
    orig_p, orig_f = _install_capture_safe_patch(gpt_d, total_tokens=total_tokens)
    try:
        with torch.no_grad():
            out = gpt_d(idx)
        logits_dict = out[0].detach().clone()
    finally:
        _uninstall_capture_safe_patch(gpt_d, orig_p, orig_f)
    del gpt_d
    torch.cuda.empty_cache()

    # Arena path
    gpt_a, _ = load_model(ckpt, device)
    setup_arena(gpt_a, device)
    _prefill(gpt_a, input_ids)
    orig_p, orig_f = _install_capture_safe_patch(gpt_a, total_tokens=total_tokens)
    try:
        with torch.no_grad():
            out = gpt_a(idx)
        logits_arena = out[0].detach().clone()
    finally:
        _uninstall_capture_safe_patch(gpt_a, orig_p, orig_f)

    logit_cmp = compare_tensors_fp32(logits_arena, logits_dict)
    return {"test": "C2_arena_parity", "logits": logit_cmp,
            "pass": logit_cmp["rel_l2"] <= 1e-3}


def c3_graph_single_step(ckpt: Path, device: str, seed: int) -> dict:
    """Graph first replay vs independent eager first decode."""
    torch.manual_seed(seed)
    cfg = json.loads((ckpt.parent / "config.json").read_text(encoding="utf-8"))
    vocab = cfg.get("vocab_size", 32000)
    input_ids = torch.randint(0, vocab, (1, 128), device=device)
    idx = input_ids[:, -1:].clone()
    total_tokens = idx.shape[1]

    # Eager reference
    gpt_e, _ = load_model(ckpt, device)
    setup_arena(gpt_e, device)
    _prefill(gpt_e, input_ids)
    orig_p, orig_f = _install_capture_safe_patch(gpt_e, total_tokens=total_tokens)
    try:
        with torch.no_grad():
            out = gpt_e(idx)
        eager_logits = out[0].detach().clone()
        eager_state = capture_state(gpt_e)
    finally:
        _uninstall_capture_safe_patch(gpt_e, orig_p, orig_f)
    del gpt_e
    torch.cuda.empty_cache()

    # Graph replay
    gpt_g, _ = load_model(ckpt, device)
    setup_arena(gpt_g, device)
    _prefill(gpt_g, input_ids)
    s0 = capture_state(gpt_g)
    orig_p, orig_f = _install_capture_safe_patch(gpt_g, total_tokens=total_tokens)
    try:
        with torch.no_grad():
            for _ in range(5):
                _ = gpt_g(idx)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = gpt_g(idx)
        torch.cuda.synchronize()
        for _ in range(200):
            g.replay()
        torch.cuda.synchronize()
        restore_state(gpt_g, s0)
        with torch.no_grad():
            g.replay()
        torch.cuda.synchronize()
        graph_logits = gout[0].detach().clone()
        graph_state = capture_state(gpt_g)
    finally:
        _uninstall_capture_safe_patch(gpt_g, orig_p, orig_f)

    logit_cmp = compare_tensors_fp32(graph_logits, eager_logits)
    state_cmp = compare_states(graph_state, eager_state)
    return {"test": "C3_graph_single_step", "logits": logit_cmp, "state": state_cmp,
            "pass": logit_cmp["rel_l2"] <= 1e-3 and state_cmp["max_rel_S"] <= 1e-3 and state_cmp["max_rel_conv"] <= 1e-3}


def c4_multi_step(ckpt: Path, device: str, seed: int, steps_list=(1, 2, 8, 32)) -> dict:
    """Graph vs eager multi-step: same token each step, compare logits+state trajectory."""
    torch.manual_seed(seed)
    cfg = json.loads((ckpt.parent / "config.json").read_text(encoding="utf-8"))
    vocab = cfg.get("vocab_size", 32000)
    input_ids = torch.randint(0, vocab, (1, 128), device=device)
    idx = input_ids[:, -1:].clone()
    total_tokens = idx.shape[1]

    # Eager trajectory
    gpt_e, _ = load_model(ckpt, device)
    setup_arena(gpt_e, device)
    _prefill(gpt_e, input_ids)
    s0 = capture_state(gpt_e)
    orig_p, orig_f = _install_capture_safe_patch(gpt_e, total_tokens=total_tokens)
    try:
        eager_traj = {}
        for step in range(1, max(steps_list) + 1):
            with torch.no_grad():
                out = gpt_e(idx)
            if step in steps_list:
                eager_traj[step] = (out[0].detach().clone(), capture_state(gpt_e))
    finally:
        _uninstall_capture_safe_patch(gpt_e, orig_p, orig_f)
    del gpt_e
    torch.cuda.empty_cache()

    # Graph trajectory (capture once, replay step by step)
    gpt_g, _ = load_model(ckpt, device)
    setup_arena(gpt_g, device)
    _prefill(gpt_g, input_ids)
    restore_state(gpt_g, s0)
    orig_p, orig_f = _install_capture_safe_patch(gpt_g, total_tokens=total_tokens)
    try:
        with torch.no_grad():
            for _ in range(5):
                _ = gpt_g(idx)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = gpt_g(idx)
        torch.cuda.synchronize()
        restore_state(gpt_g, s0)
        graph_traj = {}
        for step in range(1, max(steps_list) + 1):
            with torch.no_grad():
                g.replay()
            torch.cuda.synchronize()
            if step in steps_list:
                graph_traj[step] = (gout[0].detach().clone(), capture_state(gpt_g))
    finally:
        _uninstall_capture_safe_patch(gpt_g, orig_p, orig_f)

    per_step = {}
    all_pass = True
    for step in steps_list:
        lc = compare_tensors_fp32(graph_traj[step][0], eager_traj[step][0])
        sc = compare_states(graph_traj[step][1], eager_traj[step][1])
        ok = lc["rel_l2"] <= 1e-3 and sc["max_rel_S"] <= 1e-3 and sc["max_rel_conv"] <= 1e-3
        per_step[str(step)] = {"logits": lc, "state": sc, "pass": ok}
        all_pass = all_pass and ok
    return {"test": "C4_multi_step", "steps": per_step, "pass": all_pass}


def c5_autoregressive(ckpt: Path, device: str, seed: int, n_tokens: int = 8) -> dict:
    """Multi-token autoregressive parity: distinct tokens fed one by one.

    Eager processes tokens t..t+7 from the prompt tail; graph overwrites its
    static input buffer before each replay. Compares logits and per-layer
    state at every step.
    """
    torch.manual_seed(seed)
    cfg = json.loads((ckpt.parent / "config.json").read_text(encoding="utf-8"))
    vocab = cfg.get("vocab_size", 32000)
    input_ids = torch.randint(0, vocab, (1, 128), device=device)
    prompt = input_ids[:, :128 - n_tokens]
    toks = input_ids[:, 128 - n_tokens:]
    total_tokens = 1

    # Eager trajectory
    gpt_e, _ = load_model(ckpt, device)
    setup_arena(gpt_e, device)
    _prefill(gpt_e, prompt)
    orig_p, orig_f = _install_capture_safe_patch(gpt_e, total_tokens=total_tokens)
    try:
        eager = []
        for t in range(n_tokens):
            idx_t = toks[:, t:t + 1]
            with torch.no_grad():
                out = gpt_e(idx_t)
            eager.append((out[0].detach().clone(), capture_state(gpt_e)))
    finally:
        _uninstall_capture_safe_patch(gpt_e, orig_p, orig_f)
    del gpt_e
    torch.cuda.empty_cache()

    # Graph trajectory
    gpt_g, _ = load_model(ckpt, device)
    setup_arena(gpt_g, device)
    _prefill(gpt_g, prompt)
    s0 = capture_state(gpt_g)
    orig_p, orig_f = _install_capture_safe_patch(gpt_g, total_tokens=total_tokens)
    try:
        static_idx = toks[:, 0:1].clone()
        with torch.no_grad():
            for _ in range(5):
                _ = gpt_g(static_idx)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = gpt_g(static_idx)
        torch.cuda.synchronize()
        restore_state(gpt_g, s0)
        graph = []
        for t in range(n_tokens):
            static_idx.copy_(toks[:, t:t + 1])
            with torch.no_grad():
                g.replay()
            torch.cuda.synchronize()
            graph.append((gout[0].detach().clone(), capture_state(gpt_g)))
    finally:
        _uninstall_capture_safe_patch(gpt_g, orig_p, orig_f)

    per_step = {}
    all_pass = True
    for t in range(n_tokens):
        lc = compare_tensors_fp32(graph[t][0], eager[t][0])
        sc = compare_states(graph[t][1], eager[t][1])
        ok = lc["rel_l2"] <= 1e-3 and sc["max_rel_S"] <= 1e-3 and sc["max_rel_conv"] <= 1e-3
        per_step[str(t)] = {"logits": lc, "state": sc, "pass": ok}
        all_pass = all_pass and ok
    return {"test": "C5_autoregressive", "n_tokens": n_tokens, "steps": per_step, "pass": all_pass}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tests", nargs="+", default=["C0", "C1", "C2", "C3", "C4", "C5"])
    args = ap.parse_args()

    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results = {}
    t0 = time.time()
    if "C0" in args.tests:
        results["C0"] = c0_eager_eager(args.ckpt, args.device, args.seed)
    if "C1" in args.tests:
        results["C1"] = c1_patch_parity(args.ckpt, args.device, args.seed)
    if "C2" in args.tests:
        results["C2"] = c2_arena_parity(args.ckpt, args.device, args.seed)
    if "C3" in args.tests:
        results["C3"] = c3_graph_single_step(args.ckpt, args.device, args.seed)
    if "C4" in args.tests:
        results["C4"] = c4_multi_step(args.ckpt, args.device, args.seed)
    if "C5" in args.tests:
        results["C5"] = c5_autoregressive(args.ckpt, args.device, args.seed)
    elapsed = time.time() - t0

    summary = {
        "seed": args.seed,
        "checkpoint": str(args.ckpt),
        "elapsed_s": elapsed,
        "tests": results,
        "all_pass": all(v.get("pass", False) for v in results.values()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: {"pass": v.get("pass")} for k, v in results.items()}, indent=2))
    print(f"[ISOLATION] all_pass={summary['all_pass']} elapsed={elapsed:.1f}s out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
