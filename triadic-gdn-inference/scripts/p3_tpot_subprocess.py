"""Single-seed P3 TPOT measurement subprocess helper.

This script is invoked by p3_tpot_measurement.py to run one seed in isolation,
ensuring clean CUDA state between seeds.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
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
    _ARENA_LAYER_ID,
    enable_stage_markers,
    get_arena,
    install,
    register_layer_in_arena,
    reset_states,
    set_arena,
    set_mode,
)
from static_state_arena import StaticStateArena  # noqa: E402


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


def _install_capture_safe_patch(gpt_module, total_tokens: int):
    _original_prepare = gpt_module.prepare_doc_batch
    _original_forward = gpt_module.forward
    gpt_module.prepare_doc_batch = lambda cu_seqlens, _t=total_tokens: _prepare_doc_batch_capture_safe(gpt_module, cu_seqlens, _t)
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
    gpt_module.forward = _forward_safe.__get__(gpt_module, type(gpt_module))
    return _original_prepare, _original_forward


def _uninstall_capture_safe_patch(gpt_module, original_prepare, original_forward):
    gpt_module.prepare_doc_batch = original_prepare
    gpt_module.forward = original_forward


def _load_model(ckpt_path: Path, device: str):
    cfg = json.loads((ckpt_path.parent / "config.json").read_text(encoding="utf-8"))
    gpt = author_model.GPT(author_model.GPTConfig(**cfg))
    gpt.load_state_dict(load_file(str(ckpt_path), device="cpu"), strict=True)
    gpt = gpt.to(torch.bfloat16).to(device).eval()
    install(author_model, gpt)
    return gpt, cfg


def _setup_arena(gpt, device: str):
    n_layers = len(gpt.transformer.h)
    B = 1
    H = gpt.transformer.h[0].attn.n_head
    E = gpt.transformer.h[0].attn.E
    K = V = 128
    C = gpt.transformer.h[0].attn.qkv_proj.out_features
    arena = StaticStateArena(
        n_layers=n_layers, B=B, H=H, E=E, K=K, V=V,
        C=C, conv_size=3, device=torch.device(device), dtype=torch.float32,
    )
    set_arena(arena)
    for i, block in enumerate(gpt.transformer.h):
        register_layer_in_arena(block.attn, i)
    return arena


def _prefill(gpt, input_ids: torch.Tensor) -> torch.Tensor:
    reset_states()
    set_mode("fused")
    enable_stage_markers(False)
    with torch.no_grad():
        out = gpt(input_ids)
        logits = out[0].detach().clone() if isinstance(out, tuple) else out.logits.detach().clone()
    return logits


def _single_step_logits(gpt, idx: torch.Tensor, total_tokens: int | None = None, apply_capture_safe: bool = False) -> torch.Tensor:
    _orig_prepare = None
    _orig_forward = None
    if apply_capture_safe and total_tokens is not None:
        _orig_prepare, _orig_forward = _install_capture_safe_patch(gpt, total_tokens=total_tokens)
    try:
        with torch.no_grad():
            out = gpt(idx)
        logits = out[0].detach().clone() if isinstance(out, tuple) else out.logits.detach().clone()
        return logits
    finally:
        if _orig_prepare is not None:
            _uninstall_capture_safe_patch(gpt, _orig_prepare, _orig_forward)


def _measure_eager(gpt, idx: torch.Tensor, warmup_iters: int = 5, timed_iters: int = 20,
                   total_tokens: int | None = None, apply_capture_safe: bool = False) -> dict:
    """Measure eager decode TPOT.

    If apply_capture_safe=True and total_tokens is given, install the same
    capture-safe monkey-patches used by the graph branch so the comparison
    isolates the CUDA Graph benefit only.
    """
    _orig_prepare = None
    _orig_forward = None
    if apply_capture_safe and total_tokens is not None:
        _orig_prepare, _orig_forward = _install_capture_safe_patch(gpt, total_tokens=total_tokens)

    try:
        with torch.no_grad():
            for _ in range(warmup_iters):
                _ = gpt(idx)
        torch.cuda.synchronize()

        gpu_times = []
        cpu_times = []
        out = None
        for _ in range(timed_iters):
            start_gpu = torch.cuda.Event(enable_timing=True)
            end_gpu = torch.cuda.Event(enable_timing=True)
            start_cpu = time.perf_counter()
            with torch.no_grad():
                start_gpu.record()
                out = gpt(idx)
                end_gpu.record()
            end_cpu = time.perf_counter()
            torch.cuda.synchronize()
            gpu_times.append(float(start_gpu.elapsed_time(end_gpu)))
            cpu_times.append(float((end_cpu - start_cpu) * 1000.0))

        logits = out[0].detach().clone() if isinstance(out, tuple) else out.logits.detach().clone()
        gpu_sorted = sorted(gpu_times)
        cpu_sorted = sorted(cpu_times)
        return {
            "logits": logits,
            "gpu_ms": float(gpu_sorted[len(gpu_sorted) // 2]),
            "cpu_ms": float(cpu_sorted[len(cpu_sorted) // 2]),
            "gpu_ms_mean": float(sum(gpu_sorted) / len(gpu_sorted)),
            "cpu_ms_mean": float(sum(cpu_sorted) / len(cpu_sorted)),
            "gpu_ms_all": gpu_sorted,
            "cpu_ms_all": cpu_sorted,
            "timed_iters": timed_iters,
            "warmup_iters": warmup_iters,
        }
    finally:
        if _orig_prepare is not None:
            _uninstall_capture_safe_patch(gpt, _orig_prepare, _orig_forward)


def _measure_graph(gpt, idx: torch.Tensor, warmup_iters: int = 5, timed_iters: int = 20,
                   total_tokens: int | None = None, stability_steps: int = 200) -> dict:
    """Capture a CUDA Graph and measure replay TPOT.

    Also performs ``stability_steps`` replay iterations after capture to
    verify that state buffers remain finite across long autoregressive
    reuse, satisfying the pre-registered replay-stability gate.
    """
    static_idx = idx.clone()
    total_tokens = static_idx.shape[1] if total_tokens is None else total_tokens

    original_prepare, original_forward = _install_capture_safe_patch(gpt, total_tokens=total_tokens)

    # Save initial recurrent state so we can restore it before the final
    # correctness-check replay. This ensures graph replay and eager baseline
    # are compared from the same starting state.
    arena = get_arena()
    saved_state = {}
    for i, block in enumerate(gpt.transformer.h):
        if id(block.attn) in _ARENA_LAYER_ID:
            layer_id = _ARENA_LAYER_ID[id(block.attn)]
            buf = arena.get_layer(layer_id)
            saved_state[layer_id] = {
                "S": buf.S.clone(),
                "conv_hist": buf.conv_hist.clone(),
            }

    g = None
    graph_out = None
    try:
        with torch.no_grad():
            for _ in range(warmup_iters):
                _ = gpt(static_idx)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            graph_out = gpt(static_idx)
        torch.cuda.synchronize()

        if graph_out is None:
            raise RuntimeError("Graph capture failed")

        # ------------------------------------------------------------------
        # Replay-stability gate: run ``stability_steps`` replays and verify
        # that recurrent state buffers stay finite throughout.
        # ------------------------------------------------------------------
        all_finite = True
        with torch.no_grad():
            for step in range(stability_steps):
                g.replay()
                torch.cuda.synchronize()
                for i, block in enumerate(gpt.transformer.h):
                    if id(block.attn) in _ARENA_LAYER_ID:
                        layer_id = _ARENA_LAYER_ID[id(block.attn)]
                        buf = arena.get_layer(layer_id)
                        if not torch.isfinite(buf.S).all().item() or not torch.isfinite(buf.conv_hist).all().item():
                            all_finite = False
    finally:
        # Restore initial state before uninstalling patch so the final
        # correctness-check replay runs from the saved starting state.
        for i, block in enumerate(gpt.transformer.h):
            if id(block.attn) in _ARENA_LAYER_ID:
                layer_id = _ARENA_LAYER_ID[id(block.attn)]
                buf = arena.get_layer(layer_id)
                buf.S.copy_(saved_state[layer_id]["S"])
                buf.conv_hist.copy_(saved_state[layer_id]["conv_hist"])

        _uninstall_capture_safe_patch(gpt, original_prepare, original_forward)

    # Run one replay with the restored initial state and capture logits
    # for correctness checking. The tensor returned from inside the
    # torch.cuda.graph() capture block is updated by replay, so after at
    # least one replay it contains the real replay output rather than the
    # capture placeholder.
    with torch.no_grad():
        g.replay()
    torch.cuda.synchronize()
    first_logits = graph_out[0].detach().clone() if isinstance(graph_out, tuple) else graph_out.logits.detach().clone()

    # Warm-up replays after correctness check (restores steady-state cache
    # for timing measurements).
    with torch.no_grad():
        for _ in range(warmup_iters):
            g.replay()
    torch.cuda.synchronize()

    gpu_times = []
    cpu_times = []
    for _ in range(timed_iters):
        start_gpu = torch.cuda.Event(enable_timing=True)
        end_gpu = torch.cuda.Event(enable_timing=True)
        start_cpu = time.perf_counter()
        with torch.no_grad():
            start_gpu.record()
            g.replay()
            end_gpu.record()
        end_cpu = time.perf_counter()
        torch.cuda.synchronize()
        gpu_times.append(float(start_gpu.elapsed_time(end_gpu)))
        cpu_times.append(float((end_cpu - start_cpu) * 1000.0))

    gpu_sorted = sorted(gpu_times)
    cpu_sorted = sorted(cpu_times)
    return {
        "logits": first_logits,
        "gpu_ms": float(gpu_sorted[len(gpu_sorted) // 2]),
        "cpu_ms": float(cpu_sorted[len(cpu_sorted) // 2]),
        "gpu_ms_mean": float(sum(gpu_sorted) / len(gpu_sorted)),
        "cpu_ms_mean": float(sum(cpu_sorted) / len(cpu_sorted)),
        "gpu_ms_all": gpu_sorted,
        "cpu_ms_all": cpu_sorted,
        "timed_iters": timed_iters,
        "warmup_iters": warmup_iters,
        "stability_steps": stability_steps,
        "stability_all_finite": all_finite,
    }


def run_seed(ckpt_path: Path, seed: int, device: str, steps: int, do_graph_first: bool, out_path: Path) -> dict:
    torch.manual_seed(seed)
    vocab = json.loads((ckpt_path.parent / "config.json").read_text(encoding="utf-8")).get("vocab_size", 32000)
    input_ids = torch.randint(0, vocab, (1, 128), device=device)
    idx = input_ids[:, -1:].clone()
    total_tokens = idx.shape[1]

    result = {
        "seed": seed,
        "do_graph_first": do_graph_first,
        "eager": {},
        "graph": {},
        "gates": {},
    }

    if do_graph_first:
        gpt_g, _ = _load_model(ckpt_path, device)
        arena_g = _setup_arena(gpt_g, device)
        _prefill(gpt_g, input_ids)
        graph_logits = _single_step_logits(gpt_g, idx, total_tokens=total_tokens, apply_capture_safe=True)
        graph_result = _measure_graph(gpt_g, idx, total_tokens=total_tokens, stability_steps=steps)

        gpt_e, _ = _load_model(ckpt_path, device)
        arena_e = _setup_arena(gpt_e, device)
        _prefill(gpt_e, input_ids)
        eager_logits = _single_step_logits(gpt_e, idx, total_tokens=total_tokens, apply_capture_safe=True)
        eager_result = _measure_eager(gpt_e, idx, total_tokens=total_tokens, apply_capture_safe=True)
    else:
        gpt_e, _ = _load_model(ckpt_path, device)
        arena_e = _setup_arena(gpt_e, device)
        _prefill(gpt_e, input_ids)
        eager_logits = _single_step_logits(gpt_e, idx, total_tokens=total_tokens, apply_capture_safe=True)
        eager_result = _measure_eager(gpt_e, idx, total_tokens=total_tokens, apply_capture_safe=True)

        gpt_g, _ = _load_model(ckpt_path, device)
        arena_g = _setup_arena(gpt_g, device)
        _prefill(gpt_g, input_ids)
        graph_logits = _single_step_logits(gpt_g, idx, total_tokens=total_tokens, apply_capture_safe=True)
        graph_result = _measure_graph(gpt_g, idx, total_tokens=total_tokens, stability_steps=steps)

    # Correctness guard: compare actual graph-replay logits against the
    # capture-safe eager baseline from a SEPARATE model instance with the
    # same initial state. This avoids shared-state non-determinism and
    # verifies that CUDA Graph replay reproduces eager output.
    logit_rel_l2 = torch.dist(graph_result["logits"], eager_logits, p=2).item() / (
        torch.dist(eager_logits, torch.zeros_like(eager_logits), p=2).item() + 1e-8
    )
    result["gates"]["logit_rel_l2"] = float(logit_rel_l2)
    result["gates"]["logit_correctness_pass"] = bool(logit_rel_l2 <= 1e-3)

    # State continuity from graph stability replay
    all_finite = graph_result.get("stability_all_finite", True)
    result["gates"]["state_finite"] = all_finite
    result["gates"]["stability_steps"] = graph_result.get("stability_steps", 0)

    result["eager"] = {
        "gpu_ms": eager_result["gpu_ms"],
        "cpu_ms": eager_result["cpu_ms"],
        "gpu_ms_mean": eager_result.get("gpu_ms_mean"),
        "cpu_ms_mean": eager_result.get("cpu_ms_mean"),
        "timed_iters": eager_result.get("timed_iters"),
    }
    result["graph"] = {
        "gpu_ms": graph_result["gpu_ms"],
        "cpu_ms": graph_result["cpu_ms"],
        "gpu_ms_mean": graph_result.get("gpu_ms_mean"),
        "cpu_ms_mean": graph_result.get("cpu_ms_mean"),
        "timed_iters": graph_result.get("timed_iters"),
        "stability_steps": graph_result.get("stability_steps", 0),
        "stability_all_finite": graph_result.get("stability_all_finite", True),
    }
    result["logits"] = {
        "eager_norm": float(graph_logits.norm().item()),
        "graph_norm": float(graph_result["logits"].norm().item()),
        "l2_distance": float(torch.dist(graph_result["logits"], graph_logits, p=2).item()),
        "relative_l2": float(logit_rel_l2),
    }

    result["speedup"] = {
        "gpu_speedup": eager_result["gpu_ms"] / graph_result["gpu_ms"] if graph_result["gpu_ms"] > 0 else 0.0,
        "cpu_speedup": eager_result["cpu_ms"] / graph_result["cpu_ms"] if graph_result["cpu_ms"] > 0 else 0.0,
    }

    result["verdict"] = "PASS" if result["gates"]["logit_correctness_pass"] and all_finite else "FAIL"

    # Write result immediately so parent process can collect it
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, default=str))
    print(f"[P3-SUBPROCESS] seed={seed} graph_first={do_graph_first} verdict={result['verdict']} speedup={result['speedup']['gpu_speedup']:.3f}")

    return result


if __name__ == "__main__":
    import argparse
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--graph-first", action="store_true")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")

    run_seed(ckpt_path, args.seed, args.device, args.steps, args.graph_first, args.out)
    sys.exit(0)

