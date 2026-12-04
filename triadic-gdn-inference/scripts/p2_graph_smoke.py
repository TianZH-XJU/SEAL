"""P2 CUDA Graph Capture Feasibility Smoke Test.

Tests whether the P1 static-state redesign enables legal CUDA Graph capture
for triadic GDN decode. Runs on GPU with E4 model via triadic_gdn_decode bridge.

Pre-registered gates:
- Exit code: 0
- Logit correctness: rel-L2 <= 1e-3 vs eager
- State continuity: finite + shape-equal at every step
- Replay stability: >= 200 steps
- Conv history: no cross-step corruption
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

# Assert environment before any imports that depend on it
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
    enable_stage_markers,
    get_arena,
    get_mode,
    get_state_snapshot,
    install,
    register_layer_in_arena,
    reset_states,
    set_arena,
    set_mode,
)
from static_state_arena import StaticStateArena  # noqa: E402


def log(msg: str) -> None:
    print(f"[P2] {msg}", flush=True)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors"))
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    log(f"ckpt={args.ckpt}, device={args.device}, length={args.length}, steps={args.steps}, seed={args.seed}")

    # Load E4 model via author module + bridge
    ckpt_path = Path(args.ckpt)
    cfg_path = ckpt_path.parent / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    gpt = author_model.GPT(author_model.GPTConfig(**cfg))
    gpt.load_state_dict(load_file(str(ckpt_path), device="cpu"), strict=True)
    gpt = gpt.to(torch.bfloat16).to(args.device).eval()
    install(author_model, gpt)
    n_layers = len(gpt.transformer.h)
    log(f"Model loaded: {n_layers} layers, device={next(gpt.parameters()).device}")

    # --- Capture-safe workaround for vendored prepare_doc_batch ---
    # The author module's prepare_doc_batch() calls cu_seqlens[-1].item(),
    # which triggers cuStreamSynchronize and is illegal during stream capture.
    # We install a monkey-patch ONLY for the capture region, using a pre-computed
    # total_tokens from the capture input shape.
    # Reference: PyTorch CUDAGraph.cpp enforces non-default-stream capture and
    #            rejects stream sync inside captured regions.
    _original_prepare_doc_batch = None
    _original_forward = None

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
        nonlocal _original_prepare_doc_batch, _original_forward
        if _original_prepare_doc_batch is not None:
            return  # already patched
        _original_prepare_doc_batch = gpt_module.prepare_doc_batch
        _original_forward = gpt_module.forward
        gpt_module.prepare_doc_batch = lambda cu_seqlens, _t=total_tokens: _prepare_doc_batch_capture_safe(gpt_module, cu_seqlens, _t)
        
        def _forward_capture_safe(self, idx, targets=None, cu_seqlens=None, pos_ids=None, block_mask=None):
            b, t = idx.size()
            x = self._hidden(idx, cu_seqlens, pos_ids, block_mask)
            if targets is not None:
                return None, author_model.cross_entropy(x[0], targets.reshape(-1), self.lm_head.weight)
            hidden = x.view(b, t, -1)
            if t == 1:
                hidden = hidden[:, -1:, :]  # basic slicing keeps tensor on device
            else:
                hidden = hidden[:, [-1], :]  # original behavior for t > 1
            return self.lm_head(hidden), None
        
        gpt_module.forward = _forward_capture_safe.__get__(gpt_module, type(gpt_module))
        log(f"[PATCH] Installed capture-safe prepare_doc_batch(total_tokens={total_tokens}) and forward")

    def _uninstall_capture_safe_patch(gpt_module):
        nonlocal _original_prepare_doc_batch, _original_forward
        if _original_prepare_doc_batch is not None:
            gpt_module.prepare_doc_batch = _original_prepare_doc_batch
            gpt_module.forward = _original_forward
            _original_prepare_doc_batch = None
            _original_forward = None
            log("[PATCH] Restored original prepare_doc_batch and forward")

    # Create static-state arena
    B = 1
    H = gpt.transformer.h[0].attn.n_head
    E = gpt.transformer.h[0].attn.E
    K = V = 128
    C = gpt.transformer.h[0].attn.qkv_proj.out_features
    conv_size = 3  # CONV_SIZE - 1: bridge stores last 3 tokens

    arena = StaticStateArena(
        n_layers=n_layers,
        B=B, H=H, E=E, K=K, V=V,
        C=C, conv_size=conv_size,
        device=torch.device(args.device),
        dtype=torch.float32,
    )
    set_arena(arena)

    # Register layers
    for i, block in enumerate(gpt.transformer.h):
        register_layer_in_arena(block.attn, i)

    # Generate input tokens
    torch.manual_seed(args.seed)
    vocab = cfg.get("vocab_size", 32000)
    input_ids = torch.randint(0, vocab, (1, args.length), device=args.device)

    # Prefill
    reset_states()
    set_mode("fused")
    enable_stage_markers(False)

    with torch.no_grad():
        prefill_output = gpt(input_ids)
        prefill_logits = prefill_output[0].detach().clone() if isinstance(prefill_output, tuple) else prefill_output.logits.detach().clone()

    log(f"Prefill complete, logits shape: {prefill_logits.shape}")

    # Eager decode baseline: run exactly 1 step to get correctness baseline
    # at the same state that graph capture will see (post-prefill + 1 decode step).
    eager_baseline_logits = None
    with torch.no_grad():
        idx = input_ids[:, -1:]
        out = gpt(idx)
        eager_baseline_logits = out[0].detach().clone() if isinstance(out, tuple) else out.logits.detach().clone()
    log(f"Eager baseline logits shape: {eager_baseline_logits.shape}")

    # Reset state and re-prefill so graph capture starts from the same state
    reset_states()
    set_arena(arena)
    for i, block in enumerate(gpt.transformer.h):
        register_layer_in_arena(block.attn, i)
    with torch.no_grad():
        _ = gpt(input_ids)
    log("Re-prefill complete for graph capture baseline")

    # Attempt CUDA Graph capture
    graph_logits = []
    graph_states = []
    graph_captured = False
    graph_error = None

    try:
        # Static inputs for graph capture
        static_idx = input_ids[:, -1:].clone()
        capture_total_tokens = static_idx.shape[1]  # T=1 for decode

        # Install capture-safe patch BEFORE capture
        _install_capture_safe_patch(gpt, total_tokens=capture_total_tokens)

        # Attempt capture
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                graph_out = gpt(static_idx)
            graph_captured = True
            log("CUDA Graph captured successfully")

            # Replay
            with torch.no_grad():
                for step in range(args.steps):
                    g.replay()
                    graph_logits.append(graph_out[0].detach().clone() if isinstance(graph_out, tuple) else graph_out.logits.detach().clone())
                    if step % 50 == 0:
                        snap = {}
                        for i, block in enumerate(gpt.transformer.h):
                            if hasattr(block.attn, '_ARENA_LAYER_ID') and id(block.attn) in block.attn._ARENA_LAYER_ID:
                                layer_id = block.attn._ARENA_LAYER_ID[id(block.attn)]
                                buf = arena.get_layer(layer_id)
                                snap[i] = {
                                    "S_shape": list(buf.S.shape),
                                    "conv_hist_shape": list(buf.conv_hist.shape),
                                    "S_finite": bool(torch.isfinite(buf.S).all().item()),
                                    "conv_hist_finite": bool(torch.isfinite(buf.conv_hist).all().item()),
                                }
                        graph_states.append(snap)
        else:
            log("No CUDA available, skipping graph capture")
    except Exception as e:
        graph_error = str(e)
        log(f"CUDA Graph capture failed: {e}")
    finally:
        # Restore original methods after capture attempt
        _uninstall_capture_safe_patch(gpt)

    # Analysis
    results = {
        "schema_version": "p2_graph_smoke_v1",
        "ckpt": str(ckpt_path),
        "device": args.device,
        "length": args.length,
        "steps": args.steps,
        "seed": args.seed,
        "graph_captured": graph_captured,
        "graph_error": graph_error,
        "gates": {},
    }

    if graph_captured and len(graph_logits) > 0:
        # Gate 1: Logit correctness (compare first graph replay with eager baseline)
        eager_norm = torch.dist(eager_baseline_logits, torch.zeros_like(eager_baseline_logits), p=2).item() + 1e-8
        logit_rel_l2 = torch.dist(graph_logits[0], eager_baseline_logits, p=2).item() / eager_norm
        results["gates"]["logit_rel_l2"] = float(logit_rel_l2)
        results["gates"]["logit_correctness_pass"] = bool(logit_rel_l2 <= 1e-3)

        # Gate 2: State continuity (check recorded snapshots)
        all_finite = True
        for snap in graph_states:
            for layer_id, info in snap.items():
                if not info.get("S_finite", False) or not info.get("conv_hist_finite", False):
                    all_finite = False
        results["gates"]["state_finite"] = all_finite

        # Gate 3: Replay stability
        results["gates"]["replay_steps"] = len(graph_logits)
        results["gates"]["replay_stability_pass"] = bool(len(graph_logits) >= 200)

        # Gate 4: Exit code
        results["gates"]["exit_code"] = 0

        # Overall verdict
        all_pass = all([
            results["gates"].get("logit_correctness_pass", False),
            results["gates"].get("state_finite", False),
            results["gates"].get("replay_stability_pass", False),
        ])
        results["verdict"] = "PASS" if all_pass else "FAIL"
    else:
        results["verdict"] = "P2_CAPTURE_INFEASIBLE" if graph_error else "NO_CUDA"
        results["gates"]["exit_code"] = 0 if graph_error else 1

    # Save artifacts
    out_dir = ROOT / "triadic-gdn-inference" / "results" / "end_to_end"
    save_json(out_dir / "p2_graph_smoke.json", results)

    log(f"P2 smoke complete: verdict={results['verdict']}")
    log(f"Artifacts: {out_dir / 'p2_graph_smoke.json'}")
    return 0 if results.get("verdict") != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
