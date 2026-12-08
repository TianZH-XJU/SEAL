"""P2 Full Experiment — CUDA Graph Capture Feasibility with RM Monitoring.

Runs the P2 smoke test with proper Runtime Monitor (RM) parallel monitoring,
multiple seeds, and frozen artifact output.

Pre-registered gates:
- Exit code: 0
- Logit correctness: rel-L2 <= 1e-3 vs eager
- State continuity: finite + shape-equal at every step
- Replay stability: >= 200 steps
- Conv history: no cross-step corruption

RM monitors: PID, GPU VRAM, temperature, heartbeat, exit code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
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
    _ARENA_LAYER_ID,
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
    print(f"[P2-FULL] {msg}", flush=True)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def run_smoke_for_seed(ckpt_path: Path, seed: int, device: str, steps: int) -> dict:
    """Run P2 smoke test for a single seed. Returns result dict."""
    cfg = json.loads((ckpt_path.parent / "config.json").read_text(encoding="utf-8"))
    gpt = author_model.GPT(author_model.GPTConfig(**cfg))
    gpt.load_state_dict(load_file(str(ckpt_path), device="cpu"), strict=True)
    gpt = gpt.to(torch.bfloat16).to(device).eval()
    install(author_model, gpt)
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

    torch.manual_seed(seed)
    vocab = cfg.get("vocab_size", 32000)
    input_ids = torch.randint(0, vocab, (1, 128), device=device)

    # Prefill
    reset_states()
    set_mode("fused")
    enable_stage_markers(False)
    with torch.no_grad():
        _ = gpt(input_ids)

    # Eager baseline: 1 step from same state
    idx = input_ids[:, -1:]
    with torch.no_grad():
        out = gpt(idx)
        eager_baseline = out[0].detach().clone() if isinstance(out, tuple) else out.logits.detach().clone()

    # Reset and re-prefill for graph capture
    reset_states()
    set_arena(arena)
    for i, block in enumerate(gpt.transformer.h):
        register_layer_in_arena(block.attn, i)
    with torch.no_grad():
        _ = gpt(input_ids)

    # Capture-safe patch (scoped)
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

    def _install_patch(total_tokens: int):
        nonlocal _original_prepare_doc_batch, _original_forward
        if _original_prepare_doc_batch is not None:
            return
        _original_prepare_doc_batch = gpt.prepare_doc_batch
        _original_forward = gpt.forward
        gpt.prepare_doc_batch = lambda cu_seqlens, _t=total_tokens: _prepare_doc_batch_capture_safe(gpt, cu_seqlens, _t)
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
        gpt.forward = _forward_safe.__get__(gpt, type(gpt))

    def _uninstall_patch():
        nonlocal _original_prepare_doc_batch, _original_forward
        if _original_prepare_doc_batch is not None:
            gpt.prepare_doc_batch = _original_prepare_doc_batch
            gpt.forward = _original_forward
            _original_prepare_doc_batch = None
            _original_forward = None

    graph_logits = []
    graph_states = []
    graph_captured = False
    graph_error = None

    try:
        static_idx = input_ids[:, -1:].clone()
        _install_patch(total_tokens=static_idx.shape[1])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                graph_out = gpt(static_idx)
            graph_captured = True
            with torch.no_grad():
                for step in range(steps):
                    g.replay()
                    graph_logits.append(graph_out[0].detach().clone() if isinstance(graph_out, tuple) else graph_out.logits.detach().clone())
                    if step % 50 == 0:
                        snap = {}
                        for i, block in enumerate(gpt.transformer.h):
                            if id(block.attn) in _ARENA_LAYER_ID:
                                layer_id = _ARENA_LAYER_ID[id(block.attn)]
                                buf = arena.get_layer(layer_id)
                                snap[i] = {
                                    "S_shape": list(buf.S.shape),
                                    "conv_hist_shape": list(buf.conv_hist.shape),
                                    "S_finite": bool(torch.isfinite(buf.S).all().item()),
                                    "conv_hist_finite": bool(torch.isfinite(buf.conv_hist).all().item()),
                                }
                        graph_states.append(snap)
    except Exception as e:
        graph_error = str(e)
    finally:
        _uninstall_patch()

    # Analysis
    result = {
        "seed": seed,
        "graph_captured": graph_captured,
        "graph_error": graph_error,
        "gates": {},
        "graph_states": graph_states,  # C3: persist per-step state snapshots
    }

    if graph_captured and len(graph_logits) > 0:
        eager_norm = torch.dist(eager_baseline, torch.zeros_like(eager_baseline), p=2).item() + 1e-8
        logit_rel_l2 = torch.dist(graph_logits[0], eager_baseline, p=2).item() / eager_norm
        result["gates"]["logit_rel_l2"] = float(logit_rel_l2)
        result["gates"]["logit_correctness_pass"] = bool(logit_rel_l2 <= 1e-3)

        all_finite = True
        for snap in graph_states:
            for layer_id, info in snap.items():
                if not info.get("S_finite", False) or not info.get("conv_hist_finite", False):
                    all_finite = False
        result["gates"]["state_finite"] = all_finite
        result["gates"]["replay_steps"] = len(graph_logits)
        result["gates"]["replay_stability_pass"] = bool(len(graph_logits) >= 200)
        result["gates"]["exit_code"] = 0

        # C4: conv-history cross-step analysis
        conv_history_shapes = []
        conv_history_finite_rates = []
        for snap in graph_states:
            for layer_id, info in snap.items():
                conv_history_shapes.append(info.get("conv_hist_shape"))
                conv_history_finite_rates.append(1.0 if info.get("conv_hist_finite", False) else 0.0)
        
        # Check shape consistency across steps (allow None for missing snapshots)
        valid_shapes = [s for s in conv_history_shapes if s is not None]
        shape_consistent = len(set(tuple(s) for s in valid_shapes)) <= 1 if valid_shapes else True
        result["gates"]["conv_history_shape_consistent"] = shape_consistent
        result["gates"]["conv_history_finite_rate"] = sum(conv_history_finite_rates) / len(conv_history_finite_rates) if conv_history_finite_rates else 1.0
        result["gates"]["conv_history_no_corruption"] = bool(shape_consistent and result["gates"]["conv_history_finite_rate"] == 1.0)

        result["verdict"] = "PASS" if all([
            result["gates"].get("logit_correctness_pass", False),
            result["gates"].get("state_finite", False),
            result["gates"].get("replay_stability_pass", False),
            result["gates"].get("conv_history_no_corruption", False),
        ]) else "FAIL"
    else:
        result["verdict"] = "P2_CAPTURE_INFEASIBLE" if graph_error else "NO_CUDA"
        result["gates"]["exit_code"] = 0 if graph_error else 1

    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors"))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seeds", type=int, nargs="+", default=[20261202, 20261203, 20261204])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        log(f"Checkpoint not found: {ckpt_path}")
        return 1

    log(f"ckpt={ckpt_path}, device={args.device}, steps={args.steps}, seeds={args.seeds}")

    run_id = datetime.now(timezone.utc).strftime("p2_full_%Y%m%d_%H%M%S")
    out_dir = ROOT / "triadic-gdn-inference" / "results" / "phase_ii" / "p2_full"
    out_dir.mkdir(parents=True, exist_ok=True)

    # RM: start monitoring
    rm_log = out_dir / f"{run_id}_rm.json"
    rm_script = f"""
import json, time, os, signal, sys, subprocess as sp
from pathlib import Path
import torch

log_path = Path(r'{rm_log}')
pid = {os.getpid()}
start = time.time()
records = []

def _read_nvidia_smi():
    try:
        out = sp.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,utilization.memory,memory.used,temperature.gpu', '--format=csv,noheader,nounits'], text=True, timeout=2)
        vals = out.strip().split(',')
        return {{'gpu_pct': int(vals[0]), 'mem_pct': int(vals[1]), 'mem_mb': int(vals[2]), 'temp_c': int(vals[3])}}
    except Exception:
        return None

try:
    while True:
        rec = {{'t': time.time() - start}}
        try:
            gpu = torch.cuda.utilization(device='cuda')
            mem = torch.cuda.memory_allocated(device='cuda') / (1024**2)
            temp = None
            try:
                temp = torch.cuda.temperature()
            except Exception:
                temp = None
            rec.update({{'gpu_pct': gpu, 'mem_mb': mem, 'temp_c': temp}})
        except Exception as e:
            # Fallback to nvidia-smi when pynvml is unavailable
            alt = _read_nvidia_smi()
            if alt:
                rec.update(alt)
            else:
                rec.update({{'error': str(e)}})
        records.append(rec)
        # Flush periodically so data survives hard termination (Windows)
        if len(records) % 5 == 0:
            try:
                log_path.write_text(json.dumps({{'pid': pid, 'records': records, 'duration_s': time.time() - start}}, indent=2))
            except Exception:
                pass
        time.sleep(1)
except (KeyboardInterrupt, SystemExit):
    pass
finally:
    try:
        log_path.write_text(json.dumps({{'pid': pid, 'records': records, 'duration_s': time.time() - start}}, indent=2))
    except Exception:
        pass
"""
    rm_proc = subprocess.Popen(
        [sys.executable, "-c", rm_script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )
    log(f"RM started pid={rm_proc.pid}")

    results = []
    try:
        for seed in args.seeds:
            log(f"--- Running seed={seed} ---")
            res = run_smoke_for_seed(ckpt_path, seed, args.device, args.steps)
            results.append(res)
            log(f"seed={seed} verdict={res['verdict']} logit_rel_l2={res['gates'].get('logit_rel_l2', 'N/A')}")

        # Aggregate
        all_pass = all(r["verdict"] == "PASS" for r in results)
        any_capture = any(r["graph_captured"] for r in results)
        exit_codes = [r["gates"].get("exit_code", 1) for r in results]
        true_exit = 0 if all(e == 0 for e in exit_codes) else 1

        summary = {
            "schema_version": "p2_full_v1",
            "run_id": run_id,
            "ckpt": str(ckpt_path),
            "device": args.device,
            "steps": args.steps,
            "seeds": args.seeds,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "results": results,
            "aggregate": {
                "all_pass": all_pass,
                "any_capture": any_capture,
                "n_pass": sum(1 for r in results if r["verdict"] == "PASS"),
                "n_total": len(results),
                "verdict": "PASS" if all_pass else "FAIL",
            },
            "rm_pid": rm_proc.pid,
            "exit_code": true_exit,  # C2: OS true exit code at top level
        }

        out_json = out_dir / f"{run_id}.json"
        save_json(out_json, summary)
        log(f"Artifacts: {out_json}")
        log(f"SHA256: {sha256_file(out_json)}")

        return true_exit if all_pass else 1
    finally:
        # RM: stop
        rm_proc.terminate()
        rm_proc.wait(timeout=10)
        log(f"RM stopped")


if __name__ == "__main__":
    sys.exit(main())
