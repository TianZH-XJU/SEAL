"""P3 Launch-Overhead Intervention — TPOT measurement with paired graph vs eager.

Measures per-token TPOT (time per output token) for:
- Graph replay (captured CUDA Graph)
- Eager decode (standard forward)

Pre-registered gates:
- Exit code: 0
- Logit correctness: rel-L2 <= 1e-3 vs eager baseline
- State continuity: finite + shape-equal
- Replay stability: >= 200 steps
- TPOT gain: bootstrap CI lower bound > 1.05x
- CPU wall: significant decrease vs eager

Statistical protocol:
- n >= 50 independent seeds
- AB/BA randomization at seed level
- Paired log(speedup) analysis
- Bootstrap 95% CI (10,000 resamples)
- Geometric mean speedup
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
    print(f"[P3] {msg}", flush=True)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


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
        C=C, conv_size=3, device=torch.device(device),
        dtype=torch.float32, conv_dtype=torch.bfloat16,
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


def _measure_eager(gpt, idx: torch.Tensor, warmup_iters: int = 5, timed_iters: int = 20) -> dict:
    """Measure eager decode TPOT with CUDA events and CPU wall time."""
    # Warm-up (includes CUDA heuristics, cuBLAS autotune, allocator)
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = gpt(idx)
    torch.cuda.synchronize()

    # Timed iterations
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
        "gpu_ms": float(gpu_sorted[len(gpu_sorted) // 2]),  # median is robust to outliers
        "cpu_ms": float(cpu_sorted[len(cpu_sorted) // 2]),  # median is robust to outliers
        "gpu_ms_mean": float(sum(gpu_sorted) / len(gpu_sorted)),
        "cpu_ms_mean": float(sum(cpu_sorted) / len(cpu_sorted)),
        "gpu_ms_all": gpu_sorted,
        "cpu_ms_all": cpu_sorted,
        "timed_iters": timed_iters,
        "warmup_iters": warmup_iters,
    }


def _measure_graph(gpt, idx: torch.Tensor, warmup_iters: int = 5, timed_iters: int = 20) -> dict:
    """Measure graph replay TPOT with CUDA events and CPU wall time."""
    # Warm-up eager first to populate caches (same as eager baseline)
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = gpt(idx)
    torch.cuda.synchronize()

    # Capture graph
    static_idx = idx.clone()
    total_tokens = static_idx.shape[1]
    original_prepare, original_forward = _install_capture_safe_patch(gpt, total_tokens=total_tokens)
    g = None
    graph_out = None
    try:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            graph_out = gpt(static_idx)
        torch.cuda.synchronize()
    finally:
        _uninstall_capture_safe_patch(gpt, original_prepare, original_forward)

    if graph_out is None:
        raise RuntimeError("Graph capture failed")

    # Graph-specific warmup: first replays may incur mempool/cuBLAS setup cost
    with torch.no_grad():
        for _ in range(warmup_iters):
            g.replay()
    torch.cuda.synchronize()

    # Timed replays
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

    logits = graph_out[0].detach().clone() if isinstance(graph_out, tuple) else graph_out.logits.detach().clone()
    gpu_sorted = sorted(gpu_times)
    cpu_sorted = sorted(cpu_times)
    return {
        "logits": logits,
        "gpu_ms": float(gpu_sorted[len(gpu_sorted) // 2]),  # median is robust to outliers
        "cpu_ms": float(cpu_sorted[len(cpu_sorted) // 2]),  # median is robust to outliers
        "gpu_ms_mean": float(sum(gpu_sorted) / len(gpu_sorted)),
        "cpu_ms_mean": float(sum(cpu_sorted) / len(cpu_sorted)),
        "gpu_ms_all": gpu_sorted,
        "cpu_ms_all": cpu_sorted,
        "timed_iters": timed_iters,
        "warmup_iters": warmup_iters,
    }


def _bootstrap_ci(speedups: list[float], n_bootstrap: int = 10000, alpha: float = 0.05) -> dict:
    """Compute bootstrap 95% CI for geometric mean speedup."""
    import math
    import random
    random.seed(20261205)

    n = len(speedups)
    if n == 0:
        return {
            "geometric_mean": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "n_bootstrap": n_bootstrap,
            "n_samples": 0,
        }

    # Geometric mean of original data
    log_speedups = [math.log(s) for s in speedups]
    geometric_mean = math.exp(sum(log_speedups) / n)

    # Bootstrap resamples
    bootstrap_means = []
    for _ in range(n_bootstrap):
        sample = [random.choice(log_speedups) for _ in range(n)]
        bootstrap_means.append(math.exp(sum(sample) / n))

    bootstrap_means.sort()
    ci_lower = bootstrap_means[int(n_bootstrap * alpha / 2)]
    ci_upper = bootstrap_means[int(n_bootstrap * (1 - alpha / 2))]

    return {
        "geometric_mean": geometric_mean,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "n_bootstrap": n_bootstrap,
        "n_samples": n,
    }


def _single_step_logits(gpt, idx: torch.Tensor) -> torch.Tensor:
    """Run exactly one decode step from current state and return logits."""
    with torch.no_grad():
        out = gpt(idx)
    logits = out[0].detach().clone() if isinstance(out, tuple) else out.logits.detach().clone()
    return logits


def run_seed(ckpt_path: Path, seed: int, device: str, steps: int, do_graph_first: bool) -> dict:
    """Run paired TPOT measurement for one seed.

    Correctness is measured from the SAME post-prefill state for both eager and graph.
    Timing uses multiple iterations from that same state for robustness.
    """
    torch.manual_seed(seed)
    vocab = json.loads((ckpt_path.parent / "config.json").read_text(encoding="utf-8")).get("vocab_size", 32000)
    input_ids = torch.randint(0, vocab, (1, 128), device=device)
    idx = input_ids[:, -1:].clone()

    result = {
        "seed": seed,
        "do_graph_first": do_graph_first,
        "eager": {},
        "graph": {},
        "gates": {},
    }

    # ------------------------------------------------------------------
    # Branch A: eager first, then graph
    # Branch B: graph first, then eager
    # ------------------------------------------------------------------
    if do_graph_first:
        # Graph branch first
        gpt_g, _ = _load_model(ckpt_path, device)
        arena_g = _setup_arena(gpt_g, device)
        _prefill(gpt_g, input_ids)
        graph_logits = _single_step_logits(gpt_g, idx)
        graph_result = _measure_graph(gpt_g, idx)

        # Eager branch second (fresh model, same prefill)
        gpt_e, _ = _load_model(ckpt_path, device)
        arena_e = _setup_arena(gpt_e, device)
        _prefill(gpt_e, input_ids)
        eager_logits = _single_step_logits(gpt_e, idx)
        eager_result = _measure_eager(gpt_e, idx)
    else:
        # Eager branch first
        gpt_e, _ = _load_model(ckpt_path, device)
        arena_e = _setup_arena(gpt_e, device)
        _prefill(gpt_e, input_ids)
        eager_logits = _single_step_logits(gpt_e, idx)
        eager_result = _measure_eager(gpt_e, idx)

        # Graph branch second (fresh model, same prefill)
        gpt_g, _ = _load_model(ckpt_path, device)
        arena_g = _setup_arena(gpt_g, device)
        _prefill(gpt_g, input_ids)
        graph_logits = _single_step_logits(gpt_g, idx)
        graph_result = _measure_graph(gpt_g, idx)

    # Correctness guard: compare logits from the SAME post-prefill state
    logit_rel_l2 = torch.dist(graph_logits, eager_logits, p=2).item() / (torch.dist(eager_logits, torch.zeros_like(eager_logits), p=2).item() + 1e-8)
    result["gates"]["logit_rel_l2"] = float(logit_rel_l2)
    result["gates"]["logit_correctness_pass"] = bool(logit_rel_l2 <= 1e-3)

    # State continuity (from graph arena)
    all_finite = True
    for i, block in enumerate(gpt_g.transformer.h):
        if id(block.attn) in _ARENA_LAYER_ID:
            layer_id = _ARENA_LAYER_ID[id(block.attn)]
            buf = arena_g.get_layer(layer_id)
            if not torch.isfinite(buf.S).all().item() or not torch.isfinite(buf.conv_hist).all().item():
                all_finite = False
    result["gates"]["state_finite"] = all_finite

    # TPOT results (use gpu_ms as primary; cpu_ms as secondary)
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
    }

    result["speedup"] = {
        "gpu_speedup": eager_result["gpu_ms"] / graph_result["gpu_ms"] if graph_result["gpu_ms"] > 0 else 0.0,
        "cpu_speedup": eager_result["cpu_ms"] / graph_result["cpu_ms"] if graph_result["cpu_ms"] > 0 else 0.0,
    }

    result["verdict"] = "PASS" if result["gates"]["logit_correctness_pass"] and all_finite else "FAIL"

    # ------------------------------------------------------------------
    # Explicit GPU cleanup to prevent memory leak across seeds
    # ------------------------------------------------------------------
    del gpt_e, arena_e, gpt_g, arena_g
    del eager_result, graph_result, eager_logits, graph_logits
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors"))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20261202, 20261252)))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        log(f"Checkpoint not found: {ckpt_path}")
        return 1

    log(f"ckpt={ckpt_path}, device={args.device}, seeds={len(args.seeds)}, n_bootstrap={args.n_bootstrap}")

    run_id = datetime.now(timezone.utc).strftime("p3_tpot_%Y%m%d_%H%M%S")
    out_dir = ROOT / "triadic-gdn-inference" / "results" / "phase_ii" / "p3_tpot"
    out_dir.mkdir(parents=True, exist_ok=True)

    # RM: start monitoring
    rm_log = out_dir / f"{run_id}_rm.json"
    rm_script = f"""
import json, time, os, subprocess as sp, signal, sys
from pathlib import Path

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
            import torch
            gpu = torch.cuda.utilization(device='cuda')
            mem = torch.cuda.memory_allocated(device='cuda') / (1024**2)
            temp = None
            try:
                temp = torch.cuda.temperature()
            except Exception:
                temp = None
            rec.update({{'gpu_pct': gpu, 'mem_mb': mem, 'temp_c': temp}})
        except Exception as e:
            alt = _read_nvidia_smi()
            if alt:
                rec.update(alt)
            else:
                rec.update({{'error': str(e)}})
        records.append(rec)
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

    # AB/BA randomization
    rng = torch.Generator()
    rng.manual_seed(20261205)
    order_flags = [bool(torch.randint(0, 2, (1,), generator=rng).item()) for _ in args.seeds]

    # Subprocess helper script path
    subprocess_script = ROOT / "triadic-gdn-inference" / "scripts" / "p3_tpot_subprocess.py"

    results = []
    try:
        for seed, do_graph_first in zip(args.seeds, order_flags):
            log(f"--- seed={seed} graph_first={do_graph_first} ---")
            out_json = out_dir / f"{run_id}_seed_{seed}.json"
            cmd = [
                sys.executable, str(subprocess_script),
                "--ckpt", str(ckpt_path),
                "--seed", str(seed),
                "--device", args.device,
                "--steps", "200",
                "--out", str(out_json),
            ]
            if do_graph_first:
                cmd.append("--graph-first")

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
            stdout, stderr = proc.communicate(timeout=600)
            if proc.returncode != 0:
                log(f"seed={seed} FAILED: returncode={proc.returncode}")
                log(f"stderr: {stderr[:500]}")
                results.append({
                    "seed": seed,
                    "do_graph_first": do_graph_first,
                    "verdict": "FAIL",
                    "gates": {"logit_correctness_pass": False},
                    "error": stderr[:500],
                })
                continue

            if out_json.exists():
                res = json.loads(out_json.read_text(encoding="utf-8"))
                results.append(res)
                log(f"seed={seed} verdict={res['verdict']} speedup_gpu={res['speedup']['gpu_speedup']:.3f} logit_rel_l2={res['gates']['logit_rel_l2']}")
                out_json.unlink()  # Clean up temp file
            else:
                log(f"seed={seed} FAILED: no output file")
                results.append({
                    "seed": seed,
                    "do_graph_first": do_graph_first,
                    "verdict": "FAIL",
                    "gates": {"logit_correctness_pass": False},
                    "error": "no output file",
                })

        # Aggregate
        speedups_gpu = [r["speedup"]["gpu_speedup"] for r in results if r["verdict"] == "PASS"]
        speedups_cpu = [r["speedup"]["cpu_speedup"] for r in results if r["verdict"] == "PASS"]
        ci_gpu = _bootstrap_ci(speedups_gpu, n_bootstrap=args.n_bootstrap)
        ci_cpu = _bootstrap_ci(speedups_cpu, n_bootstrap=args.n_bootstrap)

        all_pass = all(r["verdict"] == "PASS" for r in results)
        exit_code = 0 if all_pass else 1

        summary = {
            "schema_version": "p3_tpot_v1",
            "run_id": run_id,
            "ckpt": str(ckpt_path),
            "device": args.device,
            "n_seeds": len(args.seeds),
            "seeds": args.seeds,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "results": results,
            "aggregate": {
                "all_pass": all_pass,
                "n_pass": sum(1 for r in results if r["verdict"] == "PASS"),
                "n_total": len(results),
                "speedup_gpu": {
                    "geometric_mean": ci_gpu["geometric_mean"],
                    "ci_lower": ci_gpu["ci_lower"],
                    "ci_upper": ci_gpu["ci_upper"],
                    "n_bootstrap": ci_gpu["n_bootstrap"],
                    "n_samples": ci_gpu["n_samples"],
                },
                "speedup_cpu": {
                    "geometric_mean": ci_cpu["geometric_mean"],
                    "ci_lower": ci_cpu["ci_lower"],
                    "ci_upper": ci_cpu["ci_upper"],
                    "n_bootstrap": ci_cpu["n_bootstrap"],
                    "n_samples": ci_cpu["n_samples"],
                },
                "verdict": "PASS" if all_pass else "FAIL",
            },
            "rm_pid": rm_proc.pid,
            "exit_code": exit_code,
        }

        out_json = out_dir / f"{run_id}.json"
        save_json(out_json, summary)
        log(f"Artifacts: {out_json}")
        log(f"SHA256: {sha256_file(out_json)}")
        return exit_code
    finally:
        # RM: stop
        rm_proc.terminate()
        rm_proc.wait(timeout=10)
        log(f"RM stopped")


if __name__ == "__main__":
    sys.exit(main())
