"""Phase 1 profile tool: mode-selectable decode profiler with trace fallback.

Windows only. PS §41 authorized T2 (--mode, read-only snapshot, trace/structured
output, smoke only). PS §43 authorized T3 Gate A only (--gate-a: L=64/S=2,
fused/two_pass, read-only stage markers, correctness sidecar). NO performance
conclusion, NO benchmark, NO bootstrap, NO kernel/model math change anywhere.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention"
CUTE = ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"
MODELS = ROOT / "triadic-gdn-inference" / "src" / "models"
FLA = ROOT / "triadic-gdn-inference" / "third_party" / "flash-linear-attention"
for p in (AUTHOR, CUTE, MODELS, FLA):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CKPT = ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors"
CFG = CKPT.parent / "config.json"
OUTDIR = ROOT / "triadic-gdn-inference" / "results" / "end_to_end"
MODES = ("fused", "two_pass")
TOKENIZER_REVISION = "d02ad6cb9dd2c2296a6332199fa2fdca5938fef0"
SCHEMA_VERSION = "gate_a_v1"


def validate_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return mode


def normalize_args(length: int, steps: int, smoke: bool, gate_a: bool = False,
                   formal: bool = False) -> tuple[int, int]:
    """Gate A is L=64/S=2; smoke is L<=128/S=4; formal keeps the given L/S.
    No speedup/bootstrap anywhere."""
    if gate_a and formal:
        raise ValueError("--gate-a and --formal are mutually exclusive")
    if smoke and (gate_a or formal):
        raise ValueError("--smoke cannot be combined with --gate-a/--formal")
    if gate_a:
        return 64, 2
    if smoke:
        return min(length, 128), 4
    return length, steps


def build_stem(run_id: str | None, mode: str, length: int, gate_a: bool = False,
               formal: bool = False) -> str:
    """formal_<run_id> must not double the prefix: formal run_id may not start with formal_."""
    if formal:
        if run_id is None or run_id.startswith("formal_"):
            raise ValueError("formal run_id is required and must not start with 'formal_'")
        return f"formal_{run_id}"
    if gate_a:
        return f"gateA_{run_id}"
    return f"profile_{mode}_L{length}"


def trace_status(backend: str, error: str | None = None, active: str | None = None,
                 events_path: Path | None = None) -> dict:
    return {
        "requested": backend,
        "active": active if active is not None else (backend if error is None else "torch_structured"),
        "error": error,
        "events_path": str(events_path) if events_path is not None else None,
        "nsight": "unavailable (not attempted)",
    }


def tensor_hash(t: torch.Tensor) -> str:
    buf = io.BytesIO()
    torch.save(t.detach().cpu().contiguous(), buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def tensor_audit(t: torch.Tensor) -> dict:
    """Real tensor facts only; no fabricated stage or timing values."""
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "finite": bool(torch.isfinite(t).all()),
        "absmax": float(t.float().abs().max()) if t.numel() else 0.0,
        "sha256": tensor_hash(t),
    }


def load_model(mode: str):
    import model as author_model
    from triadic_gdn_decode import install, reset_states, set_mode
    from safetensors.torch import load_file
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise RuntimeError("TRITON_DEFAULT_FP_FUSION must be explicitly 0")
    gpt = author_model.GPT(author_model.GPTConfig(**cfg))
    gpt.load_state_dict(load_file(str(CKPT), device="cpu"), strict=True)
    gpt = gpt.to(torch.bfloat16).to("cuda").eval()
    install(author_model, gpt)
    reset_states()
    set_mode(mode)
    return gpt, cfg


def _write_events(path: Path, run_id: str, prof, mode: str, length: int, steps: int,
                  stage_table: list[dict], note: str) -> None:
    """Real structured event export: only mark structured fallback if this succeeds."""
    events = [
        {"key": e.key, "self_device_us": e.self_device_time_total,
         "self_cpu_us": e.self_cpu_time_total, "count": e.count}
        for e in prof.key_averages()
    ]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "mode": mode,
        "length": length,
        "steps": steps,
        "note": note,
        "stage_table": stage_table,
        "events": events,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _stage_table(prof, labels: tuple[str, ...], cpu_wall_us: float,
                 cuda_event_us: float) -> tuple[list[dict], list[str]]:
    """Aggregate real record_function events; unavailable is never fabricated."""
    counts: dict[str, int] = {}
    cpu: dict[str, float] = {}
    dev: dict[str, float] = {}
    for e in prof.key_averages():
        if e.key not in labels:
            continue
        counts[e.key] = counts.get(e.key, 0) + e.count
        cpu[e.key] = cpu.get(e.key, 0.0) + e.self_cpu_time_total
        dev[e.key] = dev.get(e.key, 0.0) + e.self_device_time_total
    table: list[dict] = []
    missing: list[str] = []
    for label in labels:
        if label == "host_dispatch_launch_gap":
            gap = cpu_wall_us - cuda_event_us
            table.append({
                "stage": label, "status": "derived",
                "cpu_wall_us": cpu_wall_us, "cuda_event_us": cuda_event_us,
                "value_us": max(0.0, gap), "host_gap_clamped": gap < 0,
                "note": "derived; cpu_wall_us includes profiler overhead, not TPOT",
            })
        elif label in counts:
            table.append({
                "stage": label, "status": "ok", "count": counts[label],
                "self_cpu_us": cpu[label], "self_device_us": dev[label],
            })
        else:
            table.append({"stage": label, "status": "unavailable"})
            missing.append(label)
    return table, missing


def profile_mode(gpt, cfg, mode: str, length: int, steps: int, trace_backend: str,
                 mode_order: list[str], gate_a: bool = False, formal: bool = False,
                 smoke_run: bool = False, run_id: str | None = None):
    validate_mode(mode)
    import triadic_gdn_decode as d
    from torch.profiler import record_function  # noqa: F401 (markers live in bridge)

    instrumented = gate_a or formal
    d.reset_states()
    d.set_mode(mode)
    if instrumented:
        d.enable_stage_markers(True)
    torch.manual_seed(20261126)
    prompt = torch.randint(0, cfg["vocab_size"], (1, length), device="cuda")
    tokens = torch.randint(0, cfg["vocab_size"], (1, steps), device="cuda")
    token_hash = tensor_hash(tokens)
    logits = None  # warmup logits, kept only for T2-compatible finite field

    with torch.inference_mode():
        gpt._hidden(prompt, None, None, None)
        for t in range(min(2, steps)):
            logits = gpt.decode_step(tokens[:, t:t + 1])
        torch.cuda.synchronize()
        load_peak_mb = torch.cuda.max_memory_allocated() / 2**20
        torch.cuda.reset_peak_memory_stats()

        cuda_start = torch.cuda.Event(enable_timing=True)
        cuda_end = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        cuda_start.record()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for t in range(steps):
                gpt.decode_step(tokens[:, t:t + 1])
            torch.cuda.synchronize()
        cuda_end.record()
        cuda_end.synchronize()
        cpu_wall_us = (time.perf_counter() - t0) * 1e6
        cuda_event_us = cuda_start.elapsed_time(cuda_end) * 1e3
        profile_peak_mb = torch.cuda.max_memory_allocated() / 2**20

    # Independent correctness run (no profiler, outside all timed regions).
    corr_logits = None
    corr_snap = None
    if instrumented:
        with torch.inference_mode():
            d.reset_states()
            gpt._hidden(prompt, None, None, None)
            for t in range(steps):
                corr_logits = gpt.decode_step(tokens[:, t:t + 1])
            corr_snap = d.get_state_snapshot()

    snap = d.get_state_snapshot()  # read-only deep copy, outside profiled region
    state_count = len(snap)

    labels = d.STAGE_LABELS
    stage_table, missing = _stage_table(prof, labels, cpu_wall_us, cuda_event_us)
    stage_status = "available" if not missing else "unavailable"
    table = prof.key_averages().table(sort_by="self_device_time_total", row_limit=25)
    events = sorted(
        ({"key": e.key, "self_device_us": e.self_device_time_total,
          "self_cpu_us": e.self_cpu_time_total, "count": e.count}
         for e in prof.key_averages()),
        key=lambda r: r["self_device_us"], reverse=True)[:25]

    # Trace: only claim structured fallback when a real events file is written.
    stem = build_stem(run_id, mode, length, gate_a=gate_a, formal=formal)
    trace_path = OUTDIR / f"{stem}.trace.json"
    events_path = OUTDIR / f"{stem}_events.json"
    note = "Gate A stage-marker availability smoke; not a TPOT/bottleneck measurement"
    if trace_backend == "chrome":
        try:
            prof.export_chrome_trace(str(trace_path))
            trace = trace_status("chrome")
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            try:
                _write_events(events_path, run_id or stem, prof, mode, length, steps,
                              stage_table, note)
                trace = trace_status("chrome", error=err, active="torch_structured",
                                     events_path=events_path)
            except Exception as exc2:
                trace = trace_status("chrome", error=f"{err}; events write failed: {exc2}",
                                     active="unavailable")
    else:
        try:
            _write_events(events_path, run_id or stem, prof, mode, length, steps,
                          stage_table, note)
            trace = trace_status("structured", active="torch_structured",
                                 events_path=events_path)
        except Exception as exc:
            trace = trace_status("structured", error=f"events write failed: {exc}",
                                 active="unavailable")

    finite_t2 = bool(torch.isfinite(logits).all()) if logits is not None else False
    meta = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_sha256": hashlib.sha256(CKPT.read_bytes()).hexdigest(),
        "baseline_commit": subprocess_check(),
        "run_id": run_id or stem,
        "gate_a": gate_a,
        "formal": formal,
        "smoke": smoke_run,
        "mode": mode, "mode_order": mode_order,
        "length": length, "steps": steps, "batch": 1,
        "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION", "UNSET"),
        "tokenizer_revision": TOKENIZER_REVISION,
        "token_hash": token_hash,
        "seed": 20261126,
        "abort_reason": None,
        "instrumented": True,
        "trace": trace,
        "stage_table": stage_table,
        "stage_status": stage_status,
        "missing_stages": missing,
        "stage_labels": list(labels),
        "top_events": events,
        "cpu_wall_us": cpu_wall_us,
        "cuda_event_us": cuda_event_us,
        "instrumentation_overhead_us": None,
        "overhead_note": "not measured separately; profiler overhead is inside cpu_wall_us; profile is NOT TPOT",
        "independent": False,
        "purpose": ("formal_t3_diagnostic" if formal else
                    "stage_marker_availability" if gate_a else "tool_connectivity"),
        "finite": finite_t2,
        "state_count": state_count,
        "snapshot_tensors": state_count,
        "peak_memory_mb_load": load_peak_mb,
        "peak_memory_mb_profile": profile_peak_mb,
        "peak_memory_note": "load peak read before reset_peak_memory_stats; profile peak read after reset",
    }

    sidecar = None
    if instrumented:
        all_finite = bool(torch.isfinite(corr_logits).all()) if corr_logits is not None else False
        states = {}
        for index, (_mid, rec) in enumerate(corr_snap.items()):
            s_audit = tensor_audit(rec["S"])
            c_audit = tensor_audit(rec["conv_hist"])
            all_finite = all_finite and s_audit["finite"] and c_audit["finite"]
            states[str(index)] = {"S": s_audit, "conv_hist": c_audit}
        sidecar = {
            "schema_version": "gate_a_sidecar_v1",
            "run_id": run_id,
            "mode": mode,
            "formal": formal, "smoke": smoke_run,
            "length": length, "steps": steps, "batch": 1,
            "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION", "UNSET"),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "baseline_commit": subprocess_check(),
            "source": "independent_correctness_run (no profiler, outside timing)",
            "state_count": len(corr_snap),
            "final_logits": corr_logits.float().cpu().flatten().tolist(),
            "logits_finite": bool(torch.isfinite(corr_logits).all()) if corr_logits is not None else False,
            "all_finite": all_finite,
            "states": states,
        }
        meta["finite"] = all_finite
    return table, meta, snap, sidecar


def subprocess_check() -> str:
    import subprocess
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="fused")
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gate-a", action="store_true")
    ap.add_argument("--formal", action="store_true")
    ap.add_argument("--smoke-run", action="store_true")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--mode-order", default=None)
    ap.add_argument("--trace-backend", choices=("chrome", "structured"), default="chrome")
    args = ap.parse_args()
    length, steps = normalize_args(args.length, args.steps, args.smoke,
                                   args.gate_a, args.formal)
    validate_mode(args.mode)
    run_id = args.run_id or (
        f"{args.mode}_L{length}_S{steps}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        if (args.gate_a or args.formal) else None
    )
    mode_order = args.mode_order.split(",") if args.mode_order else [args.mode]
    OUTDIR.mkdir(parents=True, exist_ok=True)
    gpt, cfg = load_model(args.mode)
    table, meta, _snap, sidecar = profile_mode(
        gpt, cfg, args.mode, length, steps, args.trace_backend, mode_order,
        gate_a=args.gate_a, formal=args.formal, smoke_run=args.smoke_run, run_id=run_id,
    )
    if args.gate_a or args.formal:
        stem = build_stem(run_id, args.mode, length,
                          gate_a=args.gate_a, formal=args.formal)
        (OUTDIR / f"{stem}.txt").write_text(table + "\n", encoding="utf-8")
        (OUTDIR / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (OUTDIR / f"{stem}_sidecar.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    else:
        stem = f"profile_{args.mode}_L{length}"
        (OUTDIR / f"{stem}.txt").write_text(table + "\n", encoding="utf-8")
        (OUTDIR / f"{stem}_stages.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({
        "mode": args.mode, "length": length, "steps": steps,
        "smoke": args.smoke, "gate_a": args.gate_a, "formal": args.formal,
        "smoke_run": args.smoke_run, "run_id": run_id,
        "mode_order": mode_order,
        "finite": meta["finite"], "state_count": meta["state_count"],
        "trace_backend": meta["trace"]["active"],
        "stage_status": meta["stage_status"],
        "missing_stages": meta["missing_stages"],
        "peak_memory_mb_load": meta["peak_memory_mb_load"],
        "peak_memory_mb_profile": meta["peak_memory_mb_profile"],
    }, indent=2))


if __name__ == "__main__":
    main()
