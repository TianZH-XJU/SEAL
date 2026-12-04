"""Operator microbenchmark for one Triadic GDN recurrent decode step.

SM86 / Windows. Reads the frozen benchmark_manifest.json; outputs JSON with
per-token latency, state traffic and effective bandwidth. No model involved.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "triadic-gdn-inference" / "src" / "kernels"))
from triadic_decode_two_pass import triadic_decode_two_pass  # noqa: E402
from triadic_decode_fused import triadic_decode_fused  # noqa: E402

MANIFEST = ROOT / "triadic-gdn-inference" / "results" / "manifests" / "benchmark_manifest.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--label", default=None,
                    help="output label; defaults to the kernel name to avoid overwriting the frozen baseline")
    ap.add_argument("--kernel", choices=("two_pass", "fused"), default="two_pass")
    ap.add_argument("--block-v", type=int, default=None,
                    help="ablation only: override manifest BLOCK_V")
    ap.add_argument("--num-warps", type=int, default=None,
                    help="ablation only: override manifest NUM_WARPS")
    args = ap.parse_args()
    if args.label is None:
        args.label = args.kernel
        if args.block_v is not None or args.num_warps is not None:
            # Non-default ablation parameters must never overwrite a frozen
            # result such as fused.json / two_pass.json.
            args.label = f"{args.kernel}_bv{args.block_v or 8}_w{args.num_warps or 4}"
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    repeat = args.repeat or m["timing"]["repeat"]
    warmup = args.warmup or m["timing"]["warmup"]
    g = torch.load(ROOT / "triadic-gdn-inference" / m["golden"], weights_only=False)
    inp = g["inputs"]
    state = inp["initial_state"].clone()
    t = 0
    args1 = (inp["q"][:, t], inp["k"][:, t], inp["v"][:, t], inp["q2"][:, t],
             inp["k2"][:, t], inp["g"][:, t], inp["beta"][:, t])

    kernel_fn = triadic_decode_fused if args.kernel == "fused" else triadic_decode_two_pass
    block_v = args.block_v or m["kernel"]["block_v"]
    num_warps = args.num_warps or m["kernel"]["num_warps"]

    def step():
        nonlocal state
        _, state = kernel_fn(*args1, state,
                             block_v=block_v, num_warps=num_warps)

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        step()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)  # us
    times.sort()
    st = m["state_traffic"]["state_bytes_per_token"]
    reads = 1 if args.kernel == "fused" else m["state_traffic"]["reads"]
    writes = 1
    launches = 1 if args.kernel == "fused" else 2
    total_bytes = st * (reads + writes)
    result = {
        "label": args.label,
        "kernel": args.kernel,
        "block_v": block_v,
        "num_warps": num_warps,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(MANIFEST.relative_to(ROOT).as_posix()),
        "git_head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip()),
        "runtime_fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION", "UNSET"),
        "repeat": repeat, "warmup": warmup,
        "us_per_token_p50": statistics.median(times),
        "us_per_token_p90": times[int(0.9 * len(times)) - 1],
        "us_per_token_p95": times[int(0.95 * len(times)) - 1],
        "state_read_bytes_per_token": st * reads,
        "state_write_bytes_per_token": st * writes,
        "launch_count": launches,
        "effective_bandwidth_gb_s": total_bytes / (statistics.median(times) * 1e-6) / 1e9,
        "samples_us": times,
        "samples_sorted_ascending": True,
        "finite": bool(torch.isfinite(state).all()),
    }
    out = args.out or (ROOT / "triadic-gdn-inference" / "results" / "microbench"
                       / f"{args.label}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
