"""Capture Triton compiled-kernel resources for the fused decode kernel."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import triton

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "triadic-gdn-inference" / "src" / "kernels"))
from triadic_decode_fused import _fused_recurrent_decode  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block-v", type=int, default=None)
    ap.add_argument("--num-warps", type=int, default=None)
    ap.add_argument("--label", default=None)
    args = ap.parse_args()
    m = json.loads((ROOT / "triadic-gdn-inference" / "results" / "manifests"
                    / "benchmark_manifest.json").read_text(encoding="utf-8"))
    g = torch.load(ROOT / "triadic-gdn-inference" / m["golden"], weights_only=False)
    inp = g["inputs"]
    B, _T, H, K = inp["q"].shape
    V = inp["v"].shape[-1]
    E = inp["k2"].shape[-1]
    q, k, v, q2, k2, gg, beta = (inp[x][:, 0] for x in
                                 ("q", "k", "v", "q2", "k2", "g", "beta"))
    state = inp["initial_state"].clone()
    out = torch.empty_like(v)
    block_v = args.block_v or m["kernel"]["block_v"]
    num_warps = args.num_warps or m["kernel"]["num_warps"]
    grid = (B * H, triton.cdiv(V, block_v))
    kern = _fused_recurrent_decode[grid](
        state, q, k, v, q2, k2, gg, beta, out,
        E=E, KD=K, VD=V, SCALE=K ** -0.5,
        BLOCK_EK=triton.next_power_of_2(E * K),
        BLOCK_V=block_v,
        BLOCK_K=triton.next_power_of_2(K),
        BLOCK_E=triton.next_power_of_2(E),
        num_warps=num_warps)
    row = {
        "label": args.label or "fused",
        "block_v": block_v,
        "num_warps": num_warps,
        "fused_n_regs": int(kern.n_regs),
        "fused_n_spills": int(kern.n_spills),
        "fused_shared_bytes": int(kern.metadata.shared),
        "fused_num_warps": int(kern.metadata.num_warps),
        "occupancy_note": "SM86 occupancy not directly exposed by triton-windows 3.9",
    }
    outp = ROOT / "triadic-gdn-inference" / "results" / "microbench" / (
        f"{args.label or 'fused'}_profile.json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
