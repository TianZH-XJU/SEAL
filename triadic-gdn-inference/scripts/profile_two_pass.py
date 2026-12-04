"""Capture Triton compiled-kernel resources for the Two-pass baseline."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import triton

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "triadic-gdn-inference" / "src" / "kernels"))
from triadic_decode_two_pass import _pass1_delta, _pass2_update  # noqa: E402


def main() -> None:
    m = json.loads((ROOT / "triadic-gdn-inference" / "results" / "manifests"
                    / "benchmark_manifest.json").read_text(encoding="utf-8"))
    g = torch.load(ROOT / "triadic-gdn-inference" / m["golden"], weights_only=False)
    inp = g["inputs"]
    B, _T, H, K = inp["q"].shape
    V = inp["v"].shape[-1]
    E = inp["k2"].shape[-1]
    bh = B * H
    q, k, v, q2, k2, g, beta = (inp[name][:, 0] for name in
                                ("q", "k", "v", "q2", "k2", "g", "beta"))
    state = inp["initial_state"].clone()
    delta = torch.empty((B, H, V), device="cuda", dtype=torch.float32)
    out = torch.empty_like(v)
    grid = (bh, triton.cdiv(V, m["kernel"]["block_v"]))
    common = dict(E=E, KD=K, VD=V, SCALE=K ** -0.5,
                  BLOCK_EK=triton.next_power_of_2(E * K),
                  BLOCK_V=m["kernel"]["block_v"],
                  num_warps=m["kernel"]["num_warps"])
    k1 = _pass1_delta[grid](state, k, k2, g, beta, v, delta, **common)
    k2 = _pass2_update[grid](state, k, k2, q, q2, g, delta, out,
                             BLOCK_K=triton.next_power_of_2(K),
                             BLOCK_E=triton.next_power_of_2(E), **common)
    row = {
        "pass1_n_regs": int(k1.n_regs),
        "pass1_n_spills": int(k1.n_spills),
        "pass1_shared_bytes": int(k1.metadata.shared),
        "pass1_num_warps": int(k1.metadata.num_warps),
        "pass2_n_regs": int(k2.n_regs),
        "pass2_n_spills": int(k2.n_spills),
        "pass2_shared_bytes": int(k2.metadata.shared),
        "pass2_num_warps": int(k2.metadata.num_warps),
        "occupancy_note": "SM86 occupancy not directly exposed by triton-windows 3.9; registers/spills/shared recorded instead",
    }
    outp = ROOT / "triadic-gdn-inference" / "results" / "microbench" / "two_pass_profile.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
