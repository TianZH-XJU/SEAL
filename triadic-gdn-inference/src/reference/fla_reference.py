"""Official FLA Triadic GDN reference oracle and deterministic golden inputs.

This wrappers the upstream `naive_recurrent_triadic_gdn` without changing its
math. It is the ONLY correctness oracle used by this project.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
FLA = ROOT / "triadic-gdn-inference" / "third_party" / "flash-linear-attention"
sys.path.insert(0, str(FLA))


def make_inputs(B: int, T: int, H: int, K: int, V: int, E: int,
                seed: int = 20261126, device: str = "cuda",
                nonzero_state: bool = False, default_scale: bool = False) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    def half(shape):
        return torch.randn(shape, generator=g, dtype=torch.float16, device="cpu").to(device)
    def fp32(shape):
        return torch.randn(shape, generator=g, dtype=torch.float32, device="cpu").to(device)
    # Stable inputs keep the delta-rule reference finite at long T. The
    # default_scale variant is a short-T sanity check against amplitude bugs
    # being hidden by the stabilisation; it is NOT used for long-context runs.
    ka = 0.1 if not default_scale else 1.0
    ga = 0.05 if not default_scale else 0.01
    ba = 0.1 if not default_scale else 1.0
    inputs = {
        "q": half((B, T, H, K)) * ka,
        "k": half((B, T, H, K)) * ka,
        "v": half((B, T, H, V)),
        "k2": fp32((B, T, H, E)) * ka,
        "q2": fp32((B, T, H, E)) * ka,
        "g": (-torch.abs(fp32((B, T, H, E))) * ga if not default_scale
              else fp32((B, T, H, E)) * ga),
        "beta": torch.sigmoid(fp32((B, T, H))) * ba,
    }
    state = fp32((B, H, E, K, V)) * (0.01 if nonzero_state else 0.0)
    inputs["initial_state"] = state
    return inputs


def run_reference(inputs: dict) -> tuple[torch.Tensor, torch.Tensor]:
    from fla.ops.triadic_gdn.naive import naive_recurrent_triadic_gdn
    o, s = naive_recurrent_triadic_gdn(
        inputs["q"], inputs["k"], inputs["v"], inputs["k2"], inputs["q2"],
        inputs["g"], inputs["beta"], scale=None,
        initial_state=inputs["initial_state"], output_final_state=True)
    if s is None:
        raise RuntimeError("reference must return final state")
    return o, s


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().float().cpu().numpy().tobytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, nargs="+", default=[1, 2, 16, 128])
    ap.add_argument("--E", type=int, nargs="+", default=[4])
    ap.add_argument("--nonzero-state", action="store_true")
    ap.add_argument("--both-states", action="store_true")
    ap.add_argument("--default-scale", action="store_true",
                    help="short-T sanity with original amplitudes (not for long T)")
    args = ap.parse_args()
    outdir = ROOT / "triadic-gdn-inference" / "results" / "correctness"
    outdir.mkdir(parents=True, exist_ok=True)
    manifest_path = outdir / "golden_manifest.json"
    if manifest_path.exists():
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        by_stem = {r["stem"]: r for r in meta}
    else:
        by_stem = {}
    meta = []
    states = [False, True] if args.both_states else [args.nonzero_state]
    for E in args.E:
        for T in args.T:
            for nz in states:
                inputs = make_inputs(1, T, 8, 128, 128, E, nonzero_state=nz,
                                     default_scale=args.default_scale)
                o, s = run_reference(inputs)
                stem = (f"golden_T{T}_E{E}{'_nz' if nz else ''}"
                        f"{'_def' if args.default_scale else ''}")
                torch.save({"inputs": inputs, "o": o, "S": s}, outdir / f"{stem}.pt")
                row = {
                    "stem": stem, "T": T, "E": E, "nonzero_state": nz,
                    "default_scale": args.default_scale,
                    "o_shape": list(o.shape), "S_shape": list(s.shape),
                    "o_sha256": _sha(o), "S_sha256": _sha(s),
                    "finite": bool(torch.isfinite(o).all() and torch.isfinite(s).all()),
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION", "UNSET"),
                }
                meta.append(row)
                print(f"[GOLDEN] {stem} o={tuple(o.shape)} S={tuple(s.shape)} finite={row['finite']}")
    by_stem.update({r["stem"]: r for r in meta})
    manifest_path.write_text(
        json.dumps(sorted(by_stem.values(), key=lambda r: r["stem"]),
                   indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[GOLDEN] manifest rows={len(by_stem)}")


if __name__ == "__main__":
    main()
