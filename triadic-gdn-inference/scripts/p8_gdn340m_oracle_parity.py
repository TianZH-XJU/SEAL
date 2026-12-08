"""Phase III WP1 oracle parity: adapter canonical prefill vs official FLA reference."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch

if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
    raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0")

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "triadic-gdn-inference" / "src" / "models",
          ROOT / "triadic-gdn-inference" / "src" / "kernels",
          ROOT / "triadic-gdn-inference" / "scripts",
          ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention",
          ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"):
    if str(p) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(p))

from gdn340m_adapter import load_gdn340m, load_fla_reference, mean_positional_rel_l2, max_positional_rel_l2  # noqa: E402
from p8_gdn340m_canonical_prefill import canonical_prefill  # noqa: E402


def sha_tensor(t):
    a = t.detach().float().cpu().contiguous()
    return hashlib.sha256(a.numpy().tobytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference/checkpoints/gdn340m/model.safetensors")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20265001)
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    t0 = time.time()
    torch.manual_seed(args.seed)
    prompt = torch.randint(0, 32000, (1, args.prompt_len), device=args.device)
    gpt, cfg = load_gdn340m(args.ckpt.parent)
    gpt = gpt.to(args.device).eval()
    ours, cache = canonical_prefill(gpt, prompt, torch.device(args.device))

    fla = load_fla_reference(args.ckpt.parent, device="cpu", attn_mode="chunk")
    fla_out = fla.prefill(prompt.cpu())
    ref = fla_out["logits"].float().cpu()
    ours_cpu = ours.float().cpu()

    max_rel = max_positional_rel_l2(ours_cpu, ref)
    mean_rel = mean_positional_rel_l2(ours_cpu, ref)
    top1 = bool(torch.equal(ours_cpu.argmax(-1), ref.argmax(-1)))
    states = fla_out.get("states", [])
    out = {
        "schema": "phase_iii_gdn340m_oracle_parity_v1",
        "run_id": time.strftime("%Y%m%d_%H%M%S"),
        "ckpt": str(args.ckpt),
        "ckpt_sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
        "prompt": {"seed": args.seed, "len": args.prompt_len,
                   "token_sha256": hashlib.sha256(prompt.cpu().numpy().tobytes()).hexdigest()},
        "tolerance": {"max_positional_rel_l2": 1e-2, "top1_agree": True},
        "ours": {"logits_sha256": sha_tensor(ours_cpu), "shape": list(ours_cpu.shape)},
        "fla": {"logits_sha256": sha_tensor(ref), "shape": list(ref.shape),
                "n_states": len(states), "state_shapes": [list(s.shape) for s in states]},
        "max_positional_rel_l2": max_rel,
        "mean_positional_rel_l2": mean_rel,
        "top1_agree": top1,
        "pass": bool(max_rel <= 1e-2 and top1),
        "elapsed_s": time.time() - t0,
        "exit_code": 0,
    }
    if not out["pass"]:
        out["exit_code"] = 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("max_positional_rel_l2", "mean_positional_rel_l2",
                                          "top1_agree", "pass", "elapsed_s")}, indent=2))
    return out["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
