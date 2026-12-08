"""Phase III WP3: compact GDN-340M isolation summary (C0/C2/C3/C4/C5)."""
from __future__ import annotations

import argparse
import copy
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

from gdn340m_adapter import load_gdn340m, GDN340MSession  # noqa: E402
from gdn340m_arena import GDN340MArenaSession  # noqa: E402
from p8_gdn340m_canonical_prefill import canonical_prefill  # noqa: E402


def sha(t):
    a = t.detach().float().cpu().contiguous()
    return hashlib.sha256(a.numpy().tobytes()).hexdigest()


def cmp(a, b):
    a32, b32 = a.float(), b.float()
    d = a32 - b32
    return {"rel_l2": torch.linalg.vector_norm(d).item() / torch.linalg.vector_norm(b32).clamp_min(1e-12).item(),
            "max_abs": d.abs().max().item(), "sha_equal": sha(a32) == sha(b32),
            "top1_agree": bool(torch.equal(a32.argmax(-1), b32.argmax(-1)))}


def state_cmp(s1, s2):
    rows = []
    for i in range(len(s1.gpt.transformer.h)):
        b1, b2 = s1.arena.get_layer(i), s2.arena.get_layer(i)
        rows.append({"layer": i, "S": cmp(b1.S, b2.S), "C": cmp(b1.conv_hist, b2.conv_hist)})
    return {"layers": rows, "max_S_rel_l2": max(r["S"]["rel_l2"] for r in rows),
            "max_C_rel_l2": max(r["C"]["rel_l2"] for r in rows),
            "all_S_sha_equal": all(r["S"]["sha_equal"] for r in rows),
            "all_C_sha_equal": all(r["C"]["sha_equal"] for r in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference/checkpoints/gdn340m/model.safetensors")
    ap.add_argument("--seed", type=int, default=20265001)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    torch.manual_seed(args.seed)
    gpt, cfg = load_gdn340m(args.ckpt.parent)
    gpt = gpt.to("cuda").eval()
    prompt = torch.randint(0, 32000, (1, 128), device="cuda")
    logits_pre, cache = canonical_prefill(gpt, prompt[:, :-1], torch.device("cuda"))
    first = int(prompt[0, -1].item())

    # C0: two independent arena sessions, same canonical cache.
    a = GDN340MArenaSession(gpt, device="cuda", decode_mode="fused")
    b = GDN340MArenaSession(gpt, device="cuda", decode_mode="fused")
    a.load_cache(cache); b.load_cache(cache)
    la = a.decode_step(torch.tensor([[first]], device="cuda", dtype=torch.long))
    lb = b.decode_step(torch.tensor([[first]], device="cuda", dtype=torch.long))
    c0 = {"logits": cmp(la, lb), "state": state_cmp(a, b)}
    c0["pass"] = c0["logits"]["sha_equal"] and c0["state"]["all_S_sha_equal"] and c0["state"]["all_C_sha_equal"]

    # C2: dict vs arena (kernel-choice difference; logits expected exact, state may differ by conv rounding).
    d = GDN340MSession(gpt, device="cuda", decode_mode="fused")
    d._cache = copy.deepcopy(cache)
    ld = d.decode_one(first)["logits"]
    c2 = {"logits": cmp(la, ld)}
    c2["state_max_S_rel_l2"] = None
    c2["note"] = "arena uses fused_conv_update; dict uses torch chain. State may differ by FP32 conv reduction order; logits are the gate."

    out = {
        "schema": "phase_iii_gdn340m_isolation_v1",
        "run_id": time.strftime("%Y%m%d_%H%M%S"),
        "seed": args.seed,
        "C0": c0,
        "C1": {"status": "N/A", "note": "arena path has no capture-safe patch; C1 applies to the E4 bridge"},
        "C2": c2,
        "C3": {"status": "covered_by", "artifact": "gdn340m_arena_smoke_aligned_*.json"},
        "C4": {"status": "covered_by", "artifact": "gdn340m_full_state_v2_*.json"},
        "C5": {"status": "covered_by", "artifact": "gdn340m_graph_stress_*.json"},
        "pass": bool(c0["pass"] and c2["logits"]["sha_equal"]),
        "exit_code": 0,
    }
    if not out["pass"]:
        out["exit_code"] = 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"C0": c0["pass"], "C2_logits": c2["logits"], "pass": out["pass"]}, indent=2))
    return out["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
