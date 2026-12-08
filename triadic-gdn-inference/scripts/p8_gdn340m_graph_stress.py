"""Phase III WP2/WP3: GDN-340M Graph 200-step stress + pointer sweep."""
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

from gdn340m_adapter import load_gdn340m  # noqa: E402
from gdn340m_arena import GDN340MArenaSession  # noqa: E402
from p8_gdn340m_canonical_prefill import canonical_prefill  # noqa: E402

STEPS = (1, 2, 8, 32, 200)


def ptrs(sess):
    out = {}
    for i in (0, len(sess.gpt.transformer.h) - 1):
        b = sess.arena.get_layer(i)
        out[str(i)] = {"S": b.S.data_ptr(), "hist": b.conv_hist.data_ptr()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference/checkpoints/gdn340m/model.safetensors")
    ap.add_argument("--seed", type=int, default=20265001)
    ap.add_argument("--n-steps", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    gpt, cfg = load_gdn340m(args.ckpt.parent)
    gpt = gpt.to("cuda").eval()
    prompt = torch.randint(0, 32000, (1, 128), device="cuda")
    logits_pre, cache = canonical_prefill(gpt, prompt[:, :-1], torch.device("cuda"))
    first = int(prompt[0, -1].item())
    sess = GDN340MArenaSession(gpt, device="cuda", decode_mode="fused")
    sess.load_cache(cache)
    static = torch.tensor([[first]], dtype=torch.long, device="cuda")
    with torch.no_grad():
        for _ in range(3):
            sess.decode_step(static)
    torch.cuda.synchronize()
    sess.load_cache(cache)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gout = sess.decode_step(static)
    torch.cuda.synchronize()
    sess.load_cache(cache)
    before = ptrs(sess)
    cur = first
    snaps = {}
    tokens = []
    finite = True
    with torch.no_grad():
        for step in range(1, args.n_steps + 1):
            static.fill_(cur)
            g.replay()
            torch.cuda.synchronize()
            logits = gout.clone()
            finite = finite and bool(torch.isfinite(logits).all().item())
            cur = int(logits.argmax(-1).item())
            tokens.append(cur)
            if step in STEPS:
                st = sess.state_hashes()
                snaps[str(step)] = {
                    "all_finite": all(x["S_finite"] and x["hist_finite"] for x in st),
                    "state_sha256": hashlib.sha256(
                        "".join(x["S_sha256"] + x["hist_sha256"] for x in st).encode()
                    ).hexdigest(),
                    "pointers": ptrs(sess),
                    "pointer_stable": sess.arena.pointer_stable(),
                }
    after = ptrs(sess)
    out = {
        "schema": "phase_iii_gdn340m_graph_stress_v1",
        "run_id": time.strftime("%Y%m%d_%H%M%S"),
        "ckpt": str(args.ckpt),
        "ckpt_sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
        "seed": args.seed,
        "n_steps": args.n_steps,
        "steps": snaps,
        "logits_finite": finite,
        "pointer_stable_after": sess.arena.pointer_stable(),
        "pointers_before": before,
        "pointers_after": after,
        "pointers_unchanged": before == after,
        "generated": tokens,
        "peak_memory_mib": torch.cuda.max_memory_allocated() // (1024 ** 2),
        "pass": bool(finite and sess.arena.pointer_stable() and before == after
                     and all(v["pointer_stable"] and v["all_finite"] for v in snaps.values())),
        "exit_code": 0,
    }
    if not out["pass"]:
        out["exit_code"] = 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_steps", "logits_finite", "pointer_stable_after",
                                          "pointers_unchanged", "peak_memory_mib", "pass")}, indent=2))
    return out["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
