"""Phase III WP2/WP3 smoke: GDN-340M arena parity + single-step Graph replay."""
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
from p8_gdn340m_canonical_prefill import canonical_prefill, combined_state_sha, state_hashes  # noqa: E402


def sha_tensor(t: torch.Tensor) -> str:
    a = t.detach().float().cpu().contiguous()
    return hashlib.sha256(a.numpy().tobytes()).hexdigest()


def cmp(a: torch.Tensor, b: torch.Tensor) -> dict:
    a32, b32 = a.float(), b.float()
    d = a32 - b32
    return {
        "rel_l2": torch.linalg.vector_norm(d).item() / torch.linalg.vector_norm(b32).clamp_min(1e-12).item(),
        "max_abs": d.abs().max().item(),
        "sha_equal": sha_tensor(a32) == sha_tensor(b32),
        "top1_agree": bool(torch.equal(a32.argmax(-1), b32.argmax(-1))),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference/checkpoints/gdn340m/model.safetensors")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20265001)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    t0 = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    gpt, cfg = load_gdn340m(args.ckpt.parent)
    gpt = gpt.to(args.device).eval()
    prompt = torch.randint(0, 32000, (1, args.prompt_len), device=args.device)
    logits_pre, cache = canonical_prefill(gpt, prompt, torch.device(args.device))
    token = int(logits_pre[0, -1].argmax().item())
    cache_sha = combined_state_sha(cache)

    # Dict eager reference.
    dict_sess = GDN340MSession(gpt, device=args.device, decode_mode="fused")
    dict_sess._cache = copy.deepcopy(cache)
    dict_logits = dict_sess.decode_one(token)["logits"]
    dict_state_sha = combined_state_sha(dict_sess._cache)

    # Arena eager.
    arena = GDN340MArenaSession(gpt, device=args.device, decode_mode="fused")
    arena.load_cache(cache)
    token_t = torch.tensor([[token]], dtype=torch.long, device=args.device)
    arena_logits = arena.decode_step(token_t)
    arena_state_sha = combined_state_sha([{"S": arena.arena.get_layer(i).S,
                                           "hist": arena.arena.get_layer(i).conv_hist}
                                          for i in range(len(gpt.transformer.h))])
    dict_cmp = cmp(arena_logits, dict_logits)
    dict_state_match = arena_state_sha == dict_state_sha
    pointers_before = arena.arena.pointer_stable()

    # Graph capture from a clean canonical state.
    graph_ok = False
    graph_error = None
    graph_cmp = None
    graph_state_match = None
    pointers_after = None
    try:
        arena.load_cache(cache)
        static_idx = token_t.clone()
        with torch.no_grad():
            for _ in range(3):
                arena.decode_step(static_idx)
        torch.cuda.synchronize()
        arena.load_cache(cache)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = arena.decode_step(static_idx)
        torch.cuda.synchronize()
        arena.load_cache(cache)
        g.replay()
        torch.cuda.synchronize()
        graph_logits = gout.clone()
        graph_state_sha = combined_state_sha([{"S": arena.arena.get_layer(i).S,
                                               "hist": arena.arena.get_layer(i).conv_hist}
                                              for i in range(len(gpt.transformer.h))])
        graph_cmp = cmp(graph_logits, arena_logits)
        graph_state_match = graph_state_sha == arena_state_sha
        graph_ok = True
        pointers_after = arena.arena.pointer_stable()
    except Exception as exc:
        graph_error = f"{type(exc).__name__}: {exc}"[:500]

    out = {
        "schema": "phase_iii_gdn340m_wp2_smoke_v1",
        "run_id": time.strftime("%Y%m%d_%H%M%S"),
        "ckpt": str(args.ckpt),
        "ckpt_sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
        "prompt_len": args.prompt_len,
        "token": token,
        "canonical_state_sha256": cache_sha,
        "dict_eager": {"logits_sha256": sha_tensor(dict_logits), "state_sha256": dict_state_sha},
        "arena_eager": {"logits_sha256": sha_tensor(arena_logits), "state_sha256": arena_state_sha,
                        "logits_cmp_vs_dict": dict_cmp, "state_match_vs_dict": dict_state_match},
        "graph": {"capture_ok": graph_ok, "error": graph_error,
                  "logits_cmp": graph_cmp, "state_match": graph_state_match},
        "pointer_stable_before": pointers_before,
        "pointer_stable_after": pointers_after,
        "peak_memory_mib": torch.cuda.max_memory_allocated() // (1024 ** 2),
        "elapsed_s": time.time() - t0,
        "pass": bool(graph_ok and graph_cmp and graph_cmp["sha_equal"] and graph_state_match
                     and pointers_before and pointers_after),
        "exit_code": 0,
    }
    if not out["pass"]:
        out["exit_code"] = 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("token", "dict_eager", "arena_eager", "graph",
                                          "pointer_stable_before", "pointer_stable_after",
                                          "peak_memory_mib", "pass")}, indent=2))
    return out["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
