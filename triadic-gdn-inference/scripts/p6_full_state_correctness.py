"""P6 v5 full-state correctness: graph_fused_conv vs fused_conv_eager.

For 5 independent seeds, capture full-vocabulary logits and full per-layer
S / conv_hist tensors at decode steps 1, 2, 4, 8, 16, and compare bitwise
hashes plus full-tensor rel-L2 / max-abs. Uses the aligned v5 prompt protocol
(prefill 127, feed the 128th prompt token as the first decode input).
"""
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
          ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention",
          ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn",
          ROOT / "triadic-gdn-inference" / "scripts"):
    if str(p) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(p))

import p6_end_to_end_system as p6  # noqa: E402

CAPTURE_STEPS = (1, 2, 4, 8, 16)


def _sha(t: torch.Tensor) -> str:
    a = t.detach().float().cpu().contiguous()
    return hashlib.sha256(a.numpy().tobytes()).hexdigest()


def _cmp(a: torch.Tensor, b: torch.Tensor) -> dict:
    a32, b32 = a.float(), b.float()
    d = a32 - b32
    denom = torch.linalg.vector_norm(b32).clamp_min(1e-12).item()
    return {
        "rel_l2": torch.linalg.vector_norm(d).item() / denom,
        "max_abs": d.abs().max().item(),
        "sha_equal": _sha(a32) == _sha(b32),
        "top1_agree": bool(torch.equal(a32.argmax(-1), b32.argmax(-1))) if a32.dim() >= 1 else None,
    }


def _state_snapshot() -> list[dict]:
    arena = p6.get_arena()
    out = []
    for lid in range(len(arena._layers)):
        buf = arena.get_layer(lid)
        S = buf.S.detach().float().cpu().clone()
        C = buf.conv_hist.detach().float().cpu().clone()
        out.append({"layer": lid, "S": S, "C": C, "S_sha": _sha(S), "C_sha": _sha(C)})
    return out


def capture_arm(gpt, arena, input_ids, arm: str, n_tokens: int, use_graph: bool):
    mode, fc = p6.ARM_CFG[arm]
    p6.use_arena(gpt, arena)
    p6.set_mode(mode)
    p6.set_fused_conv(fc)
    p6.reset_states()
    prefill_ids = input_ids[:, :-1]  # aligned v5
    with torch.no_grad():
        gpt(prefill_ids)
    idx = input_ids[:, -1:].clone()

    g = gout = static_idx = None
    if use_graph:
        op, of = p6._capture_safe_patch(gpt, 1)
        try:
            static_idx = idx.clone()
            with torch.no_grad():
                for _ in range(5):
                    gpt(static_idx)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gout = gpt(static_idx)
            torch.cuda.synchronize()
        finally:
            p6._unpatch(gpt, op, of)
        p6.reset_states()
        with torch.no_grad():
            gpt(prefill_ids)
    else:
        op, of = p6._capture_safe_patch(gpt, 1)
        try:
            with torch.no_grad():
                for _ in range(2):
                    gpt(idx)
            torch.cuda.synchronize()
        finally:
            p6._unpatch(gpt, op, of)
        p6.reset_states()
        with torch.no_grad():
            gpt(prefill_ids)

    steps = {}
    generated = []
    op = of = None
    if not use_graph:
        op, of = p6._capture_safe_patch(gpt, 1)
    try:
        for step in range(1, n_tokens + 1):
            if use_graph:
                static_idx.copy_(idx)
                with torch.no_grad():
                    g.replay()
                logits = gout[0]
            else:
                with torch.no_grad():
                    out = gpt(idx)
                logits = out[0]
            nxt = logits.argmax(dim=-1)
            idx = nxt.clone()
            generated.append(int(nxt.item()))
            if step in CAPTURE_STEPS:
                steps[step] = {"logits": logits.detach().float().cpu().clone(),
                               "state": _state_snapshot()}
            torch.cuda.synchronize()
    finally:
        if op is not None:
            p6._unpatch(gpt, op, of)
    return generated, steps


def compare(graph_steps, eager_steps):
    out = {}
    for step in CAPTURE_STEPS:
        g = graph_steps[step]
        e = eager_steps[step]
        row = {"logits": _cmp(g["logits"], e["logits"]), "layers": []}
        for gl, el in zip(g["state"], e["state"]):
            row["layers"].append({
                "layer": gl["layer"],
                "S": _cmp(gl["S"], el["S"]),
                "C": _cmp(gl["C"], el["C"]),
            })
        row["all_S_sha_equal"] = all(x["S"]["sha_equal"] for x in row["layers"])
        row["all_C_sha_equal"] = all(x["C"]["sha_equal"] for x in row["layers"])
        row["max_S_rel_l2"] = max(x["S"]["rel_l2"] for x in row["layers"])
        row["max_C_rel_l2"] = max(x["C"]["rel_l2"] for x in row["layers"])
        out[str(step)] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20264402, 20264407)))
    ap.add_argument("--n-tokens", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    t_start = time.time()
    gpt, cfg, arenas = p6.build(args.ckpt, args.device, n_arenas=2)
    arena_map = {"graph_fused_conv": arenas[0], "fused_conv_eager": arenas[1]}
    vocab = cfg.get("vocab_size", 32000)
    results = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        input_ids = torch.randint(0, vocab, (1, 128), device=args.device)
        gen_g, steps_g = capture_arm(gpt, arena_map["graph_fused_conv"], input_ids,
                                     "graph_fused_conv", args.n_tokens, use_graph=True)
        gen_e, steps_e = capture_arm(gpt, arena_map["fused_conv_eager"], input_ids,
                                     "fused_conv_eager", args.n_tokens, use_graph=False)
        cmp = compare(steps_g, steps_e)
        per = {
            "seed": seed,
            "tokens_match": gen_g == gen_e,
            "generated": gen_g,
            "steps": cmp,
            "all_logits_sha_equal": all(v["logits"]["sha_equal"] for v in cmp.values()),
            "all_logits_top1_agree": all(v["logits"]["top1_agree"] for v in cmp.values()),
            "all_state_sha_equal": all(
                v["all_S_sha_equal"] and v["all_C_sha_equal"] for v in cmp.values()
            ),
            "max_logits_rel_l2": max(v["logits"]["rel_l2"] for v in cmp.values()),
            "max_S_rel_l2": max(v["max_S_rel_l2"] for v in cmp.values()),
            "max_C_rel_l2": max(v["max_C_rel_l2"] for v in cmp.values()),
        }
        per["pass"] = bool(
            per["tokens_match"] and per["all_logits_sha_equal"]
            and per["all_state_sha_equal"] and per["max_logits_rel_l2"] == 0.0
            and per["max_S_rel_l2"] == 0.0 and per["max_C_rel_l2"] == 0.0
        )
        results.append(per)
        print(f"[P6-FS] seed={seed} tokens={per['tokens_match']} "
              f"logits_sha={per['all_logits_sha_equal']} state_sha={per['all_state_sha_equal']} "
              f"max_S_rel_l2={per['max_S_rel_l2']:.3e}", flush=True)
        torch.cuda.empty_cache()

    out = {
        "schema": "p6_full_state_correctness_v1",
        "metadata": {
            "ckpt": str(args.ckpt),
            "device": args.device,
            "seeds": args.seeds,
            "n_tokens": args.n_tokens,
            "capture_steps": list(CAPTURE_STEPS),
            "protocol": "aligned v5: prefill 127, feed 128th prompt token as first decode input",
            "comparison": "graph_fused_conv vs fused_conv_eager, full logits + full S/conv_hist",
            "elapsed_s": None,
        },
        "results": results,
        "summary": {
            "n_seeds": len(results),
            "n_pass": sum(1 for r in results if r["pass"]),
            "all_pass": all(r["pass"] for r in results),
            "max_logits_rel_l2": max(r["max_logits_rel_l2"] for r in results),
            "max_S_rel_l2": max(r["max_S_rel_l2"] for r in results),
            "max_C_rel_l2": max(r["max_C_rel_l2"] for r in results),
        },
        "exit_code": 0,
    }
    out["metadata"]["elapsed_s"] = time.time() - t_start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0 if out["summary"]["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
