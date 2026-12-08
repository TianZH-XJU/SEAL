"""Phase III WP0/WP1: GDN-340M geometry audit + canonical stepwise prefill.

Produces one arm-independent final cache (S, conv_hist) with a fixed reference
implementation, then verifies four arm sessions can start from identical copies.
No decode timing and no 50-seed run in this script.
"""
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
          ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention",
          ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"):
    if str(p) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(p))

from gdn340m_adapter import load_gdn340m, GDN340MSession, _attn_decode  # noqa: E402
from gdn340m_arena import GDN340MArenaSession  # noqa: E402

ARMS = {
    "baseline_two_pass": ("two_pass", False),
    "fused_eager": ("fused", False),
    "fused_conv_eager": ("fused", True),
    "graph_fused_conv": ("fused", True),
}


def sha_tensor(t: torch.Tensor) -> str:
    a = t.detach().float().cpu().contiguous()
    return hashlib.sha256(a.numpy().tobytes()).hexdigest()


def state_hashes(cache: list[dict]) -> list[dict]:
    out = []
    for i, st in enumerate(cache):
        out.append({
            "layer": i,
            "S_shape": list(st["S"].shape),
            "hist_shape": list(st["hist"].shape),
            "S_sha256": sha_tensor(st["S"]),
            "hist_sha256": sha_tensor(st["hist"]),
            "S_finite": bool(torch.isfinite(st["S"]).all().item()),
            "hist_finite": bool(torch.isfinite(st["hist"]).all().item()),
        })
    return out


def combined_state_sha(cache: list[dict]) -> str:
    h = hashlib.sha256()
    for st in cache:
        h.update(st["S"].detach().float().cpu().contiguous().numpy().tobytes())
        h.update(st["hist"].detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def geometry(gpt) -> dict:
    attn = gpt.transformer.h[0].attn
    H = int(attn.n_head)
    E = int(attn.E)
    D = int(attn.qkv_sizes[0] // H)
    C = int(attn.qkv_proj.out_features)
    W = int(attn.qkv_conv1d.weight.shape[-1])
    return {
        "n_layers": len(gpt.transformer.h),
        "H": H, "E": E, "D": D, "C": C, "conv_size": W,
        "qkv_sizes": [int(x) for x in attn.qkv_sizes],
        "qkv_proj_out": C,
    }


@torch.no_grad()
def canonical_prefill(gpt, input_ids: torch.Tensor, device: torch.device):
    """One shared reference prefill; independent of arm decode_mode."""
    x_seq = gpt.transformer.wte(input_ids)
    cache = []
    for block in gpt.transformer.h:
        H, E = block.attn.n_head, block.attn.E
        D = block.attn.qkv_sizes[0] // H
        W = block.attn.qkv_conv1d.weight.shape[-1]
        C = block.attn.qkv_proj.weight.shape[0]
        cache.append({
            "S": torch.zeros(1, H, E, D, D, dtype=torch.float32, device=device),
            "hist": torch.zeros(1, W - 1, C, dtype=x_seq.dtype, device=device),
        })
    logits_cols = []
    for t in range(x_seq.shape[1]):
        x = x_seq[:, t:t + 1]
        for i, block in enumerate(gpt.transformer.h):
            x_ln1 = block.ln_1(x)
            attn_out, cache[i] = _attn_decode(
                block.attn, x_ln1, cache[i], "reference", device,
                kernel_dtype=torch.float32,
            )
            x = x + attn_out
            x = x + block.mlp(block.ln_2(x))
        logits_cols.append(gpt.lm_head(gpt.transformer.ln_f(x)))
    return torch.cat(logits_cols, dim=1).float(), cache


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
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")

    t0 = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()

    gpt, cfg = load_gdn340m(args.ckpt.parent)
    hf_cfg = json.loads((args.ckpt.parent / "config.json").read_text(encoding="utf-8"))
    gpt = gpt.to(args.device).eval()
    geom = geometry(gpt)
    expected = {"n_layers": 24, "H": 4, "E": 1, "D": 256, "C": 3072, "conv_size": 4,
                "qkv_sizes": [1024, 1024, 1024]}
    for k, v in expected.items():
        if geom[k] != v:
            raise SystemExit(f"geometry mismatch {k}: {geom[k]} != {v}")
    if not bool(hf_cfg.get("use_short_conv", False)):
        raise SystemExit("use_short_conv must be true for GDN-340M WP1")
    if not bool(hf_cfg.get("tie_word_embeddings", True)):
        raise SystemExit("Kestrel is expected to be tied")

    prompt = torch.randint(0, 32000, (1, args.prompt_len), device=args.device)
    token_sha = hashlib.sha256(prompt.cpu().numpy().tobytes()).hexdigest()

    t_pre0 = time.perf_counter()
    logits1, cache1 = canonical_prefill(gpt, prompt, torch.device(args.device))
    t_pre1 = time.perf_counter()
    hashes1 = state_hashes(cache1)
    state_sha1 = combined_state_sha(cache1)

    # Determinism: second independent run.
    logits2, cache2 = canonical_prefill(gpt, prompt, torch.device(args.device))
    hashes2 = state_hashes(cache2)
    state_sha2 = combined_state_sha(cache2)
    deterministic = (
        sha_tensor(logits1) == sha_tensor(logits2)
        and state_sha1 == state_sha2
        and hashes1 == hashes2
    )

    arm_states = {}
    for arm, (mode, fused_conv) in ARMS.items():
        sess = GDN340MArenaSession(gpt, device=args.device, decode_mode=mode,
                                   use_fused_conv=fused_conv)
        sess.load_cache(cache1)
        arm_cache = [{"S": sess.arena.get_layer(i).S,
                      "hist": sess.arena.get_layer(i).conv_hist}
                     for i in range(len(gpt.transformer.h))]
        arm_states[arm] = {
            "mode": mode,
            "use_fused_conv": fused_conv,
            "combined_state_sha256": combined_state_sha(arm_cache),
            "layer_hashes": state_hashes(arm_cache),
        }
    arm_match = all(v["combined_state_sha256"] == state_sha1 for v in arm_states.values())

    peak_mib = torch.cuda.max_memory_allocated() // (1024 ** 2)
    out = {
        "schema": "phase_iii_gdn340m_wp01_v1",
        "run_id": time.strftime("%Y%m%d_%H%M%S"),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "branch": "phase-iii-gdn340m",
        "ckpt": str(args.ckpt),
        "ckpt_sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
        "config": {
            "source": str(args.ckpt.parent / "config.json"),
            "hidden_size": hf_cfg.get("hidden_size"), "num_heads": hf_cfg.get("num_heads"),
            "head_dim": hf_cfg.get("head_dim"), "num_hidden_layers": hf_cfg.get("num_hidden_layers"),
            "E": hf_cfg.get("second_key_dim", 1), "conv_size": hf_cfg.get("conv_size"),
            "qkv_width": 3 * hf_cfg.get("num_heads") * hf_cfg.get("head_dim"),
            "use_short_conv": hf_cfg.get("use_short_conv"),
            "tie_word_embeddings": hf_cfg.get("tie_word_embeddings"),
        },
        "geometry": geom,
        "prompt": {"seed": args.seed, "len": args.prompt_len, "token_sha256": token_sha,
                   "token_ids": prompt[0].tolist()},
        "canonical_prefill": {
            "implementation": "stepwise_reference_fp32",
            "kernel": "naive_recurrent_triadic_gdn",
            "decode_mode_independent": True,
            "elapsed_s": t_pre1 - t_pre0,
            "logits_shape": list(logits1.shape),
            "logits_sha256": sha_tensor(logits1),
            "logits_finite": bool(torch.isfinite(logits1).all().item()),
            "state_sha256": state_sha1,
            "layer_hashes": hashes1,
        },
        "determinism": {
            "pass": deterministic,
            "logits_sha256_run2": sha_tensor(logits2),
            "state_sha256_run2": state_sha2,
        },
        "arm_initial_states": arm_states,
        "arm_initial_state_match": arm_match,
        "all_finite": bool(all(x["S_finite"] and x["hist_finite"] for x in hashes1)
                           and torch.isfinite(logits1).all().item()),
        "peak_memory_mib": peak_mib,
        "elapsed_s": time.time() - t0,
        "exit_code": 0,
    }
    out["pass"] = bool(deterministic and arm_match and out["all_finite"])
    if not out["pass"]:
        out["exit_code"] = 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("run_id", "geometry", "determinism",
                                          "arm_initial_state_match", "all_finite",
                                          "peak_memory_mib", "pass")}, indent=2))
    return out["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
