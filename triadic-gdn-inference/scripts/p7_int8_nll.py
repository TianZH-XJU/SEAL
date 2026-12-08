"""Direction C corrected quality check: teacher-forced decode NLL with the
E4 checkpoint's own tokenizer and correct target alignment.

Protocol (pre-registered here before the run):
  - prompt = 128 tokens, target = 1024 tokens from WikiText-2 test
  - score target[0] from the prefill logits, then feed target[i] and score
    target[i+1] for i = 0..N-2 (all N target tokens scored)
  - per-token NLL for BF16 and INT8; delta = INT8 - BF16 per token
  - paired bootstrap 95% CI over tokens
  - quality margin: mean delta <= +0.05 nats AND CI upper < +0.05
  - logit-drift gate (PHASE_II_PLAN): first-call rel-L2 <= 1e-3
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

if __import__("os").environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
    raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0")

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "triadic-gdn-inference" / "src" / "models",
          ROOT / "triadic-gdn-inference" / "src" / "kernels",
          ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention",
          ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"):
    if str(p) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(p))

import p7_int8_model as p7  # noqa: E402


def load_tokens(prompt_len: int, target_len: int):
    from tokenizers import Tokenizer
    import pandas as pd
    tok = Tokenizer.from_file(str(ROOT / "triadic-gdn-inference" / "checkpoints" / "tokenizer" / "tokenizer.json"))
    df = pd.read_parquet(ROOT / "triadic-gdn-inference" / "data" / "wikitext2" / "test-00000-of-00001.parquet")
    text = "\n\n".join(df["text"].tolist())
    ids = tok.encode(text[:60000]).ids
    need = prompt_len + target_len
    if len(ids) < need:
        raise SystemExit(f"not enough tokens: {len(ids)} < {need}")
    return ids[:prompt_len], ids[prompt_len:need]


def run_arm(gpt, prompt_ids, targets, device):
    prompt = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    p7.set_mode("fused")
    p7.set_fused_conv(True)
    p7.reset_states()
    # prefill WITHOUT the capture-safe patch (T=128); original forward returns
    # the last-position logits, which score target[0].
    with torch.no_grad():
        out_pre = gpt(prompt)
    logits0 = out_pre[0].float()
    first_logits = logits0.detach().clone()
    nlls = [float(torch.nn.functional.cross_entropy(
        logits0.reshape(1, -1), torch.tensor([targets[0]], device=device)))]
    op, of = p7.patch(gpt, 1)
    try:
        for i in range(len(targets) - 1):
            idx = torch.tensor([[int(targets[i])]], device=device, dtype=torch.long)
            with torch.no_grad():
                out = gpt(idx)
            logits = out[0].float()
            nlls.append(float(torch.nn.functional.cross_entropy(
                logits.reshape(1, -1), torch.tensor([targets[i + 1]], device=device))))
    finally:
        p7.unpatch(gpt, op, of)
    return nlls, first_logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--target-len", type=int, default=1024)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    import hashlib
    from tokenizers import Tokenizer
    tok_path = ROOT / "triadic-gdn-inference" / "checkpoints" / "tokenizer" / "tokenizer.json"
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    prompt, targets = load_tokens(args.prompt_len, args.target_len)
    bf_gpt, _, _ = p7.build(args.ckpt, args.device, quantize=False)
    bf_nll, bf_logits = run_arm(bf_gpt, prompt, targets, args.device)
    del bf_gpt; torch.cuda.empty_cache()
    q_gpt, _, nq = p7.build(args.ckpt, args.device, quantize=True)
    q_nll, q_logits = run_arm(q_gpt, prompt, targets, args.device)

    deltas = [q - b for q, b in zip(q_nll, bf_nll)]
    mean_delta = sum(deltas) / len(deltas)
    rng = random.Random(20261208)
    boots = []
    for _ in range(10000):
        s = [rng.choice(deltas) for _ in deltas]
        boots.append(sum(s) / len(s))
    boots.sort()
    ci = (boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))])
    d = q_logits - bf_logits
    bf_norm = float(torch.linalg.vector_norm(bf_logits).item())
    q_norm = float(torch.linalg.vector_norm(q_logits).item())
    logits_finite = bool(torch.isfinite(bf_logits).all().item() and torch.isfinite(q_logits).all().item())
    logits_valid = bool(bf_norm > 0 and q_norm > 0 and logits_finite)
    drift = (torch.linalg.vector_norm(d).item() / bf_norm) if logits_valid else float("inf")
    res = {
        "schema": "p7_int8_nll_v5",
        "schema_revision": 5,
        "ckpt": str(args.ckpt), "device": args.device, "quantized_linears": nq,
        "prompt_len": args.prompt_len, "target_len": args.target_len,
        "tokens_scored": len(deltas),
        "bf16_mean_nll": sum(bf_nll) / len(bf_nll),
        "int8_mean_nll": sum(q_nll) / len(q_nll),
        "mean_delta_nats": mean_delta,
        "delta_ci95": list(ci),
        "quality_margin_nats": 0.05,
        "nll_margin_pass": bool(mean_delta <= 0.05 and ci[1] < 0.05),
        "quality_pass": bool(mean_delta <= 0.05 and ci[1] < 0.05),
        "quality_pass_meaning": "NLL margin only; the Direction C logit-drift guardrail still applies",
        "direction_c_stop": bool((not logits_valid) or drift > 1e-3),
        "logit_drift_gate_1e-3": bool(logits_valid and drift <= 1e-3),
        "exit_code": 0 if logits_valid else 1,
        "first_call_logit_rel_l2": drift,
        "bf16_logits_norm": bf_norm, "int8_logits_norm": q_norm,
        "logits_valid": logits_valid,
        "invalid_reason": None if logits_valid else "zero or non-finite logits; drift gate fails closed",
        "tokenizer_path": str(tok_path), "tokenizer_sha256": tok_sha,
        "text_source": "wikitext2/test-00000-of-00001.parquet (first contiguous chunk)",
        "bootstrap_seed": 20261208, "bootstrap_method": "percentile, 10k resamples over token deltas",
        "margin_provenance": "prospectively specified in this script before the run (no separate dated freeze)",
        "per_token_deltas": deltas,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
