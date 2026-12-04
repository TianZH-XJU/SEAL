# -*- coding: utf-8 -*-
"""G1B Quality Evaluation Runner (unfrozen after NLL PASS).

- LAMBADA n=300 (seed 20261202, distinct from G1-Q's 20261201)
- Three modes on CUDA: fused / two_pass / reference; on CPU: reference only
- Output: JSON with per-mode accuracy, CI, and floor annotation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "models"))

import gdn1300m_adapter as g1b  # noqa: E402
import torch
from transformers import AutoTokenizer

DEFAULT_CKPT = ROOT / "checkpoints" / "gdn1300m"
DEFAULT_OUT = ROOT / "results" / "end_to_end" / "g1b_quality_eval_{device}_{n}.json"
LAMBADA_DATA = ROOT / "data" / "quality" / "lambada_openai.jsonl"


def _assert_triton_env() -> None:
    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise SystemExit(
            "FATAL: TRITON_DEFAULT_FP_FUSION must be explicitly 0 at launch. "
            "Set it in your shell before running this script."
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_lambada(path: Path, n: int = 300, seed: int = 20261202):
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get("text", "")
            if not text:
                continue
            items.append(text)
    if not items:
        raise ValueError(f"no LAMBADA items loaded from {path}")
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(items), generator=gen)[:n].tolist()
    return [items[i] for i in idx]


def _tokenize_lambada(tokenizer, passages, ctx: int = 1024):
    ids = []
    for text in passages:
        enc = tokenizer.encode(text, truncation=True, max_length=ctx + 1, add_special_tokens=False)
        if len(enc) < 2:
            continue
        ids.append(torch.tensor(enc, dtype=torch.long))
    if not ids:
        raise ValueError("all passages are shorter than 2 tokens after tokenization")
    return ids


def _lambada_accuracy(session, passages):
    correct, total = 0, 0
    for ids in passages:
        prompt = ids[:-1].to(session.device)
        target = ids[-1].item()
        out = session.prefill(prompt.unsqueeze(0))
        logits = out["logits"][0, -1]
        pred = int(logits.argmax().item())
        correct += int(pred == target)
        total += 1
    return correct / total if total else 0.0, total


def run_quality(ckpt=DEFAULT_CKPT, out=DEFAULT_OUT, device="cpu", n=300,
                decode_kernel_dtype="float32"):
    _assert_triton_env()
    ckpt = Path(ckpt)
    out = Path(str(out).format(device=device, n=n))
    if out.exists():
        raise FileExistsError(f"refuse-overwrite: {out}")

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt), use_fast=True)
    passages = _load_lambada(LAMBADA_DATA, n=n)

    # On CPU, only reference mode is meaningful (fused/two_pass are both downgraded to reference).
    modes = ("fused", "two_pass", "reference") if device == "cuda" else ("reference",)

    results = {}
    for mode in modes:
        gpt, _ = g1b.load_gdn1300m(ckpt)
        try:
            if device != "cpu":
                gpt = gpt.to(dtype=torch.bfloat16)
            session = g1b.GDN1300MSession(
                gpt, device=device, decode_mode=mode,
                decode_kernel_dtype=getattr(torch, decode_kernel_dtype)
            )
            # Stream passages one by one to keep memory bounded.
            correct, total = 0, 0
            for text in passages:
                enc = tokenizer.encode(text, truncation=True, max_length=1025, add_special_tokens=False)
                if len(enc) < 2:
                    continue
                ids = torch.tensor(enc, dtype=torch.long)
                prompt = ids[:-1].to(session.device)
                target = ids[-1].item()
                out_logits = session.prefill(prompt.unsqueeze(0))
                logits = out_logits["logits"][0, -1]
                pred = int(logits.argmax().item())
                correct += int(pred == target)
                total += 1
                del ids, prompt, out_logits, logits
            acc = correct / total if total else 0.0
            results[mode] = {
                "accuracy": acc,
                "n": total,
                "mode": mode,
                "device": device,
                "model_dtype": str(next(gpt.parameters()).dtype),
                "decode_kernel_dtype": f"torch.{decode_kernel_dtype}",
            }
        finally:
            del session
            del gpt
            if device == "cuda":
                torch.cuda.empty_cache()

    payload = {
        "dataset": "lambada_openai",
        "dataset_sha256": _sha256_file(LAMBADA_DATA),
        "n_samples": n,
        "seed": 20261202,
        "device": device,
        "modes_requested": modes,
        "results": results,
        "verdict": "FLOOR" if all(v["accuracy"] < 0.02 for v in results.values()) else "NON_FLOOR",
    }
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(json.dumps(payload, indent=2, default=str))
    return payload


def main():
    import traceback
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--decode-kernel-dtype", default="float32",
                    choices=("float32", "bfloat16", "float16"))
    args = ap.parse_args()
    try:
        run_quality(
            ckpt=args.ckpt,
            out=args.out,
            device=args.device,
            n=args.n,
            decode_kernel_dtype=args.decode_kernel_dtype,
        )
    except Exception as e:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
