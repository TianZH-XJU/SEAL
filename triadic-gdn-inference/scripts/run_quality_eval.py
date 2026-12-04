"""Three-mode quality preservation check on real E4 checkpoint (Windows only).

Tasks: WikiText PPL (teacher forcing), LAMBADA exact match, RULER/NIAH retrieval.
Modes: fused / two_pass / reference. This does NOT claim NLP contribution or
reverse the system-level NO-GO; it only checks quality preservation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention"
CUTE = ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"
MODELS = ROOT / "triadic-gdn-inference" / "src" / "models"
FLA = ROOT / "triadic-gdn-inference" / "third_party" / "flash-linear-attention"
for p in (AUTHOR, CUTE, MODELS, FLA):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

BASE = ROOT / "triadic-gdn-inference"
CKPT = BASE / "checkpoints" / "original" / "model.safetensors"
CFG = CKPT.parent / "config.json"
TOK = BASE / "checkpoints" / "tokenizer"
DATA = BASE / "data"
MODES = ("fused", "two_pass", "reference")


def verify_manifest():
    m = json.loads((BASE / "results" / "manifests" / "dataset_manifest.json").read_text(encoding="utf-8"))
    if not m.get("within_5GB"):
        raise RuntimeError("dataset manifest exceeds budget")
    n = 0
    for rec in m["tokenizer"]["files"].values():
        p = BASE / rec["path"]
        if hashlib.sha256(p.read_bytes()).hexdigest() != rec["sha256"]:
            raise RuntimeError(f"tokenizer hash mismatch: {rec['path']}")
        n += 1
    return n


def load_setup():
    import model as author_model
    from triadic_gdn_decode import install
    from transformers import LlamaTokenizerFast
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    tok = LlamaTokenizerFast(tokenizer_file=str(TOK / "tokenizer.json"))
    tok.add_bos_token = False
    gpt = author_model.GPT(author_model.GPTConfig(**cfg))
    gpt.load_state_dict(load_file(str(CKPT), device="cpu"), strict=True)
    gpt = gpt.to(torch.bfloat16).to("cuda").eval()
    install(author_model, gpt)
    return gpt, tok, cfg


def run_mode(gpt, tok, mode, samples, kind, max_ctx=8192):
    import triadic_gdn_decode as d
    d.reset_states()
    d.set_mode(mode)
    metrics = []
    with torch.inference_mode():
        for s in samples:
            ids = s["input_ids"][:max_ctx]
            if len(ids) < 2:
                continue
            prompt = torch.tensor([ids[:-1]], device="cuda")
            target = torch.tensor([ids[-1:]], device="cuda")
            gpt._hidden(prompt, None, None, None)
            logits = gpt.decode_step(target)
            lp = torch.log_softmax(logits.float(), dim=-1)
            nll = -lp[0, 0, ids[-1]].item()
            if kind == "ppl":
                metrics.append({"sample_id": s["sample_id"], "nll": nll})
            elif kind == "niah":
                pred = int(logits.argmax(-1)[0, 0])
                metrics.append({"sample_id": s["sample_id"], "exact": pred == ids[-1],
                                "nll": nll})
    return metrics


def run_full_ppl(gpt, mode, samples):
    """Teacher-forced last-token NLL for every position; returns per-sample PPL."""
    import triadic_gdn_decode as d
    d.reset_states()
    d.set_mode(mode)
    out = []
    with torch.inference_mode():
        for s in samples:
            ids = s["input_ids"]
            # Causal conv needs CONV_SIZE-1=3 history tokens; warm up with 4.
            # Step t consumes ids[t-1] and predicts ids[t], t >= 4.
            gpt._hidden(torch.tensor([ids[:4]], device="cuda"), None, None, None)
            nll = 0.0
            for i in range(4, len(ids)):
                logits = gpt.decode_step(torch.tensor([[ids[i - 1]]], device="cuda"))
                nll += -torch.log_softmax(logits.float(), dim=-1)[0, 0, ids[i]].item()
            n = len(ids) - 4
            out.append({"sample_id": s["sample_id"], "nll_per_token": nll / n,
                        "ppl": math.exp(nll / n), "scored_tokens": n})
    return out


def oracle_ppl(gpt, samples):
    """Original-model forward path (T>1 uses the FLA chunk prefill)."""
    out = []
    with torch.inference_mode():
        for s in samples:
            ids = torch.tensor([s["input_ids"]], device="cuda")
            h = gpt._hidden(ids, None, None, None)
            logits = gpt.lm_head(h).float()
            # Match the decode path: score positions 4..T-1 only.
            lp = torch.log_softmax(logits, dim=-1)[0, 3:-1]
            tgt = ids[0, 4:]
            nll = -lp.gather(-1, tgt[:, None]).mean().item()
            out.append({"sample_id": s["sample_id"], "nll_per_token": nll,
                        "ppl": math.exp(nll), "scored_tokens": int(tgt.numel())})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--wikitext-samples", type=int, default=2)
    ap.add_argument("--lambada-samples", type=int, default=20)
    ap.add_argument("--ruler-samples-per-length", type=int, default=2)
    ap.add_argument("--max-ctx", type=int, default=65536,
                    help="must cover the 64K RULER group; model block_size=65536")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise RuntimeError("TRITON_DEFAULT_FP_FUSION must be explicitly 0")
    random.seed(20261126)
    torch.manual_seed(20261126)
    if args.smoke:
        args.wikitext_samples = args.lambada_samples = args.ruler_samples_per_length = 1
        args.max_ctx = 1024

    n_verified = verify_manifest()
    gpt, tok, cfg = load_setup()
    import pandas as pd
    wikitext = pd.read_parquet(DATA / "wikitext2" / "validation-00000-of-00001.parquet")["text"]
    wt_samples = []
    for i in range(len(wikitext)):
        ids = tok.encode(wikitext.iloc[i], add_special_tokens=False)[:32]
        if len(ids) >= 16:  # skip blank/short lines common in wikitext raw
            wt_samples.append({"sample_id": f"wt2_{i}", "input_ids": ids})
            if len(wt_samples) >= args.wikitext_samples:
                break
    lam = pd.read_parquet(DATA / "lambada" / "en_test.parquet")["text"]
    lm_samples = []
    for i in range(args.lambada_samples):
        ids = tok.encode(lam.iloc[i], add_special_tokens=False)[-args.max_ctx:]
        if len(ids) >= 2:
            lm_samples.append({"sample_id": f"lambada_{i}", "input_ids": ids})
    ruler_samples = []
    for length in (4096, 16384, 32768, 65536):
        rows = [json.loads(x) for x in
                (DATA / "ruler_generated" / f"niah_{length}.jsonl").read_text().splitlines()]
        for r in rows[:args.ruler_samples_per_length]:
            ids = r["input_ids"][:-64] + tok.encode("\nAnswer:", add_special_tokens=False) \
                + tok.encode(r["answer"], add_special_tokens=False)[:1]
            ruler_samples.append({"sample_id": r["sample_id"], "input_ids": ids,
                                  "length": length})

    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_sha256": __import__("hashlib").sha256(CKPT.read_bytes()).hexdigest(),
        "tokenizer_revision": "d02ad6cb9dd2c2296a6332199fa2fdca5938fef0",
        "config": cfg, "dtype": "bfloat16",
        "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION", "UNSET"),
        "seed": 20261126, "modes": {},
        "scope": "quality preservation only; does not reverse system NO-GO",
        "manifest_files_verified": n_verified,
        "metric_note": "wikitext uses full teacher-forced NLL/PPL over positions; oracle is original-model forward path",
    }
    oracle = oracle_ppl(gpt, wt_samples)
    result["wikitext_oracle"] = oracle
    for mode in MODES:
        wt = run_full_ppl(gpt, mode, wt_samples)
        lm = run_mode(gpt, tok, mode, lm_samples, "niah", args.max_ctx)
        ru = run_mode(gpt, tok, mode, ruler_samples, "niah", args.max_ctx)
        by_len = {}
        for rec in ru:
            L = rec["sample_id"].split("_")[1]
            by_len.setdefault(L, []).append(rec)
        nll_mean = (sum(r["nll_per_token"] for r in wt) / len(wt)) if wt else None
        result["modes"][mode] = {
            "wikitext_nll_per_token": nll_mean,
            "wikitext_ppl": math.exp(nll_mean) if nll_mean is not None else None,
            "wikitext_samples": len(wt),
            "wikitext_relative_to_oracle": (
                nll_mean / (sum(o["nll_per_token"] for o in oracle) / len(oracle))
                if nll_mean is not None and oracle else None),
            "lambada_exact_match": sum(r["exact"] for r in lm) / len(lm) if lm else None,
            "lambada_samples": len(lm),
            "ruler_exact_match": sum(r["exact"] for r in ru) / len(ru) if ru else None,
            "ruler_by_length": {L: {"n": len(v), "exact": sum(r["exact"] for r in v) / len(v)}
                                for L, v in by_len.items()},
        }
    out = args.out or (BASE / "results" / "quality" / ("quality_smoke.json" if args.smoke
                                                        else "quality_full.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
