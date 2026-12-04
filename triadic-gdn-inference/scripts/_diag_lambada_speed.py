# -*- coding: utf-8 -*-
"""Measure LAMBADA per-passage time after warmup to size the full run."""
import json
import os
import sys
import time

sys.path.insert(0, "scripts")
sys.path.insert(0, "src/models")
sys.path.insert(0, "third_party/TriadicLinearAttention")
os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"

import torch
from transformers import AutoTokenizer

import quality_eval as Q

tok = AutoTokenizer.from_pretrained("checkpoints/tokenizer", use_fast=True)
passages = [
    json.loads(line)["text"]
    for line in open("data/quality/lambada_openai.jsonl", encoding="utf-8")
    if line.strip()
]
gpt, cfg = Q.load_model("fused")
with torch.inference_mode():
    # warmup
    Q._eval_lambada_one(gpt, cfg, tok, *Q.lambada_last_word_tokens(passages[0], tok))
    t0 = time.perf_counter()
    n = 20
    hits = 0
    for p in passages[:n]:
        ctx, tgt = Q.lambada_last_word_tokens(p, tok)
        r = Q._eval_lambada_one(gpt, cfg, tok, ctx, tgt)
        hits += int(bool(r["exact_match"]))
    dt = (time.perf_counter() - t0) / n
    print(f"per-passage: {dt*1000:.0f} ms | hits {hits}/{n} | full 5153 ≈ {dt*5153/60:.1f} min/mode")
