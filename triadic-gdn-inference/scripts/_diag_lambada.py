# -*- coding: utf-8 -*-
"""Diagnose LAMBADA predictions on 5 smoke passages (GPU, short)."""
import json
import sys

sys.path.insert(0, "scripts")
sys.path.insert(0, "src/models")
sys.path.insert(0, "third_party/TriadicLinearAttention")

import torch
from transformers import AutoTokenizer

import quality_eval as Q

os_env = __import__("os").environ
os_env["TRITON_DEFAULT_FP_FUSION"] = "0"

tok = AutoTokenizer.from_pretrained("checkpoints/tokenizer", use_fast=True)
passages = [
    json.loads(line)["text"]
    for line in open("data/quality/lambada_openai.jsonl", encoding="utf-8")
    if line.strip()
][:5]

gpt, cfg = Q.load_model("reference")
with torch.inference_mode():
    for text in passages:
        ctx_ids, tgt_ids = Q.lambada_last_word_tokens(text, tok)
        ctx_ids = ctx_ids[-1024:]
        logits = gpt(torch.tensor([ctx_ids], device="cuda"))[0]
        pred = int(logits[0, -1].argmax())
        print("target:", repr(tok.decode(tgt_ids)), "| pred:", repr(tok.decode([pred])),
              "| ctx_tail:", repr(tok.decode(ctx_ids[-6:])))
