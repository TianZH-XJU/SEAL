# -*- coding: utf-8 -*-
"""Short-prompt generation sanity: is the E4 bridge producing coherent LM output?"""
import os
import sys

sys.path.insert(0, "scripts")
sys.path.insert(0, "src/models")
sys.path.insert(0, "third_party/TriadicLinearAttention")
os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"

import torch
from transformers import AutoTokenizer

import quality_eval as Q

tok = AutoTokenizer.from_pretrained("checkpoints/tokenizer", use_fast=True)
gpt, cfg = Q.load_model("reference")

prompts = [
    "The capital of France is",
    "Once upon a time, there was a",
    "The quick brown fox jumps over the",
]
with torch.inference_mode():
    for p in prompts:
        ids = tok.encode(p, add_special_tokens=False)
        logits = gpt(torch.tensor([ids], device="cuda"))[0]
        pred = int(logits[0, -1].argmax())
        out = [pred]
        cur = list(ids) + [pred]
        for _ in range(6):
            lg = gpt(torch.tensor([cur], device="cuda"))[0]
            nxt = int(lg[0, -1].argmax())
            out.append(nxt)
            cur.append(nxt)
        print(repr(p), "->", repr(tok.decode(out)))
