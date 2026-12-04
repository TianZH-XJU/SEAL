# -*- coding: utf-8 -*-
"""Model sanity: CE on wikitext (random-init LM would be ~ln(32000)=10.37)."""
import json
import os
import sys

sys.path.insert(0, "scripts")
sys.path.insert(0, "src/models")
sys.path.insert(0, "third_party/TriadicLinearAttention")
os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import quality_eval as Q

tok = AutoTokenizer.from_pretrained("checkpoints/tokenizer", use_fast=True)
df = pd.read_parquet("data/wikitext2/validation-00000-of-00001.parquet")
text = "\n\n".join(df["text"].tolist())[:40000]
ids = tok.encode(text, add_special_tokens=False)[:1024]
print("tokens:", len(ids))

gpt, cfg = Q.load_model("reference")
with torch.inference_mode():
    x = torch.tensor([ids[:-1]], device="cuda")
    logits = gpt(x)[0]  # [1, last, vocab] — forward only returns last position
    # for a real CE we need all positions; use _hidden + lm_head directly
    h = gpt._hidden(torch.tensor([ids], device="cuda"), None, None, None)
    all_logits = gpt.lm_head(h.view(1, -1, gpt.config.n_embd))[0, :-1]
    ce = F.cross_entropy(all_logits.float(), torch.tensor(ids[1:], device="cuda"))
    print("CE:", float(ce), "| ln(32000):", float(torch.log(torch.tensor(32000.0))))
