import json
import sys

sys.path.insert(0, "scripts")
from transformers import AutoTokenizer

import quality_eval as Q

tok = AutoTokenizer.from_pretrained("checkpoints/tokenizer", use_fast=True)
passages = [
    json.loads(line)["text"]
    for line in open("data/quality/lambada_openai.jsonl", encoding="utf-8")
    if line.strip()
][:300]

for L in (1024, 2048):
    for t in range(3):
        s = Q.build_niah_text_sample(tok, passages, L, 20261126 + t * 100000, t,
                                     n_needles=t + 1)
        print("L=%d task=%d ids=%d ans=%s (%r) bucket=%s needles=%s" % (
            L, t, len(s["input_ids"]), s["answer_ids"],
            tok.decode(s["answer_ids"]), s["position_bucket"], s["needle_numbers"]))
