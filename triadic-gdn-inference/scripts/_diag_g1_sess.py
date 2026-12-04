# -*- coding: utf-8 -*-
"""Locate the SMEM OutOfResources at D=256: adapter prefill vs fused/two_pass decode."""
import os
import sys
import traceback

sys.path.insert(0, "triadic-gdn-inference/scripts")
sys.path.insert(0, "triadic-gdn-inference/src/models")
sys.path.insert(0, "triadic-gdn-inference/third_party/TriadicLinearAttention")
sys.path.insert(0, "triadic-gdn-inference/third_party/cute-triadic-gdn")
sys.path.insert(0, "triadic-gdn-inference/third_party/flash-linear-attention")
os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"

import torch

import gdn340m_adapter as A

mode = sys.argv[1] if len(sys.argv) > 1 else "fused"
gpt, cfg = A.load_gdn340m("triadic-gdn-inference/checkpoints/gdn340m")
sess = A.GDN340MSession(gpt, device="cuda", decode_mode=mode)
torch.manual_seed(7)
ids = torch.randint(0, 32000, (1, 64), device="cuda")
with torch.inference_mode():
    print("--- adapter session prefill ---")
    try:
        out = sess.prefill(ids)
        print("prefill OK, logits", tuple(out["logits"].shape),
              "states", len(out["states"]))
    except Exception:
        traceback.print_exc(limit=8)
    print(f"--- adapter session decode_one ({mode}) ---")
    try:
        o = sess.decode_one(123)
        o = sess.decode_one(int(o["logits"][0, -1].argmax()))
        print("decode OK, logits", tuple(o["logits"].shape))
    except Exception:
        traceback.print_exc(limit=8)
