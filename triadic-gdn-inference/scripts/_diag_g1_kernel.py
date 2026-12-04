# -*- coding: utf-8 -*-
"""Which kernel blows SMEM at D=256 on this GPU? Prefill vs decode, fused vs two_pass."""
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
from triadic_gdn_decode import install, reset_states, set_mode

mode = sys.argv[1] if len(sys.argv) > 1 else "fused"
gpt, cfg = A.load_gdn340m("triadic-gdn-inference/checkpoints/gdn340m")
gpt = gpt.cuda().eval()
torch.manual_seed(7)
ids = torch.randint(0, 32000, (1, 64), device="cuda")
with torch.inference_mode():
    print("--- prefill (chunk) ---")
    try:
        h = gpt._hidden(ids, None, None, None)
        print("prefill OK", tuple(h.shape))
    except Exception:
        traceback.print_exc(limit=4)
    set_mode(mode)
    tok = torch.zeros(1, 1, dtype=torch.long, device="cuda")
    print(f"--- decode ({mode}) ---")
    try:
        for i in range(3):
            gpt.decode_step(tok)
        print("decode OK")
    except Exception:
        traceback.print_exc(limit=6)
