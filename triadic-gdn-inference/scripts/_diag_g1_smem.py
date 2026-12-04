# -*- coding: utf-8 -*-
"""Reproduce the G1 fused OOM-on-SMEM with a full traceback (short seq)."""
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
try:
    out = A.acceptance_check("triadic-gdn-inference/checkpoints/gdn340m",
                             seq_len=64, greedy_tokens=8, device="cuda",
                             decode_mode=mode, fla_attn_mode="fused_recurrent")
    print("OVERALL:", out["overall"])
except Exception:
    traceback.print_exc()
