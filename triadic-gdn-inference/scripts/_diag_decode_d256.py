# -*- coding: utf-8 -*-
"""Do OUR decode kernels fit SMEM at D=256 on this GPU?"""
import os
import sys
import traceback

sys.path.insert(0, "triadic-gdn-inference/src/kernels")
os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"

import torch

B, H, E, D, W = 1, 4, 1, 256, 4
C = 3 * H * D  # qkv conv channels... actual conv width from qkv_sizes
qn = torch.randn(B, H, D, dtype=torch.bfloat16, device="cuda")
kn = torch.randn(B, H, D, dtype=torch.bfloat16, device="cuda")
vn = torch.randn(B, H, D, dtype=torch.bfloat16, device="cuda")
q2 = torch.randn(B, H, E, device="cuda").float()
k2 = torch.randn(B, H, E, device="cuda").float()
g = torch.randn(B, H, E, device="cuda").float()
b = torch.rand(B, H, E, device="cuda").float()
S = torch.zeros(B, H, E, D, D, dtype=torch.float32, device="cuda")
scale = D ** -0.5

for name in ("triadic_decode_fused", "triadic_decode_two_pass"):
    mod = __import__(name)
    fn = getattr(mod, name)
    kw = {"block_v": 16, "num_warps": 8} if "fused" in name else {"block_v": 8, "num_warps": 4}
    try:
        with torch.no_grad():
            o, Sout = fn(qn, kn, vn, q2, k2, g, b, S.clone(), scale=scale, **kw)
        torch.cuda.synchronize()
        print(name, "OK -> o", tuple(o.shape), "S", tuple(Sout.shape),
              "finite", bool(torch.isfinite(o.float()).all()))
    except Exception:
        print(name, "FAILED:")
        traceback.print_exc(limit=4)
