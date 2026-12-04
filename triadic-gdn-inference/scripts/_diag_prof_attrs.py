# -*- coding: utf-8 -*-
"""What attributes do profiler key_averages events actually expose?"""
import os
import sys

sys.path.insert(0, "triadic-gdn-inference/scripts")
os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"

import torch

x = torch.randn(64, 64, device="cuda")
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                        torch.profiler.ProfilerActivity.CUDA]) as prof:
    for _ in range(20):
        x = x @ x
    torch.cuda.synchronize()
evs = prof.key_averages()
print("n events:", len(evs))
e = evs[0]
print("first event fields:", {f: getattr(e, f, "<none>") for f in
                              ("key", "cat", "device_type", "device_time_total",
                               "self_device_time_total", "count")})
cats = {}
for ev in evs:
    c = getattr(ev, "cat", "<none>")
    cats[c] = cats.get(c, 0) + 1
print("cat distribution:", cats)
# kernel-only sum
tot = sum(getattr(ev, "self_device_time_total", 0) or 0
          for ev in evs if getattr(ev, "cat", None) == "kernel")
tot2 = sum(getattr(ev, "self_device_time_total", 0) or 0 for ev in evs)
print("kernel-only self_device sum us:", tot, "| all sum us:", tot2)
for ev in sorted(evs, key=lambda z: -(getattr(z, "self_device_time_total", 0) or 0))[:6]:
    print(" ", ev.key[:70], "| cat:", getattr(ev, "cat", "<none>"),
          "| self_dev:", getattr(ev, "self_device_time_total", 0))
