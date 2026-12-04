"""Diagnostic: prefill+decode bridge vs original model forward on same tokens."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention"
MODELS = ROOT / "triadic-gdn-inference" / "src" / "models"
FLA = ROOT / "triadic-gdn-inference" / "third_party" / "flash-linear-attention"
CUTE = ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"
for p in (AUTHOR, MODELS, FLA, CUTE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CKPT = ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors"
CFG = CKPT.parent / "config.json"


def main():
    import model as author_model
    from sm86_fallback import install as install_fallback
    from triadic_gdn_decode import install as install_bridge, reset_states, set_mode
    install_fallback(author_model)
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    gpt = author_model.GPT(author_model.GPTConfig(**cfg))
    gpt.load_state_dict(load_file(str(CKPT), device="cpu"), strict=True)
    gpt = gpt.to(torch.bfloat16).to("cuda").eval()
    torch.manual_seed(20261126)
    full = torch.randint(0, cfg["vocab_size"], (1, 33), device="cuda")
    prompt, target = full[:, :-1], full[:, -1:]
    with torch.inference_mode():
        orig, _ = gpt(full)
        install_bridge(author_model, gpt)
        for mode in ("fused", "two_pass", "reference"):
            reset_states()
            set_mode(mode)
            gpt._hidden(prompt, None, None, None)
            got = gpt.decode_step(target)
            d = (got.float() - orig.float()).abs()
            denom = float(orig.float().abs().max())
            print(mode, "max_abs", float(d.max()), "mean", float(d.mean()),
                  "relative", float(d.max()) / denom,
                  "orig_argmax", int(orig.argmax(-1)[0, 0]),
                  "got_argmax", int(got.argmax(-1)[0, 0]))


if __name__ == "__main__":
    main()
