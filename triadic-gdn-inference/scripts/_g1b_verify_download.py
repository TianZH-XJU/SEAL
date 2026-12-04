# -*- coding: utf-8 -*-
"""G1B download verification: sizes, sha256, tokenizer pin + roundtrip (plan A2)."""
import hashlib
import io
import json
import os
from pathlib import Path

base = Path("triadic-gdn-inference/checkpoints/gdn1300m")
files = {}
for f in sorted(base.iterdir()):
    if f.is_file() and not f.name.startswith("."):
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        files[f.name] = {"bytes": f.stat().st_size, "sha256": h.hexdigest()}
        print(f"{f.name}: {f.stat().st_size} bytes sha={h.hexdigest()[:16]}...")

cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
assert cfg["architectures"] == ["GatedDeltaNetForCausalLM"], cfg["architectures"]
assert cfg["use_short_conv"] is False and cfg["tie_word_embeddings"] is True
assert cfg["hidden_size"] == 2048 and cfg["num_heads"] == 4 and cfg["head_dim"] == 256

# tokenizer pin + roundtrip (A2)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(base), use_fast=True)
assert tok.vocab_size == 32000, tok.vocab_size
rt = tok.decode(tok.encode("The quick brown fox jumps over the lazy dog.",
                           add_special_tokens=False))
assert rt == "The quick brown fox jumps over the lazy dog.", rt

payload = {
    "model": "linear-moe-hub/Gated-Deltanet-1.3B",
    "hf_repo_sha": "871079371adab842ea82efc56d9c303c45460eee",
    "download_exit": 0,
    "files": files,
    "config_asserts": "GatedDeltaNetForCausalLM / use_short_conv=false / tie=true / 2048/4x256",
    "tokenizer": {"vocab": 32000, "roundtrip": rt, "pinned": True,
                  "tokenizer.model_sha256": files.get("tokenizer.model", {}).get("sha256")},
    "note": "plan A2: pin+sha+roundtrip before any LAMBADA use; bf16 1.21B verified sizes",
}
out = base / "SHA256REGISTRATION.json"
if out.exists():
    raise SystemExit(f"refusing to overwrite {out}")
io.open(out, "w", encoding="utf-8").write(json.dumps(payload, indent=2))
print("registered:", out)
print("tokenizer roundtrip OK:", rt)
