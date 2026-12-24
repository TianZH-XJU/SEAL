# AGENTS.md — checkpoints/

**Purpose**: Model weights directory. Contains large binary files that are gitignored but needed for experiments.

---

## What This Directory Contains

| Folder | Model | Size | Download |
|--------|-------|------|----------|
| `gdn340m/` | GatedDeltaNet 340M | 1,598,174,184 B | HuggingFace: `m-a-p/340M-20B-GatedDeltaNet-pure-baseline` |
| `gdn1300m/` | Gated-Deltanet 1.3B | 2,427,443,728 B | HuggingFace: `linear-moe-hub/Gated-Deltanet-1.3B` @ `8710793` |
| `gdn340m_kestrel/` | GDN-340M-Kestrel | 1,467,099,456 B | HuggingFace: `irodkin/GDN-340M-Kestrel` |
| `original/` | E4 / 383M Triadic GDN | 1,532,214,360 B | HuggingFace: `OliverSieberling/triadic-gdn-e4-400m-64k` |
| `340M_20B_GatedDeltaNet_pure_baseline/` | Pure baseline | — | — |
| `linear_moe_hub_340m/` | Linear MoE Hub 340M | — | — |
| `tokenizer/` | Shared tokenizer | 2,344,440 B | `hf-internal-testing/llama-tokenizer` @ `d02ad6c` |

The repo id for GDN-340M is the one recorded in `gdn340m/SHA256REGISTRATION.json`.
Older notes in this repository say `m-a-p/GatedDeltaNet-340M`; that id does not match the
registered hash, so it is not the checkpoint the results were produced with.

---

## Critical Constraints

1. **Large files are gitignored** — `*.safetensors`, `*.bin`, `*.pt` are in `.gitignore`. Do not `git add` them.

2. **Verify SHA256 before use** — Check integrity of downloaded checkpoints:
   ```bash
   sha256sum triadic-gdn-inference/checkpoints/gdn1300m/model.safetensors
   # Expected: 05AAF44ABB487B86E0F5E95F2D3F319E85AC8F08B4B4D6107585810A08152A6D
   
   sha256sum triadic-gdn-inference/checkpoints/gdn340m_kestrel/model.safetensors
   # Expected: 9A4EF95877A3C2BFBC67E8DEEDB85CC8D519B4AC24D3F2D756AFAB6B28C65F52
   ```

3. **Kestrel checkpoint is gitignored at parent level** — `.gitignore` has `triadic-gdn-inference/checkpoints/gdn340m_kestrel/` but the folder exists locally. Do not remove it; it is needed for experiments.

4. **Adapter compatibility** — Not all adapters work with all checkpoints:
   - `gdn340m_adapter.py` works with `gdn340m/` and `gdn340m_kestrel/` (handles `tie_word_embeddings=true`)
   - `gdn1300m_adapter.py` works only with `gdn1300m/` (requires T7 geometry patch)

5. **Do not move or rename checkpoint directories** — Scripts have hardcoded paths. If you must move a checkpoint, update all scripts that reference it.

---

## Downloading Missing Checkpoints

No download script is committed. Use the HuggingFace CLI with the repositories in the
table above, then verify the SHA256 values under "Critical Constraints".

```bash
cd /workspaces/SEAL
python -m pip install -U "huggingface_hub[cli]"

# GDN-340M  (the repo id is the one recorded in gdn340m/SHA256REGISTRATION.json)
huggingface-cli download m-a-p/340M-20B-GatedDeltaNet-pure-baseline \
  --local-dir triadic-gdn-inference/checkpoints/gdn340m

# GDN-1.3B
huggingface-cli download linear-moe-hub/Gated-Deltanet-1.3B \
  --revision 871079371adab842ea82efc56d9c303c45460eee \
  --local-dir triadic-gdn-inference/checkpoints/gdn1300m

# Kestrel (gitignored at parent level; needs config.json + tokenizer.json + model.safetensors)
huggingface-cli download irodkin/GDN-340M-Kestrel \
  --local-dir triadic-gdn-inference/checkpoints/gdn340m_kestrel

# E4 / 383M
huggingface-cli download OliverSieberling/triadic-gdn-e4-400m-64k \
  --local-dir triadic-gdn-inference/checkpoints/original
```

`scripts/_g1b_verify_download.py` re-hashes the 1.3B directory, asserts the architecture
expectations, and writes `SHA256REGISTRATION.json`. It hard-codes the relative path
`triadic-gdn-inference/checkpoints/gdn1300m`, so run it from the repo root:

```bash
cd /workspaces/SEAL
python triadic-gdn-inference/scripts/_g1b_verify_download.py
```

---

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Adding safetensors to Git | They are gitignored for a reason (>100MB limit) |
| Using wrong adapter with checkpoint | Check adapter compatibility table above |
| Moving checkpoint directories | Scripts have hardcoded paths; update all references |
| Skipping SHA256 verification | Always verify after download; corrupted checkpoints cause silent failures |

---

*This file is frozen. Do not add generic advice. Every line should answer: "Would an agent likely miss this without help?"*
