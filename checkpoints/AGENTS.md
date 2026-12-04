# AGENTS.md — checkpoints/

**Purpose**: Model weights directory. Contains large binary files that are gitignored but needed for experiments.

---

## What This Directory Contains

| Folder | Model | Size | Download |
|--------|-------|------|----------|
| `gdn340m/` | GatedDeltaNet 340M | ~700 MB | HuggingFace: `m-a-p/GatedDeltaNet-340M` |
| `gdn1300m/` | Gated-Deltanet 1.3B | 2315 MB | HuggingFace: `linear-moe-hub/Gated-Deltanet-1.3B` |
| `gdn340m_kestrel/` | GDN-340M-Kestrel | 1399 MB | HuggingFace: `irodkin/GDN-340M-Kestrel` |
| `340M_20B_GatedDeltaNet_pure_baseline/` | Pure baseline | — | — |
| `linear_moe_hub_340m/` | Linear MoE Hub 340M | — | — |
| `original/` | Original E4 checkpoint | Small | — |
| `tokenizer/` | Shared tokenizer | Small | — |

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

```bash
# 1.3B checkpoint
python triadic-gdn-inference/scripts/download_gdn1300m.py
# or manually from HuggingFace: linear-moe-hub/Gated-Deltanet-1.3B

# Kestrel checkpoint
python triadic-gdn-inference/scripts/download_kestrel.py
# or manually from HuggingFace: irodkin/GDN-340M-Kestrel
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
