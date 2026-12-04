"""G1B evidence script: dump HF GDN-1.3B (linear-moe-hub) checkpoint key/shape inventory.

Read-only on checkpoints. Outputs:
  - total key count + global (non-layer) keys with shapes
  - per-layer pattern groups (count + representative shape) via safe_open get_slice
  - layer id coverage (all 24 layers complete?)
  - negative checks: conv keys / up_proj keys / k2,q2 keys present?
  - tie check: model.embeddings.weight vs lm_head.weight byte-equality + param total
Re-run reference for src/models/gdn1300m_weight_map.md section A.
"""
import re
from collections import defaultdict

from safetensors import safe_open

HF = "checkpoints/gdn1300m/model.safetensors"


def pattern(key: str) -> str:
    return re.sub(r"\d+", "N", key)


def layer_index(key: str):
    m = re.match(r"model\.layers\.(\d+)\.", key)
    return int(m.group(1)) if m else None


def main():
    print(f"===== {HF} =====")
    with safe_open(HF, "pt") as f:
        keys = list(f.keys())
        print(f"total_keys={len(keys)}")

        globals_ = [k for k in keys if layer_index(k) is None]
        print(f"global_keys={len(globals_)}")
        for k in globals_:
            print(f"  {k} shape={tuple(f.get_slice(k).get_shape())} dtype={f.get_slice(k).get_dtype()}")

        groups = defaultdict(list)
        for k in keys:
            if layer_index(k) is not None:
                groups[pattern(k)].append(k)
        print(f"per_layer_patterns={len(groups)}")
        for pat in sorted(groups):
            ks = groups[pat]
            shape = tuple(f.get_slice(ks[0]).get_shape())
            print(f"  {pat:45s} count={len(ks):3d} shape={shape}")

        layer_ids = sorted({i for i in (layer_index(k) for k in keys) if i is not None})
        print(f"layer_ids={min(layer_ids)}..{max(layer_ids)} n={len(layer_ids)}")
        expect = 15
        for i in layer_ids:
            n = sum(1 for k in keys if layer_index(k) == i)
            if n != expect:
                print(f"  !! layer {i} has {n} keys (expected {expect})")

        # negative checks (use_short_conv=false => no conv; fused mlp => no up_proj; E=1 => no k2/q2)
        for probe in ("conv", "up_proj", "k2_proj", "q2_proj", "dt_proj", "A_log"):
            hits = [k for k in keys if probe in k]
            print(f"probe[{probe}]={len(hits)}" + (f" e.g. {hits[0]}" if hits else ""))

        # tie check
        import torch
        emb = f.get_tensor("model.embeddings.weight")
        lmh = f.get_tensor("lm_head.weight")
        print(f"tie_word_embeddings: lm_head==embeddings byte-equal = {torch.equal(emb, lmh)} "
              f"(dtype={emb.dtype}, shape={tuple(emb.shape)})")

        total = 0
        for k in keys:
            n = 1
            for d in f.get_slice(k).get_shape():
                n *= d
            total += n
        print(f"total_params={total}")


if __name__ == "__main__":
    main()
