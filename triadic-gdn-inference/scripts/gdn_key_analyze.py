"""G1 evidence script: dump HF GDN-340M and E4 checkpoint key/shape inventories.

Read-only on checkpoints. Outputs:
  - unique non-layer HF keys + representative layer-0 shapes
  - unique non-layer E4 keys + representative layer-0 shapes
  - full key lists to stdout (grouped by pattern)
"""
import json
import sys
from collections import defaultdict, OrderedDict

from safetensors import safe_open

HF = "checkpoints/gdn340m/model.safetensors"
E4 = "checkpoints/original/model.safetensors"


def layer_index(key: str):
    for probe in ("layers.", "h.", "blk."):
        if probe in key:
            try:
                return int(key.split(probe)[1].split(".")[0])
            except (IndexError, ValueError):
                pass
    return None


def pattern(key: str) -> str:
    return __import__("re").sub(r"\d+", "N", key)


def dump(path: str, tag: str):
    print(f"===== {tag}: {path} =====")
    with safe_open(path, "pt") as f:
        keys = list(f.keys())
        print(f"total_keys={len(keys)}")
        # group by regex pattern
        groups = defaultdict(list)
        for k in keys:
            groups[pattern(k)].append(k)
        for pat in sorted(groups):
            ks = sorted(groups[pat], key=lambda k: (layer_index(k) is None, layer_index(k) or 0, k))
            k0 = ks[0]
            shape = tuple(f.get_tensor(k0).shape)
            dtype = f.get_tensor(k0).dtype
            print(f"{pat:70s} count={len(ks):4d} e.g. {k0} shape={shape} dtype={dtype}")
        # representative layer 0 (or lowest index present)
        layer_ids = sorted({i for i in (layer_index(k) for k in keys) if i is not None})
        print(f"-- layer ids present: {layer_ids[:5]} ... {layer_ids[-3:] if layer_ids else []} (n={len(layer_ids)})")
        l0 = layer_ids[0] if layer_ids else None
        if l0 is not None:
            print(f"-- full shapes for layer {l0} --")
            for k in keys:
                if layer_index(k) == l0:
                    print(f"  {k} {tuple(f.get_tensor(k).shape)}")
        print("-- non-layer keys full shapes --")
        for k in keys:
            if layer_index(k) is None:
                print(f"  {k} {tuple(f.get_tensor(k).shape)}")
    print()


def main():
    dump(HF, "HF-GDN340M")
    dump(E4, "E4-ORIGINAL")
    for p in ("checkpoints/gdn340m/config.json", "checkpoints/original/config.json"):
        print(f"===== {p} =====")
        with open(p, "r", encoding="utf-8") as fh:
            print(json.dumps(json.load(fh), indent=2))


if __name__ == "__main__":
    main()
