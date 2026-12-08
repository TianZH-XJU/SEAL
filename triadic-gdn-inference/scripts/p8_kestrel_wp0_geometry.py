"""Phase III WP0: Kestrel geometry, checkpoint, mapping (tied embeddings) and environment freeze."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import torch
import triton

if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
    raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0")

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "triadic-gdn-inference" / "src" / "models",
          ROOT / "triadic-gdn-inference" / "src" / "kernels",
          ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention",
          ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"):
    if str(p) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(p))

from gdn340m_adapter import load_gdn340m  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=ROOT / "triadic-gdn-inference/checkpoints/gdn340m")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    gpt, cfg = load_gdn340m(args.model_dir)
    hf_cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    attn = gpt.transformer.h[0].attn
    geom = {
        "n_layers": len(gpt.transformer.h),
        "H": int(attn.n_head),
        "E": int(attn.E),
        "D": int(attn.qkv_sizes[0] // attn.n_head),
        "C": int(attn.qkv_proj.out_features),
        "conv_size": int(attn.qkv_conv1d.weight.shape[-1]),
        "qkv_sizes": [int(x) for x in attn.qkv_sizes],
        "qkv_proj_out": int(attn.qkv_proj.out_features),
    }
    expected = {"n_layers": 24, "H": 4, "E": 1, "D": 256, "C": 3072,
                "conv_size": 4, "qkv_sizes": [1024, 1024, 1024], "qkv_proj_out": 3072}
    mismatches = {k: [geom[k], v] for k, v in expected.items() if geom[k] != v}
    ckpt = args.model_dir / "model.safetensors"
    tok = args.model_dir / "tokenizer.json"
    report = gpt.gdn_mapping_report
    out = {
        "schema": "phase_iii_kestrel_wp0_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "branch": "phase-iii-gdn340m",
        "checkpoint": {
            "path": str(ckpt),
            "sha256": sha(ckpt),
            "bytes": ckpt.stat().st_size,
            "config_sha256": sha(args.model_dir / "config.json"),
            "tokenizer_path": str(tok),
            "tokenizer_sha256": sha(tok),
        },
        "geometry": geom,
        "expected_geometry": expected,
        "geometry_mismatches": mismatches,
        "config_source": str(args.model_dir / "config.json"),
        "use_short_conv": bool(hf_cfg.get("use_short_conv", False)),
        "tie_word_embeddings": bool(hf_cfg.get("tie_word_embeddings", True)),
        "mapping_report": report,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory // (1024 ** 2),
            "git_head": __import__("subprocess").check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        },
        "tied_copy": bool(any(e.get("transform") == "TIED_COPY" for e in report.get("entries", []))),
        "mapping_ok": bool(report.get("counts", {}).get("n_source") == report.get("counts", {}).get("n_mapped")
                           and report.get("counts", {}).get("n_drop") == 0),
        "pass": bool(not mismatches and hf_cfg.get("use_short_conv", False)
                     and hf_cfg.get("tie_word_embeddings", True)
                     and any(e.get("transform") == "TIED_COPY" for e in report.get("entries", []))
                     and report.get("counts", {}).get("n_source") == report.get("counts", {}).get("n_mapped")
                     and report.get("counts", {}).get("n_drop") == 0),
        "exit_code": 0,
    }
    if not out["pass"]:
        out["exit_code"] = 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"pass": out["pass"], "geometry": geom,
                      "ckpt_sha": out["checkpoint"]["sha256"][:12],
                      "mapping_counts": report.get("counts")}, indent=2))
    return out["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
