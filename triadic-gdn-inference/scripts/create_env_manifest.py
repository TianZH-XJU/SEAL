"""Write environment_manifest.json for the Triadic GDN Windows track."""
from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "triadic-gdn-inference" / "results" / "manifests" / "environment_manifest.json"


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def main() -> None:
    import torch
    import triton

    OUT.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "triton": triton.__version__,
        "triton_default_fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION", "UNSET"),
        "git_head": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "fla_source": "third_party/flash-linear-attention",
        "fla_commit": git("-C", str(ROOT / "triadic-gdn-inference" / "third_party" / "flash-linear-attention"),
                          "rev-parse", "HEAD") if (ROOT / "triadic-gdn-inference" / "third_party" / "flash-linear-attention" / ".git").exists() else None,
        "scope": "Windows only; WSL2/vLLM/SGLang/mini-SGLang excluded by user directive",
        "stage_a_smoke": "results/stage_a_smoke.log (4 passed)",
    }
    OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
