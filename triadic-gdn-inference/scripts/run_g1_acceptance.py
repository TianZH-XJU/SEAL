"""G1 acceptance G-run wrapper (GPU, single card, serial).

Pre-registered acceptance (PHASE_G_PLAN G1; CA B1/B3):
  - our fused        vs official FLA fused_recurrent (CPU-shimmed official on GPU? no:
    on CUDA the official runs unshimmed) — seq_len 512, greedy 200
  - our two_pass     vs official FLA fused_recurrent — same sizes
  - each child: exit captured directly from OS at run time, START/END append-only log
  - abort on first failure; no retry unless output was not written (child refuses overwrite)

Usage:
  TRITON_DEFAULT_FP_FUSION=0 python scripts/run_g1_acceptance.py
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ADAPTER = ROOT / "src" / "models" / "gdn340m_adapter.py"
OUTDIR = ROOT / "results" / "end_to_end"


def _log(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--greedy-tokens", type=int, default=200)
    ap.add_argument("--log", type=Path, default=OUTDIR / "phase1_profile_g1.log")
    ap.add_argument("--modes", nargs="+", default=["fused", "two_pass"])
    args = ap.parse_args()

    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0 at launch")

    rows = []
    aborted = None

    # Plan Auditor G1 fix: official side runs ONCE in its own process and exports a
    # bundle; each acceptance child then loads only our model (4GB card).
    bundle = OUTDIR / f"opt_g1_official_bundle_L{args.seq_len}_g{args.greedy_tokens}.npz"
    if not bundle.exists():
        cmd = [sys.executable, "-u", str(ADAPTER),
               "--export-official", str(bundle),
               "--device", args.device, "--seq-len", str(args.seq_len),
               "--greedy-tokens", str(args.greedy_tokens),
               "--fla-attn-mode", "fused_recurrent"]
        started = datetime.now(timezone.utc).isoformat()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True,
                                env=dict(os.environ))
        _log(args.log, f"START g1_export pid={proc.pid} {started}")
        _, err = proc.communicate()
        exit_code = proc.returncode
        ended = datetime.now(timezone.utc).isoformat()
        _log(args.log, f"END g1_export pid={proc.pid} exit={exit_code} {ended}")
        tail = (err or "").strip()[-800:]
        if tail:
            _log(args.log, f"ERRTAIL g1_export :: {tail}")
        rows.append({"mode": "export_official", "exit": exit_code,
                     "output_written": bundle.exists()})
        if exit_code != 0 or not bundle.exists():
            raise SystemExit(1)

    for mode in args.modes:
        out = OUTDIR / f"opt_g1_acceptance_{mode}.json"
        if out.exists():
            rows.append({"mode": mode, "action": "skip_exists", "exit": None})
            continue
        cmd = [sys.executable, "-u", str(ADAPTER),
               "--device", args.device, "--decode-mode", mode,
               "--seq-len", str(args.seq_len),
               "--greedy-tokens", str(args.greedy_tokens),
               "--fla-attn-mode", "fused_recurrent",
               "--official-bundle", str(bundle),
               "--out", str(out)]
        started = datetime.now(timezone.utc).isoformat()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True,
                                env=dict(os.environ))
        _log(args.log, f"START g1_accept mode={mode} pid={proc.pid} {started}")
        _, err = proc.communicate()
        exit_code = proc.returncode  # direct OS capture at run time
        ended = datetime.now(timezone.utc).isoformat()
        _log(args.log, f"END g1_accept mode={mode} pid={proc.pid} exit={exit_code} {ended}")
        tail = (err or "").strip()[-800:]
        if tail:
            _log(args.log, f"ERRTAIL g1_accept mode={mode} :: {tail}")
        rows.append({"mode": mode, "exit": exit_code,
                     "output_written": out.exists(),
                     "stderr_tail": tail if exit_code != 0 else ""})
        print(f"== g1 accept {mode} exit={exit_code} out_written={out.exists()}")
        if exit_code != 0:
            aborted = mode
            break

    overall = None
    if aborted is None:
        verdicts = {}
        for mode in args.modes:
            out = OUTDIR / f"opt_g1_acceptance_{mode}.json"
            if out.exists():
                verdicts[mode] = json.loads(out.read_text(encoding="utf-8")).get("overall")
        overall = "PASS" if all(v == "PASS" for v in verdicts.values()) else "FAIL"
        print(json.dumps({"verdicts": verdicts, "overall": overall}, indent=2))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary = OUTDIR / f"opt_g1_acceptance_summary_{stamp}.json"
    summary.write_text(json.dumps({"schema_version": "g1_accept_run_v1",
                                   "created_utc": datetime.now(timezone.utc).isoformat(),
                                   "device": args.device,
                                   "seq_len": args.seq_len,
                                   "greedy_tokens": args.greedy_tokens,
                                   "rows": rows, "aborted": aborted,
                                   "overall": overall,
                                   "log_file": str(args.log)}, indent=2),
                       encoding="utf-8")
    print(f"summary -> {summary}")
    if aborted is not None or overall != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
