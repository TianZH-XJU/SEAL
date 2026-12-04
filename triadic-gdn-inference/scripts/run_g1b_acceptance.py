# -*- coding: utf-8 -*-
"""G1B acceptance wrapper: official export + fused/two_pass dual-PASS.

Each invocation creates a new run directory and never overwrites prior evidence.
The official model and our model are run in separate sequential subprocesses to
respect the 4GB GPU memory limit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ADAPTER = ROOT / "src" / "models" / "gdn1300m_adapter.py"
OUTDIR = ROOT / "results" / "end_to_end"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _log(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _run(cmd: list[str], *, run_dir: Path, name: str, log: Path) -> dict:
    started = datetime.now(timezone.utc).isoformat()
    stdout_path = run_dir / f"{name}.stdout.log"
    stderr_path = run_dir / f"{name}.stderr.log"
    with stdout_path.open("w", encoding="utf-8") as out_f, \
            stderr_path.open("w", encoding="utf-8") as err_f:
        proc = subprocess.Popen(cmd, stdout=out_f, stderr=err_f,
                                text=True, env=dict(os.environ))
        _log(log, f"START {name} pid={proc.pid} {started}")
        exit_code = proc.wait()
    ended = datetime.now(timezone.utc).isoformat()
    _log(log, f"END {name} pid={proc.pid} exit={exit_code} {ended}")
    stdout_tail = stdout_path.read_text(encoding="utf-8", errors="replace")[-2000:]
    stderr_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-2000:]
    return {
        "name": name,
        "pid": proc.pid,
        "started_utc": started,
        "ended_utc": ended,
        "exit": exit_code,
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
    }


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--greedy-tokens", type=int, default=200)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--decode-kernel-dtype", default="float32",
                    choices=("float32", "bfloat16", "float16"),
                    help="decode kernel dtype for fused/two_pass modes")
    args = ap.parse_args()

    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0 at launch")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = args.run_id or f"g1b_accept_{stamp}"
    run_dir = OUTDIR / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    log = run_dir / "run.log"
    summary_path = run_dir / "summary.json"
    rows: list[dict] = []
    verdicts: dict[str, dict | None] = {}
    aborted = None

    try:
        bundle = run_dir / "official_bundle.npz"
        export_cmd = [
            sys.executable, "-u", str(ADAPTER),
            "--export-official", str(bundle),
            "--device", args.device,
            "--seq-len", str(args.seq_len),
            "--greedy-tokens", str(args.greedy_tokens),
            "--attn-mode", "fused_recurrent",
            "--run-id", run_id,
        ]
        row = _run(export_cmd, run_dir=run_dir, name="export_official", log=log)
        row["bundle_sha256"] = _sha256(bundle) if bundle.exists() else None
        rows.append(row)
        if row["exit"] != 0 or not bundle.exists():
            aborted = "export_official"
        else:
            modes = ("fused", "two_pass") if args.device == "cuda" else ("reference",)
            for mode in modes:
                out = run_dir / f"acceptance_{mode}.json"
                cmd = [
                    sys.executable, "-u", str(ADAPTER),
                    "--device", args.device,
                    "--seq-len", str(args.seq_len),
                    "--greedy-tokens", str(args.greedy_tokens),
                    "--attn-mode", "fused_recurrent",
                    "--decode-mode", mode,
                    "--model-dtype", "float32",
                    "--decode-kernel-dtype", args.decode_kernel_dtype,
                    "--official-bundle", str(bundle),
                    "--out", str(out),
                    "--run-id", run_id,
                ]
                row = _run(cmd, run_dir=run_dir, name=f"acceptance_{mode}", log=log)
                verdict = _read_json(out)
                row["verdict_path"] = str(out)
                row["overall"] = verdict.get("overall") if verdict else None
                rows.append(row)
                verdicts[mode] = verdict
                if row["exit"] != 0 or verdict is None:
                    aborted = aborted or f"acceptance_{mode}"

        expected_modes = ("fused", "two_pass") if args.device == "cuda" else ("reference",)
        overall = "PASS" if all(
            mode in verdicts and verdicts[mode] and verdicts[mode].get("overall") == "PASS"
            for mode in expected_modes
        ) else "FAIL"
        if aborted is not None and overall == "PASS":
            overall = "FAIL"
    except Exception as exc:
        aborted = aborted or type(exc).__name__
        overall = "FAIL"
        rows.append({"fatal": f"{type(exc).__name__}: {exc}"})
    finally:
        summary = {
            "schema_version": "g1b_accept_run_v2",
            "run_id": run_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "device": args.device,
            "seq_len": args.seq_len,
            "greedy_tokens": args.greedy_tokens,
            "env": {"TRITON_DEFAULT_FP_FUSION":
                    os.environ.get("TRITON_DEFAULT_FP_FUSION", "unset")},
            "rows": rows,
            "verdicts": verdicts,
            "aborted": aborted,
            "overall": overall,
            "log_file": str(log),
        }
        summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print(json.dumps({"run_id": run_id, "overall": overall,
                          "aborted": aborted, "summary": str(summary_path)}, indent=2))
    if overall != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
