"""G3 quality-eval matrix orchestrator (single GPU, strictly serial).

Pre-registered specs (G3_QUALITY_EVAL_PLAN.md §2.2/§6, Plan Auditor B2/E):
  - 3 modes (fused/two_pass/reference) x [lambada + ruler 3 tasks x 3 lengths]
    => 3 lambada runs + 27 ruler runs (task x length x mode) = 30 child runs... 
    NOTE: plan text says "9 ruler runs per mode"? No — plan §2.2: 3 lengths x 3 modes
    = 9 ruler runs per *task set*; quality_eval runs all 3 tasks per invocation,
    so actual matrix = 3 modes x (1 lambada + 3 lengths ruler) = 12 child runs.
  - exit codes captured directly from OS at run time (never backfilled),
    START/END appended to an append-only run log.
  - after all children: --summarize fuses each mode pair vs reference into
    opt_q_summary.json (bootstrap CI + four-branch verdict), refuse-overwrite.

Usage (launch env MUST set the fusion flag; script asserts, never sets):
  TRITON_DEFAULT_FP_FUSION=0 python scripts/run_quality_matrix.py [--smoke]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "triadic-gdn-inference" / "results" / "end_to_end"
QEVAL = Path(__file__).resolve().parent / "quality_eval.py"
MODES = ("fused", "two_pass", "reference")
LENGTHS = (1024, 2048, 4096)


def _log(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_child(cmd: list[str], log: Path, tag: str) -> tuple[int, str]:
    """Direct OS exit capture at run time; START/END append-only with pid."""
    started = datetime.now(timezone.utc).isoformat()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=dict(os.environ))
    _log(log, f"START g3 {tag} pid={proc.pid} {started}")
    out, err = proc.communicate()
    exit_code = proc.returncode  # direct capture
    ended = datetime.now(timezone.utc).isoformat()
    _log(log, f"END g3 {tag} pid={proc.pid} exit={exit_code} {ended}")
    tail = (err or "").strip()[-800:]
    if tail:
        _log(log, f"ERRTAIL g3 {tag} :: {tail}")
    return exit_code, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="5 samples per task, only L1024 -> 12 small runs")
    ap.add_argument("--root", type=Path, default=OUTDIR)
    ap.add_argument("--log", type=Path, default=OUTDIR / "phase1_profile_g3.log")
    args = ap.parse_args()

    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise SystemExit("TRITON_DEFAULT_FP_FUSION must be explicitly 0 at launch")

    suffix = "_smoke" if args.smoke else ""
    summary_dst = args.root / f"opt_q_summary{suffix}.json"
    if summary_dst.exists():
        raise SystemExit(f"refusing to overwrite {summary_dst}")

    lengths = (1024,) if args.smoke else LENGTHS
    children: list[tuple[str, list[str]]] = []
    for mode in MODES:
        children.append((
            f"lambada mode={mode}",
            [sys.executable, "-u", str(QEVAL), "--mode", mode, "--task", "lambada",
             "--n-samples", "50", *(["--smoke"] if args.smoke else [])]))
        for L in lengths:
            children.append((
                f"ruler mode={mode} L={L}",
                [sys.executable, "-u", str(QEVAL), "--mode", mode, "--task", "ruler",
                 "--length", str(L), "--n-samples", "50",
                 *(["--smoke"] if args.smoke else [])]))

    runs = []
    aborted = None
    for tag, cmd in children:
        exit_code, out = run_child(cmd, args.log, tag)
        runs.append({"tag": tag, "exit": exit_code})
        print(f"== {tag} exit={exit_code}")
        if exit_code != 0:
            aborted = tag  # abort rule: stop the matrix on first failure
            break

    # summarize (only if all children succeeded): fused vs ref, two_pass vs ref
    summaries = []
    if aborted is None:
        for mode in ("fused", "two_pass"):
            for kind in ("lambada", *[f"ruler_L{L}" for L in lengths]):
                if kind == "lambada":
                    # quality_eval always embeds L<length> in the stem (args.length
                    # default 1024); match that exact naming (smoke namespace included)
                    cand = args.root / f"opt_q_lambada_{mode}_L1024{suffix}.json"
                    ref = args.root / f"opt_q_lambada_reference_L1024{suffix}.json"
                    sname = "lambada"
                else:
                    L = kind.split("L")[1]
                    cand = args.root / f"opt_q_ruler_{mode}_L{L}{suffix}.json"
                    ref = args.root / f"opt_q_ruler_reference_L{L}{suffix}.json"
                    sname = f"ruler_L{L}"
                if not (cand.exists() and ref.exists()):
                    print(f"WARN: missing pair for {mode}/{sname}: {cand.name}, {ref.name}")
                    continue
                tag = f"summarize {mode} {sname}"
                exit_code, out = run_child(
                    [sys.executable, "-u", str(QEVAL), "--summarize",
                     str(cand), str(ref),
                     "--summary-out", str(args.root /
                                          f"opt_q_{sname}_{mode}_vs_ref_summary{suffix}.json")],
                    args.log, tag)
                print(f"== {tag} exit={exit_code}")
                summaries.append({"tag": tag, "exit": exit_code})
                if exit_code != 0:
                    aborted = tag
                    break
            if aborted:
                break

    matrix = {"schema_version": "g3_matrix_v1",
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "smoke": args.smoke, "modes": list(MODES),
              "lengths": list(lengths), "runs": runs, "summaries": summaries,
              "aborted": aborted,
              "log_file": str(args.log),
              "note": "all exit codes captured directly from OS at run time"}
    if summary_dst.exists():
        raise SystemExit(f"refusing to overwrite {summary_dst}")
    summary_dst.write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    print(json.dumps({"aborted": aborted, "n_runs": len(runs),
                      "n_summaries": len(summaries)}, indent=2))
    if aborted is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
