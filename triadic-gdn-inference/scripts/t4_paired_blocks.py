"""T4 paired-block TPOT harness (uninstrumented, independent per block).

Each invocation runs ONE arm of ONE paired block:
  python scripts/t4_paired_blocks.py --config L128 --block 0 --arm fused   --seed 2026112600
  python scripts/t4_paired_blocks.py --config L128 --block 0 --arm two_pass --seed 2026112600
Both arms share the same seed -> identical pinned token sequence; state trajectories are
independent (each process reset_states + fresh prefill). No profiler, no record_function.

Pre-registered orchestrator (five-role remediation 2026-12-01, CA findings #2/#5/#6):
  python scripts/t4_paired_blocks.py --plan --config L128 --blocks 50 --seed-base 2026112600
    - AB/BA order: per-block arm order = seeded shuffle (audit-proof, no post-hoc picking)
    - one process per arm at a time (strictly serial), START/END + pid appended to run log
    - exit code captured directly from the child process (returncode; never backfilled)
    - exclusive claim file (O_EXCL) kills duplicate-concurrent-twin TOCTOU races
    - --suffix r2: writes opt_t4_<cfg>_block<i>_<arm>_r2.json with run_id ..._r2 (unique,
      never overwrites the original namespace)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention"
CUTE = ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"
MODELS = ROOT / "triadic-gdn-inference" / "src" / "models"
FLA = ROOT / "triadic-gdn-inference" / "third_party" / "flash-linear-attention"
CKPT = ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors"
CFG = CKPT.parent / "config.json"
OUTDIR = ROOT / "triadic-gdn-inference" / "results" / "end_to_end"
TOKENIZER_REVISION = "d02ad6cb9dd2c2296a6332199fa2fdca5938fef0"
SCHEMA_VERSION = "t4_paired_block_v1"
WARMUP_STEPS = 4
PROFILE_STEPS = 16
VALID_CONFIGS = ("L128", "L512")
CONFIG_LENGTH = {"L128": 128, "L512": 512}

for p in (AUTHOR, CUTE, MODELS, FLA):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _hash_tensor(t) -> str:
    import io
    import torch
    buf = io.BytesIO()
    torch.save(t.detach().cpu().contiguous(), buf)
    import hashlib
    return hashlib.sha256(buf.getvalue()).hexdigest()


def load_and_run(config: str, arm: str, block: int, seed: int, suffix: str = "") -> dict:
    import torch
    import model as author_model
    from triadic_gdn_decode import install, reset_states, set_mode
    from safetensors.torch import load_file

    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise RuntimeError("TRITON_DEFAULT_FP_FUSION must be explicitly 0")
    length = CONFIG_LENGTH[config]
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    gpt = author_model.GPT(author_model.GPTConfig(**cfg))
    gpt.load_state_dict(load_file(str(CKPT), device="cpu"), strict=True)
    gpt = gpt.to(torch.bfloat16).to("cuda").eval()
    install(author_model, gpt)
    reset_states()
    set_mode(arm)
    torch.manual_seed(seed)
    prompt = torch.randint(0, cfg["vocab_size"], (1, length), device="cuda")
    tokens = torch.randint(0, cfg["vocab_size"], (1, PROFILE_STEPS), device="cuda")
    token_hash = _hash_tensor(tokens)
    with torch.inference_mode():
        gpt._hidden(prompt, None, None, None)
        for t in range(WARMUP_STEPS):
            gpt.decode_step(tokens[:, t:t + 1])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        final_logits = None
        for t in range(PROFILE_STEPS):
            final_logits = gpt.decode_step(tokens[:, t:t + 1])
        torch.cuda.synchronize()
        wall_us = (time.perf_counter() - t0) * 1e6
        step_wall_us = wall_us / PROFILE_STEPS
        snapshot = __import__("triadic_gdn_decode").get_state_snapshot()
        finite = bool(torch.isfinite(final_logits).all()) if final_logits is not None else False
        state_count = len(snapshot)
        state_hash = hashlib.sha256()
        for _mid, rec in snapshot.items():
            state_hash.update(_hash_tensor(rec["S"]).encode())
            state_hash.update(_hash_tensor(rec["conv_hist"]).encode())
        peak_mb = torch.cuda.max_memory_allocated() / 2**20
    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_commit": subprocess_check(),
        "run_id": f"t4_{config}_block{block}_{arm}{suffix}",
        "config": config, "block": block, "arm": arm, "seed": seed,
        "length": length, "steps": PROFILE_STEPS, "batch": 1,
        "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION", "UNSET"),
        "tokenizer_revision": TOKENIZER_REVISION,
        "token_hash": token_hash,
        "wall_us": wall_us, "step_wall_us": step_wall_us,
        "finite": finite, "state_count": state_count,
        "final_state_sha256": state_hash.hexdigest(),
        "peak_memory_mb": peak_mb,
        "correctness_note": "finite + state_count only (paired comparison by block index)",
    }


def subprocess_check() -> str:
    import subprocess
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=VALID_CONFIGS, required=True)
    ap.add_argument("--block", type=int, default=None)
    ap.add_argument("--arm", choices=("fused", "two_pass"), default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--root", type=Path, default=OUTDIR)
    ap.add_argument("--suffix", default="",
                    help="run-id suffix for remediation re-runs (e.g. r2); keeps output "
                         "namespace unique — original files are never overwritten")
    ap.add_argument("--plan", action="store_true",
                    help="pre-registered orchestrator: run a full paired block plan — "
                         "AB/BA seeded arm order, strictly serial, direct exit capture")
    ap.add_argument("--blocks", type=int, default=30, help="number of blocks in plan mode")
    ap.add_argument("--seed-base", type=int, default=2026112600)
    ap.add_argument("--log", type=Path, default=OUTDIR / "phase1_profile_rm.log",
                    help="append-only START/END log with pid + direct exit codes")
    args = ap.parse_args()

    # CA B4: suffix normalization MUST precede run_plan (log/filename pinning)
    if args.suffix and not args.suffix.startswith("_"):
        args.suffix = "_" + args.suffix

    if args.plan:
        run_plan(args)
        return

    if args.block is None or args.arm is None or args.seed is None:
        raise SystemExit("--block/--arm/--seed required unless --plan")
    args.root.mkdir(parents=True, exist_ok=True)
    dst = args.root / f"opt_t4_{args.config}_block{args.block}_{args.arm}{args.suffix}.json"
    claim = dst.with_suffix(".json.claim")
    # Exclusive claim: two concurrent twins of the same arm can never both pass (CA finding #2)
    try:
        fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        holder = _read_claim_pid(claim)
        if holder is None:
            raise SystemExit(
                f"STALE claim with UNREADABLE pid at {claim} — CA B5/NN-3: claim "
                f"content cannot be verified; manual recovery only: confirm no "
                f"t4_paired_blocks process is running (`Get-Process python`), then "
                f"delete this .claim manually and log an I-xx row in "
                f"T4_INCIDENT_LOG.md before rerun. No auto-delete.")
        if _pid_alive(holder):
            raise SystemExit(
                f"claim held by LIVE pid {holder}: {claim} — concurrent duplicate blocked")
        raise SystemExit(
            f"STALE claim (pid {holder} not alive) at {claim} — CA B5 recovery: "
            f"verify pid with `Get-Process -Id {holder}` (absent) then delete this .claim "
            f"file manually and log the event in T4_INCIDENT_LOG.md before rerun. "
            f"No auto-delete: pid-reuse races must be adjudicated by a human/auditor.")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        if dst.exists():
            raise SystemExit(f"refusing to overwrite {dst}")
        result = load_and_run(args.config, args.arm, args.block, args.seed,
                              suffix=args.suffix)
        # atomic publish: tmp + os.replace — partial bytes can never appear as dst
        # (CA B2: kills the partial-file recurrence vector of the I-06 class)
        tmp = dst.with_suffix(dst.suffix + ".partial")
        tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
        os.replace(tmp, dst)
    finally:
        try:
            claim.unlink()
        except OSError:
            pass
    print(json.dumps({
        "config": args.config, "block": args.block, "arm": args.arm,
        "step_wall_us": result["step_wall_us"],
        "finite": result["finite"], "state_count": result["state_count"],
        "peak_memory_mb": result["peak_memory_mb"],
    }, indent=2))


def run_plan(args) -> None:
    """Pre-registered paired-block plan runner (CA findings #5/#6, EA finding #2).

    - AB/BA order: per block, arm order = random.Random(seed_base + block).shuffle
      (pre-registered seed; order is a function of block index, not chosen post-hoc)
    - strictly serial: next arm starts only after previous child's exit was captured
    - exit captured directly: subprocess.run(returncode) — the value written to the
      log IS the OS-reported exit code, at the time, never backfilled
    - failure policy: transient (nonzero exit, OUTPUT ABSENT) => one retry with the
      same run identity; a failed attempt WITH output present => never retried,
      never auto-accepted — plan aborts for auditor adjudication (CA B7)
    Exit capture is Popen().returncode at run time (direct OS value, no backfill).
    """
    import subprocess
    args.root.mkdir(parents=True, exist_ok=True)
    # EA remediation #4: r2+ runs get their own append-only log (counts scoped per run-set)
    if args.log == OUTDIR / "phase1_profile_rm.log" and args.suffix:
        args.log = OUTDIR / f"phase1_profile_rm{args.suffix}.log"
    # CA B3: unique summary per invocation (timestamped) — A2->A3 extension runs and
    # abort-reruns must be able to write their own plan summary, never collide
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary_dst = (args.root /
                   f"opt_t4_plan_{args.config}{args.suffix}_{stamp}_log.json")
    if summary_dst.exists():
        raise SystemExit(f"refusing to overwrite {summary_dst}")
    env = dict(os.environ)
    env["TRITON_DEFAULT_FP_FUSION"] = "0"
    clock_start = _clock_sample()  # RM A10: clock sample at plan start too
    plan_rows = []
    aborted = False
    for block in range(args.blocks):
        seed = args.seed_base + block
        order = ["fused", "two_pass"]
        random.Random(seed).shuffle(order)  # AB/BA by seeded shuffle
        for arm in order:
            dst = (args.root /
                   f"opt_t4_{args.config}_block{block}_{arm}{args.suffix}.json")
            if dst.exists():
                # CA B2: skip_exists must VALIDATE, never swallow a partial/corrupt file
                valid = _json_ok(dst)
                plan_rows.append({"block": block, "arm": arm,
                                  "order": order.index(arm),
                                  "action": "skip_exists" if valid
                                  else "skip_exists_INVALID_ABORT",
                                  "exit": None})
                if not valid:
                    aborted = True  # partial/corrupt survivor -> hard stop, no silent accept
                    break
                continue
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
                   "--config", args.config, "--block", str(block), "--arm", arm,
                   "--seed", str(seed), "--root", str(args.root),
                   "--suffix", args.suffix]
            attempts = []
            stderr_tails = []
            exit_code = None
            for attempt in range(2):
                if attempt > 0 and dst.exists():
                    # CA B4/C4: atomic publish means a written dst implies a completed
                    # run — never retry into "refusing to overwrite"; break to adjudicate
                    break
                started = datetime.now(timezone.utc).isoformat()
                # EA remediation #1: real child pid (Popen, not run) in START
                proc = subprocess.Popen(cmd, env=env,
                                        stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True)
                _log(args.log, f"START t4plan {args.config} block{block} {arm} "
                               f"pid={proc.pid} attempt={attempt + 1} order={order} {started}")
                out, err = proc.communicate()
                exit_code = proc.returncode  # direct OS capture, at run time
                ended = datetime.now(timezone.utc).isoformat()
                # EA remediation #3: child stderr tail (claim-conflict / assert / overwrite
                # reason) must be auditable — logged and carried into the plan summary
                tail = (err or "").strip()[-800:]
                stderr_tails.append(tail)
                _log(args.log, f"END t4plan {args.config} block{block} {arm} "
                               f"pid={proc.pid} exit={exit_code} attempt={attempt + 1} {ended}")
                if tail:
                    _log(args.log, f"ERRTAIL t4plan {args.config} block{block} {arm} "
                                   f"attempt={attempt + 1} :: {tail}")
                attempts.append(exit_code)
                if exit_code == 0:
                    break
            # adjudication (CA B7): a nonzero exit with output present is NOT retried
            # and NOT auto-accepted — it aborts the plan for auditor decision
            exists = dst.exists()
            valid = _json_ok(dst) if exists else False
            if exit_code == 0 and exists and valid:
                action, ok = "ran", True
            elif exists:
                action, ok = (f"failed_output_present_"
                              f"{'valid' if valid else 'INVALID'}"), False
            else:
                action, ok = "failed", False
            plan_rows.append({"block": block, "arm": arm,
                              "order": order.index(arm),
                              "attempts": attempts, "exit": exit_code,
                              "output_present": exists,
                              "output_valid": valid,
                              "stderr_tail": stderr_tails[-1] if not ok else "",
                              "action": action})
            if not ok:
                aborted = True
                break
        if aborted:
            break
    # EA remediation #1: reconciliation — dangling START detection within THIS log file
    recon = _reconcile(args.log)
    # RM remediation #6 (A10): clock record-or-disclose, sampled at plan end
    clock_end = _clock_sample()
    clock_samples = {"start": clock_start, "end": clock_end}
    # NN-6: SM-clock drift computed here (start vs end, first sample line)
    drift = None
    try:
        sm0 = float(str(clock_start[0]).split(",")[0])
        sm1 = float(str(clock_end[0]).split(",")[0])
        drift = {"start_sm_mhz": sm0, "end_sm_mhz": sm1,
                 "drift_pct": round(abs(sm1 - sm0) / sm0 * 100, 2) if sm0 else None,
                 "rule": ">10% -> disclose clock drift in final report"}
    except Exception:
        drift = {"note": "clock drift not computable (unavailable or non-numeric)"}
    # NN-1: .partial residue scan (crash survivors) — reported, never auto-deleted
    partials = sorted(p.name for p in args.root.glob(f"opt_t4_{args.config}_block*"
                                                     f"{args.suffix}.json.partial"))
    summary = {"schema_version": "t4_plan_run_v1",
               "created_utc": datetime.now(timezone.utc).isoformat(),
               "config": args.config, "blocks_planned": args.blocks,
               "seed_base": args.seed_base,
               "suffix": args.suffix, "rows": plan_rows, "aborted": aborted,
               "log_file": str(args.log), "reconciliation": recon,
               "clock_samples": clock_samples, "clock_drift": drift,
               "partial_residue": partials}
    summary_dst.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"aborted": aborted,
                      "n_rows": len(plan_rows),
                      "n_failed": sum(1 for r in plan_rows
                                      if r["action"] != "ran" and r["action"] != "skip_exists"),
                      "summary": str(summary_dst),
                      "reconciliation": recon},
                     indent=2))
    if aborted or recon["unmatched_start"] or not recon["counts_equal"]:
        raise SystemExit(1)


def _clock_sample() -> "list[str] | str":
    """RM remediation #6 (A10): GPU clock/temp/power sample via nvidia-smi.
    Record-or-disclose (E14 r3 precedent): Windows desktop card cannot lock clocks."""
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        if out.returncode != 0:
            return f"unavailable(nvidia-smi exit={out.returncode})"
        return [x.strip() for x in out.stdout.strip().splitlines() if x.strip()]
    except Exception as exc:
        return f"unavailable({type(exc).__name__}: {exc})"


def _reconcile(log_path: Path) -> dict:
    """Post-run log reconciliation (EA remediation #1 + CA B1): START/END matched on
    (config, block, arm, ATTEMPT) — a dangling attempt-2 START can never be masked
    by attempt-1's END. Attempt token parsed position-independently (key= prefix)."""
    if not log_path.exists():
        return {"start": 0, "end": 0, "unmatched_start": [], "counts_equal": False}
    starts, ends = {}, {}

    def _field(parts: list[str], key: str) -> str:
        for p in parts:
            if p.startswith(key):
                return p
        return "?"

    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith(("START t4plan", "END t4plan")):
            continue
        parts = line.split()
        # START t4plan <cfg> <blockX> <arm> pid=? attempt=N ...
        # END   t4plan <cfg> <blockX> <arm> pid=? exit=E attempt=N ...
        key = (parts[2], parts[3], parts[4], _field(parts, "attempt="))
        if line.startswith("START"):
            starts[key] = line
        else:
            ends[key] = line
    unmatched = [v for k, v in starts.items() if k not in ends]
    orphan_ends = [v for k, v in ends.items() if k not in starts]
    # RECONCILE closure procedure (CA B1): plan exits nonzero whenever counts do not
    # match; operator must then adjudicate per T4_REMEDIATION_PLAN §A4 — locate the
    # dangling pid's outcome (process dead? output written? claim left?), append an
    # I-xx incident row, and either (a) quarantine the orphan output as exploratory
    # or (b) delete a verified-stale claim and re-run via --plan (skip_exists resumes).
    # The plan summary carries this block verbatim as the machine-checkable receipt.
    return {"start": len(starts), "end": len(ends),
            "unmatched_start": unmatched, "orphan_end": orphan_ends,
            "counts_equal": len(starts) == len(ends) and not unmatched}


def _json_ok(path: Path) -> bool:
    """CA B2: structural validation for skip_exists (partial/corrupt never accepted)."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return (isinstance(d, dict) and d.get("finite") is True
                and d.get("state_count") == 24)
    except Exception:
        return False


def _read_claim_pid(claim: Path) -> int | None:
    try:
        return int(claim.read_text(encoding="utf-8").strip())
    except Exception:
        return None


def _pid_alive(pid: int) -> bool:
    """Best-effort liveness (Windows): OpenProcess query, no signal delivery."""
    if pid is None or pid <= 0:
        return False
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if h:
            k32.CloseHandle(h)
            return True
        return False
    except Exception:
        return None  # unknown -> treat as possibly alive (conservative)


def _log(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
