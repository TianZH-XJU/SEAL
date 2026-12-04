"""G5 pluggable-method probe (paired protocol v2, G5_PLUGGABLE_PLAN.md).

Pre-registered protocol (Plan Auditor C2 fix — paired, not single-shot):
  - per candidate: >=10 pairs; each pair = baseline run + candidate run as two
    fresh processes, arm order = seeded AB/BA shuffle (random.Random(seed_base+pair))
  - primary metric: paired log(candidate/baseline) step-wall ratio; bootstrap 95%
    CI on the mean log ratio (10,000 resamples, seed 20261130, percentile)
  - verdict: CI(1 - ratio) lower bound >= 10% -> PLUGGABLE_GAIN_CONFIRMED;
    point estimate 5-10% -> MARGINAL; CI contains 0 or point < 5% -> NO_EFFECT
  - guardrails: finite + state_count=24 + rel_logits vs the paired baseline
    <= 5% (P1/P3: <= 1%); env recorded per run: fp_fusion + tf32 precision

Methods:
  baseline  : frozen fused decode path (no transform)
  compile   : torch.compile(decode_step, mode="reduce-overhead")   [P1]
  tf32      : torch.set_float32_matmul_precision("high")           [P3]
  graph     : CUDA Graph capture of decode_step                    [P2]
              (attempted honestly; capture-invalid => recorded infeasible)

CLI:
  TRITON_DEFAULT_FP_FUSION=0 python scripts/pluggable_probe.py --plan --method compile --pairs 10
  python scripts/pluggable_probe.py --analyze --method compile --pairs 10
  (the run child is `--pair i --method m | baseline`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
SCHEMA = "opt_p_pluggable_v1"
WARMUP_STEPS = 4
PROFILE_STEPS = 16
LENGTH = 128
SEED_BASE = 202611300   # G5 plan: pairing seed = 202611300 + pair_idx (CA F11)
BOOTSTRAP_SEED = 20261130  # plan: bootstrap resample seed (distinct from pairing seed)
BOOTSTRAP_REPS = 10_000
GAIN_CONFIRM = 0.10
GAIN_MARGINAL = 0.05
REL_LOGITS_LIMIT = {"compile": 1.0, "tf32": 1.0, "baseline": 5.0, "graph": 5.0}
METHODS = ("baseline", "compile", "tf32", "graph")

for p in (AUTHOR, CUTE, MODELS, FLA):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _assert_env() -> None:
    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise RuntimeError("TRITON_DEFAULT_FP_FUSION must be explicitly 0")


def _hash_tensor(t) -> str:
    import io
    import torch
    buf = io.BytesIO()
    torch.save(t.detach().cpu().contiguous(), buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def _json_ok(path: Path) -> bool:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(d, dict) and d.get("finite") is True and d.get("state_count") == 24
    except Exception:
        return False


def load_model():
    import torch
    import model as author_model
    from triadic_gdn_decode import install, reset_states, set_mode
    from safetensors.torch import load_file
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    gpt = author_model.GPT(author_model.GPTConfig(**cfg))
    gpt.load_state_dict(load_file(str(CKPT), device="cpu"), strict=True)
    gpt = gpt.to(torch.bfloat16).to("cuda").eval()
    install(author_model, gpt)
    reset_states()
    set_mode("fused")   # baseline = fused L128 (G5 pre-registration)
    return gpt, cfg


def run_window(method: str, pair: int, seed: int) -> dict:
    import torch
    _assert_env()
    if method not in METHODS:
        raise ValueError(method)
    gpt, cfg = load_model()
    tf32_request = None
    graph_infeasible = None
    if method == "tf32":
        tf32_request = "high"
        torch.set_float32_matmul_precision(tf32_request)
    elif method == "compile":
        gpt.decode_step = torch.compile(gpt.decode_step, mode="reduce-overhead")
    elif method == "graph":
        # P2 (CA F6/F7): capture is legal only if the bridge updates state IN PLACE.
        # Probe the real bridge state entries; if rebinding is detected, P2 is
        # reported infeasible with evidence — never timed as if it were the candidate.
        rebinds, reason = _state_tensors_rebind(gpt)
        if rebinds:
            return _infeasible_payload(method, pair, seed, reason, tf32_request)
        # in-place path: attempt an actual one-step capture + replay check
        import torch as _t
        _t.manual_seed(seed)
        prompt = _t.randint(0, cfg["vocab_size"], (1, LENGTH), device="cuda")
        static_token = _t.zeros(1, 1, dtype=_t.long, device="cuda")
        gpt._hidden(prompt, None, None, None)
        gpt.decode_step(static_token)
        _t.cuda.synchronize()
        try:
            g = _t.cuda.CUDAGraph()
            with _t.cuda.graph(g):
                gpt.decode_step(static_token)
            _t.cuda.synchronize()
            g.replay()
            _t.cuda.synchronize()
        except Exception as exc:
            return _infeasible_payload(
                method, pair, seed,
                f"capture_infeasible: {type(exc).__name__}: {str(exc)[:160]}",
                tf32_request)
        return _infeasible_payload(
            method, pair, seed,
            "capture_attempted_replay_ok_but_semantics_unverified: replay cannot be "
            "algebraically verified against eager state update in this harness; "
            "reported infeasible per G5 plan §2 (no timing claimed)",
            tf32_request)
    tf32_effective = torch.get_float32_matmul_precision()
    torch.manual_seed(seed)
    prompt = torch.randint(0, cfg["vocab_size"], (1, LENGTH), device="cuda")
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
        peak_mb = torch.cuda.max_memory_allocated() / 2**20
        final_logits_list = (final_logits[0, -1].float().cpu().tolist()
                             if final_logits is not None else None)
    return {
        "schema_version": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": f"g5_{method}_pair{pair}",
        "method": method, "pair": pair, "seed": seed,
        "length": LENGTH, "steps": PROFILE_STEPS,
        "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION", "UNSET"),
        "tf32_precision": tf32_effective,
        "tf32_requested": tf32_request,
        "token_hash": token_hash,
        "wall_us": wall_us, "step_wall_us": step_wall_us,
        "finite": finite, "state_count": state_count,
        "peak_memory_mb": peak_mb,
        "graph_status": None,
        "method_valid": True,
        "final_logits_last_position": final_logits_list,
        "correctness_note": "finite + state_count + rel_logits vs paired baseline",
    }


def _state_tensors_rebind(gpt) -> tuple[bool, str]:
    """CA F7: CUDA Graph capture is legal only if decode_step updates the state
    tensors IN PLACE. The bridge stores state in triadic_gdn_decode._STATE and
    rebinds entries (`st["S"] = S.detach()`); this probe prefillss a real prompt
    (populating _STATE) and compares object identity of the actual state entries
    across one decode step — no snapshots/clones involved."""
    import torch
    import triadic_gdn_decode as bridge
    torch.manual_seed(20261201)
    prompt = torch.randint(0, 32000, (1, 32), device="cuda")
    gpt._hidden(prompt, None, None, None)   # real prefill -> _STATE populated
    state = getattr(bridge, "_STATE", None)
    if not state:
        return True, "no state after prefill (cannot establish capture legality)"
    before = {mid: (id(rec["S"]), id(rec["conv_hist"]))
              for mid, rec in state.items()}
    tok = torch.zeros(1, 1, dtype=torch.long, device="cuda")
    gpt.decode_step(tok)
    after = {mid: (id(rec["S"]), id(rec["conv_hist"]))
             for mid, rec in state.items()}
    changed = [mid for mid in before if before[mid] != after.get(mid)]
    if changed:
        return True, (f"rebind detected on {len(changed)}/{len(before)} layers: "
                      f"decode_step replaces S/conv_hist tensor objects "
                      f"(Python-level rebinding makes CUDA Graph replay illegal)")
    return False, "in-place state updates detected (capture legality not excluded)"


def _infeasible_payload(method: str, pair: int, seed: int, reason: str,
                        tf32_request) -> dict:
    """CA F6: an infeasible P2 attempt is recorded as such — no timing, no fake gain."""
    import torch
    return {
        "schema_version": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": f"g5_{method}_pair{pair}",
        "method": method, "pair": pair, "seed": seed,
        "length": LENGTH, "steps": PROFILE_STEPS,
        "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION", "UNSET"),
        "tf32_precision": torch.get_float32_matmul_precision(),
        "tf32_requested": tf32_request,
        "token_hash": None,
        "wall_us": None, "step_wall_us": None,
        "finite": None, "state_count": None,
        "peak_memory_mb": None,
        "graph_status": reason,
        "method_valid": False,
        "final_logits_last_position": None,
        "correctness_note": "method reported infeasible per G5 plan §2 (no timing)",
    }


# --------------------------------------------------------------------------------------
# analysis (pure CPU)
# --------------------------------------------------------------------------------------

def rel_logits(cand: list[float], base: list[float]) -> float:
    """||cand-base||_2 / ||base||_2 on the last-position logits."""
    if not cand or not base or len(cand) != len(base):
        raise ValueError("logits vectors missing or misaligned")
    num = math.sqrt(sum((a - b) ** 2 for a, b in zip(cand, base)))
    den = math.sqrt(sum(b * b for b in base)) or 1e-12
    return num / den


def classify_pluggable_outcome(ci_gain_lo: float, ci_gain_hi: float,
                               point_gain: float) -> str:
    """Pure function, three-branch pre-registered verdict (G5 plan §2, CA F4):
    - GAIN_CONFIRMED: CI lower bound of gain >= +10% (speedup CI upper <= -10%)
    - MARGINAL: point 5-10% AND CI excludes 0
    - NO_EFFECT: CI contains 0, or point < 5%
    """
    if ci_gain_lo >= GAIN_CONFIRM:
        return "PLUGGABLE_GAIN_CONFIRMED"
    if ci_gain_lo <= 0.0:
        return "NO_EFFECT"                 # CI contains 0 -> NO_EFFECT (plan §2)
    if point_gain >= GAIN_MARGINAL:
        return "MARGINAL"
    return "NO_EFFECT"


def _bootstrap_ci(vals: list[float], n_rep: int = BOOTSTRAP_REPS,
                  seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    if not vals:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_rep):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * n_rep)], means[min(int(0.975 * n_rep), n_rep - 1)]


def analyze(method: str, pairs: int, root: Path) -> dict:
    rows = []
    guardrail_failed = False
    for i in range(pairs):
        # CA F2: baseline filename embeds the candidate method — each candidate has
        # its OWN paired baseline set (never shared across P1/P2/P3).
        fp = root / f"opt_p_baseline_{method}_pair{i}.json"
        cp = root / f"opt_p_{method}_pair{i}.json"
        if not (fp.exists() and cp.exists()):
            raise SystemExit(f"missing pair {i}: {fp.exists()=} {cp.exists()=}")
        b = json.loads(fp.read_text(encoding="utf-8"))
        c = json.loads(cp.read_text(encoding="utf-8"))
        if c.get("method_valid") is False:
            rows.append({"pair": i, "method_valid": False,
                         "graph_status": c.get("graph_status"),
                         "guardrail_fail": ["method_infeasible"]})
            guardrail_failed = True
            continue
        reasons = []
        if not (b.get("finite") and c.get("finite")):
            reasons.append("nonfinite")
        if b.get("state_count") != 24 or c.get("state_count") != 24:
            reasons.append("state_count")
        if b.get("token_hash") != c.get("token_hash"):
            reasons.append("token_hash_mismatch")  # CA F8
        rel = None
        if b.get("final_logits_last_position") and c.get("final_logits_last_position"):
            rel = rel_logits(c["final_logits_last_position"],
                             b["final_logits_last_position"])
            if rel * 100.0 > REL_LOGITS_LIMIT.get(method, 5.0):
                reasons.append(f"rel_logits {rel * 100:.3f}% > {REL_LOGITS_LIMIT[method]}%")
        log_ratio = math.log(c["step_wall_us"] / b["step_wall_us"])
        rows.append({"pair": i, "baseline_us": b["step_wall_us"],
                     "cand_us": c["step_wall_us"],
                     "ratio": math.exp(log_ratio), "log_ratio": log_ratio,
                     "gain": 1.0 - math.exp(log_ratio),
                     "rel_logits": rel, "guardrail_fail": reasons,
                     "graph_status": c.get("graph_status")})
        if reasons:
            guardrail_failed = True
    # CA F5: ANY guardrail failure -> candidate FAILS, no CI/verdict credit.
    if guardrail_failed:
        return {"schema_version": "opt_p_pluggable_analysis_v1",
                "method": method, "pairs": pairs, "rows": rows,
                "verdict": "GUARDRAIL_FAIL" if method != "graph" else "P2_CAPTURE_INFEASIBLE",
                "note": "one or more pairs failed a pre-registered guardrail (or the "
                        "method was infeasible); no gain verdict is computed"}
    valid = rows
    lo_log, hi_log = _bootstrap_ci([r["log_ratio"] for r in valid])
    point = 1.0 - math.exp(sum(r["log_ratio"] for r in valid) / len(valid))
    # gain CI = [1 - exp(hi), 1 - exp(lo)]
    ci_gain = [1.0 - math.exp(hi_log), 1.0 - math.exp(lo_log)]
    verdict = classify_pluggable_outcome(ci_gain[0], ci_gain[1], point)
    # CA F9: env extraction without mixed-type sorting
    env_rows = []
    for m in ("baseline", method):
        p = root / (f"opt_p_baseline_{method}_pair0.json" if m == "baseline"
                    else f"opt_p_{method}_pair0.json")
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            env_rows.append({"arm": m,
                             "fp_fusion": d.get("fp_fusion"),
                             "tf32_precision": d.get("tf32_precision"),
                             "tf32_requested": d.get("tf32_requested")})
    return {"schema_version": "opt_p_pluggable_analysis_v1",
            "method": method, "pairs": pairs, "n_valid": len(valid),
            "point_gain": point, "ci95_gain": ci_gain,
            "verdict": verdict,
            "bootstrap": {"n_resamples": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED,
                          "method": "percentile", "unit": "pair"},
            "rows": rows,
            "guardrail_policy": {"rel_logits_limit_pct": REL_LOGITS_LIMIT.get(method, 5.0),
                                 "finite": True, "state_count": 24,
                                 "token_hash_pairing": True},
            "env": env_rows,
            "note": "paired A/step ratio per pair; NOT a speedup claim; "
                    "A/step reduction only; deterministic seeded AB/BA order"}


# --------------------------------------------------------------------------------------
# plan runner
# --------------------------------------------------------------------------------------

def _log(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _arm_filename(method: str, arm: str, pair: int) -> str:
    """CA F2: baseline files are per-candidate; candidate files per method."""
    if arm == "baseline":
        return f"opt_p_baseline_{method}_pair{pair}.json"
    return f"opt_p_{method}_pair{pair}.json"


def run_plan(method: str, pairs: int, root: Path, log_path: Path) -> None:
    import subprocess
    if pairs < 10:
        raise SystemExit("pre-registered protocol requires >= 10 pairs (CA F12)")
    env = dict(os.environ)
    env["TRITON_DEFAULT_FP_FUSION"] = "0"
    arms = ["baseline", method]
    rows = []
    aborted = False
    abort_reason = None
    for i in range(pairs):
        order = list(arms)
        random.Random(SEED_BASE + i).shuffle(order)  # AB/BA seeded per pair
        for arm in order:
            dst = root / _arm_filename(method, arm, i)
            if dst.exists():
                # CA F3: skip_exists must validate, never swallow a partial/corrupt file
                if _json_ok(dst) or (arm == method and _method_infeasible_ok(dst)):
                    rows.append({"pair": i, "arm": arm, "action": "skip_exists"})
                    continue
                rows.append({"pair": i, "arm": arm,
                             "action": "skip_exists_INVALID_ABORT"})
                aborted, abort_reason = True, f"invalid existing file {dst.name}"
                break
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
                   "--run", "--method", arm, "--pair", str(i),
                   "--seed", str(SEED_BASE + i), "--root", str(root)]
            if arm == "baseline":
                cmd += ["--candidate", method]
            # CA F3: O_EXCL claim per (method, arm, pair) kills duplicate launches
            claim = dst.with_suffix(".json.claim")
            try:
                fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                holder = claim.read_text(encoding="utf-8").strip() if claim.exists() else "?"
                rows.append({"pair": i, "arm": arm, "action": "claim_conflict",
                             "claim_pid": holder})
                aborted, abort_reason = True, f"claim conflict on {claim.name} (pid {holder})"
                break
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            try:
                started = datetime.now(timezone.utc).isoformat()
                proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True)
                _log(log_path, f"START g5 {method} pair{i} arm={arm} pid={proc.pid} "
                               f"order={order} {started}")
                _, err = proc.communicate()
                exit_code = proc.returncode
                ended = datetime.now(timezone.utc).isoformat()
                _log(log_path, f"END g5 {method} pair{i} arm={arm} pid={proc.pid} "
                               f"exit={exit_code} {ended}")
                tail = (err or "").strip()[-600:]
                if tail:
                    _log(log_path, f"ERRTAIL g5 {method} pair{i} arm={arm} :: {tail}")
            finally:
                try:
                    claim.unlink()
                except OSError:
                    pass
            ok = exit_code == 0 and (_json_ok(dst) or
                                     (arm == method and _method_infeasible_ok(dst)))
            rows.append({"pair": i, "arm": arm, "exit": exit_code, "action":
                         "ran" if ok else "failed", "stderr_tail": tail})
            if not ok:
                aborted, abort_reason = True, f"run failed: exit={exit_code} {dst.name}"
                break
        if aborted:
            break
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary = {"schema_version": "opt_p_plan_v1", "method": method, "pairs": pairs,
               "rows": rows, "aborted": aborted, "abort_reason": abort_reason,
               "log_file": str(log_path)}
    (root / f"opt_p_plan_{method}_{stamp}_log.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"aborted": aborted, "abort_reason": abort_reason,
                      "n_rows": len(rows)}, indent=2))
    if aborted:
        raise SystemExit(1)


def _method_infeasible_ok(path: Path) -> bool:
    """Graph/P2 infeasible payloads are valid outcomes (no timing, method_valid=False)."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d.get("method_valid") is False and bool(d.get("graph_status"))
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="run one arm of one pair")
    ap.add_argument("--plan", action="store_true", help="run the full paired plan")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--candidate", choices=("compile", "tf32", "graph"), default=None,
                    help="baseline runs: which candidate's paired baseline this is (CA F2)")
    ap.add_argument("--pair", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--root", type=Path, default=OUTDIR)
    ap.add_argument("--log", type=Path, default=OUTDIR / "phase1_profile_g5.log")
    args = ap.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.run:
        if args.pair is None or args.seed is None:
            raise SystemExit("--run needs --pair --seed")
        method = "baseline" if args.method == "baseline" else args.method
        result = run_window(method, args.pair, args.seed)
        if method == "baseline":
            if not args.candidate:
                raise SystemExit("baseline runs require --candidate <method> (CA F2)")
            dst = args.root / f"opt_p_baseline_{args.candidate}_pair{args.pair}.json"
        else:
            dst = args.root / f"opt_p_{method}_pair{args.pair}.json"
        if dst.exists():
            raise SystemExit(f"refusing to overwrite {dst}")
        tmp = dst.with_suffix(".json.partial")
        tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
        os.replace(tmp, dst)
        print(json.dumps({"method": method, "pair": args.pair,
                          "step_wall_us": result["step_wall_us"], "finite": result["finite"],
                          "state_count": result["state_count"],
                          "graph_status": result.get("graph_status")}, indent=2))
        return
    if args.plan:
        if args.method == "baseline":
            raise SystemExit("--plan needs a candidate method (compile|tf32|graph)")
        if args.pairs < 10:
            raise SystemExit("pre-registered protocol requires >= 10 pairs (CA F12)")
        run_plan(args.method, args.pairs, args.root, args.log)
        return
    if args.analyze:
        if args.pairs < 10:
            raise SystemExit("pre-registered protocol requires >= 10 pairs (CA F12)")
        out = analyze(args.method, args.pairs, args.root)
        dst = args.root / f"opt_p_{args.method}_analysis.json"
        if dst.exists():
            raise SystemExit(f"refusing to overwrite {dst}")
        dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))
        return
    raise SystemExit("choose --run | --plan | --analyze")


if __name__ == "__main__":
    main()
