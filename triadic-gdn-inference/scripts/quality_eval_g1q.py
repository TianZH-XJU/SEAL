"""G1-Q quality sub-study (LAMBADA on GDN 340M) — pre-registered in G1Q_QUALITY_PLAN.md v1.1.

Subcommands (each refuses overwrite of its outputs):
  --nll-gate       official-side WikiText-2 NLL (1024 x 8 segments) -> opt_g1q_nll_gate.json
                   gate: NLL > 9.5 => matrix MUST abort (floor, model unjudgeable)
  --make-samples   generate the stratified LAMBADA subset ONCE (seed 20261201, n=300)
                   -> opt_g1q_samples.json (ids + per-sample sha; children reuse byte-identical)
  --run --mode M   evaluate one mode over the sample file -> opt_g1q_lambada_M[_smoke].json
                   M in fused | two_pass | official (official = FLA fused_recurrent path)
  --summarize C R  paired bootstrap + four-branch verdict via quality_eval.summarize_runs

Shim mapping (CA PASS'd spec): both GDN340MSession and FLAReferenceSession expose
prefill()/decode_one(); _eval_lambada_one expects gpt(x)[0] + gpt.decode_step(t).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # D:\experiment-tzh
PROJ = ROOT / "triadic-gdn-inference"
for p in (HERE, PROJ / "src" / "models",
          PROJ / "third_party" / "TriadicLinearAttention",
          PROJ / "third_party" / "cute-triadic-gdn",
          PROJ / "third_party" / "flash-linear-attention"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
OUTDIR = PROJ / "results" / "end_to_end"
SAMPLES = OUTDIR / "opt_g1q_samples.json"
NLL_GATE = OUTDIR / "opt_g1q_nll_gate.json"
MODES = ("fused", "two_pass", "official")
NLL_ABORT = 9.5
N_SEED, N_SAMPLES = 20261201, 300


def _assert_env() -> None:
    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise RuntimeError("TRITON_DEFAULT_FP_FUSION must be explicitly 0")


def _refuse(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


class SessionShim:
    """Adapter over GDN340MSession / FLAReferenceSession for quality_eval helpers."""

    def __init__(self, session):
        self.s = session

    def __call__(self, x):
        out = self.s.prefill(x)
        # _eval_lambada_one indexes gpt(x)[0, -1] -> last-position logits [1, T, V]
        return out["logits"], None

    def decode_step(self, tok):
        t = int(tok.reshape(-1)[0].item())
        return self.s.decode_one(t)["logits"]


def load_side(mode: str):
    import gdn340m_adapter as A
    if mode == "official":
        sess = A.load_fla_reference(PROJ / "checkpoints" / "gdn340m",
                                    device="cuda", attn_mode="fused_recurrent")
    else:
        gpt, _cfg = A.load_gdn340m(PROJ / "checkpoints" / "gdn340m")
        sess = A.GDN340MSession(gpt, device="cuda", decode_mode=mode)
    return SessionShim(sess)


def cmd_nll_gate(args) -> int:
    """Official-side WikiText-2 NLL (pre-registered gate)."""
    _assert_env()
    _refuse(NLL_GATE)
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(PROJ / "checkpoints" / "tokenizer"),
                                        use_fast=True)
    df = pd.read_parquet(PROJ / "data" / "wikitext2" / "validation-00000-of-00001.parquet")
    text = "\n\n".join(df["text"].tolist())
    ids = tok.encode(text, add_special_tokens=False)
    segs, ces = [], []
    import gdn340m_adapter as A
    sess = A.load_fla_reference(PROJ / "checkpoints" / "gdn340m",
                                device="cuda", attn_mode="fused_recurrent")
    torch.manual_seed(7)
    for s in range(8):
        seg = ids[s * 1024:(s + 1) * 1024]
        if len(seg) < 64:
            break
        x = torch.tensor([seg[:-1]], device="cuda", dtype=torch.long)
        logits = sess.prefill(x)["logits"][0]          # [T-1, V]
        ce = F.cross_entropy(logits.float(),
                             torch.tensor(seg[1:], device="cuda"))
        segs.append(s)
        ces.append(float(ce))
    nll = sum(ces) / len(ces)
    verdict = "ABORT_FLOOR" if nll > NLL_ABORT else "PASS"
    payload = {
        "schema_version": "g1q_nll_gate_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "side": "official_fused_recurrent",
        "dataset": "wikitext2-validation", "segments": len(segs),
        "seg_len": 1024, "per_segment_ce": ces, "mean_nll": nll,
        "threshold": NLL_ABORT, "verdict": verdict,
        "rule": f"mean NLL > {NLL_ABORT} => matrix aborted (floor, model unjudgeable)",
        "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION"),
    }
    NLL_GATE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


def cmd_make_samples(args) -> int:
    """Generate the stratified LAMBADA subset ONCE (CA condition ③)."""
    _refuse(SAMPLES)
    import sys as _sys
    _sys.path.insert(0, str(HERE))
    from quality_eval import lambada_last_word_tokens, sample_indices
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(PROJ / "checkpoints" / "tokenizer"),
                                        use_fast=True)
    import hashlib
    rows = []
    with open(PROJ / "data" / "quality" / "lambada_openai.jsonl", encoding="utf-8") as f:
        passages = [json.loads(l)["text"] for l in f if l.strip()]
    idxs = sample_indices(len(passages), N_SAMPLES, N_SEED)
    for i in idxs:
        ctx, tgt = lambada_last_word_tokens(passages[i], tok)
        if not ctx or not tgt:
            continue
        sha = hashlib.sha256(
            (",".join(map(str, ctx)) + "|" + ",".join(map(str, tgt))).encode()
        ).hexdigest()
        rows.append({"index": i, "ctx_ids": ctx, "tgt_ids": tgt,
                     "input_ids_sha256": sha})
    payload = {
        "schema_version": "g1q_samples_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": N_SEED, "n_requested": N_SAMPLES, "n_valid": len(rows),
        "generator": "sample_indices(5153, 300, 20261201) + lambada_last_word_tokens",
        "reuse": ("generated once; all three modes consume these ids byte-identically; "
                  "summarize asserts per-sample sha equality"),
        "samples": rows,
    }
    SAMPLES.write_text(json.dumps(payload), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("n_requested", "n_valid", "seed")},
                     indent=2))
    return 0


def cmd_run(args) -> int:
    _assert_env()
    if not SAMPLES.exists():
        raise SystemExit(f"missing {SAMPLES} — run --make-samples first")
    gate = json.loads(NLL_GATE.read_text(encoding="utf-8")) if NLL_GATE.exists() else None
    if gate is None:
        raise SystemExit("missing NLL gate result — run --nll-gate first")
    if gate["verdict"] != "PASS":
        raise SystemExit(f"NLL gate {gate['verdict']} — matrix aborted per plan")
    import torch
    from quality_eval import _eval_lambada_one

    stem = f"opt_g1q_lambada_{args.mode}" + ("_smoke" if args.smoke else "")
    dst = OUTDIR / f"{stem}.json"
    _refuse(dst)

    data = json.loads(SAMPLES.read_text(encoding="utf-8"))
    rows = data["samples"][: (5 if args.smoke else len(data["samples"]))]
    shim = load_side(args.mode)
    records = []
    hits = first_hits = 0
    t0 = datetime.now(timezone.utc)
    for r in rows:
        out = _eval_lambada_one(shim, None, None, r["ctx_ids"], r["tgt_ids"])
        if not out.get("valid"):
            continue
        records.append({"index": r["index"], "exact_match": bool(out["exact_match"]),
                        "first_token_match": bool(out["first_token_match"]),
                        "input_ids_sha256": r["input_ids_sha256"]})
        hits += int(bool(out["exact_match"]))
        first_hits += int(bool(out["first_token_match"]))
    n = len(records)
    import torch as _t
    payload = {
        "mode": args.mode, "task": "lambada", "length": None,
        "study": "G1Q", "n_valid": n,
        "exact_match_acc": hits / n if n else 0.0,
        "first_token_acc": first_hits / n if n else 0.0,
        "records": records,
        "memory_peak_mb": _t.cuda.max_memory_allocated() / 2**20,
        "wall_minutes": (datetime.now(timezone.utc) - t0).total_seconds() / 60.0,
        "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION"),
        "note": ("G1Q controlled check on GDN 340M; reference side = official FLA "
                 "fused_recurrent path (path-level contrast, distinct from G3); "
                 "sample file " + SAMPLES.name + " reused byte-identically"),
    }
    tmp = dst.with_suffix(".json.partial")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, dst)
    print(json.dumps({k: payload[k] for k in
                      ("mode", "n_valid", "exact_match_acc", "first_token_acc",
                       "memory_peak_mb", "wall_minutes")}, indent=2))
    return 0


def cmd_summarize(args) -> int:
    sys.path.insert(0, str(HERE))
    from quality_eval import summarize_runs
    cand, ref = Path(args.cand), Path(args.ref)
    for p in (cand, ref):
        if not p.exists():
            print(f"FATAL: missing {p}", file=sys.stderr)
            sys.exit(3)
    out = summarize_runs(cand, ref)
    dst = args.out or OUTDIR / f"opt_g1q_{Path(args.cand).stem}_vs_ref_summary.json"
    _refuse(dst)
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nll-gate", action="store_true")
    ap.add_argument("--make-samples", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--mode", choices=MODES, default="fused")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize", nargs=2, metavar=("CAND", "REF"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    n = sum(bool(x) for x in (args.nll_gate, args.make_samples, args.run,
                               args.summarize))
    if n != 1:
        ap.error("choose exactly one of --nll-gate / --make-samples / --run / --summarize")
    if args.nll_gate:
        return cmd_nll_gate(args)
    if args.make_samples:
        return cmd_make_samples(args)
    if args.run:
        return cmd_run(args)
    return cmd_summarize(args)


if __name__ == "__main__":
    raise SystemExit(main())
