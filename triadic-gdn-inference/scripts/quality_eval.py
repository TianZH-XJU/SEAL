"""Phase 1 G3 quality-preservation evaluation (CPU/GPU, five-role gated).

Windows-only standalone. For each of fused/two_pass/reference modes:
  - LAMBADA: teacher-forced full-passage, last-word (multi-token) exact match
  - RULER S-NIAH 1/2/3: short-context (1K/2K/4K) needle retrieval EM

Read-only on model math. Does not modify checkpoints/kernels/state semantics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT / "triadic-gdn-inference" / "third_party" / "TriadicLinearAttention"
MODELS = ROOT / "triadic-gdn-inference" / "src" / "models"
FLA = ROOT / "triadic-gdn-inference" / "third_party" / "flash-linear-attention"
CUTE = ROOT / "triadic-gdn-inference" / "third_party" / "cute-triadic-gdn"
CKPT = ROOT / "triadic-gdn-inference" / "checkpoints" / "original" / "model.safetensors"
CFG = CKPT.parent / "config.json"
OUTDIR = ROOT / "triadic-gdn-inference" / "results" / "end_to_end"
TOKENIZER_REVISION = "d02ad6cb9dd2c2296a6332199fa2fdca5938fef0"
MODES = ("fused", "two_pass", "reference")
# LAMBADA: canonical evaluation = last-word exact match (multi-token aware)
# RULER S-NIAH short-context: 1K/2K/4K, 50 samples per (task, length) per mode

for p in (AUTHOR, MODELS, FLA, CUTE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def load_model(mode: str):
    import model as author_model
    from triadic_gdn_decode import install, reset_states, set_mode
    from safetensors.torch import load_file
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise RuntimeError("TRITON_DEFAULT_FP_FUSION must be explicitly 0")
    gpt = author_model.GPT(author_model.GPTConfig(**cfg))
    gpt.load_state_dict(load_file(str(CKPT), device="cpu"), strict=True)
    gpt = gpt.to(torch.bfloat16).to("cuda").eval()
    install(author_model, gpt)
    reset_states()
    set_mode(mode)
    return gpt, cfg


def classify_quality_outcome(ci_lower: float, ci_upper: float, margin: float = 5.0) -> str:
    """Pure function: four-branch pre-registered outcome (CA G3 v2 mandatory §3.1)."""
    if ci_lower > 0:
        return "QUALITY_IMPROVEMENT_FLAGGED"   # CI entirely positive -> fused better
    if ci_lower < -margin:
        return "QUALITY_REGRESSION_FLAGGED"    # CI lower below -margin -> fused worse
    if ci_lower <= 0 <= ci_upper:
        return "QUALITY_PARITY_WITHIN_CI"      # CI contains 0 -> no measurable difference
    return "QUALITY_INCONCLUSIVE"              # remainder (e.g. CI entirely negative but not below -margin)


def sample_indices(n_total: int, n_sample: int, seed: int) -> list[int]:
    """Pure function: deterministic stratified-ish sampling without replacement."""
    import random
    rng = random.Random(seed)
    pool = list(range(n_total))
    rng.shuffle(pool)
    return sorted(pool[:n_sample])


def bootstrap_ci_diff(cand: list[float], ref: list[float], n_resamples: int = 10000,
                      seed: int = 20261130, strata: list[str] | None = None) -> tuple[float, float]:
    """Pure function: paired passage-level percentile bootstrap of (cand - ref)
    mean difference in percentage points. `strata` (optional, same length as
    cand/ref) enables stratified resampling keyed e.g. by 'LAMBADA'/'RULER:1024'.
    Pre-registered: >=10,000 resamples, seed=20261130, percentile method."""
    import random as _random
    assert len(cand) == len(ref) and len(cand) > 0, "paired lists required"
    diffs = [(c - r) * 100.0 for c, r in zip(cand, ref)]
    n = len(diffs)
    rng = _random.Random(seed)
    if strata is None:
        groups = [list(range(n))]
    else:
        assert len(strata) == n
        buckets: dict[str, list[int]] = {}
        for i, s in enumerate(strata):
            buckets.setdefault(s, []).append(i)
        groups = list(buckets.values())
    means = []
    for _ in range(n_resamples):
        total = 0.0
        cnt = 0
        for g in groups:
            k = len(g)
            for _ in range(k):
                total += diffs[g[rng.randrange(k)]]
                cnt += 1
        means.append(total / cnt)
    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[min(int(0.975 * n_resamples), n_resamples - 1)]
    return lo, hi


def lambada_last_word_tokens(text: str, tokenizer) -> tuple[list[int], list[int]]:
    """Pure function: split passage into context (all but last word) + target (last word tokens).
    Returns (context_ids, target_ids). Empty target if text has <2 words.

    Plan Auditor G3 fix #2: the target word must be tokenized WITH its leading space
    (as it appears in context). Encoding the bare word yields tokens the model can
    never emit after a word boundary ("foo" vs " foo" -> different first token)."""
    words = text.strip().split()
    if len(words) < 2:
        return [], []
    context_str = " ".join(words[:-1])
    target_str = words[-1]
    ctx_ids = tokenizer.encode(context_str, add_special_tokens=False)
    tgt_ids = tokenizer.encode(" " + target_str, add_special_tokens=False)
    return ctx_ids, tgt_ids


def _strip_leading_space(ids: list[int]) -> list[int]:
    """Normalize tokenizer leading-space artifacts for RULER answer EM."""
    out = list(ids)
    while out and out[0] == 29871:  # Llama-2 '▁' standalone token
        out.pop(0)
    return out


def position_bucket(pos: int, length_tokens: int) -> str:
    """Pure function: pre-registered 3-way position bucket (front/mid/back)."""
    if pos < length_tokens // 3:
        return "front"
    if pos < 2 * length_tokens // 3:
        return "mid"
    return "back"


def _ids_sha256(ids: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()


def ruler_needle_sample(seed: int, length_tokens: int, n_needles: int = 1) -> dict:
    """Pure function: construct a short-context RULER S-NIAH sample.
    Positions sampled over the FULL range [0, L-10] (front bucket no longer
    excluded — G3 plan §2.2 / Plan Auditor B1(c)). Returns dict with haystack
    token ids, needle positions + buckets, and answer."""
    import random
    rng = random.Random(seed)
    haystack = [rng.randint(100, 999) for _ in range(length_tokens)]
    needles = []
    positions = sorted(rng.sample(range(0, max(length_tokens - 10, 1)), n_needles))
    for pos in positions:
        needle_val = rng.randint(1, 1000)  # single token from restricted range
        haystack[pos] = needle_val
        needles.append({"pos": pos, "val": needle_val,
                        "bucket": position_bucket(pos, length_tokens)})
    return {"haystack": haystack, "needles": needles,
            "answer": needles[0]["val"] if needles else None,
            "position_bucket": position_bucket(needles[0]["pos"], length_tokens) if needles else None,
            "input_ids_sha256": _ids_sha256(haystack)}


MEM_ABORT_MB = 3.5 * 1024  # G3 plan §2.2: >3.5GB hard abort (Plan Auditor B1(f))


def _check_mem_abort() -> None:
    peak = torch.cuda.max_memory_allocated() / 2**20
    if peak > MEM_ABORT_MB:
        raise RuntimeError(f"memory_peak_mb={peak:.0f} exceeds {MEM_ABORT_MB:.0f} abort threshold")


def _eval_lambada_one(gpt, cfg, tokenizer, ctx_ids, tgt_ids) -> dict:
    """Single passage: greedy generation of the FULL last word from context only.

    Plan Auditor fix (G3 structural bug): the context must be tgt-free. The old
    code fed ctx+target[:-1] and compared the final-position argmax against
    target[0] — a structural mismatch that made every mode score 0.
    """
    if not ctx_ids or not tgt_ids:
        return {"valid": False, "exact_match": None, "first_token_match": None}
    ids = ctx_ids + tgt_ids
    with torch.inference_mode():
        # prefill on the true context (never seeing any target token)
        x = torch.tensor([ctx_ids], device="cuda", dtype=torch.long)
        logits = gpt(x)[0]  # author GPT.forward returns (last-position logits, loss)
        first_pred = int(logits[0, -1].argmax().item())
        first_match = (first_pred == tgt_ids[0])
        generated = [first_pred]
        for _ in range(1, len(tgt_ids)):
            nxt_logits = gpt.decode_step(
                torch.tensor([[generated[-1]]], device="cuda", dtype=torch.long))
            generated.append(int(nxt_logits[0, -1].argmax().item()))
        exact = (generated == tgt_ids)
        exact = (generated == tgt_ids)
    return {"valid": True, "exact_match": exact, "first_token_match": first_match,
            "target_len": len(tgt_ids), "input_ids_sha256": _ids_sha256(ids)}


def build_niah_text_sample(tokenizer, passages: list[str], length_tokens: int,
                           seed: int, task_idx: int, n_needles: int = 1) -> dict:
    """G3 RULER fix (Plan Auditor): a MEANINGFUL short-context NIAH sample.

    Haystack = natural English passages (synthetic assembly), needle sentence
    inserted at a random position, then a question template. Answer = the needle
    number (tokenized). The previous id-soup version produced vacuous 0/0 parity.
    """
    import random
    rng = random.Random(seed)
    numbers = [rng.randint(10, 99) for _ in range(n_needles)]
    needle_texts = [f" The magic number is {n}." for n in numbers]
    question = "\n\nQuestion: What is the magic number?\nAnswer:"
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    # Plan Auditor fix: reserve space for the question BEFORE assembling haystack —
    # appending then truncating at length_tokens deleted the question at 2K/4K.
    target = max(length_tokens - len(q_ids) - 4, 64)
    chunks, tok_count = [], 0
    for p in passages:
        chunks.append(p.strip())
        tok_count += len(tokenizer.encode(" " + p, add_special_tokens=False))
        if tok_count >= target:
            break
    # insert needles at random chunk boundaries (full range -> all buckets reachable)
    positions = sorted(rng.sample(range(1, max(len(chunks), 2)),
                                  min(n_needles, max(len(chunks) - 1, 1))))
    for j, pos in enumerate(positions):
        chunks.insert(pos + j, needle_texts[j].strip())
    haystack_text = " ".join(chunks)
    ids = tokenizer.encode(haystack_text, add_special_tokens=False)
    ids = ids[:target]
    ids = ids + q_ids
    assert len(ids) <= length_tokens, f"sample over budget: {len(ids)} > {length_tokens}"
    answer_ids = tokenizer.encode(f" {numbers[0]}", add_special_tokens=False)
    # locate the first needle's token position for bucketing
    needle_ids = tokenizer.encode(f" {numbers[0]}.", add_special_tokens=False)
    pos_found = None
    for i in range(len(ids) - len(needle_ids)):
        if ids[i:i + len(needle_ids)] == needle_ids:
            pos_found = i
            break
    bucket = position_bucket(pos_found, len(ids)) if pos_found is not None else "unknown"
    return {"input_ids": ids,
            "answer_ids": answer_ids,
            "needle_numbers": numbers,
            "needle_pos": pos_found,
            "position_bucket": bucket,
            "task_idx": task_idx,
            "seed_namespace": seed,
            "input_ids_sha256": _ids_sha256(ids)}


def _eval_ruler_one(gpt, cfg, sample: dict) -> dict:
    """Single NIAH sample: prefill haystack+question, greedy-generate the answer."""
    if "input_ids" in sample:
        ids = sample["input_ids"]
        ans_ids = sample.get("answer_ids") or []
        if not ids or not ans_ids:
            return {"valid": False, "em": None}
        with torch.inference_mode():
            logits = gpt(torch.tensor([ids], device="cuda", dtype=torch.long))[0]
            generated = [int(logits[0, -1].argmax().item())]
            for _ in range(1, len(ans_ids)):
                nxt_logits = gpt.decode_step(
                    torch.tensor([[generated[-1]]], device="cuda", dtype=torch.long))
                generated.append(int(nxt_logits[0, -1].argmax().item()))
        em = (_strip_leading_space(generated) == _strip_leading_space(ans_ids))
        return {"valid": True, "em": em, "pred": generated, "gold": list(ans_ids)}
    # legacy id-soup path (kept only for old artifacts)
    hs = sample["haystack"]
    ans = sample["answer"]
    if ans is None:
        return {"valid": False, "em": None}
    with torch.inference_mode():
        x = torch.tensor([hs], device="cuda", dtype=torch.long)
        logits = gpt(x)[0]
        q = torch.tensor([[hs[-1]]], device="cuda", dtype=torch.long)
        ql = gpt.decode_step(q)
        pred = int(ql[0, -1].argmax().item())
    em = (pred == ans)
    return {"valid": True, "em": em, "pred": pred, "gold": ans}
    em = (pred == ans)
    return {"valid": True, "em": em, "pred": pred, "gold": ans}


def eval_lambada(gpt, cfg, tokenizer, passages: list[str], mode: str) -> dict:
    """Evaluate LAMBADA for one mode. Returns summary dict with per-passage
    records (for paired bootstrap) and real runtime checks (B1(b)-(d))."""
    exact_hits = 0
    first_hits = 0
    valid = 0
    single_token = 0
    records = []
    for idx, text in enumerate(passages):
        ctx_ids, tgt_ids = lambada_last_word_tokens(text, tokenizer)
        if not tgt_ids:
            continue
        if len(tgt_ids) == 1:
            single_token += 1
        r = _eval_lambada_one(gpt, cfg, tokenizer, ctx_ids, tgt_ids)
        if not r["valid"]:
            continue
        valid += 1
        if r["exact_match"]:
            exact_hits += 1
        if r["first_token_match"]:
            first_hits += 1
        records.append({"index": idx, "exact_match": bool(r["exact_match"]),
                        "first_token_match": bool(r["first_token_match"]),
                        "input_ids_sha256": r.get("input_ids_sha256")})
        if valid % 50 == 0:
            _check_mem_abort()
    _check_mem_abort()
    return {
        "mode": mode, "task": "lambada", "n_passages": len(passages),
        "n_valid": valid, "exact_match_acc": exact_hits / valid if valid else 0.0,
        "first_token_acc": first_hits / valid if valid else 0.0,
        "single_token_coverage": single_token / valid if valid else 0.0,
        "records": records,
        "memory_peak_mb": torch.cuda.max_memory_allocated() / 2**20,
        "note": "exact_match on full last word; first_token is diagnostic only; "
                "prefill_mode_invariant asserted at summary stage via input_ids_sha256 cross-mode equality",
    }


def eval_ruler(gpt, cfg, samples: list[dict], mode: str, task: str, length: int) -> dict:
    """Evaluate RULER S-NIAH for one mode/length with per-sample records,
    position buckets, and memory abort (B1(b)(c)(f))."""
    hits = 0
    valid = 0
    by_bucket: dict[str, list[int]] = {}
    records = []
    for i, s in enumerate(samples):
        r = _eval_ruler_one(gpt, cfg, s)
        if not r["valid"]:
            continue
        valid += 1
        if r["em"]:
            hits += 1
        b = s.get("position_bucket", "unknown")
        by_bucket.setdefault(b, [0, 0])
        by_bucket[b][1] += 1
        if r["em"]:
            by_bucket[b][0] += 1
        records.append({"index": i, "em": bool(r["em"]), "bucket": b,
                        "input_ids_sha256": s.get("input_ids_sha256"),
                        "seed_namespace": s.get("seed_namespace")})
        if valid % 50 == 0:
            _check_mem_abort()
    _check_mem_abort()
    return {
        "mode": mode, "task": task, "length": length,
        "n_samples": len(samples), "n_valid": valid,
        "em_acc": hits / valid if valid else 0.0,
        "em_by_bucket": {b: (h / n if n else None) for b, (h, n) in
                         sorted(by_bucket.items())},
        "records": records,
        "memory_peak_mb": torch.cuda.max_memory_allocated() / 2**20,
        "note": "synthetic short-context; labeled synthetic; no standard RULER claim",
    }


def summarize_runs(cand_path, ref_path, margin: float = 5.0,
                   n_resamples: int = 10000, seed: int = 20261130) -> dict:
    """Cross-mode summary (pure CPU): paired passage-level bootstrap CI +
    four-branch pre-registered verdict + prefill sequence-hash invariant.

    Plan Auditor B1(a): production caller of classify_quality_outcome (wiring
    enforced by tests). B1(d): prefill_mode_invariant computed here as
    cross-mode input_ids_sha256 equality — never hardcoded per-run."""
    cand_runs = json.loads(Path(cand_path).read_text(encoding="utf-8-sig"))
    ref_runs = json.loads(Path(ref_path).read_text(encoding="utf-8-sig"))
    out = {"cand": str(cand_path), "ref": str(ref_path), "margin_pp": margin,
           "bootstrap": {"n_resamples": n_resamples, "seed": seed,
                         "method": "percentile", "unit": "passage"},
           "strata": []}
    all_cand, all_ref, all_strata = [], [], []
    prefill_ok = True
    for cr in cand_runs:
        task, length = cr.get("task"), cr.get("length")
        rr = next((x for x in ref_runs
                   if x.get("task") == task and x.get("length") == length), None)
        if rr is None:
            raise RuntimeError(f"no reference run for task={task} length={length}")
        key_field = "exact_match" if task == "lambada" else "em"
        cmap = {r["index"]: r for r in cr.get("records", [])}
        rmap = {r["index"]: r for r in rr.get("records", [])}
        common = sorted(set(cmap) & set(rmap))
        if not common:
            raise RuntimeError(f"no paired records for task={task} length={length}")
        sha_mismatch = sum(1 for i in common
                           if cmap[i].get("input_ids_sha256") != rmap[i].get("input_ids_sha256"))
        if sha_mismatch:
            prefill_ok = False
        key = task if length is None else f"{task}:L{length}"
        c = [1.0 if cmap[i][key_field] else 0.0 for i in common]
        r_ = [1.0 if rmap[i][key_field] else 0.0 for i in common]
        diff_pp = (sum(c) - sum(r_)) / len(common) * 100.0
        out["strata"].append({"key": key, "n_paired": len(common),
                              "sha256_mismatches": sha_mismatch,
                              "cand_acc": sum(c) / len(c), "ref_acc": sum(r_) / len(r_),
                              "diff_pp": diff_pp})
        all_cand.extend(c)
        all_ref.extend(r_)
        all_strata.extend([key] * len(common))
    lo, hi = bootstrap_ci_diff(all_cand, all_ref, n_resamples, seed, strata=all_strata)
    out["ci_95"] = [lo, hi]
    out["n_total_paired"] = len(all_cand)
    out["prefill_mode_invariant"] = prefill_ok
    out["outcome"] = classify_quality_outcome(lo, hi, margin)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="fused")
    ap.add_argument("--task", choices=("lambada", "ruler", "all"), default="all")
    ap.add_argument("--length", type=int, default=1024)
    ap.add_argument("--n-samples", type=int, default=50)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "triadic-gdn-inference" / "data" / "quality")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize", nargs=2, metavar=("CAND_JSON", "REF_JSON"),
                    type=Path, default=None,
                    help="CPU-only: paired bootstrap CI + four-branch verdict (no GPU)")
    ap.add_argument("--summary-out", type=Path, default=None)
    args = ap.parse_args()

    if args.summarize is not None:
        # Summary path: no model load, no GPU — fails fast on missing/mismatched inputs
        cand, ref = args.summarize
        for p in (cand, ref):
            if not Path(p).exists():
                print(f"FATAL: missing run file {p}", file=sys.stderr)
                sys.exit(3)
        summ = summarize_runs(cand, ref)
        dst = args.summary_out or Path(cand).with_name(
            Path(cand).stem.replace("fused", "vs_ref").replace("two_pass", "vs_ref") + "_summary.json")
        if dst.exists():
            print(f"FATAL: refusing to overwrite {dst}", file=sys.stderr)
            sys.exit(4)
        dst.write_text(json.dumps(summ, indent=2), encoding="utf-8")
        print(json.dumps(summ, indent=2))
        return

    # Plan Auditor B5: no silent setdefault — explicit launch env required (assert-only)
    if os.environ.get("TRITON_DEFAULT_FP_FUSION") != "0":
        raise RuntimeError("TRITON_DEFAULT_FP_FUSION must be explicitly set to 0 at launch")

    gpt, cfg = load_model(args.mode)
    tokenizer = None
    local_tok = ROOT / "triadic-gdn-inference" / "checkpoints" / "tokenizer"
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(local_tok), use_fast=True, trust_remote_code=False)
        print(f"loaded local tokenizer from {local_tok}, vocab={tokenizer.vocab_size}")
    except Exception as exc:
        print(f"local tokenizer load failed: {exc}")
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf", use_fast=True)
        except Exception as exc2:
            print(f"HF tokenizer also failed: {exc2}")

    if tokenizer is None:
        raise RuntimeError("tokenizer unavailable")
    assert tokenizer.vocab_size == 32000, f"tokenizer vocab mismatch: {tokenizer.vocab_size}"

    results = []

    if args.task in ("lambada", "all"):
        passages = []
        lambada_path = args.data_dir / "lambada_openai.jsonl"
        if lambada_path.exists():
            for line in lambada_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    passages.append(json.loads(line).get("text", ""))
        # Plan Auditor B3: fail-fast — never emit acc=0.0/n_valid=0 phantom result
        if not passages:
            print(f"FATAL: LAMBADA data missing/empty at {lambada_path}; "
                  f"run scripts/download_quality_data.py first (HF auth may be required). "
                  f"Aborting without writing results.", file=sys.stderr)
            sys.exit(3)
        if args.smoke:
            passages = passages[:5]
        r = eval_lambada(gpt, cfg, tokenizer, passages, args.mode)
        results.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "records"}, indent=2))

    if args.task in ("ruler", "all"):
        # G3 fix: natural-text NIAH from LAMBADA passages (see build_niah_text_sample)
        hay = []
        hay_path = args.data_dir / "lambada_openai.jsonl"
        if hay_path.exists():
            for line in hay_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    hay.append(json.loads(line).get("text", ""))
        if not hay:
            print(f"FATAL: haystack text missing at {hay_path} (RULER needs natural "
                  f"passages); run scripts/download_quality_data.py first.", file=sys.stderr)
            sys.exit(3)
        # Plan Auditor fix: all three tasks use 1 needle (multi-needle variants ask
        # a singular question while gold = first needle -> ambiguous); tasks differ
        # by independent seed namespaces.
        for t_idx, task in enumerate(("s_niah_1", "s_niah_2", "s_niah_3")):
            samples = []
            for i in range(args.n_samples):
                seed = 20261126 + t_idx * 100000 + i
                s = build_niah_text_sample(tokenizer, hay, args.length, seed, t_idx,
                                           n_needles=1)
                samples.append(s)
            if args.smoke:
                samples = samples[:5]
            r = eval_ruler(gpt, cfg, samples, args.mode, task, args.length)
            results.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "records"}, indent=2))

    stem = f"opt_q_{args.task}_{args.mode}_L{args.length}" + ("_smoke" if args.smoke else "")
    dst = OUTDIR / f"{stem}.json"
    if dst.exists():
        raise RuntimeError(f"refusing to overwrite {dst}")
    dst.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
