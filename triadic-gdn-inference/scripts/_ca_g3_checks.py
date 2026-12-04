# -*- coding: utf-8 -*-
"""CA G3 code checks (main-process): structural fixes + artifact consistency."""
import collections
import glob
import io
import json
import re

qe = io.open("triadic-gdn-inference/scripts/quality_eval.py", encoding="utf-8").read()
checks = {
    "LAMBADA target leading-space": r'encode\(" " \+ target_str',
    "LAMBADA ctx-only prefill": r"x = torch\.tensor\(\[ctx_ids\]",
    "decode_step generation": r"gpt\.decode_step\(",
    "tuple unpack gpt(x)[0]": r"gpt\(x\)\[0\]",
    "question budget reserve": r"target = max\(length_tokens - len\(q_ids\) - 4",
    "budget assert": r"assert len\(ids\) <= length_tokens",
    "1 needle main": r"n_needles=1",
    "seed namespace per task": r"20261126 \+ t_idx \* 100000 \+ i",
    "EM strips leading space": r"_strip_leading_space\(",
    "classify called in summarize": r"classify_quality_outcome\(lo, hi, margin\)",
    "invariant computed (not hardcoded)": r"prefill_mode_invariant.*= prefill_ok",
    "no hardcoded True invariant": r"prefill_mode_invariant\": True",
    "mem abort check": r"_check_mem_abort\(\)",
    "lambada fail-fast exit 3": r"sys\.exit\(3\)",
    "no setdefault fp fusion": r"os\.environ\.setdefault",
}
for name, pat in checks.items():
    hit = bool(re.search(pat, qe))
    if name.startswith("no "):
        print(("OK  " if not hit else "FAIL"), name)
    else:
        print(("OK  " if hit else "MISS"), name)

# orchestrator checks
mq = io.open("triadic-gdn-inference/scripts/run_quality_matrix.py", encoding="utf-8").read()
for name, pat in {
    "direct exit capture returncode": r"proc\.returncode",
    "pid in START": r"pid=\{proc\.pid\}",
    "lambada L1024 naming": r"opt_q_lambada_\{mode\}_L1024",
    "abort on failure": r"aborted = tag",
}.items():
    print(("OK  " if re.search(pat, mq) else "MISS"), name)

# artifacts
lam = [json.loads(io.open(f, encoding="utf-8").read())
       for f in glob.glob("triadic-gdn-inference/results/end_to_end/opt_q_lambada_*_L1024.json")
       if "summary" not in f]
print("lambada runs:", len(lam), "n_valid:", [d[0]["n_valid"] for d in lam])
ru = [f for f in glob.glob("triadic-gdn-inference/results/end_to_end/opt_q_ruler_*_L*.json")
      if "summary" not in f and "smoke" not in f and "floor" not in f]
ru = [f for f in ru if "records" in json.loads(io.open(f, encoding="utf-8").read())[0]]
print("ruler runs:", len(ru), "n_valid set:",
      sorted({json.loads(io.open(f, encoding='utf-8').read())[0]["n_valid"] for f in ru}))
buckets = collections.Counter()
shas = 0
for f in ru:
    d = json.loads(io.open(f, encoding="utf-8").read())[0]
    for r in d["records"]:
        buckets[r["bucket"]] += 1
        if r.get("input_ids_sha256"):
            shas += 1
print("ruler buckets:", dict(buckets), "| shas:", shas, "/", sum(buckets.values()))
ann = json.loads(io.open("triadic-gdn-inference/results/end_to_end/opt_q_floor_annotations.json",
                         encoding="utf-8").read())
print("floor annotations:", len(ann["summaries"]),
      "| floor_flag:", sum(1 for s in ann["summaries"] if s["floor_flag"]))
summ = json.loads(io.open(
    "triadic-gdn-inference/results/end_to_end/opt_q_lambada_fused_vs_ref_summary.json",
    encoding="utf-8").read())
print("lambada fused summary:", summ["n_total_paired"], summ["ci_95"], summ["outcome"],
      "| bootstrap:", summ["bootstrap"])
