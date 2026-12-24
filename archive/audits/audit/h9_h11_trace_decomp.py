"""DA G4 exploration: CPU-only, read-only decomposition of existing E14 formal traces.

Reimplements analyze_formal_traces.py attribution (same rules: gpu_user_annotation
intervals, (pid,tid) keyed, innermost containing interval wins, outside -> unattributed)
but additionally breaks the UNATTRIBUTED bucket down by kernel name, and scans all
kernels for embedding/gather/index candidates (H10). No model execution, no GPU.

Output: D:/experiment-tzh/audit/h9_h11_trace_decomp.json (new file; frozen results untouched)
"""
from __future__ import annotations

import bisect
import json
import re
from pathlib import Path
from statistics import median

ROOT = Path(r"D:\experiment-tzh\triadic-gdn-inference\results\end_to_end")
OUT = Path(r"D:\experiment-tzh\audit\h9_h11_trace_decomp.json")
STAGES = (
    "qkv_projection", "short_convolution", "gate_projection", "recurrent_kernel",
    "output_norm_projection", "residual_mlp_rmsnorm",
)
STEPS = 8
E7_TPOT_MS = {("fused", 128): 153.691, ("two_pass", 128): 158.710,
              ("fused", 512): 154.265, ("two_pass", 512): 158.335}
GATHER_RE = re.compile(r"embed|gather|index|select", re.I)


def parse_name(path: Path):
    stem = path.name.replace(".trace.json", "")
    head, rep = stem.rsplit("_r", 1)
    if head.endswith("_two_pass"):
        mode, head = "two_pass", head[: -len("_two_pass")]
    else:
        head, mode = head.rsplit("_", 1)
    length = int(head.split("_")[1][1:])
    return mode, length, int(rep)


def census(path: Path) -> dict:
    events = json.loads(path.read_text(encoding="utf-8")).get("traceEvents", [])
    anchors: dict[tuple, list] = {}
    for e in events:
        if e.get("cat") == "gpu_user_annotation" and e.get("name") in STAGES:
            a0, a1 = float(e["ts"]), float(e["ts"]) + float(e["dur"])
            anchors.setdefault((e.get("pid"), e.get("tid")), []).append((a0, a1, e["name"]))
    sorted_anchors = {}
    for key, ivs in anchors.items():
        ivs.sort()
        sorted_anchors[key] = ([iv[0] for iv in ivs], ivs)

    una: dict[str, dict] = {}
    una_durs: list[float] = []
    gather_hits: dict[str, dict] = {}
    gemv2t_una: list[float] = []
    gemv2t_all: list[float] = []
    total_exec = 0.0
    kernels = [e for e in events if e.get("cat") == "kernel"]
    for k in kernels:
        kts, kdur = float(k["ts"]), float(k["dur"])
        kend = kts + kdur
        total_exec += kdur
        key = (k.get("pid"), k.get("tid"))
        stage = None
        if key in sorted_anchors:
            starts, ivs = sorted_anchors[key]
            i = bisect.bisect_right(starts, kts) - 1
            while i >= 0:
                a0, a1, name = ivs[i]
                if a1 <= kts:
                    break
                if kts >= a0 and kend <= a1:
                    stage = name
                    break
                i -= 1
        nm = k.get("name", "?")
        if "gemv2T" in nm:
            gemv2t_all.append(kdur)
        if stage is None:
            una_durs.append(kdur)
            r = una.setdefault(nm, {"count": 0, "exec_us": 0.0, "durs": []})
            r["count"] += 1
            r["exec_us"] += kdur
            r["durs"].append(kdur)
            if "gemv2T" in nm:
                gemv2t_una.append(kdur)
        if GATHER_RE.search(nm):
            r = gather_hits.setdefault(nm, {"count": 0, "exec_us": 0.0, "in_unattributed": 0,
                                            "unattributed_exec_us": 0.0})
            r["count"] += 1
            r["exec_us"] += kdur
            if stage is None:
                r["in_unattributed"] += 1
                r["unattributed_exec_us"] += kdur

    una_total = sum(v["exec_us"] for v in una.values())
    una_rows = sorted(
        ({"name": n, "count": v["count"], "count_per_step": v["count"] / STEPS,
          "exec_us": v["exec_us"], "exec_us_per_step": v["exec_us"] / STEPS,
          "median_dur_us": median(v["durs"]), "max_dur_us": max(v["durs"]),
          "max_dur_us_per_step": max(v["durs"]) / STEPS} for n, v in una.items()),
        key=lambda r: r["exec_us"], reverse=True)
    mode, length, _ = parse_name(path)
    tpot = E7_TPOT_MS[(mode, length)]
    return {
        "file": path.name, "mode": mode, "length": length, "tpot_ms_per_token": tpot,
        "n_kernels": len(kernels), "kernels_per_step": len(kernels) / STEPS,
        "total_exec_us": total_exec, "total_exec_us_per_step": total_exec / STEPS,
        "unattributed_count": len(una_durs),
        "unattributed_count_per_step": len(una_durs) / STEPS,
        "unattributed_exec_us": una_total,
        "unattributed_exec_us_per_step": una_total / STEPS,
        "unattributed_share_of_kernel_exec": una_total / total_exec,
        "unattributed_share_of_tpot": (una_total / STEPS) / 1e3 / tpot,
        "unattributed_median_dur_us": median(una_durs),
        "unattributed_top_by_exec": una_rows[:12],
        "gemv2T_unattributed": {
            "count_per_step": len(gemv2t_una) / STEPS,
            "exec_us_per_step": sum(gemv2t_una) / STEPS,
            "median_dur_us": median(gemv2t_una) if gemv2t_una else None,
            "max_dur_us_per_step": (max(gemv2t_una) / STEPS) if gemv2t_una else None,
        },
        "gemv2T_all": {
            "count_per_step": len(gemv2t_all) / STEPS,
            "exec_us_per_step": sum(gemv2t_all) / STEPS,
            "median_dur_us": median(gemv2t_all) if gemv2t_all else None,
        },
        "gather_like_kernels": gather_hits,
    }


def main():
    files = sorted(ROOT.glob("formal_L*_r[12].trace.json"))
    rows = [census(p) for p in files]
    OUT.write_text(json.dumps({"schema": "h9_h11_trace_decomp_v1",
                               "method": "same attribution rules as scripts/analyze_formal_traces.py; "
                                         "CPU-only read-only parse of existing traces; r3 excluded by E14 rule",
                               "rows": rows}, indent=1), encoding="utf-8")
    for r in rows:
        print(r["file"], "una/step_us=%.0f" % r["unattributed_exec_us_per_step"],
              "una_share_tpot=%.4f" % r["unattributed_share_of_tpot"],
              "una_k/step=%.1f" % r["unattributed_count_per_step"])
        for u in r["unattributed_top_by_exec"][:4]:
            print("   ", u["name"][:70], "n/step=%.1f" % u["count_per_step"],
                  "us/step=%.0f" % u["exec_us_per_step"],
                  "max/step=%.0f" % u["max_dur_us_per_step"])
        if r["gather_like_kernels"]:
            for g, v in r["gather_like_kernels"].items():
                print("    GATHER:", g[:70], v)


if __name__ == "__main__":
    main()
