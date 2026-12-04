"""Offline correction of E7 TPOT units from already-recorded 16-token samples.

The original JSON `us_per_token.samples` were total microseconds for the whole
16-token loop because `len(tokens)` returned the batch dimension (1). This
script divides each recorded sample by the token count and writes a new JSON;
the original raw JSON is left untouched as evidence.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
E2E = ROOT / "triadic-gdn-inference" / "results" / "end_to_end"


def main() -> None:
    for L in (128, 512):
        src = E2E / f"decode_check_L{L}_S16.json"
        d = json.loads(src.read_text(encoding="utf-8"))
        steps = int(d["steps"])
        modes = {}
        for mode, rec in d["us_per_token"].items():
            samples = [s / steps for s in rec["samples"]]
            modes[mode] = {
                "total_loop_us_samples": rec["samples"],
                "us_per_token_samples": samples,
                "us_per_token_p50": statistics.median(samples),
                "ms_per_token_p50": statistics.median(samples) / 1000.0,
                "recorded_p50_was_total_loop_us": rec["p50"],
            }
        out = {
            "corrected_from": src.name,
            "steps": steps,
            "batch": 1,
            "root_cause": "len(tokens) returned batch dimension 1, not token count 16",
            "speedup_fused_over_two_pass": (modes["two_pass"]["us_per_token_p50"]
                                            / modes["fused"]["us_per_token_p50"]),
            "speedup_reference_over_fused": (modes["reference"]["us_per_token_p50"]
                                             / modes["fused"]["us_per_token_p50"]),
            "modes": modes,
        }
        dst = E2E / f"decode_check_L{L}_S16_corrected.json"
        dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(L, {m: round(v["ms_per_token_p50"], 3) for m, v in modes.items()},
              "speedup", round(out["speedup_fused_over_two_pass"], 5))


if __name__ == "__main__":
    main()
