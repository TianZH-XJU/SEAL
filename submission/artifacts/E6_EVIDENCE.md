# E6 Operator Speedup Evidence — 1.809× Source Trace

**Claim**: Our fused recurrent kernel achieves 1.809× speedup over a two-pass baseline at the operator level.

**Source files**:
- `triadic-gdn-inference/results/microbench/fused_bv16_w8.json`
- `triadic-gdn-inference/results/microbench/two_pass_rerun.json`

**Raw values**:
- fused_bv16_w8 p50: 56.320 us
- two_pass_rerun p50: 101.888 us
- speedup: 101.888 / 56.320 = 1.809×

**Verification**:
```python
import json
fused = json.load(open('triadic-gdn-inference/results/microbench/fused_bv16_w8.json'))
two_pass = json.load(open('triadic-gdn-inference/results/microbench/two_pass_rerun.json'))
speedup = two_pass['us_per_token_p50'] / fused['us_per_token_p50']
print(f'{speedup:.4f}x')  # 1.8091x
```

**Audit trail**:
- `archive/audits/reviews/data_analyst_e6.md`: DA review confirms 1.809× for bv16/w8 configuration
- `archive/audits/reviews/runtime_monitor_e6_r2.md`: Runtime monitoring confirms no anomalies
- All 6 configurations in E6 sweep passed correctness gates (12 tests per config)
- Frozen SHA256 checksums: `triadic-gdn-inference/results/correctness/golden_manifest.json` (`o_sha256` / `S_sha256` per golden entry)
- Metadata manifest: `triadic-gdn-inference/results/manifests/benchmark_manifest.json` records operator configuration (shape, dtype, kernel params, timing protocol); it contains no SHA256 checksums

**Scope limitation**:
This is an operator-level microbenchmark (single token, B=1, E4 harness). It is NOT a model-level or system-level speedup claim. Model throughput is 1.03× (L128) / 1.026× (L512) per E7.
