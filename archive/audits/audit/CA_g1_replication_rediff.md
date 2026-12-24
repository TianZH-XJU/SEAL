# CA re-diff — G1 replication remediation (follow-up to CA_g1_replication_review.md)

1. **Double-count fix — PASS.** `triadic-gdn-inference/scripts/g1_replication_probe.py` L109-124: name-prefix EXCLUDE (`aten::/cuda/c10::/Memcpy…`), no `.cat` dependency (`_diag_prof_attrs.py` confirms build exposes `<none>`), `kernel_us<=0` raises RuntimeError → no verdict on empty data; refuse-overwrite intact (L60-61).
2. **v2 artifacts — PASS (recomputed).** fused 126.64/46.05 → D=2.7501, top2=0.5198+0.1378=0.6576; two_pass 162.83/55.64 → D=2.9263, top2=0.7090; official 156.23/19.81 → D=7.8863, top2=0.7643 — all match artifact fields; all three CROSS_MODEL_REPLICATED. Census sums (top-15) 0.942/0.944/0.995 ≤ 1, normalized over kernel-only total (probe L127) ✓. Top-3 GEMV = 72.3%/77.5%/82.3% ✓.
3. **v1 + kernel0-defect archive — PASS.** v1 retained (A=138.53, G=82.19, D=1.69); three `archive_prefix_g1/*.kernel0_DEFECT.json` show G_ub=0.0 wrongly labeled PARTIAL_REPLICATION, disclosed in G1-06.
4. **Three-way label — PASS.** PHASE_G_PLAN L26 verbatim: 差异 ≤10% → CONSISTENT, >10% → DIVERGENT. `_three_way_label.py` recomputes 18.94% (DIVERGENT) / 4.23% (CONSISTENT) exactly; overall DIVERGENT (any-side-diverges, conservative). Artifact note states "NOT a speedup claim; 1.809x/1.03x boundaries unchanged" ✓.
5. **Disclosures — PASS.** G1-06 (double count ~1.8×, kernel0 defect archived) + G1-07 (final v2 table, GEMV ~72%, ±10% labels, n=1 A block, ±5–15% swing with fused 119.1→126.6 / official 164.5→156.2). Ledger G1 row = v2 numbers with all four caveats (L208).
6. **Verdict robustness — PASS.** D=2.750 → margin over 1.5 = 83.3% (v1 was 12.4%); top2 65.8% > 50%; both from artifact numbers.
7. **Red lines — PASS.** Refuse-overwrite in probe and `_three_way_label.py`; commits 6362fd6/a777fef touch only G1 docs/artifacts/scripts (frozen untouched, tree clean); PAPER_DRAFT T7 wording = "A/step values, not a speedup claim"; 1.809×/1.03× boundaries intact (PAPER_DRAFT L6/L16/L90, ledger L163).

CA_VERDICT: PASS (all three prior conditions closed: double count disclosed+fixed, n=1/swing disclosed, three-way ±10% label computed per pre-registration; margins independently recomputed).
