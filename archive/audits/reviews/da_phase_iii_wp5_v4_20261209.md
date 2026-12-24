# DA Final Sign — Phase III GDN-340M WP5 v4 (HEAD 0697119)

**Role**: Data Analyst (DA) · **Date**: 2026-12-09 · **Scope**: numeric/statistical recompute of v4 confirmatory, full-state, gate, and manifest v3. Read-only: no source, data, or result file was modified; only this report was created.

**Verdict: PASS — DA sign.**

## Recompute (independent, from raw fields)

| Claim | Reported | Recompute | Result |
|---|---:|---:|---|
| graph_fused_conv geomean | 2.848507 | 2.848507290086187 | exact |
| 95% CI | [2.801067, 2.901247] | [2.801066521301442, 2.9012468150167217] | exact |
| fused_conv_eager geomean | 1.132496 | 1.1324957025537292 | exact |
| fused_eager geomean | 1.042609 | 1.0426089100889802 | exact |

Ratios were rebuilt from `decode_wall_ms_per_token` for all 50 seeds; stored `ratios` match to 0 ulp. CI reproduced exactly with `random.Random(20261205)`, 10,000 percentile bootstrap, order statistics 250/9750 (script `p8_gdn340m_four_arm.py:152-163`).

- **Seeds**: `metadata.seeds` and all 50 records are exactly 20265802–20265851; 21 distinct arm orders (max 5 repeats) — no fixed-order artifact.
- **Correctness 50/50**: `correctness_graph_vs_conv.{tokens,state_chain,first_logit_sha}` true for all 50; `aggregate.correctness_graph_vs_conv_all=true`. Graph vs fused_conv state chains and first-logit SHA256 are identical in every seed.
- **Health**: `all_steps_finite`, `logits_finite`, `pointer_stable` true for all 50×4 arm runs; `graph_capture=true` for the primary arm all 50; `exit_code=0`, `pass=true`.
- **Full-state** (`gdn340m_full_state_v4_...024432.json`): seeds 20265902–20265906 (5), 5/5 `pass`; all 1,225 rel-L2 values (5 seeds × 5 steps × 49 tensors) are exactly 0.0; all SHA-equal, tokens match, pointer stable; `exit_code=0`.
- **Gate v4b**: `SYSTEM_GATE_SUPPORTED`; `health_gate=true`, `correctness_gate=true`, `full_state_gate=true`; CI lower 2.801 > 1.2; confirmatory `run_id` = 20265802–20265851; protocol fields n_tokens=16, warmup=3, aligned, capture steps [1,2,4,8,16], both exit codes 0, n_seeds=50, ckpt SHA match.
- **Manifest v3**: 27/27 canonical LF-normalized SHA256 **and** byte counts match; 23/27 raw `worktree_sha256`/`worktree_bytes` also match; the 4 entries without worktree fields are LF-only files (0 CRLF), so those fields are not applicable; provenance scripts (11) and artifacts (26) match manifest canonical hashes; 11 unique quarantine entries.
- **Provenance**: ckpt `57845cde…e41551`; protocol SHA `6c411ffd…38895c` matches gate and manifest; confirmatory raw `d407a2c6…f0531c6` (canonical `e9e50d92…bf83969`) and full-state raw `673f85c7…bf99044d` (canonical `b6e0123b…78859f`) both match the gate citations.

## Findings

1. **LOW (scope note, non-blocking) — baseline is not bit-identical.** `baseline_two_pass` tokens diverge from graph/fused arms on 2/50 seeds: 20265807 and 20265840 (confirmatory JSON per-seed `generated`; baseline first-logit SHA matches graph on only 2/50). The gate correctly scopes correctness to graph-vs-fused_conv, which is exact 50/50. Speedup is robust: excluding those two seeds geomean = 2.834033; GPU-time-only ratio = 2.865690. Do not claim “tokens identical across all four arms”; “graph vs fused_conv bit-identical” is the accurate statement.
2. **LOW (metadata nit) — gate schema string** is `phase_iii_gdn340m_gate_v3` (gate JSON line 2), though it is the v4b gate; and the gate embeds only the full-state 5/5 summary, with the seed list enforced from CLI in `p8_gdn340m_gate.py:29-35`. DA verified the full-state file itself carries the protocol seeds 20265902–20265906. No numeric impact.
3. **Provenance note** — manifest provenance records `git_head=212e339…` (artifact-generation commit); audited HEAD `0697119` is a descendant whose diff is documentation/quarantine-count only. Artifact hashes at HEAD are unchanged and verified, so the sign-off is valid at HEAD.

## Overall

All four claimed numeric blocks recompute exactly; the CI is statistically sound (paired per-seed ratios, 50 seeds, 10k bootstrap) and the gate is fail-closed. The two LOW items are wording/metadata only and require no rerun. **PASS, DA signed at HEAD 069711954a8f9ab1f57710f71f19dd669c02617d.** Claim boundary remains GDN-340M only; no composition with E4 4.774× or Phase I 1.809×.
