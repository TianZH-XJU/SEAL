# DA Final Sign — Phase III Paper Integration / E35 (HEAD 4a7f699)

**Role**: Data Analyst (DA) · **Date**: 2026-12-09 · **Pin**: `4a7f69978da6cd7998ee4d11905e46b46fe04092`
**Scope**: independent recompute of every Phase III number and scope statement in `paper/main.tex`, E4/Phase I carry-over numbers, abstract/PDF checks, and no-pooling/no-composition wording.
**Mode**: read-only; no GPU replay; only this report written.

**Verdict: PASS — DA SIGN at `4a7f699`.** Numbers are exact, Phase III is labelled geometric-mean (not median), the two D=256 checkpoints are separate, and the E35 scope additions (`batch=1`, `FP32 adapter contract`, exploratory GDN-340M WP6) are present. Only LOW, pre-existing documentation notes.

## Recompute (independent, from raw per-seed fields)

| Claim | Paper | Recompute | Result |
|---|---:|---:|---|
| GDN-340M graph geomean | 2.621 [2.594, 2.650] | 2.621092089657426 [2.593836780498980, 2.650437380571993] | exact |
| GDN-340M median | 2.605 [2.564, 2.641] | 2.604731369769510 [2.564496492275113, 2.641127272463599] | exact |
| Kestrel graph geomean | 2.782 [2.748, 2.817] | 2.781563759265050 [2.748161434265401, 2.817290450139377] | exact |
| Kestrel median | 2.745 [2.704, 2.806] | 2.744659975890821 [2.703641439404279, 2.806247909495721] | exact |
| E4 P6-v5 | 4.774 [4.603, 4.940] | 4.774115039357119 [4.602605616046651, 4.939553612859275] | exact |
| Phase I operator | 1.809 | 101.888000965 / 56.320000440 = 1.809090912 | exact |
| E7 L128 / L512 | 1.032653 / 1.026383 | 1.032652685168280 / 1.026383237411253 | exact |

Bootstrap reproduced with `random.Random(20261205)`, 10,000 percentile resamples, order statistics 250/9750; stored aggregates reproduce to the last digit. Per-seed TPOT is the 9th-of-16 upper median, shared by all arms.

## Gates and correctness

- **GDN-340M v6**: 50 seeds 20266802–51; 50/50 graph-vs-`fused_conv_eager` tokens/state-chain/first-logit SHA; 200/200 arm rows pointer/finite/all-steps finite; `pass=true`, `exit_code=0`; full-state 5/5 at steps 1/2/4/8/16, **600 S + 600 C + 25 logits**, all `sha_equal`, rel-L2 0.0; gate `SYSTEM_GATE_SUPPORTED`, CI lower 2.594 > 1.2, protocol fields 16/6/aligned/static/[1,2,4,8,16], exits 0/0, n_seeds=50, ckpt match.
- **Kestrel WP5**: 50 seeds 20266402–51; 50/50 graph-vs-fused-conv; 200/200 arm rows; `pass=true`, `exit_code=0`; full-state 5/5 (600 S + 600 C + 25 logits, rel-L2 0.0); gate `SYSTEM_GATE_SUPPORTED`, CI lower 2.748 > 1.2, same protocol fields.
- **E4 P6-v5**: 50/50 graph-vs-conv; full-state 5/5; gate `SYSTEM_GATE_SUPPORTED`. These are unchanged carry-over numbers.

## Paper/PDF checks

- `paper/main.tex` and `submission/paper/main.tex` are byte-identical (canonical LF SHA `b1fed1fa4cf0504ecdebeaf5e6736c8dd5522f8810b1514a6f80f2eeb74310f0`, 21,905 B canonical / 22,136 B CRLF). T9 `:187` now states `aligned 127+1, batch=1, FP32 adapter contract, RTX 3050 Ti 4GB`; post-T9 `:192` says `exploratory GDN-340M WP6 measurements`; the abstract `:38` and conclusion `:222` say `geometric-mean decode TPOT` for the D=256 pair.
- No median mislabel for Phase III: `median 2.62` and `median 2.78` occur 0 times; T9's parenthetical medians are correctly 2.605 and 2.745. Abstract/T9/conclusion are consistent.
- No pooling or arithmetic composition: `:187` says “reported separately and never pooled; no composition with E4 4.774x or Phase I 1.809x”; `:190` says the P6 ratio is never composed with Phase I/E7. No product/average of the two checkpoints appears.
- Abstract is **230** words by the established count (224 whitespace tokens + 6 `---` separators). PDF is **7 pages, 158,712 B**, SHA256 `2018cddd9fdc52700c33b5631b61b6d4fa8a9c185eeb0530eacc4f12c7238655`; `submission/paper/main.log:976` says “Output written … (7 pages, 158712 bytes)”.
- Cross-model count “three of four” is supported: Kestrel D=2.427540 / 2.480155 with top-2 75.38% / 74.57%; 1.3B D=1.051 / 1.039 / 0.997 with top-2 92.1–92.6%; E4 and gdn340m as previously signed. WP6 prefill-dominance wording is backed by `gdn340m_amortization_v2_20261209_033520.json` (prefill 4.3/16.3/32.6 s at L=128/512/1024 vs 0.24–0.35 s decode savings at N=16); Kestrel WP6 remains pending.

## LOW notes (none blocking)

1. **E4 “median” is a metric name, not the aggregate estimator.** `paper/main.tex:38,186,222` calls 4.774 “median decode TPOT”; the P6-v5 artifact's 4.774 [4.603, 4.940] is the **geometric mean** of per-seed upper medians, and the conventional median of those per-seed ratios is 4.834 [4.678, 5.037]. This is pre-existing E31/P6-v5 wording, unchanged by E35 and outside the Phase III claim; a copyedit could say “median-metric decode TPOT (geometric-mean aggregate).”
2. **Stale cross-model summary text.** `submission/artifacts/CROSS_MODEL_REPLICATION_SUMMARY.md:155,157,163` still says Kestrel's “bottleneck census [was] not performed” and recommends qualifying the claim, while its own table `:18`, section `:121`, and the primary `opt_g1_replication_v2_kestrel*.json` artifacts report D=2.428/2.480 and top-2 75.4/74.6 (PASS). The paper's “three of four” is supported by the primary artifacts; the summary's Paper Correspondence/Recommendations should be corrected before artifact evaluation. Pre-existing, not an E35 number.
3. **“Independent checkpoint” wording.** `paper/main.tex:187` calls Kestrel an “independent checkpoint”; E34:9 identifies it as a GDN-340M fine-tune. The separate checkpoint SHA/provenance is disclosed, so the claim is not unsupported, but “separate fine-tuned checkpoint” would avoid implying independent training.

## Sign-off

**DA SIGN** for E35 at `4a7f69978da6cd7998ee4d11905e46b46fe04092`. All Phase III numbers, gates, correctness counts, labels, scope fields, abstract length, and PDF metadata verify; GDN-340M and Kestrel remain separate and unpooled. This is the DA leg only: E35 activation still requires the CA/EA/RM/NP signs at this pin. Boundary: GDN-340M and Kestrel D=256, batch=1, 16-token greedy decode, aligned 127+1, FP32 adapter contract, RTX 3050 Ti 4GB, decode loop only; no composition with E4 4.774×, Phase I 1.809×, or E7 1.026–1.033×.

## Camera-ready re-pin (25a0752)

**Final camera-ready confirmation — DA SIGN at `25a07520923aa75cbc125dbf380aef4396e15e42`.**

- Since `4a7f699`, the only `paper/main.tex` / `submission/paper/main.tex` text change is `**three**` / `**not**` → `\textbf{three}` / `\textbf{not}` at `:171`; no numeric, scope, or label text changed. The two sources remain byte-identical (canonical LF SHA `0dffc2f68524750ae6dc3fb0940d40a6c0667098916207672b856612becd811a`, 21,915 B).
- Re-verified after the change: GDN-340M 2.621 [2.594, 2.650], median 2.605 [2.564, 2.641]; Kestrel 2.782 [2.748, 2.817], median 2.745 [2.704, 2.806]; E4 4.774 [4.603, 4.940]; 1.809; 1.032653 / 1.026383; 50/50 correctness and 5/5 full-state unchanged.
- Abstract remains 230 words; T9 `:187` retains `batch=1, FP32 adapter contract`; post-T9 `:192` retains `exploratory GDN-340M WP6`; abstract/T9/conclusion remain geometric-mean and separate/unpooled.
- Final PDF: **7 pages, 158,418 B**, SHA256 `baa7712afccef703d92cc2abc3204e49b0c01e03d13db003ea0d608001cd5c3d`; `submission/paper/main.log:971` confirms `(7 pages, 158418 bytes)`.
- The three LOW notes above are unchanged and non-blocking; no E35 numeric, artifact, or PDF defect remains. **DA SIGN** for camera-ready E35 at `25a0752`.
