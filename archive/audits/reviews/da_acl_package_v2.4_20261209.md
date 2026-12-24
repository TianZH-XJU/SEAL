# DA Final Package Audit — ACL Package v2.4 (HEAD `9609af5`)

**Role**: DA (Data Analyst) · **Date**: 2026-12-09 · **Pin**: `9609af5867e609b6d90756b201cb64cda98ed038`
**Scope**: P6-v5 numeric label, Phase III GDN-340M v6 / Kestrel WP5, abstract/T9/conclusion consistency, Phase III manifests, final PDFs.
**Mode**: read-only; no GPU replay; only this report written.
**Verdict: PASS — DA SIGN.**

---

## 1. P6-v5 (E4) artifact and labels

| Check | Recomputed | Paper | Result |
|---|---|---|---|
| `graph_fused_conv` geometric mean | **4.7741150393571194** | 4.774× (T9), 4.77× (abstract/conclusion) | PASS |
| 95% bootstrap CI | **[4.602605616046651, 4.939553612859275]** | [4.603, 4.940] (T9); [4.60, 4.94] | PASS |
| Conventional median (50 per-seed ratios) | **4.834215434448113** | 4.834× (T9) | PASS |
| Median 95% bootstrap CI | **[4.678285697554899, 5.0371370271749925]** | [4.678, 5.037] | PASS |
| 50-seed correctness / 5-seed full-state | 50/50 tokens + state-chain + first-logit SHA; 5/5, rel-L2 0.0 | 50/50; 5/5 | PASS |

Evidence: `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_full_v5_20261208_224416.json:17951-17953` (geomean/CI); recomputed from `results[].baseline_two_pass.decode_wall_ms_per_token / graph_fused_conv.decode_wall_ms_per_token`; median bootstrap `random.Random(20261205)`, 10,000 resamples, order statistics 250/9750. Full-state: `p6_full_state_v5_20261208_224939.json` (`n_seeds=5`, `n_pass=5`, all rel-L2 0.0).

Paper labels: `submission/paper/main.tex:37` (abstract), `:185` (T9), `:221` (conclusion) all say **geometric-mean**. No stale `median 4.774` / `median 4.77` in either `main.tex`; every metric-label occurrence is geometric-mean. T9 parenthetical reports the conventional median 4.834× [4.678, 5.037]. PASS.

## 2. Phase III transfer (GDN-340M v6, Kestrel WP5)

| Claim | Recomputed from artifact | Paper | Result |
|---|---|---|---|
| GDN-340M geometric mean | **2.621092089657426** [2.593836780498980, 2.650437380571993] | 2.621 [2.594, 2.650]; 2.62 [2.59, 2.65] | PASS |
| GDN-340M median sensitivity | **2.604731369769510** [2.564496492275113, 2.641127272463599] | 2.605 [2.564, 2.641] | PASS |
| Kestrel geometric mean | **2.781563759265050** [2.748161434265401, 2.817290450139377] | 2.782 [2.748, 2.817]; 2.78 [2.75, 2.82] | PASS |
| Kestrel median sensitivity | **2.744659975890821** [2.703641439404279, 2.806247909495721] | 2.745 [2.704, 2.806] | PASS |
| Correctness / full-state | 50/50 + 5/5 each | 50/50 + 5/5 each | PASS |

Evidence: `gdn340m_confirmatory_v6_50seed_20261209_030655.json`; `kestrel_confirmatory_50seed_20261209_034848.json`; `gdn340m_full_state_v6_20261209_031353.json`; `kestrel_full_state_wp5_20261209_035538.json`; gates `gdn340m_gate_v6_20261209_031444.json` and `kestrel_gate_20261209_035626.json` both `SYSTEM_GATE_SUPPORTED` (correctness, full-state, health true; 50/50, 5/5).

Paper: `submission/paper/main.tex:186` reports both checkpoints separately, with medians, 50/50, 5/5, and says “Results are reported separately and never pooled; no composition with E4 4.774× or Phase I 1.809×.” `:189` repeats that the P6 ratio is never composed with Phase I or E7. PASS.

## 3. Abstract / T9 / conclusion consistency

- Abstract `:37`: geometric-mean 4.77× [4.60, 4.94]; GDN-340M 2.62× [2.59, 2.65]; Kestrel 2.78× [2.75, 2.82]; “each five-role signed.”
- T9 `:185-186`: geometric-mean 4.774× [4.603, 4.940] (conventional median 4.834× [4.678, 5.037]); GDN-340M 2.621× [2.594, 2.650] (median 2.605× [2.564, 2.641]); Kestrel 2.782× [2.748, 2.817] (median 2.745× [2.704, 2.806]); separate/unpooled statement.
- Conclusion `:221`: geometric-mean 4.77× [4.60, 4.94]; GDN-340M 2.62× [2.59, 2.65]; Kestrel 2.78× [2.75, 2.82].

All roundings are consistent with the artifacts. No pooled number, arithmetic average, or composed product of the two checkpoints appears. `paper/main.tex` and `submission/paper/main.tex` are byte-identical (SHA256 `AD716D68A5ACE21CE5FD81789C9FD61FDE5E2129DF8E9516C6E077E4199BA430`).

## 4. Manifests and checkpoints at HEAD

| Item | Result |
|---|---|
| `phase_iii_gdn340m_manifest_v4.json` | **29/29** canonical SHA256 **and** canonical `bytes` match `git show HEAD:<path>` (builder `_canon`: BOM-aware UTF-16/UTF-8, LF-normalized); 16 quarantine / 12 superseded |
| `phase_iii_kestrel_manifest_v1.json` | **21/21** canonical SHA256 **and** bytes match HEAD blobs; 1 quarantine / 1 superseded |
| GDN-340M checkpoint | `57845CDE...F65E41551`, 1,598,174,184 B; actual file hash matches manifest provenance and `E32:6` |
| Kestrel checkpoint | `9A4EF958...28C65F52`, 1,467,099,456 B; actual file hash matches manifest provenance and `E34:6` |

## 5. Final PDFs

| File | Pages | Bytes | SHA256 |
|---|---:|---:|---|
| `submission/paper/main.pdf` | **7** | **173,502** | **6BEB560D9A77AB8557AE3FF1E43DDBEADEDD4779C6F93D0FD00639493D10DC6E** |
| `submission/supplementary/phase_iii_protocol.pdf` | **2** | **83,329** | **4CD908157A9577E3F02DF16E0A6F7C400F7CF0830328F8F9979886C73184D1B9** |

`submission/paper/main.log:983` confirms `(7 pages, 173502 bytes)`; `submission/supplementary/phase_iii_protocol.log:532` confirms `(2 pages, 83329 bytes)`. Both A4.

## 6. Findings

No HIGH or MEDIUM finding. Two LOW documentation notes, neither blocking:

1. **LOW (traceability)**: the conventional median 4.834× [4.678, 5.037] is not stored as an aggregate field in the P6-v5 JSON (`aggregate` has geometric-mean fields only); it is exactly recomputable from the 50 raw per-seed rows as above. A sidecar would make the paper parenthetical self-contained.
2. **LOW (pin)**: the E35 five-role paper sign was completed on the pre-v2.4 PDF (158,418 B; NP sign at `65d5d64`); `5ad4e9d` changed only the P6 label (`median`→`geometric-mean`), review formatting, and the Limitations section, with no numeric change. This audit re-verifies the final v2.4 PDF at `9609af5`.

**Recommendation**: store the conventional-median sensitivity in a P6-v5 sidecar (or cite the recomputation command); no rerun or paper change is required.

## 7. Overall

**PASS — DA SIGN at `9609af5`.** P6-v5 is correctly labeled geometric-mean with the conventional median sensitivity; GDN-340M v6 and Kestrel WP5 reproduce exactly at 2.621092 [2.593837, 2.650437] / 2.604731 and 2.782 [2.748, 2.817] / 2.744660, each 50/50 and 5/5; abstract/T9/conclusion are consistent and contain no pooled or arithmetic composition; both manifests verify 29/29 and 21/21 at HEAD with matching checkpoint SHAs; final PDFs match 7 pages/173,502 B and 2 pages/83,329 B with the expected SHA256 values.

*DA audit complete; read-only except for this report.*

---

## 8. Re-pin at `5619e29` — DA SIGN (precision-only)

**Pin**: `5619e29be33ff1bf6e580ba3662a870e75dd3908` (HEAD). `git diff 9609af5..5619e29` changes only `submission/paper/main.tex` Limitations wording, `submission/supplementary/phase_iii_protocol.tex` Table 3 GDN L=128 range (`2.49--2.66` -> `2.53--2.66`), package/report metadata, and the rebuilt PDFs; no result artifact, manifest, or checkpoint changed.

Re-verified at this pin:

- P6-v5 geometric mean **4.7741150393571194**, CI **[4.602605616046651, 4.939553612859275]**; conventional median **4.834215434448113**, CI **[4.678285697554899, 5.0371370271749925]**. Paper still says geometric-mean at `main.tex:37/:185/:221`; no stale `median 4.774` / `median 4.77`.
- GDN-340M v6 **2.621092089657426** [2.593836780498980, 2.650437380571993], median **2.604731369769510** [2.564496492275113, 2.641127272463599]; **50/50** correctness, **5/5** full-state.
- Kestrel **2.781563759265050** [2.748161434265401, 2.817290450139377], median **2.744659975890821** [2.703641439404279, 2.806247909495721]; **50/50** correctness, **5/5** full-state. Both gates remain `SYSTEM_GATE_SUPPORTED`; separate/unpooled.
- Supplementary Table 3 L=128 range **2.53--2.66** is supported by `gdn340m_amortization_v2_20261209_033520.json` `summary.128.by_n` ratio medians 2.661198 / 2.654794 / 2.528097 (N=16/64/128).
- `paper/main.tex` and `submission/paper/main.tex` are byte-identical, SHA256 `03F14110682F3E0F0BA8509601124D46C7C3C179F3B0CBC4A2A6515D5309784F`.
- Main PDF: **7 pages, 173,524 B, SHA256 `22ACA0E4519F01BB78246EECC1FF83C1EF81F1BBD30A1A3B4C626BD9FCA075D5`**; `main.log:983`.
- Supplementary: **2 pages, 83,328 B, SHA256 `1CF67CD652E105136973A319828F8FF35D81A34E95FD8EF598444CC987BE5A78`**; `phase_iii_protocol.log:532`.
- Phase III manifests still verify **29/29** and **21/21** at HEAD; checkpoint SHAs unchanged.

**DA SIGN for the final package at `5619e29`.** The precision fixes introduce no numeric or statistical change; the §6 LOW notes remain non-blocking.

---

## 9. Independent re-derivation — DA final package sign (PDF build `5619e29`, HEAD `0e45f58`)

**Pin**: content/PDF build `5619e29be33ff1bf6e580ba3662a870e75dd3908`; current HEAD `0e45f58d289596a9d047e8cbf755b5720667a1a7` (docs-only metadata sync). `git diff 5619e29..0e45f58` touches only `submission/README.md:4`, `submission/artifacts/ARTIFACT_DECLARATION.md:4`, `reviews/package_audit_v2.4_20261209.md`, and the five role reviews; the two PDFs, both `.tex` sources, and both manifests are byte-identical at the two pins (verified with `git show`). This section re-derives §8 from the raw per-seed rows and the per-length WP6 cells rather than restating aggregate fields.

| Check | Independent recomputation | Paper | Result |
|---|---|---|---|
| P6-v5 geometric mean, 50 per-seed TPOT ratios | **4.774115039357119** | 4.774× geomean (`main.tex:185`); 4.77× (`:37`, `:221`) | PASS |
| P6-v5 conventional median + seeded bootstrap | **4.834215434448113** [**4.678285697554899, 5.0371370271749925**], 10,000 resamples, `random.Random(20261205)`, order stats 250/9750 | 4.834× [4.678, 5.037] (`:185`) | PASS |
| GDN-340M v6 geomean / median | **2.621092089657426** [2.593836780498980, 2.650437380571993] / **2.604731369769510** [2.564496492275113, 2.641127272463599] | 2.621 [2.594, 2.650]; 2.605 [2.564, 2.641] (`:186`) | PASS |
| Kestrel geomean / median | **2.781563759265050** [2.748161434265401, 2.817290450139377] / **2.744659975890821** [2.703641439404279, 2.806247909495721] | 2.782 [2.748, 2.817]; 2.745 [2.704, 2.806] (`:186`) | PASS |
| Gates / correctness | both `SYSTEM_GATE_SUPPORTED`; correctness, full-state, health true; 50/50 and 5/5 each | same (`:186`) | PASS |

Evidence: raw rows `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_full_v5_20261208_224416.json` (`results[].baseline_two_pass.decode_wall_ms_per_token / graph_fused_conv.decode_wall_ms_per_token`) and `:17951` aggregate; `p6_gate_derivation_v5_20261208_224416.json`; `gdn340m_gate_v6_20261209_031444.json`; `kestrel_gate_20261209_035626.json`.

**Supplement Table 3, all cells (not only L=128).** GDN decode 2.53–2.66 / 2.53–2.61 / 2.49–2.53; Kestrel 2.64–2.71 / 2.57–2.64 / 2.48–2.55; GDN prefill 4.27/16.33/32.63 s, capture 20.1/19.5/23.3 ms, break-even 1.31/1.23/1.52; Kestrel prefill 4.05/16.50/32.66 s, capture 23.8/20.6/23.5 ms, break-even 1.46/1.30/1.55. Source `gdn340m_amortization_v2_20261209_033520.json` and `kestrel_amortization_v2_20261209_043621.json` (`summary.L.by_n`, N=16/64/128). The v2.4 `2.49 -> 2.53` edit is correct: the old L=128 bound was below the true minimum (2.528097). Rows appear at `submission/supplementary/phase_iii_protocol.tex:73-75`.

**Supplement artifact-index hashes** all match the files on disk: manifest v4 `213a75a4...6150`, Kestrel manifest `f8e84af0...ef71`, GDN confirmatory `c8456d75...9ee9`, GDN gate `59309afb...8a53`, Kestrel confirmatory `cec00080...8fa2`, Kestrel gate `c5690a5a...73f8`.

**No pooled/composed number.** `main.tex:186` ("never pooled; no composition with E4 4.774× or Phase I 1.809×"), `:189` ("never composed"), and supplement `phase_iii_protocol.tex:115` state the boundary. Both extracted PDFs were searched for the arithmetic candidates (2.70 checkpoint mean; 7.29/12.51/13.28 products; 2.69/4.84/5.04 near-roundings): zero standalone hits. The `2.71`/`4.83` substrings that do occur are legitimate reported values (WP6 range `2.64-2.71`, median lower bound `2.704`, conventional median `4.834`), not pooled figures.

**LOW (metadata) — CLOSED at `0e45f58`**: at `5619e29`, `submission/README.md:4` and `submission/artifacts/ARTIFACT_DECLARATION.md:4` still pinned `9609af5`, whose PDF blobs are `6BEB560D...`/173,502 B and `4CD90815...`/83,329 B, while both pages cited `22ACA0E4...`/`1CF67CD6...`. `0e45f58` repoints both to `5619e29` (PDF build), so the declared commit now matches the verified blobs. No numeric claim was affected.

**PASS — DA SIGN for v2.4 (PDF build `5619e29`, final docs HEAD `0e45f58`).** Main PDF **7 pages, 173,524 B, SHA256 `22ACA0E4519F01BB78246EECC1FF83C1EF81F1BBD30A1A3B4C626BD9FCA075D5`** (`main.log:983`); supplementary **2 pages, 83,328 B, SHA256 `1CF67CD652E105136973A319828F8FF35D81A34E95FD8EF598444CC987BE5A78`** (`phase_iii_protocol.log:532`); P6 **4.774** geomean / conventional median **4.834 [4.678, 5.037]**; GDN **2.621 [2.594, 2.650]**; Kestrel **2.782 [2.748, 2.817]**; manifests **29/29** and **21/21**; no pooled or composed number.
