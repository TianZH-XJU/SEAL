# Fact-check report — §5 Results and Analysis (`paper-new/main.tex`)

**Checker scope**: `\section{Results and Analysis}` (main.tex L169) through the line before `\section{Conclusion}` (L250), including the section's tables (in this build: Table 3 `tab:speed`, Table 4 `tab:correct`, Table 5 `tab:request`) and the two new sentences at L224 and L176.
**Mode**: read-only. No source or artifact file was modified; only this report was written.

## Build identity

| Item | Expected | Observed | Verdict |
|---|---|---|---|
| `main.pdf` size | 322,979 B | 322,979 B | PASS |
| `main.pdf` SHA256 | 71ED8029…CAFEF | 71ED8029C2D78E7650F5A89FCFD1B04A7F4F617A69AD378EDF0A01D2908CAFEF | PASS |
| Pages | 10 | 10 page objects; `/Type /Pages … /Count 10` | PASS |
| Audited text present in build | new sentences | `pdftotext` finds "9.93 vs 9.94 ms/token" and "1.127×2.468 rounds to 2.781" in the PDF | PASS |

## Sources checked

- `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`, `E34_KESTREL_RUNTIME_EVIDENCE.md`, `E36_REAL_REQUEST_EVIDENCE.md`
- `EXPERIMENT_LOG.md` E33 entry (L493–513)
- `triadic-gdn-inference/results/phase_iii/`:
  - `gdn340m_confirmatory_v6_50seed_20261209_030655.json`, `kestrel_confirmatory_50seed_20261209_034848.json`
  - `gdn340m_full_state_v6_20261209_031353.json`, `kestrel_full_state_wp5_20261209_035538.json`
  - `gdn340m_oracle_parity_state_20261209_021055.json`, `kestrel_oracle_parity_20261209_034455.json`
  - `gdn340m_canonical_prefill_v3_20261209_023642.json`, `kestrel_canonical_prefill_v2_20261209_034535.json`
  - `gdn340m_real_request_{L128,L512,L1024}_*.json`, `kestrel_real_request_{L128,L512,L1024}_*.json`
  - `gdn340m_amortization_v2_20261209_033520.json`, `kestrel_amortization_v2_20261209_043621.json` (capture cost)
- Code: `scripts/p8_gdn340m_four_arm.py` (metric, digest, arm definitions), `scripts/p8_gdn340m_real_request.py` (`tensor_ms` definition)

## Requested checks

| # | Item | Verdict | Note |
|---|---|---|---|
| 1 | Headline ratios, medians, sensitivity | **PASS** | Every value reproduces exactly from the two confirmatory JSONs. |
| 2 | A1/A2 range; A3/A2 ratios | **PASS** | 1.056–1.127; A3/A2 geomeans recompute to 2.3280/2.4683. |
| 3 | New two-checkpoint sentence | **PASS values / P2 inference** | All four ms values are exact; the causal gloss is only valid on the medians (P2-1). |
| 4 | New displayed-precision sentence | **PASS** | 1.127×2.468 = 2.781436 → 2.781; honest clarification, no red-line composition. |
| 5 | Correctness/health details | **PASS** | All counts, seeds, row totals, memory, and FLA rel-L2 values reproduce. |
| 6 | Request study and `tab:request` | **PASS** | All cells, ranges, prefill times, shares, and the corrected formula reproduce. (The brief calls it "Table 4"; in this build it is Table 5.) |
| 7 | Composition / quality framing | **PASS** | No E4 or Phase I numbers anywhere in `main.tex`; E36 is framed as exploratory; no quality non-inferiority claim. |

---

## Findings

### P0 (fatal)

None.

### P1 (must fix)

None. Every number in the section traces to the audited JSONs or the signed evidence documents; the two new sentences introduce no unsourced value.

### P2 (minor / wording / estimator)

**P2-1 — The new two-checkpoint sentence explains the headline ratio with a different estimator.**
- Quote (L224): *"The graph path lands at almost the same absolute TPOT on both (9.93 vs 9.94 ms/token); Kestrel's larger ratio comes from its slower eager baseline (27.28 vs 25.92)."*
- Evidence: the four values are exact medians (A0 25.9201/27.2779, A3 9.9316/9.9393 ms). Ratio of medians: 2.6099 (GDN) vs 2.7444 (Kestrel), so on medians the sentence is nearly exact (A3 medians are equal, A0 differs). But the headline ratios are paired geometric means (2.6211 vs 2.7816), and under that estimator the A2/A0 factors are essentially equal (1.1259 vs 1.1269) while the A3/A2 factors differ (2.3280 vs 2.4683). The paragraph at L164 itself warns that "column ratios need not equal the paired geometric mean".
- Why it matters: a reader can take the sentence as explaining why Kestrel's headline 2.782 exceeds 2.621; the paired decomposition attributes that excess to the graph increment, not to the eager baseline.
- Proposed fix: either mark it as a median observation (*"on the medians, Kestrel's larger ratio tracks its slower eager path (A0 27.28 vs 25.92 ms/token)"*) or state both facts (*"the graph path lands at almost the same absolute TPOT (9.93 vs 9.94), while Kestrel's eager arms are slower (A0 27.28 vs 25.92; A2 24.32 vs 22.85)"*).

**P2-2 — "token sequences still agree on 49–50/50" is ambiguous and is false at token level.**
- Quote (L202): *"…while token sequences still agree on 49--50/50."*
- Evidence: the count is seed-level: `baseline_two_pass` differs from the graph path on exactly 1/50 seeds per checkpoint (GDN 20266841; Kestrel 20266448) and `fused_eager` on 0/50 (GDN) and 1/50 (Kestrel 20266448) → 49/50 or 50/50 seeds. On the divergent seeds the token sequences are *not* 49–50/50 identical: GDN seed 20266841 agrees on 10/16 tokens, Kestrel seed 20266448 on 15/16.
- Why it matters: "/50" implies seeds, but the phrase "token sequences agree" can be read as per-token agreement.
- Proposed fix: *"token sequences are identical on 49–50 of the 50 seeds"* (optionally noting 10/16 and 15/16 tokens on the divergent seeds).

**P2-3 — Capture cost range and two-token repayment use the total A0→A3 saving, not the graph increment, and the 20–25 ms range is narrower than the evidence.**
- Quote (L227): *"Graph capture costs 20--25 ms and is excluded from TPOT. The median TPOT difference is 15.99 ms/token on GDN-340M (25.92 to 9.93) and 17.34 ms/token on Kestrel (27.28 to 9.94), so by arithmetic on the reported medians the capture cost is repaid within two decoded tokens…"*
- Evidence: E36 captures are 20.5–24.5 ms and E34 WP6 says 20.6–23.8 ms, but the `*_amortization_v2_*.json` capture values span **18.23–29.36 ms** (GDN) and **18.39–29.15 ms** (Kestrel). Also, the 15.99/17.34 ms figures are A0→A3 differences (they include the kernel gains); the A3→A2 median differences are **12.92** and **14.38 ms/token**. With the observed maximum capture (29.36 ms), two tokens of the graph-only increment (25.84 ms) do not repay it; two tokens of the total difference (31.98 ms) do.
- Why it matters: the arithmetic is transparent and correctly performed on the quoted medians, but it attributes kernel gains to capture amortization, and the capture range hides the tails.
- Proposed fix: *"Graph capture costs about 20–25 ms in the request study (18–29 ms across the amortization runs)… two tokens of the total A0→A3 saving repay it"*, or use the A3→A2 increment and state the max capture.

**P2-4 — "reduction-order effects" is an interpretation, not an isolated cause.**
- Quote (L202): *"These divergences are reduction-order effects, not replay effects: A0/A1 use different reduction orders, so their per-layer S/C digests differ on all 50 seeds…"*
- Evidence: graph vs A2 is exact 50/50, so the divergences are indeed not replay effects. But A0→A2 changes the recurrent kernel, the tile configuration, and the convolution path; A1→A2 changes the convolution path. Floating-point non-associativity is a plausible explanation, but no isolation run attributes the differences to reduction order specifically.
- Proposed fix: *"are consistent with floating-point reduction-order differences"* (keep the exactness scope to graph vs A2, which is correct).

### Observations (no action requested)

- `tensor_ms` is the wall time of the first `torch.tensor(ids, device="cuda")` (script L97–99), i.e. the first H2D transfer, which implicitly initializes the CUDA context. The L230 phrase "first host-to-device (H2D) transfer and context-initialization term" is defensible, but the context-initialization part is implicit, not separately measured.
- Kestrel L=128 prefill appears as 10.94 s, 4.00 s, and 4.34 s in three `phase_iii` request artifacts; the paper cites E36's 4.34 s. The study is explicitly n=1/cell, so this is acceptable, but the "4.2–4.3 s" range is one sample, not a stable estimate.

---

## Item-by-item verification evidence

### 1. Headline speedups, medians, sensitivity (L173, Table 1) — PASS

| Claim | Paper | JSON / evidence | Verdict |
|---|---|---|---|
| GDN A3/A0 geomean [CI] | 2.621 [2.594, 2.650] | 2.62109 [2.59384, 2.65044] | PASS |
| Kestrel A3/A0 geomean [CI] | 2.782 [2.748, 2.817] | 2.78156 [2.74816, 2.81729] | PASS |
| GDN A0 median TPOT | 25.92 | 25.9201 | PASS |
| GDN A3 median TPOT | 9.93 | 9.9316 | PASS |
| Kestrel A0 median TPOT | 27.28 | 27.2779 | PASS |
| Kestrel A3 median TPOT | 9.94 | 9.9393 | PASS |
| GDN median-of-ratios [CI] | 2.605 [2.564, 2.641] | 2.60473 [2.56450, 2.64113] | PASS |
| Kestrel median-of-ratios [CI] | 2.745 [2.704, 2.806] | 2.74466 [2.70364, 2.80625] | PASS |
| Paired seeds | 50 per checkpoint | 50 unique seeds, 20266802–51 / 20266402–51 | PASS |

The sentence "the ratios of those medians differ slightly from the headline paired geometric means" is correct (25.92/9.93 = 2.610; 27.28/9.94 = 2.744).

### 2. Kernel plateau and graph increment (L176, L179) — PASS

- A1: 1.05646 [1.04211, 1.07115] (GDN), 1.05913 [1.04630, 1.07228] (Kestrel) → "1.06".
- A2: 1.12590 [1.11091, 1.14131] (GDN), 1.12692 [1.11014, 1.14500] (Kestrel) → "1.13".
- A3/A2: geomean recomputed from per-seed ratios 2.32800 (GDN) and 2.46829 (Kestrel); paired bootstrap gives [2.3065, 2.3525] and [2.4436, 2.4951], matching the signed values [2.306, 2.351] / [2.443, 2.495] within bootstrap-quantile noise.
- "A0–A2 do not use graph capture": `graph_capture` is `False` for A0–A2 and `True` for A3 in all 200 rows per checkpoint.
- "A2→A3 is identical in kernels": both arms are `mode=fused, use_fused_conv=True`; only `use_graph` differs (`p8_gdn340m_four_arm.py` ARMS).

### 3. New two-checkpoint sentence (L224) — values PASS, inference P2

All four values verified (see P2-1). The inference holds for ratio-of-medians but not for the paired geomeans that produce the headline numbers.

### 4. New displayed-precision sentence (L176) — PASS

- 1.127 × 2.468 = 2.781436 → 2.781. Correct.
- Unrounded factors: 1.1258987 × 2.32800 = 2.62109 → 2.621; 1.1269192 × 2.46829 = 2.78156 → 2.782. Correct.
- Red-line analysis: this is an identity between two paired ratios of the *same* run and checkpoint (A3/A0 = (A2/A0)(A3/A2)), not a composition of independent experiments. The E35 red line forbids composition with E4 4.774× or Phase I 1.809×; neither number appears anywhere in `main.tex`. The paper does not assert 2.781 as a result; it explicitly says the decomposition uses unrounded factors. This is an honest clarification, and keeping it is preferable to silently showing a product that does not reproduce at displayed precision.

### 5. Correctness and health (L202, L224, Table 4) — PASS

| Claim | Paper | JSON | Verdict |
|---|---|---|---|
| Graph vs A2 (tokens + digest + first logit) | 50/50 | 50/50 both checkpoints | PASS |
| A0 token divergence | 1/50 each | 1/50; GDN 20266841, Kestrel 20266448 | PASS |
| A1 token divergence | 0/50, 1/50 | 0/50 GDN; 1/50 Kestrel 20266448 | PASS |
| A0/A1 state-digest differences | all 50 | `state_chain` differs 50/50 for both A0 and A1 | PASS |
| A0 first-logit differences | 48/50, 40/50 | 48/50, 40/50 | PASS |
| A1 first-logit differences | 13/50, 14/50 | 13/50, 14/50 | PASS |
| Token agreement | 49–50/50 | 49 or 50 seeds (P2-2 on wording) | PASS |
| Full state | 5/5, rel-L2 0 | `n_seeds=5`, `n_pass=5`, max rel-L2 0.0 (logits/S/C) | PASS |
| Full-state comparison counts | 600 S, 600 C, 25 logits | 5 seeds × 5 steps × 24 layers = 600; 5 × 5 = 25 logits | PASS |
| Arm rows | 200 per checkpoint | 200 rows; pointer/finite/all-steps 200/200 | PASS |
| Decode peak allocation | 1,658 MiB | `peak_memory_mib=1658` both | PASS |
| State chain | 17 digests of 8 per-layer scalars | chain length 17; digest = 8 scalars × 24 layers | PASS |
| FLA GDN rel-L2 | 1.83e-6/9.46e-7/5.85e-7 | 1.8317e-6 / 9.4631e-7 / 5.8480e-7 | PASS |
| FLA Kestrel rel-L2 | 6.26e-7/8.11e-7/5.12e-7 | 6.2597e-7 / 8.1081e-7 / 5.1162e-7 | PASS |
| Top-1 / tolerance | 100% / 1e-2 | `top1_agree=True`; tolerance 0.01 | PASS |

### 6. Request study and `tab:request` (L230, Table 5 in this build) — PASS

- Raw request ratios: N=16 1.0073–1.05897; N=128 1.05637–1.38653 → "1.007–1.386".
- Corrected `(eager+tensor)/(graph+tensor)`: min 1.0072 (GDN L=1024, N=16), max 1.3486 (GDN L=128, N=128) → "1.007–1.349"; the minimum is unchanged, the maximum falls from 1.386.
- `tensor_ms`: 604.1, 608.3, 611.0 (GDN); 1294.1, 605.6, 577.0 (Kestrel) → "about 0.6–1.3 s".
- Cold ratios: 1.0058–1.1981 → "1.006–1.198".
- Prefill: 4.243/17.335/33.936 s (GDN), 4.340/16.895/34.123 s (Kestrel) → "4.2–4.3 / 16.9–17.3 / 33.9–34.1".
- N=16 decode saving: 250.6–304.1 ms → "0.25–0.30 s".
- Prefill share, eager request: N=16 90.7–98.8% → "91–99%"; N=128 55.1–91.1% → "55–91%". Graph request N=128: 76.3–96.3% → "76–96%".
- Request table (`tab:request`, Table 5 in this build): all 12 reported cells match `request_speedup`; all 12 corrected cells match `(eager+tensor)/(graph+tensor)` to the displayed 3 decimals (e.g., GDN 128/16: 1.0590/1.0519; Kestrel 128/128: 1.3775/1.3072).

### 7. Composition, quality, and E36 framing (L224, L230, L253, L257–261) — PASS

- `grep` over the whole `main.tex` for `4.774` and `1.809`: no matches. No composition with E4 or Phase I.
- E36 is described as "the exploratory request study", "a convenience sample, not a benchmark", "not a paper claim" (table caption), and "we do not treat the request result as a significant system gain".
- Quality: "does not establish output quality" (L202), "We do not claim quality non-inferiority" (L253), and the limitations repeat that non-inferiority is unproven.

---

## Final verdict

**PASS** — no P0/P1. All headline numbers, confidence intervals, medians, sensitivity estimates, correctness counts, seeds, memory figures, FLA rel-L2 values, request-study cells and derived ranges reproduce from the audited artifacts. Four P2 wording/estimator notes (P2-1 to P2-4) are recommended before submission but do not block the section.
