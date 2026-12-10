# Fact-check report — §4 Experiments (`paper-new/main.tex`)

**Checker scope**: `\section{Experiments}` (main.tex L124) through the line before `\section{Results and Analysis}` (L169), plus the tables/numbers the section points to (Table 2 `tab:models`, Table 3 `tab:speed`, Table 4 `tab:correct`).
**Mode**: read-only. No source file was modified.

## Build identity

| Item | Expected | Observed | Verdict |
|---|---|---|---|
| `main.pdf` size | 320,644 B | 320,644 B | PASS |
| `main.pdf` SHA256 | A8D7BADF…167FB90C | A8D7BADF083851C3C8DDA68BDA0946615FB689380D3781C974C20CCA167FB90C | PASS |
| Pages | 10 | `main.log`: "Output written on main.pdf (10 pages, 320644 bytes)" | PASS |

## Sources checked

- `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`, `E34_KESTREL_RUNTIME_EVIDENCE.md`, `E36_REAL_REQUEST_EVIDENCE.md`
- `EXPERIMENT_LOG.md` E33 entry (L493–513)
- `results/phase_iii/`: `gdn340m_confirmatory_v6_50seed_20261209_030655.json`, `kestrel_confirmatory_50seed_20261209_034848.json`, `gdn340m_gate_v6_20261209_031444.json`, `kestrel_gate_20261209_035626.json`, `gdn340m_full_state_v6_20261209_031353.json`, `kestrel_full_state_wp5_20261209_035538.json`, `gdn340m_oracle_parity_state_20261209_021055.json`, `kestrel_oracle_parity_20261209_034455.json`, `gdn340m_wp0_geometry_v2_20261209_023628.json`, `kestrel_wp0_geometry_v2_20261209_034427.json`, amortization v2 JSONs
- `src/models/gdn340m_arena.py`, `src/models/static_state_arena.py`, `src/kernels/triadic_decode_two_pass.py`, `scripts/p8_gdn340m_four_arm.py`
- `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V6.md`, `PHASE_III_KESTREL_PROTOCOL.md`, `results/manifests/environment_manifest.json`, `results/manifests/phase_iii_gdn340m_manifest_v4.json`
- `paper-new/main.aux`, `main.log`, and the PDF text extracted with `pdftotext`.

---

## Findings

### P0 (fatal)
None.

### P1 (must fix)
None. Every headline number, CI, SHA, seed range, geometry value, and count in the section reproduces from the audited JSONs (see verification table below).

### P2 (minor / wording / traceability)

**P2-1 — "all arms share the same sequence" is not literally true after a numerical divergence.**
- Quote (L128): *"Confirmatory inputs are 128 tokens sampled uniformly from the vocabulary with a fixed seed per run; the number of decode steps is fixed, and all arms share the same sequence, so random tokens isolate the runtime path rather than language quality."*
- Also (L152): *"All four arms use the same model, canonical prefill cache, tokens, precision, decode length, and warmup schedule."*
- Evidence: all arms start from the same 128-token prompt, the same 127-token canonical cache and the same first decode token, but generated tokens diverge: `baseline_two_pass` differs from the graph path on 1/50 seeds (GDN 20266841; Kestrel 20266448) and `fused_eager` on 1/50 (Kestrel 20266448) — confirmed in both confirmatory JSONs and already stated in Table 4 / the Results paragraph. After the first divergent token the arms no longer consume the same sequence.
- Why it matters: the sentence is used to justify that random tokens isolate the runtime path. The justification still holds for the *input* distribution, but the wording overstates identity of the executed sequence.
- Proposed fix: *"all arms start from the same input sequence and run the same number of decode steps"* (and at L152: *"the same starting tokens"*).

**P2-2 — "Pilot runs" mislabels the quarantined confirmatory runs.**
- Quote (L167): *"Pilot runs that failed the protocol were discarded before it (prefill misalignment; arm-order or gate bugs; concurrent GPU load from an unrelated audit), all logged in the artifact manifest."*
- Evidence: `phase_iii_gdn340m_manifest_v4.json` quarantine list: v1 misaligned smoke/full-state + 50-seed confirmatory + gate; v2 confirmatory + full-state + fail-open gate; v3 confirmatory; v4 confirmatory + gates v4/v4b (v4b is post-hoc); v5 50-seed confirmatory (concurrent load). Only `gdn340m_pilot_10seed_20261209_014028.json` is a pilot. E32 §7 lists the same v1–v5 quarantine.
- Why it matters: a reader could think the reported run followed only small pilots, when five full confirmatory attempts were examined and quarantined first. The reasons given are correct; the label is not.
- Proposed fix: *"Earlier runs (v1–v5) were quarantined before the reported run (misaligned prefill; arm-order/gate defects; a post-freeze gate fix; concurrent GPU load from an unrelated audit); all are logged in the artifact manifest."*

**P2-3 — Graph-capture cost range "20–25 ms" is narrower than the Phase III evidence.**
- Quote (L161): *"Graph capture costs about 20--25 ms and appears only in the cold-start rows of the request study."* Repeated in Results (L227): *"Graph capture costs 20--25 ms and is excluded from TPOT."*
- Evidence: E36 L17 says 20–25 ms, but the amortization v2 JSONs give `capture_ms` 18.23–29.36 ms (GDN) and 18.39–29.15 ms (Kestrel), with L=128 medians 20.15 / 23.77 ms; E33 WP6 says 19–23 ms and E34 WP6 says 20.6–23.8 ms. The 20–25 ms figure traces only to the exploratory request study.
- Why it matters: the lower and upper tails are cut off, and an E36 exploratory number is quoted in the protocol subsection as if it were a confirmed cost.
- Proposed fix: *"Graph capture costs about 20 ms at the median (18–29 ms across amortization runs; E36 measured 20–25 ms)…"* and cite the amortization artifact.

**P2-4 — "200 arm rows" is per checkpoint, not in total.**
- Quote (L158): *"Health is pointer stability and finiteness over all 200 arm rows, and memory is `max_memory_allocated`."*
- Evidence: each confirmatory JSON contains 50 seeds × 4 arms = 200 rows (`pointer_stable`, `logits_finite`, `all_steps_finite` all 200/200); with two checkpoints there are 400 rows. Table 4's caption says "200 rows are 50 seeds × 4 arms" and the Results paragraph says "All 200 arm rows per checkpoint".
- Why it matters: minor ambiguity only; the numbers are correct per checkpoint.
- Proposed fix: *"over all 200 arm rows per checkpoint"*.

**P2-5 — The shipped build's log still carries a rerun warning.**
- Quote (`main.log` L976): *"LaTeX Warning: Label(s) may have changed. Rerun to get cross-references right."*
- Evidence: the extracted PDF text contains no `??` and every reference resolves (Table 1–5, Sections 2/3/4/5; `main.aux` has `tab:contract`=1, `tab:models`=2, `tab:speed`=3, `tab:correct`=4, `tab:request`=5). So the content is consistent, but the warning means the last pass saw a label change.
- Why it matters: build hygiene only; a reviewer recompiling will not reproduce this exact PDF anyway.
- Proposed fix: rerun `pdflatex` until the warning disappears and re-pin the resulting PDF hash (note this changes the build SHA).

### Adjacent observation (outside the strict §4 scope; recorded, not counted)

- Results L202: *"These divergences are reduction-order effects, not replay effects…"* The divergence counts are exact (verified: A0 first-logit differ 48/50 GDN, 40/50 Kestrel; A1 13/50, 14/50; state chains 50/50; token agreement 49–50/50), but the *cause* is an inference: A0 differs in kernel and tiles, and A1 differs from A3 in the convolution path as well as reduction order. Suggest *"consistent with reduction-order differences"* rather than asserting the cause.

---

## Number-by-number verification

All values below were read from the audited JSONs; the filenames are the ones listed above. "PASS" means the paper's value equals the evidence value at the paper's precision.

| Claim (location) | Paper | Evidence | Verdict |
|---|---|---|---|
| Geometry (L128, Table 2) | 24 layers, H=4, D=256, E=1, C_ch=3072, conv width 4, vocab 32k | geometry JSONs: `n_layers=24, H=4, E=1, D=256, C=3072, conv_size=4`; lm_head `[32000,1024]` | PASS |
| GDN checkpoint SHA | `57845cde...e41551` | `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` | PASS |
| GDN config / tokenizer SHA | `23021837...` / `1d5b9634...` | `23021837b638…` / `1d5b9634c23b…` | PASS |
| Kestrel checkpoint SHA | `9a4ef958...65f52` | `9a4ef95877…28c65f52` | PASS |
| Kestrel config / tokenizer SHA | `69958e38...` / `a2699839...` | `69958e383607…` / `a2699839c243…` | PASS |
| Seed ranges (Table 2) | confirm 20266802–51 / full 20266902–06; Kestrel confirm 20266402–51 / full 20266502–06 | confirmatory `metadata.seeds`; gate `full_state.seeds` | PASS |
| State pool (Table 2) | S 24 MiB + C 0.84 MiB | S: 24×4×1×256×256×4 B = 25,165,824 B = 24 MiB; C: 24×3×3072×4 B = 884,736 B = 0.84375 MiB | PASS |
| Decode peak allocation (Table 2/4, L202) | 1,658 MiB | `peak_memory_mib = 1658` in both confirmatory JSONs | PASS (smoke runs report 1,681 MiB; a "(confirmatory run)" qualifier would avoid confusion) |
| Tile config (L152) | A0 `block_v=8,num_warps=4`; A1–A3 `16,8` | `gdn340m_arena.py` L124 fused 16/8, L133 two-pass 8/4; `ARMS` map | PASS |
| Prefill / first decode / steps (L161) | 127-token prefill, 128th prompt token first, 16 steps | `canonical_prefill(prompt[:, :-1])`, `first_token = prompt[0,-1]`, `n_tokens=16` | PASS |
| Warmups (L161) | six = 3 base + 3 capture/eager | `run_arm` 3 + 3 (`capture()` does 3 more for A3); protocol V6 L16 | PASS |
| Gate (L164) | 1.2× | protocol V6 L33 "CI lower > 1.2"; gate `rule` | PASS |
| A2 CI upper (L164) | 1.141 / 1.145 | 1.141314 / 1.145000 | PASS |
| 50 seeds + 5 full-state (L164) | per checkpoint | 50 confirmatory + 5 full-state seeds per checkpoint | PASS |
| 10,000-resample bootstrap (L158/164) | 10,000 | `n_bootstrap: 10000` in every aggregate entry | PASS |
| CV (L167) | 0.13–0.15% | graph-TPOT CV: GDN 0.1473%, Kestrel 0.1281% (population form 0.1456%/0.1265%) | PASS |
| A1 GDN/Kestrel | 1.056 / 1.059 | 1.056458 / 1.059135 | PASS |
| A2 GDN/Kestrel | 1.126 / 1.127 | 1.125899 / 1.126919 | PASS |
| A3 GDN/Kestrel | 2.621 / 2.782 | 2.621092 / 2.781564 | PASS |
| A3/A2 GDN/Kestrel (Table 1, Table 3) | 2.328 / 2.468 | recomputed per-seed paired GM 2.328000 [2.305929, 2.351417] / 2.468290 [2.443071, 2.495216] with the script's 10k percentile bootstrap (seed 20261205) | PASS |
| Median sensitivity (L173, L176) | 2.605 / 2.745 | 2.604731 / 2.744660 | PASS |
| Table 3 ms/token | 25.92, 24.53, 22.85, 9.93; 27.28, 25.92, 24.32, 9.94 | 25.9201, 24.5282, 22.8505, 9.9316; 27.2778, 25.9248, 24.3172, 9.9393 | PASS |
| Table 3 CIs | 1.056 [1.042,1.071] … 2.782 [2.748,2.817] | all round exactly from the aggregate JSON | PASS |
| Graph vs A2 | 50/50 | tokens/state chain/first-logit SHA all 50/50 on both checkpoints | PASS |
| A0/A1 divergence | 1/50 (20266841; 20266448), 0/50, 1/50 (20266448) | exact seed lists match both JSONs | PASS |
| Full-state | 600 S, 600 C, 25 logits, rel-L2 0.0 | counted 600/600, 600/600, 25/25 SHA-equal; max rel-L2 0.0 on both checkpoints | PASS |
| FLA oracle | 1.83e-6/9.46e-7/5.85e-7; 6.26e-7/8.11e-7/5.12e-7 | 1.8317e-6/9.4631e-7/5.8480e-7; 6.2597e-7/8.1081e-7/5.1162e-7; top-1 true; tolerance 1e-2 | PASS |

## Metrics subsection (L157–158) — definition check

| Check | Verdict | Evidence |
|---|---|---|
| TPOT = upper median (9th of 16 sorted step wall times) | PASS | `p8_gdn340m_four_arm.py` L135–138: `wall.sort(); wall[len(wall)//2]` = index 8 = 9th of 16; each `decode_wall_ms_per_token` equals the 9th sorted value of `wall_ms_all` |
| Speedup = geometric mean of the 50 paired per-seed A0/Arm ratios | PASS | L212: `base["decode_wall_ms_per_token"] / per[a]["decode_wall_ms_per_token"]`; `bootstrap_geo_ci` on the 50 ratios; aggregate `n_samples=50` |
| Bootstrap is paired and 10,000 resamples | PASS | resampling is over per-seed log-ratios (each ratio pairs arms within a seed); `n_boot=10000` |
| Median-of-ratios sensitivity is what is reported | PASS | `bootstrap_median_ci` over the same ratios; aggregate `median_ratio_vs_baseline` values match the paper |
| Correctness metrics described accurately | PASS | token agreement = `generated` equality; state digest = SHA over 8 per-layer scalars (norm/mean/max/min of S and C), 17 digests; first-logit SHA = `sha_tensor(first_logits)`; full-state = 5 seeds × 5 steps × 24 layers full logits/S/C rel-L2 |
| Health metrics described accurately | PASS | `pointer_stable`, `logits_finite`, `all_steps_finite` over 200 rows/checkpoint; memory = `torch.cuda.max_memory_allocated() // 1024**2` |

## Overstatement checks

| Claim | Verdict | Note |
|---|---|---|
| "the number of decode steps is fixed, and all arms share the same sequence, so random tokens isolate the runtime path" | P2 | Fixed steps and shared input are true; generated sequences diverge on 1/50 seeds (see P2-1). |
| "A0→A1 changes both state reads and tile configuration" | PASS | A0 two-pass reads S twice (kernel pass 1 + pass 2) at 8/4; A1 fused reads once at 16/8. The paper explicitly refuses to read 1.056× as pure fusion. |
| "A2→A3 is a clean graph increment" | PASS | A2 and A3 are both `fused` + fused conv at 16/8; only capture/replay differs; graph-vs-A2 is numerically exact 50/50 and 5/5. |
| "the FLA reference is a semantic oracle, not a speed baseline" | PASS | The FLA reference path is a CPU shim (`gdn340m_adapter.py` L1078 "CPU by default"); no speed comparison is made. |

## Leakage check

- No `4.774` (E4) and no `1.809` (Phase I) anywhere in `main.tex`; the section never composes them with 2.621/2.782. PASS.
- No E36 request-level speedup is used as a confirmatory claim. The only E36 number in §4 is the capture cost 20–25 ms (P2-3). The request table in Results is explicitly exploratory, n=1/cell, "not a paper claim". PASS with P2-3.

## Cross-reference check

- Table 1 (`tab:contract`, L105), Table 2 (`tab:models`, L128), Table 3 (`tab:speed`, L164 and L173), Table 4 (`tab:correct`, L202), Table 5 (`tab:request`, L230): all referenced in text. PASS.
- `sec:experiment` (Section 4, referenced L90), `sec:results` (Section 5, referenced L102), `sec:methods` (Section 3, L37), `sec:related` (Section 2, L37): all resolve in `main.aux` and in the PDF text. PASS.
- PDF text contains no unresolved `??`; the only build warning is the rerun warning in P2-5.

## Verdict

No P0 or P1 issues: every numeric claim, SHA, seed range, geometry value, CI, count, and statistical definition in §4 reproduces from the audited artifacts, and the three claims singled out for overstatement risk are either accurate or already explicitly qualified by the paper. Five P2 wording/traceability fixes are recommended (P2-1 through P2-5).

**PASS**
