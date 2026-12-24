# Fact-check audit (English) — `paper-new/main.tex`

**Date**: 2026-12-10
**Role**: fact-checking reviewer (read-only on the paper; no paper file was modified)
**Paper**: `D:\experiment-tzh\paper-new\main.tex`
**Compiled PDF**: `main.pdf`, 9 pages, SHA256 `86E865FBAAE7DEAB2B7EB2727C9F36121F83A99E1454FF7ED87519BECCEB60EA`
**Report**: `D:\experiment-tzh\paper-new\audit_en_facts.md`

## Sources and method

Evidence documents read:

- `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`
- `submission/artifacts/E34_KESTREL_RUNTIME_EVIDENCE.md`
- `submission/artifacts/E36_REAL_REQUEST_EVIDENCE.md`

Where the evidence documents do not carry a number, I recomputed it from the raw artifacts:

- `triadic-gdn-inference/results/phase_iii/gdn340m_confirmatory_v6_50seed_20261209_030655.json`
- `triadic-gdn-inference/results/phase_iii/kestrel_confirmatory_50seed_20261209_034848.json`
- `triadic-gdn-inference/results/phase_iii/gdn340m_full_state_v6_20261209_031353.json`
- `triadic-gdn-inference/results/phase_iii/kestrel_full_state_wp5_20261209_035538.json`
- `triadic-gdn-inference/results/phase_iii/gdn340m_oracle_parity_state_20261209_021055.json`
- `triadic-gdn-inference/results/phase_iii/kestrel_oracle_parity_20261209_034455.json`
- `triadic-gdn-inference/results/phase_iii/gdn340m_gate_v6_20261209_031444.json`
- `triadic-gdn-inference/results/phase_iii/kestrel_gate_20261209_035626.json`
- `triadic-gdn-inference/results/phase_iii/{gdn340m,kestrel}_real_request_L{128,512,1024}_*.json`
- `triadic-gdn-inference/results/phase_iii/gdn340m_arena_smoke_aligned_20261209_015941.json`, `gdn340m_isolation_20261209_020949.json`, `gdn340m_graph_stress_20261209_015906.json`
- `triadic-gdn-inference/results/manifests/environment_manifest.json`, `gdn340m_wp0_geometry_v2_20261209_023628.json`
- Source: `src/models/gdn340m_arena.py`, `src/models/static_state_arena.py`, `src/kernels/fused_conv_update.py`, `scripts/p8_gdn340m_four_arm.py`, `scripts/p8_gdn340m_real_request.py`, `scripts/p8_gdn340m_oracle_parity.py`

I extracted every number and factual assertion from `main.tex` and compared it with these sources; for derived quantities (medians, geometric means, CV, prefill shares, ratios) I recomputed from the JSON.

## Overall result

| Severity | Count | Meaning |
|---|---|---|
| P0 | 0 | no false or contradicted factual/numeric claim found |
| P1 | 2 | scope/attribution wording that overstates the evidence |
| P2 | 8 | terminology, truncation, or context omissions |

Every quantitative value in the paper matched the evidence within the paper's rounding. The issues below are about what the numbers are said to establish, not about the numbers themselves.

---

## 1. Speedups, confidence intervals, medians

| Claim in `main.tex` | Evidence / recomputation | Source | Status |
|---|---|---|---|
| GDN A1 1.056 [1.042, 1.071] | 1.056458 [1.042111, 1.071152] | `gdn340m_confirmatory_v6` aggregate | match |
| Kestrel A1 1.059 [1.046, 1.072] | 1.059135 [1.046303, 1.072280] | `kestrel_confirmatory` aggregate | match |
| GDN A2 1.126 [1.111, 1.141] | 1.125899 [1.110905, 1.141314] | same | match |
| Kestrel A2 1.127 [1.110, 1.145] | 1.126919 [1.110143, 1.145000] | same | match |
| GDN A3 2.621 [2.594, 2.650] | 2.621092 [2.593837, 2.650437] | same | match |
| Kestrel A3 2.782 [2.748, 2.817] | 2.781564 [2.748161, 2.817290] | same | match |
| GDN A3/A2 2.328 [2.306, 2.351] | recomputed 2.328000 [2.30593, 2.35142] from the 50 per-seed ratios | per-seed TPOTs | match |
| Kestrel A3/A2 2.468 [2.443, 2.495] | recomputed 2.468290 [2.44307, 2.49522] | per-seed TPOTs | match |
| GDN median sensitivity 2.605 [2.564, 2.641] | 2.604731 [2.564496, 2.641127] | `median_ratio_vs_baseline` | match |
| Kestrel median sensitivity 2.745 [2.704, 2.806] | 2.744660 [2.703641, 2.806248] | same | match |
| Kernel-only CI upper 1.141 / 1.145 | A2 upper CI 1.141314 / 1.145000 | same | match |
| Gate 1.2× | protocol rule "graph vs baseline decode-TPOT CI lower > 1.2" | `*_gate_*.json`, `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V6.md` | match |
| Graph-path TPOT CV 0.13–0.15% | across-seed CV 0.1473% (GDN) and 0.1281% (Kestrel) | recomputed from per-seed TPOTs | match (metric should be defined; see P2 notes) |
| Two-level closure 2.621 / 2.782 | 1.125899 × 2.328000 = 2.621092; 1.126919 × 2.468290 = 2.781564 | aggregates | match |

**ms/token (median of 50 seed-level TPOTs)**

| Arm | GDN paper | GDN recomputed | Kestrel paper | Kestrel recomputed |
|---|---|---|---|---|
| A0 two-pass eager | 25.92 | 25.9201 | 27.28 | 27.2778 |
| A1 fused recurrent | 24.53 | 24.5282 | 25.92 | 25.9248 |
| A2 + fused conv | 22.85 | 22.8505 | 24.32 | 24.3172 |
| A3 + graph replay | 9.93 | 9.9316 | 9.94 | 9.9393 |

The arithmetic in "25.92/9.93 = 2.610" (2.6103) and "27.28/9.94 = 2.744" (2.7444) is correct, but the terminology is imprecise (P2-1).

---

## 2. Correctness, full-state, health, memory

| Claim in `main.tex` | Evidence | Status |
|---|---|---|
| Graph vs A2: 50/50 seeds (tokens, state digest, first-logit SHA) | `correctness_graph_vs_conv_all = true`; per-seed equality 50/50 on both checkpoints | match |
| A0 divergence 1/50 (GDN seed 20266841; Kestrel 20266448) | token divergence lists `[20266841]` and `[20266448]` | match |
| A1 divergence 0/50 (GDN), 1/50 (Kestrel, 20266448) | `[]` and `[20266448]` | match |
| First-logit divergence 48/50, 40/50 (A0), 13/50, 14/50 (A1) | exactly these counts | match |
| Token sequences agree 49–50/50 | A0 49/50; A1 50/50 (GDN), 49/50 (Kestrel) | match |
| Full state 5/5: 600 S, 600 C, 25 logits, rel-L2 0.0 | 5 seeds × 24 layers × 5 steps = 600 S and 600 C; 5 × 5 = 25 logits; summary max rel-L2 0.0 | match |
| Health / pointer rows 200/200 | 50 seeds × 4 arms = 200; all pass pointer/finite checks | match |
| Peak allocation 1,658 MiB | `peak_memory_mib = 1658` in both confirmatory runs | match for confirmatory decode (see P2-3) |
| State pool 24 MiB + 0.84 MiB ≈ 1.5% | 24 × 1 MiB + 24 × 36,864 B = 24.84 MiB; 24.84/1658 = 1.498% | match |
| 50-seed state chain = 17 digests of eight per-layer scalars | `state_digest()` stacks 8 scalars per layer over 24 layers; chain length 17 | match |

---

## 3. FLA oracle

| Claim in `main.tex` | Evidence | Status |
|---|---|---|
| GDN 1.83e-6 / 9.46e-7 / 5.85e-7 | 1.83172e-6 / 9.46308e-7 / 5.84803e-7 | match |
| Kestrel 6.26e-7 / 8.11e-7 / 5.12e-7 | 6.25967e-7 / 8.10806e-7 / 5.11615e-7 | match |
| Top-1 agreement 100% | `top1_agree = true` on both | match |
| Tolerance 1e-2 | `tolerance.max_positional_rel_l2 = 0.01` | match |

---

## 4. Request study (exploratory)

| Claim in `main.tex` | Evidence / recomputation | Status |
|---|---|---|
| Request ratio 1.007–1.386× | min 1.00735, max 1.38650 | match |
| With `tensor_ms`: 1.007–1.349× | min 1.00721, max 1.34861 | match |
| Cold start 1.006–1.198× | min 1.00579, max 1.19811 | match |
| Prefill 4.2–4.3 / 16.9–17.3 / 33.9–34.1 s | 4.243–4.340 / 16.895–17.335 / 33.936–34.123 s | match (rounding) |
| 16 tokens save 0.25–0.30 s | 0.251–0.304 s | match |
| Prefill share 91–99% at N=16 | A2 90.66–98.76%, A3 96.01–99.49% | match within rounding |
| Prefill share 55–91% at N=128 | A2 55.05–91.14%, **A3 76.33–96.28%** | partial — see P1-2 |
| Table 2 (24 cells) | every cell reproduces `(eager_request + tensor)/(graph_request + tensor)` and the reported ratio | match |
| `tensor_ms` ≈ 0.6–1.3 s | 577–1294 ms | match |
| Text SHA `dcc3acac...` | `text_sha256 = dcc3acac1114...dcea` (PAPER_DRAFT.md) | match |

---

## 5. Protocol, geometry, seeds, SHAs, environment

- 127-token canonical prefill + 128th prompt token as first decode input + 16 greedy decode steps, final token not fed back: matches `metadata.protocol` and `p8_gdn340m_four_arm.py` (`prompt[:, :-1]`, `first_token = prompt[0, -1]`, `range(n_tokens)`).
- Six pre-timed steps per arm (3 base + 3 capture/eager warmups): matches the code (3 warmups in `run_arm` + 3 in `capture()`/eager branch). A3's capture records one extra forward without executing it, and the cache is reloaded before and after capture and before the timed loop: matches the code.
- Capture 20–25 ms: request JSONs give 20.77–24.54 ms.
- A0 `block_v=8, num_warps=4`; A1–A3 `block_v=16, num_warps=8`: matches `gdn340m_arena.py` lines 124/133.
- 50 seeds + 5 full-state seeds; GDN 20266802–51 / 20266902–06; Kestrel 20266402–51 / 20266502–06: matches the confirmatory metadata and full-state metadata (Kestrel full-state is the WP5 gate artifact; see note).
- Geometry 24 layers, H=4, D=256, E=1, C_ch=3072, W=4, vocab 32k; S = 1×4×1×256×256, C = 1×3×3072: matches WP0 geometry and E32/E34.
- Checkpoint/config/tokenizer SHAs and FLA commit: GDN `57845cde…e41551`, config `23021837…`, tokenizer `1d5b9634…`; Kestrel `9a4ef958…65f52`, config `69958e38…`, tokenizer `a2699839…`; FLA `7e68f3d9…`: all match the WP0 geometry JSON, E34, and `environment_manifest.json`.
- Environment (RTX 3050 Ti Laptop 4 GB, SM86, Python 3.12.16, torch 2.14.1+cu130, CUDA 13.0, Triton 3.9.0, Windows 11 build 26100): matches `environment_manifest.json` (`Windows-11-10.0.26100-SP0`, GPU capability 8.6).

---

## 6. Issues

### P0 — none

No false or contradicted claim was found. All headline numbers, CIs, medians, correctness counts, oracle errors, request ratios, table cells, and geometry/protocol values match the evidence.

### P1

**P1-1. Ownership is credited with locating the wall, but no ownership ablation exists.**
> "The gains are only 1.06× and 1.13×, which locates the wall not in arithmetic but in *state ownership*: who allocates $S/C$, how long they live, who writes them, and when they are bound." (Abstract, line 23; echoed in the Conclusion line 212: "The answer is not a defective capture primitive but state ownership.")

Evidence: the kernel ladder A0→A2 reaches only 1.126×/1.127×, while graph replay A2→A3 gives 2.328×/2.468×. All arms, including A0, already use the same fixed-address pool, and the paper itself says (line 96) "we do not report an ownership ablation: A0 already uses the same pool" and (line 212) "we do not estimate its additive contribution." The measurement therefore attributes the gain to graph replay, not to ownership as such; launch/Python-dispatch removal is an equally consistent explanation.
Fix: soften to "which points to state ownership as what makes replay possible" or "which locates the wall in the per-token launch/binding path that state ownership makes replayable", and make the Conclusion's first sentence match.

**P1-2. The N=128 prefill-share range holds only for the A2/eager arm.**
> "Prefill is 91–99% of request time at N=16 and 55–91% at N=128." (line 189)

Evidence (six request JSONs): at N=128, A2/eager share is 55.05–91.14%, but A3/graph share is 76.33–96.28% (e.g. GDN L=1024: 96.3%). At N=16 both arms round to 91–99%.
Fix: specify the arm ("55–91% of A2 request time at N=128; 76–96% for A3") or give the across-arm range 55–96%.

### P2

**P2-1. "Median ratios" are ratios of medians.**
> "25.92/9.93=2.610 and 27.28/9.94=2.744 are median ratios" (line 138)

Evidence: the median of the 50 paired ratios is 2.6047/2.7447 (next sentence: 2.605/2.745). Calling 2.610/2.744 "median ratios" can read as contradicting 2.605/2.745.
Fix: "are ratios of medians".

**P2-2. "Nearly every seed" is actually every seed.**
> "their per-layer $S/C$ digests differ on nearly every seed" (line 164)

Evidence: the state chain equals the graph chain on 0/50 seeds for both A0 and A1 on both checkpoints.
Fix: "differ on all 50 seeds".

**P2-3. Table 1's peak allocation is protocol-specific.**
> "Peak allocation & 1,658 MiB & 1,658 MiB" (Table 1) and "peak allocation is 1,658 MiB" (line 164)

Evidence: 1,658 MiB is the confirmatory decode peak; the aligned smoke peaks at 1,681 MiB and the request runs at 1,681/1,733/1,860 MiB for L=128/512/1024.
Fix: label the row "Peak allocation (confirmatory decode)".

**P2-4. Table 1 caption says "prefixes" but shows prefix…suffix truncations.**
> "SHA values are prefixes; full 64-digit values are in the artifact manifest." (Table 1 caption)

Evidence: the table shows e.g. `57845cde...e41551`, which includes a suffix.
Fix: "SHA values are truncated (prefix…suffix)".

**P2-5. "Single-token smoke test" is a one-step test after a 128-token prompt.**
> "In a single-token smoke test, arena-eager and dictionary-eager logits have identical SHA" (line 84)

Evidence: `gdn340m_arena_smoke_aligned_...json` has `prompt_len = 128` and decodes one token (3429).
Fix: "In a one-step smoke test (128-token prompt, one decode token)".

**P2-6. Related-work absolutes are not established by the evidence.**
> "None of them treats the per-token lifetime of dense recurrent state as the object to fix." (line 31) · "the runtime contract of $S/C$ remains unspecified." (line 69) · "no serving system models the lifetime of $S/C$ as an ownership decision." (line 73) · "none isolates the per-token ownership cost..." (line 75)

These are literature judgments, not results from the provided evidence; the paper elsewhere wisely says "We do not claim to be the first...".
Fix: add "to our knowledge" / "we are not aware of a system that...".

**P2-7. The list of exclusion reasons is not exhaustive.**
> "earlier trials were excluded for prefill misalignment, arm-order/gate defects, or concurrent audit load, as recorded in the manifest." (line 132)

Evidence: E32 §7 also lists v3 (pre-finite-hardening) and v4 (post-freeze gate fix); the three named categories cover v1, v2/v4 and v5, but not v3.
Fix: "excluded, e.g., for prefill misalignment, gate/order defects, finite-check hardening, or concurrent audit load".

**P2-8. "Causal decomposition / causal ladder" overstates the identification.**
> "a four-arm causal decomposition" (line 37) and "The causal ladder behind StateArena." (Figure 1 caption)

Evidence: A0→A1 changes both the kernel and the tile configuration (`block_v`/`num_warps`), which the paper acknowledges (lines 126, 218), and there is no ownership ablation (line 96). Only A2→A3 is a single-factor contrast.
Fix: "controlled ablation ladder" (or "causal for the A2→A3 increment").

---

## 7. Notes (no paper change required)

- **E34 full-state seeds.** E34 §4 quotes the WP3 full-state seeds `20267202–20267206`, while the paper cites `20266502–20266506`. The paper is right: `kestrel_gate_20261209_035626.json` points to `kestrel_full_state_wp5_20261209_035538.json`, whose `metadata.seeds` are `20266502–20266506`; E34 §4 refers to the earlier WP3 artifact, which is also listed in E34 §7.
- **CV.** The 0.13–0.15% figure is not stored as a field in the confirmatory JSON; it is the across-seed coefficient of variation of graph-arm TPOT (0.1473% GDN, 0.1281% Kestrel). It is reproducible but the paper does not define which CV it reports.
- **Request-study peak memory** rises with prompt length (1,681–1,860 MiB), which is expected but not mentioned; it is why P2-3 recommends qualifying the 1,658 MiB row.
- **`tensor_ms`** is the first device transfer of the prompt tensor (which also absorbs CUDA context initialization); describing it as "first H2D/context-initialization" is accurate.

---

**FIX REQUIRED** — no P0 and all quantitative claims verified; two P1 wording/scope fixes (abstract ownership attribution; N=128 prefill-share range) plus eight P2 edits.
