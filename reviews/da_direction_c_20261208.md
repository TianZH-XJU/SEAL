# DA Audit — E30 / Direction C (SEAL, exploratory)

**Role**: Data Analyst (DA)
**Date**: 2026-12-08 (local, UTC+08:00)
**Audit snapshot**: `HEAD = a166a66` (`E30: EA §10 addendum (0.98x only; 0.91x not cited); NP fixes committed`); the tracked tree was clean at the snapshot. The audit began at `a1ab07c`; commits `0af48e9` (NP fixes: manifest entry 22, E30 header/§5) and `a166a66` (EA §10 addendum) landed during the audit. The four audited JSON artifacts are byte-identical across `a1ab07c..a166a66`; the manifest gained entry 22. Every number below was re-read at `a166a66`. This DA report is untracked (as expected); a concurrent RM report also appeared untracked and is outside this audit.
**Scope**: the four E30 numeric families (`p7_int8_gemv_v4`, `p7_int8_nll_v4`, `p6x_paired_analysis_v2`, `p4_cross_model_conv`), the two n=6 session files behind the paired analysis, `e30_run_manifest.json`, `e30_provenance.json`, `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md`, `EXPERIMENT_LOG.md` E30, `FINAL_STATUS.md` §E30, and the two scripts that generate the statistics (`analyze_cross_model_session.py`, `p7_int8_nll.py`).
**Read-only**: no source, artifact, manifest, log, or other report was modified. The only repo file written is this report; temporary verification scripts were written outside the repo.

**Method**: Python 3 recomputation from the artifact arrays and raw session files; exact replication of both bootstraps from their committed seeds; SHA256/byte verification of all 22 manifest entries and all 7 provenance script hashes. I did not re-run the GPU kernels or re-tokenize the corpus, so `out_rel_l2` / per-token deltas are accepted as the artifacts' primary data and checked for internal consistency, not recomputed from tensors.

---

## 0. Verdict

**CONDITIONAL (DA).** Every number requested by the brief reproduces exactly — the GEMV medians/ranges, the NLL mean and bootstrap CI, the paired geomeans/CI/regressions, and the conv speedups/rel-L2 all match the artifacts to the last stored digit. No number is fabricated, miscomputed, or inconsistent with the artifact it cites. The Direction C stop is numerically robust.

The conditional status is for **two claim-boundary/traceability fixes and one wording fix**, not for any numeric defect:

1. **MEDIUM-1** — the n=6 paired CI is a percentile bootstrap whose width is only ~68% of a standard t-CI on the same log ratios; the 340M lower bound is **1.02757** (bootstrap) vs **1.00627** (t), so the permitted "1.08x [1.03,1.13]" overstates the minimum gain. The direction survives (t lower bound still >1), but the claim should disclose the sensitivity or be labeled borderline.
2. **MEDIUM-2** — `E30_DIRECTION_C_EVIDENCE.md:99` still says the manifest is **21/21 verified**; after `0af48e9` the manifest has **22** entries (22/22 hashes/bytes match). The same sentence's blanket "no exit_code/env in each JSON" is false for entry 22, the P6-style regression control that carries metadata + `exit_code`.
3. **LOW-1** — the permitted GEMV bullet says the other E4 shapes are "0.75-1.22x"; that is a range of **medians**. The observed run-level range is **0.6670-1.6154**.

No re-run and no artifact edit is required for any of these; they are documentation/wording closures. With them, the DA sign can be unconditional for the exploratory, stopped-direction record only.

| # | Check | Result |
|---|---|---|
| 1 | GEMV v4 medians/ranges recomputed from `reps` | **PASS** — lm_head 1.7466727 [1.7128814,1.8806280]; other medians 0.7450980-1.2156863 (0.75-1.22) |
| 1b | GEMV `rel_L2` / top-1 / instability | **PASS with notes** — rel-L2 0.00816-0.00913, top-1 all true; down 35.1% spread, o_proj 32.2%, lm_head 9.8%; qkv reps timer-quantized |
| 2 | NLL v4 mean + bootstrap CI from 1024 deltas | **PASS exact** — +0.0006756041204880603; CI [−0.002927790677858866,+0.004202484513143645] |
| 2b | +0.05 margin / drift 0.00556 > 1e-3 | **PASS** — mean 74.0x below margin; CI upper 12.0x below margin; drift 5.56x the gate; stop correct |
| 3 | Paired v2 geomean/CI/regressions from `per_seed_ratios` | **PASS exact** — 340M 1.0794696018 [1.0275686604,1.1299248739], 1/6; Kestrel 1.0385493033 [0.9899679141,1.0771133532], 1/6 |
| 3b | CI method sensitivity (DA-added) | **CONDITIONAL** — t-CI 340M [1.0062703,1.1579937], Kestrel [0.9775951,1.1033040]; 340M still >1 but borderline |
| 4 | Conv 2.91x at D=256/512, rel-L2 0 | **PASS** — 2.9127603618 / 2.9109545848; rel-L2 and hist rel-L2 both 0.0 |
| 5 | E30 text vs log vs artifacts | **CONDITIONAL** — all numeric claims match; one stale manifest count (21/21 vs 22/22) and one stale metadata sentence |
| 6 | Manifest/provenance hashes | **PASS** — 22/22 manifest entries and 7/7 script hashes match; ckpt and tokenizer SHA match |

---

## 1. GEMV v4 — `p7_int8_gemv_v4_20261208_162904.json`

Artifact SHA256 `458e211de57be14c0d2a406477bcac456ca84069a0e1d99da0e20bfe790b20d2`, 5,123 bytes, `schema = p7_int8_gemv_v4`, `all_finite = true`. Script `p7_int8_gemv.py` uses `block_n=16`, `block_k=256`, 3 reps, each rep a median of 100 event-timed iterations (`:29-39,60-74`).

Recomputed from each case's `reps` array (`speedup = bf16_ms / int8_ms`, median of 3, min/max):

| Case | N×K | out rel-L2 | top-1 | median (recomputed) | 3-rep range | max/min | v3 median |
|---|---|---:|---|---:|---|---:|---:|
| lm_head | 32000×1024 | 0.00826337 | true | **1.7466727362** | [1.7128814301, 1.8806279531] | 1.098 | 1.7312471926 |
| mlp_gate_up | 5632×1024 | 0.00828729 | true | 1.1666666115 | [1.1396438368, 1.1847041354] | 1.040 | 0.9017181861 |
| mlp_down | 1024×2816 | 0.00913155 | true | 1.2156862801 | [1.1960784300, 1.6153846208] | 1.351 | 1.0400000146 |
| qkv | 3136×1024 | 0.00816318 | true | 0.9259259010 | [0.9259259010, 0.9264620521] | 1.001 | 1.0185185248 |
| o_proj | 1024×1024 | 0.00843205 | true | 0.7959183658 | [0.6670323244, 0.8816530771] | 1.322 | 0.6033810477 |
| gate | 168×1024 | 0.00826651 | true | 0.7450980196 | [0.7071823682, 0.7600000000] | 1.075 | 0.6734694150 |

- **lm_head**: median **1.7466727x**, range **[1.7128814, 1.8806280]**, i.e. 1.75x [1.71,1.88] as stated. The stored `speedup_median` and `speedup_range` are exactly the median/min/max of the 3 reps, and every stored `speedup` equals `bf16_ms/int8_ms` to 1e-12.
- **Other shapes**: the five medians span **0.7450980-1.2156863**, i.e. 0.75-1.22 as stated **for medians**. The five run-level values span **0.6670323-1.6153846** (0.67-1.62), because `mlp_down` has a 1.6154 bf16-baseline outlier and `o_proj` a 0.6670 bf16-low/int8-high outlier.
- **rel-L2**: output rel-L2 is **0.0081632-0.0091316**; weight-quant rel-L2 is **0.0080675-0.0087407**. The output values sit just above the weight-quant values, which is the expected order for per-channel symmetric INT8 with FP32 accumulation. `top1_agree` is true for all six; `all_finite` true.
- **Run-to-run instability is real and larger than the headline range suggests.** Within v4, `mlp_down` max/min = 1.351 (CV 17.6%), `o_proj` 1.322 (CV 13.8%), `lm_head` 1.098 (CV 5.0%); only `gate_up` (1.040) and `qkv` (1.001) are tight. Across v3→v4 the medians move: gate_up **0.9017→1.1667 (+29.4%)**, down **1.0400→1.2157 (+16.9%)**, o_proj **0.6034→0.7959 (+31.9%)**, qkv **1.0185→0.9259 (−9.1%)**, gate **0.6735→0.7451 (+10.6%)**, lm_head **1.7312→1.7467 (+0.9%)**. Only lm_head is stable and sizable across both versions. E30 §2.1 line 52 says exactly this ("gate_up/down were >1 in v4 ... but 0.90x/1.04x in v3 ... run-sensitive"), and the table carries the ranges.
- **The upper ends of the ranges are baseline outliers, not int8 regressions.** lm_head's 1.8806 rep uses bf16 0.406336 ms vs 0.373760/0.373600 in the other two; down's 1.6154 rep uses bf16 0.086016 ms vs 0.062464/0.063488. The int8 times are stable in those cases (0.216-0.218 ms; 0.0522-0.0532 ms). The median is the right point estimate; the 1.88 and 1.62 upper ends should not be read as reproducible upper bounds.
- **qkv's tight range is timer-quantized, not independent evidence.** Two of the three qkv reps are exact duplicates (bf16 0.05119999870657921 twice; int8 0.055296000093221664 twice; speedup 0.9259259009740823 twice), and several timings fall on ~0.001024 ms quanta. The [0.93,0.93] range is a timer floor, not three independent measurements. This is a measurement limitation, not a numeric error; it reinforces "only lm_head is a stable sizable gain".

**E30 match**: §2.1 table lines 45-50 and the §3 permitted line 87 match the medians and ranges. The only wording issue is that line 87 says "other E4 shapes are 0.75-1.22x" without saying "median"; see LOW-1.

---

## 2. NLL v4 — `p7_int8_nll_v4_20261208_162910.json`

Artifact SHA256 `195f67bedb29e85a24be663fddff3ad1c35efa0aabab7799bfd01e7748ff4cb7`, 28,732 bytes, `schema = p7_int8_nll_v4`. `prompt_len=128`, `target_len=1024`, `tokens_scored=1024`, `quantized_linears=97`, `len(per_token_deltas)=1024`.

**Internal arithmetic (exact):**

| Quantity | Artifact | Recomputed |
|---|---:|---:|
| BF16 mean NLL | 7.337486274464936 | — |
| INT8 mean NLL | 7.338161878585424 | — |
| mean delta (INT8−BF16) | 0.0006756041204880603 | **0.0006756041204880603** (sum 0.6918186193797737 / 1024) |
| BF16−INT8 difference | — | −0.0006756041204880603 (equals −mean delta exactly) |
| bootstrap 95% CI | [−0.002927790677858866, 0.004202484513143645] | **[−0.002927790677858866, 0.004202484513143645]** |
| sd(delta) / SE | — | 0.057402888713952646 / 0.0017938402723110202 |
| split | — | 513 positive, 511 negative, 0 zero; max abs delta 0.37587 |

The bootstrap is exactly reproducible with the committed script: `random.Random(20261208)`, 10,000 resamples, each a mean of 1024 `rng.choice(deltas)`, sorted, then `samples[int(0.025*10000)]` / `samples[int(0.975*10000)]` (`p7_int8_nll.py:101-107`). My independent replication returned the stored CI bit-for-bit.

**Statistics**: the mean delta is **0.3766 SE** from zero (token-level paired t-test p = 0.7065). A normal 95% CI is [−0.0028403,+0.0041915] and a t-CI is [−0.0028444,+0.0041956], both almost identical to the bootstrap — the NLL CI is **not** method-sensitive at n=1024 (unlike the n=6 paired CI). The NLL is statistically neutral on this sample.

**Margin**: `quality_margin_nats=0.05`, `quality_pass=true`. The point estimate is **74.0x** below the margin; the CI upper bound 0.004202 is **12.0x** below the margin. The `quality_pass` predicate in the script is `mean <= 0.05 and ci_upper < 0.05` (`p7_int8_nll.py:120`), and both are true. This is a **loose non-inferiority check**, not evidence of quality preservation; E30 §2.2/§3 correctly forbids a quality-preserving claim. The margin's provenance is disclosed as "prospectively specified in this script before the run (no separate dated freeze)"; `PHASE_II_PLAN.md:76` names an "NLL floor gate" but does not freeze +0.05, so the margin is script-level, not a dated external pre-registration. That is a disclosure gap, not a numeric defect, and it does not affect the stop (which is drift-based).

**Drift / stop**: `first_call_logit_rel_l2 = 0.005562360543792075`; `logit_drift_gate_1e-3 = false`. The drift is **5.5624x** the 1e-3 gate, so the pre-registered stop at `PHASE_II_PLAN.md:76` is correctly triggered. The drift is the **prefill last-position** relative L2 with only `lm_head` quantized: the T=128 prefill body falls back to BF16 in `Int8Linear.forward`, while `lm_head` sees a T=1 slice and runs INT8 (`p7_int8_model.py:59-64`; `p7_int8_nll.py:57-62`). E30 §2.2 line 64 says "lm_head-only prefill drift" — correct. The full-model first decode drift 0.005714 (`p7_int8_model_20261208_152734.json`, `first_step_logits_rel_l2`) is a second, independent measurement (all 97 linears at T=1), and it also exceeds 1e-3. The stop is robust either way.

**Caveat**: the CI is token-level over one contiguous WikiText-2 chunk, not document-clustered; E30 §2.2 line 63 discloses this. The delta is ~0 and the margin is 0.05, so plausible clustering inflation does not change the "neutral" reading.

**v3 vs v4**: `p7_int8_nll_v3_20261208_161451.json` and v4 are identical in every field except `schema` (`p7_int8_nll_v2` → `p7_int8_nll_v4`); all 1024 deltas, means, CIs, and the drift match exactly. v4 is a re-label, not a re-run; the manifest marks v3 `superseded_by_v4`. This is consistent.

**Tokenizer**: SHA256 `8eea70c4866c4f1320ba096fc986ac82038a8374dbe135212ba7628835b4a6f1`; the file on disk hashes to the same value. The checkpoint `checkpoints/original/model.safetensors` (1,532,214,360 bytes) hashes to `295ecd6605855b3bed9a6be6291064003b6a74bf97c8fca1b64bdc1cb9bdf9d5`, matching `e30_provenance.json`.

---

## 3. Paired cross-model analysis v2 — `p6x_paired_analysis_v2_20261208_163140.json`

Artifact SHA256 `dc914a7aab9957dd9e7fa7c0a4753f9827e68128c9d6824eb7d88b2b11b0639e`, 969 bytes, ASCII, `schema = p6x_paired_analysis_v2`. The script computes per-seed `two_pass.median_ms / fused.median_ms`, the geometric mean of the 6 ratios, and a percentile bootstrap over the log ratios (`analyze_cross_model_session.py:9-31`).

| Checkpoint | n | per-seed ratios | paired geomean | bootstrap 95% CI | regressions |
|---|---:|---|---:|---|---:|
| GDN-340M | 6 | 1.0055274059, 1.1100396382, 0.9854808751, 1.0923738732, 1.1268583934, 1.1685337331 | **1.0794696018** | **[1.0275686604, 1.1299248739]** | **1/6** (0.9854809) |
| Kestrel | 6 | 1.0717831699, 1.1056160443, 0.9337941796, 1.0582501154, 1.0317603010, 1.0385637173 | **1.0385493033** | **[0.9899679141, 1.0771133532]** | **1/6** (0.9337942) |

- Every stored `per_seed_ratios` value matches the raw session files' `two_pass.per_seed[i].median_ms / fused.per_seed[i].median_ms` exactly (max difference 0.0). The raw files have 6 seeds and `n_tokens=12` each; the E30 "n=6 paired, 12 tokens/seed" is correct.
- The stored geomeans and CIs are exactly reproduced by `random.Random(20261208)`, 10,000 resamples of the 6 log ratios, sorted, index 250/9750. No mismatch.
- The per-seed regressions are the 0.9854809 (340M seed 3) and 0.9337942 (Kestrel seed 3) ratios; each is 1/6. Correct.
- The *table* in E30 §1.2 uses the session files' `median_ms_geomean_proxy` (30.2726 / 26.8646; 28.1651 / 26.8102), which is the **upper median** of the 6 per-seed medians, not a geomean. Their ratio is 1.126858 / 1.050537, not the paired geomean 1.079470 / 1.038549. E30 §1.2 line 29 explicitly says the per-mode ms are upper medians and the paired geomean/CI is the inferential statistic; the later log/status text uses the geomean. This is correctly disclosed, but a reader who divides the table must not get 1.08/1.04. The label is present; keep it.

**CI method sensitivity (the DA-added check):** the committed interval is a **percentile bootstrap with z-like quantiles at n=6**, not a t-interval. On the same log ratios:

| Checkpoint | bootstrap width (log) | t-CI width (log) | bootstrap/t | t-CI | lower bound vs parity |
|---|---:|---:|---:|---|---:|
| 340M | 0.094956 | 0.140438 | 0.676 | [1.0062702767, 1.1579936805] | boot +0.027569; t +0.006270 |
| Kestrel | 0.084367 | 0.120969 | 0.697 | [0.9775951276, 1.1033040416] | boot −0.010032; t −0.022405 |

The bootstrap's log-width is only **67.6%** (340M) / **69.7%** (Kestrel) of the t-CI's. The bootstrap sd is 0.024717 vs the analytic SE 0.027316 (340M); with t(5)=2.5706, the interval is materially narrower. The **qualitative** result survives: the 340M t-CI lower bound 1.00627 is still >1.0, so "340M is faster" is not overturned; but the minimum gain is **0.63%**, not the **2.76%** implied by the bootstrap lower bound. Kestrel is correctly non-significant under both (both include 1.0).

**Impact**: the permitted E30 §3 line 86 / log line 498 / status line 69 claim "1.08x [1.03,1.13]" is exactly the committed bootstrap, but it should disclose that the 340M result is borderline under a t-CI, or be labeled "preliminary/directional" for both checkpoints. This is a claim-strength issue, not a numeric error; no re-run is needed.

---

## 4. Fused conv — `p4_cross_model_conv_20261208_152306.json`

Artifact SHA256 `eb766b11729e2d9e46b563b7c93441cc2f96f54b73c8e489466be38f87debd8c`, 1,227 bytes, `schema = p4_cross_model_conv_v1`, `all_pass = true`. Each case is a single median of 100 event-timed iterations per arm (`p4_cross_model_conv.py:38-48,72-76`), not a 3-rep range.

| Width | C | head_dim | out rel-L2 | hist rel-L2 | torch ms | fused ms | speedup (stored) | recomputed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E4 | 3136 | 128 | 0.0 | 0.0 | 0.1669120044 | 0.0532479994 | 3.1346155017 | **3.1346155017** |
| GDN-340M/Kestrel | 3072 | 256 | 0.0 | 0.0 | 0.1431680024 | 0.0491520017 | **2.9127603618** | **2.9127603618** |
| synthetic | 6144 | 512 | 0.0 | 0.0 | 0.1454080045 | 0.0499520004 | **2.9109545848** | **2.9109545848** |

- The D=256 and D=512 speedups are **2.9127604** and **2.9109546**, both 2.91x as stated. The D=128 case is 3.1346155 (3.13x).
- `out.rel_l2` and `hist.rel_l2` are both exactly **0.0**, `max_abs` 0.0, `pass=true`, `all_pass=true`.
- **Scope of "exact"**: the 0.0 is bitwise against the script's own `torch_chain` reference (`p4_cross_model_conv.py:22-28`), which mirrors the fused arithmetic (`cat(hist,proj)`, multiply/sum, SiLU on the first `ACT` channels, history shift). It is not an independent oracle (FLA/author `CausalConv`) and is partly exact by construction. E30 §1.1/§3 says "exact" without naming the reference; if cited, qualify it as "bitwise vs the script's torch reference". This is a claim-scope note, not a numeric defect.
- **No run-to-run replication**: unlike the GEMV artifact, the conv artifact has one speedup per case (a median of 100 iterations), no 3-rep range. The 2.91x is a point estimate; the E30 "~2.9x" wording is appropriately approximate. A range would require a re-run; not needed for the exploratory record.
- The C=6144 case is synthetic; E30 §1.1 line 20 says so and notes the 1.3B `use_short_conv=false` caveat. C=3072 is the real 340M/Kestrel conv width. Correct.

---

## 5. Cross-document consistency

### 5.1 E30 evidence vs log vs status vs artifacts

| Claim | E30 evidence | EXPERIMENT_LOG E30 | FINAL_STATUS §E30 | Artifact | Match |
|---|---|---|---|---|---|
| Conv D=128 / D=256 / D=512 | 3.13x / 2.91x / 2.91x, rel-L2 0.0 (lines 16-18) | 3.13x / 2.91x / 2.91x (line 497) | 2.91x at D=256 + synthetic C=6144 (line 69) | 3.1346155 / 2.9127604 / 2.9109546, 0.0 | **yes** |
| Session 340M | 30.27/26.86 ms, 1.079x [1.028,1.130], 1/6 (line 26) | 1.079x [1.028,1.130] (line 498) | 1.079x [1.028,1.130] (line 69) | 1.0794696 [1.0275687,1.1299249], 1/6 | **yes** |
| Session Kestrel | 28.17/26.81 ms, 1.039x [0.990,1.077], 1/6 (line 27) | 1.039x [0.990,1.077], not significant (line 498) | 1.039x [0.990,1.077] (line 69) | 1.0385493 [0.9899679,1.0771134], 1/6 | **yes** |
| GEMV lm_head | 1.75x [1.71,1.88] (line 45) | 1.75x [1.71,1.88] (line 502) | 1.75x [1.71,1.88] (line 70) | 1.7466727 [1.7128814,1.8806280] | **yes** |
| GEMV other shapes | 1.17x, 1.22x, 0.93x, 0.80x, 0.75x + ranges (lines 46-50); "0.75-1.22x" (line 87) | 1.17x, 1.22x, 0.93x, 0.80x, 0.75x (line 502) | "0.75-1.22x" (line 70) | medians 1.1667, 1.2157, 0.9259, 0.7959, 0.7451; run range 0.6670-1.6154 | **yes for medians; wording issue LOW-1** |
| NLL | 1024 tokens; 7.3375/7.3382; +0.00068; [−0.00293,+0.00420]; margin 0.05 PASS (lines 58-62) | same (line 503) | +0.00068 [−0.00293,+0.00420], margin PASS (line 70) | exact | **yes** |
| Drift / stop | 0.00556 > 1e-3; STOPPED (lines 64,70) | 0.00556; STOP (line 504) | 0.00556; STOP (line 70) | 0.0055623605, gate false | **yes** |
| Eager / graph timing | 0.98x; 0.91x not cited; 1.45x; 5.9% (lines 74-76) | 0.98x; 0.91x invalid not cited; 1.45x (line 505) | 1.45x exploratory (line 70) | 0.9813382; 1.4499064; 0.0591535 | **yes** |
| Manifest count | **"21/21 verified" (line 99)** | — | — | manifest `n_entries=22`, 22/22 hashes/bytes | **NO — MEDIUM-2** |
| JSON metadata blanket | "no exit_code/env in each JSON" (line 99) | — | — | entry 22 has `metadata` + `exit_code=0` | **NO — MEDIUM-2** |

The only concrete inconsistencies in the live E30 record are the two in the last two rows. The GEMV "other shapes" row is numerically correct for medians but ambiguous in the permitted bullet (LOW-1). Everything the brief asked to check (GEMV, NLL, paired, conv) is consistent across the evidence doc, log, status, and artifacts.

### 5.2 Manifest and provenance

- `e30_run_manifest.json` at `a166a66`: **22 entries**, `n_entries=22`, `refreshed_utc=2026-12-08T08:52:35Z`. I independently hashed all 22 paths: **22/22 SHA256 and byte counts match**; no missing files. The four audited artifacts are all `status: current`:
  - `p7_int8_gemv_v4_20261208_162904.json` — `458e211d…b20d2`, 5,123 B
  - `p7_int8_nll_v4_20261208_162910.json` — `195f67be…4cb7`, 28,732 B
  - `p6x_paired_analysis_v2_20261208_163140.json` — `dc914a7a…0639e`, 969 B
  - `p4_cross_model_conv_20261208_152306.json` — `eb766b11…bd8c`, 1,227 B
- Entry 22 is `p6_end_to_end/p6_regression_headdim_20261208_152002.json` (`3739ee13…89ddd`, 8,068 B), status `exploratory_control_n1_not_cited`. It carries a P6-style `metadata` block (`git_head=88c1746`, `exit_code=0`, `n_tokens=4`, 1 seed) — hence the stale blanket sentence in E30 line 99.
- `e30_provenance.json` (`schema e30_provenance_v4`, SHA `81aab83c…1eca`): **7/7 script hashes match** the tree (`p7_int8_gemv.py` `fec12fd2…`, `p7_int8_nll.py` `561044a4…`, `p7_int8_model.py` `446d4e1b…`, `p7_int8_graph.py` `2f2d12fb…`, `p6_cross_session.py` `bcce7efa…`, `p4_cross_model_conv.py` `ca01fc64…`, `analyze_cross_model_session.py` `c6e4c609…`). The checkpoint SHA and tokenizer SHA match on-disk files.
- The provenance's `git_head_at_generation=e5e832b` is older than the current docs; that is expected for a sidecar generated before the final doc commits and does not affect the artifact hashes.

### 5.3 Paper / downstream

`submission/paper/main.tex` contains no E30/Direction C number (the only INT8 occurrence is a related-work citation at line 65). No paper claim depends on these artifacts. The E30 doc's §5 disposition correctly forbids model-level INT8, quality-preserving, cross-model graph, and 1.45x×4.84x composition claims.

### 5.4 Inherited, out-of-scope items

- The EA §8.4 stale "0.91–0.98x" was corrected by the §10 addendum at `a166a66` (`reviews/ea_direction_c_20261208.md:585`); the signed §9 text at line 571 still says 21/21, but that was true at its commit and is historical. No live E30 doc uses 0.91x.
- The NP report's manifest-completeness finding is fixed by entry 22; the NP-recommended E30 §4 text update is not. This is MEDIUM-2 above.
- The E30 header still says "DA/RM/NP E30 reviews pending"; that is a status line outside the numeric scope, and the DA review is this report.

---

## 6. Findings by severity

### HIGH
None. No artifact number is wrong or unsupported.

### MEDIUM-1 — Paired CI is anti-conservative at n=6; the 340M lower bound is method-sensitive
- Evidence: `p6x_paired_analysis_v2_20261208_163140.json`; `analyze_cross_model_session.py:18-28`; E30 §1.2 line 26, §3 line 86; `EXPERIMENT_LOG.md:498`; `FINAL_STATUS.md:69`.
- The stored 340M CI [1.0275687,1.1299249] is a percentile bootstrap over 6 log ratios. The t-CI on the same ratios is [1.0062703,1.1579937]; the bootstrap width is 67.6% of the t width, and the lower bound overstates the minimum gain (2.76% vs 0.63%). The direction survives (t lower >1), but the result is borderline, not comfortably significant. Kestrel is correctly non-significant under both.
- Why it matters: the E30 permitted claim quotes the bootstrap interval as if it were a conventional 95% CI; a reviewer recomputing with a t-interval will get a materially different lower bound.
- Fix: add a parenthetical to E30 §1.2/§3 (and the log/status line) such as "percentile bootstrap over 6 seed ratios; t-CI [1.006,1.158], still >1 but borderline" or label the 340M result "preliminary/directional". No re-run.

### MEDIUM-2 — E30 §4 still says 21/21 after the manifest grew to 22 entries
- Evidence: `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md:99`; `triadic-gdn-inference/results/manifests/e30_run_manifest.json` (`n_entries=22`, 22/22 hashes/bytes match); `reviews/np_direction_c_20261208.md:181-182`; `reviews/ea_direction_c_20261208.md:585` (22/22).
- The commit `0af48e9` added entry 22 but did not update the E30 sentence. The same sentence's blanket "no exit_code/env in each JSON" is false for entry 22, which has `metadata` and `exit_code=0`.
- Fix: change to "22/22 verified" and qualify: "the 21 E30 run artifacts predate the P6-style block; the added regression control (entry 22) has metadata/`exit_code` and is not cited." No re-run.

### LOW-1 — The permitted "0.75-1.22x" is a range of medians, not of runs
- Evidence: E30 §3 line 87; `FINAL_STATUS.md:70`; artifact medians 0.7450980-1.2156863 vs run-level 0.6670323-1.6153846.
- The E30 §2.1 table and line 52 do carry the run ranges and the "run-sensitive" caveat, so this is a summary-bullet ambiguity, not a hidden number.
- Fix: "other E4 shapes are median 0.75-1.22x; observed run range 0.67-1.62x." No re-run.

### LOW-2 — GEMV "3 reps" are not three independent runs; small-shape ranges are timer-quantized
- Evidence: `p7_int8_gemv.py:29-39,63-66` (each rep is a median of 100 iterations, bf16 then int8 sequentially); qkv has exact duplicate reps; several timings fall on ~0.001024 ms quanta.
- This does not change any conclusion; it means the [0.93,0.93] qkv range and the low ends of the small-shape ranges should not be read as independent variance estimates. The lm_head medians (0.21-0.41 ms) are far enough above the floor to be meaningful.
- Fix (optional): add one sentence to E30 §2.1 that the 3 reps are sequential medians of 100 iterations and small-shape ranges are timer-quantized.

### LOW-3 — Conv "exact" is relative to the script's own torch reference; no run-to-run reps
- Evidence: `p4_cross_model_conv.py:22-28,72-76`; artifact `out.rel_l2=0.0`; E30 §1.1/§3 "exact".
- The 0.0 is bitwise against `torch_chain`, which mirrors the fused arithmetic; it is not an independent FLA/author oracle. The timing is one median-of-100 per case, no 3-rep range.
- Fix (optional): qualify "exact" as "bitwise vs the script's torch reference" and keep "~2.9x" as a point estimate.

### LOW-4 — "lm_head is the largest and most run-stable gain" is true across v3/v4, not within v4
- Evidence: v3→v4 lm_head 1.7312→1.7467 (+0.9%), gate_up 0.9017→1.1667 (+29.4%), down 1.0400→1.2157 (+16.9%); within v4, gate_up's 3-rep range (1.1396-1.1847) is tighter than lm_head's (1.7129-1.8806).
- The next sentence in E30 §2.1 clarifies that non-lm_head results are run-sensitive, so the intent is cross-version stability. Clarify "most stable across v3/v4" to avoid a within-v4 reading.

### INFO — NLL margin and token-level CI
- The +0.05 margin is a script-level prospective choice, not a dated external freeze (`margin_provenance` field; E30 §2.2 line 62 discloses this). The point estimate is 74.0x below it and the CI upper is 12.0x below it, so the "PASS" is a loose non-inferiority check, not a quality-preservation result. The doc already forbids a quality claim.
- The NLL CI is token-level over one contiguous chunk; cross-document variance is not represented (E30 §2.2 line 63 discloses). The delta is 0.38 SE from zero, so the "neutral" reading is robust to plausible clustering inflation.

### INFO — Stop robustness
- The 1e-3 drift gate is exceeded by **5.56x** (0.0055624) in the lm_head-only prefill measurement, and the full-model first decode drift (0.005714) independently exceeds it. The stop does not depend on the NLL or on the paired session result. Correct governance outcome.

---

## 7. Recommendations

1. **E30 §1.2 / §3, `EXPERIMENT_LOG.md:498`, `FINAL_STATUS.md:69` (MEDIUM-1)**: add the CI method and the t-CI sensitivity, or label the 340M result borderline/preliminary. Suggested wording: "340M 1.079x, percentile bootstrap [1.028,1.130], t-CI [1.006,1.158] (lower bound still >1 but borderline); Kestrel 1.039x [0.990,1.077], not significant." No re-run.
2. **E30 §4 line 99 (MEDIUM-2)**: change "21/21 verified" to "22/22 verified" and qualify the metadata sentence for entry 22. No re-run.
3. **E30 §3 line 87 / `FINAL_STATUS.md:70` (LOW-1)**: say "median 0.75-1.22x; observed run range 0.67-1.62x." No re-run.
4. **Optional (LOW-2/3/4)**: add the timer-quantization sentence to E30 §2.1; qualify conv "exact" as "bitwise vs the script's torch reference"; say "most stable across v3/v4" for lm_head.
5. **Do not change any artifact number, manifest hash, or run ID.** The four audited artifacts and the 22/22 manifest are correct as they stand; the fixes are documentation only.

---

## 8. Overall

**CONDITIONAL (DA).** The E30 numeric core is sound: the GEMV v4 medians/ranges (lm_head **1.7466727x [1.7128814,1.8806280]**; other medians **0.7451-1.2157**), the NLL v4 mean **+0.0006756041204880603** and CI **[−0.002927790677858866,+0.004202484513143645]** over 1024 tokens, the paired geomeans **1.0794696018 [1.0275686604,1.1299248739]** and **1.0385493033 [0.9899679141,1.0771133532]** with **1/6** regressions each, and the conv **2.9127603618 / 2.9109545848** at D=256/512 with **rel-L2 0.0** all reproduce exactly from the committed arrays. The +0.05 margin and the 0.0055624 > 1e-3 drift gate are correctly applied, and the Direction C stop is robust.

The record is not yet DA-SIGN-clean for two reasons: the n=6 paired CI is a percentile bootstrap that materially understates the 340M uncertainty (t-CI lower bound 1.0063 vs 1.0276), and the E30 evidence doc still advertises the pre-`0af48e9` 21/21 manifest count while the manifest has 22 verified entries. Both are one-line documentation fixes; neither requires a re-run or an artifact change. With those two fixes (and the recommended median-range wording), the DA sign can be unconditional for the exploratory, stopped-direction E30 record only. No paper-level INT8, quality-preserving, cross-model graph, or 1.45x×4.84x composition claim is authorized by this audit.

---

## 9. Final DA verdict (post-`1435f3d`)

**SIGN (DA).** This supersedes the CONDITIONAL in §0/§8. The three conditions in §0/§7 are closed in `1435f3d` (`E30 DA fixes: t-CI disclosure (340M borderline), median/run-range wording, manifest 22/22 provenance`). Verified at `HEAD = 1435f3d`; the tracked tree was clean at verification. The only E30 record change in the commit is `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md` (the commit also lands the DA and RM reports). The post-commit working-tree changes are this §9 append and a concurrent RM report edit; neither touches an artifact. No numeric artifact, manifest hash, or run ID changed.

| Fix | Verified text | Numeric check |
|---|---|---|
| **MEDIUM-1** | §1.2 line 29: "**At n=6 the percentile interval is anti-conservative**: a t-interval on the same six log ratios gives 340M lower bound 1.0063 (minimum gain 0.6%, not 2.8%), so the 340M result is borderline; Kestrel remains non-significant under both intervals." | Exact: t-CI **[1.0062702767, 1.1579936805]** vs bootstrap **[1.0275686604, 1.1299248739]**; min gain **0.6270%** vs **2.7569%**. Kestrel t-CI **[0.9775951276, 1.1033040416]** and bootstrap **[0.9899679141, 1.0771133532]** both include 1.0. |
| **MEDIUM-2** | §4 line 99: "… hashes (**22/22 verified**; entry 22 is the P6-style regression control, which carries its own metadata/exit_code, so the blanket 'no exit_code' applies only to the pre-P6 artifacts)." | Manifest `n_entries=22`, **22/22** SHA256 + byte counts match. Entry 22 `exploratory_control_n1_not_cited`, 8,068 B, has `metadata` and `exit_code=0`. |
| **LOW-1** | §3 line 87: "… the other E4 shapes have **median speedups of 0.75-1.22x (observed run range 0.67-1.62)** …" | Medians **0.7450980-1.2156863**; run range **0.6670323-1.6153846**. |

**Residual non-blocking notes (summary hygiene, not numeric defects):**

1. §3 line 86 still quotes "1.08x [1.03,1.13]" without the "borderline" tag; the binding caveat is now §1.2 line 29. `EXPERIMENT_LOG.md:498` and `FINAL_STATUS.md:69` likewise show only the percentile interval. If any of these is cited standalone, append "(borderline; t-CI lower 1.006; see E30 §1.2)". No re-run, no numeric correction.
2. `FINAL_STATUS.md:70` still says "other shapes 0.75-1.22x (unstable)" without "median"/run range; the permitted bullet is now correct. Same summary-hygiene scope.
3. The conv "exact" reference and GEMV 3-rep timer-quantization notes from §6 LOW-2/LOW-3 remain optional wording items; they do not affect any number.

**Scope of this sign:** the exploratory, stopped-direction E30 record only. Direction C remains **STOPPED** at the pre-registered 1e-3 logit-drift gate (**0.0055624 > 1e-3**, 5.56x). This sign does not authorize a model-level INT8 speedup, a quality-preserving claim, a cross-model graph claim, or composition of the exploratory 1.45x with P6's 4.84x. The four audited artifacts and the 22/22 manifest are unchanged; all exact values in §1-§4 remain valid.

---

## 10. Post-sign remediation addendum (`ba82337`)

**Verification snapshot**: `HEAD = ba82337` (`E30 manifest: provenance blob hash refresh after BOM hygiene`); the tracked tree was clean at verification. HEAD advanced to `c8c0751` after verification (`E30 provenance: correct scripts_at_generation to actual v4-producing hashes`, plus two non-numeric E30 wording clarifications); the four numeric artifacts are still hash-identical, so the numeric/claim verification below holds at both. Post-sign E30 edits are documentation-only plus group-audit remediation.

**Verified in the post-sign tree**

- `E30_DIRECTION_C_EVIDENCE.md:20` now carries the LOW-2/LOW-3 disclosure: all three conv cases are synthetic (`torch.randn`, no checkpoint instantiated), `exact` is rel-L2 0 against the script's own `torch_chain` reference (not an independent oracle), timing is 30 warmups + 100 event-timed iterations, upper median, **one run per width**, reference arm benched first, two significant digits.
- LOW-1 wording retained: §2.1 line 56 and §3 line 94 say the other E4 shapes have **median 0.745-1.216x** (observed run range **0.667-1.615**).
- Group-audit remediation verified: per-instance `_head_dim()` (`src/models/triadic_gdn_decode.py:38-40`, `qkv_sizes[0] // n_head`); shape/contiguity asserts (`src/kernels/int8_gemv.py:55-68`); v3 paired analysis with input SHA256s and t-CI (`p6x_paired_analysis_v3_20261208_212057.json`, inputs `f06823f9…`/`a094e843…`); 22-entry `e30_artifact_status_20261208.json`.
- The v3 analysis reproduces my recomputation exactly: 340M geomean **1.0794696018**, bootstrap **[1.0275686604, 1.1299248739]**, t-CI **[1.0062702767, 1.1579936805]**; Kestrel **1.0385493033**, bootstrap **[0.9899679141, 1.0771133532]**, t-CI **[0.9775951276, 1.1033040416]**. Per-mode geomeans 30.100466/27.884496 and 28.221562/27.174023 reproduce the paired ratios; the old upper-median table values (30.27/26.86; 28.17/26.81) are gone.

**Unchanged numbers**: lm_head **1.75x [1.71,1.88]**; other medians **0.745-1.216x** (run range 0.667-1.615); NLL **+0.00068** (CI **[−0.00293, +0.00420]**); session **1.0795/1.0385**; drift **0.00556** > 1e-3. The four numeric artifacts are byte-identical to the SIGN snapshot (p4 conv `eb766b11…`, gemv v4 `458e211d…`, nll v4 `195f67be…`, paired v2 `dc914a7a…`; v2 is now `superseded_by_v3`, not overwritten).

**Claim boundary**: no permitted numeric value changed and no scope was expanded. The text is now more conservative (340M explicitly borderline and non-significant under Bonferroni ×2, t p=0.0380/×2=0.0760; conv claim narrowed to synthetic probes; graph claim scoped to a within-graph BF16→INT8 delta). This is consistent with the DA sign and does not require re-signing.

**One metadata inconsistency — resolved by `e8501ce`**: at `ba82337` the 22-entry status sidecar recorded `e30_provenance.json` as `437718cc…/1746`, stale vs the then-current `68225314…/5269` (and vs `58c28461…/5484` at `c8c0751`); `e8501ce` refreshed the sidecar to `58c28461…/5484` (`current_at_generation`), matching the provenance and run manifest. This was a CA/Plan hash-refresh item, never a DA numeric/claim defect; the numeric artifacts were unaffected.

**Minor precision note**: the §1.2 "first-seed-of-block medians are 11-22% high" clause is 340M-specific (340M two_pass +11.25%, fused +22.45%, reference −7.30%; Kestrel +2.1%/+3.7%/+2.1%). The trailing "(340M)" scopes the leave-one-out clause; adding "(340M; two of three modes)" after the first clause would remove the ambiguity. Non-blocking.

**Verdict**: **DA SIGN remains valid at `ba82337`.** No numeric or claim expansion; the Direction C stop (0.0055624 > 1e-3) and the claim boundary remain. The only corrections are one stale sidecar hash and one caveat-scope wording nit.

**DA SIGN remains valid at `469d1f0`; post-addendum changes are provenance/docs/test-hygiene only.**
