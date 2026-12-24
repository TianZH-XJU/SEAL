# ACL Submission Package — Final Status Report

> **ACL package audit v2.4 five-role SIGN** (CA/EA/DA/RM/NP; repository/PDF PASS; external OpenReview actions remain).

> **Phase III branch update (2026-12-09)**: GDN-340M v6 real-checkpoint runtime is five-role SIGN at **2.621x decode TPOT [2.594, 2.650]** (median 2.605x), full-state 5/5, gate candidate `SYSTEM_GATE_SUPPORTED`; manifest v4 29/29 + 16 quarantine. **The paper draft now includes Phase III** (abstract, T9 transfer bullet, conclusion/limitations) under red-line amendment E35; E35 is five-role SIGN (CA/EA/DA/RM/NP); the Phase III claim is active. PDF: 7 pages, 173,524 B, SHA256 `22ACA0E4...` (ACL 2027 review mode, line numbers, Limitations; supplementary 2 pages, 83,328 B, SHA256 `1CF67CD6...`). GDN-340M WP6 v2 full matrix (L=128/512/1024, N=16/64/128) is complete (exploratory). Kestrel WP7 WP0–WP5 is a gate candidate at **2.782x [2.748, 2.817]** (median 2.745x), full-state 5/5, five-role SIGN (CA/EA/DA/RM/NP); Kestrel WP6 pending. See `E32_GDN340M_RUNTIME_EVIDENCE.md` and `E34_KESTREL_RUNTIME_EVIDENCE.md`.


**Date**: 2026-12-08  
**Commit**: ACL 2027 review package (pre-tag v2.4); E35 paper integrated; PDF compiled 2026-12-09  
**Status**: E28/E29/E30 complete. E27 GRAPH_REPLAY_CORRECTNESS_FAIL retracted as two protocol bugs. P3 exact 5.395x. P4 fused short-conv 2.93x kernel. P5 three-arm 1.044/1.115x. P6-v5 end-to-end runtime (protocol-corrected): **4.774x decode TPOT [4.603, 4.940]**, `SYSTEM_GATE_SUPPORTED`, 50/50 graph-vs-eager correctness, 5/5 full-state, five-role SIGN, paper updated. P6-v4 4.838x remains historical for its legacy protocol. E30 exploratory five-role SIGN after a five-agent group audit (all five remediation rechecks PASS; MEDIUM provenance/docs fixes applied): cross-model operator/session evidence; INT8 Direction C **STOPPED** at the pre-registered logit-drift gate; no paper claim. v1.9 submitted PDF: 6 pages, 157,088 B, SHA256 `14552EA4...`. E35/ACL-review PDF: 7 pages, 173,524 B, SHA256 `22ACA0E4...`; supplementary 2 pages, 83,328 B, SHA256 `1CF67CD6...`.

---

## E28 Summary

### 1. Graph correctness retraction
Two protocol bugs, not hardware:
- Decode-step misalignment: v1 compared graph step 2 vs eager step 1; v2 compared graph step 1 vs eager step 25.
- Arena `conv_hist` was FP32 while the dict-state reference stores BF16.

Fixes: first-step logits/state captured before warmup in both branches; graph restores the prefill state before its correctness replay; `conv_dtype=torch.bfloat16`; FP32 reductions.

### 2. Isolation suite C0-C5
Artifacts: `triadic-gdn-inference/results/phase_ii/p3_isolation/`
- C0 eager-eager, C1 patch parity, C2 arena parity, C3 graph single-step, C4 multi-step 1/2/8/32, C5 autoregressive multi-token: all exact (`rel_l2=0`, per-layer state 0) at 3 seeds.

### 3. P3 confirmation (idle GPU)
Artifact: `p3_tpot_20261207_222007.json` (SHA256 `B07E3C0F...388B891`)
- 50/50 seeds, AB/BA 22/28, exit 0
- GPU geo **5.395x**, 95% CI [5.313, 5.482]; CPU 103.67x
- `logit_rel_l2=0`, state_match 50/50, top-1 50/50, 200-step stability
- Supersedes the contended 5.638x run and the retired E27 5.477x (eager-vs-eager gate)

### 4. P4 fused short-convolution
- Kernel: `src/kernels/fused_conv_update.py`; integration `triadic_gdn_decode.py` (`set_fused_conv`)
- Correctness: 18/18 cases, worst `rel_l2=2.58e-08`
- Microbench: 0.141 ms -> 0.048 ms (**2.93x**), C=3136, CONV=4, BF16
- Launch reduction: 144 fewer kernels/step

### 5. P5 three-way validation
Artifact: `p5_full_v4_20261208_065122.json` (SHA256 `709B9C50...AD60F`)
- 50/50 seeds (20263102-20263151, disjoint), 343 s, no OOM
- `fused` vs `two_pass`: **1.0352x** CI [1.0252, 1.0450]
- `fused_conv` vs `two_pass`: **1.1136x** CI [1.1052, 1.1219]
- conv-only: **1.0757x** CI [1.0659, 1.0861]
- Cross-kernel top-1 50/50; conv-fusion exact (`rel_l2=0`, state 0)
- Census: two_pass 1454 kernels/step, fused 1430, fused_conv 1286; kernel time flat (~6.7-7.2 ms), so the gain is launch-gap elimination
- Metric boundary: pure single-step decode latency, prefill excluded; E7 amortized 1.026-1.033x remains a separate metric

### 6. P6-v4 confirmatory end-to-end validation
- Artifact: `p6_full_v4_20261208_081043.json` (SHA256 `E583FA56...962B86`), 50/50 seeds 20263702-51, exit 0, `.err` 0 bytes
- Authorization frozen 2026-12-08T00:10:33Z; v4 launched 00:10:43Z; gate derivation `p6_gate_derivation_v4_20261208_081552.json`; manifest `n_entries=17`
- Graph vs baseline: **4.8377x [4.6468, 5.0241]**; graph vs fused-conv: **4.5105x [4.3434, 4.6743]**; conv: 1.0418x [1.0071, 1.0763]; fused vs baseline: 1.0295x [0.9987, 1.0586] (INCONCLUSIVE)
- Correctness: graph vs fused-conv state chain/tokens/first-logit SHA 50/50; baseline 50/50 exact (min token agreement 1.0); total loop 3.8431x [3.7206, 3.9745] descriptive only
- P6-v4 legacy gate: `SYSTEM_GATE_SUPPORTED` (CI lower 4.647 > 1.2); historical for its own 128-token-prefill protocol
- P6-v5 aligned confirmatory (new): 127-token prefill + 128th prompt token as first decode input; **4.774x decode TPOT [4.603,4.940]**, 50/50 token/state/SHA correctness; full-state 5/5 seeds x steps 1/2/4/8/16 with logits/S/conv rel-L2 0; `SYSTEM_GATE_SUPPORTED`; protocol/stats/full-state/process audits PASS; five-role SIGN; paper updated. v4 artifact untouched.
- v1/v2/v3 are exploratory only (not gate-bearing)

### 7. Five-role E28 audits
`reviews/{ca,ea,da,rm,np}_e28_*_20261208.md` plus `rm_p5_v4_monitor_20261208.md`.
Historical E27 v1/v2 reports remain untouched.

---

## Closure checklist (all closed)
- [x] P6 five-role sign-off (CA/EA/DA/RM red-line/NP) on the frozen authorization + adjudication (`PHASE_II_P6_AUTHORIZATION.md:102-110`)
- [x] §5 seed-range erratum: applied and documented in authorization §9 with SHA sidecar (freeze statement and v4 use 20263702-51)
- [x] Paper: P6 claim activated as `SYSTEM_GATE_SUPPORTED`; T9 section added; claim boundary re-scoped (`main.tex:186`)
- [x] v1.9 submitted PDF compile + page count + SHA256 (6 pages, 157,088 B, `14552EA4...`)
- [x] v2.4 ACL-review PDF + supplementary (7 pages, 173,524 B, `22ACA0E4...`; 2 pages, 83,328 B, `1CF67CD6...`)
- [x] Commit + push E28/P6/E30 (artifacts, manifests, audits all tracked)

## E30 / Direction C (exploratory; five-role SIGN: CA/EA/DA/RM/NP)

- Cross-model (all width probes synthetic, no checkpoint instantiated): fused conv kernel exact 2.91x at C=3072 and C=6144; adapter session (FP32/stepwise, 12 tokens, n=6, no warmup, fixed order, preliminary) fused 1.079x [1.028,1.130] (340M; percentile CI, t-CI lower 1.006, borderline; Bonferroni x2 p~0.076) and 1.039x [0.990,1.077] (Kestrel); graph capture not implemented on the adapter path (unpinned token tensor; state rebind needs arena port).
- INT8 weight-only GEMV: lm_head 1.75x [1.71,1.88] is the only shape reproducing ~1.75x across v3/v4; other medians 0.745-1.216x (run range 0.667-1.615; launch-floor-bound; synthetic weights, real lm_head rel-L2 ~0.0119); corrected NLL delta +0.00068 [-0.00293,+0.00420] over 1024 tokens (NLL margin PASS only; long-context test chunk, not comparable to 10.786 validation floor); first-call drift 0.00556 (lm_head-only lower bound; full-model T=1 0.005714) > 1e-3 -> Direction C STOPPED per PHASE_II_PLAN:76; graph+INT8 1.45x is exploratory only (uniform-random, constant-token, 6th repeat).
- Evidence: submission/artifacts/E30_DIRECTION_C_EVIDENCE.md; artifacts in results/phase_ii/{p4_fused_conv,p6_cross_model,p7_int8}; manifests e30_run_manifest.json + e30_provenance.json + e30_artifact_status_20261208.json.
