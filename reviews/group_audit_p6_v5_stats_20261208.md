# Group Audit: P6 v5 Aligned-Prompt Statistics, Correctness, and Gate

**Date**: 2026-12-08
**Auditor**: Read-only statistics/gate subagent
**Commit**: HEAD `b348180` (`D:\experiment-tzh`); run base `ee17855`; freeze commit `464ea26`
**Verdict**: **CONDITIONAL** — the statistics, correctness counts, full-state result, and gate all reproduce exactly; there is no HIGH finding and no numerical discrepancy. Two MEDIUM provenance/reproducibility defects (M1, M2) must be closed before the artifact package is treated as fully reproducible. The claim **4.774× [4.603, 4.940]** and **`SYSTEM_GATE_SUPPORTED`** are supported as written.

**One-line answer**: `E31_P6_V5_ALIGNED.md` is numerically correct. Independent recomputation from
`results[].<arm>.decode_wall_ms_per_token` reproduces every stored geomean and percentile CI to the last
stored digit, 50/50 correctness and 5/5 full-state pass are real, the seed ranges are new and disjoint, and the
gate is the pre-registered AND of CI-lower > 1.2, correctness, and full-state. The only defects are in how the
manifest/provenance and the gate generator are pinned, not in the numbers.

---

## 1. Scope and files

| Item | Path | SHA256 | Bytes |
|---|---|---|---|
| Primary run | `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_full_v5_20261208_224416.json` | `01a0997287b030202c6b8fbd6d8bcb783cb3d7fb237153d6eb9105bf83609bc9` | 671,142 |
| Full-state run | `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_full_state_v5_20261208_224939.json` | `451a4458cda18245533cc933eb8b0d45c7d377985fb2b2a872c1cd488d08c726` | 259,616 |
| Gate derivation | `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_gate_derivation_v5_20261208_224416.json` | `72dbfe52ada4fa1969bb17292d5777bd403674dc85609ac3377fd10110f2b195` | 1,693 |
| Protocol | `PHASE_II_P6_V5_PROTOCOL.md` | `ecf6b2ad859ec1ca316d85188bedd3ece0b5d09a574bec738d23b29db795e35e` | 2,919 |
| Run script | `triadic-gdn-inference/scripts/p6_end_to_end_system.py` | `2367a06acd5ec849e243583ec3ced735c208da06556e2181973df154a457535b` | 20,187 |
| Full-state script | `triadic-gdn-inference/scripts/p6_full_state_correctness.py` | `ba8c89f3901c94efb3447806f99d5b867f0e31bf5bce4e211ed77690c73d05e8` | 9,183 |
| Manifest | `triadic-gdn-inference/results/manifests/p6_v5_manifest.json` | 7/7 entries verified | 1,970 |
| Provenance | `triadic-gdn-inference/results/manifests/p6_v5_provenance.json` | 6/6 artifact hashes verified; self-hash `bb5e83f158ba4679a0105046a1602aea0a51a044b07a6d213bf636e011dac3ea` | 2,119 |
| Checkpoint | `triadic-gdn-inference/checkpoints/original/model.safetensors` | `295ecd6605855b3bed9a6be6291064003b6a74bf97c8fca1b64bdc1cb9bdf9d5` | 1,532,214,360 |

Read-only statement: no source, result, manifest, or doc was modified. Temporary recomputation scripts were
written only under `%TEMP%\opencode\`; the only repository file written by this audit is this report.
`git status` was clean before the report was added. A sibling untracked report,
`reviews/group_audit_p6_v5_protocol_20261208.md`, appeared during the audit (another auditor's work); it was not
read, modified, or relied on by this report.

Method: static read of the two run scripts, `build_p6_v5_manifest.py`, `p6_gate_derivation.py`, the protocol
and authorization; independent Python recomputation from the stored per-seed arrays with the same estimator
(`bootstrap_geo_ci`: 10,000 resamples, percentile 95% CI, RNG seed 20261205,
`p6_end_to_end_system.py:298-310`); independent hash verification of every artifact, protocol, script, and
checkpoint. No GPU benchmark was re-run, so the 16 per-step wall times cannot be independently re-measured; they
are stored in the artifact, and their median/consistency is checked below.

---

## 2. Protocol verification

| Check | Result | Evidence |
|---|---|---|
| 50 seeds, contiguous 20264302–20264351 | **PASS** | `p6_full_v5_20261208_224416.json:16-66`; 50 unique, min/max exactly 20264302/20264351; `results[].seed` equals metadata order |
| Aligned prefill 127 | **PASS** | `p6_end_to_end_system.py:147` (`input_ids[:, :-1]` for `aligned`); metadata `p6_full_v5...json:69-70` (`prompt_protocol: "aligned"`, `prefill_tokens: 127`) |
| 128th prompt token as first decode input | **PASS** | `p6_end_to_end_system.py:169` (`idx = input_ids[:, -1:]`); metadata `:71` (`"128th prompt token (aligned)"`) |
| 16 greedy decode steps | **PASS** | `p6_end_to_end_system.py:213`; every arm has `generated` length 16 and `wall_ms_all` length 16 |
| Four arms, same input per seed | **PASS** | `p6_end_to_end_system.py:60-66`, `:419-427`; one `input_ids` tensor per seed is passed to all arms |
| Decode TPOT excludes prefill | **PASS** | prefill is timed separately at `:162-165`; the decode loop is `:212-240`; primary metric is `:252` |
| TPOT is the upper median of 16 steps | **PASS** | `p6_end_to_end_system.py:252` `wall_sorted[len(wall_sorted)//2]`; pre-registered in `PHASE_II_P6_AUTHORIZATION.md:45` (“median per-token wall latency over a 16-token loop”) |
| Prefill is re-run before timing (graph restore) | **PASS** | `p6_end_to_end_system.py:189` and `:199`; capture/restore setup is outside the timed loop |
| Arm order shuffled and recorded | **PASS** | `p6_end_to_end_system.py:420-421`, `:448`; every `arm_order` is a permutation; 22 distinct orders |
| v4 workload untouched | **PASS** | v5 adds `--prompt-protocol` with default `legacy` (`:405-406`); v4 artifact is not regenerated (see §7) |
| No composition with Phase I / E7 | **PASS** | `PHASE_II_P6_V5_PROTOCOL.md:67-70`; `E31_P6_V5_ALIGNED.md:82-87` repeats the red line |

---

## 3. Paired statistics: independent recomputation

Estimator: for each arm, per-seed ratio `baseline_two_pass.decode_wall_ms_per_token /
arm.decode_wall_ms_per_token`; geometric mean over 50; percentile bootstrap over the 50 log-ratios, 10,000
resamples, RNG seed 20261205, indices 250/9750 (`p6_end_to_end_system.py:298-310`, `:316-321`). Recomputed
from the raw `results[].<arm>.decode_wall_ms_per_token` fields, not from the stored aggregate.

| Arm | Stored geomean | Recomputed | Stored 95% CI | Recomputed 95% CI |
|---|---:|---:|---|---|
| `baseline_two_pass` | 1.000000000 | 1.000000000 | [1.000000, 1.000000] | [1.000000, 1.000000] |
| `fused_eager` | 1.040531316 | 1.040531316 | [1.024565, 1.056304] | [1.024565, 1.056304] |
| `fused_conv_eager` | 1.101052154 | 1.101052154 | [1.083747, 1.118112] | [1.083747, 1.118112] |
| `graph_fused_conv` | **4.774115039** | **4.774115039** | **[4.602605616, 4.939553613]** | **[4.602605616, 4.939553613]** |

Stored fields: `p6_full_v5_20261208_224416.json:17951-17953` (graph), `:18014` (gate CI lower).
All differences are exactly `0.0` at double precision. Internal consistency: for all 200 arm-seeds,
`decode_wall_ms_per_token` is the upper median (8th of 16) of `wall_ms_all`, `decode_wall_total_ms` matches
`sum(wall_ms_all)`, and all `generated`/`wall_ms_all`/`gpu_ms_all` arrays have length 16. The evidence doc's rounded values
(`E31_P6_V5_ALIGNED.md:24-28`: 1.041 [1.025, 1.056], 1.101 [1.084, 1.118], 4.774 [4.603, 4.940]) are the
correct roundings.

Cross-arm stored **time** ratios (`p6_full_v5...json:17992, 17999, 18006`) and their inverses:

| Contrast (fast vs slow) | Stored time ratio | Recomputed | Inverse speedup | Inverse CI (endpoints reversed) | Doc |
|---|---:|---:|---:|---|---|
| graph / fused_conv | 0.230629582 | 0.230629582 | **4.335957** | [4.162921, 4.501396] | 4.336 [4.163, 4.501] |
| graph / fused | 0.217952711 | 0.217952711 | **4.588151** | [4.429317, 4.738846] | 4.588 [4.429, 4.739] |
| fused_conv / fused | 0.945033631 | 0.945033631 | **1.058163** | [1.042147, 1.075383] | 1.058 [1.042, 1.075] |

The evidence doc (`E31_P6_V5_ALIGNED.md:30-36`) explicitly says “inverse of the stored time ratios”. Inverting
the percentile endpoints is the correct 95% CI for a monotone transform of the same bootstrap distribution, so
the doc's cross-arm CIs are statistically valid, not a separate un-bootstrapped calculation.

Robustness checks (independent):

- Leave-one-out geomean of the graph ratio: **4.7540–4.8110** (drop-best 4.7540, drop-worst 4.8110).
- All 50 per-seed graph speedups exceed **3.273** (minimum 3.273, maximum 5.872); no single seed drives the result.
- The first seed is the **highest** graph ratio (5.872), so there is no first-seed cold-start inflation.
- GPU-only ratio (`decode_gpu_ms_per_token`) is 4.820, and the descriptive total-loop ratio is 3.824; both are
  consistent with the wall-clock result.
- Arithmetic-mean ratios (not the reported estimator): graph 4.811, fused_conv 1.103, fused 1.042; the geometric
  estimator is the pre-registered one.

### 3.1 Arm-order effect (LOW, conservative)

Arm order is randomized (`p6_end_to_end_system.py:420-421`), but the randomization is not exactly balanced: graph
occupies positions 0/1/2/3 on 11/8/16/15 seeds. The graph ratio is lower when graph runs first:

| Graph position | n | Geomean baseline/graph |
|---|---:|---:|
| 0 (first) | 11 | 4.093 |
| 1 | 8 | 4.969 |
| 2 | 16 | 4.984 |
| 3 | 15 | 4.997 |

Graph-first medians are 9.807 ms vs 7.787 ms otherwise, while baseline medians are similar (38.676 vs 38.080 ms);
this is consistent with allocator/clock warm-up at the start of a seed. The stock geomean 4.774 is a mix; an
equal-weight-by-position geomean is **4.761**, essentially identical. Because the effect only lowers the headline,
it is conservative for the gate. All 50 per-seed ratios remain ≥ 3.273. Reported as LOW, not a gate threat.

---

## 4. 50-seed correctness gate

Recomputed directly from `results[].graph_fused_conv` vs `results[].fused_conv_eager`:

| Check | Result | Evidence |
|---|---|---|
| Generated tokens identical | **50/50** | `p6_full_v5...json:18015`; per-seed `generated` lists |
| Step-0 first-logit SHA256 identical | **50/50** | `first_logit_sha256` non-null on both arms for all 50 seeds |
| State-digest chain identical | **50/50** | `state_chain` length 17 on both arms for all 50 seeds |
| State chain is non-trivial | **PASS** | 50 distinct chain[0] values; 50 distinct chain[16] values; graph vs baseline chains agree only at step 0 (50/50) and differ at every decode step (0/50), so the two-pass and fused decode paths are not aliases |
| Conv ablation is exactly correct | **PASS (extra)** | `fused_conv_eager` vs `fused_eager` state chains agree at all 17 positions on all 50 seeds, consistent with the 1.058× conv result |

The gate flag stored at `p6_full_v5...json:18015` is `true`, and it is the same `all(...)` expression as
`p6_end_to_end_system.py:368-382`. The state digest is a summary digest (norm/mean/max/min of S and
conv_hist per layer, `p6_end_to_end_system.py:265-281`), as pre-registered in
`PHASE_II_P6_AUTHORIZATION.md:52-54`; it is supplemented, not replaced, by the full-state artifact below.

Baseline-vs-graph is not claimed to be identical: graph-vs-baseline generated-token agreement averages 0.99
(one seed 8/16, the other 49 seeds 16/16), and first-logit max rel-L2 is 0.0101 with 50/50 top-1 agreement. This
is disclosed as descriptive only, not part of the graph correctness gate (`PHASE_II_P6_AUTHORIZATION.md:68-73`).

---

## 5. Full-state correctness (5 seeds × 5 steps × 24 layers)

Artifact: `p6_full_state_v5_20261208_224939.json`. Seeds **20264402–20264406**, capture steps **1, 2, 4, 8, 16**,
24 layers, 16 decode steps. Every requested check is exact:

| Check | Result |
|---|---|
| Seeds / steps / layers | 5 / {1,2,4,8,16} / 24 |
| Full-vocabulary logits SHA equal | **25/25 step records**, all `sha_equal: true` |
| Logits rel-L2 / max-abs | **0.0 / 0.0** on all 25 records |
| Full per-layer S SHA equal | **600/600 layer comparisons** (5×5×24), all true |
| Full per-layer conv_hist SHA equal | **600/600**, all true |
| S / conv_hist rel-L2 and max-abs | **0.0 / 0.0** on all 600+600 comparisons |
| Generated tokens | 5/5 `tokens_match: true` |
| Per-seed `pass` | 5/5 true; `summary.all_pass: true` |

Stored evidence: `p6_full_state_v5...json:6-20` (seeds and capture steps), per-seed `pass` at `:1925, :3826, :5727, :7628,
:9529`, summary at `:9533-9535`; the gate doc copies the summary at
`p6_gate_derivation_v5_20261208_224416.json:73-75`.

**Does the code compare full tensors, not summaries?** Yes:

- `_state_snapshot` clones the full `S` (`[B,H,E,K,V]`) and full `conv_hist` (`[B,3,C]`) buffers for every layer
  (`p6_full_state_correctness.py:53-61`; buffer definitions in `src/models/static_state_arena.py:16-20, 51-54`).
- `_cmp` subtracts and hashes the full tensors (`p6_full_state_correctness.py:41-50`); `compare` iterates all
  24 layers and both state tensors (`:135-152`).
- `capture_arm` captures the full `logits` output of `lm_head` (`:126`; full vocab is 32,000 per
  `checkpoints/original/config.json`), not a top-1 summary.
- The pass criterion is exact SHA equality plus `rel_l2 == 0.0` and `max_abs == 0.0` (`:193-197`).

The one evidence limitation is that the artifact stores only the comparison booleans and rel-L2/max-abs, not the
SHA values or tensor shapes (L1 below). The static code review confirms the comparisons are full-tensor, and the
per-layer count is 24 on every step.

---

## 6. Gate

The v5 gate is the strict AND stated in `PHASE_II_P6_V5_PROTOCOL.md:55-57` and implemented in
`build_p6_v5_manifest.py:41-45`:

```
gate = primary["ci_lower"] > 1.2 and correctness and full_state
```

| Condition | Value | Result |
|---|---|---|
| Primary CI lower > 1.2 | 4.602605616 > 1.2 | **PASS** |
| 50-seed correctness | 50/50 tokens + 50/50 step-0 SHA + 50/50 state chain | **PASS** |
| Full-state | 5/5 seeds, 24 layers, all SHA equal, all rel-L2/max-abs 0.0 | **PASS** |
| Verdict | `SYSTEM_GATE_SUPPORTED` | `p6_gate_derivation_v5...json:81` |

The gate document's numeric fields are exact copies of the verified aggregates:
`decode_tpot` equals `p6_full_v5...json:17951-17953` (`gate:64-66`), `correctness_gate_graph_vs_eager` is `true`
(`gate:70`), `full_state_gate` is `true` (`gate:71`), and `full_state_summary` equals the full-state summary
(`gate:73-75`). The protocol hash in the gate doc is `ecf6b2ad...` (`gate:5`), matching the sidecar and manifest.

---

## 7. Seed hygiene, pre-registration, and p-hacking assessment

### 7.1 Seed ranges

| Artifact | Seeds | n | Overlap with v5? |
|---|---|---|---|
| P6 v1 | 20263302–20263351 | 50 | none |
| P6 v2 | 20263502–20263551 | 50 | none |
| P6 v3 | 20263602–20263651 | 50 | none |
| P6 v4 | 20263702–20263751 | 50 | none |
| **P6 v5 primary** | **20264302–20264351** | **50** | — |
| **P6 v5 full-state** | **20264402–20264406** | **5** | none (disjoint from the 50) |

The 50 seeds are unique and contiguous (`p6_full_v5...json:16-66`; `:73-74` `status: complete`,
`n_seeds_completed: 50`). A scan of every JSON under `triadic-gdn-inference/results/` found the v5 seed values
only in the three v5 artifacts, i.e. no reuse in another experiment. The full-state seeds are also disjoint from
the primary 50 and from v4.

### 7.2 Pre-registration

- `PHASE_II_P6_V5_PROTOCOL.md.sha256:3` records `frozen_utc=2026-12-08T14:41:37.6144111Z`; the run id
  `20261208_224416` implies a 14:44:16Z start, so the protocol bytes predate the run by ~2.5 minutes.
- The protocol fixes the aligned sequence (`:16-26`), the four arms (`:28-41`), the 50 seeds (`:43-45`), and the
  gate (`:47-58`). The authorization fixes the primary arm and threshold (`PHASE_II_P6_AUTHORIZATION.md:28-39,
  66-78`).
- The protocol and sidecar were committed in `464ea26` at 22:51:38 local (14:51:38Z), after the run (14:49:19Z
  end). The pre-registration claim therefore rests on the file mtime/sidecar, not on an external timestamp.
  This is normal for this repo but is a LOW audit-trail note (L4).

### 7.3 Is there evidence of p-hacking or seed shopping?

**No.** Specifically:

- v4 already passed the same 1.2× gate before v5: CI lower 4.646801 (`p6_gate_derivation_v4_20261208_081552.json:12-16`),
  verdict `SYSTEM_GATE_SUPPORTED`. v5 is a workload-alignment correction, not a rescue of a failed gate, and its
  CI lower (4.603) is slightly *lower* than v4's, which is the opposite of seed shopping.
- The primary arm `graph_fused_conv` and threshold 1.2 are pre-registered (`PHASE_II_P6_AUTHORIZATION.md:34-35`);
  the gate is not max-of-four-arms.
- There is exactly one v5 primary artifact, one full-state artifact, and no retry/partial v5 file; the run is
  `complete`, `exit_code: 0`, 50/50 seeds.
- The headline is robust: all 50 per-seed graph ratios > 3.27, leave-one-out 4.754–4.811, total-loop 3.824, and
  an equal-weight-by-arm-position estimate of 4.761. No single seed or order stratum carries the claim.
- The only un-pre-registered choice is the exact five full-state seeds (the protocol says “5 seeds” without a
  range; `PHASE_II_P6_V5_PROTOCOL.md:55`). That check is a bitwise correctness check, not a performance gate, and
  only one full-state artifact exists, so it does not create a performance-selection channel. Reported as L3.

---

## 8. Manifest, provenance, checkpoint, and v4 immutability

### 8.1 Hashes verified

| Item | Recorded | Recomputed | Result |
|---|---|---|---|
| 7 manifest entries (run, full-state, gate, protocol, 2 scripts, provenance) | `p6_v5_manifest.json:5-54` | byte SHA + byte counts | **7/7 PASS** |
| 6 provenance artifact hashes | `p6_v5_provenance.json:20-27` | byte SHA | **6/6 PASS** |
| Provenance self-hash | `bb5e83f1...` | `bb5e83f1...` | **PASS** |
| Protocol | `ecf6b2ad...` | `ecf6b2ad...` | **PASS** |
| Run scripts | `2367a06a...`, `ba8c89f3...` | same | **PASS** |
| Checkpoint | `295ecd66...` | `295ecd66...` (1,532,214,360 bytes) | **PASS** |
| GPU/torch/triton | RTX 3050 Ti, 2.14.1+cu130, 3.9.0 | metadata `:9-11` | **PASS** |

The checkpoint SHA also matches `results/manifests/model_manifest.json:19-22` (case-insensitive), and the run
metadata `:7` and provenance `:7` agree.

### 8.2 v4 untouched

The v4 artifact is `p6_full_v4_20261208_081043.json`, SHA
`e583fa56767a3ead3c1172b8d8f6023ca733e5e718298a6220f90bf590962b86`; this is exactly the
`source_sha256` in `p6_gate_derivation_v4_20261208_081552.json:4`. `git diff HEAD` over the v4 artifact and
v4 gate files is empty, and the last commit touching them is `c200aaa`; `464ea26` adds the v5 files and the
aligned-protocol switch (and adds the step-0 SHA to the correctness expression), but does not modify the v4
artifacts. **v4 is unchanged.**

### 8.3 MEDIUM finding M1 — manifest/provenance are not reproducible from the committed builder

The committed builder cannot emit the committed manifest/provenance:

- `build_p6_v5_manifest.py:67-82` enumerates exactly **6** entries (run, full-state, gate, protocol, two
  scripts). The committed manifest has **7** entries, adding the provenance self-entry at
  `p6_v5_manifest.json:49-54` (`n_entries: 7`, `:4`).
- `build_p6_v5_manifest.py:92-109` builds provenance with no `git_head_at_run`, `git_head_at_freeze`, or
  `git_head_note`. The committed provenance has all three at `p6_v5_provenance.json:28-30`.
- Git confirms the manual patch: at `464ea26` the manifest had 6 entries and the provenance had none of the
  three fields; `b348180` adds +9/−1 lines to the manifest and +5/−1 to the provenance, while
  `build_p6_v5_manifest.py` is byte-identical at `464ea26` and HEAD (content SHA256
  `7ee896cef00ffa74da48149b5bc0edcde27eaf2127e2680a4ba1497bfa2c8a8c`).
- The timestamps were not updated either: `p6_v5_manifest.json:3` still says `created_utc 14:50:29` and
  `p6_v5_provenance.json:4` says `generated_utc 14:50:29.316069`, while both files were rewritten at 22:52:01
  local (L7).

Integrity is intact — all recorded hashes verify — but a third party running the committed builder gets a
different manifest/provenance. This is the main reason the verdict is CONDITIONAL rather than PASS.

### 8.4 MEDIUM finding M2 — the v5 gate generator is not pinned, and the generic gate script is stale

- The v5 gate document is produced by `build_p6_v5_manifest.py:41-65` (schema `p6_gate_derivation_v5`), but that
  script is not listed in `p6_v5_manifest.json` or `p6_v5_provenance.json`; only the two run scripts are pinned
  (`manifest:34-46`).
- The repository's obvious gate script, `p6_gate_derivation.py:78-110`, is schema `p6_gate_derivation_v2` and has
  no full-state gate at all. Running it on the v5 artifact would produce a different gate document without
  `full_state_gate`, so it cannot reproduce the v5 gate artifact and does not encode the v5 protocol's gate rule.
- The v5 gate doc's three inputs are exact copies of verified aggregates (we recomputed them), so this is a
  provenance/auditability defect, not a wrong verdict.

### 8.5 LOW findings

- **L1 — Full-state artifact stores comparisons, not hashes/shapes.**
  `p6_full_state_correctness.py:45-49` emits only `rel_l2`, `max_abs`, `sha_equal`, `top1_agree`; the JSON has no
  SHA values or tensor shapes. The full-tensor comparison is confirmed by code review (`:53-61`, `:135-152`),
  but an external reviewer cannot recompute the SHA equality from the artifact alone.
- **L2 — Arm-order effect.** Graph-first seeds give 4.093× vs 4.969–4.997× when graph runs later; positions are
  11/8/16/15 (`p6_end_to_end_system.py:420-421`; per-seed `arm_order`). Conservative for the headline; see §3.1.
- **L3 — Full-state seed range not pre-registered exactly.** Protocol `:55` says “5 seeds” but not
  20264402–20264406; the artifact `:6-12` records the actual range. No retry artifacts exist.
- **L4 — Pre-registration timestamp is self-recorded.** Sidecar `PHASE_II_P6_V5_PROTOCOL.md.sha256:3` says
  `frozen_utc 14:41:37Z`, before the 14:44:16Z run start, but the commit is after the run (22:51:38 local).
  The sidecar and mtime support the claim; there is no external timestamp.
- **L5 — Run metadata `git_head` is the pre-v5 base.** `p6_full_v5...json:13` records `ee17855`, which does not
  contain the v5 script; the exact script is pinned by `code_sha256` (`:14`) and the manifest, and provenance
  `:28-30` discloses the situation.
- **L6 — Full-state artifact has no git/code hash.** `p6_full_state...json:2-20` records ckpt/device/seeds but
  not `git_head` or `code_sha256`; the manifest pins the artifact and the full-state script.
- **L7 — Manifest/provenance timestamps predate their final bytes.** See M1; the `created_utc`/`generated_utc`
  fields were not refreshed after the 22:52:01 edit.
- **L8 — The 50-seed state check is a summary digest, not full-state.** The chain hashes norm/mean/max/min per
  layer (`p6_end_to_end_system.py:265-281`), as documented in `PHASE_II_P6_AUTHORIZATION.md:52-54`; full tensors
  are covered only by the 5-seed full-state run. This is correctly scoped in `E31_P6_V5_ALIGNED.md:38, 40-49`
  but should not be read as 50-seed full-tensor equality.
- **L9 — The gate builder binds artifacts by lexicographic “latest”, not by run ID.** `latest()` returns
  `sorted(files)[-1]` (`build_p6_v5_manifest.py:23-27`) and the builder pairs `p6_full_v5_*` with
  `p6_full_state_v5_*` without checking a shared run ID or seed range (`:31-32`). With the current single pair this
  is harmless, but adding a later full-state file would silently change the gate inputs. Bind by run ID or an
  explicit seed-range check.
- **L10 — The gate builder does not assert the pre-registered n=50 or seed range.** `:41-45` reads the CI,
  correctness flag, and full-state summary without checking `n_seeds_completed == 50` or that the gate artifact's
  seeds are 20264302–20264351. The present artifact is 50/50, but the gate code would also accept a short run if
  its CI lower and correctness flags passed.

---

## 9. Findings summary

| ID | Severity | Finding | Effect on claim |
|---|---|---|---|
| M1 | MEDIUM | Committed manifest/provenance cannot be generated by committed `build_p6_v5_manifest.py` (6 vs 7 entries; 3 extra provenance fields; manual `b348180` edit) | none on numbers; reproducibility only |
| M2 | MEDIUM | v5 gate generator not pinned; `p6_gate_derivation.py` is v2 without full-state | none on verdict; auditability only |
| L1 | LOW | Full-state artifact stores booleans/rel-L2, not SHA values/shapes | evidence is code-review-dependent |
| L2 | LOW | Graph-first arm order lowers ratio (4.093 vs ~4.98); unbalanced positions | conservative; all 50 ≥ 3.27 |
| L3 | LOW | Exact five full-state seeds not named in protocol | no performance-selection channel |
| L4 | LOW | Pre-registration timestamp self-recorded; commit after run | supported by sidecar/mtime |
| L5 | LOW | Run `git_head` is pre-v5 base commit | disclosed; script hash pins actual code |
| L6 | LOW | Full-state artifact lacks git/code metadata | manifest pins artifact/script |
| L7 | LOW | Manifest/provenance timestamps stale after manual edit | cosmetic |
| L8 | LOW | 50-seed state gate is a summary digest, not full tensors | correctly scoped; 5-seed full-state covers it |
| L9 | LOW | Gate builder binds artifacts by lexicographic latest, not run ID | single pair today; latent |
| L10 | LOW | Gate builder does not assert n=50/seed range | present artifact is 50/50; latent |

No HIGH findings. No numerical, correctness, or gate-rule failure was found.

---

## 10. Recommendations

1. **Regenerate the manifest/provenance with the committed builder** (or commit the actual builder used) so the
   7th provenance entry and `git_head_at_run`/`git_head_at_freeze`/`git_head_note` are emitted deterministically;
   then refresh `created_utc`/`generated_utc`. This closes M1.
2. **Pin the gate generator** (`build_p6_v5_manifest.py`) in the manifest/provenance, and either update
   `p6_gate_derivation.py` to schema v5 with the full-state AND or mark it explicitly as a v2/v4-only tool. This
   closes M2.
3. **Strengthen the full-state artifact**: store per-seed/step/layer SHA values (or a compact SHA sidecar) and
   tensor shapes/dtypes, so a reviewer can verify the equality claims without trusting the comparison code
   (L1). Record the exact five full-state seeds in the protocol (L3).
4. **Record `git_head` and `code_sha256` in `p6_full_state_v5...json`** for symmetry with the primary artifact
   (L6).
5. **Optionally report the arm-order-stratified estimate** (4.093 first vs 4.969–4.997 later; equal-weight 4.761)
   in the evidence doc, and state that decode TPOT is the median of 16 steps (authorization `:45`) (L2).
6. No change to the headline is required: **4.774× [4.603, 4.940]**, 50/50 correctness, 5/5 full-state, and
   `SYSTEM_GATE_SUPPORTED` stand.

---

## 11. Overall verdict

**CONDITIONAL.** The statistical and gate claims are **supported as written**:

- per-arm paired geomeans and 95% percentile CIs reproduce exactly from
  `results[].<arm>.decode_wall_ms_per_token` — graph **4.774115 [4.602606, 4.939554]**, fused_conv **1.101**,
  fused **1.041**;
- the stored cross-arm time ratios **0.23063 / 0.21795 / 0.94503** invert exactly to the doc's
  **4.336 [4.163, 4.501] / 4.588 [4.429, 4.739] / 1.058 [1.042, 1.075]**;
- the 50-seed correctness gate is **50/50** on tokens, step-0 logit SHA, and state chain;
- the full-state gate is **5/5 seeds × 5 steps × 24 layers**, with all SHA equal and max rel-L2/max-abs **0.0**
  for full logits, S, and conv_hist, and the code does compare full tensors;
- the gate is the pre-registered AND: CI lower **4.603 > 1.2**, correctness, and full-state — all true;
- seeds are new and disjoint, the run is complete, and there is no evidence of p-hacking or seed shopping;
- manifest/provenance, protocol/script, checkpoint, and v4-immutability hashes all verify.

The conditions are packaging-only (M1, M2) and do not change any number or the gate verdict. Until they are
closed, the artifact should be cited with the caveat that the committed manifest/provenance are not
byte-reproducible from the committed builder and that the v5 gate generator is not pinned.

---

*Read-only audit. This report is the only repository file written.*

**Closure (HEAD `2f416e6`, 2026-12-08)**: M1/M2 **closed** — `p6_v5_manifest_v2.json` 10/10 worktree hashes verify, `p6_v5_provenance_v2.json` (self-hash `be791076…`) is exactly the committed `build_p6_v5_manifest_v2.py` (`5d92d3fa…`) output for the recorded build head/timestamps, and pinned `p6_gate_derivation.py` (`c33b4e0a…`) byte-identically reproduces `p6_gate_derivation_v5_20261208_224416_pinned.json` (`7035b74e…`); **final verdict PASS**.

**Closure (HEAD `b257eff`, 2026-12-08)**: canonical-LF v2 verified — all 10 `sha256` values equal `git show HEAD:<path>` blobs, `build_p6_v5_manifest_v2.py` (`ebca189a…`) reproduces both v2 files, and the canonical LF `p6_gate_derivation.py` (`e50dee13…`) reproduces the pinned gate (`e84f24f9…` canonical / `7035b74e…` worktree); numbers/gate unchanged; M1/M2 remain closed; **PASS holds**.
