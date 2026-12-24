# DA Audit — Phase III WP2–WP4 (GDN-340M Arena, Graph Smoke, Full-State, 10-Seed Pilot)

**Role**: Data Analyst (DA)  
**Date**: 2026-12-09 (local, UTC+08:00)  
**Snapshot**: HEAD `ebbd1af2e6ff26e84be50c0cacbb36ae75aa1b42` — *Phase III WP2-WP4: GDN-340M arena, graph smoke, 5-seed full-state, 10-seed pilot*  
**Branch**: `phase-iii-gdn340m`  
**Baseline**: `v1.9` = `ba7ef977240872fb49882d55ab48106b2dae6850`  
**Scope**: `gdn340m_arena_smoke_20261209_013617.json`, `gdn340m_full_state_20261209_013804.json`, `gdn340m_pilot_10seed_20261209_014028.json`, `phase_iii_gdn340m_wp2_wp4_manifest.json` + provenance, the four listed scripts, and the Phase III protocol/plan.  
**Read-only**: this DA modified no source, artifact, manifest, manifest entry, or signed report; only this report was written. Sibling agents modified files concurrently after the snapshot (see §0). No GPU experiment was run by this DA; all checks are JSON/statistical/code recomputation.

**Verdict**: **CONDITIONAL** — every requested numeric claim reproduces exactly (arena/graph parity, 5-seed full-state, pilot point estimates/CIs/correctness), but the audit found a false full-state protocol label, a non-checkout-stable manifest hash table, incomplete WP2/WP3/WP4 gate records, and timing-before-C2 sequencing at the audited snapshot. These are documentation/provenance/coverage defects, not fabricated data.

---

## 0. Snapshot note (important)

The worktree was not clean during the audit and HEAD moved during it:

- Early in the audit, `git status` showed tracked edits to `PHASE_III_GDN340M_PROTOCOL.md`, `reviews/rm_phase_iii_wp01_20261209.md`, and `triadic-gdn-inference/scripts/p8_gdn340m_canonical_prefill.py`. Those WP0/WP1 edits were committed as `972b811` while this audit was running.
- HEAD then advanced to `ea0490d` (`Phase III WP5: freeze GDN-340M 50-seed confirmatory protocol`).
- `git diff --name-status ebbd1af ea0490d` changes only WP0/WP1/WP5 files; the three WP2–WP4 artifacts, their manifest, and their provenance are byte-untouched between `ebbd1af` and `ea0490d`. All numeric/hash checks below are therefore against the `ebbd1af` artifacts.
- Post-snapshot files (`gdn340m_canonical_prefill_20261209_014428.json`, `gdn340m_oracle_parity_20261209_014502.json`, `p8_gdn340m_oracle_parity.py`, `gdn340m_wp0_pytest.log`, `reviews/ca_phase_iii_wp01_20261209.md`, `reviews/da_phase_iii_wp01_20261209.md`) are **excluded** from this verdict. They are discussed only in §7 as prospective closure, not as `ebbd1af` evidence.
- Later in the audit, sibling agents modified the three WP2–WP4 scripts (`p8_gdn340m_arena_smoke.py`, `p8_gdn340m_full_state.py`, `p8_gdn340m_four_arm.py`) — including the aligned 127+1 fix in the smoke/full-state scripts and a finite/`pass` check in the pilot — and added WP5 artifacts (e.g., `gdn340m_confirmatory_50seed_20261209_014959.*`, `gdn340m_full_state_wp5_20261209_015559.json`, `gdn340m_gate_20261209_015559.json`, `gdn340m_graph_stress_20261209_015906.json`, `gdn340m_arena_smoke_aligned_20261209_015941.json`). Those changes post-date `ebbd1af` and are **not** evidence for this report; the findings below refer to the committed `ebbd1af` scripts and the named artifacts. The post-snapshot full-state fix confirms F1 was real and is being addressed prospectively.

This matters because the pilot ran at `01:41:48` local and the oracle-parity artifact was created at `01:45:24` local — after the pilot — and was committed only in `972b811`, after `ebbd1af`.

---

## 1. Verdict summary

| # | Requested check | Result |
|---|---|---|
| 1 | Arena smoke: graph vs arena eager logits/state SHA equal; pointer stable; peak 1681 MiB; `pass: true`; dict-vs-arena tiny difference disclosed | **PASS (numeric)** — exact `sha_equal: true`, `state_match: true`, pointers `true`, peak `1681`, `pass: true`, exit 0. **Condition**: no “tiny difference” exists in the artifact; dict-vs-arena is reported as exactly `0.0`, and the comparison is confounded with fused-vs-torch conv. |
| 2 | Full-state: 5/5 seeds, steps 1/2/4/8/16, 24 layers, full logits/S/conv, all SHA equal, max rel-L2 0, tokens match | **PASS (numeric) / CONDITIONAL (label)** — 5/5, 25 logits + 600 S + 600 C comparisons, 0 mismatches, all max rel-L2 `0.0`, tokens match 5/5. **Condition**: the artifact’s `protocol` label is false; the code does 128-token prefill, not the claimed 127+1 aligned protocol. |
| 3 | Pilot: 10 seeds 20265102–20265111; graph 3.0437 [2.9286, 3.1799]; fused_conv 1.1693 [1.1045, 1.2385]; fused 1.0705; correctness true; randomized arm order; no gate claim | **PASS (numeric) / CONDITIONAL (status)** — all numbers reproduce to the last recorded digit; 10/10 graph-vs-fused-conv exact; 8 distinct arm permutations; no gate key in JSON. **Condition**: pilot is exploratory only, WP4 gate records are incomplete, and it ran before C2 at the audited snapshot. |
| 4 | Manifest 8/8 hashes/bytes; provenance ckpt/script hashes; no v1.9 modification | **PASS at the audited snapshot / CONDITIONAL on HEAD** — 8/8 matched before the post-snapshot sibling edits (the post-snapshot check was 5/8 because three scripts were edited); checkpoint and 4/4 script hashes matched at the snapshot. `git diff v1.9^{} ebbd1af` = 21 additions, 0 modifications/deletions; no `paper/`, `submission/`, or existing results path. **Condition**: 7/8 manifest entries fail against the committed LF blobs because the manifest hashes CRLF worktree bytes. |
| 5 | Inconsistencies between protocol, artifacts, and claims; pilot not confirmatory | **CONDITIONAL** — pilot is not confirmatory (correct), but full-state protocol is mislabeled; the smoke’s `pass` gate ignores dict-vs-arena; WP2/WP3 gates lack the required replay/200-step/isolation evidence; WP4 lacks temperature/RSS/PID/log/monitor records. |

---

## 2. Arena smoke — exact parity and pointer/memory checks

Artifact: `triadic-gdn-inference/results/phase_iii/gdn340m_arena_smoke_20261209_013617.json` (1,359 B, SHA256 `40369c4719e51203c923a2b7fb1750945d2f74beaf4b6ef71c7c9b3533722689`).

### 2.1 Numeric reproduction

| Check | Artifact value | Independent check |
|---|---|---|
| `prompt_len` / `token` / canonical state | `128` / `906` / `9e40d162…03ee` | Matches WP1 canonical state `9e40d162920b38f15ff64c34ac67821998cc1818c3f515875d2ac493c49403ee` |
| `dict_eager.logits_sha256` | `a89147f0c779c7ba2d81b42760f9e298cf6564cded880ef62851164ecef74520` | Same as `arena_eager.logits_sha256` (`:10-14`) |
| `dict_eager.state_sha256` | `e6dbb8916ca93971c5709b6dc873a0fa3eab37e78d0a6cf3a48e92062a4e18de` | Same as `arena_eager.state_sha256` (`:11-15`) |
| `arena_eager.logits_cmp_vs_dict` | `rel_l2 0.0`, `max_abs 0.0`, `sha_equal true`, `top1_agree true` (`:16-21`) | Re-read exact; no rounding |
| `arena_eager.state_match_vs_dict` | `true` (`:22`) | Exact |
| `graph.logits_cmp` vs arena eager | `rel_l2 0.0`, `max_abs 0.0`, `sha_equal true`, `top1_agree true` (`:27-32`) | Exact |
| `graph.state_match` | `true` (`:33`) | Exact |
| `pointer_stable_before` / `_after` | `true` / `true` (`:35-36`) | Boolean backed by `data_ptr()` checks (`static_state_arena.py:75-86`) |
| `peak_memory_mib` | `1681` (`:37`) | 1.64 GiB, below the 3.5 GiB soft cap (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:297`) |
| `pass` / `exit_code` | `true` / `0` (`:39-40`) | Consistent |

Code path: `p8_gdn340m_arena_smoke.py:69-83` builds the dict eager session and the arena session from the same canonical cache; `:94-114` warms, captures, replays one step, and compares full logits plus the combined 24-layer S/conv state. The graph comparison is against the arena eager step (`:111`), not against the dict path.

### 2.2 Finding — “dict-vs-arena tiny difference” is not what the artifact says

The requested audit line says “dict-vs-arena tiny difference disclosed (fused conv vs torch conv).” The artifact does **not** contain a tiny difference and does not contain a disclosure note:

- `arena_eager.logits_cmp_vs_dict.rel_l2 = 0.0`, `max_abs = 0.0`, `sha_equal = true` (`gdn340m_arena_smoke_20261209_013617.json:16-21`).
- `arena_eager.state_match_vs_dict = true` (`:22`).
- The two logits SHA256 are identical (`a89147f0…4520`, `:10` and `:14`).

The exact equality is plausible because the model is loaded in CPU FP32 (`gdn340m_adapter.py:528-530`), the arena allocates FP32 S/conv (`gdn340m_arena.py:37-41`), `fused_conv_update` performs per-product FP32 rounding and an FP32 reduction (`fused_conv_update.py:39-52`), and both paths use the same fused recurrent kernel (`decode_mode="fused"`; `kernel_dtype` default BF16 in both). The comparison is nevertheless **not a pure dict-vs-arena container swap**: the arena constructor defaults `use_fused_conv=True` (`gdn340m_arena.py:22-23`), while the dict `_attn_decode` uses the torch `cat`/multiply/sum conv (`gdn340m_adapter.py:663-665`). The artifact therefore tests `dict + torch conv` vs `arena + fused conv` in one shot and labels it “dict vs arena.”

**Impact**: numeric result is exact and plausible; the wording is wrong. A reviewer who expects a nonzero fused-vs-torch delta will find `0.0` and may suspect the comparison did not actually exercise the fused path. Conversely, if a nonzero delta appears at another dtype/driver, this artifact provides no disclosure or tolerance for it.

**Additional gate defect**: the smoke’s `pass` flag is
`graph_ok and graph_cmp and graph_cmp["sha_equal"] and graph_state_match and pointers_before and pointers_after` (`p8_gdn340m_arena_smoke.py:135-136`). It does **not** include `dict_cmp["sha_equal"]` or `dict_state_match`. A dict-vs-arena divergence would not fail `pass`; it would only be printed. The reported `pass: true` is therefore a graph-vs-arena pass, not a dict-vs-arena pass.

### 2.3 Finding — WP2 pointer/replay gate is only partially evidenced

The WP2 exit gate requires “Record `data_ptr()` before capture and after 1/2/8/32/200 replays” (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:216`). The smoke records only two booleans, `pointer_stable_before` and `pointer_stable_after` (`gdn340m_arena_smoke_20261209_013617.json:35-36`), after one capture and one replay (`p8_gdn340m_arena_smoke.py:94-114`). There are no raw `data_ptr()` values and no 1/2/8/32/200 replay schedule. The boolean is meaningful (`static_state_arena.py:75-86` checks both object identity and underlying `data_ptr`), but the pre-registered record is missing.

---

## 3. Full-state — 5/5 exact, but the protocol label is false

Artifact: `triadic-gdn-inference/results/phase_iii/gdn340m_full_state_20261209_013804.json` (262,342 B, SHA256 `fab65af64b165fdb152c77e03c05ba6fab0cd866f0a70305860e6bc056fbb05d`).

### 3.1 Numeric reproduction

| Check | Artifact | Independent scan |
|---|---|---|
| Seeds | `20265002–20265006`, 5 (`:7-12`) | 5 unique, no duplicates |
| Decode tokens / capture steps | `16` / `[1, 2, 4, 8, 16]` (`:14-21`) | 16 generated per seed; both step sets exact |
| Layers | 24 per step | 5 seeds × 5 steps × 24 = 600 layer snapshots |
| Logits comparisons | 5 seeds × 5 steps = 25 | 25/25 `sha_equal: true`, `top1_agree: true` |
| S comparisons | 600 | 600/600 `sha_equal: true`, `top1_agree: true` |
| Conv-history comparisons | 600 | 600/600 `sha_equal: true`, `top1_agree: true` |
| `tokens_match` | `true` for every seed (e.g. `:31`) | 5/5 |
| `max_logits_rel_l2` / `max_S_rel_l2` / `max_C_rel_l2` | `0.0` / `0.0` / `0.0` (`:9597-9599`) | All zero |
| `summary.n_seeds` / `n_pass` / `all_pass` | `5` / `5` / `true` (`:9593-9596`) | Exact |
| `exit_code` | `0` (`:9601`) | Exact |

Per-seed `pass` is true (e.g. seed 20265002 at `:1937-1938`), and the summary is `5/5`. The comparison is graph-fused-conv vs fused-conv eager, full logits + full 24-layer S/conv, as claimed in `metadata.comparison` (`:23`).

### 3.2 Finding — `metadata.protocol` is wrong (128-token prefill, not 127+1)

The artifact says:

> `"protocol": "aligned 127 prefill + 128th prompt token first decode + 16 decode"` — `gdn340m_full_state_20261209_013804.json:22`

The producing code does something different:

```python
# p8_gdn340m_full_state.py:149-151
prompt = torch.randint(0, 32000, (1, 128), device=args.device)
logits_pre, cache = canonical_prefill(gpt, prompt, torch.device(args.device))
first_token = int(logits_pre[0, -1].argmax().item())
```

That is a **128-token prefill**, followed by the model’s own argmax as the first decode input. The pilot implements the claimed protocol correctly:

```python
# p8_gdn340m_four_arm.py:168-170
prompt = torch.randint(0, 32000, (1, 128), device="cuda")
pre_logits, cache = canonical_prefill(gpt, prompt[:, :-1], torch.device("cuda"))
first_token = int(prompt[0, -1].item())
```

Consequences:

1. The full-state step-1 snapshot is one position **ahead** of the pilot’s step-1 snapshot. In the pilot, step 1 is after feeding the 128th prompt token; in the full-state, step 1 is after feeding the model’s prediction for position 129.
2. The 5-seed full-state check is not on the same aligned protocol as the 10-seed pilot or the WP4/WP5 aligned protocol (`PHASE_III_GDN340M_PROTOCOL.md:48`; plan `:229`).
3. The graph-vs-eager parity itself remains valid because both arms start from the same 128-token canonical cache and the same `first_token`; the 5/5 exact result stands for “graph vs fused-conv eager at 128 prefill + 16 decode.” It does **not** stand for the protocol named in the metadata.

This is a protocol-label defect, not a numerical mismatch. It should be fixed by either relabeling the artifact to “128-token prefill + 16 decode” or rerunning with `prompt[:, :-1]` and `prompt[0, -1]`. The artifact also records no prompt token IDs or prompt SHA (`:1-25`), so the actual 128-token prompt cannot be reconstructed from the JSON alone; only the seed and `first_token` are recorded.

### 3.3 Finding — no 200-step finite stress / C0–C5 isolation in this artifact set

The WP3 exit gate requires “capture succeeds; **200 steps finite**; token/state/logit parity; full-state snapshots pass on 5 independent seeds at steps 1/2/4/8/16” (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:225`). The artifact covers the 5-seed 16-step full-state half; it contains no 200-step finite-state stress and no C0–C5 isolation record. The smoke covers one captured replay (`p8_gdn340m_arena_smoke.py:94-114`). If the commit message “WP2-WP4” is read as WP3 gate closure, it is overstated.

---

## 4. 10-seed pilot — numbers exact, exploratory only

Artifact: `triadic-gdn-inference/results/phase_iii/gdn340m_pilot_10seed_20261209_014028.json` (130,436 B, SHA256 `2cd33e5621e8403d3714d3fc9ab442fa358263e3235706766b7728a350436516`).

### 4.1 Numeric reproduction

| Claim | Artifact value | Recomputed |
|---|---|---|
| Seeds | `20265102–20265111`, 10 (`:6-16`) | 10 unique, exact |
| `graph_fused_conv` geo ratio | `3.0437309902420027` (`:3498-3499`) | **3.0437309902** |
| graph 95% CI | `[2.9286351870086653, 3.179926219882053]` (`:3500-3501`) | **exact to <1e-12** |
| `fused_conv_eager` geo ratio | `1.1692942313853658` (`:3491-3492`) | **1.1692942314** |
| fused_conv 95% CI | `[1.1045286878862575, 1.2385331909167674]` (`:3493-3494`) | **exact to <1e-12** |
| `fused_eager` geo ratio | `1.0704720901974527` (`:3484-3485`) | **1.0704720902** |
| fused 95% CI | `[1.0117420945307618, 1.1362253953386918]` (`:3486-3487`) | **exact to <1e-12** |
| `correctness_graph_vs_conv_all` | `true` (`:3506`) | 10/10 true |
| `n_seeds` | `10` (`:3507`) | exact |
| `peak_memory_mib` / `exit_code` | `1656` / `0` (`:3509-3510`) | exact |

The bootstrap is exactly reproducible with the producer’s method (`p8_gdn340m_four_arm.py:137-148`): 10,000 resamples of `log(ratio)`, `random.Random(20261205)`, percentile indices `int(0.025*10000)` and `int(0.975*10000)`. I recomputed all three CIs to <1e-12.

### 4.2 Correctness, randomization, and no gate claim

- **Graph vs fused-conv correctness**: all 10 seeds have identical generated tokens, identical state-digest chains, and identical first-logit SHA (`p8_gdn340m_four_arm.py:182-186`; per-seed `correctness_graph_vs_conv` objects, e.g. `:363-368`). No exceptions.
- **All four arms**: for every seed, all four arms generate the same 16 tokens and start from the same initial digest; every arm’s `pointer_stable` is true. I checked all 10 seeds independently.
- **Arm order**: `random.Random(seed).shuffle(order)` (`p8_gdn340m_four_arm.py:171-172`) is real and persisted. The 10 seeds use **8 distinct permutations** (e.g. seed 20265102 starts `baseline_two_pass, graph_fused_conv, …` at `:26-29`; seed 20265103 starts `graph_fused_conv, …` at `:371`). I reproduced every order exactly from the seed.
- **Ratios**: every stored per-seed ratio equals `baseline_median / arm_median` exactly; every `decode_wall_ms_per_token` equals the 9th sorted wall sample (upper median of 16), consistent with `p8_gdn340m_four_arm.py:122`.
- **No gate claim**: the JSON has no `gate`, `verdict`, `SYSTEM_GATE_SUPPORTED`, or `GATE_12X` key; the aggregate block (`:3475-3507`) is descriptive. The commit message and filename call it a pilot; the plan classifies X3 as “Variance/harness only” and says pilot seeds are “never pooled into confirmatory CI” (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:232,266`). This is correct: the pilot is **not confirmatory**.

### 4.3 Finding — the pilot does not self-label as exploratory

The artifact schema is `phase_iii_gdn340m_four_arm_v1` (`:2`), not a pilot-specific schema, and the metadata has no `confirmatory: false` / `study: pilot` field. Only the filename and the plan distinguish it from a confirmatory run. Given that its graph CI lower bound (`2.9286`) is well above the 1.2 gate, an out-of-context citation could be mistaken for gate evidence. Add an explicit `study: pilot_exploratory`, `confirmatory: false`, and `gate_eligible: false` field.

### 4.4 Finding — prefill commonality is a summary digest, not full S/conv hashes

The WP4 requirement is “Confirm per-arm common prefill hashes” (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:230`). The pilot’s `state_digest` (`p8_gdn340m_four_arm.py:54-62`) hashes only per-layer `[S.norm, S.mean, S.max, S.min, C.norm, C.mean, C.max, C.min]`. It does not record full per-layer S/conv SHA256, nor a prompt token SHA/ID. The initial digests are equal across the four arms for all 10 seeds (I verified), but this is a summary equality, not the full-state hash the protocol describes. The full-state artifact does record full hashes, but for different seeds and a different (128-prefill) protocol.

### 4.5 Finding — WP4 gate records missing

The WP4 exit gate requires “Record memory peak, **temperature**, **process RSS**, wall/event samples, OS exit code” and “RM has complete process/log/monitor records” (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:231,234`). The plan’s evidence rules also require wrapper/worker PID, logs, heartbeat, peak GPU memory, temperature, and process exit (`:299`). The pilot records peak memory (`1656`), wall/GPU samples, arm order, pointer stability, and `exit_code: 0`; it records **no temperature, no process RSS, no PID, no log path, no heartbeat/monitor record**. This is a WP4 gate shortfall even though the numeric result is valid.

### 4.6 Finding — non-graph arms have no explicit warmup

`capture()` warms the graph session three times before capture (`p8_gdn340m_four_arm.py:65-77`), while the eager arms enter the timing loop directly (`:96-118`). In seed 20265102 the baseline’s first wall sample is `253.73 ms` vs a median of `29.35 ms` (pilot `wall_ms_all`), i.e. a cold-start/autotune outlier. The 9th-of-16 median is robust to one outlier, and all arms’ medians are used, so the headline ratios are not driven by it; still, the graph arm gets a warmup that the eager arms do not. Warm all arms equally or document the asymmetry as part of the harness.

### 4.7 Finding — pilot timing precedes C2 at the audited snapshot

At `ebbd1af`, WP1 is not closed:

- The committed canonical-prefill artifact is the 3-arm version: `p8_gdn340m_canonical_prefill.py:32` has `ARMS = ("two_pass", "fused", "reference")` and `:158-159` creates `GDN340MSession`, not the four named arena arms.
- There is no oracle-parity artifact at `ebbd1af`.
- The RM report at `ebbd1af` says “Do not start WP4/WP5 timing before this [C2]” (`reviews/rm_phase_iii_wp01_20261209.md:177`) and “if WP4/WP5 timing starts before C2, the verdict is **WITHHOLD**” (`:183`).

The pilot artifact’s mtime is `01:41:48`; the oracle-parity artifact is `01:45:24` and was committed only in `972b811` (after `ebbd1af`). So at the audited snapshot, the pilot is exactly the timing-before-C2 case the RM report flags. The pilot is exploratory and makes no gate claim, so this is not a false claim; it is a **sequencing/status** defect. Do not use the pilot to advance WP4 status or to justify WP5 until WP1 C1/C2 are closed and recorded.

---

## 5. Manifest, provenance, and v1.9 immutability

### 5.1 8/8 at the audited snapshot (5/8 after post-snapshot sibling edits)

`triadic-gdn-inference/results/manifests/phase_iii_gdn340m_wp2_wp4_manifest.json` declares `n_entries: 8` (`:4`) and lists 3 artifacts, 4 scripts, and 1 provenance entry (`:5-61`). At the `ebbd1af` audit snapshot — before the post-snapshot script edits described in §0 — I recomputed SHA256 and byte counts for all 8 and all matched:

| Entry | Bytes | SHA256 (prefix) | Worktree at snapshot |
|---|---:|---|---|
| `gdn340m_arena_smoke_20261209_013617.json` | 1,359 | `40369c4719e5…` | PASS |
| `gdn340m_full_state_20261209_013804.json` | 262,342 | `fab65af64b16…` | PASS |
| `gdn340m_pilot_10seed_20261209_014028.json` | 130,436 | `2cd33e5621e8…` | PASS |
| `src/models/gdn340m_arena.py` | 6,485 | `1a4e644a6619…` | PASS |
| `scripts/p8_gdn340m_arena_smoke.py` | 6,559 | `e36c5005c676…` | PASS |
| `scripts/p8_gdn340m_full_state.py` | 9,225 | `8d8fd7c433f3…` | PASS |
| `scripts/p8_gdn340m_four_arm.py` | 8,365 | `58838a90066a…` | PASS |
| `results/manifests/phase_iii_gdn340m_wp2_wp4_provenance.json` | 1,889 | `4f34959e04f7…` | PASS |

**8/8 at the audited snapshot.** At the post-snapshot check, the worktree was **5/8**: the three modified scripts failed their manifest entries — `p8_gdn340m_arena_smoke.py` 6,554 B / `d062754f9efa…` (vs 6,559 / `e36c5005c676…`), `p8_gdn340m_full_state.py` 9,220 B / `c27f638e023a…` (vs 9,225 / `8d8fd7c433f3…`), and `p8_gdn340m_four_arm.py` 8,960 B / `9ff0a813fe8f…` (vs 8,365 / `58838a90066a…`); sibling work continued to change these files after that check. The three artifacts, `gdn340m_arena.py`, and the provenance still matched. The post-snapshot edits are outside the `ebbd1af` verdict, but they demonstrate why the manifest needs an explicit immutable run record and a refuse-overwrite builder (§5.5): the archive has already drifted from the code that produced it.

The provenance (`phase_iii_gdn340m_wp2_wp4_provenance.json:5-16`) records the checkpoint at `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` (1,598,174,184 B — independently recomputed and equal) and all four script hashes; all four matched the audited snapshot.

### 5.2 Finding — the manifest is not checkout-stable (7/8 fail against committed blobs)

The manifest hashes are **worktree CRLF bytes**, not the committed Git blobs. `git show ebbd1af:<path>` returns LF-normalized blobs for these files; the manifest’s `bytes` and `sha256` do not match them:

| Entry | Manifest bytes | HEAD blob bytes | Manifest SHA prefix | HEAD blob SHA prefix | HEAD result |
|---|---:|---:|---|---|---|
| arena smoke JSON | 1,359 | 1,319 | `40369c4719e5` | `7a354a1cffbe` | **MISMATCH** |
| full-state JSON | 262,342 | 252,741 | `fab65af64b16` | `dc7ec6f87fb4` | **MISMATCH** |
| pilot JSON | 130,436 | 126,926 | `2cd33e5621e8` | `b35582a80a5c` | **MISMATCH** |
| `gdn340m_arena.py` | 6,485 | 6,340 | `1a4e644a6619` | `fc488a96e9d4` | **MISMATCH** |
| `p8_gdn340m_arena_smoke.py` | 6,559 | 6,409 | `e36c5005c676` | `9c177546fedb` | **MISMATCH** |
| `p8_gdn340m_full_state.py` | 9,225 | 9,002 | `8d8fd7c433f3` | `06219a30cd7b` | **MISMATCH** |
| `p8_gdn340m_four_arm.py` | 8,365 | 8,365 | `58838a90066a` | `58838a90066a` | PASS |
| provenance JSON | 1,889 | 1,864 | `4f34959e04f7` | `4b77344af8da` | **MISMATCH** |

At the audited snapshot, only `p8_gdn340m_four_arm.py` is byte-identical between worktree and HEAD. The cause is line-ending conversion: `.gitattributes:3-4` pins `*.py` and `*.md` to `eol=lf`, but the JSON artifacts are unspecified and this Windows checkout has `core.autocrlf=true`; the worktree JSON is CRLF while the blob is LF. At the snapshot, the scripts are mixed: three worktree `.py` files are CRLF despite the attribute (not re-checked out), while `four_arm.py` is LF.

**Impact**: a reviewer who verifies the manifest against `git archive`, a fresh clone, or a Linux checkout will get 7/8 mismatches. The artifacts’ *content* is intact and the numeric claims are unaffected, but the integrity record is platform/checkout dependent. The project has a prior “canonical LF hash table and worktree byte labels” convention (commit `8aa78d0`); this manifest has neither a canonical LF table nor a `hash_mode`/`worktree_bytes` label. Add both, or normalize the artifacts.

### 5.3 Provenance records the parent commit, not `ebbd1af`

`phase_iii_gdn340m_wp2_wp4_provenance.json:4` records `git_head: cc309e7ee54e0af5fb1f3080b64958b6ac8e7faa` — the parent of `ebbd1af`. Timestamps confirm why: provenance `17:42:19Z`, manifest `17:42:22Z`, commit `17:42:23Z` (local `01:42:23 +0800`). The artifacts and scripts are identified by SHA, so the run is reproducible in principle, but the provenance does not bind to the commit that contains the artifacts. This is the same pattern the RM report flagged for WP0/WP1. Add a post-commit provenance or a `code_state: uncommitted + script SHAs` field.

### 5.4 Finding — incomplete dependency closure

The WP2–WP4 manifest hashes four scripts but omits the imported producer of the canonical prefill and the runtime stack:

- `p8_gdn340m_arena_smoke.py:28` imports `canonical_prefill`, `combined_state_sha`, `state_hashes` from `p8_gdn340m_canonical_prefill`.
- `p8_gdn340m_full_state.py:34` imports `canonical_prefill`, `combined_state_sha` from the same module.
- `p8_gdn340m_four_arm.py:39` imports `canonical_prefill` from the same module.
- The scripts also depend on `gdn340m_adapter.py`, `static_state_arena.py`, `fused_conv_update.py`, `triadic_decode_fused.py`/`triadic_decode_two_pass.py`, and the vendored FLA/third-party revision.

`p8_gdn340m_canonical_prefill.py` is hashed in the WP0/WP1 manifest (6-entry manifest), but **not** in the WP2–WP4 manifest. At `ebbd1af` it is the 3-arm version; the worktree later had a 4-arm version (committed in `972b811`). The imported `canonical_prefill()` function is unchanged between those versions, so the pilot/full-state numbers are not affected, but the provenance closure is incomplete. Add the full dependency closure or at least the canonical-prefill module and adapter/arena/kernel files.

### 5.5 Finding — the manifest builder can silently overwrite

`build_phase_iii_wp2_wp4_manifest.py`:

- hardcodes `ROOT = Path(r"D:\experiment-tzh")` (`:11`);
- selects artifacts by filename sort (`latest()`, `:20-24`), not an explicit run ID;
- unconditionally `write_text()`s the provenance (`:57`) and manifest (`:65`), with no `if exists: refuse` guard;
- is not itself hashed in the manifest/provenance.

This contradicts the project rule that new results get new run IDs and frozen artifacts are immutable. A later artifact with a lexicographically larger name would silently change the manifest. Fix: explicit artifact paths, a new output directory/run ID per build, refuse overwrite, and record the builder’s SHA.

### 5.6 No v1.9 modification

`git diff --name-status v1.9^{} ebbd1af` returns **21 paths, all `A` (additions), 0 modifications, 0 deletions**. There is no path under `paper/`, `submission/`, `triadic-gdn-inference/results/end_to_end/`, `results/microbench/`, `results/correctness/`, or `results/quality/`. The Phase III work is additive; the v1.9 tree is untouched. The prior RM report at `ebbd1af` independently verified 28/28 golden tensor hashes; this audit confirms there is no git-level change under `results/correctness`, so that check remains valid.

The dirty worktree files early in the audit were Phase III additions (`PHASE_III_GDN340M_PROTOCOL.md`, `p8_gdn340m_canonical_prefill.py`) and the RM report; none is a v1.9 file. They were committed as `972b811` after the snapshot.

---

## 6. Protocol/artifact/claim consistency

| Item | Protocol / plan | Artifact / code | Consistency |
|---|---|---|---|
| Full-state prompt semantics | `PHASE_III_GDN340M_PROTOCOL.md:48`: later WP4/WP5 use aligned 127+1; plan `:229` | `metadata.protocol` says aligned (`:22`), but code does 128 prefill + argmax (`p8_gdn340m_full_state.py:149-151`) | **INCONSISTENT** — label false; see F1 |
| Pilot prompt semantics | aligned 127+1 | Code correct (`p8_gdn340m_four_arm.py:168-170`); metadata correct (`:19`) | Consistent |
| WP2 pointer record | raw `data_ptr()` before and after 1/2/8/32/200 replays (`plan:216`) | Two booleans only; one replay (`smoke JSON:35-36`; script `:94-114`) | **INCOMPLETE** |
| WP2 one-step parity | one-step outputs/states match eager (`plan:216`) | Graph vs arena eager exact; dict vs arena exact but not in `pass` (`:135-136`) | Numeric pass; gate gap |
| WP3 200-step finite | 200 steps finite (`plan:225`) | 16-step full-state only (`full JSON:14-21`) | **MISSING** |
| WP3 C0–C5 isolation | run C0–C5 (`plan:222`) | No isolation artifact in WP2–WP4 | **MISSING** |
| WP4 common prefill hashes | per-arm hashes (`plan:230`) | Summary digest only (`four_arm:54-62`) | **PARTIAL** |
| WP4 memory/temperature/RSS | `plan:231,234` | Peak memory/wall/exit only (`pilot JSON:3509-3510`); no temperature/RSS/PID/log/monitor | **INCOMPLETE** |
| Pilot status | variance/harness only, never pooled (`plan:232,266`) | No gate claim; but no explicit `confirmatory:false` field | Correct in substance; label weak |
| WP1 C1/C2 before WP4 timing | RM `:177,:183` | Pilot `01:41:48` before oracle parity `01:45:24`; C2 not in `ebbd1af` | **SEQUENCING VIOLATION at snapshot** |
| v1.9 immutability | preserve all v1.9 artifacts (`plan:296`) | `git diff v1.9…ebbd1af` = 21 A, 0 M/D | Pass |

---

## 7. Findings by severity

### HIGH

**F1 — Full-state protocol label is false (128-token prefill, not 127+1).**  
Evidence: `gdn340m_full_state_20261209_013804.json:22`; `p8_gdn340m_full_state.py:149-151`; contrast `p8_gdn340m_four_arm.py:168-170`.  
Effect: the 5-seed full-state is valid graph-vs-eager evidence for 128-prefill + 16 decode, but it is not the aligned protocol named in the metadata and is one position ahead of the pilot. Fix: relabel or rerun; record prompt token SHA/IDs. Post-snapshot, the worktree script has been changed to the aligned form (`prompt[:, :-1]` / `prompt[0, -1]`), confirming the defect; the audited artifact `gdn340m_full_state_20261209_013804.json` is still the old 128-prefill artifact.

**F2 — Manifest/provenance hashes are worktree CRLF bytes; 7/8 fail against committed LF blobs.**  
Evidence: manifest entries §5.1; HEAD blob table §5.2; `.gitattributes:3-4`.  
Effect: the integrity record is not checkout-stable; a fresh clone/Linux verifier gets mismatches. Fix: record canonical LF SHA256 + bytes and a separate `worktree` hash/byte label; normalize JSON/scripts.

**F3 — Pilot timing precedes WP1 C2 at `ebbd1af`.**  
Evidence: pilot mtime `01:41:48`; oracle parity `01:45:24` (post-snapshot, committed `972b811`); RM `reviews/rm_phase_iii_wp01_20261209.md:177,183`; WP1 artifact still 3-arm (`p8_gdn340m_canonical_prefill.py:32,158-159`).  
Effect: the pilot is exactly the RM’s WITHHOLD trigger. It is exploratory and makes no gate claim, so no numeric claim is false; but it cannot advance WP4/WP5 status until C1/C2 are closed. Fix: record the sequencing; close C1/C2 first (done prospectively in `972b811`).

### MEDIUM

**F4 — Smoke’s `pass` excludes dict-vs-arena parity.**  
Evidence: `p8_gdn340m_arena_smoke.py:135-136`; `dict_cmp`/`dict_state_match` computed at `:82-83` but not gating.  
Effect: a dict/arena divergence would not fail the smoke. Include both in `pass`, or rename the flag to `graph_pass`.

**F5 — No “tiny difference” disclosure; dict-vs-arena is confounded with fused-vs-torch conv.**  
Evidence: `gdn340m_arena_smoke_20261209_013617.json:13-22` reports exact `0.0`; arena default `use_fused_conv=True` (`gdn340m_arena.py:22-23`); dict torch conv (`gdn340m_adapter.py:663-665`).  
Effect: wording/premise mismatch, not a data error. Relabel the comparison; if a nonzero fused-vs-torch delta is expected at another dtype, run an explicit A/B and disclose it.

**F6 — WP2 pointer/replay record incomplete.**  
Evidence: `smoke JSON:35-36`; `p8_gdn340m_arena_smoke.py:94-114`; plan `:216`.  
Effect: no raw `data_ptr()` values, no 1/2/8/32/200 replay schedule. Add them.

**F7 — WP3 200-step finite stress and C0–C5 isolation missing.**  
Evidence: `full JSON:14-21` (16 steps); `plan:222,225`; no isolation artifact.  
Effect: the artifact set does not establish the WP3 gate. Add a 200-step fresh-arena run and C0–C5 isolation, or stop calling the commit WP3 closure.

**F8 — WP4 temperature/RSS/PID/log/monitor records missing.**  
Evidence: `pilot JSON:3509-3510`; metadata `:19-21`; plan `:231,234,299`.  
Effect: WP4 exit gate not evidenced. Add the records or label the pilot “harness smoke only.”

**F9 — Pilot prefill commonality is a summary digest, not full S/conv hashes.**  
Evidence: `p8_gdn340m_four_arm.py:54-62`; plan `:230`.  
Effect: the 10/10 initial-digest equality is weaker than the protocol’s per-arm full-state hash requirement. Add full per-layer S/conv SHA256 and prompt token SHA for each pilot seed.

**F10 — Provenance binds to parent `cc309e7`, not `ebbd1af`.**  
Evidence: provenance `:4`; timestamps §5.3.  
Effect: no commit binding. Add post-commit provenance or `code_state`.

**F11 — Manifest omits imported `p8_gdn340m_canonical_prefill.py` and runtime dependencies.**  
Evidence: manifest `:28-54`; imports `p8_gdn340m_arena_smoke.py:28`, `p8_gdn340m_full_state.py:34`, `p8_gdn340m_four_arm.py:39`.  
Effect: incomplete provenance closure. Add the dependency closure.

**F12 — Manifest builder can overwrite and uses filename-sort selection.**  
Evidence: `build_phase_iii_wp2_wp4_manifest.py:11,20-24,57,65`.  
Effect: violates immutable-run-ID discipline; a later artifact silently changes the manifest. Fix as §5.5.

### LOW

**F13 — Pilot does not self-label as exploratory/non-confirmatory.**  
Evidence: `pilot JSON:2` schema, `:19-21` metadata; no `confirmatory`/`gate_eligible` key.  
Effect: out-of-context citation risk. Add explicit fields.

**F14 — Non-graph arms lack warmup; graph arm gets 3 warmups + capture.**  
Evidence: `p8_gdn340m_four_arm.py:65-77,96-118`; seed 20265102 first baseline wall `253.73 ms` vs median `29.35 ms`.  
Effect: median robust, but asymmetry should be documented or removed.

**F15 — Full-state/pilot JSONs lack `run_id` / `started_utc` fields.**  
Evidence: top-level keys; only smoke has `run_id` (`smoke JSON:3`). The results AGENTS requires unique run IDs.  
Effect: run ID is filename-only. Add `run_id`/`started_utc`.

### INFO

**F16 — Post-snapshot closure is real but excluded.**  
`972b811` adds the 4-arm canonical prefill (`gdn340m_canonical_prefill_20261209_014428.json`: all four arms `9e40d162…03ee`, `arm_initial_state_match: true`) and oracle parity (`gdn340m_oracle_parity_20261209_014502.json`: `max_positional_rel_l2 1.8317202830075985e-06`, `top1_agree true`, `pass true`). `ea0490d` freezes the WP5 confirmatory protocol. These prospectively close C1/C2, but they are not `ebbd1af` evidence and should not be used retroactively.

**F17 — WP5 full-state seeds are different.**  
The post-snapshot confirmatory protocol plans full-state seeds `20265302–20265306`; the audited full-state uses `20265002–20265006`. If WP5 reuses the audited 5-seed artifact, it violates the “separate 5-seed full-state check” requirement (`plan:240`). Run a new WP5 full-state on the planned seeds.

---

## 8. Conditions for an unqualified PASS

1. **Fix or rerun the full-state protocol.** Relabel `gdn340m_full_state_20261209_013804.json` to the actual 128-prefill + 16-decode protocol, or rerun with `prompt[:, :-1]`/`prompt[0,-1]`; record prompt token IDs and SHA256. Ensure step-1 semantics match the pilot.
2. **Make the manifest/provenance checkout-stable.** Add canonical LF SHA256/bytes plus a separate worktree-byte label; include `p8_gdn340m_canonical_prefill.py` and the adapter/arena/kernel dependency closure; hash the builder; refuse overwrite; record `argv`, `started_utc`, and `code_state` (or post-commit `git_head`).
3. **Complete the gate evidence.** WP2: raw `data_ptr()` values before capture and after 1/2/8/32/200 replays; WP3: 200-step finite-state stress on a fresh arena and C0–C5 isolation; WP4: temperature, process RSS, PID/log/heartbeat/monitor, full per-arm S/conv prefill hashes, and prompt SHA per pilot seed.
4. **Do not use the pilot as confirmatory.** Keep `20265102–20265111` out of WP5; run the 50 new seeds and a separate 5-seed full-state on the planned seed ranges. Add `confirmatory: false`/`gate_eligible: false` to the pilot JSON.
5. **Fix the dict-vs-arena wording and gate.** Label the smoke comparison `dict + torch conv` vs `arena + fused conv` at FP32; include `dict_cmp`/`dict_state_match` in `pass`; disclose any nonzero delta if the dtype/path changes.
6. **Record WP1 C1/C2 closure before WP4 status.** At `ebbd1af` the pilot predates C2; the post-snapshot `972b811` closes it prospectively. Do not retroactively treat the pilot as pre-C2 evidence; state the order in the status record.

---

## 9. Overall

The requested **numeric core is exact**:

- Arena graph vs arena eager: logits/state SHA equal, `rel_l2 = 0.0`, `max_abs = 0.0`, pointers stable, peak **1681 MiB**, `pass: true`.
- Full-state: **5/5** seeds, steps **1/2/4/8/16**, **24** layers, **25** logits + **600** S + **600** C comparisons, all SHA equal, all max rel-L2 **0.0**, tokens match **5/5**.
- Pilot: **10** seeds `20265102–20265111`; graph **3.0437309902** `[2.9286351870, 3.1799262199]`; fused_conv **1.1692942314** `[1.1045286879, 1.2385331909]`; fused **1.0704720902**; correctness **10/10**; **8** distinct arm orders; no gate claim. Recomputed CIs exact to <1e-12.
- Manifest: **8/8 at the audited snapshot** (5/8 at the post-snapshot check, after sibling script edits); checkpoint **1,598,174,184 B** / `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551`; 4/4 script hashes at the snapshot; no v1.9 modification (**21 A, 0 M/D**).

The **artifact/protocol layer is not clean enough for an unqualified PASS**:

- the full-state protocol label is false (128-prefill vs claimed 127+1);
- the manifest hashes are worktree CRLF bytes and fail **7/8** against committed blobs;
- the WP2/WP3/WP4 gates lack raw pointer/replay, 200-step/C0–C5, and temperature/RSS/PID/log/monitor records;
- the pilot ran before C2 at `ebbd1af`, which is the RM’s WITHHOLD trigger (pilot is exploratory, so no false gate claim).

**DA sign-off: Phase III WP2–WP4 — CONDITIONAL.** The numbers reproduce; the conditions above close the protocol/provenance/coverage gaps. Do not cite this artifact set as a WP4/WP5 gate result.
