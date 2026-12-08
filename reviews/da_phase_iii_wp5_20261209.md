# DA Audit - Phase III GDN-340M WP5 Final (v2 Confirmatory, Full-State, Gate, Manifest)

**Role**: Data Analyst (DA)  
**Date**: 2026-12-09 (local, UTC+08:00)  
**Snapshot**: HEAD `0ef0d6e46047f54b8cc71d5530772c702a599cbd` - *EXPERIMENT_LOG: Phase III GDN-340M runtime results*  
**Branch**: `phase-iii-gdn340m`  
**Scope**: `gdn340m_confirmatory_v2_50seed_20261209_020250.json` (+ log), `gdn340m_full_state_v2_20261209_020847.json`, `gdn340m_gate_v2_20261209_020847.json`, `phase_iii_gdn340m_manifest_v2.json` + provenance, `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md` (+ freeze sidecar), and the producer scripts `p8_gdn340m_four_arm.py`, `p8_gdn340m_full_state.py`, `p8_gdn340m_gate.py`, `build_phase_iii_gdn340m_manifest_v2.py`.  
**Read-only**: this DA modified no source, artifact, manifest, manifest entry, or signed report; only this report was written. No GPU rerun. All checks are JSON/log/statistical/hash/code recomputation. The audited artifacts were clean at the final check.

**Verdict**: **CONDITIONAL PASS** - every requested numeric claim reproduces exactly (50/50 correctness, 5/5 full-state, 25/25 canonical-LF hashes, checkpoint, gate AND), and the data sign is **PASS**. Two non-numeric integrity defects block an unconditional final sign: the manifest's provenance entry omits its required CRLF `worktree_sha256`, and the gate's encoded AND omits protocol condition 4 (pointer/finite/OOM) and protocol-field checks. No number is changed, weakened, or withdrawn.

---

## 0. Snapshot and method

HEAD advanced during the audit: `e1a00eb` -> `ef27d7e` (E32 doc) -> `45f4f4c` (WP6 amortization) -> `0ef0d6e` (E33 log). `git diff --name-status e1a00eb 0ef0d6e` contains only `M EXPERIMENT_LOG.md`, `A submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`, `A triadic-gdn-inference/results/phase_iii/gdn340m_amortization_20261209_021844.json`, and `A triadic-gdn-inference/scripts/p8_gdn340m_amortization.py`. The five audited artifacts, the manifest, and the protocol are byte-unchanged between `e1a00eb` and `0ef0d6e`; all numeric checks below therefore hold at both commits.

**Post-snapshot note:** after this audit and before the report was finalized, HEAD advanced to `d3b3945` (*Phase III manifest: include WP6 amortization*). That commit adds the WP6 amortization entry (manifest `n_entries` 25 -> 26) and regenerates the provenance (canonical `13e78383...`, raw `3d284f72...`). The WP5 numeric artifacts and their hashes are unchanged. The 25/25 check below is deliberately against the requested `0ef0d6e` snapshot; the `d3b3945` rebuild still omits the provenance `worktree_sha256` (M1 persists), and a `d3b3945`-specific sign would need a new addendum.

**Live worktree note:** after the snapshot, the worktree also contains uncommitted sibling edits to `phase_iii_gdn340m_manifest_v2.json`, its provenance, `build_phase_iii_gdn340m_manifest_v2.py`, and `p8_gdn340m_gate.py`. Those edits provisionally add canonical `bytes` + `worktree_bytes` (L1) and a `health_gate`/protocol-field check (M2), but the provenance entry still lacks `worktree_sha256` (M1; current raw `a870c316...` vs canonical `fc5301f6...`), and no new gate artifact has been produced. They are **not audited or signed here**; the verdict below remains against `0ef0d6e`. A 0-byte `gdn340m_confirmatory_v3_50seed_20261209_023057.log` also appeared at 02:30:57, indicating a v3 confirmatory run is starting outside this v2 sign.

Hash convention used by the v2 manifest: `sha256` = SHA256 of canonical LF-normalized text bytes (CRLF -> LF), `worktree_sha256` = SHA256 of raw worktree bytes (`phase_iii_gdn340m_manifest_v2.json:3`). I checked both modes, plus the committed Git blobs at `0ef0d6e`.

Bootstrap replication: 10,000 resamples of `log(ratio)`, `random.Random(20261205)`, percentile indices `int(0.025*10000)=250` and `int(0.975*10000)=9750`, exactly as `p8_gdn340m_four_arm.py:145-156`.

---

## 1. Verdict summary

| # | Requested check | Result |
|---|---|---|
| 1 | Confirmatory v2: per-arm geomeans/CIs; graph `2.928990 [2.875078, 2.989087]`; fused_conv `1.137`; fused `1.063`; 50 seeds `20265402-20265451`; correctness 50/50 | **PASS** - all values reproduce exactly to the last recorded digit; 50/50 tokens, state-chain, and first-logit SHA; 200/200 pointer/finite. |
| 2 | Full-state v2: 5/5, 25 step records, 24 layers, full logits/S/conv, max rel-L2 0 | **PASS** - 5/5 seeds, 25/25 logits comparisons, 600/600 S + 600/600 C comparisons, all `sha_equal: true`, all rel-L2/max-abs `0.0`; tokens 5/5. |
| 3 | Gate v2: expected seeds and AND | **PASS on data / CONDITIONAL on rule coverage** - expected seed sets match the protocol and are code-enforced; CI lower `2.875078 > 1.2`, correctness true, full-state 5/5 true, verdict `SYSTEM_GATE_SUPPORTED` is correct. But the encoded AND omits protocol condition 4 and protocol-field checks (M2). |
| 4 | Manifest v2: 25/25 canonical LF, quarantine 5, checkpoint `57845cde` | **PASS on hashes/counts / CONDITIONAL on metadata** - 25/25 canonical hashes match the committed blobs; 5 quarantine entries exist and are disjoint; checkpoint hash exact. The provenance entry omits its raw-worktree hash (M1), and `bytes` is worktree size rather than canonical size (L1). |
| 5 | Any inconsistency | **CONDITIONAL** - no numeric inconsistency; M1/M2 plus LOW items in §5. |

---

## 2. Confirmatory v2 - exact reproduction

Artifact: `triadic-gdn-inference/results/phase_iii/gdn340m_confirmatory_v2_50seed_20261209_020250.json` (653,172 worktree bytes; canonical SHA256 `916d28de2f6ef28e0e7b749cfb42c3617db2230c0aa7af2f46e517c715a7f8bf`; worktree SHA256 `1130928ca04f76186fad7ffc71d5c862b834c644d7240c0cd62087cc204b0a00`). Seeds `20265402-20265451` (`:6-57`), 16 decode tokens (`:58`), aligned 127+1 protocol (`:59`), 3 warmup steps (`:61`), checkpoint SHA `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` (`:5`).

### 2.1 Aggregate table

| Arm | Geomean | 95% CI | n |
|---|---:|---:|---:|
| `baseline_two_pass` | 1.000000 | [1.000000, 1.000000] | 50 |
| `fused_eager` | 1.062911 | [1.038034, 1.087432] | 50 |
| `fused_conv_eager` | 1.137047 | [1.106525, 1.168200] | 50 |
| `graph_fused_conv` | **2.928990** | **[2.875078, 2.989087]** | 50 |

Exact JSON values (`:17516-17545`):

- `graph_fused_conv`: `2.9289904980461086` [`2.8750780371453946`, `2.9890871127088467`]
- `fused_conv_eager`: `1.1370468476016766` [`1.1065250734239709`, `1.1682004252308353`]
- `fused_eager`: `1.0629111610457114` [`1.0380340345428627`, `1.0874324963081703`]
- `baseline_two_pass`: `1.0` [`1.0`, `1.0`]

My independent recomputation from the 50 stored per-seed ratios reproduces all four geomeans and all six non-degenerate CI bounds **exactly** (`(g, lo, hi)` equality, not rounded). Every stored per-seed ratio equals `baseline_median / arm_median` with max absolute error `0.0`; every `decode_wall_ms_per_token` equals the 9th sorted wall sample (upper median of 16), with 0 sort/median defects (`p8_gdn340m_four_arm.py:122,188-189`).

### 2.2 Correctness, randomization, and stability

- `correctness_graph_vs_conv_all: true` (`:17547`); per-seed `correctness_graph_vs_conv` has `tokens`, `state_chain`, `first_logit_sha` all true for 50/50 seeds (e.g. first seed `:408-412`).
- Tokens equal across **all four** arms for 50/50 seeds; graph-vs-conv state-digest chains equal 50/50; graph-vs-conv first-logit SHA equal 50/50; chain length 17 (initial + 16 steps) for all 200 arm rows.
- `pointer_stable: true` and `logits_finite: true` on 200/200 arm rows; `graph_capture: true` only on `graph_fused_conv`, false on the other three arms; `pass: true`, `exit_code: 0`, `peak_memory_mib: 1656` (`:17550-17552`).
- All 50 seeds use a random permutation of the four arms (20 distinct permutations observed); every seed has each arm exactly once. No duplicate seeds.
- The 200 log lines match the JSON medians to 2 decimals and `ptr=True` on all rows; the log's aggregate block matches the JSON.

### 2.3 Robustness checks

- GPU-event ratios (not the gate metric) give `graph_fused_conv` `2.9493286403989747` [`2.894682871867389`, `3.0098012269993952`], consistent with the wall-time result.
- Per-seed graph ratios: median `2.870515803710461`, min `2.6764364971026375`, max `3.488373707566137`; all 50 are >2. The gate conclusion does not depend on a single seed or on the upper tail.
- Arm-order/thermal check: baseline median by order position is 28.24/29.20/28.57/29.07 ms; graph ratio median by position is 2.877/2.858/2.936/2.863. The baseline-time correlation with run index is `-0.061`; graph time is essentially flat (9.95-10.13 ms across all 50 seeds). No material order bias.

**Confirmatory conclusion: PASS.** `2.9289904980461086 [2.8750780371453946, 2.9890871127088467]`, 50/50 correctness, 50/50 seeds.

---

## 3. Full-state v2 - exact 5/5

Artifact: `triadic-gdn-inference/results/phase_iii/gdn340m_full_state_v2_20261209_020847.json` (262,344 worktree bytes; canonical SHA256 `9dc5823d83a1d2bfe829dabab5deeabdbcf72641665b6779305d1ae55604c1fa`; worktree SHA256 `6ec09bba2bf154e6c05a76f692df9ef44b7ee364f7b98c48caddadfed03285a6`).

- Seeds `20265502-20265506` (5 unique, `:7-13`); 16 decode tokens (`:14`); capture steps `[1, 2, 4, 8, 16]` (`:15-21`); aligned 127+1 protocol (`:22`); comparison `graph_fused_conv vs fused_conv_eager, full logits + full 24-layer S/conv_hist` (`:23`).
- Per seed: 5 step records -> 25 step records total. Each step has 24 layer entries -> 600 layer records; each layer compares S and C -> 600 S + 600 C = 1,200 tensor comparisons, plus 25 full-logits comparisons.
- All 25 `logits.sha_equal`, `top1_agree` are true and all `rel_l2`/`max_abs` are `0.0`; all 600 S and 600 C comparisons have `sha_equal: true`, `top1_agree: true`, `rel_l2: 0.0`, `max_abs: 0.0`. No bad record found.
- `tokens_match: true` 5/5; per-seed `pass: true` 5/5; `pointer_stable: true` 5/5; final `summary` is `n_seeds: 5`, `n_pass: 5`, `all_pass: true`, `max_logits_rel_l2: 0.0`, `max_S_rel_l2: 0.0`, `max_C_rel_l2: 0.0` (`:9593-9600`); `exit_code: 0` (`:9601`).
- Code path is the claimed one: `prompt[:, :-1]` (127-token prefill) + `prompt[0,-1]` (128th prompt token as first decode) at `p8_gdn340m_full_state.py:150-151`; both sessions use `decode_mode="fused"` with the constructor default `use_fused_conv=True` (`gdn340m_arena.py:22-23`; `p8_gdn340m_full_state.py:154-155`), so the label `graph_fused_conv vs fused_conv_eager` is accurate; full tensors are cloned to CPU and compared at `p8_gdn340m_full_state.py:55-81`; the strict pass condition includes tokens, all SHA equality, all three rel-L2 zeros, and pointer stability (`:180-183`).

**Full-state conclusion: PASS.** 5/5 seeds, 25 step records, 24 layers, 1,200 state-tensor comparisons, all exact zeros.

---

## 4. Gate v2 - expected seeds and AND

Artifact: `triadic-gdn-inference/results/phase_iii/gdn340m_gate_v2_20261209_020847.json` (2,144 worktree bytes; canonical SHA256 `e8aaf57576f06493ba2baa4d0992dfc7e97e50a74e5877767318741a25401731`; worktree SHA256 `7798b6ce58b174c37a8a351a27ff793e8f31b34cdbba155e20d16a08bbcfabe0`).

### 4.1 Hashes and seeds

- Protocol: `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md`, recorded SHA256 `a1ea362f50c6b18068c694356fe1051e1198f06efbf09118147dba4e10891693` (`:4-5`); actual raw/canonical hash matches (the protocol is LF, so both modes are equal).
- Confirmatory: recorded SHA256 `1130928ca04f76186fad7ffc71d5c862b834c644d7240c0cd62087cc204b0a00` (`:8-9`); actual worktree raw hash matches. This is the **worktree CRLF** hash; the canonical LF hash is `916d28de...` (manifest `:72`).
- Full-state: recorded SHA256 `6ec09bba2bf154e6c05a76f692df9ef44b7ee364f7b98c48caddadfed03285a6` (`:64-65`); actual worktree raw hash matches; canonical LF is `9dc5823d...` (manifest `:64`).
- Expected seeds: confirmatory `20265402-20265451` (50), full-state `20265502-20265506` (5). The gate's `confirmatory.run_id` is exactly the 50-seed list (`:10-61`); the full-state artifact's `metadata.seeds` is exactly the 5-seed list. The gate script checks both against the `--expected-*` arguments and requires lengths 50/5 (`p8_gdn340m_gate.py:19-35`); the protocol and its freeze sidecar record the same ranges (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md` §2; `.sha256:5-6`). No seed mismatch.

### 4.2 AND terms

| Term | Value | Pass? |
|---|---|---|
| `decode_tpot.ci_lower > 1.2` | `2.8750780371453946` | Yes |
| `correctness_gate` | `true` (`aggregate.correctness_graph_vs_conv_all`) | Yes |
| `full_state_gate` | `true` (`summary.all_pass`, 5/5) | Yes |
| Verdict | `SYSTEM_GATE_SUPPORTED` (`:87`) | Correct for these three terms |

The gate's `decode_tpot` block (`:77-83`) is byte-for-byte the confirmatory aggregate's `graph_fused_conv` block (`confirmatory:17539-17545`); `full_state.summary` (`:66-73`) is exactly the full-state summary (`full_state:9593-9600`).

### 4.3 Finding M2 - the encoded AND omits protocol condition 4 and protocol-field checks

The pre-registered gate has **four** conditions (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md:24-29`):

1. CI lower > 1.2 (`:26`);
2. 50/50 graph-vs-fused-conv correctness (`:27`);
3. full-state 5/5 exact (`:28`);
4. no OOM/non-finite/pointer instability (`:29`).

The gate script encodes only three terms: `numeric` from CI lower, `correctness` from `aggregate.correctness_graph_vs_conv_all`, and `full` from `summary.all_pass` (`p8_gdn340m_gate.py:37-39`); its rule string and verdict (`:52-53`) and the gate JSON (`:84-87`) likewise omit condition 4. The confirmatory artifact does record the missing evidence - `pass: true` (`:17552`), 200/200 `pointer_stable`, 200/200 `logits_finite` - so the **current verdict is factually supported**. But the gate would not fail a future run with pointer instability or non-finite values if the three encoded terms stayed true. It is fail-open on the fourth pre-registered condition.

The gate also does not validate protocol fields: it checks the seed lists and lengths (`p8_gdn340m_gate.py:30-35`), but not `n_tokens=16`, `warmup_steps_per_arm=3`, the aligned 127+1 protocol string, or full-state `capture_steps=[1,2,4,8,16]`. A wrong-protocol artifact carrying the right seeds would pass. This is the same class of issue the CA raised for the earlier gate (`reviews/ca_phase_iii_wp2_wp4_20261209.md:47-52,71-75`); the v2 script fixed the seed-set part but not condition 4 or the protocol fields.

**Gate conclusion: PASS on data; CONDITIONAL on fail-closed rule coverage.** The exact gap is `p8_gdn340m_gate.py:37-39,52-53` vs `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md:29`.

---

## 5. Manifest v2 - 25/25 canonical LF, 5 quarantine, checkpoint

Artifact: `triadic-gdn-inference/results/manifests/phase_iii_gdn340m_manifest_v2.json` (9,872 worktree bytes; `schema: phase_iii_gdn340m_manifest_v2`; `hash_mode` at `:3`; `n_entries: 25` at `:5`).

### 5.1 Hashes and counts

- `len(entries)=25` equals `n_entries=25`; all 25 paths are unique and exist.
- **25/25** `sha256` values match the canonical LF bytes of the worktree files **and** the committed Git blobs at `0ef0d6e` (`git cat-file blob 0ef0d6e:<path>`). No canonical mismatch. (At `d3b3945` the manifest is 26/26 after adding WP6 amortization; all WP5 entries and hashes are unchanged, and M1 persists with provenance canonical `13e78383...` / raw `3d284f72...`.)
- 21/25 entries carry `worktree_sha256`; 4 do not (`gdn340m_wp0_pytest.log`, `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md`, `p8_gdn340m_graph_stress.py`, `phase_iii_gdn340m_manifest_v2_provenance.json`). For the first three, raw == canonical (LF), so no worktree field is needed. The fourth is CRLF and is M1 below.
- 5 quarantine entries (`:204-230`), all exist, all status `quarantined`, no overlap with the 25 current entries. Reasons identify the pre-fix smoke/full-state, v1 confirmatory, v1 full-state, and v1 gate.
- Checkpoint: `triadic-gdn-inference/checkpoints/gdn340m/model.safetensors`, 1,598,174,184 bytes, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551`. The same hash appears at `phase_iii_gdn340m_manifest_v2_provenance.json:6-7`, `gdn340m_confirmatory_v2...json:5`, and `gdn340m_full_state_v2...json:5`.

Key hashes:

| Artifact | Manifest canonical `sha256` | Manifest `worktree_sha256` |
|---|---|---|
| `gdn340m_full_state_v2...json` | `9dc5823d...604c1fa` (`:64`) | `6ec09bba...3285a6` (`:68`) |
| `gdn340m_confirmatory_v2...json` | `916d28de...a7f8bf` (`:72`) | `1130928c...b0a00` (`:76`) |
| `gdn340m_gate_v2...json` | `e8aaf575...401731` (`:80`) | `7798b6ce...cfabe0` (`:84`) |
| `phase_iii_gdn340m_manifest_v2_provenance.json` | `33ad19315462973bec739178fa26f3575159963822ae0a7d3c71dd56b598f7a8` (`:198`) | **absent** (M1) |

### 5.2 Finding M1 - provenance entry omits its required `worktree_sha256`

The manifest's own `hash_mode` says `worktree_sha256` records CRLF where different (`:3`). In the audited `0ef0d6e` version, the provenance file is CRLF in the worktree: raw SHA256 `d001991ac7b7d1365addc201e1e80fc43bca6bcc6bfe125b31ac22bc2ddbe8c5`, raw size 5,281 B, 49 CRLF pairs; canonical LF SHA256 `33ad19315462973bec739178fa26f3575159963822ae0a7d3c71dd56b598f7a8`, canonical size 5,232 B. The entry at `:196-202` records only the canonical hash and `bytes: 5281`; it has no `worktree_sha256`. This is a direct violation of the manifest's stated convention.

Cause: `build_phase_iii_gdn340m_manifest_v2.py:60-68` adds `worktree_sha256` in the main loop, but the provenance entry is appended separately at `:84-86` without calling `wt()`. The v2 refresh (`e1a00eb`) changed the provenance's canonical hash but did not add the worktree field.

Impact: canonical verification still works (the canonical hash matches the committed blob), but a reviewer verifying the raw worktree bytes - the usual Windows check - gets `d001991a...` vs the recorded `33ad1931...` and has no worktree hash to reconcile it. The provenance file is the hash anchor for the other artifacts, so this is a provenance-chain blemish, not a data error.

### 5.3 Finding L1 - `bytes` is worktree size, while `sha256` is canonical

The manifest's `bytes` is `p.stat().st_size` of the worktree (`build_phase_iii_gdn340m_manifest_v2.py:63`), but `sha256` hashes the LF-normalized bytes. For 22/25 entries the two sizes differ. Examples:

- Confirmatory: `bytes: 653172` (`:73`) but canonical blob is 635,620 B (the hash at `:72` covers 635,620 bytes).
- Full-state: `bytes: 262344` (`:65`) but canonical blob is 252,743 B.
- Gate: `bytes: 2144` (`:81`) but canonical blob is 2,057 B.

Impact: a verifier who hashes the canonical bytes and then checks `bytes` sees a mismatch for 22/25 entries. The entry is internally consistent if `bytes` is read as worktree size, but that is not labeled. This is a documentation ambiguity, not a hash error. Fix: rename to `worktree_bytes` or add `canonical_bytes`.

### 5.4 Other LOW/INFO items

- **L2 - provenance `git_head` is the parent commit.** `phase_iii_gdn340m_manifest_v2_provenance.json:5` records `96d6981...`; the manifest is committed at `e1a00eb`, whose parent is `96d6981`. Checking out `96d6981` gives the pre-amendment manifest, not this one. The artifact hashes still bind the content, but the commit pointer is not the containing commit. Same pattern as the prior WP2-WP4 DA finding (`reviews/da_phase_iii_wp2_wp4_20261209.md:239-241`). Fix: post-commit provenance or a `manifest_commit: e1a00eb` field.
- **L3 - cross-file hash-mode ambiguity.** `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md.sha256:2-4` lists `four_arm_sha256=315e872b...`, `full_state_sha256=c27f638e...`, `arena_sha256=1a4e644a...`; these are worktree CRLF hashes, while the manifest/provenance canonical hashes for the same files are `1fa9b1dc...`, `68b2337b...`, `fc488a96...` (manifest full_state `:149-156`, four_arm `:157-164`, arena `:189-195`; provenance `:17-22`). The manifest's `worktree_sha256` bridges them, but the freeze sidecar itself does not state the mode. E32 `:72` similarly cites confirmatory `1130928C...` (worktree) while the canonical blob is `916d28de...`. Fix: label sidecar/E32 hashes as worktree or use canonical values.
- **L4 - graph arm receives 6 warmup steps, not 3.** The protocol says each arm receives 3 warmup steps (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md:5`); `p8_gdn340m_four_arm.py:86-89` gives 3 to all arms, then `capture()` adds 3 more for `graph_fused_conv` (`:67-69`) before the timed sequence starts from a reloaded cache (`:96`). The timed state is fair, and the graph arm is 9.95-10.13 ms vs baseline 26.67-34.89 ms, so this cannot explain the 2.9x. But the protocol text should say "at least 3; graph capture adds 3 before the timed reload." LOW.
- **L5 - schema/coverage nits.** The gate stores a 50-element seed list under `confirmatory.run_id` (`gdn340m_gate_v2...json:10-61`), not a scalar run ID. The gate's fallback (`p8_gdn340m_gate.py:55-60`) can label a correctness/full-state failure with CI lower >1.2 as `INCONCLUSIVE` rather than not supported; not triggered here. The confirmatory log is UTF-16 with a BOM, so plain `tail`/`file` on Linux sees binary. The manifest/quarantine cover the five pre-fix artifacts but not the v1 confirmatory protocol/log or older intermediates (`gdn340m_canonical_prefill_20261209_012830.json`, `gdn340m_oracle_parity_20261209_014502.json`, `gdn340m_pilot_10seed_20261209_014028.json`); this is a scope choice, not a gate-bearing omission.

**Manifest conclusion: PASS on 25/25 canonical LF + 5 quarantine + checkpoint; CONDITIONAL on M1 and L1 metadata.**

---

## 6. Cross-document consistency (post-snapshot E32/E33)

E32 (`submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`, added at `ef27d7e`) was checked against the frozen artifacts:

- `:47-49` 1.063/1.137/2.929 and CIs match the confirmatory aggregate exactly.
- `:55-57` cross-arm contrasts recompute exactly from the stored per-seed medians: graph vs fused_conv `2.5759629026931474` [`2.5264547068442678`, `2.632430926571389`]; graph vs fused `2.755630578913589` [`2.7057793507196255`, `2.8114227738912945`]; fused_conv vs fused `1.0697477731657548` [`1.042059051200864`, `1.0967798410256748`]. The product `1.137047 * 2.575963 = 2.928990` and `1.062911 * 1.069748 = 1.137047`, so the decomposition is coherent.
- `:59` 50/50 correctness and peak 1,656 MiB match.
- `:63-68` gate numbers and verdict match.
- `:72` cites `1130928C...` (worktree hash); canonical is `916d28de...` (L3).

E33 (`EXPERIMENT_LOG.md:495-511`, added at `0ef0d6e`) repeats the same 2.929/1.137/1.063 numbers, 50/50, 5/5, manifest 25 entries, and boundary. It is consistent with the artifacts. These two docs are post-snapshot additions; they are not evidence for the `e1a00eb` manifest, but they introduce no numeric conflict.

---

## 7. Conditions for unconditional sign

All conditions are metadata/gate-hardening; none requires a new GPU run or new seeds.

1. **C1 (M1) - close the manifest provenance hash gap.** Do not edit the frozen v2 manifest. Issue a new `phase_iii_gdn340m_manifest_v3.json` (or a signed addendum) whose provenance entry includes `worktree_sha256: d001991ac7b7d1365addc201e1e80fc43bca6bcc6bfe125b31ac22bc2ddbe8c5` for the `0ef0d6e` version (canonical `33ad1931...`), and `3d284f7279efc5412bb9d8aa8d686cdcf738d0d6adbd5ce4e7d412f5a25ddf71` for the `d3b3945` version (canonical `13e78383...`); fix `build_phase_iii_gdn340m_manifest_v2.py:84-86` to call `wt()` for the appended provenance entry.
2. **C2 (M2) - make the gate fail closed on protocol condition 4 and protocol fields.** In a new `gdn340m_gate_v3` (same frozen inputs, no new seeds), AND `c["pass"]` (or explicit `pointer_stable` and `logits_finite` over all 200 arm rows) into the verdict; check `n_tokens=16`, `warmup_steps_per_arm=3`, the aligned 127+1 protocol string, and full-state `capture_steps=[1,2,4,8,16]`; persist the expected seed lists in the gate JSON. The current data already satisfies these checks, so the verdict should remain `SYSTEM_GATE_SUPPORTED`.
3. **C3 (L1/L3) - label byte/hash modes.** Rename `bytes` to `worktree_bytes` or add `canonical_bytes`; state "worktree CRLF" in the protocol freeze sidecar and E32, or use canonical values there.
4. **C4 (L2/L4/L5) - optional provenance/process polish.** Add `manifest_commit: e1a00eb` or a post-commit provenance; clarify the graph-capture warmup in the protocol text; rename the gate's `run_id` to `seeds` and make the fallback verdict a hard failure when correctness/full-state is false.

If C1 and C2 are closed in new artifacts, the DA sign can be upgraded to **PASS** without re-running the 50 seeds or the full-state check.

---

## 8. Overall

- **Numeric/data sign: PASS.** The confirmatory geomeans/CIs, 50/50 correctness, 5/5 full-state with 1,200 exact state-tensor comparisons, gate AND values, 25/25 canonical-LF hashes, 5 quarantine entries, and checkpoint `57845cde...e41551` all reproduce exactly. There is no evidence of a fabricated or inconsistent number, and no numeric condition is attached.
- **Artifact/provenance sign: CONDITIONAL.** C1 (manifest provenance worktree hash) and C2 (gate condition-4/protocol-field AND) are real integrity gaps, not cosmetic. The current gate verdict is factually supported by the data, but the recorded gate does not enforce the full pre-registered rule.
- **Final DA verdict: CONDITIONAL PASS.** Sign the numeric evidence as `PASS`; withhold the unconditional final DA sign until C1 and C2 are recorded in new artifacts. If the five-role chain treats C1/C2 as documentation-only and records them as such, the numeric evidence is sufficient for the Phase III GDN-340M claim at the stated boundary (GDN-340M only; no composition with E4 4.774x or Phase I 1.809x; no cross-model claim).

*No source, artifact, manifest, or existing signed report was modified by this DA. Only this report was written.*
