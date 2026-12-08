# RM Red-Line / Topic-Drift Audit — Phase III GDN-340M WP5 Final (v2)

**Role**: RM (red-line / topic-drift monitor)
**Date**: 2026-12-09
**Requested HEAD**: `0ef0d6e46047f54b8cc71d5530772c702a599cbd` ("EXPERIMENT_LOG: Phase III GDN-340M runtime results")
**Prior pins in this branch**: `e1a00eb` (evidence commit), `ef27d7e` (E32), `96d6981` (v2 evidence), `cad1710` (v2 protocol freeze)
**Baseline**: `v1.9` = `ba7ef977240872fb49882d55ab48106b2dae6850`
**Read-only**: I did not modify any source, artifact, manifest, or signed report. Only this report was written. `git status` was clean at audit start; no GPU process was touched.

**Verdict**: **WITHHOLD — no RM sign for `SYSTEM_GATE_SUPPORTED` at `0ef0d6e`.** The 2.929x [2.875, 2.989] GDN-340M measurement is admissible only as a **scoped, post-hoc confirmatory-style result**; it is not a valid pre-registered system-gate confirmation. The four narrow scope checks (GDN-340M-specific, v1 quarantine, no paper change, no cross-model/composition) pass at this HEAD, but there are three exact claim-integrity problems:

1. the v2 50-seed run and the v2 gate were issued **before WP1 C2a (24-state/conv oracle parity) and before the WP3 full-state/isolation evidence**, violating the signed stop rule and the prior RM's C2b/WITHHOLD trigger;
2. the gate script checks only protocol conditions 1-3 and **omits condition 4** ("no OOM/non-finite/pointer instability"), so it can emit `SYSTEM_GATE_SUPPORTED` from a `pass=false` artifact;
3. the new `EXPERIMENT_LOG.md` E33 entry and `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md` present the gate as supported while the five-role WP5 review is still in progress, and E33 says "WP0-WP6 evidence complete" although WP3 C0-C5 is only partial.

The substance is not rejected: the checkpoint is real, the aligned 127+1 protocol is correctly implemented for v2, the four arms start from the same canonical state, the v2 numbers reproduce exactly, and the v1 artifacts are quarantined. The withhold is about whether the **gate claim** is validly ordered and derivable, not about whether 2.929x is the measured ratio.

---

## 1. Snapshot and diff

| Item | Value |
|---|---|
| HEAD | `0ef0d6e` (2026-12-09 02:21:48 +0800) |
| Live branch | `phase-iii-gdn340m`; no uncommitted tracked changes |
| Diff `v1.9..0ef0d6e` (paper/submission/status) | `M EXPERIMENT_LOG.md`; `A submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`; **no `paper/`, `submission/paper/`, `PAPER_DRAFT.md`, `RESEARCH_STATUS.md`, or `FINAL_STATUS.md` change** |
| Diff `e1a00eb..0ef0d6e` | `EXPERIMENT_LOG.md`; E32; `gdn340m_amortization_20261209_021844.json`; `p8_gdn340m_amortization.py` |
| Existing v1.9 result artifacts | No modification under `triadic-gdn-inference/results/correctness` or any frozen v1.9 result path; only new Phase III files |
| Paper claim | `paper/main.tex` and `submission/paper/main.tex` are byte-identical to v1.9; they do not mention GDN-340M 2.929x or a Phase III gate |
| Concurrent audit / later HEAD | A DA WP5 audit (`reviews/da_phase_iii_wp5_20261209.md`, untracked at this writing) is **CONDITIONAL PASS**: it signs the numbers PASS but conditions the gate on condition-4/protocol-field coverage and a manifest provenance hash gap. HEAD advanced to `d3b3945` (manifest 25 -> 26, WP6 amortization entry); the WP5 artifacts and hashes are unchanged. This report is pinned to the requested `0ef0d6e`; a `d3b3945`-specific sign needs an addendum. |

**Important**: `EXPERIMENT_LOG.md` is a v1.9 path and is modified at `0ef0d6e`. The modification inserts a new E33 section (no historical entry edited), but it is a new claim/status record, not a neutral file. E32 is a new file under `submission/artifacts/`. The statement "no paper/v1.9 change" is therefore true for the **paper and frozen result artifacts**, but not literally true for the ledger/submission directory.

---

## 2. The five requested checks

| # | Check | Result | Basis |
|---|---|---|---|
| 1 | v2 gate is GDN-340M-specific; no paper/submission/v1.9 change; no cross-model generalization; no composition with E4 4.774x or Phase I 1.809x | **PASS (scope) / CONDITIONAL (docs)** | v2 protocol §1 and E32 §8 scope to GDN-340M H=4/D=256/E=1/C=3072/24 layers/batch=1; E32 line 93 says "GDN-340M only; no Kestrel, no cross-model generality"; line 94 forbids composition. No `4.774`/`1.809` multiplication anywhere. Paper unchanged. **But** E32 is a new submission artifact and E33 is a new ledger claim; both assert the gate before five-role review (H3). |
| 2 | v1 pre-fix artifacts quarantined; v2 confirmatory/full-state/gate only cited | **PASS for v1; CONDITIONAL for the pilot** | `phase_iii_gdn340m_manifest_v2.json` `quarantine` has five entries: old smoke `40369c...`, old full-state `fab65a...`, v1 50-seed `696bf6...`, v1 full-state/wp5 `132362...`, v1 gate `6e9682...`. The v2 gate cites only v2 files. **The pilot is not quarantined**: it is omitted from the v2 manifest, while the older WP2-WP4 manifest still marks it `status: current` (`phase_iii_gdn340m_wp2_wp4_manifest.json:21`). It is not cited as a gate, so the no-gate-bearing condition passes; the literal "pilot quarantined" claim does not. |
| 3 | Scope: GDN-340M H4/D256/E1/C3072, 24 layers, batch=1, 16-token decode, 2.929x [2.875,2.989], `SYSTEM_GATE_SUPPORTED`; pilot and v1 not gate-bearing | **PASS for scope and numbers; FAIL for gate validity** | v2 confirmatory metadata: 50 seeds `20265402-20265451`, `n_tokens=16`, `warmup_steps_per_arm=3`, aligned 127+1, real checkpoint `57845c...e41551`; full-state v2: 5 seeds `20265502-20265506`, steps 1/2/4/8/16, 24 layers, all rel-L2 0.0. Independent recomputation reproduces `2.928990498...`, CI `[2.875078..., 2.989087...]`. Gate artifact says `SYSTEM_GATE_SUPPORTED`, but its derivation omits protocol condition 4 and was written before C2a/isolation (H1/H2). |
| 4 | Canonical prefill fairness, 3 warmups, aligned 127+1, real checkpoint; no synthetic substitution | **PASS with measurement caveats** | All four arms' `state_chain[0]` equal on 50/50 seeds; `first_token` equals the 128th prompt token on 50/50 seeds (recomputed with CUDA RNG); code uses `prompt[:, :-1]` and `prompt[0, -1]`; 3 warmup steps in code and metadata; checkpoint is the real 1,598,174,184 B F32 GDN-340M (24 layers, 1024 hidden, 32000 vocab). Caveats: the eager arms still allocate a fresh token tensor inside the timed window (`p8_gdn340m_four_arm.py:113`); the harness records finiteness only for the **first logits**, not per-step/all-layer state (`:137`, `:224-228`). |
| 5 | Any red-line/topic-drift issue, including docs/reports claiming more | **FAIL** | H1 gate order; H2 gate omits condition 4; H3 E33/E32 claim the gate before five-role review and "WP0-WP6 evidence complete"; M1 pilot not explicitly quarantined; M2 WP3 C0-C5 partial; M3 E32 cross-arm numbers not pinned; L1 v1 monitor still calls v1 "Confirmatory/PASS". |

---

## 3. Evidence pins (independently recomputed)

| Item | Value |
|---|---|
| Checkpoint | `triadic-gdn-inference/checkpoints/gdn340m/model.safetensors`, 1,598,174,184 B, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551`; safetensors header: 24 layers, F32, `lm_head.weight [32000,1024]`, `q_proj [1024,1024]`, `gate_proj [2816,1024]` |
| WP0 geometry | `gdn340m_wp0_geometry_20261209_012936.json`: H=4, D=256, E=1, C=3072, 24 layers, conv_size=4, qkv `[1024,1024,1024]`, `geometry_mismatches={}`, `pass=true` |
| v2 protocol | `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md`, 1,966 B, SHA256 `a1ea362f50c6b18068c694356fe1051e1198f06efbf09118147dba4e10891693`; freeze `frozen_utc=2026-12-08T18:02:37Z` (= 02:02:37 +08) |
| v2 confirmatory | `gdn340m_confirmatory_v2_50seed_20261209_020250.json`, 653,172 B, worktree SHA256 `1130928ca04f76186fad7ffc71d5c862b834c644d7240c0cd62087cc204b0a00`, canonical-LF SHA256 `916d28de2f6ef28e0e7b749cfb42c3617db2230c0aa7af2f46e517c715a7f8bf`; seeds `20265402-20265451`; `pass=true`, `exit_code=0`, peak 1,656 MiB |
| v2 full-state | `gdn340m_full_state_v2_20261209_020847.json`, 262,344 B, worktree SHA256 `6ec09bba2bf154e6c05a76f692df9ef44b7ee364f7b98c48caddadfed03285a6`, canonical-LF SHA256 `9dc5823d83a1d2bfe829dabab5deeabdbcf72641665b6779305d1ae55604c1fa`; seeds `20265502-20265506`; 5/5 pass; max logits/S/C rel-L2 0.0 |
| v2 gate | `gdn340m_gate_v2_20261209_020847.json`, 2,144 B, worktree SHA256 `7798b6ce58b174c37a8a351a27ff793e8f31b34cdbba155e20d16a08bbcfabe0`, canonical-LF SHA256 `e8aaf57576f06493ba2baa4d0992dfc7e97e50a74e5877767318741a25401731`; `2.928990498...`, CI `[2.875078..., 2.989087...]`, `verdict=SYSTEM_GATE_SUPPORTED` |
| v1 quarantine | v1 confirmatory 647,468 B `696bf62a...`; v1 full-state/wp5 262,306 B `13236275...`; v1 gate 2,137 B `6e9682b9...`; old full-state 262,342 B `fab65af6...`; old smoke 1,359 B `40369c47...` |
| Manifest | `phase_iii_gdn340m_manifest_v2.json`, 25 entries, 25/25 canonical-LF SHA + byte counts verified; 5 quarantine entries; `git_head=96d6981`; `created_utc=18:13:05Z`. Metadata caveat: the provenance entry lacks `worktree_sha256` (M4; DA M1). |
| E32 | `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`, 3,869 B, SHA256 `aeb541155bd3e9301d2d338b486460669fd07d2a53b538268747dc1417c498d5`; added at `ef27d7e`, not in the manifest, not indexed in `submission/README.md`, `ARTIFACT_DECLARATION.md`, or `TRACEABILITY_REPORT.md` |

**Numeric reproduction**: from the per-seed `decode_wall_ms_per_token` values, the A3/A0 geometric mean and bootstrap (10,000 resamples, seed 20261205) reproduce `2.9289904980461086 [2.8750780371453946, 2.9890871127088467]` exactly. Cross-arm values also reproduce: A3/A2 `2.5759629 [2.5264547, 2.6324309]`, A3/A1 `2.7556306 [2.7057794, 2.8114228]`, A2/A1 `1.0697478 [1.0420591, 1.0967798]`.

---

## 4. Findings

### HIGH

#### H1 — The v2 50-seed run and the v2 gate were issued before C2a and before the WP3 full-state/isolation evidence

**Frozen rules**

- `PHASE_III_GDN340M_PROTOCOL.md:90`: "Do not start 50-seed timing until WP1, WP2, WP3 gates pass."
- `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:225`: WP3 exit gate requires "200 steps finite; token/state/logit parity; full-state snapshots pass on 5 independent seeds at steps 1/2/4/8/16. Failure returns to WP1/WP2; **do not start 50-seed timing**."
- `reviews/rm_phase_iii_wp01_20261209.md:265` (C2b, blocking WP5): "Do not start or claim the 50-seed confirmatory run until C2a is closed and a WP5 protocol/seed-list/freeze exists."
- `reviews/rm_phase_iii_wp01_20261209.md:269`: "If a `SYSTEM_GATE_SUPPORTED` claim, paper text, or WP5 confirmation is issued on the basis of the 10-seed pilot or **before C2a**, the correct verdict is **WITHHOLD**."

**Actual order (local +08; mtimes and run IDs)**

| Time | Event | Evidence |
|---|---|---|
| 02:02:37 | v2 protocol frozen | `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md.sha256`, `frozen_utc=2026-12-08T18:02:37Z` |
| 02:02:50 | **v2 50-seed run launched** | `reviews/rm_phase_iii_wp5_v2_monitor_20261209.md:5,16`; JSON mtime 02:08:34 |
| 02:08:47 | **v2 full-state run starts / run_id** | `gdn340m_full_state_v2_20261209_020847.json`; file mtime 02:09:33 |
| **02:09:42** | **v2 gate written** | `gdn340m_gate_v2_20261209_020847.json` mtime |
| 02:09:49 | **isolation run starts / run_id** | `gdn340m_isolation_20261209_020949.json`; file mtime 02:10:43 |
| 02:10:55/02:11:17 | **C2a oracle state/conv parity run** | `gdn340m_oracle_parity_state_20261209_021055.json`; file mtime 02:11:18 |
| 02:12:22 | commit `96d6981` bundles gate + isolation + C2a | commit timestamp |
| 02:21:48 | E33 ledger entry claims the gate | commit `0ef0d6e` |

At the v2 launch, only the 200-step stress (`gdn340m_graph_stress_20261209_015906.json`, mtime 01:59:29) and aligned smoke (`gdn340m_arena_smoke_aligned_20261209_015941.json`, mtime 02:00:01) existed. The full-state v2, isolation, and C2a state/conv parity did not. The gate was written **1m 36s before C2a** and **1m 1s before isolation**. The commit `96d6981` bundles them, but the mtimes show the gate preceded them. The commit message and the new E33 entry do not disclose this order.

**Consequence**: the v2 gate is a **post-hoc** derivation, not the pre-registered confirmation required by the plan. The prior RM's hard trigger is met. The v2 seed block `20265402-20265451` has been inspected; protocol §7 says no seed changes after inspecting confirmatory results, so a new pre-registered confirmation would need a **new seed block**, not a re-label of these seeds.

#### H2 — The gate script omits protocol condition 4 and is fail-open on `pass`

**Frozen rule**: `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md:29`: condition 4 is "no OOM/non-finite/pointer instability."

**What the gate checks**: `p8_gdn340m_gate.py:36-39` reads only:
- `c["aggregate"]["decode_tpot_ratio_vs_baseline"]["graph_fused_conv"]` (condition 1),
- `c["aggregate"].get("correctness_graph_vs_conv_all")` (condition 2),
- `f["summary"]["all_pass"]` (condition 3).

`:52` writes the rule as "CI lower > 1.2 AND graph-vs-fused_conv correctness AND full-state 5/5" — condition 4 is absent. `:53` emits `SYSTEM_GATE_SUPPORTED` without reading `c["pass"]`, `c["exit_code"]`, per-arm `pointer_stable`, `logits_finite`, or any state finiteness. A confirmatory artifact with `pass=false` but `correctness_graph_vs_conv_all=true` would still produce the gate string.

**The 50-seed artifact itself does not close condition 4**: `p8_gdn340m_four_arm.py:137` computes `logits_finite` from **first logits only**; `state_digest` (`:54-62`) has no finiteness check; `pass` (`:224-228`) is `correctness_all AND all(pointer_stable AND logits_finite)`. The JSON has no per-step/all-layer state finiteness field. The full-state v2 5/5 exact result is on different seeds and is not a substitute for the 50-seed state finiteness. The actual v2 values are good (`pass=true`, `pointer_stable=true` 200/200, first logits finite 200/200), so this is an evidence-derivation defect, not a demonstrated NaN. But E32 line 59 ("all pointer/finite checks pass") and E33 ("gate `SYSTEM_GATE_SUPPORTED`") state more than the gate or the 50-seed artifact proves.

#### H3 — E33 and E32 present the gate as supported before five-role review and overstate WP0-WP6 completeness

**E33 ledger** (`EXPERIMENT_LOG.md:493-509`, added at `0ef0d6e`):

- `:495`: "**Status**: WP0-WP6 evidence complete; GDN-340M gate `SYSTEM_GATE_SUPPORTED`; five-role review in progress."
- `:501`: "WP2/WP3: ... C0/C2 isolation pass; full-state v2 5/5 ..." — it does not state that isolation/C2a/full-state v2 were completed **after** the gate.
- `:503`: "WP5 v2: ... gate `SYSTEM_GATE_SUPPORTED` (CI lower 2.875 > 1.2 + full-state 5/5)." This is a declarative gate claim before review.
- "WP0-WP6 evidence complete" is too strong: WP3 C0-C5 is only partial (M2), and WP6 is exploratory by its own artifact note.

**E32** (`submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`):

- `:61-68` presents "Gate" and "verdict: `SYSTEM_GATE_SUPPORTED`" declaratively.
- `:91-95` does say "Paper claim requires five-role review and a separate paper integration" and scopes to GDN-340M only. That boundary is correct, but it is at the end; the gate section is not labelled "artifact verdict, pending review."
- E32 is **not indexed** in `submission/README.md`, `submission/artifacts/ARTIFACT_DECLARATION.md`, or `submission/artifacts/TRACEABILITY_REPORT.md`. It is an orphaned submission artifact, not a submission-ready evidence doc.

**Five-role chain**: `reviews/` contains CA/EA/DA reports for WP2-WP4, all **CONDITIONAL** and dated at `ebbd1af`; they explicitly do not sign WP5. A concurrent **DA WP5 v2 audit** (`reviews/da_phase_iii_wp5_20261209.md`, untracked at this writing) is **CONDITIONAL PASS**: it signs the numbers PASS but conditions the gate on condition-4/protocol-field coverage (its M2, which corroborates H2) and a manifest provenance hash gap (its M1). It does **not** address the C2a/WP3 ordering in H1. The only other WP5 v2 review is `reviews/rm_phase_iii_wp5_v2_monitor_20261209.md`, a **Runtime Monitor** record that says "for DA cross-check only — not a claims verdict" (`:68`). No CA, EA, or Plan WP5 v2 sign-off exists. The protocol V2 §5 says "No paper claim until five-role review." The E33 ledger is not a paper, but it is a status/claim record; it should say "gate artifact derived; pending five-role review and order waiver," not "gate `SYSTEM_GATE_SUPPORTED`."

### MEDIUM

#### M1 — The pilot is excluded but not explicitly quarantined

`gdn340m_pilot_10seed_20261209_014028.json` (130,436 B, 3.0437x [2.9286, 3.1799], seeds 20265102-20265111) is **not** in the v2 manifest's `entries` or `quarantine`. The older `phase_iii_gdn340m_wp2_wp4_manifest.json:21` still marks it `status: current`. It is not cited in E32, E33, or the v2 gate, so it is not gate-bearing; but the user-facing statement "pilot quarantined" is not exact. Add an explicit `quarantine` entry or a `gate_eligible: false` field, and do not cite 3.044x.

#### M2 — WP3 C0-C5 is still partial; no five-role waiver

`gdn340m_isolation_20261209_020949.json`:
- C0: exact logits/state, pass.
- C1: `"status": "N/A", "note": "arena path has no capture-safe patch; C1 applies to the E4 bridge"` — no five-role waiver.
- C2: logits exact, `state_max_S_rel_l2: null`, note says state may differ; logits are the gate.
- C3/C4/C5: `covered_by` smoke/full-state/stress.
- C4 claims coverage by `gdn340m_full_state_v2_*`, but the full-state steps are 1/2/4/8/16, while the plan's C4 is 1/2/8/32. Step 32 parity is not covered.
The plan `:222` requires C0-C5; `:225` is the exit gate. The E33 "WP0-WP6 evidence complete" and E32 §3 "Isolation C0/C2" do not disclose the C1 N/A/C2 state/step-32 gaps. The 200-step stress and full-state v2 are good evidence, but they do not make C0-C5 complete as written.

#### M3 — E32 cross-arm numbers are recomputable but not pinned

E32 lines 53-57 list A3/A2 2.576x [2.527, 2.632], A3/A1 2.756x [2.706, 2.811], A2/A1 1.070x [1.042, 1.097]. The v2 JSON's `aggregate` stores only ratios vs A0; the cross-arm CIs are not in any artifact. I recomputed them from the per-seed medians and the same bootstrap and they match exactly. Add a cross-arm sidecar (or remove the table) so the numbers are traceable.

#### M4 — Hash-mode and manifest-name mismatches

- E32 line 72 cites `1130928C...` (worktree/CRLF), while the manifest's canonical-LF SHA is `916d28DE...`. The manifest has `hash_mode` and both values; E32 should label which it uses, or cite both.
- Protocol V2 §4 names `phase_iii_gdn340m_wp5_manifest_v2.json`; the actual file is `phase_iii_gdn340m_manifest_v2.json` (25 entries, covers WP0-WP6). Not a numeric issue, but a spec/artifact mismatch.
- The v2 manifest quarantine reason for `gdn340m_full_state_wp5_20261209_015559.json` says "misaligned prefill"; its metadata says aligned 127+1, 5/5. The real reason is "pre-v2 seed block / gate-order; superseded by full_state_v2." Fix the reason (the artifact remains quarantined).
- **Manifest provenance hash gap**: the manifest's own provenance entry (`phase_iii_gdn340m_manifest_v2_provenance.json`) has canonical `sha256=33ad1931...` and `bytes=5281` at `0ef0d6e` but **no `worktree_sha256`**, even though the file is CRLF. The concurrent DA audit independently reports raw worktree hash `d001991a...` (its M1). The builder appends the provenance entry with only `sha256` (`build_phase_iii_gdn340m_manifest_v2.py:84-86`). At `d3b3945` the rebuilt provenance has canonical `13e78383...` / raw `3d284f72...` and the same gap. Issue a v3 manifest/addendum; do not edit the frozen v2 manifest.

#### M5 — The gate's fallback can mask a correctness/full-state failure as `INCONCLUSIVE`

`p8_gdn340m_gate.py:55-60`: if any of the three encoded terms is false and `ci_upper >= 1.2`, the verdict is `INCONCLUSIVE`, including when `correctness` or `full` is false. A correctness failure should be a hard failure, not an inconclusive numeric result. Not triggered by the current v2 artifact (all three terms true), but it is a second fail-open path. The gate should return `GATE_12X_NOT_SUPPORTED`/hard failure for correctness or full-state false, and reserve `INCONCLUSIVE` for the CI-overlap case only.

### LOW

| ID | Finding | Evidence |
|---|---|---|
| L1 | The v1 monitor report still labels the v1 run "50-Seed Confirmatory Run" and "Verdict: PASS"; the v2 protocol says v1 is exploratory and not gate-bearing. | `reviews/rm_phase_iii_wp5_monitor_20261209.md:1,7`; `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md:5`. Add a superseded note (do not edit the signed report). |
| L2 | The v1 gate artifact remains in `results/` with `SYSTEM_GATE_SUPPORTED`; the manifest quarantine lists it but gives no SHA/bytes. | `gdn340m_gate_20261209_015559.json`, 2,137 B, `6e9682b9...`; manifest `quarantine` entry. Keep it out of indexes; add SHA/bytes if the quarantine is to be verifiable. |
| L3 | E33 is inserted before E31 and there is no E32 ledger entry; it references E32. | `EXPERIMENT_LOG.md:493`; numbering/order. Low metadata. |
| L4 | The v2 gate artifact's `confirmatory.run_id` is the seed list, not a run ID; the gate script SHA is not recorded in the gate artifact. | `p8_gdn340m_gate.py:44`; gate JSON. Low provenance. |

---

## 5. What is correct (so WITHHOLD is not a numerical rejection)

- **Real checkpoint, no synthetic substitution**: 1,598,174,184 B, SHA `57845cde...e41551`; 24 layers, F32, 1024 hidden, 32000 vocab; WP0 geometry H=4/D=256/E=1/C=3072/conv4/24 layers with `geometry_mismatches={}`. No width probe is used for the v2 run.
- **Aligned 127+1**: `p8_gdn340m_four_arm.py:177-178` uses `canonical_prefill(gpt, prompt[:, :-1], ...)` and `first_token = int(prompt[0, -1].item())`; independently, the recorded `first_token` equals the 128th prompt token on 50/50 confirmatory seeds and 5/5 full-state seeds (CUDA RNG).
- **Canonical prefill fairness**: one cache per seed, loaded into each arm; `state_chain[0]` is identical across all four arms on 50/50 seeds. The full-state v2 loads the same cache into graph and eager sessions.
- **3 warmups**: code does 3 decode steps per arm, then reloads the canonical cache (`p8_gdn340m_four_arm.py:86-90`); metadata says `warmup_steps_per_arm=3`. The graph arm additionally does capture warmup, but the timed sequence starts from a reloaded cache.
- **Numbers**: 2.928990498... [2.875078..., 2.989087...] reproduces from the per-seed medians; graph TPOT is tight (9.95-10.13 ms), physically coherent with ~1.6 GB of FP32 weights per token (~160 GB/s).
- **Correctness**: A3 vs A2 tokens, state-digest chain, first-logit SHA 50/50; full-state v2 5/5, 24 layers, steps 1/2/4/8/16, max logits/S/C rel-L2 0.0, pointer stable; 200-step stress finite/pointer-stable.
- **Quarantine**: v1 50-seed, v1 gate, v1 full-state/wp5, old smoke, old full-state are marked quarantined in the v2 manifest; the v2 gate cites only v2 confirmatory/full-state. The v1 numbers are not in E32/E33.
- **No composition / no cross-model / no paper claim**: E32 line 93 says GDN-340M only, no Kestrel/cross-model; line 94 forbids composing 2.929x with E4 4.774x or Phase I 1.809x; E32 line 95 says paper integration is separate. `paper/main.tex` and `submission/paper/main.tex` are unchanged; no 2.929x in the paper.

---

## 6. Forbidden wording until the conditions in §7 close

1. "**`SYSTEM_GATE_SUPPORTED` is signed / final / paper-ready**" for GDN-340M. Say: "v2 gate artifact says `SYSTEM_GATE_SUPPORTED`; pending five-role review, C2a/WP3 order resolution, and condition-4 gating."
2. "**2.929x on top of 4.774x**", "**4.774x reproduced on GDN-340M**", or any multiplication with Phase I 1.809x/1.03x.
3. "**The runtime transfers to Kestrel / other checkpoints**." This is GDN-340M only; Kestrel WP7 is future work.
4. "**WP0-WP6 evidence complete**" or "**WP3 C0-C5 passed**." WP3 C0-C5 is partial (C1 N/A, C2 logits-only, no step-32), and WP6 is exploratory.
5. "**All pointer/finite checks pass**" without "first-logit finite; per-step/state finiteness not recorded in the 50-seed artifact."
6. "**Pilot quarantined**" until the pilot is explicitly added to the quarantine list or marked `gate_eligible:false`; currently it is only omitted from the v2 manifest and still `current` in the older manifest.
7. "**E32 is submission-ready**" until it is indexed and five-role-signed; it is an orphaned submission artifact.
8. "**v1 3.0499x confirmatory**" — v1 is exploratory/quarantined; the v2 protocol says so.

---

## 7. Conditions for RM SIGN

**Blocking (no RM sign for the gate until these close):**

| ID | Condition | Closes |
|---|---|---|
| **C1** | Resolve the order violation in one of two ways: (a) a five-role-signed amendment/waiver that explicitly records that the v2 50-seed run and gate preceded C2a and WP3 full-state/isolation, and relabels the v2 result "post-hoc confirmatory-style, not pre-registered gate"; or (b) a new 50-seed block (new seeds, not `20265402-20265451`), run after C2a and WP3 C0-C5/full-state closure, with a new protocol freeze and a new gate. Do not reuse the inspected v2 seeds for a pre-registered confirmation. | H1 |
| **C2** | Make the gate fail-closed on all four protocol conditions: read `c["pass"]`, `c["exit_code"]`, per-arm `pointer_stable`, `logits_finite`, and a per-step/all-layer state-finiteness field; validate `metadata.protocol`, `n_tokens`, `warmup_steps_per_arm`, `capture_steps`, `summary.n_seeds`, and `ckpt_sha256`; fail if any is missing or false. Re-derive the gate into a new artifact (no new seeds required for this gate-script fix). | H2 |
| **C3** | Complete CA, EA, DA, and Plan WP5 v2 reviews. The RM monitor is process-only and does not substitute. Update E33/E32 to say "gate artifact verdict; five-role review in progress; not a paper claim" and remove "WP0-WP6 evidence complete" until WP3/WP6 are honestly scoped. | H3 |
| **C4** | Complete WP3 C0-C5 or obtain a five-role scope amendment: C1 N/A needs a waiver; C2 needs a state comparison or an explicit "logits-only" waiver; C4 needs step 32 or a corrected scope. Record the amendment in the protocol/manifest. | M2 |
| **C5** | Add an explicit pilot quarantine/`gate_eligible:false` entry (and keep 3.044x out of docs); annotate the v1 monitor report as superseded/exploratory via a new report; add SHA/bytes to the v1 gate quarantine entry. | M1, L1, L2 |
| **C6** | If E32 is to stay under `submission/artifacts/`, index it in `submission/README.md` / `ARTIFACT_DECLARATION.md` / `TRACEABILITY_REPORT.md` and label it "not a paper claim; pending five-role review." Otherwise move it out of the submission package. Label the worktree-vs-canonical-LF hashes; align the protocol/manifest filename; fix the wp5 full-state quarantine reason. | H3, M4 |
| **C7** (same-pass, not blocking) | Record per-step/all-layer state finiteness in the 50-seed harness, and either preallocate the static token for the eager arms or disclose the remaining input-path asymmetry. | Check 4 caveat |

**Upgrade rule**: C1-C3 closed plus a five-role sign for the gate → RM can **SIGN** the GDN-340M v2 gate. C1 alone (a five-role waiver/relabel) may be enough to sign the **measurement** as post-hoc, but not to call it a pre-registered `SYSTEM_GATE_SUPPORTED`. C4-C6 are required before any paper/submission use.

---

## 8. Overall

The v2 evidence is numerically strong and correctly scoped: real GDN-340M checkpoint, aligned 127+1, 3 warmups, shared canonical prefill, 50 fresh seeds, 5/5 full-state exact, 2.929x [2.875, 2.989] recomputed exactly, no composition or cross-model claim, and v1 artifacts quarantined. The four narrow red-line checks pass at `0ef0d6e` for the **measurement**.

The gate claim does not pass:

- the v2 run was launched at 02:02:50 and the gate written at 02:09:42, while C2a oracle state/conv parity was written at 02:11:18 and isolation at 02:10:43; the plan and the prior RM's C2b said not to start the 50-seed run before those gates, and the prior RM's hard trigger is WITHHOLD;
- the gate script checks conditions 1-3 but not protocol condition 4, and the 50-seed harness records finiteness only for the first logits;
- the new E33 ledger and E32 submission artifact state `SYSTEM_GATE_SUPPORTED` and "WP0-WP6 evidence complete" before five-role review and without the order/condition-4 caveats.

The concurrent DA WP5 audit independently reaches the same condition-4/gate-rule conclusion and adds the manifest provenance hash gap; it signs the **numbers** PASS but leaves the gate CONDITIONAL. It does not address the C2a/WP3 order, so it does not close H1.

**RM sign-off: Phase III GDN-340M WP5 v2 — WITHHOLD for `SYSTEM_GATE_SUPPORTED`.** The 2.929x [2.875, 2.989] result may be retained as a **scoped, post-hoc confirmatory-style measurement** under C1's waiver/relabel; it must not be called a pre-registered system gate, composed with E4 4.774x or Phase I 1.809x, generalized to Kestrel/other checkpoints, or placed in the paper until C1-C6 close.
