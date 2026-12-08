# EA Experiment Audit — Phase III WP5 GDN-340M Final (v2 Snapshot / v3 Remediation)

**Role**: Experiment Auditor (EA)
**Date**: 2026-12-09 (local, UTC+08:00)
**Requested audit pin**: HEAD `0ef0d6e46047f54b8cc71d5530772c702a599cbd` ("EXPERIMENT_LOG: Phase III GDN-340M runtime results").
**Live HEAD at close**: the branch advanced during the audit from `0ef0d6e` (v2 snapshot) to `da9fa01` (v3 protocol), `77d8a29` (v4 protocol/harness), and then `32fd981` (the next v4 commit) while this report was being written. The v3/v4 work is outside the requested pin; see §6. This report is pinned to `0ef0d6e`.
**Baseline**: v1.9 `ba7ef977240872fb49882d55ab48106b2dae6850`.
**Verdict**: **CONDITIONAL — no EA SIGN at `0ef0d6e`.**

**Exact blocker (two conditions):**

1. **Order (HIGH).** The v2 50-seed timing run launched at **02:02:50** and its gate was written at **02:09:42**, before the WP1 C2a oracle state/conv parity (`gdn340m_oracle_parity_state_20261209_021055.json`, written **02:11:18**), the WP3 isolation run (`gdn340m_isolation_20261209_020949.json`, run start **02:09:49**, written **02:10:43**), and the WP3 full-state v2 (`gdn340m_full_state_v2_20261209_020847.json`, run start **02:08:47**, written **02:09:33**). This violates the frozen stop rule `PHASE_III_GDN340M_PROTOCOL.md:90` (“Do not start 50-seed timing until WP1, WP2, WP3 gates pass”), the plan’s WP3 exit gate (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:225`, “do not start 50-seed timing”), and the prior RM WP01 C2b/WITHHOLD condition (`reviews/rm_phase_iii_wp01_20261209.md:265,269`). The v3 protocol itself records the order problem: “v2 timing started before oracle state/conv parity, 200-step stress and isolation were complete” (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V3.md:5`). **A timing run that starts before its preconditions cannot be the gate-bearing confirmation.**
2. **Gate integrity / finite evidence (HIGH).** The v2 gate script checks only CI-lower, A3-vs-A2 correctness, and full-state (`p8_gdn340m_gate.py:36-39, 52-53`); it never reads the confirmatory `pass`/`exit_code`, the full-state `exit_code`, or protocol condition 4 (“no OOM/non-finite/pointer instability”, `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md:29`). The confirmatory `logits_finite` is **first-logit only** (`p8_gdn340m_four_arm.py:137`); the full-state v2 uses different seeds (`20265502–06`) and the 200-step stress uses seed `20265001`, so neither closes condition 4 for the 50 gate seeds (`20265402–51`). A shared NaN at step 3 in both A2 and A3 could leave the state digests equal, `correctness_graph_vs_conv_all=true`, `logits_finite=true` (first step), `pointer_stable=true`, and `pass=true`. The v2 gate is therefore **fail-open** on the pre-registered fourth condition. The v3 gate script is modified to enforce condition 4, but `p8_gdn340m_four_arm.py` is unchanged; the all-step finite check must still be added or evidenced separately.

The v2 **numbers are valid measurements** (2.929× [2.875, 2.989], 50/50 correctness, 5/5 full-state, v1 quarantined, no paper change), but the **gate claim is not validly ordered/derived at `0ef0d6e`**. This is not a numerical rejection. The v3 protocol (`da9fa01`, fresh seeds `20265602–51`, full-state `20265702–06`) ran, but its artifact lacks the v3 gate’s `all_steps_finite`/`n_seeds_completed` fields; v4 (`77d8a29`, per-step finite + new WP1/WP0 artifacts) is the next remediation and is not audited/signed here.

---

## 0. Requested checks

| # | Check | Verdict at `0ef0d6e` | Basis |
|---|---|---|---|
| 1 | WP5 v2 protocol frozen before run; seeds `20265402-51` / full-state `20265502-06`; disjoint from pilot/v1 | **PASS (narrow freeze only)** | `protocol_v2` mtime 02:02:29; sidecar `frozen_utc=18:02:37.0778255Z`; commit `cad1710` 02:02:37; v2 run launch 02:02:50. Seeds exact/disjoint. But the **parent stop rule/order** is not satisfied — blocker B1. |
| 2 | Confirmatory: graph `2.92899 [2.87508,2.98909]`, fused_conv `1.137`, fused `1.063`, correctness 50/50, 3 warmups all arms | **PASS (numbers)**; **CONDITIONAL (finite/warmup)** | Recomputed exactly from the 50 per-seed ratios with the script’s geometric mean/10,000-resample percentile bootstrap (RNG 20261205): `2.928990498` `[2.875078037,2.989087113]`; `1.137046848`; `1.062911161`; tokens/state-chain/first-logit SHA 50/50. 3 fair warmup steps per arm (`four_arm.py:86-90`); A3 `capture()` adds 3 capture-warmup steps (`:65-77`); `logits_finite` is first-logit only (`:137`). |
| 3 | Full-state v2 5/5 exact, steps 1/2/4/8/16, full logits/S/conv | **PASS (artifact)**; **not gate-bearing for the 50 seeds** | 5 seeds `20265502-06`; 5 steps; 24 layers; **1225/1225** rows exact (`rel_l2=0`, `max_abs=0`, SHA equal, top-1 agree); tokens 5/5. Different seed block from `20265402-51`, so it does not close condition 4 for the gate seeds. |
| 4 | Gate `SYSTEM_GATE_SUPPORTED` (CI lower 2.875 >1.2 + correctness + full-state) | **FAIL (gate validity)** | The three encoded checks are true, but the gate omits condition 4, ignores `pass`/`exit_code`, and was written before isolation/C2a — B1/B2. |
| 5 | v1 artifacts quarantined, not cited; no paper/v1.9 change; no composition with E4/Phase I | **PASS (v1/paper) / CONDITIONAL (docs)** | `manifest_v2.quarantine` 5 entries; `E32 §7` repeats. `paper/`, `submission/paper/`, `PAPER_DRAFT.md` unchanged. **But** `EXPERIMENT_LOG.md` E33 and `submission/artifacts/E32…` assert the gate before five-role review; E32 is not in the v2 manifest; E33 says “WP0-WP6 evidence complete” though WP3 C0-C5 is partial — B5. |
| 6 | p-hacking / protocol drift | **FAIL (protocol/order drift)** | No seed shopping: all 50 pre-registered seeds/arms reported, no exclusion, no threshold/seed change after `protocol_v2`; v1 quarantined. **But** the v2 timing ran before C2a/isolation/full-state (B1), the gate omits condition 4 (B2), and the docs claim the gate before review (B5). |

The narrow freeze (check 1) and the numeric/statistical/full-state evidence (checks 2–3) pass. The **gate-bearing claim (check 4)** does not.

---

## 1. Exact order evidence for B1

| Time (local +08) | Event | Evidence |
|---|---|---|
| 02:02:29 | `protocol_v2` written | mtime |
| 02:02:37 | v2 protocol freeze / commit `cad1710` | sidecar `frozen_utc=2026-12-08T18:02:37.0778255Z`; commit timestamp |
| **02:02:50** | **v2 50-seed confirmatory launched** | `reviews/rm_phase_iii_wp5_v2_monitor_20261209.md:5,16`; JSON mtime 02:08:34, `elapsed_s=340.207` ⇒ start 02:02:53.8 |
| 02:08:34 | v2 confirmatory JSON/log written | file mtimes; 653,172 B JSON / 22,966 B log |
| **02:08:47** | **v2 full-state run starts** | filename `…_020847`; artifact mtime 02:09:33, `elapsed_s=43.347` |
| **02:09:42** | **v2 gate written** | gate JSON mtime |
| **02:09:49** | **WP3 isolation run starts** | `gdn340m_isolation_20261209_020949.json` run_id; artifact 02:10:43 |
| **02:10:55 / 02:11:17** | **WP1 C2a oracle state/conv run** | `gdn340m_oracle_parity_state_20261209_021055.json`; artifact 02:11:18 |
| 02:12:22 | `96d6981` bundles v2 gate + isolation + C2a | commit timestamp |
| 02:30:39 | v3 protocol freeze (`da9fa01`) | v3 protocol mtime/commit |

The v2 50-seed run started **before** the full-state v2, isolation, and C2a oracle state/conv parity; the v2 gate was written **before** isolation and C2a. The frozen rules require those gates **before** 50-seed timing:
- `PHASE_III_GDN340M_PROTOCOL.md:90` — “Do not start 50-seed timing until WP1, WP2, WP3 gates pass.”
- `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:225` — WP3 exit gate requires 200-step finite, token/state/logit parity, and 5-seed full-state; “do not start 50-seed timing.”
- `reviews/rm_phase_iii_wp01_20261209.md:265` — C2b: “Do not start or claim the 50-seed confirmatory run until C2a is closed and a WP5 protocol/seed-list/freeze exists”; `:269` — if a `SYSTEM_GATE_SUPPORTED` claim is issued before C2a, the correct verdict is **WITHHOLD**.

The v2 protocol was frozen before its run, but a protocol freeze cannot waive the parent stop rule. The v3 protocol’s own reason line says v2 started before oracle state/conv parity, 200-step stress and isolation were complete; the v3 preconditions list WP1 parity, aligned smoke, WP3 stress, isolation, and full-state v2 as “already closed before v3” (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V3.md:7-12`). That is the remediation: fresh seeds after the preconditions, not a relabel of v2.

---

## 2. Exact gate/finite evidence for B2

- `p8_gdn340m_gate.py:36` reads only `graph_fused_conv` CI; `:37` `numeric=ci_lower>1.2`; `:38` `correctness=correctness_graph_vs_conv_all`; `:39` `full=f.summary.all_pass`; `:52-53` verdict is `numeric and correctness and full`. It never reads `c["pass"]`, `c["exit_code"]`, `f["exit_code"]`, `f["summary"]["n_seeds"]/n_pass`, `capture_steps`, protocol string, or checkpoint SHA.
- `p8_gdn340m_four_arm.py:137` sets `logits_finite` from `first_logits` only; `:54-62` `state_digest` uses `norm/mean/max/min` without `torch.isfinite`; `:224-228` `pass` ANDs correctness with `pointer_stable` and that first-logit `logits_finite`. A shared NaN at step 3 in A2 and A3 would leave the state digests equal, `generated` equal, first logits finite, pointers stable, `pass=true`, and `correctness_graph_vs_conv_all=true`. The 50-seed artifact records no per-step finite field and no full S/conv; the 5-seed full-state is a different seed block and the 200-step stress is seed `20265001`.
- The v2 gate’s `confirmatory.sha256`/`full_state.sha256` are worktree hashes (`1130…`, `6ec0…`); the manifest canonical hashes are `916d…`, `9dc5…`. The manifest `worktree_sha256` resolves this, but the gate has no `hash_mode` (DA M1/CA C2; F6 below).
- The v3 commit `da9fa01` modifies `p8_gdn340m_gate.py` to enforce condition 4 and protocol fields, and the v3 protocol §23-33 lists all five conditions. **But `p8_gdn340m_four_arm.py` was not modified in `da9fa01`**; its `logits_finite` remains first-logit only. A v3 gate that reads `pass` still inherits the first-logit limitation unless a per-step finite scan is added or a separate full-state finite artifact on the v3 50 seeds is produced.

---

## 3. Other blockers

### B3 (HIGH, manifest-level): pinned WP0/WP1 artifacts predate the current scripts’ finite/config fixes

- `gdn340m_canonical_prefill_20261209_014428.json` has `all_finite: true` but **no `logits_finite` field** and no full-logits check; the current `p8_gdn340m_canonical_prefill.py:207,218-219` adds `logits_finite` and includes logits in `all_finite` only after the artifact was generated (01:44:56). `PHASE_III_GDN340M_PROTOCOL.md:72-73` requires full logits and all 24 layer states finite.
- `gdn340m_wp0_geometry_20261209_012936.json` lacks `config_source`; the current `p8_gdn340m_wp0_geometry.py:75-77` records it, but no new WP0 artifact was produced.
- `manifest_v2` still marks both `status: current` (at the 0ef0d6e 25-entry manifest). The WP5 gate does not numerically depend on the WP1 logits check, but the WP5 precondition/order and the “current” manifest claim are incomplete. The v3 protocol lists WP1 parity as a precondition; the v3 run uses the same canonical prefill artifact unless a new WP1 artifact is produced.

### B4 (MEDIUM, reproducibility): wrong default seed blocks / no argv

- `p8_gdn340m_full_state.py:136`: `default=list(range(20265002, 20265007))`.
- `p8_gdn340m_four_arm.py:162`: `default=list(range(20265002, 20265007))`.
- The protocol/artifact use `20265502-06` (full-state) and `20265402-51` (confirmatory); the v3 protocol uses `20265702-06` and `20265602-51`. A clean default invocation produces a non-protocol artifact; the exact argv is not recorded in the v2 artifact metadata. The gate’s expected-seed CLI check rejects wrong seeds if invoked explicitly, but the scripts do not encode the final protocol. Fix defaults or require explicit `--seeds` and record `argv`/`run_command`.

### B5 (MEDIUM, docs/claim order): E32/E33 assert the gate before five-role review

- `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md:68` says “verdict: SYSTEM_GATE_SUPPORTED”; `:95` says paper claim requires five-role review.
- `EXPERIMENT_LOG.md:495` says “WP0-WP6 evidence complete; GDN-340M gate SYSTEM_GATE_SUPPORTED; five-role review in progress”; `:505` reports WP6 exploratory; `:509` says no paper change/no composition.
- The RM v2 audit (`reviews/rm_phase_iii_wp5_20261209.md`) treats the E32/E33 gate assertion as a red-line/claim-order problem; the E33 “WP0-WP6 evidence complete” also overstates WP3 C0-C5 (partial). The paper itself is unchanged, so this is a docs/status blocker, not a paper claim; it still must be corrected before the chain signs.

---

## 4. What passes (so the conditional is not read as a numerical rejection)

- **Checkpoint/geometry**: real GDN-340M `model.safetensors`, 1,598,174,184 B, SHA256 `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551`; H=4/D=256/E=1/C=3072/24 layers/conv4. The v2 artifacts and manifest provenance agree.
- **Protocol/seeds**: v2 protocol `a1ea…` frozen 02:02:37; 50 confirmatory seeds exactly `20265402–20265451`; 5 full-state seeds exactly `20265502–20265506`; disjoint from WP1 `20265001`, WP2–WP4 `20265002–06`, pilot `20265102–11`, v1 `20265202–51`/`20265302–06`.
- **Numbers**: recomputed `graph_fused_conv` `2.928990498` `[2.875078037, 2.989087113]`; `fused_conv_eager` `1.137046848` `[1.106525073, 1.168200425]`; `fused_eager` `1.062911161` `[1.038034035, 1.087432496]`; per-seed graph ratios 2.6764–3.4884; all 50 arms/16 steps reported; 22 distinct arm orders; no seed exclusion.
- **Correctness**: A3 vs A2 tokens/state-chain/first-logit 50/50; all four initial state digests equal 50/50; 17-entry chains; pointer_stable 200/200; first-logit `logits_finite` 200/200; `pass=true`; `exit_code=0`; peak 1,656 MiB.
- **Full-state v2**: 5 seeds `20265502–06`, steps 1/2/4/8/16, 24 layers, **1,225/1,225** exact (`rel_l2=0`, `max_abs=0`, SHA equal, top-1 agree); tokens 5/5; `all_pass=true`; `exit_code=0`. This is graph-vs-fused-conv self-consistency, not an FLA oracle; WP1 FLA parity is separate (32-token logits 1.83e-6; 24-state 9.46e-7; 24-conv 5.85e-7).
- **v1 quarantine**: `manifest_v2.quarantine` marks 5 pre-fix/v1 artifacts; `E32 §7` repeats. The v1 gate file still contains the string `SYSTEM_GATE_SUPPORTED`, but it is path-quarantined and is not cited by E32/E33; v1 `3.0499` appears only in RM comparison/audit records. The pilot is omitted from the v2 manifest but remains `current` in the old WP2–WP4 manifest; it is not gate-bearing (RM M1).
- **Paper/composition**: `git diff ba7ef97..0ef0d6e` has no `paper/`, `submission/paper/`, `PAPER_DRAFT.md`, `RESEARCH_STATUS.md`, or golden-manifest change. `E32 §8` and `protocol_v2 §5` forbid composition with E4 4.774×/4.838× or Phase I 1.809×; no numeric composition exists. The only non-paper changes are `EXPERIMENT_LOG.md` E33 and `submission/artifacts/E32…` (B5), plus WP6 amortization (not in the v2 manifest).

---

## 5. Non-blocking findings (disclose/fix before paper)

### F1 — A3 warmup/input path (MEDIUM disclosure)

`four_arm.py:86-90` gives all arms 3 fair warmup decodes + reload; A3’s `capture()` (`:65-77`) adds 3 capture-warmup decodes + the captured step. A0–A2 allocate `torch.tensor([[cur]])` inside every timed step (`:112-113`); A3 uses `static.fill_` (`:108-110`). The artifact’s `metadata.warmup_steps_per_arm=3` records only the fair block. The wall-GPU delta is 0.077 ms (A2) vs 0.097 ms (A3), so the input path is not a measurable A3 advantage, but the paper must say “3 fair warmup steps per arm; A3 capture adds 3 warmup steps; A0–A2 allocate per timed step” and must not call A3/A2 2.576× “pure graph replay.”

### F2 — A0-vs-A2 first-logit disclosure (LOW)

A0 vs A2 first-logit SHA equal **6/50**; A1 vs A2 **44/50**; A3 vs A2 **50/50**; token sequences/first tokens are 50/50 identical for all three. The gate is A3/A2, so this is not a gate failure; the plan `:288` requires a first-step logit drift/top-1/greedy disclosure, which the v2 artifact does not tabulate (it stores only per-arm SHA strings). Add the rel-L2/max-abs/top-1 table before citing the 1.137×/1.063× secondary contrasts.

### F3 — bf16 kernels vs “FP32” wording (LOW/MEDIUM)

`gdn340m_arena.py:22-23` defaults `kernel_dtype=torch.bfloat16`; `decode_step` passes it to the fused/two-pass kernels (`:86-87, 118-135`). The canonical prefill uses `torch.float32` (`p8_gdn340m_canonical_prefill.py:105`). The v2 artifacts do not record `kernel_dtype`; the protocol says “FP32 adapter contract.” The paper must say “bf16 fused/two-pass kernels; FP32 state/canonical prefill” and must not claim an FP32 timed path. Add `kernel_dtype`/geometry to the artifact/manifest.

### F4 — estimator not restated in v2 (LOW)

`four_arm.py:126-130` sorts the 16 samples and takes index 8 (9th, upper median); the v2 protocol only says “16 greedy decode steps.” The v1 protocol §4 specified the estimator; add it and the conventional-median sensitivity. The graph timings are tight (9.945–10.134 ms), so this is not material to the headline.

### F5 — metadata/hash/quarantine hygiene (LOW)

The v2 confirmatory/full-state artifacts lack top-level `run_id`, `started_utc`, `argv`, prompt SHA, geometry, `kernel_dtype`, and code hash; the gate’s `confirmatory.run_id` is the seed list; the gate/E32 use worktree CRLF hashes while `manifest_v2.sha256` is canonical LF; the quarantine entries are path-only (no SHA/bytes); the v1 log is not listed; the provenance entry in the 0ef0d6e manifest lacks `worktree_sha256` (DA M1). The 25-entry manifest hashes/bytes match the builder’s `_canon` rule, but the “canonical LF” wording is not strict for the UTF-16LE `gdn340m_wp0_pytest.log` (CA M2). Add new sidecars, do not overwrite.

---

## 6. v3/v4 remediation status (not audited, not signed)

**v3 (`da9fa01`).** Protocol v3 froze fresh seeds `20265602–20265651` / full-state `20265702–20265706` and added gate conditions 1–5. The v3 run completed: `gdn340m_confirmatory_v3_50seed_20261209_023057.json` 654,420 B, 50 seeds `20265602–51`, `pass=true`, `exit_code=0`, graph **2.986232 [2.886240, 3.117669]**, fused_conv 1.147545, fused 1.037942. **However, the v3 artifact has no `n_seeds_completed` and no per-arm `all_steps_finite`; the v3 gate (`p8_gdn340m_gate.py:46-50` at `da9fa01`) requires both, so the v3 health gate cannot pass and no v3 `SYSTEM_GATE_SUPPORTED` artifact exists.** The gate script was ahead of the producer; the v3 run is a completed measurement, not a valid v3 gate.

**v4 (`77d8a29`, branch advanced to `32fd981`).** v4 adds `all_steps_finite`/state finite to `p8_gdn340m_four_arm.py`, new WP1/WP0 artifacts (`gdn340m_canonical_prefill_v3_20261209_023642.json`, `gdn340m_wp0_geometry_v2_20261209_023628.json`), protocol v4, and gate changes. The v4 confirmatory log was 0 B at 02:37:46 and the branch advanced again; no v4 JSON/gate/full-state/manifest is complete/audited here. v4 is the likely path to a new EA SIGN (it appears to target S2/S3), but it is not signed.

**Do not sign v3 or v4 here.** A new EA report must verify the v4 preconditions/order, per-step finite fields, full-state v4 seeds, gate fields, manifest, and default seeds. The v3/v4 work is outside the requested `0ef0d6e` pin; the v2 conditional below is the only verdict for that pin.

---

## 7. Conditions for a new EA SIGN

| ID | Condition | Closes |
|---|---|---|
| **S1** | Use the v3 protocol/run (fresh seeds after all preconditions) or another post-order run; no v2 gate claim. | B1 |
| **S2** | Add per-step `torch.isfinite` on logits and all 24 S/conv (or a per-seed full-state finite scan on the 50 gate seeds); record `all_finite`/`finite_steps`; AND into `pass`/`exit_code`; make the gate read `pass`/`exit_code` and protocol fields. | B2 |
| **S3** | Regenerate the WP1 canonical prefill and WP0 geometry with the current scripts (`logits_finite`/`all_finite`/`config_source`); new run IDs; update the manifest so “current” is true. | B3 |
| **S4** | Fix the default seed blocks or require explicit `--seeds`; record `argv`/`run_command` in metadata. | B4 |
| **S5** | Do not present the gate as supported in E32/E33/any ledger until the five-role chain signs; correct “WP0-WP6 evidence complete” to the actual WP3 scope. | B5 |
| **S6** | Disclose F1–F5 in the paper/artifact: fair warmup + capture warmup, eager per-step allocation, A0/A2 first-logit drift, bf16 kernels/FP32 state, estimator, hash/quarantine hygiene. | paper |

**Minimum for SIGN**: S1 + S2 + S3, with new immutable artifacts and a regenerated manifest; S4/S5 required for a clean reproduction/claim order; S6 before paper integration. The existing v2 numbers remain valid as **scoped measurements**, but not as a gate-bearing confirmation.

---

## 8. Overall

The v2 measurement is honest and reproduces exactly: 50 fresh seeds, real checkpoint, aligned 127+1, 3 fair warmups, graph **2.929× [2.875, 2.989]**, 50/50 A3-vs-A2 correctness, 5/5 full-state on 1,225/1,225 exact rows, v1 quarantined, no paper change/composition. The numerical result is not in doubt.

The **gate claim is not valid at `0ef0d6e`**: the 50-seed timing started before WP1 C2a, WP3 isolation, and WP3 full-state, and the gate was written before isolation/C2a; the gate script omits protocol condition 4 and the confirmatory finite check is first-logit only. These are the exact blockers; the v3 run completed but its artifact lacks the v3 gate’s `all_steps_finite`/`n_seeds_completed` fields, and v4 adds the per-step finite fields/new WP1/WP0 artifacts but is not audited. The E32/E33 docs also present the gate before the five-role review.

**EA verdict: CONDITIONAL — no EA SIGN at `0ef0d6e`.** The 2.929× result may be cited only as a scoped, post-hoc measurement, **not** as `SYSTEM_GATE_SUPPORTED`, until S1–S3 close on a post-order run and the five-role chain signs. The live v3 run is not audited or signed here.

*Auditor: EA (read-only). No source, artifact, manifest, protocol, or existing report was modified; this file is the only write. No GPU run was launched.*
