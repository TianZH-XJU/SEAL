# NP Report — Phase III GDN-340M WP5 v2 / WP6 Planning & Status Audit

**Role**: NP (Planning/Status)
**Date**: 2026-12-09
**Audit pin**: `0ef0d6e` ("EXPERIMENT_LOG: Phase III GDN-340M runtime results")
**Live HEAD at close**: `d3b3945` ("Phase III manifest: include WP6 amortization") — one commit after the requested pin; see §4.
**Scope**: Phase III GDN-340M WP0–WP6 status, evidence inventory, consolidated manifest/quarantine, roadmap and claim boundary.
**Mode**: read-only audit. No GPU rerun, no code/result/manifest edit. This report is the only repository write.

**Verdict**: **SIGN (NP, planning/status only)** at `0ef0d6e` — the final status is accurate for **WP0–WP5 v2 gate evidence** and **WP6 exploratory** evidence; the WP5 v2 gate artifact reports `SYSTEM_GATE_SUPPORTED` at **2.929× [2.875, 2.989]** with **5/5** full-state and **50/50** graph-vs-fused-conv correctness. This sign is **not** a technical gate sign, **not** the five-role closure, and **not** a paper/cross-model authorization. Technical carry-forward items are in §3 and remain owned by CA/EA/DA/RM.

---

## 0. Bottom line

| Item | Status at `0ef0d6e` | Evidence |
|---|---|---|
| WP0 geometry/mapping | PASS | `gdn340m_wp0_geometry_20261209_012936.json`; `gdn340m_wp0_pytest.log` (`20 passed`) |
| WP1 canonical prefill + oracle parity | PASS | `gdn340m_canonical_prefill_20261209_014428.json` (four arms, identical state hashes); `gdn340m_oracle_parity_state_20261209_021055.json` (logits 1.83e-6; 24-state 9.46e-7; conv 5.85e-7; top-1 100%) |
| WP2 aligned arena smoke | PASS | `gdn340m_arena_smoke_aligned_20261209_015941.json` (`pass=true`, `exit_code=0`) |
| WP3 stress / isolation / full-state v2 | PASS (with technical caveats, §3) | `gdn340m_graph_stress_20261209_015906.json` (200 steps, finite/pointer-stable); `gdn340m_isolation_20261209_020949.json` (C0/C2 exact); `gdn340m_full_state_v2_20261209_020847.json` (5/5, steps 1/2/4/8/16, rel-L2 0) |
| WP5 v2 confirmatory | PASS | seeds `20265402–20265451`; `graph_fused_conv` **2.929× [2.875, 2.989]**; 50/50 correctness; peak 1,656 MiB; `exit_code=0`, `pass=true` |
| WP5 v2 gate artifact | `SYSTEM_GATE_SUPPORTED` | `gdn340m_gate_v2_20261209_020847.json`: CI lower 2.8751 > 1.2; correctness true; full-state 5/5; verdict supported |
| Consolidated manifest (WP0–WP5) | **25/25 verified** + **5 quarantined** | `phase_iii_gdn340m_manifest_v2.json`; canonical-LF hashes/bytes and worktree hashes all match |
| WP6 amortization | Exploratory only | `gdn340m_amortization_20261209_021844.json`: capture 23.17 ms; prefill 11.20 s; warm request N=16 11.36 s vs 11.80 s; breakeven 1.43 tokens; one seed/L=128, N-grid only |
| v1 gate-bearing artifacts | Quarantined | 5 entries in manifest `quarantine` (§2.2) |
| Paper claim | Not authorized | `paper/main.tex` still P6 v5/E4 only; no Phase III number |
| Cross-model / Kestrel WP7 | Not authorized / not started | `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:253-255`; `E32…:93` |
| Direction C / INT8 | STOPPED | `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:301`; `E32…:96` |

The numeric evidence is internally consistent and hash-verified. The only NP-scope corrections are status-text/count/scope items (§2), not data reruns.

---

## 1. Independent verification performed

- `git status --porcelain=v1 --untracked-files=all` was clean at audit start; HEAD at the requested pin was `0ef0d6e`.
- Recomputed the consolidated manifest with canonical LF-normalized bytes: **25/25** entries match `sha256`, byte count, and `worktree_sha256`; **5/5** quarantine paths exist.
- Recomputed the WP0/WP1 manifest v3: **10/10** entries match.
- Re-read the gate artifact and confirmatory aggregate: geometric mean `2.9289904980461086`; CI `[2.8750780371453946, 2.9890871127088467]`; `n_samples=50`; `correctness_gate=true`; `full_state_gate=true`; `verdict="SYSTEM_GATE_SUPPORTED"`.
- Confirmed the v2 confirmatory seed list is exactly `20265402–20265451`, 50 unique; full-state seeds exactly `20265502–20265506`, 5 unique, `capture_steps=[1,2,4,8,16]`.
- Recomputed the E32 cross-arm values from the per-seed `ratios` in the confirmatory artifact with the protocol bootstrap seed `20261205`, 10,000 resamples:
  - graph vs fused_conv_eager: **2.575963 [2.526455, 2.632431]**;
  - graph vs fused_eager: **2.755631 [2.705779, 2.811423]**;
  - fused_conv vs fused_eager: **1.069748 [1.042059, 1.096780]**.
  These round exactly to E32's 2.576/2.756/1.070 and its CIs; the calculation is correct but not recorded in any artifact (§2.4).
- Verified the v2 confirmatory log hash: `8879E064014F350F703F69FFA835A75DBAF5797CA61DEF15920DFD1EBEFC8405`, 22,966 B (RM monitor value). It is **not** pinned in the 25-entry manifest (§2.5).

No numerical contradiction was found.

---

## 2. NP-scope findings (status accuracy / traceability)

### NP-1 (MEDIUM) — E33's “WP0–WP6 evidence complete” overstates WP6

`EXPERIMENT_LOG.md:495` says “**WP0-WP6 evidence complete**”, while `:505` correctly says “**WP6 exploratory**”. The WP6 artifact is:

- one seed (`20265001`), one 128-token prompt;
- an N-grid only (`1/4/8/16/32/64/128`), no L=512/1024, no 5–10 prompts/cell, no full cold/warm matrix;
- `note: "Exploratory WP6; ... no gate claim."` (`gdn340m_amortization_20261209_021844.json:90`).

The plan's WP6 (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:249-255`) asks for L=128/512/1024 and N=16/64/128; the current artifact is a useful L=128/N-grid exploratory, not “WP6 complete.”

**Fix**: change `:495` to “WP0–WP5 v2 gate evidence complete; WP6 exploratory (L=128, one seed; full context matrix pending)”. This is a wording correction, not a rerun.

### NP-2 (MEDIUM) — E32 is WP5-only; it does not mention WP6, and the count drifts at live HEAD

At `0ef0d6e`, `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md` §6 lists **25 entries** and no WP6; `EXPERIMENT_LOG.md:507` lists “isolation/stress/**amortization**” after the 25-entry manifest. A reader can reasonably infer the 25 entries cover WP6; they do not.

At live HEAD `d3b3945`, the manifest is **26/26** and includes `wp6_amortization`:

- path `triadic-gdn-inference/results/phase_iii/gdn340m_amortization_20261209_021844.json`;
- canonical `sha256=37bc725fe01aca994eec37e3798e5ac3aeb3859914c1f5320dd79870acf7f051`;
- worktree `4233856a9f7f0077b02288aa986ba52a885c7bf81637c412ac85fae785e114b3`;
- provenance `git_head=0ef0d6e`.

But E33/E32 still say 25 and do not list WP6. This is a count/scope mismatch at the live head.

**Fix**: at `0ef0d6e`, add one line to E33/E32: “The 25-entry manifest covers WP0–WP5; WP6 amortization is exploratory and outside it.” At `d3b3945`, update E33/E32 to **26 entries, including WP6 amortization**. Do not leave both 25 and 26 in circulation.

### NP-3 (MEDIUM) — Top-level status docs and the Phase III plan/plain-language are stale

- `FINAL_STATUS.md:5` and the rest of the file contain no Phase III entry; `RESEARCH_STATUS.md` has E23/E30 Kestrel/INT8 but no Phase III; `EXPERIMENT_LOG.md:493-509` is the only ledger entry (E33). If “final status” means the project-level status, `FINAL_STATUS.md` is incomplete.
- `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:3` still says “planning only; no GPU experiment launched in this document”; `:330` still says “**Immediate next action: WP0–WP1 design review**.”
- `PHASE_III_CROSS_MODEL_PLAIN_LANGUAGE.md:5` still says “**只写计划，不跑 GPU**”; `:218-227` still says the next step is WP0–WP1 design review.
- `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:325` names `results/manifests/phase_iii_gdn340m_manifest.json` (v1), not `_v2.json`/current 25/26-entry manifest.

These are design/status documents, not the frozen protocol, so an execution addendum is the right fix—not editing the frozen protocol or rewriting the plan's history.

**Fix**: add a dated “Execution addendum” to the plan/plain-language: WP0–WP5 v2 complete; WP6 exploratory; five-role review in progress; no paper claim. Add a Phase III section or authoritative pointer in `FINAL_STATUS.md`/`RESEARCH_STATUS.md` (e.g., “Phase III status: see `EXPERIMENT_LOG.md` E33 and `E32…`; not part of the current paper”). Update the plan's manifest path to `_v2.json`.

### NP-4 (LOW) — E32 cross-arm table has no analysis-artifact provenance

E32 §4 reports graph-vs-fused_conv **2.576× [2.527, 2.632]**, graph-vs-fused **2.756× [2.706, 2.811]**, and conv-vs-fused **1.070× [1.042, 1.097]**. These values reproduce exactly from the per-seed `ratios` (verified above), but no JSON/log records the cross-arm bootstrap; only E32 contains them. The confirmatory artifact's `aggregate` only stores ratios vs baseline.

**Fix**: add a small `gdn340m_cross_arm_v2_<run>.json` (per-seed ratios, geometric mean, 10,000-resample CI, seed `20261205`) or a footnote in E32 stating the derivation and bootstrap seed. This is a traceability fix, not a rerun.

### NP-5 (LOW) — Manifest classification gaps and hash-mode inconsistencies

At both `0ef0d6e` and `d3b3945`, the 5-entry quarantine covers the v1 smoke/full-state/gate/50-seed artifacts, but three phase_iii JSONs are neither `current` nor `quarantined`:

- `gdn340m_canonical_prefill_20261209_012830.json` (v1, 3-arm; numerically superseded by `…014428`);
- `gdn340m_oracle_parity_20261209_014502.json` (v1, logits-only; superseded by `…021055` state/conv parity);
- `gdn340m_pilot_10seed_20261209_014028.json` (10-seed pilot; exploratory, not gate-bearing).

The v2 confirmatory log (`gdn340m_confirmatory_v2_50seed_20261209_020250.log`, SHA `8879E064…`) is also unpinned, although the WP0 pytest log is pinned.

Hash-mode: the manifest correctly records canonical LF plus `worktree_sha256`, but the freeze sidecars and gate artifact mix modes:

- `PHASE_III_GDN340M_PROTOCOL.md.sha256` now stores `protocol_sha256=9cc707…` (worktree) while the manifest canonical protocol hash is `fd081…`; its `frozen_utc=2026-12-08T18:12:54Z` postdates the WP1 v2 artifact and the v1 50-seed run. The sidecar was overwritten in `e1a00eb`; the original pre-registration hash is only in Git history.
- `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V2.md.sha256` stores the canonical protocol hash `a1ea…` but worktree script hashes `315e…/c27f…/1a4e…`; a fresh LF checkout would fail those three.
- `gdn340m_gate_v2_20261209_020847.json` stores worktree hashes for the confirmatory JSON (`1130928…`) and full-state JSON (`6ec09…`) while the manifest canonical values are `916d28…` and `9dc58…`.

**Fix**: new sidecar version(s) with an explicit `hash_mode` field and both canonical/worktree values; label the WP0/WP1 sidecar as a post-run amendment, not a pre-run freeze, and preserve/point to the original pre-registration hash. Add the unclassified v1/pilot entries as `superseded`/`exploratory` and add the v2 log (or state logs are out of manifest scope). E32 already cites the worktree hash `1130928C…`; add the canonical `916d28…` or a hash-mode note.

### NP-6 (LOW) — v1 / pilot / v1-gate prose can still be cited accidentally

`reviews/rm_phase_iii_wp5_monitor_20261209.md` is the v1 process monitor; it reports `3.0499 [2.9692, 3.1441]` (`:75`, `:110`) and is not marked “historical/quarantined” in its header. The consolidated manifest quarantines the v1 artifacts, and the v2 monitor records the v1→v2 shift, but a reader following the v1 monitor alone could cite 3.0499.

**Fix**: do not edit the signed monitor (reviews are immutable); add a one-line pointer in E32/E33 or a new NP/RM follow-up: “v1 monitor is historical; its 3.0499 result is quarantined; v2 2.929 is the gate-bearing number.”

---

## 3. Technical carry-forward (not covered by this NP sign; owned by CA/EA/DA/RM)

These are recorded so the parent does not read the NP status sign as a technical gate sign.

**T1 (HIGH, evidence fairness) — static-input and warmup asymmetry remains in the v2 harness.**  
Prior RM `rm_phase_iii_wp2_wp4_20261209.md:164-174` required equal device-token input and warmup before any confirmatory run; DA `da_phase_iii_wp2_wp4_20261209.md:183-185` flagged the graph-only warmup. The v2 script still:

- gives every arm 3 warmup steps (`p8_gdn340m_four_arm.py:86-90`), but the graph arm also gets 3 more in `capture()` (`:65-77`), i.e. 6 total;
- uses `static.fill_(cur)` + `g.replay()` for the graph arm (`:108-111`) but creates `torch.tensor([[cur]], …)` per eager step (`:113`);
- keeps `argmax`/`int(nxt.item())`/host sync inside the timed window (`:114-118`);
- reports only the upper median (`:126-130`), not the conventional-median sensitivity required by plan §5.5 / v1 protocol §4.

Consequence: 2.929× is a valid **full-stack A3-vs-A0** number, but E32's 2.576× “graph vs fused_conv_eager” is **graph+static-input vs fused_conv eager**, not a clean graph-replay isolation. Do not present 2.576× as “graph layer only” until CA/EA close T1 or the claim is explicitly scoped.

**T2 (HIGH, process) — the v2 confirmatory run started before the WP1 C2a and WP3 full-state/isolation gates closed.**  
Timestamps: v2 protocol freeze `18:02:37Z`; v2 run launched `02:02:50` local (13 s later), written `02:08:34`; full-state v2 `02:08:47`; isolation `02:09:49`; oracle state/conv parity `02:10:55`. The v2 run therefore started before C2a (state/conv oracle) and WP3 full-state/isolation. `PHASE_III_GDN340M_PROTOCOL.md:88` says “Do not start 50-seed timing until WP1, WP2, WP3 gates pass”; RM `rm_phase_iii_wp01_20261209.md:265` made C2a blocking for WP5. The run's own 50/50 correctness passes, so this is a gate-order/evidence-process defect, not a numeric contradiction. Fix: a written CA/EA/RM/DA sequencing waiver that explicitly closes the post-run gates, or a new v3 run after the gates (new seeds).

**T3 (MEDIUM, statistics) — conventional-median sensitivity is absent.**  
The v2 artifact stores only the upper median; the conventional median (average of 8th/9th) can be recomputed from `wall_ms_all` but is not reported. Add it as a new analysis sidecar and confirm the gate direction is unchanged.

**T4 (MEDIUM, gate integrity) — several fail-open checks.**  
`p8_gdn340m_gate.py:30-53` validates exact seed lists and the CI/correctness/full-state booleans, but does not check the confirmatory `exit_code`/`pass`, per-row `pointer_stable`/`logits_finite`, or the full-state `exit_code`/steps/n_seeds. `p8_gdn340m_isolation.py:93-98` sets `pass` from C0 and C2 logits only; C1 is `N/A`, C3–C5 are pointers to other artifacts, and C2 state is `None`. `p8_gdn340m_oracle_parity.py:90-99` records only the logits tolerance, although the pass also uses hardcoded 1e-2 S/conv tolerances. The audited artifacts are clean and the RM v2 monitor confirms the run, but future gates should fail closed. Add assertions and record the state/conv tolerance.

**T5 (HIGH for paper, governance) — no five-role WP5 v2 sign and no Phase III red-line amendment.**  
There is an RM v2 process monitor (`rm_phase_iii_wp5_v2_monitor_20261209.md`) and conditional/withhold reports for WP0/WP1 and WP2–WP4, but no CA/EA/DA/RM sign for the WP5 v2 gate. E33 correctly says “five-role review in progress.” The current `PAPER_DRAFT.md:6` amendment is explicitly Phase II/E4-scoped (“No other Phase II system-gate claims”); RM `rm_phase_iii_wp01_20261209.md:201` says a GDN-340M `SYSTEM_GATE_SUPPORTED` needs a **new red-line amendment**. No paper claim is authorized now.

**T6 (next work) — WP6 full matrix and Kestrel WP7 are not done.**  
WP6 is one seed/L=128/N-grid exploratory. The plan's WP6 context/cold-warm matrix (L=512/1024, N=64/128, 5–10 prompts/cell) remains. Kestrel WP7 has no Phase III protocol/artifact; the existing E19/E23/E30 `CROSS_MODEL_REPLICATED` evidence is adapter/session-level and must not be conflated with Phase III runtime transfer. Do WP7 only after the GDN-340M five-role sign and a new red-line amendment.

---

## 4. Post-audit head drift (`d3b3945`)

The requested pin was `0ef0d6e`. While this audit was being written, HEAD advanced to `d3b3945` (“Phase III manifest: include WP6 amortization”):

- manifest: **26 entries**, including `wp6_amortization`; provenance `git_head=0ef0d6e`;
- E33/E32: still say **25 entries** and do not list WP6;
- no gate/confirmatory/full-state bytes changed; the 2.929×/5-of-5 numbers are unchanged.

So the live head is *better* on manifest coverage but *stale* on the status count. If the parent cites `d3b3945` as final, apply the one-line E33/E32 sync (25→26, add WP6) first; the NP sign remains valid for the numbers and evidence, but not for the stale 25-count. This report's detailed checklist is pinned to `0ef0d6e`; the only delta at `d3b3945` is the WP6 manifest entry.

**Concurrent worktree note.** At report close, `git status` also shows uncommitted changes from other sessions in `phase_iii_gdn340m_manifest_v2.json`, `phase_iii_gdn340m_manifest_v2_provenance.json`, `build_phase_iii_gdn340m_manifest_v2.py`, and `p8_gdn340m_gate.py`, plus untracked `reviews/da_phase_iii_wp5_20261209.md` and `reviews/rm_phase_iii_wp5_20261209.md`. This report did not modify or audit those changes; its claims are pinned to the committed states named above. Re-check the manifest count/hash and gate script after those edits are committed.

---

## 5. Conditions for the technical/paper claim (not conditions of the NP status sign)

1. Resolve T1 (static-input/warmup parity) or explicitly scope 2.929× as the full runtime stack and stop calling 2.576× “graph only.”
2. Resolve T2 (gate-order waiver or v3) and T3 (conventional median) and T4 (fail-closed gate evidence).
3. Obtain CA/EA/DA/RM signs for the WP5 v2 gate; the RM v2 monitor is process-only.
4. Add the Phase III red-line amendment before any paper integration; keep E4 4.774× and Phase I 1.809× separate; no composition.
5. Do not start Kestrel WP7 or claim cross-model runtime transfer until 1–4 are closed and GDN-340M is signed.
6. Direction C / INT8 remains STOPPED; do not revive it in WP6/WP7.

---

## 6. Next steps (WP6 / Kestrel)

1. **Status sync first**: apply NP-1/NP-2/NP-3 and the `0ef0d6e`→`d3b3945` count sync. These are one-line doc fixes; no rerun.
2. **WP6 full matrix**: L=128/512/1024, N=16/64/128 (plus the existing N-grid), 5–10 prompts/cell, cold/warm separation, capture/breakeven per cell. Keep it exploratory until its own gate/sign; do not call the current one-seed result “WP6 complete.”
3. **Kestrel WP7**: after GDN-340M five-role sign + new red-line amendment, freeze Kestrel checkpoint SHA, tied embeddings, tokenizer, mapping, seeds; do not reuse GDN-340M state buffers/seeds/aggregates.
4. **Paper**: no Phase III number until the new amendment and five-role sign; the current paper remains P6 v5/E4 only.

---

## 7. Allowed status wording (at `0ef0d6e`)

> Phase III GDN-340M WP0–WP5 v2 gate evidence is complete and hash-verified: the WP5 v2 gate artifact reports `SYSTEM_GATE_SUPPORTED` with `graph_fused_conv` **2.929× [2.875, 2.989]** vs `baseline_two_pass` (50 new seeds `20265402–20265451`, 50/50 graph-vs-fused-conv correctness, 5/5 full-state at steps 1/2/4/8/16, rel-L2 0). The consolidated 25-entry canonical-LF manifest plus 5 quarantined pre-fix artifacts covers WP0–WP5; WP6 amortization is exploratory (one seed, L=128, N-grid; capture 23.2 ms, prefill 11.2 s, breakeven 1.43 tokens) and is outside the 25-entry manifest at this pin. v1 gate-bearing artifacts are quarantined. Five-role technical review is in progress; no paper, cross-model, or Kestrel claim is authorized; Direction C remains stopped.

At `d3b3945`, replace “25-entry” with “26-entry (including WP6 amortization)” and add the WP6 entry; otherwise the wording is unchanged.

---

## 8. Overall

**SIGN (NP, planning/status only)** at `0ef0d6e`.

The final status is accurate on the core facts: WP0–WP5 v2 evidence is present and hash-verified; the gate artifact reports `SYSTEM_GATE_SUPPORTED` at 2.929× [2.875, 2.989]; full-state is 5/5; the 25-entry canonical-LF manifest and 5 quarantined v1 artifacts are correct; WP6 is exploratory; v1/pilot are not gate-bearing; no paper/cross-model claim is authorized; Direction C is stopped.

This sign does **not** mean the gate is paper-ready or five-role signed. The technical carry-forward items in §3 (especially T1 static-input/warmup fairness and T2 gate order) must be closed by CA/EA/DA/RM, and a new Phase III red-line amendment is required before any paper integration. The status-text fixes in §2 are non-numeric and should be applied before the parent cites “final” at `d3b3945`.
