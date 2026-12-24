# CA Final Sign — Phase III GDN-340M WP5 v4

**Role**: CA (code/artifact auditor)  
**Date**: 2026-12-09  
**Snapshot**: `phase-iii-gdn340m` at HEAD `0697119` (`069711954a8f9ab1f57710f71f19dd669c02617d`); clean at initial pin. Concurrent role reports appeared during the audit (`np_*.md` modified, `da_*_v4.md` added); they are outside this verdict and none touches audited code/artifacts.  
**Mode**: read-only static audit; no source, artifact, manifest or signed report modified. No GPU replay.  
**Scope**: the four requested checks only.

**Verdict**: **SIGN WITHHELD — 1 blocker (B1).** The v4 evidence is internally consistent and the published numbers reproduce from stored per-seed values; the blocker is a stale harness seed default, not a numerical defect.

## Verification matrix

| # | Check | Result |
|---|---|---|
| 1 | `p8_gdn340m_four_arm.py`: per-step logits+state finite, fail-closed pass/exit, defaults 20265802–51 | **FAIL (default only)** — see B1. Per-step finite and fail-closed logic are correct. |
| 2 | `p8_gdn340m_gate.py`: pass/exit/n_seeds/ckpt, `n_tokens=16`, warmup 3, aligned, capture steps, pointer/finite condition 4 | **PASS** |
| 3 | Canonical prefill v3: logits_finite/config source/four arms; WP0 geometry v2: config source | **PASS** (config source is nested `config.source`; substance present) |
| 4 | v4 confirmatory 2.8485 [2.8011, 2.9012], full-state 5/5, gate v4b supported, manifest v3 27/27 canonical LF + 11 quarantine | **PASS** |

## Blocker

**B1 — v4 seeds are not the harness default.** `triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py:169` is

```python
default=list(range(20265602, 20265652))   # v3 seeds 20265602-51
```

not the pre-registered v4 block `20265802–51` (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V4.md:16`; commit `212e339` also states "v4 seeds 20265802-51"). The v4 artifact itself is unaffected: its metadata records the explicit `--seeds` list `20265802–51`, and the gate's seed-equality check rejects a v3-seed artifact when invoked with the v4 expected list. The defect is that a bare rerun at HEAD silently generates a v3-seed file that still reports `pass=true`/`exit_code=0`, and manifest v3 pins the current `four_arm.py` hash (`a20be9e4…`), so fixing the line requires a manifest/provenance refresh. Same class: `p8_gdn340m_full_state.py:136` defaults to `20265702–06`, while v4 full-state ran `20265902–06`.

## Check details

1. **Four-arm harness.** `state_digest` checks `isfinite` on every layer's S and `conv_hist` and returns a flag (`:54-64`); logits are checked each step (`:121`), state each step (`:130`), accumulated into `all_steps_finite` (`:144`), required with `pointer_stable`/`logits_finite` for all four arms in `pass` (`:231-235`), with `exit_code=1` and non-zero process exit on failure (`:236-242`). `logits_finite` is first-step-only but is subsumed by `all_steps_finite`. Only the seed default fails the requested check.
2. **Gate.** Seed equality and 50/5 lengths (`:30-35`), `n_tokens==16` (`:36`), warmup==3 (`:38`), aligned protocol (`:40`), full-state `capture_steps==[1,2,4,8,16]` (`:42`), ckpt SHA match (`:45`), `n_seeds` from `n_seeds_completed` or result count (`:46`), and health = `pass AND exit 0` both artifacts + 50 seeds + pointer/logits/all_steps finite on every arm (`:47-52`). CI lower >1.2 (`:54`), full-state 5/5 (`:56`), verdict and exit code (`:79,91`). Full-state `summary.n_seeds/n_pass` are not separately checked, but `all_pass` plus the enforced 5-seed list is sufficient for this artifact.
3. **WP0/WP1.** Canonical prefill v3: `canonical_prefill.logits_finite=true`, `config.source=...\checkpoints\gdn340m\config.json`, four `arm_initial_states` with `arm_initial_state_match=true`, determinism run-2 hashes identical, `pass=true`/`exit_code=0`. WP0 geometry v2: top-level `config_source=...\config.json`, `pass=true`, geometry H=4/D=256/E=1/C=3072/24 layers/conv4.
4. **Evidence.** Confirmatory v4: 50 unique seeds, geometric mean **2.848507290086187**, CI **[2.8010665, 2.9012468]**, `correctness_graph_vs_conv_all=true`, 50/50 arms with finite/pointer checks, `pass=true`/`exit_code=0`. Full-state v4: seeds `20265902–06`, `capture_steps=[1,2,4,8,16]`, `n_pass=5/5`, `max_{logits,S,C}_rel_l2=0.0`, `exit_code=0`. Gate v4b: `health_gate=true`, `full_state_gate=true`, `correctness_gate=true`, `n_seeds=50`, ckpt match, verdict **SYSTEM_GATE_SUPPORTED**; the earlier v4 gate is stale pre-fix and is correctly quarantined. Manifest v3: 27/27 canonical-LF hashes independently recomputed with 0 worktree mismatches, 11 quarantine entries, including `gdn340m_gate_v4_20261209_024432.json`.

**Bottom line**: no numerical or artifact contradiction. Fix `p8_gdn340m_four_arm.py:169` to `range(20265802, 20265852)` (and align `p8_gdn340m_full_state.py:136`), refresh the pinned manifest/provenance, then CA can sign.

---

## Addendum — re-check at `8a2bc4d` (2026-12-09)

**Verdict: SIGN still withheld — B1 closed; one remaining blocker (B2).** Re-check pinned to committed bytes (`git show 8a2bc4d:`), not the dirty worktree.

**B1 closed.** `p8_gdn340m_four_arm.py:169` now `range(20265802, 20265852)`; `p8_gdn340m_full_state.py:136` now `range(20265902, 20265907)`; commit `8a2bc4d` changes only those two script lines plus manifest/provenance. v4 artifacts are unchanged: confirmatory **2.848507290086187 [2.8010665, 2.9012468]**, 50 seeds, pass/exit 0, 50/50 finite/pointer; full-state **5/5**, seeds `20265902–06`, max rel-L2 0.0; gate v4b **SYSTEM_GATE_SUPPORTED** with health true, 50 seeds, ckpt match. Manifest entries for both updated scripts match their committed bytes (`808c230c…`, `1874453d…`); 11 quarantine entries.

**B2 — manifest v3/provenance cite an uncommitted `.sha256` blob.** `triadic-gdn-inference/results/manifests/phase_iii_gdn340m_manifest_v3.json:131` and `triadic-gdn-inference/results/manifests/phase_iii_gdn340m_manifest_v3_provenance.json:40` require `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V4.md.sha256` = `44e72577…` (610 B). At commit `8a2bc4d` that path is the old 434-B blob with canonical SHA `2ff7f203…` (`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V4.md.sha256:4` still has `gate_sha256=`); the 610-B/`44e72577…` version exists only as an uncommitted worktree modification. Recomputing all 27 entries from `git show 8a2bc4d:` gives **26/27**, not 27/27. Fix: commit the 610-B `.sha256` update (or rebuild manifest/provenance from the committed blob) and re-verify; then CA can sign.

**HEAD moved during the re-check**: now `b4688cc` (concurrent harness commit). At `b4688cc`, manifest v3 matches only **23/27** — the three harness scripts and the `.sha256` no longer match the pinned hashes, and the harness warmup/defaults changed (e.g. six warmup steps, full-state default `20266302–07`), so a v4 rerun at that commit would not reproduce the v4 protocol. No sign can attach to a moving HEAD; any sign must pin `8a2bc4d` after B2 is closed, or pin a later commit with a refreshed manifest and explicitly reconciled protocol.
