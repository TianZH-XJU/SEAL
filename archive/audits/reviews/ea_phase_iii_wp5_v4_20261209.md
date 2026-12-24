# EA Final Sign — Phase III GDN-340M WP5 v4

**Role**: EA (experiment auditor) · **Date**: 2026-12-09 · **Pin**: `8a2bc4d69f1dd73bd34ec474106fdb0bf4f4bbc5` · **Live HEAD during audit**: `b4688cc` (v5 freeze; outside this report). **Mode**: read-only; no source, artifact, protocol, manifest or signed report modified; only this report written.

**Verdict**: **SIGN WITHHELD — 1 exact blocker (B1), provenance/freeze hygiene.** The five requested substantive checks pass; the committed manifest v3 does not verify at the pinned HEAD.

## Requested checks

| # | Check | Result |
|---|---|---|
| 1 | Order / freeze / seeds | **PASS** — oracle state/conv `02:11:18`, isolation `02:10:43`, 200-step stress `01:59:29`, full-state v2 `02:09:33`; protocol freeze `18:37:34.7428668Z` (`02:37:34`), v4 run `02:37:46`. Seeds exactly `20265802–20265851`; full-state exactly `20265902–20265906`. |
| 2 | Confirmatory v4 | **PASS** — 50 seeds; GM **2.848507290086187**, CI **[2.801066521301442, 2.9012468150167217]**; fused_conv 1.1324957; fused 1.0426089; 50/50 tokens/state-chain/first-logit SHA; 3 warmups; 16 tokens; 200/200 `all_steps_finite` and `pointer_stable`; `pass=true`, `exit_code=0`. |
| 3 | Full-state v4 | **PASS** — 5/5 seeds; steps 1/2/4/8/16; 24 layers; 1,200/1,200 S/C rows exact, max rel-L2 0.0; tokens 5/5; `exit_code=0`. |
| 4 | Gate v4b | **PASS for v4b** — `health_gate=true`, `correctness_gate=true`, `full_state_gate=true`, `n_seeds=50`, ckpt match, CI lower 2.801 > 1.2; reproduced bit-identically from the pinned gate/artifacts (exit 0). Frozen v4 gate was `INCONCLUSIVE` (`health_gate=false`, `n_seeds=null`) because the artifact lacks `n_seeds_completed`; v4b is a **post-hoc false-negative correction** (no threshold/seed/metric change), and the non-b gate is quarantined. |
| 5 | Quarantine / claims | **PASS** — manifest has 27 entries and 11 quarantined (v1/v2/v3/pilot/non-b v4 gate); paper, `submission/paper/`, `PAPER_DRAFT.md` unchanged (`git diff ba7ef97..8a2bc4d` empty); no 2.849 paper claim. |

## Exact blocker

**B1 — manifest v3 pins an in-place edit of the frozen v4 sidecar.** `phase_iii_gdn340m_manifest_v3.json` pins `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V4.md.sha256` as `44e725778886b69706e851763e9bcad6f4825f9a3da402b126447ed8b0154b82` / 610 B canonical LF (619 B worktree). At `8a2bc4d`, the committed sidecar is `2ff7f203d300663525d433d6dbe5ebdaaf302085118ac3b56de966c5365f97d2` / 434 B (435 B worktree); the pinned 610-B content exists only as an uncommitted in-place edit. Recomputing all 27 entries from `git show 8a2bc4d:` gives **26/27**.

**Fix** (do **not** commit the in-place edit — RM F1): restore the frozen 434-B sidecar; create a new `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V4B.md.sha256` recording `gate_sha256_at_freeze=8f3c22…`, `gate_sha256_v4b=ccbaf3…`, the frozen `INCONCLUSIVE`, and the `n_seeds` false-negative fix; rebuild `phase_iii_gdn340m_manifest_v3.json` and its provenance at the pinned commit; re-verify every entry (the frozen v4 sidecar must be the 434-B blob; the new v4b sidecar becomes its own entry). No rerun or numeric re-audit is required.

## Non-blocking / chain status

- **RM** has signed the v4 measurement and the **v4b gate candidate** at `8a2bc4d`; F1 (new v4b sidecar) and F2 (E32/E33 text) remain. Do not use “pre-registered `SYSTEM_GATE_SUPPORTED`”.
- **CA** B1 (stale defaults) is closed at `8a2bc4d`; CA B2 is the same sidecar mismatch as B1 here, so CA also withholds until it is fixed. **DA** PASS; **NP** status SIGN. Five-role closure remains open on B1/B2.
- Disclose the 2/50 baseline-vs-fused token divergence (`20265807`, `20265840`); graph == fused_conv is exact 50/50. Excluding those two seeds, GM = 2.834033; the gate is unaffected.
- Live HEAD `b4688cc` is a **v5** freeze (fairness-fixed harness, 6 warmups, new defaults). It changes the harness hashes and the v4 manifest does not reproduce there (CA: 23/27). Do not attach a v4 sign to `b4688cc`; v5 is outside this report.

## Overall

The v4 experiment is clean: ordering, protocol freeze, seeds, exact numbers, full-state, 200/200 finite/pointer, quarantine and claim boundary all pass. The sole blocker is the manifest/sidecar freeze hygiene at `8a2bc4d`; apply the new-v4b-sidecar fix at a pinned commit and this converts to **EA SIGN** without re-running.

*EA audit read-only. Only this report was written.*
