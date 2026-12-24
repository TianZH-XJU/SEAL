# RM Final Sign — Phase III GDN-340M WP5 v4

**Role**: RM (red-line / topic-drift). **Date**: 2026-12-09.
**Pin**: HEAD `8a2bc4d69f1dd73bd34ec474106fdb0bf4f4bbc5` ("Phase III v4: defaults match protocol seeds; manifest refresh", 02:54:36 +08). **Baseline**: v1.9 `ba7ef97`.
**Mode**: read-only; no source, artifact, manifest, protocol, or signed report modified; no GPU run. Worktree dirty; sign is against committed HEAD only.

**Verdict**: **SIGN — no red-line issue at `8a2bc4d`.** Signed: the v4 measurement and the **v4b gate candidate** under the GDN-340M boundary. Not signed: a "pre-registered `SYSTEM_GATE_SUPPORTED`" label or any paper claim (F1/F2). All four checks pass.

| # | Check | Result | Basis |
|---|---|---|---|
| 1 | Order closed | **PASS** | v4 run starts **02:37:46**, after oracle state/conv 02:10:55→**02:11:18**, isolation 02:09:49→**02:10:43**, 200-step stress 01:59:06→**01:59:29**, full-state v2 02:08:47→**02:09:33**; protocol frozen 02:37:24, sidecar `frozen_utc=2026-12-08T18:37:34Z`; run 12 s later on fresh seeds. |
| 2 | Gate v4b condition 4/health | **PASS (candidate)** | `gdn340m_gate_v4b_20261209_024432.json`: `health_gate=true`, `n_seeds=50`, CI lower 2.801>1.2, correctness/full-state/exit-0/ckpt-SHA checks; **200/200** arm rows `pointer_stable`, `logits_finite`, `all_steps_finite`. Seeds exactly **20265802–51**; full-state **20265902–06**. Non-b v4 gate `INCONCLUSIVE`, quarantined. |
| 3 | Quarantine / candidate labels | **PASS with text defects** | Manifest v3: **27/27** canonical + **11/11** quarantine (v1×3, v2×3, v3, v4 non-b, pilot, 2 pre-fix). E32:4 and E33:495 say "v4 gate candidate; five-role review pending"; paper unchanged since `ba7ef97`. But E32 §3/§4 still say "Full-state v2"/"WP5 v2" over v4 seeds, peak 1,656 vs **1,658**, §8 2.929 vs **2.849**; E33 says **10** quarantined vs 11 (F2). |
| 4 | Scope | **PASS** | `2.848507290086187 [2.801066521301442, 2.9012468150167217]` recomputed exactly from the 50 per-seed ratios (10k bootstrap, seed 20261205); GDN-340M H=4/D=256/E=1/C=3072, 24 layers, conv4, 16 tokens, aligned 127+1; no E4 4.774×/Phase I 1.809× composition; no Kestrel/cross-model. |

## Findings (non-blocking; mandatory before paper)

**F1 (MEDIUM, gate provenance).** The frozen v4 sidecar binds `gate_sha256=8f3c22d5…`, the CRLF hash of the 77d8a29 gate script. That script on the v4 data returns `health_gate=false` / `INCONCLUSIVE`, because the v4 JSON has no `n_seeds_completed`. The supported v4b gate was produced at 02:45:46 by `ccbaf3cb…` (manifest-pinned), 2 s after the script was patched to fall back to `n_seeds = len(results)`. This is a false-negative correction — rule, seeds and thresholds unchanged, and the health evidence was already in the 200 rows — but it is **post-freeze**, and the gate JSON records no script hash. Before "pre-registered" wording: issue a **new** v4b sidecar recording `8f3c22d5 → ccbaf3cb`, the frozen `INCONCLUSIVE`, and the `n_seeds` fix. Do **not** commit the current in-place edit of the frozen v4 sidecar.

**F2 (LOW, status text).** E32/E33 stale labels/counts above; text-only, no rerun. Fix `WP5 v2→v4`, `Full-state v2→v4`, `1,656→1,658`, `2.929→2.849`, `10→11`.

**F3 (LOW, reproduction).** v4 JSON lacks `n_seeds_completed`/`argv`; the gate derives 50 from `len(results)`. 8a2bc4d fixes the default seeds, but the refreshed manifest pins post-run script hashes; run-time hashes `0805bef5`/`ddc08097` remain only in the sidecar. Add an `argv`/`n_seeds_completed` sidecar. *Order nuance:* full-state v4 (02:44:32) is post-run; the pre-timing full-state precondition was v2 (02:08:47), same code except default seeds.

## Scope of this sign

- Signed: GDN-340M v4 measurement `2.8485× [2.8011, 2.9012]`, 50/50 correctness, 5/5 full-state exact, v4b gate **candidate**.
- Not signed: "pre-registered `SYSTEM_GATE_SUPPORTED`" (F1), paper text, WP6/Kestrel/generalization, any composition. WP3 C0–C5 remains partial (C1 N/A, C2 logits-only); WP6 exploratory.
- RM/red-line component only. CA's v4 sign was withheld at `0697119` on the stale seed defaults (fixed here; one-line re-sign needed); EA's v4 SIGN is an uncommitted appendix; DA v4 is CONDITIONAL PASS at `0697119`. This does not substitute for their v4 signs at `8a2bc4d`.

## Worktree note (outside the pin)

Uncommitted: E32/E33 fixes, the in-place sidecar edit, and a **v5 harness** (`four_arm.py` static input for all arms, 6 warmups, conventional median, `n_seeds_completed`; `full_state.py` default `20266302–06`). A v5 smoke (02:57:32) and a 0-byte v5 confirmatory log (02:58:01) appeared after the pin. None is audited or signed here; v5 must not reuse v4 seeds `20265802–51`/`20265902–06` or blend into v4 claims.

**Forbidden until F1 closes:** "pre-registered/system gate signed", "2.849× on top of 4.774×/1.809×", "WP0–WP5 complete", "paper-ready".

*RM: read-only; this is the only file written.*
