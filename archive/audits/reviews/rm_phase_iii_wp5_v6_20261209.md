# RM Red-Line / Pre-Registration Audit — Phase III GDN-340M WP5 v6

**Role**: RM (red-line / topic-drift) · **Date**: 2026-12-09 · **HEAD**: `6d40ee3d6aa37d33b5b9cea3a36b3100ed556a15`
**Scope**: v6 protocol freeze, confirmatory/full-state/gate, manifest v4, E32/E33.
**Read-only**: no source, artifact, manifest, or signed report modified; no GPU run; only this report written.

**Verdict: SIGN (RM).** The v6 gate candidate at `6d40ee3` is pre-registered, frozen before the run, fail-closed on the pre-registered fields, and red-line-clean in its stated scope. This signs the **candidate/measurement only**: CA/EA/DA/NP v6 signatures are not in the committed record at `6d40ee3`, and a Phase III paper red-line amendment remains pending (E28 currently scopes the paper runtime gate to the E4 383M checkpoint).

## Five Checks

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | v6 frozen before run; script hashes match HEAD; no post-freeze edits | **PASS** | Sidecar `frozen_utc=2026-12-08T19:06:45.227Z` (=03:06:45 +08), commit `056b622` at 03:06:45; run id 03:06:55, JSON written 03:12:35 after 335.97 s (start ≈03:06:59). HEAD hashes: protocol `dc2d52ef…`, four_arm `74fb2181…`, full_state `4ca1d792…`, gate `00ded177…`, arena `1a4e644a…` — all match the sidecar. `git log` last touches these scripts at `056b622`; `git diff 056b622..HEAD` is empty for all three. |
| 2 | Gate v6 is the frozen gate, not post-hoc; full-state count fail-closed; health true | **PASS** | Freeze diff adds `n_seeds==5 && n_pass==5` to the full-state gate and bumps schema to v6 **before** the run. `gdn340m_gate_v6_20261209_031444.json`: schema v6, `full_state.seeds=20266902–06`, summary 5/5, `health_gate=true`, protocol fields 16/6/static/aligned/1,2,4,8,16/50, `ckpt_sha_match=true`, verdict supported. Its confirmatory/full-state SHA fields match the raw files. |
| 3 | v1–v5 quarantine; v5 contamination disclosed; v6 quiet run | **PASS** | Manifest v4: 29 current / **16 quarantined** / 12 superseded; quarantine includes v5 confirmatory (“v5 concurrent-load contamination”), v5 harness smoke, v4b gate, and v1–v4 artifacts; no v5 gate exists. v5 baseline outliers 52.4/55.0/75.1 ms vs 25–30 ms normal; v5 geo 2.873 [2.736, 3.052] vs v6 2.621 [2.594, 2.650]. Quiet-run evidence: the five v4/v5 role reports were last written by 03:03:33; v6 ran 03:06:55–03:12:35; only v6 outputs were written in that window; graph 9.89–9.97 ms and baseline 24.48–28.44 ms show no v5-style inflation. The committed E32 was written at 03:16:08, after the run. |
| 4 | Scope and red lines | **PASS** | GDN-340M H=4/D=256/E=1/C=3072, 24 layers, conv4, batch=1; 16 decode tokens; **2.621x [2.594, 2.650]**, median 2.605x [2.564, 2.641]. No Kestrel/cross-model claim; no composition with E4 4.774x or Phase I 1.809x; `paper/main.tex`, `submission/paper/main.tex`, and `PAPER_DRAFT.md` unchanged since `ccbac4e`; Direction C STOPPED. |
| 5 | E32/E33 label v6 as gate candidate, not a paper claim | **PASS** | E32 status: “WP5 v6 gate candidate; five-role review pending; v1–v5 quarantined”; E32 §8: “Paper claim requires five-role review and a separate paper integration.” E33 status: “v6 gate candidate `SYSTEM_GATE_SUPPORTED`; … five-role review in progress.” No paper text or paper number was changed. |

## Independently Recomputed

- Checkpoint `57845cde…e41551`, 1,598,174,184 B.
- Confirmatory 50 seeds `20266802–51`: 50/50 graph-vs-fused_conv tokens/state-chain/first-logit SHA; 200/200 arm rows pointer-stable, logits-finite, all-steps-finite; `pass=true`, `exit_code=0`, peak 1,658 MiB.
- Geometric mean `2.621092089657426`, 95% bootstrap CI `[2.59383678049898, 2.6504373805719927]` reproduced exactly (10k, seed 20261205); median `2.604731… [2.564496…, 2.641127…]` exact.
- Full-state 5 seeds `20266902–06`: steps 1/2/4/8/16, 24 layers, all logits/S/C SHA equal, max rel-L2 0.0, tokens 5/5.
- Gate artifact raw SHA `59309a…` (manifest canonical `ed3bb8…`); confirmatory `c8456d…`; full-state `f03de5…`; manifest v4 v6 entries match hash and byte count.

## Low Notes (Non-Blocking)

- The gate artifact does not record its own script SHA; the sidecar and manifest v4 do (`00ded177…`). Add it at the next schema change.
- At the audited `6d40ee3`, `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md` was not indexed in `submission/README.md`, `ARTIFACT_DECLARATION.md`, or `TRACEABILITY_REPORT.md`; concurrent `0898e15` adds those indexes, closing this note (not re-audited here).
- At the audited `6d40ee3`, E33 line 503 repeated `SYSTEM_GATE_SUPPORTED` without the word “candidate”; concurrent `0898e15` adds “gate candidate”, closing this note (not re-audited here).
- The gate reads the precomputed `correctness_gate`/`full_state` summary rather than recomputing per-seed; the raw artifacts were independently recomputed here, so this is a robustness note, not a data defect.
- Quiet-run evidence is timestamp/timing-based; there is no separate GPU telemetry/monitor artifact.
- At the audited `6d40ee3`, `PHASE_III_KESTREL_PROTOCOL_DRAFT.md:24` said the gate was “identical to GDN-340M v5”; concurrent `9c75778` updates it to v6, closing this note (not re-audited here).

## Sign-Off

**RM SIGN** for the v6 **gate candidate** at `6d40ee3`. No HIGH/MEDIUM red-line or pre-registration defect. This is not a paper authorization and not a five-role closure: CA/EA/DA/NP v6 signatures are not in the committed record at `6d40ee3`; any paper integration needs a Phase III red-line amendment (red line #8 admits no new numbers beyond T6–T9/E28–E29, and E28 scopes the runtime gate to E4 383M); and the no-composition, no-Kestrel, and Direction-C-stopped boundaries remain in force.

*Worktree note: concurrent CA/DA/NP v6 reports and E32/E33 text edits appeared during/after this audit, and HEAD advanced to `0898e15`; this sign is pinned to the audited commit `6d40ee3`, and those concurrent edits are outside this verdict.*
