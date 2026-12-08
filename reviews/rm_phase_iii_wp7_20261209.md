# RM Red-Line / Pre-Registration Audit — Phase III WP7 Kestrel

**Role**: RM (red-line / topic-drift) · **Date**: 2026-12-09 · **Pin**: `4a9421d4ff4df74887760c8261f3181bc2427186`
**Scope**: Kestrel WP7 protocol freeze (`e8c4fc0`), WP0–WP5 artifacts, gate, manifest v1, E34/E33/index updates.
**Read-only**: no source, artifact, manifest, or signed report modified; no GPU run; only this report written.

**Verdict: SIGN (RM).** The Kestrel WP7 gate candidate at `4a9421d` is pre-registered, frozen before the run, fail-closed on the v6 fields, and red-line-clean in its stated scope. I find no HIGH/MEDIUM red-line or pre-registration defect. This signs the **measurement/candidate only**: five-role review is not complete at the pin, and paper integration needs a Phase III red-line amendment because E28 still scopes the paper runtime gate to E4 383M.

## Six Checks

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Protocol frozen before run; gate frozen; full-state fail-closed | **PASS** | `PHASE_III_KESTREL_PROTOCOL.md` mtime 03:48:29 +08, freeze sidecar 03:48:35 (`frozen_utc=2026-12-08T19:48:35.895Z`), WP5 log created 03:48:49, JSON written 03:54:48; commit `e8c4fc0` 03:48:36. `p8_gdn340m_gate.py` raw SHA `d465a801…` (5,492 B) matches the Kestrel sidecar and is byte-identical to the GDN v6 commit `056b622`; no Kestrel-specific branch or threshold. `p8_gdn340m_gate.py:60-61` requires `all_pass AND n_seeds==5 AND n_pass==5`. |
| 2 | Scope: independent Kestrel checkpoint, 2.782x, 16 tokens, no GDN reuse | **PASS** | ckpt `9a4ef958…` (1,467,099,456 B), `tie_word_embeddings=true`, 434/434 mapped + TIED_COPY; 50 seeds `20266402-51`, `n_tokens=16`; graph **2.7815637592650497 [2.7481614342654006, 2.8172904501393767]**, median 2.744660 [2.703641, 2.806248]; full-state 5 seeds `20266502-06`, 5/5, rel-L2 0.0. GDN v6 seeds `20266802-51`/`20266902-06` are disjoint; Kestrel initial state `11f828dc…` vs GDN `9e40d162…`; own ckpt SHA. |
| 3 | No composition, no “all linear-attention”, paper untouched | **PASS** | E34 §8 explicitly forbids composing 2.782x with E4 4.774x, GDN-340M 2.621x, and Phase I 1.809x; the protocol boundary restricts scope to the two same-family D=256 checkpoints; no text claims all linear-attention models. `paper/main.tex`, `submission/paper/main.tex`, and `PAPER_DRAFT.md` were unchanged in `e8c4fc0`/`4a9421d`; no 2.782/2.621/Phase III text in either `main.tex`; only the pre-existing Kestrel T7c cross-model case study. `paper/ARTIFACT_DECLARATION.md` adds a branch-not-paper note, not a paper claim. |
| 4 | Five-role pending; paper integration needs amendment | **PASS** | At the pin, E34 header says “five-role review pending”; no Kestrel WP7 review is in the committed record; E34:89 and the submission README/traceability say paper integration waits for the Phase III red-line amendment; `PAPER_DRAFT.md:6` E28 scope remains E4 383M. Concurrent `91ea76f` (outside the pin) is docs/reviews-only and adds no results/manifest/paper change. |
| 5 | WP6 exploratory/pending; Direction C stopped | **PASS** | E34 §8: Kestrel WP6 (L=128/512/1024) is exploratory and pending; protocol §WP6 same; no Kestrel WP6 artifacts. Direction C / INT8 is stopped in E34, E32, and the protocol. |
| 6 | Manifest v1: 21 entries, 1 quarantine, 1 superseded | **PASS** | `phase_iii_kestrel_manifest_v1.json`: `n_entries=21`; all 21 canonical hashes/byte counts and 16 raw `worktree_sha256` fields verify. `quarantine` contains only `kestrel_wp0_geometry_20261209_034352.json` (first WP0 run used the GDN untied pass condition); `superseded` contains only `PHASE_III_KESTREL_PROTOCOL_DRAFT.md`. |

## Independently Recomputed

- Preconditions: WP0 pass (geometry 24/4/1/256/3072/conv4, 434/434 + TIED_COPY); WP1 oracle max logits rel-L2 `6.26e-7`, four-arm initial state `11f828dc…`; WP2 smoke and WP3 200-step stress/isolation pass; WP3 full-state 5/5, rel-L2 0.
- Checkpoint/config/tokenizer: `9a4ef958…`, `69958e38…`, `a2699839…`; own SHA and Kestrel geometry verified.
- Confirmatory: 50/50 graph-vs-fused_conv tokens, 17-hash state chain, first-logit SHA; 200/200 arm rows pointer-stable/finite/all-steps finite; `pass=true`, exit 0, peak 1,658 MiB.
- Gate artifact `kestrel_gate_20261209_035626.json` raw `c5690a5a…` (manifest canonical `7bcad7c0…`): `SYSTEM_GATE_SUPPORTED`; correctness/full-state/health true; protocol fields 16/6/static/aligned/[1,2,4,8,16]/50; `ckpt_sha_match=true`.
- Full-state WP5 `1bd93ff7…`: 5 seeds, steps 1/2/4/8/16, full logits + 24-layer S/conv_hist, max rel-L2 0.0; gate summary `n_seeds=5`, `n_pass=5`, `all_pass=true`.

## Low Notes (Non-Blocking)

- **Status text at the pin.** `EXPERIMENT_LOG.md:511` still says “GDN-340M only; no Kestrel/cross-model claim” and “Kestrel WP7 only after v6 five-role sign + a new Phase III red-line amendment” while `:507` reports WP7. The frozen Kestrel protocol authorizes the run and bars only a paper claim before the amendment; `91ea76f` replaces that stale boundary. This is a status/plan defect (NP-owned), not a red-line claim.
- **Gate hash line endings.** The GDN v6 sidecar records `00ded177…` (CRLF+BOM, 5,595 B); the Kestrel sidecar records `d465a801…` (LF+BOM, 5,492 B). Both are the same gate content, and the Kestrel sidecar matches the worktree. No relaxation; the gate artifact does not record its own script SHA.
- **Correctness disclosure.** E34’s “50/50” is graph-vs-fused_conv and is exact; graph-vs-baseline generated tokens are 49/50 (seed 20266448, step 2), because baseline two-pass diverges while graph matches fused_conv. The pre-registered gate condition is graph-vs-conv and is met; disclose the baseline divergence if this number enters the paper.

## Sign-Off

**RM SIGN** for the Kestrel WP7 **gate candidate** at `4a9421d`. No HIGH/MEDIUM red-line or pre-registration defect. This is not a paper authorization and not a five-role closure at the pin: CA/EA/DA/NP signatures were not yet in the committed record, and a Phase III red-line amendment remains required. No composition with E4 4.774x, GDN-340M 2.621x, or Phase I 1.809x is permitted; no “all linear-attention” claim; Kestrel WP6 remains exploratory; Direction C is stopped.
