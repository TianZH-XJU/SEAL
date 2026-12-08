# NP Planning/Status Audit — Phase III WP7 Kestrel

**Role**: NP (planning/status) · **Date**: 2026-12-09 · **Pin**: `4a9421d` (`phase-iii-wp6-wp7`)  
**Mode**: read-only; no GPU, no artifact/manifest edit. This report is the only write.

**Verdict: DOC FIX — no NP sign at `4a9421d`; apply 2.1–2.5, then sign. No rerun, no numeric/artifact change.**

## 1. Verified

- **E34**: graph **2.782× [2.748, 2.817]**, median **2.745× [2.704, 2.806]**, full-state **5/5**, gate candidate `SYSTEM_GATE_SUPPORTED`, manifest v1 **21/1/1**. Recomputed from `kestrel_confirmatory_50seed_20261209_034848.json`: 50 seeds, 200/200 arm rows pointer/finite/all-steps finite, 50/50 tokens + state chain + first-logit SHA, peak 1,658 MiB; cross-arm 2.468/2.626/1.064 matches §5. Gate fields (CI lower 2.748 > 1.2, health, protocol, full-state 5/5) match §6. WP0 434/434 + 24 bridge + 73 target-only; oracle 6.26e-7; WP3 full-state 5/5 also verify.
- **Manifest**: 21/21 canonical hashes and byte counts verify; confirmatory/gate raw hashes match `worktree_sha256`; quarantine/superseded match E34 §7.
- **E33**: the WP7 paragraph (`:507`) matches E34 on all reported values; it omits the manifest's 1 quarantined / 1 superseded counts (LOW parity, §2.6). The section boundary (`:511`) is stale (§2.1).
- **Indexing / paper**: `submission/README.md:119`, `submission/artifacts/TRACEABILITY_REPORT.md:180`, and `paper/ARTIFACT_DECLARATION.md:170-182` mark Phase III as not in the paper, give Kestrel as five-role pending, and forbid composition. `paper/main.tex` and `submission/paper/main.tex` are byte-identical and contain no `2.782`, `2.621`, WP7, or Phase III runtime claim; the Kestrel mentions are the pre-existing cross-model `CROSS_MODEL_REPLICATED` case study, unchanged at HEAD.
- **Boundary**: E34 §8 is correct: two same-family D=256 checkpoints; no composition with E4 4.774x, GDN-340M 2.621x, or Phase I 1.809x; Kestrel WP6 exploratory/pending; Direction C stopped.

## 2. Exact fixes

**2.1 HIGH — E33 boundary contradicts its own WP7 paragraph.**
`EXPERIMENT_LOG.md:511` says "GDN-340M only; no Kestrel/cross-model claim; ... Kestrel WP7 only after v6 five-role sign + a new Phase III red-line amendment." WP7 ran; `:507` reports it. Replace the whole line with:
> **Boundary**: Two same-family D=256 checkpoints (GDN-340M, Kestrel); no "all linear-attention models" claim; no paper change; no composition with E4 4.774x, GDN-340M 2.621x, or Phase I 1.809x. Next: Kestrel WP6 (L=128/512/1024) exploratory; Phase III red-line amendment + paper integration only after the Kestrel five-role review. Direction C STOPPED.

**2.2 MEDIUM — FINAL_STATUS says both WP6 and Kestrel WP7 are pending.**
`FINAL_STATUS.md:3`: replace "WP6 full L=512/1024 and Kestrel WP7 are pending. See `...E32...`." with:
> GDN-340M WP6 v2 full matrix (L=128/512/1024, N=16/64/128) is complete (exploratory). Kestrel WP7 WP0–WP5 is a gate candidate at **2.782x [2.748, 2.817]** (median 2.745x), full-state 5/5, five-role review pending; Kestrel WP6 pending. See `E32...` and `E34...`.

**2.3 MEDIUM — RESEARCH_STATUS has the same stale clause.**
`RESEARCH_STATUS.md:1`: replace "**No paper claim yet**: WP6 full L=512/1024 matrix and Kestrel WP7 are pending, and paper integration needs a Phase III red-line amendment." with:
> **No paper claim yet**: GDN-340M WP6 v2 full matrix is complete (exploratory); Kestrel WP7 WP0–WP5 is a gate candidate at **2.782x [2.748, 2.817]**, five-role review pending; Kestrel WP6 pending. Paper integration needs the Kestrel five-role sign and a Phase III red-line amendment.

**2.4 MEDIUM — Plan status and "immediate next action" are pre-WP0.**
`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:3`: replace with:
> **Status**: GDN-340M WP0–WP5 complete (v6, five-role SIGN), WP6 v2 full matrix complete (exploratory); Kestrel WP7 WP0–WP5 gate candidate 2.782x [2.748, 2.817], five-role review pending, Kestrel WP6 pending.
`...:330`: replace "**Immediate next action**: WP0–WP1 design review. Do not launch..." with:
> **Immediate next action**: Kestrel WP6 (L=128/512/1024) exploratory; then Phase III red-line amendment and paper integration only after the Kestrel five-role review. Do not rerun WP0–WP5.

**2.5 MEDIUM — Plain-language status and next steps are pre-WP0.**
`PHASE_III_CROSS_MODEL_PLAIN_LANGUAGE.md:5`: replace with:
> **状态**: GDN-340M WP0–WP5 已完成（v6，五角色 SIGN），WP6 v2 全矩阵已完成（探索性）；Kestrel WP7 WP0–WP5 为 gate candidate（2.782× [2.748, 2.817]），五角色评审待完成；Kestrel WP6 待做；未改 v1.9 论文。
`...:218-225`: replace the "下一步" body with:
> Kestrel WP6（L=128/512/1024）探索性；Kestrel 五角色评审通过后，再做 Phase III red-line amendment 与论文整合。GDN-340M / Kestrel 的 WP0–WP5 不再重跑。

**2.6 LOW — completeness, not contradictions.**
- `EXPERIMENT_LOG.md:495`: add "Kestrel WP7 WP0–WP5 gate candidate, five-role pending"; `:507` add "1 quarantined, 1 superseded"; `:509` add `E34_KESTREL_RUNTIME_EVIDENCE.md` and `phase_iii_kestrel_manifest_v1.json`.
- `submission/artifacts/ARTIFACT_DECLARATION.md` is still v1.9/`ccbac4e` with no Phase III section; add the paper copy's "Phase III Runtime Evidence (branch, not yet in paper)" note before License. Not a false claim: the submission README/TRACEABILITY already carry the branch status.
- `PHASE_III_KESTREL_PROTOCOL_DRAFT.md:3` still says "draft, not frozen, no Kestrel GPU run yet"; it is explicitly `superseded` in manifest v1. Leave it as the historical record; cite only `PHASE_III_KESTREL_PROTOCOL.md`.

## 3. Sign condition

No numeric/gate/manifest/paper change; the Kestrel gate remains a **candidate** pending the five-role chain. Apply 2.1–2.5 (2.6 for exact parity), no rerun; then NP can sign the WP7 status. Kestrel WP6 remains exploratory and is not a gate; the red-line amendment and paper integration wait for the Kestrel five-role sign.

---

## 4. Recheck at `91ea76f` — NP SIGN

**Pin**: `91ea76f`. `git diff --name-only 4a9421d..91ea76f` touches only the six status/planning docs, `submission/artifacts/ARTIFACT_DECLARATION.md`, and the two WP7 review files. No `triadic-gdn-inference/results/`, `scripts/`, `paper/main.tex`, `submission/paper/main.tex`, `PAPER_DRAFT.md`, or `PHASE_III_KESTREL_PROTOCOL.md` change.

**Verified**:
- E33 `:495/:507/:509/:511` now records Kestrel WP7 as a gate candidate (five-role pending), WP6 v2 as exploratory complete, E34 + the Kestrel manifest (21 entries; 1 quarantined, 1 superseded) in the artifact list, and a two-checkpoint boundary with no composition with E4 4.774x, GDN-340M 2.621x, or Phase I 1.809x. Next step is Kestrel WP6, then the red-line amendment + paper integration after the Kestrel review. No "no Kestrel claim" or "WP7 only after..." text remains in the current status/planning docs.
- `FINAL_STATUS.md:3`, `RESEARCH_STATUS.md:1`, `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:3/:330`, and `PHASE_III_CROSS_MODEL_PLAIN_LANGUAGE.md:5/:220` all state GDN-340M WP6 v2 complete (exploratory), Kestrel WP7 gate candidate 2.782x, five-role pending, Kestrel WP6 next. No "WP0–WP1 next action" or "Kestrel WP7 pending" text remains.
- `submission/artifacts/ARTIFACT_DECLARATION.md` now has a Phase III section with GDN-340M 2.621x and Kestrel 2.782x, with the section marked "not yet in paper"; no composition claim.
- Paper/evidence unchanged: `paper/main.tex` and `submission/paper/main.tex` are byte-identical and contain no `2.782`, `2.621`, WP7, or Phase III claim. The Kestrel manifest is still 21/1/1 and unchanged since `4a9421d`.

**Verdict: SIGN (NP) at `91ea76f`.** This signs planning/status consistency only. The Kestrel gate remains a **candidate** pending the five-role chain; Kestrel WP6 remains exploratory; no paper claim is authorized. No rerun or artifact change.

**Non-blocking wording note**: the no-composition sentence in `RESEARCH_STATUS.md:1`, `submission/README.md:119`, `submission/artifacts/TRACEABILITY_REPORT.md:180`, `paper/ARTIFACT_DECLARATION.md:182`, and the new submission artifact section names E4 4.774x and Phase I 1.809x but not GDN-340M 2.621x. E33/E34 carry the full prohibition; adding GDN-340M 2.621x is optional completeness, not a sign condition.
