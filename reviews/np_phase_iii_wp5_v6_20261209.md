# NP Planning/Status Audit — Phase III GDN-340M WP5 v6

**Role**: NP (planning/status) · **Date**: 2026-12-09 · **Pin**: `6d40ee3`  
**Mode**: read-only; no GPU rerun, no artifact/manifest edit. This report is the only write.

**Verdict: DOC FIX — no NP sign until the text edits in §3; no rerun and no numeric/artifact change.**  
The v6 status text is numerically correct. The planning carry-forward is stale: the new Kestrel draft points WP7 at the quarantined v5 gate, and E32/E33 do not record the remaining WP6 matrix or the red-line precondition for Kestrel.

## 1. Verified

- **E32/E33 v6 numbers**: graph **2.621× [2.594, 2.650]**, median **2.605× [2.564, 2.641]**, full-state **5/5**, gate **`SYSTEM_GATE_SUPPORTED`**, manifest v4 **29 entries / 16 quarantined / 12 superseded**. E33 matches E32; neither contains `2.849`, `2.929`, `25 entries`, `27 entries`, or `11 quarantined`.
- **Manifest v4**: 29/29 current entries verify at HEAD under the builder's `_canon` (BOM-aware UTF-8/UTF-16LE, LF-normalized); quarantine 16, superseded 12. Gate v6 protocol SHA matches `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V6.md`; `health_gate`, `correctness_gate`, `full_state_gate` all true; full-state summary `n_seeds=5`, `n_pass=5`, `all_pass=true`.
- **Quarantine**: v1–v5 artifacts are all in the 16-entry quarantine; the v5 reason is explicitly `concurrent-load contamination` (manifest and E32 §7). v5 confirmatory is not gate-bearing.
- **Claims**: E32 §8 and E33 boundary make no Kestrel/cross-model runtime claim; WP6 is labeled exploratory; Direction C stopped. `paper/main.tex` and `submission/paper/main.tex` contain no Phase III/2.621/WP5/WP6 claim and were not touched in `6d40ee3`; their only Kestrel text is the pre-existing Phase II cross-model case study.

## 2. Finding (MEDIUM, planning only)

`PHASE_III_KESTREL_PROTOCOL_DRAFT.md:24` says the Kestrel gate is **“identical to GDN-340M v5”**, and `:48` repeats “identical to GDN v5.” At HEAD the gate-bearing protocol is **v6**, which specifically added the fail-closed full-state count; v5 is quarantined. The draft's condition 3 (`:30`) also omits `n_seeds=5`, `n_pass=5`, `all_pass=true`. Freezing WP7 from this draft would reproduce the v5 gate weakness.

The draft boundary (`:40`) requires only the Kestrel five-role review, not the Phase III red-line amendment. E33 (`:505`, `:509`) gives the L=128/N-grid WP6 numbers without stating that the full L=512/1024 matrix remains, and does not record the WP7 precondition. E32 (`:105`) says “five-role review and a separate paper integration” but omits the amendment.

This is text/planning only; no v6 number, gate, manifest, or artifact changes.

## 3. Exact fixes (no rerun)

1. `PHASE_III_KESTREL_PROTOCOL_DRAFT.md:24` — `identical to GDN-340M v5` → **`identical to GDN-340M v6`**.
2. `PHASE_III_KESTREL_PROTOCOL_DRAFT.md:30` — append to condition 3: **`(n_seeds=5, n_pass=5, all_pass=true)`**.
3. `PHASE_III_KESTREL_PROTOCOL_DRAFT.md:48` — `identical to GDN v5` → **`identical to GDN v6`**; at `:40` add: **“No WP7 run or paper claim before the GDN-340M v6 five-role sign and a new Phase III red-line amendment.”**
4. `EXPERIMENT_LOG.md:505` — append: **“Single seed, L=128/N-grid only; full L=512/1024 matrix pending.”** At `:509` add: **“Next: WP6 full L=512/1024 matrix; Kestrel WP7 only after v6 five-role sign + a new Phase III red-line amendment.”** At `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md:105`, replace “five-role review and a separate paper integration” with **“five-role review, a new Phase III red-line amendment, and a separate paper integration.”**

Reason: v6's gate fix over v5 is the fail-closed full-state count; Kestrel must inherit v6, not v5. The red-line amendment is required because `PAPER_DRAFT.md` red line #8 currently admits only the E28/E29 Phase II numbers.

## 4. Scope

No numeric or artifact change; v6 remains a gate **candidate** pending five-role review. This is not a technical gate sign. Apply the four text edits and NP can sign the status without re-auditing the numbers.
