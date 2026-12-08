# NP Final Audit — Phase III E35 Paper Integration

**Role**: NP (planning/status) · **Date**: 2026-12-09 · **Pin**: `1976c44` (`main`)  
**Mode**: read-only; no GPU, no artifact/manifest edit. This report is the only write.

**Verdict: DOC FIX — no NP sign at `1976c44`; apply §2–§3, then recheck. No rerun, no numeric/artifact change.**

## 1. Verified

- **PDF**: `submission/paper/main.pdf` = **7 pages, 158,674 B, SHA256 `5A860D0CFEF95D07898436B15A9BAD27878ADE58355BE4C6CDFF9791EBCD9C25`**. `paper/main.tex` and `submission/paper/main.tex` are byte-identical.
- **E35**: the amendment is in `PAPER_DRAFT.md:7`; no `reviews/*e35*` files, so E35 is correctly pending. The paper draft places Phase III under E35; no document labels E35 as signed.
- **Numbers**: the paper's abstract/T9/conclusion match E32/E34: GDN-340M 2.621× [2.594, 2.650], median 2.605× [2.564, 2.641]; Kestrel 2.782× [2.748, 2.817], median 2.745× [2.704, 2.806]; 50/50 correctness, full-state 5/5, separate/no pooling, WP6 prefill caveat. No composition.
- **WP7**: Kestrel WP7 is **five-role SIGN** at `a6282f5` (CA/EA/DA/RM/NP). `RESEARCH_STATUS.md:1` is correct; the paper's “each five-role signed” is true for the two checkpoint results.
- **No evidence change**: `git diff 91ea76f..1976c44` contains no `triadic-gdn-inference/results/`, manifest, script, or protocol change. Kestrel WP6 remains exploratory/pending; Direction C stopped.

## 2. Blocking status contradictions

### 2.1 “Not in paper” headings/sentence (item 3)

- `submission/README.md:117` — `## Phase III Branch (not in paper yet)` → `## Phase III Branch (E35 paper draft; five-role pending)`.
- `submission/artifacts/TRACEABILITY_REPORT.md:178` — `## Phase III GDN-340M (not a paper claim yet)` → `## Phase III GDN-340M + Kestrel (E35 draft; five-role pending)`.
- `submission/artifacts/TRACEABILITY_REPORT.md:180` — `**No Phase III number appears in \`main.tex\`.**` → `**Phase III numbers appear in the \`main.tex\` draft under E35; the E35 five-role sign is pending.**` Remove the later duplicate “Both numbers now appear…”, which repeats the new sentence.
- `paper/ARTIFACT_DECLARATION.md:170` — `## 7. Phase III Runtime Evidence (branch, not yet in paper)` → `## 7. Phase III Runtime Evidence (E35 paper draft; five-role pending)`.
- `submission/artifacts/ARTIFACT_DECLARATION.md:212` — `## Phase III Runtime Evidence (branch, not yet in paper)` → `## Phase III Runtime Evidence (E35 paper draft; five-role pending)`.

### 2.2 Kestrel WP7 still labeled pending (item 2)

WP7 is five-role SIGN. Replace `five-role pending` / `five-role review pending` with `five-role SIGN (CA/EA/DA/RM/NP)` at:

`submission/README.md:119`; `FINAL_STATUS.md:3`; `submission/artifacts/TRACEABILITY_REPORT.md:180`; `paper/ARTIFACT_DECLARATION.md:182`; `submission/artifacts/ARTIFACT_DECLARATION.md:219`; `EXPERIMENT_LOG.md:495`; `EXPERIMENT_LOG.md:507` (“Five-role review pending; no paper claim.” → “Five-role SIGN (CA/EA/DA/RM/NP); E35 paper draft pending review.”); `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md:107`; `submission/artifacts/E34_KESTREL_RUNTIME_EVIDENCE.md:4`; `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:3`; `PHASE_III_CROSS_MODEL_PLAIN_LANGUAGE.md:5` (`五角色评审待完成` → `五角色 SIGN（CA/EA/DA/RM/NP）；E35 论文草案评审待完成`).

`RESEARCH_STATUS.md:1` is already correct and should not be changed.

### 2.3 “Paper integration pending amendment” stale (item 3)

- `EXPERIMENT_LOG.md:511` — replace the next-step clause with: `Next: E35 five-role review; Kestrel WP6 (L=128/512/1024) exploratory; final paper integration only after E35 sign.`
- `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md:4` — `paper integration pending red-line amendment` → `E35 paper-integration draft pending five-role review`.
- `submission/artifacts/E34_KESTREL_RUNTIME_EVIDENCE.md:89` — replace with: `Kestrel WP7 is five-role SIGN; the Phase III paper claim remains inactive until the E35 five-role sign.`
- `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:330` — replace the sentence with: `E35 five-role review; Kestrel WP6 exploratory; final paper integration only after E35 sign.`
- `PHASE_III_CROSS_MODEL_PLAIN_LANGUAGE.md:220` — replace with: `E35 五角色评审；Kestrel WP6 探索性；E35 签署后再做最终论文整合。`

Numeric consistency across E33/E32/E34 is PASS; the status text above is the failure.

## 3. Version / PDF metadata (item 2)

- `submission/README.md:5` still says `Final PDF 6 pages, 157,088 B, SHA 14552EA4...` while the current PDF is 7 pages/158,674 B/`5A860D0C...`. Label it `v1.9 submitted PDF:` and add a Version History entry: `E35 draft (2026-12-09): Phase III integrated; 7 pages, 158,674 B, SHA 5A860D0C...; five-role pending.`
- `FINAL_STATUS.md:8` still says `Final PDF: 6 pages...`; change to `v1.9 submitted PDF: 6 pages...` (line 3 already carries the E35 draft 7-page metadata).
- `paper/ARTIFACT_DECLARATION.md:3` header is `v1.2/66bbdb0`; `submission/artifacts/ARTIFACT_DECLARATION.md:3` is `v1.9/ccbac4e`. Update the paper header to `v1.9 + E35 draft` (or label the Phase III section as an E35 addendum). `submission/artifacts/TRACEABILITY_REPORT.md:4` still pins `Current HEAD: ccbac4e`; label the Phase III section as an E35 addendum at `1976c44` or update the header.

## 4. E35 content check (paper, not status)

- `paper/main.tex:187` / `submission/paper/main.tex:187`: the Phase III T9 bullet omits **`batch=1`** and **`FP32 adapter contract`**, both required by E35 condition (iv) in `PAPER_DRAFT.md:7`. Add them after `RTX 3050 Ti 4GB` (or in the Phase III limitations sentence) before E35 sign. This changes the PDF; recompile and update the 7-page/158,674/SHA metadata.
- `PAPER_DRAFT.md:5` still says `P6 gate pending sign-off`, and `:115` says P6 is `pending five-role sign-off and not asserted in this draft`; P6 is five-role SIGN and is asserted in T9. Change to `P6 gate five-role SIGN; E35 pending` and `P6 ... five-role SIGN and reported in T9`; add E32/E34/E35 to the traceable-artifact list. This is pre-existing but contradicts the paper.

## 5. Sign condition

Apply 2.1–2.3 and §3, then recheck; no rerun or numeric/artifact change. §4 is a paper-text/PDF condition — confirm with RM/DA and recompile if applied. E35 remains pending, Kestrel WP6 exploratory, Direction C stopped.
