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

---

## 6. Re-pin at `4a7f699` — paper fix closed; DOC FIX remains

**Pin**: `4a7f699`. Current PDF: **7 pages, 158,712 B, SHA256 `2018CDDD9FDC52700C33B5631B61B6D4FA8A9C185EEB0530EACC4F12C7238655`**; this supersedes §1's 158,674 B/`5A860D0C...`. `paper/main.tex` and `submission/paper/main.tex` are identical. T9 now states `batch=1, FP32 adapter contract`; post-T9 says `exploratory GDN-340M WP6`; E35 conditions (iv)/(viii) are closed. Kestrel WP7 five-role SIGN now appears in the README/FINAL/ARTIFACT/TRACEABILITY/E33/E32/E34 status lines; `RESEARCH_STATUS.md:1` was already correct.

**Remaining exact fixes**:

1. **HIGH — false E35 sign label (regression).** `paper/ARTIFACT_DECLARATION.md:182` and `submission/artifacts/ARTIFACT_DECLARATION.md:221` say `E35 (five-role SIGN (CA/EA/DA/RM/NP))`. E35 is pending; this labels the Phase III paper claim active before E35 sign. Replace with `E35 (five-role review pending)`. Leave the preceding Kestrel WP7 `five-role SIGN` clause/row unchanged.
2. **“Not in paper” headings still stale.** `submission/README.md:117`, `submission/artifacts/TRACEABILITY_REPORT.md:178`, `paper/ARTIFACT_DECLARATION.md:170`, `submission/artifacts/ARTIFACT_DECLARATION.md:212` — apply the §2.1 replacements. The `TRACEABILITY_REPORT.md:180` body is now correct (“active only after E35 five-role sign”); its heading is not.
3. **WP7 still pending in two status docs.** `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:3` and `PHASE_III_CROSS_MODEL_PLAIN_LANGUAGE.md:5` still say five-role review pending; change to `five-role SIGN (CA/EA/DA/RM/NP)` per §2.2. The other WP7 status lines are now SIGN.
4. **Paper-integration/next-step text still stale.** `EXPERIMENT_LOG.md:511`, `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md:4`, `submission/artifacts/E34_KESTREL_RUNTIME_EVIDENCE.md:89`, `PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:330`, `PHASE_III_CROSS_MODEL_PLAIN_LANGUAGE.md:220` — apply the §2.3 replacements. The Kestrel review is done; E35 is the pending review.
5. **PDF metadata still old.** `submission/README.md:119` and `FINAL_STATUS.md:3` say `158,674 B / 5A860D0C...`; change to `158,712 B / 2018CDDD...`. The §3 v1.9-vs-E35 labels and version-history entry still need the new numbers; the artifact/traceability headers still need the E35 addendum label.
6. **P6 stale text remains.** `PAPER_DRAFT.md:5` (`P6 gate pending sign-off`) and `:115` (`pending five-role sign-off and not asserted in this draft`); apply §4 bullet 2.

**Verdict: DOC FIX remains — no NP sign at `4a7f699`.** Fix 1–4 (and 5–6 for exact metadata/version consistency), then recheck. No rerun or numeric/artifact change.

---

## 7. Re-pin at `25a0752` — one remaining heading

**Pin**: `25a0752`. PDF: **7 pages, 158,418 B, SHA256 `BAA7712AFCCEF703D92CC2ABC3204E49B0C01E03D13DB003EA0D608001CD5C3D`**; `paper/main.tex` and `submission/paper/main.tex` are identical. T9 still states `batch=1, FP32 adapter contract`; post-T9 says `exploratory GDN-340M WP6`; the paper change is a bold-formatting fix only. Kestrel WP7 five-role SIGN is recorded in E33/E32/E34, the status docs, and plan/plain-language; E35 parentheticals are pending; README/FINAL/TRACEABILITY carry 158,418 B/`BAA7712A...`; `PAPER_DRAFT.md:5/:115` now have P6-v5 SIGN and E35 pending; no results/manifest change.

**Remaining exact fix (one line):** `paper/ARTIFACT_DECLARATION.md:170` still says `## 7. Phase III Runtime Evidence (branch, not yet in paper)`. Change to `## 7. Phase III Runtime Evidence (paper draft under E35)` to match its body (`:182`) and the submission copy (`submission/artifacts/ARTIFACT_DECLARATION.md:212`). This is the last stale “not in paper” contradiction.

Optional same-pass (not blocking): `paper/ARTIFACT_DECLARATION.md:3` header is still `v1.2/66bbdb0`; label it `v1.9 + E35 draft` or align with the submission copy. The `v1.9` “Final PDF 6 pages/157,088 B/`14552EA4`” lines in `submission/README.md:5` and `FINAL_STATUS.md:8` are the submitted v1.9 metadata, distinct from the E35 draft; if the package PDF is now the E35 draft, label them `v1.9 submitted PDF` to avoid ambiguity.

**Verdict: DOC FIX (one line).** After `paper/ARTIFACT_DECLARATION.md:170` is fixed, NP can sign at `25a0752`; no rerun or numeric/artifact change.

---

## 8. Final re-pin at `65d5d64` — NP SIGN

**Pin**: `65d5d64`. PDF unchanged: **7 pages, 158,418 B, SHA256 `BAA7712AFCCEF703D92CC2ABC3204E49B0C01E03D13DB003EA0D608001CD5C3D`**. `paper/ARTIFACT_DECLARATION.md:170` now reads `## 7. Phase III Runtime Evidence (paper draft under E35)` and its header is `v1.9 + E35 draft (2026-12-09)`; `git diff 25a0752..65d5d64` is doc-only (artifact declaration plus review files), with no `paper/main.tex`, result, manifest, script, or protocol change.

**Verified at this pin:** README/TRACEABILITY/both ARTIFACT headings say paper draft under E35; E35 parentheticals say five-role review pending; Kestrel WP7 five-role SIGN in E33/E32/E34 and the status docs; `PAPER_DRAFT.md:5/:115` have P6-v5 SIGN and E35 pending; PDF metadata is 158,418 B/`BAA7712A...` in README/FINAL; WP6 is qualified GDN-340M; Kestrel WP6 pending; Direction C stopped. No stale “not in paper” or false E35-SIGN text remains in the current status docs (only the historical E30 “not a paper claim” wording).

**E35 chain:** CA/EA/DA/RM final SIGN at `25a0752`; NP signs here at `65d5d64`, a doc-only delta from the same paper/PDF. With this sign E35 has all five roles, and the E35 status parentheticals should now flip from “five-role review pending” to “five-role SIGN (CA/EA/DA/RM/NP)” in an administrative follow-up; this does not change the paper, PDF, or numbers.

**Verdict: SIGN (NP) for E35 paper integration at `65d5d64`.** Scope: E35 paper integration only; GDN-340M and Kestrel results remain separate and unpooled; no composition with E4 4.774x, GDN-340M 2.621x, Kestrel 2.782x, or Phase I 1.809x; Kestrel WP6 remains exploratory; Direction C stopped. No rerun or numeric/artifact change.

**Post-sign only (not a condition):** the v1.9 “Final PDF 6 pages/157,088 B/`14552EA4`” lines in `submission/README.md:5` and `FINAL_STATUS.md:8` are the submitted v1.9 metadata; if the package PDF is now the E35 draft, label them `v1.9 submitted PDF` and add the E35 version-history entry with 158,418 B/`BAA7712A...`.
