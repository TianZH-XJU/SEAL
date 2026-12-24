# Bibliography Audit — `paper-new/main.tex`

**Auditor role:** bibliography auditor (read-only; no edits to `main.tex` or `references.bib`).
**Inputs:** `paper-new/main.tex`, `paper-new/references.bib`, build `paper-new/main.pdf`.

## Build identity (verified)

| Item | Expected | Observed | Status |
|---|---|---|---|
| Pages | 10 | 10 (PDF page tree `/Count 10`) | OK |
| Size | 326,434 bytes | 326,434 bytes | OK |
| SHA256 | 02CEBF23282B4E493AD576CEC1D537382F3EDE7F225A8E443E51CB37F6623D09 | same | OK |

## Summary

- 53 `\cite` occurrences in `main.tex`, resolving to **37 distinct keys**.
- `references.bib` holds **77 entries**; the PDF renders exactly the 37 cited ones (37 `cite.*` destinations in the PDF name tree), so there are no orphans in the rendered list.
- **No P1 findings.** Every cited key resolves to the work the text attributes to it, with the right author surname and year.
- P2 hygiene findings only: draft notes printed in the bibliography, two malformed venue fields, one conflicting unrendered alias, two stale key-year suffixes.

## 1. Identity (author / year / title vs. text)

All 37 cited entries checked against the sentence that cites them. The specifically sensitive cases are all correct:

| Text attribution | Key | Bib entry | Status |
|---|---|---|---|
| FlashRNN | `Pop24` | Pöppel, Beck, Hochreiter — *FlashRNN: I/O-Aware Optimization of Traditional RNNs on Modern Hardware* (2024) | correct (not `Bec25`) |
| Tiled Flash Linear Attention | `Bec25` | Beck et al. — *Tiled Flash Linear Attention* (2025) | correct |
| PyGraph | `Gho25` | Ghosh et al. — *PyGraph: Robust Compiler Support for CUDA Graphs in PyTorch* (2025) | correct |
| Execution-State Capsules | `Su26d` | Su, Liangkuan — *Execution-State Capsules* (2026) | correct |
| DeltaLog | `Lin26d` | Lin, Jun-Qing et al. — *DeltaLog: Deferred Materialization of Recurrent States for Linear Attention Decoding* (2026) | correct |
| ReplaySSM | `Lio26` | Liou, Ze-Wei et al. — *ReplaySSM: Cache SSM Inputs, Not State* (2026) | correct |
| Gated DeltaNet | `Yan24e` | Yang, Kautz, Hatamizadeh — *Gated Delta Networks* (2024) | correct |
| DeltaNet (parallel) | `Yan24b` | Yang et al. — *Parallelizing Linear Transformers with the Delta Rule* (2024) | correct |
| Kimi Linear | `Zha25f` | Zhang, Yu et al. — *Kimi Linear* (2025) | correct work (see §3 for author conflict in the alias) |
| FLA | `fla2025` | FLA Team (2025) | correct work |
| Triadic attention | `sieberling2026triadic` | Sieberling et al. (2026) | correct work |

No cited key resolves to a different work, a different first author, or a different year than the text implies. No surname in a cited entry contradicts its key.

## 2. Year / venue

No year contradicts the text (the text never attaches a year to a citation).

| Key | Field | Current | Should be | Severity |
|---|---|---|---|---|
| `Pat23` | entry `year` vs key | `year = {2024}` (ISCA 2024) | Entry year is correct; key suffix `23` is stale. Rename to `Pat24` (requires updating one `\cite` in `main.tex`) or accept the label. | P2 |
| `Zhe23b` | entry `year` vs key | `year = {2024}` (NeurIPS 2024) | Entry year is correct; key suffix `23` is stale. Rename to `Zhe24` or accept the label. | P2 |

Venue fields of cited entries are internally plausible; the two malformed ones are reported under §4.

## 3. Duplicates / aliases

No work is cited under two different keys: the 37 cited keys are pairwise distinct works. The earlier `Lio26` vs `replayssm2026` conflict is **resolved** — only `Lio26` (ReplaySSM) exists in the bib.

One unrendered alias remains:

| Key | Field | Current | Should be | Severity |
|---|---|---|---|---|
| `kimi2024linear` | whole entry (uncited) | Same work as `Zha25f`: URL `https://arxiv.org/abs/2510.26692`, title "Kimi Linear…", `author = {Moonshot AI Team}`, `year = {2025}` | Delete the alias, or merge it into `Zha25f`. The two entries disagree on authorship (`Zhang, Yu and others` vs `Moonshot AI Team`); the cited entry must carry the published author list. Key year `2024` also contradicts `year = {2025}`. | P2 (not rendered) |
| `dodge2019evaluation` | whole entry (uncited) | Dodge, Gururangan, Schwartz et al., "Evaluation of Language Models is a Maze", EMNLP 2019 | Same first author, year, and venue as the cited `Dod19` ("Show Your Work") but a different title. Verify it is a distinct paper; otherwise remove it. | P2 (not rendered) |

## 4. Hygiene

- **Missing/dangling keys:** none. Every one of the 37 keys cited in `main.tex` exists in `references.bib`, and no rendered entry lacks a citation.
- **Missing author/title/year:** none in any of the 77 entries (script check over all entries).
- **Duplicate bib keys:** none.

| Key | Field | Current | Should be | Severity |
|---|---|---|---|---|
| `Che25d` | `note` | "Check final OSDI publication metadata" | Remove (it prints in the bibliography) | P2 |
| `Don26b` | `note` | "Preprint; verify publication status before submission" | Remove | P2 |
| `Su26d` | `note` | "Closest related stateful graph work; verify publication status" | Remove | P2 |
| `Lin26d` | `note` | "Preprint; directly relevant to recurrent state representation" | Remove | P2 |
| `Lio26` | `note` | "Preprint; verify latest version before submission" | Remove | P2 |
| `sieberling2026triadic` | `note` | "Triadic GDN architecture with third-order state" | Remove | P2 |
| `sieberling2026triadic` | `booktitle` | `Manuscript / Preprint` (renders "In Manuscript / Preprint") | A real venue, or convert to `@misc` with `url`/`eprint` for an arXiv preprint | P2 |
| `fla2025` | `author` | `FLA Team` (BibTeX parses "Team" as the surname; entry sorts under T, between `Sun23` and `Til19`) | `{{FLA Team}}` (corporate author) or an explicit team name | P2 |
| `fla2025` | `journal` | `GitHub repository` on an `@article` | `@misc` with `howpublished`/`url` | P2 |

All six `note` fields are visible in the built PDF (references, pages 9–10), so they are reviewer-facing, not source-only comments.

## 5. Rendered list

- **Count:** 37 entries in `main.pdf`; the PDF named destinations are exactly the 37 cited keys (`cite.*`), each once.
- **Orphans:** none in the PDF. `references.bib` additionally contains 40 uncited pool entries; they do not render.
- **Order:** the rendered list is **alphabetical** by author (`Agr23, Bec25, Bid24, Che18e, …, Zhong`), which is the ACL style default. It is **not** first-citation order (the first citation is `Vas17`). If first-citation order is a hard requirement of the audit brief it is a style mismatch, but for an ACL submission alphabetical order is the expected convention; no bib content change is needed.

## Non-blocking observations on uncited pool entries

`kla2024` (`@inproceedings` with `booktitle = {arXiv preprint}`, key year 2024 vs `year = {2026}`), `blalock2022state` (`year = {2022}` for arXiv:2006.14093, 2020), `qwen2025megakernel` and `orionsbelt2025` (`@article` with `journal = {GitHub repository}`), and the stale header comment ("60 candidate references" for 77 entries) are inconsistent but never render, so they cannot affect the submission.

## Verdict

No P1 errors: every cited key is the correct work with the correct author surname and year. The remaining items are P2 hygiene (printed draft notes, two malformed venue fields, one unrendered alias with conflicting authorship, two stale key-year suffixes).

**FIX REQUIRED** (P2 only)
