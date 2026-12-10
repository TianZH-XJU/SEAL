# Whole-Paper Consistency Audit

**Paper**: `D:\experiment-tzh\paper-new\main.tex`
**Build**: `main.pdf`, 10 pages, 325,136 bytes
**SHA256**: `6E5412C45E785F6084C95617607BBF21914CBEA748D8859A01F5AF7CE3E1159E` (recomputed; matches the stated build)
**Scope**: consistency BETWEEN sections only. Section-internal facts were audited separately and are not re-audited here.

Line numbers refer to `main.tex`; page numbers refer to `main.pdf` as extracted with `pdftotext -layout`.

---

## A. Numbers that appear in more than one place

| Value | Where it appears | Result |
|---|---|---|
| **2.621 / 2.782** | Abstract L23; Intro L37; Fig. 1 nodes L57 and caption L62; Results L173, L176; Table 3 L195; Conclusion L253 | **Consistent.** CIs `[2.594, 2.650]` / `[2.748, 2.817]` are identical wherever quoted (Results, Table 3, Conclusion). |
| **2.328 / 2.468** | Abstract L23; Intro L37; Fig. 1 node L56 and caption L62; Results L176; Table 3 L196; Conclusion L253 | **Consistent.** CIs `[2.306, 2.351]` / `[2.443, 2.495]` are identical wherever quoted. |
| **1.06–1.13** | Abstract L23; Intro L33 (`1.056/1.059`, `1.126/1.127`); Related L71 (`1.13`); Fig. 1 L48–50 and L62; Results L176; Conclusion L253 | **Rounding consistent**, but `1.13` is the rounded upper end, not a measured plateau value (see W4). |
| **50/50** | Abstract L23; Intro L37; Results L202; Table 4 L213; Conclusion L253 | **Consistent.** |
| **5/5** | Abstract L23; Intro L37; Results L202; Table 4 L216; Conclusion L253 | **Consistent.** "exact" / "rel-L2 0" / "maximum relative L2 error 0.0" agree. |
| **25.92 / 9.93** | Results L173; Table 3 L192/L195; §5.5 L224; §5.6 L227 | **Consistent.** `25.92/9.93 = 2.610` vs headline 2.621 is explained in text as estimator difference; `22.85 − 9.93 = 12.92` checks out. |
| **27.28 / 9.94** | Results L173; Table 3 L192/L195; §5.5 L224; §5.6 L227 | **Consistent.** `27.28/9.94 = 2.744` vs headline 2.782 explained; `24.32 − 9.94 = 14.38` checks out. |
| **1,658 MiB** | §3.2 L93; Table 2 L146 (both columns); Results L202; Table 4 L218 (both columns) | **Consistent.** Pool `24 + 0.84 MiB` is 1.50% of 1,658 MiB, matching the "about 1.5%" claim. |
| **CV** | §5.7 L167 only (`0.13–0.15%`) | **No cross-section duplicate.** Apparent tension with the "~1% CI half-width" statement at L164 (see W5). |
| **Capture cost** | §4.6 L161; §5.6 L227; Limitations L261 | **20–25 ms consistent in all three** (plus `18–29 ms` across amortization runs, L227). The 16-token saving conflicts between §5.6 and §5.7 (W1). |

---

## B. Findings

| ID | Sev | Location | Inconsistency | Fix |
|----|-----|----------|---------------|-----|
| **W1** | **P1** | §5.6 Capture cost, L227 vs §5.7 The request view, L230 (p. 8) | §5.6: "a 16-token decode saves roughly **0.21–0.23 s** gross, or 0.18–0.21 s net of capture" (consistent with `16 × 12.92/14.38 ms = 0.207/0.230 s`). §5.7: "16 generated tokens save only **0.25–0.30 s**." The second value is 20–30% larger and is not reproducible from Table 3 medians or from the request ratios; no explanation is given. | Reconcile the quantities: either use `0.21–0.23 s` in §5.7, or state what extra request-level overhead accounts for 0.25–0.30 s. |
| **W2** | **P1** | PDF pp. 1–9: Conclusion begins p. 9 left column; Limitations ends p. 9 right column just before References | Content (through Limitations) is **≈8.6 pages** (8 full pages + Conclusion + Limitations on p. 9) before References, exceeding the stated **≤8-page** content limit. Even if Limitations were excluded from the count, the Conclusion already starts on p. 9. | Trim ≈0.6 page (the request-view subsection and Table 5 are the easiest candidates), or confirm the venue's actual content-page allowance is 9. |
| **W3** | P2 | Abstract L23; §3.2 L93; Conclusion L253 (also Intro L31, L33; §4.2 L152) | Rebinding is stated at three strengths: "eager decoding **rebinds** S, C, the token tensor, and logits every step" (assertion) vs "eager decode **may** create new state tensors or point S/C at new objects" (possibility) vs "S/C and the token tensor **can** be created or rebound every step" (possibility). In addition, the A0 baseline here shares the fixed pool, static token buffer and in-place updates (§4.2), so it does not rebind S/C/token; only logits are allocated per step (§3.3). | Hedge the abstract ("can rebind", "in an unmodified eager path") and make clear A0 is not the naive eager path. |
| **W4** | P2 | Related L71; Fig. 1 node L50 and caption L62; Conclusion L253 (also Abstract L23) | "1.13×" is used as the kernel plateau, but the measured values are A1 `1.056/1.059` and A2 `1.126/1.127`; 1.13 is the rounded upper end. "still leaves the speedup at 1.13×" (L71) reads as if 1.13 were measured. The figure's "CI upper 1.145×" is only the Kestrel A2 bound; the GDN bound is 1.141 (Table 3, §5.5). | Say "at most 1.13×" or "1.06–1.13× (kernel-only; CI upper 1.141/1.145×)" and use one shorthand everywhere. |
| **W5** | P2 | §4.6 L164 ("CI half-widths of about 1%") vs §5.7 L167 ("CV of graph-path TPOT is 0.13–0.15%") | If 0.13–0.15% is the across-seed CV of graph TPOT, the implied 95% CI half-width of its mean is ≈0.04% (`1.96 × 0.14%/√50`), not ≈1%. The ≈1% half-widths in Table 3 can only arise if A0 (the denominator) variance dominates, which is not stated. | Clarify that the CV is graph-path TPOT only and that the ratio CI is dominated by A0 variance, or report the CV of the paired ratio. |
| **W6** | P2 | Abstract L23 vs Intro L37, Conclusion L253, Limitations L259 | Abstract says "two D=256 Gated DeltaNet checkpoints" without "same-family"; the rest of the paper is careful to say "two same-family checkpoints". Given the red line on cross-architecture claims, the abstract should carry the scope. | Add "same-family" in the abstract. |
| **W7** | P2 | Intro L33; Experiments L128 | "two **pinned** D=256 checkpoints" uses "pinned" for fixed weights, while "fixed" is used everywhere for addresses/buffers. "Pinned" also has a GPU meaning (pinned host memory). | Use "two fixed D=256 checkpoints" or name the checkpoints. |
| **W8** | P2 | `references.bib` (86 entries; 37 cited) | The rendered bibliography is clean: 37 `\bibitem` entries, 37 distinct `\cite` keys, no missing key, no uncited entry, no key cited twice. But the `.bib` source contains 9 works under two keys (e.g. `Vas17`/`vaswani2017attention` L3/L559, `Sun23`/`sun2023retnet` L37/L573, `Gu23`/`gu2023mamba` L52/L580, `Yan24e`/`yang2025gated` L74/L526, `Dao22`/`dao2022flashattention` L129/L566, `Che25d`/`mpk2025` L369/L658, `Don26b`/`adamk2026` L385/L650, `Lin26d`/`deltalog2026` L412/L618, `Deh21`/`dehghani2022misnomer` L469/L485). | Prune the uncited duplicate keys so a future edit cannot double-list a reference. |
| **W9** | P2 | Table 5 (request study), L232–248 | The expected structure is Tables 1–4, but the paper has **five** tables. Table 5 is cited at L230 and resolves correctly, so this is not a dangling reference, but it is one more table than the stated structure. | Confirm Table 5 is intended; if not, remove it and its references. If yes, the "tables 1–4" expectation is stale. |
| **W10** | P2 | `main.log` | No overfull boxes and no undefined references/citations, and the 10-page count matches. But the log contains `Package lineno Warning: Line number reference failed, re-run to get it right` and several underfull vboxes (one with badness 10000), so this may not be a fully converged/clean final build. | Re-run LaTeX until the lineno warning is gone; optionally adjust the Table 5 page to remove the worst underfull vbox. |
| **W11** | P2 | Abstract L23 vs §3.2 L93 | "per-layer **arenas**" (plural) vs "The **arena** holds a dictionary of 24 frozen records" (one arena object with per-layer records). | Say "per-layer buffers in one arena" or clarify the object model. |

---

## C. Checks that passed

**Claims and hedging (item 2).**
- *Ownership*: Intro L33 calls it a "hypothesis"; Results L176 and Conclusion L253 explicitly say A0 already uses the same pool and the additive contribution is not estimated; no "shows ownership" claim exists. Consistent, though the Conclusion's "The binding obstacle is state ownership" is a structural assertion, not a measured attribution.
- *Plateau/ceiling*: "ceiling" does not occur; "plateau" is used consistently (Intro, Fig. 1, Related, Conclusion), subject to the 1.13 rounding note (W4).
- *Two checkpoints vs two same-family checkpoints*: same referent everywhere; abstract omission noted (W6).
- *Pinned vs fixed*: terminology note (W7).

**Terminology (item 3).**
- State ownership is defined as allocation / lifetime / writer / binding in the abstract, §3.5 and Conclusion.
- `canonical cache`, `TPOT`, `block_v`, `A0–A3`, `eager`, `full-state`, `arm rows`, `decode-only` are used consistently. `block_v` is 8 for A0 and 16 for A1–A3 in §4.2 and the Limitations.

**Cross-references (item 4).**
- 11 unique `\ref` targets, all resolve; no reference points to a removed label.
- Tables 1–5 and Figure 1 are each cited at least once in the body text (Table 1 L105, Table 2 L128, Table 3 L164/L173, Table 4 L202, Table 5 L230, Figure 1 L35); Eq. (1) is cited at L90.

**Bibliography (item 5).**
- 37 `\cite` keys, 37 `\bibitem` entries, 37 references in the PDF (pp. 9–10); no missing, uncited or duplicate rendered entry; no work cited under two keys.

**Red lines (item 6).**
- No composition of 2.621 with 2.782 (they are always reported separately), and no 4.774, 1.809, E4, Phase I or E36 anywhere in the paper.
- No all-linear-attention claim; no cross-architecture claim (explicitly denied at L224); no quality non-inferiority claim (explicitly denied at L261); the only "first" claim is explicitly disclaimed (L75).

**LaTeX health (item 7).**
- No overfull boxes, no undefined references or citations, no "??" in the PDF; 10 pages as stated. Page-budget issue is W2; build-convergence note is W10.

---

FIX REQUIRED

RE-AUDIT (SHA256 B5772F3C...361DE, 10 pp, 325,048 B): W1 closed (decode-only vs request-level now explicit); W2 NOT closed (Conclusion p.8, Limitations p.9, References p.9; content ends on p.9, ~8.1 pp through Conclusion / ~8.4 pp through Limitations); W3/W4/W6/W9/W11 resolved; W5/W7/W8/W10 remain P2; no new P0/P1. FIX REQUIRED

RE-AUDIT (SHA256 3AEC6A0B...012B, 10 pp, 324,445 B): W2 closed under the stated criterion (Conclusion ends p.8; References start p.9); W1 accepted as P2 (decode-only arithmetic 0.21-0.23 s vs request-level 0.25-0.30 s); no new P0/P1; W5/W7/W8 remain P2. READY

RE-AUDIT (SHA256 597C296B...8F84, 10 pp, 324,563 B): W5 resolved (CV scoped to graph-path TPOT, not the paired ratio); W1 residual resolved (request-level measurement explicitly not comparable); W8 resolved for the 9 exact-title duplicates (rendered bibliography 37 entries, no duplicates, all cites resolve); residual alias kimi2024linear = Zha25f (same arXiv URL, uncited, no rendering impact). No new P0/P1. READY

RE-AUDIT (SHA256 2439BD6A...AD2D, 10 pp, 324,586 B): protocol capture sentence accurate and consistent with §5.6/Limitations (capture excluded from decode TPOT, reported in request/amortization accounting); no new P0/P1; W10 residual (lineno warning reappeared - re-run LaTeX). READY

RE-AUDIT (SHA256 E2FC9887...F937, 10 pp, 326,299 B): Table 5 now non-floating and appears after the "A Request-Study Details" heading; no tab:request references remain and app:request resolves; manual caption "Table 5" matches the text reference; lineno warning affects only marginal line numbers, not content or numbering (accepted P2). No new P0/P1. READY

RE-AUDIT (SHA256 A4794510...D3F2, 10 pp, 326,307 B): rebuild only (lineno converged); SHA and page count match; lineno warning gone from the log; no overfull boxes or undefined refs; Conclusion p.8, References p.9. No new P0/P1. READY

RE-AUDIT (SHA256 808F9D0E...0302, 10 pp, 326,306 B): SHA/pages match; both "pinned" occurrences now "fixed" (L33, L128) and the Table 5 reference is "(Table 5, Appendix A)"; no overfull/undefined refs and no lineno warning. No new P0/P1. READY (W7 resolved)

RE-AUDIT (SHA256 9BF80576...7369, 10 pp, 326,336 B): SHA/pages match; checkpoint naming now explicit at L33/L128 and the protocol says "reloaded before and after capture" (consistent with §3.4's reload after warmup and after capture); no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 3181FB91...9053, 10 pp, 326,230 B): abstract edits accurate ("attacks it with faster kernels or graph and serving systems"; "in-place kernels (writer)") and the fused convolution is still introduced in the next sentence; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 BD99D0BD...241F, 10 pp, 326,338 B): abstract preposition edit accurate ("or with graph and serving systems"); no overfull/undefined refs; W10 P2 recurrence (lineno warning back - re-run LaTeX), no content/numbering impact; Conclusion p.8, References p.9. No new P0/P1. READY

RE-AUDIT (SHA256 7CC77DC7...3E7B, 10 pp, 327,108 B): new bounded-gain paragraph is numerically consistent (2.3-2.5 = 2.328/2.468 graph increment; 9.93/9.94 = A3 median TPOT; 24 blocks; one sync per token in the timed region confirmed at L161 and p8_gdn340m_four_arm.py L110-127; ~100 dispatcher calls vs one replay supports "order of magnitude"), but it reopens W2: Conclusion now spans p.8-p.9 ("no quality claim" on p.9), so content through Conclusion again exceeds 8 pp; P2: "the residual ... is that work plus the synchronization" is an unprofiled attribution (use "consistent with") and "the gain bounded at 2.3-2.5" should say "the graph increment". FIX REQUIRED

RE-AUDIT (SHA256 29816795...7CD9, 10 pp, 326,759 B): W2 re-closed (Conclusion ends p.8; References p.9); residual sentence now "consistent with both" (appropriately hedged); "graph increment bounded at 2.3-2.5x" and "sixfold (144 to 24)" are accurate (6 conv dispatcher calls/layer x 24 = 144; one fused kernel/layer x 24 = 24). No new P0/P1. READY

RE-AUDIT (SHA256 F9633531...B944, 10 pp, 326,795 B): both edits accurate - the question now separates the convolution lever (144 to 24, sixfold) from the graph increment (2.328/2.468 = 2.3-2.5x), and the checkpoint sentence restores the eager medians (25.92 vs 27.28) alongside graph medians (9.93 vs 9.94); Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 1E8DD4F0...FF84, 10 pp, 326,558 B): contribution parenthetical "not an isolated ownership ablation" is consistent with §3.5/§5.2/Limitations and scopes (does not retract) the framing contribution; all headline numbers/attributions unchanged; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. P2: the "though eager medians differ (25.92 vs 27.28)" sentence is absent from this build (source L225), contrary to the stated change set; those four values still appear in §5.1 and Table 3. No new P0/P1. READY

RE-AUDIT (SHA256 02CEBF23...3D09, 10 pp, 326,434 B): both edits accurate - contribution sentence back to "the state-ownership framing", and "Ownership is a precondition for replay legality, not an isolated additive factor" is consistent with the address-contract argument; the A0-same-pool boundary remains at §5.2 L176, §3.5 L105 and Limitations L245. All headline numbers unchanged; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 1B7DE566...0605, 10 pp, 326,075 B): "here" correctly scopes 20-25 ms to the reported decode runs (18-29 ms amortization retained); "repaid quickly" matches the preceding "first few decoded tokens"; the request-level transition matches §5.6 (prefill dominates). Numbers unchanged; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 72212567...5F4C, 10 pp, 326,133 B): new Limitations sentence accurate (no torch.compile / make_graphed_callables baseline appears anywhere; A3/A2 is graph vs eager launch on the same pool); compression preserved all key numbers and qualifiers (same-family, decode-only, architecture-level denial, quality-level denial); Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 7333E4C9...1226, 10 pp, 326,115 B): Metrics still defines TPOT and the full estimator (16 step wall times sorted, 9th value, paired geometric mean, bootstrap CI) remains in Statistics L164; no necessary information lost and all key numbers/qualifiers unchanged; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 DC591AB7...6276, 10 pp, 325,915 B): appendix caption now plain-weight "Table 5: ..." with identical wording; the text reference "Table 5, Appendix A" still matches and the table follows the Appendix A heading on p.10; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 EDF7D4A5...60C5, 10 pp, 325,931 B): Fig. 1 CI upper "1.141/1.145x" matches the A2 row of Table 3 (GDN 1.141, Kestrel 1.145) and §5.5; hash/pages match; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 9417AD8B...E891, 10 pp, 325,906 B): "Only GDN at D=256 is tested" is accurate (both confirmatory checkpoints are GDN with D=256); compressions preserve the key qualifiers (pre-registered 50, ~1% CI, gate fixed before measurement / above A2 upper bound / not its derivation / not explained by fusion alone, case study not production benchmark); Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 FC4341EF...8379, 10 pp, 325,885 B): Table 4 caption (not Table 3) now says "200 rows per checkpoint are 50 seeds x 4 arms", accurate (200 = 50x4; §4.4 and Table 4 health rows are per checkpoint); hash/pages match; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 17B0AF06...454C, 10 pp, 325,873 B): "stays near 1.13x" (Fig. 1 caption) and "(near 1.13x)" (Conclusion) are accurate for A2 1.126/1.127 and consistent with the Fig. 1 node and the A2 CI upper bounds 1.141/1.145 in Table 3/§5.5; "at most" is gone. Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 B6AEE59A...0FFE, 10 pp, 325,861 B): abstract gap sentence now maps snapshot/KV/graph to Su26d / Kwo23-Ye25b / Gho25 (Intro L31); "neither side" removed, so the direct conflict with the ESC paragraph (Su26d, snapshot/restore + first-token) is gone and the claim is narrowed to steady-state per-token lifetime. All key numbers unchanged; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 4E260614...C042, 10 pp, 325,856 B): both edits accurate - "with faster kernels or snapshot, KV, and graph systems" is grammatical with "with" governing both, and "To our knowledge, none of these systems targets ..." matches the §2.4 hedge and weakens "fixes" appropriately. All key numbers unchanged; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 E4A21733...2381, 10 pp, 325,855 B): "KV-cache" accurately names the PagedAttention/FlashInfer line (Intro L31, Related L73); "To our knowledge, none of these systems addresses ..." keeps the same hedge as §2.4 (verb broader than "measures"/"targets", but scoped to steady-state per-token lifetime and defensible). All key numbers unchanged; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 D2964840...2539, 10 pp, 325,845 B): the three abstract compressions preserve meaning; "all four" is unambiguous from the preceding "allocation, lifetime, writer, and binding" and still maps to the four mechanisms (buffers/pool/in-place kernels/capture). All key numbers unchanged; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 6EDD040B...6EC7, 10 pp, 326,707 B): hypersetup metadata set (Title=paper title, Author=Anonymous, Subject=Preprint, Keywords=recurrent linear attention/Gated DeltaNet/CUDA Graph/decoding/state ownership) with no identity leak; body text, page count (10), Conclusion p.8 and References p.9 unchanged (word-level diff shows only margin-number reflow); no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 BDB7AD94...0F45, 10 pp, 326,706 B): both "4GB" occurrences are now "4 GB" (L167 GPU memory, L243 Conclusion scope), value unchanged at 4 GB and consistent; hash/pages match; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 AE29C0C1...54CB, 10 pp, 326,728 B): abstract first sentence now "so each step is a long chain of small launches" - same meaning (per-token chain), more precise about where the chain lives, and consistent with the ~100 dispatcher calls per token in §1. Numbers unchanged; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 01D3DEBC...4D9C, 10 pp, 326,772 B): "so each step involves a long chain of small launches" preserves the meaning and reads more naturally than "is a long chain"; no numeric content changed; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 51ED364D...0D9E, 10 pp, 326,764 B): naming unification correct - A2 is the fused-conv arm and A3 the graph path, so "Graph and A2 agree on 50/50" preserves the attribution (Table 4: Graph vs A2 50/50); all key numbers unchanged. Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. P2 residual: Limitations L251 still says "graph versus fused-conv". No new P0/P1. READY

RE-AUDIT (SHA256 71D9DCAD...6BC3, 10 pp, 326,779 B): Table 4 label "Health rows (pointer, finite)" matches the body's pointer-stability + finiteness check; 200/200 remains per checkpoint (caption "200 rows per checkpoint are 50 seeds x 4 arms") and no overfull box appears in the log. Conclusion ends p.8, References p.9; no undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 FE369E39...4EF2, 10 pp, 326,777 B): "so each token involves a long chain of small launches" is at least as accurate as "each step" (batch-1 decode = one step per token, and TPOT is per token) and preserves the meaning; no numeric content changed. Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 E9D77ADE...EDBB, 10 pp, 326,763 B): "so each decoding step involves a long chain of small launches" is semantically identical (batch-1 decode: one step per token, TPOT per token), avoids repeating "every token", and is precise about the execution unit; no numeric content changed. Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. READY

RE-AUDIT (SHA256 46EC0EB1...4357, 10 pp, 326,769 B): "one forward" = one decode step for batch-1 decode, so the change is semantically neutral and more precise; no new P0/P1. P2 residual: L108 (same paragraph) and L167 (§4.6) still say "one forward", so naming is not fully unified. Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. READY

RE-AUDIT (SHA256 6CB66C41...372B, 10 pp, 326,779 B): "one forward" is now 0 and all capture references read "one decode step" (L108 x3, L125, L167), semantically unchanged for batch-1 decode; Conclusion ends p.8, References p.9; no overfull/undefined refs and no lineno warning. No new P0/P1. FINAL: READY
