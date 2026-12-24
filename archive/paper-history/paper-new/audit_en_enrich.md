# Enrichment audit — `paper-new/main.tex` (ACL submission)

**Package audited**: `main.tex` (259 lines); `main.pdf` (9 pages, 307,528 B, SHA256 `8EC8A028...8EB1376` — recomputed and matching); `main.log`; `main.blg`.
**Sources cross-checked**: `src/kernels/triadic_decode_fused.py`, `src/kernels/triadic_decode_two_pass.py`, `src/kernels/fused_conv_update.py`, `src/models/static_state_arena.py`, `src/models/gdn340m_arena.py`, `scripts/p8_gdn340m_four_arm.py`, `scripts/p8_gdn340m_graph_stress.py`, `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`, `E34_KESTREL_RUNTIME_EVIDENCE.md`, and the v6/Kestrel confirmatory + amortization JSONs.
**Scope**: read-only. Nothing was modified except this report.

---

## Summary

| ID | Severity | Location | Issue |
|----|----------|----------|-------|
| P1-1 | P1 | Intro + Related Work | 864 words ≈2.7–3.1 columns of layout, vs the ≤1.5-column budget |
| P2-1 | P2 | Eq. (1) | Query scale `D^{-1/2}` is not in the equation or symbol list |
| P2-2 | P2 | Methods, after Eq. (1) | "the only state read and the only state write" is ambiguous |
| P2-3 | P2 | "Why these four arms" | "A1 changes only the recurrent kernel" conflicts with the tile-config change |
| P2-4 | P2 | Table `tab:contract`, Lifetime row | Evidence "graph replay" is circular |
| P2-5 | P2 | Table `tab:contract`, Allocation row | "200/200 pointer rows" conflates arm rows with stress steps |
| P2-6 | P2 | "Capture cost…" | Arithmetic correct, but "measured" / gross-vs-net saving is loose |
| P2-7 | P2 | Statistics | CV is not defined as across-seed and is not stored in E32/E34 |
| P2-8 | P2 | "The decomposition rules out…" | CV is said to be "separated from 1" |
| P2-9 | P2 | Intro and Methods | "a naive-capture arm would fail" is an untested prediction |
| P2-10 | P2 | "The ownership contract" | "None of the four is sufficient alone" is asserted, not measured |
| P2-11 | P2 | Failure mode 1 | "48 independent per-layer buffers" is two buffers per layer, not one |

**Verdict: FIX REQUIRED** (P1-1 plus the P2 wording fixes).

---

## P0

None. Every new number I could trace (1.056/1.059, 1.126/1.127, 2.621/2.782, 2.328/2.468, 2.594/2.748, 50/50, 5/5, 200/200, 1,658 MiB, 24 + 0.84 MiB ≈ 1.5%) matches the source artifacts.

---

## P1

### P1-1 Introduction + Related Work is about three columns, not ≤1.5

**Quoted span** (from `\section{Introduction}` at `main.tex:26` to `\section{Methods}` at `main.tex:77`), e.g.:

> "The evaluation separates the two explanations. Kernel-only fusion yields 1.056×/1.059× (A1) and 1.126×/1.127× (A2) … Graph and fused-conv paths agree on 50/50 seeds, and a separate five-seed full-state check is exact."

> "We do not claim to be the first to place recurrent state in a CUDA Graph; we claim a decomposition that shows where the time actually is."

**Evidence**:
- LaTeX word count between the two section headings (figure excluded): **864 words** (Introduction 496, Related Work 368).
- In the compiled PDF the span runs from p.1 left column line **031** to p.2 right column line **160** = **130 numbered lines**. This layout numbers 41–50 lines per column (p.1: 001–043 left / 044–084 right; p.2: 085–134 left / 135–180 right), so 130 lines is **≈2.7–3.1 columns, ~2.9 at the page average**.
- Column capacity measured directly from the PDF (`pdftotext -f 5 -l 5 -x 60 -y 60 -W 240 -H 740`, line numbers stripped): **331** tokens in the left column and **318** in the right. At ~325 words/column, 864 words is **≈2.7 columns**.
- Even the generous 540 words/column assumption used in the earlier style audit gives 864/540 = **1.6 columns**, still over 1.5.

**Fix**: cut ~350–380 words (target ≤490 words). A concrete cut list:
1. Intro ¶2: delete "Adjacent systems optimize requests, KV caches, attention workspaces, or static dataflow [cites]." (~17 words) — the same list is in Related Work.
2. Intro ¶4 (evaluation summary): compress to one sentence, since all numbers reappear in Results. (~60 saved)
3. Intro ¶3: trim the state-ownership definition, which is repeated in the Methods contract paragraph. (~40 saved)
4. Related "Recurrent linear attention": delete "Despite these architectural advances, to our knowledge no model specifies…" (~28 saved) or merge it with the preceding sentence.
5. Related "Kernel efficiency": drop the system list and the final "Despite strong kernel progress…" sentence. (~35 saved)
6. Related "Serving and graph systems": reduce the enumerated systems to one clause and keep the object contrast. (~35 saved)
7. Related "Stateful alternatives": trim from ~130 to ~90 words. (~40 saved)
8. Move the "We do not claim to be the first…" disclaimer to Limitations. (~25 saved)

If the 1.5-column budget is not a hard requirement, the alternative is to state explicitly that Intro+Related run to ~3 columns by design; but as submitted it silently exceeds the stated budget.

---

## P2

### P2-1 Eq. (1) omits the query scale

**Quote** (`main.tex:87`):
> `o_t = \rho_t^{\top}\bar S_t + (q_t^{\top}k_t)(q_{2,t}^{\top}k_{2,t})\,\delta_t`, with `κ_t = k_{2,t} ⊙ k_t` and `ρ_t = q_{2,t} ⊙ q_t`.

**Evidence**: the kernel loads `q = … * SCALE` (`triadic_decode_fused.py:46`), forms `rho = q2 * q` (`:49`), and computes `qk` from the scaled `q_one` (`:54–56`). The paper only says "L2-normalized queries and keys" (`main.tex:90`); `D^{-1/2}` is never defined.

**Fix**: add "where `q_t` is the L2-normalized query scaled by `D^{-1/2}`" after the equation, or write `D^{-1/2}` explicitly in both readout terms.

### P2-2 "the only state read and the only state write" is ambiguous

**Quote** (`main.tex:90`):
> "The two-pass baseline evaluates Eq. 1 in two launches that each read S; the fused kernel performs the only state read and the only state write in one launch."

**Evidence**: `triadic_decode_two_pass.py:1–11` says "two full state reads per token" (pass 2 also writes the state back). The fused kernel has one read (`:39`) and one write (`:68`). "The only" can be read as "the fused kernel is the only one that writes S", which is false for the two-pass baseline.

**Fix**: "the fused kernel does one state read and one state write in a single launch, whereas the two-pass baseline reads S twice."

### P2-3 "A1 changes only the recurrent kernel" conflicts with the tile change

**Quote** (`main.tex:155`):
> "A1 changes only the recurrent kernel, so if the gain were recurrent arithmetic, A1 should capture most of it."
> "Because A0→A1 also changes the tile configuration, we do not read 1.056× as a pure fusion effect."

**Evidence**: A0 uses `block_v=8, num_warps=4`; A1–A3 use `block_v=16, num_warps=8` (`main.tex:152`; `gdn340m_arena.py:124,133`).

**Fix**: "A1 changes only the recurrent path (kernel and its tile configuration)". The second sentence then becomes a reminder rather than a correction.

### P2-4 Table `tab:contract`, Lifetime row: evidence is circular

**Quote** (`main.tex:117`):
> "Lifetime & one pool per session & capture sees live buffers, not copies & graph replay"

**Evidence**: graph replay is what lifetime is supposed to enable; it is not evidence that the buffers stayed live. The actual evidence is `pointer_stable()` after capture and replay, and the 200-step stress (`p8_gdn340m_graph_stress.py:29,92,104`).

**Fix**: replace the evidence cell with "pointer-stable at capture and after replay (200-step stress)".

### P2-5 "200/200 pointer rows" conflates arm rows with stress steps

**Quote** (`main.tex:116`): "200/200 pointer rows".

**Evidence**: E32/E34 report "200/200 arm rows" (50 seeds × 4 arms) with `pointer_stable` per row. Separately, the stress test samples steps 1/2/8/32/200. "Pointer rows" is neither term clearly.

**Fix**: "200/200 arm rows (50 seeds × 4 arms)" per checkpoint; keep the stress test in the text (line 93) as the separate 200-step check.

### P2-6 Capture-cost arithmetic is right, but "measured" and gross-vs-net are loose

**Quote** (`main.tex:221`):
> "The measured median saving is 15.99 ms/token on GDN-340M (25.92 to 9.93) and 17.34 ms/token on Kestrel (27.28 to 9.94), so by arithmetic on the reported medians the capture cost is repaid within two decoded tokens, and a 16-token decode saves roughly 0.26–0.28 s."

**Evidence**:
- 25.92 − 9.93 = **15.99**; 27.28 − 9.94 = **17.34**.
- 2 × 15.99 = **31.98** ms and 2 × 17.34 = **34.68** ms, both > capture (19.5–23.8 ms in the amortization JSONs; paper says 20–25).
- 16 × 15.99 = **255.8** ms; 16 × 17.34 = **277.4** ms.
- The amortization artifacts independently give break-even 1.23–1.55 tokens, consistent with "within two".

**Issue**: 15.99/17.34 are differences of the two marginal medians, not median paired savings; and 0.26–0.28 s is gross of capture (net ≈0.23–0.26 s). The final sentence does say "derived estimate, not a separate measurement", but the same sentence starts with "measured".

**Fix**: "The difference of the reported medians is 15.99 … ; gross of capture, a 16-token decode saves roughly 0.26–0.28 s (≈0.23–0.26 s net). This is arithmetic on reported medians, not a separate measurement."

### P2-7 CV is undefined

**Quote** (`main.tex:161`): "The reported graph-path TPOT coefficient of variation (CV) is 0.13--0.15%."

**Evidence**: not stored in E32/E34. Recomputed from the v6/Kestrel confirmatory JSONs as the across-seed CV of graph-arm upper-median TPOT: **0.1473%** (GDN-340M) and **0.1281%** (Kestrel). The paper expands "CV" but not which quantity it varies over.

**Fix**: "the across-seed coefficient of variation of graph-arm TPOT is 0.13–0.15%".

### P2-8 CV is said to be "separated from 1"

**Quote** (`main.tex:173`): "If it were noise or one lucky run, the lower bounds (2.594/2.748) and the 0.13--0.15% graph-path CV would not be separated from 1."

**Evidence**: the confidence lower bounds are what exclude 1; a CV of 0.13% is a precision statement, not an interval.

**Fix**: "the 95% lower bounds (2.594/2.748) exclude 1, and graph-arm TPOT CV is 0.13–0.15%".

### P2-9 "a naive-capture arm would fail" is an untested prediction

**Quote** (`main.tex:31`, repeated at `:105`): "it would fail rather than yield a timing ratio".

**Evidence**: no failure control was run; Limitations says "We do not report a failure control for naive capture" (`main.tex:255`). Capturing an eager step can succeed and then replay stale state, which is a correctness failure rather than a crash.

**Fix**: "we did not run one: capturing an eager step that rebinds S/C would either fail to capture or replay stale state, so a timing ratio would not be interpretable."

### P2-10 "None of the four is sufficient alone" is asserted

**Quote** (`main.tex:105`): "None of the four is sufficient alone."

**Evidence**: no ownership ablation was run; the paper itself says "we do not report an ownership ablation" two sentences later.

**Fix**: "We designed the four as a conjunction; their individual contributions are not separately measured." Keep the illustrative examples as design rationale.

### P2-11 "48 independent per-layer buffers" counts two per layer

**Quote** (`main.tex:93`): "each layer owns one S buffer and one C buffer for the session (48 independent per-layer buffers rather than one contiguous block)".

**Evidence**: `StaticStateArena.__init__` allocates `S` and `conv_hist` per layer (`static_state_arena.py:51–54`): 24 layers × 2 = 48 tensors, i.e. two per layer.

**Fix**: "48 independent buffers (two per layer)".

---

## Check-by-check disposition

1. **Eq. (1)**: **PASS** against both kernel docstrings. `S̄ = exp(g) S`, `c_k = Σ (k2 k) S̄`, `δ = β(v − c_k)`, `o = c_q + (q·k)(q2·k2) δ`, `S' = S̄ + (k2 k) δ` all match. `κ = k2 ⊙ k` and `ρ = q2 ⊙ q` match. The two-pass baseline does read S twice; the fused kernel does one read and one write (see P2-1, P2-2 for wording).
2. **48 buffers / dual identity+data_ptr check**: **PASS**. `LayerBuffer` is `@dataclass(frozen=True)`; `_snapshot_ids` and `_snapshot_ptrs` record `id()` and `data_ptr()`; `pointer_stable()` checks both; `load_cache()` re-snapshots after `copy_`; the stress test samples 1/2/8/32/200. See P2-11 for the "per-layer" wording.
3. **Table `tab:contract`**: **PASS on numbers** — 200/200 (arm rows), 50/50, 5/5, 2.328/2.468 are all in E32/E34. The Lifetime row's evidence is the weak cell (P2-4); the 200/200 label should say "arm rows" (P2-5). The table does not duplicate the checkpoint table (`tab:models`); it does restate four numbers from Results, which is acceptable for a contract summary, but the evidence column should carry artifact-level evidence rather than the headline numbers where possible.
4. **"Why these four arms"**: **PASS**. A0 = two-pass + eager + reference conv; A1 = fused recurrent only (plus tile config); A2 = + fused conv; A3 = + capture/replay with identical kernels; the 1.2× gate (1.141/1.145) is above A2's CI upper bounds. No new result is implied. Only P2-3.
5. **"The decomposition rules out…"**: **PASS on numbers** — 1.13×, 2.594/2.748, 50/50, 5/5 all trace to E32/E34; CV traces to the confirmatory JSONs (P2-7). P2-8 is a wording fix.
6. **"Capture cost…"**: **PASS on arithmetic** (15.99, 17.34, 31.98/34.68 > 25, 255.8/277.4 ms). It is labelled derived, but see P2-6 for "measured" and gross-vs-net.

## Layout

- **No overfull boxes and no undefined references/citations.** `main.log` has only underfull `\hbox`/`\vbox` warnings; `main.blg` reports `warning$ -- 0`; the PDF text contains no `??`.
- **9 pages**, `main.pdf` 307,528 B, SHA verified. Content (Conclusion + Limitations) ends on p.8; References start on p.8 and finish on p.9. This satisfies "references start p.7 or later" and the 8-page content limit, but with **zero slack**: any further enrichment overflows into a ninth content page.
- Tables and Figure 1 fit within the text width; no float overflow.

## Style / story

- The additions read as one argument (ownership → address stability → replay), not padding; the new paragraphs are claim-first.
- **P1-1** is the only structural style problem: the Intro/Related front matter is roughly twice the 1.5-column budget.
- Minor repetition: the tile-configuration caveat appears three times (`main.tex:152, 155, 253`) and the 1.2× gate rationale twice (`:155, :161`). Trim one instance of each.
- Table `tab:contract` is a useful map, but its evidence column duplicates Results numbers; where possible cite artifacts instead (stress JSON, full-state v6, confirmatory v6/Kestrel) so the table adds traceability rather than a second copy of Table 3/4.

## Facts

**PASS.** No claim that the fused kernel is fastest (only "not which kernel is fastest"), no firstness claim ("We do not claim to be the first…" is an explicit disclaimer), quality non-inferiority is explicitly disclaimed in Abstract, Results, Conclusion and Limitations, and cross-architecture generality is explicitly ruled out ("not evidence of cross-architecture generality"). The scope is consistently two same-family D=256 checkpoints, batch-1, 16 decode tokens, one GPU.

---

**Verdict: FIX REQUIRED** — trim Introduction + Related Work to ≤1.5 columns (P1-1) and apply the P2 wording/evidence fixes; all numeric additions themselves check out.

---

## Re-audit after revision

**New PDF verified**: 9 pages, 307,234 B, SHA256 `57C9665E...971A0F9` (recomputed, matches). No overfull boxes, no undefined references or citations (`main.blg`: `warning$ -- 0`, no `??` in the PDF); the log has only underfull warnings. Content still ends on p.8, references p.8–9.

**P1**
- **P1-1: PARTIAL.** 805 words between `\section{Introduction}` and `\section{Methods}` (820 counting citation keys; 864 before). At 540 words/column: **1.49 columns, at target**. However, the compiled paper's columns hold ~325 words (cropped p.5 extraction: 331 left / 318 right), so the same text is **~2.5 columns**, and the physical span is p.1 line 031 → p.2 line 154 = 124 lines ≈ **2.7 columns**. I can confirm ≤1.5 only under the 540 convention, not for the compiled layout.

**P2**
- P2-1 query scale: **FIXED** (`:81` defines `q_t` as the L2-normalized query scaled by `D^{-1/2}`, and `v_t` as the value).
- P2-2 read/write wording: **FIXED** (`:90`: "reads $S$ once and writes it once in a single launch").
- P2-3 A1 wording: **FIXED** (`:155`: "A1 swaps in the fused recurrent kernel"); the tile-configuration disclosure is retained (`:152`, `:155`).
- P2-4 Lifetime evidence: **ADDRESSED** (`:117`: property "buffers outlive capture and replay", evidence "A3 replays 16 steps") — accurate and no longer circular, though still the thinnest evidence cell.
- P2-5 200/200 arm rows: **FIXED** (`:116`).
- P2-6 capture arithmetic: **FIXED** (`:221`): 15.99/17.34 ms; 0.26–0.28 s gross; 0.23–0.26 s net (16×15.99−25 = 230.8 ms, 16×17.34−20 = 257.4 ms). Residual nit: "median TPOT difference" is a difference of marginal medians, not a median of paired differences; the parenthetical makes the operation clear.
- P2-7 CV definition: **NOT FIXED at first use.** `:161` still reads "The reported graph-path TPOT coefficient of variation (CV) is 0.13--0.15\%."; the across-seed phrasing appears only later at `:173`. (Value re-verified from the confirmatory JSONs: 0.1473% / 0.1281%.)
- P2-8 "separated from 1": **PARTIAL.** `:173` now says "across-seed coefficient of variation on the graph path", but the CV is still conjoined with the lower bounds as something "separated from 1". The lower bounds exclude 1; a CV is not an interval.
- P2-9 naive-capture prediction: **UNCHANGED** (`:31`, `:105`: "would fail").
- P2-10 "None of the four is sufficient alone": **UNCHANGED** (`:105`).
- P2-11 "48 independent per-layer buffers": **UNCHANGED** (`:93`).

**New issue from the compression (minor)**
- `:31` "Systems work optimizes requests, KV caches, or static dataflow \cite{Kwo23,Ye25b,Gho25,Che18e}." — four citations, three objects: FlashInfer (attention calls) and PyGraph (graph coverage) no longer match the list. Fix: "...requests, KV caches, attention calls, or static graphs", or drop `Ye25b,Gho25` here.
- No duplicated sentences, broken references, or number drift found.

**Conclusion: 仍有问题 (partial).** The edits listed in the request are implemented correctly and introduce no LaTeX or numeric regressions; P1 is at target only under the 540 words/column convention, and P2-7/P2-8/P2-9/P2-10/P2-11 remain open.
