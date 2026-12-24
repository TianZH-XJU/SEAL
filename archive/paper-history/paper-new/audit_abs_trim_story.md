# Abstract storytelling audit (paper-new)

**Scope:** only the Abstract of `paper-new/main.tex` (ll. 22-24).
**Build checked:** `main.pdf`, 10 pages, 325,923 bytes, SHA256 `C825F285EAF790DC78F80DD043D231895422B2EB670A7C611C219506B0534812`. The size and hash match the supplied build, and page-1 text extracted with `pdftotext` matches the .tex abstract (line-wrapped; the extractor renders one en dash as `?`). The reviewed text is therefore the built text.

## Sentences as reviewed

| # | Words | Sentence | Function |
|---|---:|---|---|
| S1 | 27 | Batch-1 decoding of recurrent linear-attention models with short convolutions updates a fixed-shape state $S$ and a history $C$ every token, leaving a long chain of small launches. | workload |
| S2 | 33 | Existing work attacks it with faster kernels or with graph and serving systems, but replay needs stable addresses, and unmodified eager decoding can rebind $S$, $C$, the token tensor, and logits every step. | two camps + shared assumption |
| S3 | 21 | To our knowledge, neither side treats the per-token lifetime of the recurrent state in steady-state decoding as the object to fix. | gap |
| S4 | 12 | We present StateArena, built on *state ownership*: allocation, lifetime, writer, and binding. | announcement |
| S5 | 22 | We first fuse the recurrent update and the short convolution; fusion alone gives only 1.06-1.13$\times$, so the wall is not kernel arithmetic. | finding (turn) |
| S6 | 25 | We therefore fix all four decisions per session in StateArena: per-layer fixed-address buffers (allocation), a session-long pool (lifetime), in-place kernels (writer), and one capture (binding). | mechanism |
| S7 | 39 | On two same-family D=256 Gated DeltaNet checkpoints (50 paired seeds each), it reaches 2.621$\times$ and 2.782$\times$ decode time per output token (TPOT) speedups over a two-pass eager baseline sharing the same state pool; graph replay on A2 contributes 2.328$\times$/2.468$\times$. | result |
| S8 | 22 | Graph and fused-conv agree on 50/50 seeds, an independent 5/5 full-state check is exact, and results are decode-only with no quality claim. | correctness + scope |

Total: **201 words, 8 sentences**, average 25.1 words/sentence.

## 1. Move check

| Move | Where | Present | Quality |
|---|---|---|---|
| Workload | S1 | yes | Real workload, not a field. The cost ("a long chain of small launches") is qualitative; the intro's "on the order of one hundred per token" is not in the abstract. |
| Two camps | S2a | yes | Kernel line vs. graph/serving line. Both camps share one clause and one limitation; they are not given separate sentences. |
| Gap | S2b + S3 | yes | Specific and mechanism-level: replay needs stable addresses, eager rebinding breaks them, and neither side owns the state's lifetime. S3 is the sharpest formulation. |
| Announcement | S4 | yes | Names StateArena and the ownership framing. |
| Finding | S5 | yes | The turn is quantitative: fusion plateaus at 1.06-1.13$\times$, so arithmetic is not the explanation. |
| Mechanism | S6 | yes | Four decisions map one-to-one onto the four ownership terms. |
| Result | S7 | yes | Checkpoints, seeds, baseline, total speedup, and the graph-only contribution. |
| Scope | S8 | yes | Decode-only, no quality claim; merged with correctness. |

**All eight moves are present.** The strongest moves are S5 (the finding that motivates the design) and S6 (mechanism as four named decisions). The weakest is S2's compression of the two camps into one sentence, and S8's merged close.

## 2. Length check

- **Sentences: 8**, by terminal punctuation. This is not 9; splitting at the two semicolons (S5, S7) would give 10. The reported 9 does not match the current text under either rule.
- **Words: 201** by whitespace tokenization (after expanding `\emph` and stripping `$`). Excluding the eight LaTeX-math tokens gives 193; a tokenizer that also drops `D=256` would give 192. The reported ~192 is therefore consistent with a math-excluding count.
- **Exemplar range** (`ACL_100_WRITING_STYLE.md`): 122-206 words at 10-90%, mean 164.9, median 166.5; 4-9 sentences, mean 7.1. The abstract is **inside the band but at the long end** (about the 90th percentile for words), with an average sentence length of 25.1 against the corpus mean of 25.8. That is a normal ACL profile, not an outlier.
- No trim is required. If a shorter abstract is wanted, the cheapest six words are S4's ": allocation, lifetime, writer, and binding", which S6 repeats in parentheses.

## 3. Changed clause 1 (S2): address stability and eager rebinding

> "Existing work attacks it with faster kernels or with graph and serving systems, but replay needs stable addresses, and unmodified eager decoding can rebind $S$, $C$, the token tensor, and logits every step."

- **Does it work?** Yes. It upgrades the gap from "these systems do not handle state" to a concrete mechanism: replay requires stable addresses, and eager decoding recreates or re-points exactly the four objects that S6 later fixes. The four-object list also sets up the four ownership decisions, so the clause earns its length.
- **Readability:** the sentence is 33 words and chains "but ... and ...", so the causal link is implied rather than stated. A tighter version keeps the content and makes the link explicit: "..., but replay needs stable addresses that unmodified eager decoding does not provide: it rebinds $S$, $C$, the token tensor, and logits every step."
- **Minor:** "attacks it" has the launch chain as antecedent, which is acceptable. "Rebind logits" is slightly odd (logits are outputs), but it is accurate to eager allocation.
- **Structural note:** each camp still does not get its own limitation sentence. If you want the exemplar pattern ("PEFT achieves X. However, PEFT requires Y."), that costs roughly ten words; it is not required.

## 4. Changed clause 2 (S8): the merged close

> "Graph and fused-conv agree on 50/50 seeds, an independent 5/5 full-state check is exact, and results are decode-only with no quality claim."

- **Does it cram?** Mildly. It carries two functions (correctness evidence; scope) in three clauses. It reads as a closing series, and scope in final position is right, so it is not badly crammed. But it is the weakest sentence in the abstract: the first two independent clauses are joined by a bare comma, "results are decode-only" is clipped, and the no-quality-claim red line is the least emphasized item in the sentence.
- **Fix A (keep 8 sentences, same word count):** "Graph and fused-conv agree on 50/50 seeds, and an independent 5/5 full-state check is exact; results are decode-only, with no quality claim."
- **Fix B (restore 9 sentences, 202 words):** "Graph and fused-conv agree on 50/50 seeds, and an independent 5/5 full-state check is exact. Results are decode-only; we make no quality claim." This mirrors the intro's closing sentence and gives the red line its own sentence. Recommended if the 9-sentence shape was intended.
- Both stay inside 122-206 words. Fix A is safer on length; Fix B is stronger storytelling.

## 5. Sentence jobs

Every sentence has a job (table above). Nothing is decorative or off-topic.

Two overlaps are intentional, not jobless:

- S2b and S3 both do gap work: S2 gives the concrete failure (unstable addresses, rebinding), S3 gives the conceptual missing object (lifetime). Keep both; S3 is the sentence a reviewer will quote.
- S4 and S6 both list the four terms: S4 announces the framing, S6 instantiates it. Defensible echo; it is also the first thing to cut if length matters.

S7 is the longest sentence (39 words) and has a grammatical snag: "reaches 2.621$\times$ and 2.782$\times$ decode time per output token (TPOT) speedups". Prefer "reaches TPOT speedups of 2.621$\times$ and 2.782$\times$ over ..." or "reaches 2.621$\times$ and 2.782$\times$ speedups in decode time per output token (TPOT)". Also "graph replay on A2 contributes" would be clearer as "of which graph replay (A3 over A2) contributes".

## 6. Copying from exemplars

None found. There is no verbatim or near-verbatim overlap with the QST, DSD, or SWS abstracts; the only shared strings are generic academic phrasing ("We present", "To our knowledge"). The abstract follows the recommended move order from `ACL_100_WRITING_STYLE.md` (workload -> camps -> gap -> method -> result -> scope), which is structural imitation by design, not textual copying. The four-term ownership list is the paper's own coinage.

## 7. Concrete fixes, in priority order

1. **S8 (recommended):** use Fix B to restore 9 sentences and isolate the scope claim, or Fix A to keep 8 sentences and fix the punctuation.
2. **S7 (recommended):** rephrase the TPOT clause and say what the 2.328$\times$/2.468$\times$ is measured against.
3. **S2 (optional):** make the causal link explicit with "stable addresses that unmodified eager decoding does not provide: it rebinds ..."; give each camp its own limitation only if you accept the extra words.
4. **S4 (optional, only if trimming):** drop the four-term list, since S6 repeats it.
5. **S1 (optional):** if you trim S4, spend the words on the concrete launch cost from the intro.

## Verdict

**REWRITE** (targeted: S8; S7 phrasing recommended). The abstract has all eight moves, sits inside the exemplar length band, has no jobless sentence, and copies nothing from the exemplars. The two changed clauses survive the trim; the only regression is the merged close, where correctness and scope become a loose three-item series and the scope claim loses the emphasis it has in the introduction. Everything else passes.

**Re-check (2026-12-10):** main.pdf 325,919 bytes / SHA256 60BB32AE… matches; abstract is 9 sentences / 202 words; the S8 split resolves the three-item pile-up; no new P0/P1 (S7 TPOT phrasing remains an optional P2) → **PASS**.

**Re-check 2 (2026-12-10):** main.pdf 325,911 bytes / SHA256 3C9BC061… matches; S7 now reads "2.621× and 2.782× speedups in decode time per output token (TPOT) over …", which is clearer (the numbers now attach to "speedups", not "decode time"); still 9 sentences / 203 words; no new P0/P1 → **PASS**.

**Re-check 3 (2026-12-10):** main.pdf 325,918 bytes / SHA256 ED14C0E3… matches; "achieves … speedups" is more idiomatic than "reaches … speedups"; still 9 sentences / 203 words; no new P0/P1 → **PASS**.
