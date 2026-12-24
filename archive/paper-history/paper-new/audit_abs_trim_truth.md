# Abstract fact-check: trim/truth diff (`paper-new/main.tex` Abstract)

**Role**: read-only fact-checker subagent.
**Scope**: Abstract only (main.tex line 23), plus body/experiment evidence consulted to verify it.
**Date**: 2026-12-10.

## Build identity (verified)

| Item | Expected | Observed |
|---|---|---|
| File | `D:\experiment-tzh\paper-new\main.pdf` | exists |
| Size | 325,923 bytes | 325,923 bytes |
| SHA256 | `C825F285EAF790DC78F80DD043D231895422B2EB670A7C611C219506B0534812` | `C825F285EAF790DC78F80DD043D231895422B2EB670A7C611C219506B0534812` |
| Pages | 10 | per build under audit |

The source under audit is `paper-new/main.tex`; the Abstract is line 23.

**Evidence consulted**: `EXPERIMENT_LOG.md` E33 (lines 493-513), `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`, `submission/artifacts/E34_KESTREL_RUNTIME_EVIDENCE.md`, and the body of `paper-new/main.tex` (Intro line 37; Methods lines 90-102; Results lines 173-217; Limitations lines 243-245; Conclusion line 237). `PAPER_DRAFT.md` red lines were checked for the no-quality-claim requirement.

## Clause 1

**Old**: "but graph replay needs stable addresses while in an unmodified eager path S, C, the token tensor, and logits can be rebound every step"

**New**: "but replay needs stable addresses, and unmodified eager decoding can rebind S, C, the token tensor, and logits every step."

**Assessment**:

- "replay needs stable addresses": supported. The paper's own mechanism statement is that a graph records device pointers, not Python objects (main.tex:31 "replay records device pointers, not Python objects"; main.tex:93 "a graph records device pointers; replay then writes the captured buffer..."). Dropping "graph" before "replay" is a compression, not a broadening: bare "replay" already means graph replay throughout the body (main.tex:102, 237), and the preceding clause is explicitly about graph systems. No claim strengthened.
- "unmodified eager decoding can rebind S, C": supported. main.tex:93 "Eager decode may create new state tensors or point $S/C$ at new objects"; main.tex:237 "in an unmodified eager path, $S/C$ and the token tensor can be created or rebound every step."
- "the token tensor": supported. main.tex:96 "The token tensor is a second source of churn: if it is created per step, the graph captures an address that the next eager step does not use"; all four arms use a fixed 1x1 int64 token buffer.
- "and logits": supported. main.tex:96 "Inside the step, ... the graph path writes logits to a fixed output tensor; eager arms still allocate logits per step, so the address contract covers cross-step $S/C$ and the input token, not every temporary."
- Hedge level: unchanged. The old wording "can be rebound" is preserved as "can rebind"; the body's strongest statement is also "can" (main.tex:237) with "may" at main.tex:93. The abstract does not assert rebinding always happens, only that it can, which matches the paper's hedge.

No P0/P1/P2.

## Clause 2

**Old**: "Graph and fused-conv agree on 50/50 seeds, and an independent 5/5 full-state check is exact. Results are decode-only; no quality claim."

**New**: "Graph and fused-conv agree on 50/50 seeds, an independent 5/5 full-state check is exact, and results are decode-only with no quality claim."

**Assessment**: a pure sentence merge; the three conjuncts are semantically identical to the old text. Each conjunct is supported:

- "Graph and fused-conv agree on 50/50 seeds": E32 §4 "graph vs fused_conv_eager tokens, state-digest chain, first-logit SHA **50/50**"; E34 §5 same; main.tex:203 "the graph and fused-conv paths agree on generated tokens, the per-layer state digest, and the first-logit SHA on 50/50 seeds"; Table (main.tex:214) 50/50 for both checkpoints.
- "an independent 5/5 full-state check is exact": E32 §3 full-state v6, 5 seeds 20266902-06, "all SHA equal, max rel-L2 **0.0**"; E34 §4 full-state WP3, 5 seeds 20267202-06, rel-L2 **0.0**; gate docs record full-state 5/5. "Independent" is justified: the full-state seeds are disjoint from the 50 confirmatory seeds, and main.tex:203/caption line 208 describe it as a separate full-tensor check against A2 (600 S, 600 C, 25 logits comparisons SHA-equal, max rel-L2 0.0), stronger than the 50-seed digest chain. "Exact" is consistent with rel-L2 0.0.
- "results are decode-only with no quality guarantee": main.tex:37 "Results are decode-only on two same-family checkpoints; we make no quality claim"; main.tex:173 excludes prefill, model loading, capture, tokenization, scheduling; main.tex:237 and 245 repeat the no-quality-claim scope. Matches red line 7 of PAPER_DRAFT.md (non-inferiority unproven, stated in abstract and limitations).

No P0/P1/P2.

## Number ledger (all unchanged)

| Number in Abstract | Abstract context | Source value | Match |
|---|---|---|---|
| 1.06-1.13x | fusion-only range | E32 1.056x / 1.126x; E34 1.059x / 1.127x; body 1.06-1.13 (main.tex:176) | yes |
| 2.621x | total over A0, GDN-340M | E32 [2.594, 2.650]; E33 WP5 v6; main.tex:173/196 | yes |
| 2.782x | total over A0, Kestrel | E34 [2.748, 2.817]; main.tex:173/196 | yes |
| 2.328x | A2->A3 graph increment, GDN-340M | E32 graph vs fused_conv_eager [2.306, 2.351]; main.tex:176/197 | yes |
| 2.468x | A2->A3 graph increment, Kestrel | E34 [2.443, 2.495]; main.tex:176/197 | yes |
| 50/50 | graph vs fused-conv correctness | E32/E34 correctness; main.tex:203/214 | yes |
| 5/5 | full-state check | E32/E34 full-state; main.tex:203/217 | yes |

"50 paired seeds each" matches E32 seeds 20266802-51 and E34 seeds 20266402-51; "two same-family D=256 Gated DeltaNet checkpoints" matches Kestrel being a GDN-340M fine-tune (E34 header). Checkpoint order (2.621 before 2.782, 2.328 before 2.468) is consistent throughout.

## Findings

- **P0**: none.
- **P1**: none.
- **P2**: none.

## Verdict

**PASS** - both changed clauses are truth-preserving compressions; all numbers are unchanged and trace to E32/E34 and the body; no claim is strengthened and the "can" hedge is preserved.

**Update (2026-12-10, build 325,911 B, SHA256 `3C9BC061130549DCB6C5F3F32F56F85A562B5C250A29190C822EDA4F9005D4D0`)**: TPOT phrasing "2.621x and 2.782x decode time per output token (TPOT) speedups over" -> "2.621x and 2.782x speedups in decode time per output token (TPOT) over" is grammar-only; 2.621/2.782 and their two-pass-eager A0 attribution are unchanged, as are 2.328/2.468, 50/50, 5/5, and 1.06-1.13; no new P0/P1 - PASS. (Note: the second clause now reads in its split-sentence form - "..., and an independent 5/5 full-state check is exact. Results are decode-only; we make no quality claim." - which is semantically identical to the merged form audited above.)

**Update (2026-12-10, build 325,918 B, SHA256 `ED14C0E3C389B7C81859B12D4BD35209598E5C864CA4E9D367E717A90F0A461D`)**: "reaches" -> "achieves" before 2.621x/2.782x is a synonym swap; numbers, checkpoint ordering, and two-pass-eager A0 attribution are unchanged (1.06-1.13, 2.328/2.468, 50/50, 5/5 also unchanged); no new P0/P1 - PASS.
