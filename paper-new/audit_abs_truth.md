# Abstract truth audit — `paper-new/main.tex`

**Date**: 2026-12-10
**Role**: read-only fact-checker for the Abstract only
**Scope**: the `\begin{abstract}` block (`main.tex` line 23). The rest of the paper was not reviewed here.
**Evidence**: `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`, `submission/artifacts/E34_KESTREL_RUNTIME_EVIDENCE.md`, and the body of `paper-new/main.tex`.

## Summary

| Severity | Count | Meaning |
|---|---|---|
| P0 | 0 | no false or contradicted number/claim found |
| P1 | 2 | attribution or ambiguity that overstates what the design identifies |
| P2 | 5 | precision/wording |

Every numeric token in the Abstract matches E32/E34 with the same meaning. The P1 issues are about what the numbers are said to establish, not about the values.

## 1. Number-by-number check

| Abstract | Evidence value | Source | Meaning in evidence | Status |
|---|---|---|---|---|
| `1.06--1.13x` | A1 1.056 (GDN) / 1.059 (Kestrel); A2 1.126 / 1.127 | E32 §4 table; E34 §5 table | kernel-fusion arms vs A0 | match as rounded min–max; endpoints come from different arms and checkpoints (P2-4) |
| `2.621x` | 2.621 [2.594, 2.650] | E32 §4 | A3/A0, GDN-340M | match |
| `2.782x` | 2.782 [2.748, 2.817] | E34 §5 | A3/A0, Kestrel | match |
| `2.328x` | 2.328 [2.306, 2.351] | E32 §4 cross-arm | A3/A2 (graph vs fused-conv) | match; base is not stated in the Abstract (P1-2) |
| `2.468x` | 2.468 [2.443, 2.495] | E34 §5 cross-arm | A3/A2 (graph vs fused-conv) | match; same issue |
| `50/50` | graph vs fused-conv: tokens, state-digest chain, first-logit SHA 50/50 | E32 §4; E34 §5 | agreement on 50 seeds | match |
| `5/5` | full-state check, 5 seeds, max rel-L2 0.0, SHA equal | E32 §2/§5; E34 §4/§6 | graph vs A2 exactness | match |
| `50 paired seeds` | 50 unique seeds per checkpoint, paired per-seed ratios | E32 §4; E34 §5; `main.tex` line 161 | per-checkpoint count | match, but the Abstract does not say “per checkpoint” (P2-3) |

## 2. Claim-by-claim (the seven requested checks)

1. **Numbers.** All seven pass (table above). No number is composed across experiments in the Abstract: 2.621 and 2.782 are directly measured A3/A0 aggregates, and 2.328/2.468 are directly measured A3/A2 aggregates.

2. **“over a two-pass eager baseline that shares the same state pool”** — **true.** `main.tex` line 152: A0 is “the two-pass Triton recurrent baseline with eager launch”, and “The fixed-address state pool, static token buffer, and in-place updates are common to all arms.” E32 §1 also lists the fixed-address `StaticStateArena` as common.

3. **“graph replay alone contributes 2.328x/2.468x”** — the values are A3/A2, not A3/A0 (E32 §4/E34 §5 “graph vs fused_conv_eager”; `main.tex` line 170 “A2→A3 graph replay contributes”). The sentence is **ambiguous**: it follows the A3/A0 totals and does not name its base, so a reader can read the increment as measured against the eager baseline. P1-2.

4. **“Existing work attacks this chain from two sides …” / “serving systems optimize other objects”** — supported in substance by Related Work: kernel work targets the inside of a step (§Kernel efficiency), and serving/graph systems optimize “requests, KV caches, scheduling, and placement” with “objects … requests, KV pages, calls, and static graphs” (§Serving and graph systems, line 73). The dichotomy is a compression, not an over-generalization of those two sides, but it omits the paper’s own “Stateful alternatives” class (Capsules et al.) and is unhedged. P2-1.

5. **“Neither side treats the per-token lifetime of the recurrent state as the object to fix”** — consistent with the paper’s scoping in substance: Related Work says Capsules binds recurrent/convolution state but “its target is snapshot/restore and first-token latency” (line 75), and “to our knowledge none isolates the per-token ownership cost”. The Abstract **overstates by absoluteness**, not by object: it drops the paper’s “to our knowledge” hedge and the two-sided frame hides the closest class. P2-1.

6. **“fusion alone gives only 1.06--1.13x, which locates the wall in ownership rather than arithmetic”** — **over-claims.** The design holds ownership fixed across all arms (A0 already uses the pool), so the plateau supports “not arithmetic” but not “ownership”. `main.tex` line 105: “we do not report an ownership ablation: A0 already uses the same pool”; line 170: “this ablation does not separately estimate its additive contribution”; line 255: ownership claims come from the address contract, “not from two controlled comparisons.” Launch/Python-dispatch removal is an equally consistent explanation. P1-1; minimal truthful wording: “so the wall is not kernel arithmetic.”

7. **“We report decode-only results and do not establish quality non-inferiority”** — **correct boundary.** `main.tex` line 167: decode-only numbers exclude prefill, loading, capture, tokenization, scheduling; line 247: “We do not claim quality non-inferiority”; line 255 scopes exactness to graph vs fused-conv and limited full-state seeds.

## 3. Issues

### P1

**P1-1. The fusion plateau is said to locate the wall in ownership, but no ownership contrast exists.**
> “We first fuse the recurrent update and the short convolution; fusion alone gives only 1.06--1.13$\times$, which locates the wall in ownership rather than arithmetic.”

Evidence: A1/A2 = 1.056/1.059 and 1.126/1.127 (E32 §4, E34 §5); A2→A3 = 2.328/2.468. All arms, including A0, already use the same fixed-address pool (`main.tex` line 152), and the paper explicitly does not estimate ownership’s additive contribution (lines 105, 170, 255). The measured contrast is kernel fusion vs graph replay, not ownership vs no ownership.

Replacement (minimal):
> “We first fuse the recurrent update and the short convolution; fusion alone gives only 1.06--1.13$\times$, so the wall is not kernel arithmetic.”

If the ownership thesis must remain in the sentence:
> “…which points to state ownership as what makes the remaining gain replayable, not to arithmetic.”

**P1-2. “graph replay alone contributes 2.328x/2.468x” does not name its base; it is A3/A2.**
> “…it reaches 2.621$\times$ and 2.782$\times$ decode time per output token (TPOT) speedups over a two-pass eager baseline that shares the same state pool; graph replay alone contributes 2.328$\times$/2.468$\times$.”

Evidence: E32 §4 and E34 §5 list 2.328/2.468 as “graph vs fused_conv_eager” (A3/A2), while 2.621/2.782 are A3/A0. The body (line 170) and Conclusion (line 247) both say “graph replay on A2”. The Abstract’s “alone” plus the unstated base invites reading 2.328 as replay-vs-A0.

Replacement:
> “… over a two-pass eager baseline that shares the same state pool; graph replay on A2 (A3/A2) contributes 2.328$\times$/2.468$\times$.”

### P2

**P2-1. Unhedged literature absolutes and a non-exhaustive “two sides” framing.**
> “Existing work attacks this chain from two sides … Neither side treats the per-token lifetime of the recurrent state as the object to fix.”

Evidence: `main.tex` line 75 acknowledges Capsules as the closest system (binds recurrent and convolution state; targets snapshot/restore and first-token latency), hedges with “to our knowledge”, and says “We do not claim to be the first to place recurrent state in a CUDA Graph.” The Abstract’s claim is consistent with that scoping, but the hedge is missing and the two-sided frame excludes the stateful-alternatives class.

Replacement:
> “Existing work attacks this chain mainly from two sides … To our knowledge, neither side treats the per-token lifetime of the recurrent state as the object to fix; the closest systems target snapshot/restore or first-token latency.”

**P2-2. “recurrent linear-attention models” plus a short-convolution history generalizes beyond the paper’s scope.**
> “Batch-1 decoding of recurrent linear-attention models updates a fixed-shape state $S$ and a short-convolution history $C$ at every token…”

Evidence: the paper’s scope is Gated DeltaNet with convolution width 4 (`main.tex` line 81, Table 1); a short-convolution history is architecture-specific, not a property of every recurrent linear-attention model.

Replacement:
> “Batch-1 decoding of recurrent linear-attention models with short convolutions updates …”

**P2-3. Seed counts are per checkpoint, but the Abstract does not say so.**
> “On two pinned D=256 Gated DeltaNet checkpoints and 50 paired seeds … Graph and fused-conv agree on 50/50 seeds, and an independent 5/5 full-state check is exact.”

Evidence: E32 §4 uses seeds 20266802–51 and E34 §5 uses 20266402–51 — 50 per checkpoint; full-state is 5 seeds per checkpoint (E32 §2, E34 §4/§6). `main.tex` line 161: “Each checkpoint uses 50 unique seeds plus five full-state seeds.”

Replacement:
> “On two pinned D=256 Gated DeltaNet checkpoints and 50 paired seeds per checkpoint … Graph and fused-conv agree on 50/50 seeds for each checkpoint, and an independent 5/5 full-state check per checkpoint is exact.”

**P2-4. The 1.06–1.13 range is a cross-arm, cross-checkpoint min–max.**
> “fusion alone gives only 1.06--1.13$\times$”

Evidence: 1.06 is GDN A1 (1.056); 1.13 is Kestrel A2 (1.127). It is not a per-arm or per-checkpoint range. The values are correctly rounded, but the label “fusion alone” hides that the low and high ends come from different configurations.

Replacement:
> “kernel fusion (A1/A2) gives 1.06--1.13$\times$”

**P2-5. Rounded-factor multiplication does not reproduce the Kestrel total exactly.**
> “it reaches … 2.782$\times$ … ; graph replay … contributes … 2.468$\times$.”

Evidence: 1.127 × 2.468 = 2.7814, which rounds to 2.781, not the displayed 2.782; the body (line 170) notes that 2.621/2.782 come “from unrounded factors.” The Abstract asserts no product, so this is not a violation, but the juxtaposition invites the multiplication.

Optional replacement: keep the numbers and add “(totals from unrounded factors)”, or avoid placing the increment and the total in a way that suggests an exact rounded product.

## 4. Red-line checklist

- **“first”** — present only as a procedural adverb (“We first fuse the recurrent update…”), not as a priority claim. No change required; “We fuse…” removes even the token.
- **“all linear attention”** — not claimed. The only class-wide statement is the setup sentence, flagged in P2-2.
- **Cross-architecture claim** — none. The Abstract scopes results to “two pinned D=256 Gated DeltaNet checkpoints”.
- **Quality claim** — none; the final sentence disclaims non-inferiority. “Exact” refers to numerical equality (rel-L2 0.0), not quality.
- **Number composed across experiments** — none asserted; all headline values are directly measured. Only the display-rounding risk of P2-5 remains.

## 5. Verdict

REWRITE

## 6. Re-check after rewrite (2026-12-10)

Build checked: `paper-new/main.pdf` is 9 pages (9 `/Type /Page` objects), 306,847 bytes, SHA256 `0FECBFE8B4ED220A8990D51E1825AED8F866FC72D632C5AE766EEDC50A1432FB` — matches the stated build. No number in the rewritten Abstract changed; all still match E32/E34.

- **P1-1: resolved.** The Abstract now says “…so the wall is not kernel arithmetic” and no longer claims that ownership was isolated as the cause. “We therefore fix all four decisions” reads as a design rationale, not a measured ownership effect.
- **P1-2: resolved.** “graph replay on A2 contributes 2.328×/2.468×” names the A3/A2 base.
- **P2-1: acceptable.** “To our knowledge” hedges the absolute, and “steady-state decoding” narrows it consistently with the paper’s scoping of Capsules (snapshot/restore, first-token latency). The closest-work sentence is still absent, but the claim is no longer stated as fact.
- **P2-2: resolved** by “with short convolutions”.
- **P2-3: resolved** by “(50 paired seeds each)”; the later 50/50 is per checkpoint by context.
- **P2-4: remains (P2).** “1.06–1.13×” is still an unlabeled cross-arm/cross-checkpoint min–max (1.056 GDN A1 to 1.127 Kestrel A2). Optional: “kernel fusion (A1/A2) gives…”.
- **P2-5: remains (P2).** Rounded factors still do not reproduce 2.782 exactly (1.127 × 2.468 = 2.7814); no product is asserted, so this is not a red-line violation.
- **New (P2):** “steady-state decoding” occurs only in the Abstract and is not defined in the body. Define it once or use “per-token decoding after prefill”.
- **New P0/P1: none introduced.**

PASS (optional P2s only: range label, rounded-product parenthetical, steady-state definition).
