# Writing Report: StateArena ACL 2027 Draft

This report follows the `bestpaper-writing` workflow. It records the claim, the evidence map, the checker results, and the items that still need author confirmation. It is not part of the paper PDF.

## 1. Claim and positioning

**Claim.** We show that a fixed-address recurrent-state arena, combined with a persistent device token buffer, in-place state and convolution-history updates, a fused short-convolution path, and CUDA Graph replay, makes batch-1 Gated DeltaNet decoding graph-safe and reduces decode TPOT by 2.62x on GDN-340M and 2.78x on Kestrel, without changing the recurrence.

**Tension type.** Capability missing: CUDA Graph replay requires stable addresses, while eager recurrent decode rebinds state as values change. Fusing one kernel does not remove the state-lifecycle problem.

**Insight.** Across tokens, the shape and capacity of the recurrent state and convolution history do not change; only their values change.

**Handle.** StateArena.

**Closest work.** Execution-State Capsules (graph-bound execution-state checkpoint/restore), PyGraph (PyTorch CUDA Graph eligibility), FlashInfer (graph-friendly attention workspace), MPK/Ada-MK (mega-kernels), FlashFormer (whole-model low-batch kernels), DeltaLog/ReplaySSM (state materialization/caching). The draft states a checkable difference for each: GDN steady-state decode TPOT, dense recurrence unchanged, in-place S/conv history, two independently pinned D=256 checkpoints, SM86 batch-1.

## 2. Claim map

| Claim | Evidence | Location |
|---|---|---|
| GDN-340M decode TPOT 2.621x [2.594, 2.650], 50 seeds | `gdn340m_confirmatory_v6_50seed_20261209_030655.json`; gate v6 | Abstract, Intro, Results, Conclusion |
| Kestrel decode TPOT 2.782x [2.748, 2.817], 50 seeds | `kestrel_confirmatory_50seed_20261209_034848.json`; gate | Abstract, Intro, Results, Conclusion |
| A1/A2/A3 decomposition 1.056/1.126/2.621 and 1.059/1.127/2.782 | same confirmatory JSON; A3/A2 2.328/2.468 | Results Table 2 |
| Graph vs fused-conv 50/50; baseline divergence 1/50 at seeds 20266841/20266448 | confirmatory JSON; gate | Results Table 3 |
| Full-state 5/5, max rel-L2 0, steps 1/2/4/8/16 | full-state v6 and Kestrel WP5 JSON | Results Table 3 |
| 200/200 pointer/finite rows; peak 1,658 MiB | confirmatory JSON | Experiment, Results Table 3 |
| E36 exploratory request 1.007-1.386x; tensor-staging sensitivity 1.007-1.349x | six `*_real_request_L*.json`; E36 evidence doc | Results Table 4, Limitations |
| Indices 29/29 and 21/21; checkpoint/tokenizer SHA | manifests v4/v1, provenance | Experiment |

## 3. Checker results

- `check_draft.py` on Abstract + Introduction: **0 errors**, 2 warnings.
  - Warnings: introduction has a slightly high share of aphoristic contrasts and short sentences. The contrasts carry the capability-missing tension; short sentences are the intended pivot sentences. No fix required for correctness.
- `check_figures.py main.tex`: **0 errors, 0 warnings**.
- Compile: 7 pages, 0 overfull boxes, 0 undefined citations/references.
- Abstract: 162 words, within the 150-200 target.
- References start on page 6; content is within the ACL 2027 eight-page limit.

## 4. Figure and table plan

| Item | Content | Status |
|---|---|---|
| Figure 1 | Eager state rebinding vs fixed-address arena + graph replay | Drawn in TikZ; caption checked |
| Table 1 | Checkpoints, geometry, peak allocation | Filled from manifests |
| Table 2 | A0-A3 absolute TPOT and paired speedups | Filled from 50-seed JSON |
| Table 3 | Correctness, full-state, health, peak | Filled from gate/full-state JSON |
| Table 4 | E36 exploratory request speedups | Filled from six E36 JSON |

## 5. Notes for the Limitations section

- The runtime accelerates decode only; prefill is not accelerated.
- Two same-family D=256 checkpoints, one RTX 3050 Ti 4GB, batch=1, 16 decode tokens.
- E36 is single-text, one measurement per cell, no prompt-level CI; tensor staging and tokenizer loading are outside the request total.
- Exactness is limited to graph vs fused-conv eager and five full-state seeds; no broad quality non-inferiority.
- Future work: D=256 chunkwise/tiled prefill on SM86, state initialization, multi-text/multi-length/multi-GPU evaluation.

## 6. Author confirmation items

1. GDN-340M/Kestrel model-card, license, authors, and final citation format.
2. Driver/CUDA/PyTorch/Triton versions and GPU clock/power state for reproducibility.
3. Exact confirmatory prompt seed semantics and token source.
4. Timing boundary: synchronization points, argmax, static token write; absolute TPOT must be reproducible.
5. Definition of the 50-seed state-chain digest and the full-state tensor comparison path.
6. E36 tensor-staging term: intentional one-time startup or a timing omission; state the warm/cold boundary explicitly.
7. Full-text novelty check of Execution-State Capsules, PyGraph, FlashInfer, MPK, FlashFormer, DeltaLog, ReplaySSM before submission; refresh search one week before the deadline.
8. ACL 2027/ARR page limit, Limitations, anonymity, Responsible NLP checklist, and service-contributor rules at submission time.

## 7. What changed from the old draft

- New runtime-systems story; the old attribution/protocol framing and E4/Phase I numbers are not in the new paper.
- Six main sections exactly as requested; no subsections.
- Added graph-safe state lifecycle method, four-arm decomposition, exactness boundary, and E36 exploratory request table.
- Corrected E4-style metric-label ambiguity by not using E4; Phase III numbers are geometric means with separate conventional-median sensitivity.
- Added the required Limitations section before References.
- 60-reference catalog used as a candidate pool; 32 cited keys in the draft.
