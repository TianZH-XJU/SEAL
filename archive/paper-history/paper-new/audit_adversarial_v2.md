# Adversarial Re-Review (v2): StateArena

**Paper:** *StateArena: State Ownership for Graph-Replayable Recurrent Decoding*
**Stance:** Fresh, skeptical ACL reviewer. I judge the revision in the requested order: framing, significance, novelty, evidence, what survives. I do not re-litigate issues the revision actually fixed.
**Revision under review:** ownership reframed as a precondition; Limitations expanded (no library graph-capture baseline; only GDN at D=256); request study moved to an appendix; front matter tightened.

**Bottom line.** The revision is a real improvement in honesty, and the one clean measurement in the paper is strong: graph replay on the same kernels and the same state pool gives 2.328×/2.468× over eager, with full-tensor exactness against A2. But the revision adds no evidence, and the ACL significance remains thin: two same-family 256-dim checkpoints, one 4GB laptop GPU, batch 1, 16 random-token decode steps, no NLP task, no quality evaluation, and a request-level study that the paper itself says is indistinguishable from 1.0× at the low end. The measured contribution is now clearly *replay*, not *ownership*. I recommend **weak reject** at ACL; at a systems venue I would lean **weak accept** after the front-matter reframe below.

---

## 1. Framing

**Question:** Does the paper now avoid claiming an ownership effect it did not isolate? Is the remaining claim (graph replay on a state-owned runtime) clear and defensible?

### Fixed

§5.2 now states: *"Ownership is a precondition for replay legality, not an isolated additive factor."* That is the concession the prior review's central objection demanded, and it appears in the results section rather than being buried in Limitations. §3.6 adds that the four-arm design holds the ownership contract fixed *"so that the measured differences come from kernels and from replay, not from ownership,"* and explains why no ownership ablation is reported. On this reading the title ("State Ownership for Graph-Replayable Recurrent Decoding") and the abstract's "built on state ownership" are enabling claims, not causal ones. That is defensible.

### Remaining problems

1. **The abstract still makes a priority claim the paper's own related work qualifies.** It says: *"To our knowledge, neither side treats the per-token lifetime of the recurrent state in steady-state decoding as the object to fix."* But §2.4 says Execution-State Capsules *"binds recurrent and convolution state into static buffers with captured plans."* The "steady-state decoding" qualifier narrows the claim, but the sentence still reads as a priority claim over ESC, and a reviewer who knows ESC will notice the tension. The related work now has the right, weaker formulation: *"none of these systems measures graph replay against the kernel-fusion plateau; we do not claim to be the first to place recurrent state in a CUDA Graph."* The abstract should use that formulation.

2. **§5.1 still attributes the product to the named system.** *"StateArena cuts decode TPOT by 2.6–2.8× on both checkpoints."* If StateArena is the full runtime this is technically true, but the number is the product of the kernel-path change and replay. The abstract is more careful (*"over a two-pass eager baseline sharing the same state pool; graph replay on A2 contributes 2.328×/2.468×"*). §5.1 should be equally careful.

3. **The conjunction claim remains a rationale, not a result.** §3.6: *"By construction, none of the four decisions is sufficient alone."* The "by construction" wording is honest, but the sentence should not be read as evidence that the conjunction is necessary. Nothing in the paper varies the conjuncts.

### Is the remaining claim clear and defensible?

*"Graph replay on a state-owned GDN decode path gives 2.33–2.47× over eager and 2.62–2.78× total, exactly"* is clear, measurable, and supported by A2→A3 (same kernels, same pool, same token buffer) plus the exactness checks. *"State ownership is necessary for that replay"* is argued, not measured. The paper should present it as a design argument. That is a legitimate paper, just a smaller one.

---

## 2. Significance

**The result on offer.** 2.621×/2.782× decode-only TPOT over A0; 2.328×/2.468× for A2→A3; two D=256 GDN checkpoints that are a base model and its fine-tune; 50 paired seeds; one RTX 3050 Ti Laptop GPU with 4GB; batch 1; 16 greedy steps; 127-token prefill; random tokens.

**Would an ACL reviewer accept this as an efficiency paper?** Not comfortably. ACL efficiency papers are usually accepted when they show (i) an NLP workload getting faster, (ii) quality preserved, and ideally (iii) that the mechanism generalizes. This paper has (ii) only in the narrow replay-vs-A2 sense (SHA-equal), no (i), and a weak (iii): one architecture family at one head dimension, with the second checkpoint sharing almost all weights with the first. The request study in Appendix A is the paper's own system-level view; it reports 1.007–1.386×, and §5.6 says the low end is indistinguishable from 1.0. Prefill is 91–99% of request time at N=16. So practical significance is not established end to end. A reviewer will also ask why a 4GB laptop GPU is a deployment target; the paper does not motivate it as one.

None of this makes the measurement wrong. 2.33× for replay on a fixed kernel path is a large, well-estimated effect, and the exactness evidence is better than most efficiency papers provide. The problem is venue fit and scope, not rigor.

**What would move it from weak reject to accept with the existing evidence (text only).** In rough priority:

1. Make the headline the clean increment and the exactness: *exact CUDA Graph replay of a state-owned GDN decode step: 2.33–2.47× over eager, 2.62–2.78× total with the kernel-path change.* Retitle accordingly.
2. State and motivate the regime explicitly: latency-bound batch-1 decoding of linear-attention LMs, where launch/binding overhead dominates; the 4GB GPU is the target, and scaling is future work. This turns an incidental setup into a scope.
3. Keep the kernel plateau as a diagnostic finding (*fusion alone gives ≤1.13×*), with the A0 confound caveat, rather than as proof that "the wall is not arithmetic."
4. Keep the request study in the appendix and do not summarize its weakest number in the main text; or state plainly that end-to-end gains are future work.
5. Add a code/artifact availability statement if the artifact exists.

Even with all five, an ACL reviewer may still say "systems venue." A text-only change cannot create an NLP outcome. With the existing evidence, the paper can at best become a credible *decode-time systems* paper, not a strong ACL efficiency paper.

---

## 3. Novelty

**Versus standard CUDA Graph capture with static buffers.** Mechanically, the runtime is not clearly distinguishable. §3.1 defines graph-safety as static cross-step addresses, no host synchronization or allocation in the capture region, and numerical match on replay. Those are the documented requirements for `torch.cuda.graph` / `make_graphed_callables`. The four "ownership decisions" are a taxonomy of those requirements. The per-layer frozen `LayerBuffer`, the 48 independent buffers, and the pointer snapshot/re-verification are careful engineering hygiene, but they are not new runtime semantics. The paper now admits it does not compare against `torch.compile` or `make_graphed_callables` (Limitations). Without that comparison we cannot know whether a standard capture of the same A2 path would reach the same 2.33×. If it would, the contribution is the measurement and validation, not the runtime. That is a real contribution, but a modest one.

**Versus Execution-State Capsules.** ESC binds recurrent and convolution state into static buffers with captured plans. The paper's distinction is workload (steady-state decode TPOT vs snapshot/restore and first-token latency) and representation (dense in-place vs materialized). That is a scope distinction, not a demonstrated capability difference. No experiment shows StateArena can do something ESC cannot. A reviewer who knows ESC will call this incremental.

**Assessment.** The most novel part is the four-arm decomposition and the negative result that kernel fusion alone gives ≤1.13× while replay gives 2.33–2.47×. That is a useful measurement for the community. It is not a new mechanism.

---

## 4. Evidence

### A0 confound (two-pass + tile)

§4.2: *"A0 uses block_v=8, num_warps=4; A1–A3 use block_v=16, num_warps=8. Each path uses a fixed tile configuration, so A0→A1 changes both state reads and tile configuration."* Limitations repeat it. The disclaimer is honest but does not make the inference valid: the 1.06–1.13× plateau is a joint effect of two-pass vs one-pass, memory traffic, tiling, and fusion. §1 still says *"the plateau is the turn: it rules out the arithmetic we removed as the main explanation."* That is too strong. It rules out *that* fused kernel against *that* two-pass baseline at *those* tiles. A matched-tile two-pass A0 and a one-pass eager kernel at the same tile would settle it (future work). The headline A2→A3 is unaffected because the kernels are identical.

### No naive-capture failure control

Admitted in Limitations: *"We do not report a failure control for naive capture..."* §3.6 says *"a naive-capture arm would fail rather than run, so it would not yield a timing ratio."* That is asserted, not shown, and it is not obviously true: capturing a full stateful step with static input/output buffers is standard practice, and a graph that keeps the state inside the capture is self-consistent. The failure the paper describes requires a particular eager/graph mix or external rebinding. A failure demonstration does not need a timing ratio; an exception or a stale-state mismatch would do (future work). Until then, "ownership is a precondition" is a plausible design argument, not an established fact.

### No ownership ablation

Admitted and explained: A0 already uses the same pool, so ownership is common to all arms. This is the treatment-in-the-control problem. The §5.2 concession is the right response, but the consequence is that the paper's named object is not estimated at all. The 2.62–2.78× is replay × kernel-path, not ownership. The paper should be judged as a replay paper, and the ownership contract should be labeled a design rationale.

### Other evidence gaps (some admitted, some not)

- 16 decode steps only; the "session-long" pool lifetime is exercised for 16 replays; capture amortization is derived, not measured.
- No standard capture baseline (admitted).
- Exactness is graph vs A2, i.e., self-consistency of replay. A2's own semantics are anchored only by a 32-token FLA check at 1e-2 tolerance with observed errors around 1e-6.
- The two checkpoints are a base and its fine-tune; the second is not independent evidence.
- Random-token inputs: the CIs cover that distribution, not natural text.
- The 1.2× gate is far below the observed effect and is not informative.
- The timing boundary excludes `.item()`; ratios are probably fine, but absolute TPOT is a lower bound.

### Are the disclaimers sufficient, or do they undercut the contribution?

They are sufficient for honesty, and they do undercut the ownership contribution. For the replay claim the evidence is strong: clean increment, paired seeds, CIs, exactness, pointer stability. For ownership, the disclaimers make clear there is no evidence beyond construction. The revision chose honesty over overclaiming, which is right, but it leaves the paper's contribution smaller than its title. The A0 confound undercuts the plateau narrative, not the headline. The missing failure control undercuts the necessity story, not the replay number.

---

## 5. What survives

I would keep:

- **A2→A3 as the clean increment**: same kernels, same pool, same token buffer; only capture/replay is added.
- **The exactness evidence**: 50/50 token, digest, and first-logit agreement; 5/5 full-state SHA-equal over 600 S, 600 C, and 25 logits with rel-L2 0; address invariance checked on 48 buffers × 200 arm rows plus the 200-step stress test.
- **The statistics**: 50 paired seeds, a pre-registered gate, paired bootstrap CIs, median-of-ratios sensitivity, separate per-checkpoint reporting, no pooling.
- **The honest limitations**: the ownership reframing, the missing library baseline, the D=256/GDN-only scope, and the request-study caveats.
- **The kernel-plateau diagnostic** (with the confound caveat): fusion alone ≤1.13× is a useful negative result.
- **The four-arm ladder** as an exposition device, and the address contract as engineering design.
- **The two-checkpoint weight-level reproduction** (with the base/fine-tune caveat) and the FLA oracle check as a short semantic sanity check.

I would not keep as contributions: "state ownership" as a measured effect, the abstract's "neither side" priority claim, the conjunction necessity claim, or the request-level numbers as evidence of practical gain.

---

## Recommendation

**Weak reject** (ACL). The paper is rigorous and honest, and the replay result is real, but it is a decode-only microbenchmark on one architecture family, one GPU, batch 1, and random tokens, with no NLP task or quality evaluation, and the named ownership contribution is not estimated. A systems venue (MLSys, ASPLOS, or an inference workshop) is a better fit, where I would lean weak accept conditional on the front-matter reframe. At ACL, the most a text-only revision can achieve is borderline.

---

## The single most important text-only improvement

**Align the title, abstract, and §5.1 with the measured claim.** Concretely: retitle around the measured object (for example, "Exact Graph Replay for State-Owned Recurrent Decoding"), lead the abstract with the clean A2→A3 result (2.33–2.47×) and the exactness check, present 2.62–2.78× as the product with the kernel-path change, and delete the "neither side treats the per-token lifetime" sentence in favor of the already-hedged related-work statement (*"we do not claim to be the first to place recurrent state in a CUDA Graph"*). This is one coherent edit, it needs no new runs, and it closes the gap between what the paper measures and what it claims, which is otherwise the sentence a reviewer will use to reject it.
