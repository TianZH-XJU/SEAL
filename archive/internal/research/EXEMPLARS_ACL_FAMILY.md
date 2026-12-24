# ACL-family award-paper exemplars for StateArena

Purpose: imitate the rhetorical moves (not the sentences) of award-winning ACL-family
papers of a similar type: efficient inference / systems for LLMs.

| # | Paper | Venue / award | Anthology |
|---|---|---|---|
| 1 | Quantized Side Tuning: Fast and Memory-Efficient Tuning of Quantized Large Language Models (Zhang, Zhao, Miao, Oliaro, Zhang, Li, Jiang, Jia) | ACL 2024 **Outstanding Paper** | `2024.acl-long.1` |
| 2 | Decoding Speculative Decoding (Yan, Agarwal, Venkataraman) | NAACL 2025 **SAC Award for Generation** | `2025.naacl-long.328` |
| 3 | Speed Without Sacrifice: Fine-Tuning Language Models with Medusa and Knowledge Distillation in Travel Applications (Zagyva et al.) | ACL 2025 **Industry Track Best Paper** | `2025.acl-industry.48` |

PDFs and extracted first pages: `research/exemplars/{qst,dsd,sws}.{pdf,txt}`.

## Abstract moves

### QST (ACL 2024 Outstanding)
1. Task and why it matters: finetuning LLMs is empirically effective on downstream tasks.
2. Two existing camps: parameter-efficient finetuning (few trainable parameters) vs.
   reducing training memory.
3. What the camps share: memory comes from weights, optimizer states, activations.
4. Gap: existing works still need considerable memory, and **none can simultaneously
   mitigate all three sources**.
5. Announcement: "In this paper, we present quantized side tuning (QST), which enables
   memory-efficient and fast finetuning of LLMs by operating through a dual-stage process."
6. Ordered mechanism: "First, ... Second, ... Finally, ...".
7. Payoff: memory savings enable larger models on the same hardware.

### DSD (NAACL 2025 SAC Award, Generation)
1. Technique and what it buys: speculative decoding speeds up inference without sacrificing quality.
2. How it works in one sentence: small draft model generates, target verifies.
3. The open variable: speedup depends heavily on the choice of draft model.
4. Study announcement: "In this work, we perform a detailed study comprising over 350
   experiments ... and delineate the factors that affect the performance gain."
5. Finding 1: performance depends heavily on draft-model latency.
6. Finding 2 (counter-intuitive): language-modeling capability does not correlate
   strongly with speculative-decoding performance.
7. Move from finding to design: "Based on these insights we explore a new design space".
8. Result + generalization: 111% higher throughput; generalizes to LLaMA 1/2/3.1 and SFT models.

### SWS (ACL 2025 Industry Best Paper)
1. Domain problem: balancing quality with speed and efficiency in high-stakes industrial NLP.
2. Announcement of angle: "We address them by investigating two complementary optimization
   approaches: Medusa for speculative decoding and KD for model compression."
3. Concrete deployment surface: trip planning, smart filters, accommodation descriptions.
4. What we changed vs. the standard approach: base pre-trained models instead of
   conversational fine-tuned ones; simplified single-stage Medusa-2 training.
5. Combination claim: Medusa + KD give compounded benefits in size and speed.
6. Result with models and magnitude: TinyLlama-1.1B student / Llama-3.1-70B teacher,
   teacher quality maintained, 10-20x lower inference latency.

### Shared template (what we should hit)
- Start from a real workload, not a field.
- Name the two existing ways of attacking it and what both assume.
- State one specific thing that is missing (not "there is a gap").
- "We present/study/address ..." in the first person.
- Describe the method as ordered moves (first/second/finally), each tied to a failure.
- End with the headline numbers, then a scope statement.

## Introduction moves

### QST
- ¶1: workload importance -> finetuning is effective -> **memory is the obstacle** ->
  a concrete cost ("finetuning a 16-bit LLaMA-65B requires more than 780GB").
- ¶2: the two camps -> their shared decomposition (weights / optimizer / activations) ->
  none covers all three -> our approach.
- Then contributions as a list, each a verb + object ("We propose...", "We build...").

### DSD
- ¶1: LLMs matter -> autoregressive decoding is **hardware inefficient** -> poor
  utilization and throughput (cites for the inefficiency itself).
- ¶2: serving optimizations -> speculative decoding is the one that preserves accuracy ->
  how it works -> the draft model is the knob.
- ¶3: the question -> "we conduct a large empirical study" -> counter-intuitive finding.
- ¶4: from findings to a new draft-model design -> result.
- The gap is a **question about a knob**, not a missing system.

### SWS
- ¶1: industrial setting -> quality/speed trade-off -> two techniques -> why they compose.
- ¶2: what was modified from the standard recipe -> what the evaluation shows.
- Contributions stated as "three key contributions: First... Second... Third...".

### Sentence-level lessons from the three introductions
- Open on a workload and a cost, never on a field ("LLMs have attracted..."): QST gives
  780GB; SWS gives 100-400 ms and user engagement; DSD gives hardware inefficiency.
- Each camp gets one sentence and one limitation, in the same ¶: "PEFT achieves X.
  However, PEFT requires Y." Then "QLoRA reduces X. However, QLoRA does not consider Z."
  The reader sees the gap accumulate rather than being told there is a gap.
- The pivot is a sentence about **what we do first**, not what we built:
  DSD "this paper first focuses on understanding the key factors"; QST then proposes.
- Findings are numbered ("First we observe... Secondly, we observe...") and each is
  tied to a section reference.
- "Based on these insights, we propose..." is the hinge from finding to design.
- Contributions are concrete and ordered; the final sentence of the intro is a roadmap
  or a scope statement, not a summary of the paper in reverse.

## Transfer to StateArena

- Our two camps: kernel work (shorten the step) and graph/serving systems
  (remove launches, manage KV/requests).
- What both assume: the state tensors are per-step temporaries that may be rebound.
- The specific missing thing: ownership of `S/C` across tokens (allocation, lifetime,
  writer, binding).
- Our counter-intuitive finding (the turn): fusing kernels saturates at 1.06-1.13x, so the
  wall is not arithmetic. Like DSD's latency-vs-capability finding, this negative result
  motivates the design.
- Announcement: "We present StateArena ... built on state ownership."
- Ordered moves: arena -> in-place token/state -> fused convolution -> capture/replay.
- Result: 2.621x / 2.782x; graph step alone 2.328x / 2.468x; exactness 50/50 and 5/5.
- Scope: decode-only, two same-family checkpoints, one consumer GPU, no quality claim.
