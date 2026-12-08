# Responsible NLP Research Checklist — Draft Answers (v2.4)

**Purpose**: prepare the ARR/OpenReview checklist for the ACL 2027 submission. The checklist is completed in the OpenReview form; this file is the internal source of answers. Update section references after any camera-ready changes.

## A. Every submission

**A1. Limitations — Yes.** See the dedicated `Limitations` section (before References) and the Discussion subsection “What This Does Not Show”. It covers decode-only scope, batch=1, single 4GB GPU, two same-family D=256 checkpoints, prefill-bound request latency, 16-token protocol, unproven quality non-inferiority, and graph capture accounting.

**A2. Risks — Yes.** The work measures inference efficiency; it does not release a generative deployment or new model. Potential risks are indirect: efficiency gains could lower the cost of deploying linear-attention models, and repeated GPU experiments have an environmental cost. No human subjects, personal data, or sensitive attributes are used. The paper scopes claims to two same-family checkpoints and one consumer GPU to avoid overgeneralization.

## B. Scientific artifacts

**B1. Creators cited — Yes.** FLA, Triadic Linear Attention, GatedDeltaNet, and the checkpoint providers are cited; versions/SHA256 are in `submission/artifacts/ARTIFACT_DECLARATION.md` and the two Phase III manifests.

**B2. Licenses — Yes (as available).** Checkpoints retain their original licenses: Kestrel is Apache-2.0 per its model card; the base GDN-340M and 1.3B checkpoints follow their upstream terms. Code is MIT. We do not redistribute model weights. See `ARTIFACT_DECLARATION.md` §3.

**B3. Intended use — Yes.** All artifacts are used for research on inference efficiency. No commercial deployment or redistribution of weights. Derived measurements and manifests are released for reproduction under the repository license.

**B4. PII/offensive content — N/A.** No human data was collected or annotated. Evaluation prompts are generated from the model vocabulary; LAMBADA is a public benchmark. No PII or offensive-content analysis is performed.

**B5. Artifact documentation — Yes.** Model geometry, checkpoint SHA256, tokenizer SHA256, mapping coverage, and environment fingerprints are recorded in the manifests/provenance files. E32/E34 summarize the evidence.

**B6. Data statistics — Yes where applicable.** No training data is created. LAMBADA evaluation uses n=200 examples (disclosed in T8); the Phase III confirmatory protocol uses 50 seeds and 5 full-state seeds per checkpoint, with exact lists in the protocols.

## C. Computational experiments

**C1. Parameters, budget, infrastructure — Yes.** GDN-340M/Kestrel: 380.68M parameters, 24 layers, H=4, D=256, E=1, C=3072. Hardware: one NVIDIA RTX 3050 Ti Laptop GPU (4GB, SM86); PyTorch 2.14.1+cu130, Triton 3.9.0. The full Phase III campaign, including pilots and quarantined runs, is estimated at under 24 GPU-hours on this single GPU.

**C2. Experimental setup — Yes.** No hyperparameter search is performed: the runtime protocol is frozen (aligned 127+1 prefill, 16 decode tokens, 6 warmups, static input, randomized arm order, canonical cache). Seeds and gate rules are pre-registered in `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V6.md` and `PHASE_III_KESTREL_PROTOCOL.md`.

**C3. Descriptive statistics — Yes.** Primary results are geometric means of paired per-seed ratios with 10,000-resample bootstrap 95% CIs (n=50); median sensitivity is reported separately; full-state checks use exact SHA/rel-L2 at steps 1/2/4/8/16. Single-run or max values are not substituted for the primary statistic.

**C4. Existing packages — Yes.** FLA reference path, PyTorch, Triton, CUDA Graph, and the vendored TriadicLinearAttention/cute-triadic-gdn code are cited; versions are recorded in the manifests. Adapter modifications (tied-embedding TIED_COPY, D=256 arena, fused conv) are documented in `src/models/` and E32/E34.

## D. Human annotators / participants

**D1–D5 — N/A.** No human annotators, crowdsourcing, or human-subject data collection. No IRB review was required.

## E. AI assistants

**E1. AI assistance — Yes, disclosed.** Generative AI tools were used for coding/debugging assistance and manuscript editing. All numerical claims, code, and artifacts were verified by the authors and the five-role audit chain (CA/EA/DA/RM/NP); AI tools are not authors and did not originate the research claims. This disclosure should be mirrored in the Acknowledgements if required by the final venue policy.

---

**Remaining user action**: transfer these answers into the OpenReview submission form; ensure all authors have complete OpenReview profiles (ORCID, affiliation history, DBLP/Anthology where applicable) and nominate a qualified service contributor under the ARR 2026+ sustainable-reviewing policy.
