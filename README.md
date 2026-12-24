# SOAR: Breaking the Autoregressive Decode Bottleneck in Recurrent Linear Attention

Research code, experiment evidence, and the paper for **SOAR** (*State-Owned Autoregressive
Runtime*), an inference architecture for single-batch decoding in recurrent linear-attention
language models.

**Status**: submitted to the **NAACL 2027 Student Research Workshop** (SRW), long-paper
track. The review PDF is anonymous.

---

## The claim in one paragraph

Kernel-level optimization of linear-attention decoding has hit a ceiling. Fusing the
recurrent operator yields a **1.809x** operator speedup but only a **1.041x** speedup at the
model level, because host-side launch and dispatch overhead consumes **46-53%** of decode
wall time across more than 1,300 kernel launches per step, and dynamic state rebinding in
eager frameworks blocks static graph replay. SOAR attacks the runtime instead of the
operator: a fixed-address recurrent state arena guarantees address invariance, an in-place
fused short convolution coalesces 144 dispatcher calls per step, and the entire decode step
is captured into a static CUDA Graph. Across 50 paired seeds this delivers a **4.774x**
decode speedup on Triadic GDN and **2.621x-2.782x** on production D=256 checkpoints,
reproducing the eager fused reference trajectory exactly and leaving all 1,225 audited
tensor snapshots bit-identical.

| Model | Decode speedup | 95% CI | Seeds |
|---|---|---|---|
| Triadic GDN (383M) | **4.774x** | [4.603, 4.940] | 50 paired |
| GDN-340M (D=256) | **2.621x** | [2.594, 2.650] | 50 paired |
| Kestrel (D=256) | **2.782x** | [2.748, 2.817] | 50 paired |

---

## Repository layout

```
.
├── README.md                  this file
├── REPRODUCE.md               step-by-step reproduction guide
├── submission/                the paper and its submission package  <- start here to read
│   ├── paper/                 main.tex, main.pdf, acl.bib, figures/
│   ├── artifacts/             claim-to-evidence documentation
│   └── supplementary/         cross-model confirmatory protocol
├── triadic-gdn-inference/     all code, experiments, and raw results
│   ├── scripts/               runnable experiment entry points (123)
│   ├── src/                   kernels (Triton), model adapters, static state arena
│   ├── tests/                 pytest suite (9 files)
│   ├── results/               experiment output, 763 JSON artifacts, manifests
│   ├── docs/                  architecture design specs
│   ├── checkpoints/           model weights (gitignored; see the folder's AGENTS.md)
│   └── third_party/           vendored upstream (read-only)
├── protocols/                 pre-registered protocols; inputs to the gate scripts
└── archive/                   everything historical or internal; not part of the submission
    ├── internal/acl-zh/       Chinese translation of the paper
    ├── internal/research/     100-paper ACL writing-style analysis
    ├── paper-history/         earlier drafts, incl. the former paper/ and paper-new/ trees
    ├── planning/ status/ experiments/ audits/ 48h-window/ misc-scripts/
```

Nothing was deleted to produce this layout. The earlier top-level `paper/`, `paper-new/`,
`acl-zh/`, and `research/` trees were all **moved** into `archive/` and are preserved intact;
`submission/` is the single canonical copy of the paper.

**If you are reviewing**, you need only `submission/`. The paper is
[`submission/paper/main.pdf`](submission/paper/main.pdf) and every numeric claim is mapped to
its backing artifact in
[`submission/artifacts/TRACEABILITY_REPORT.md`](submission/artifacts/TRACEABILITY_REPORT.md).

**If you want to re-run experiments**, go to [`REPRODUCE.md`](REPRODUCE.md).

---

## Quick start

```bash
# 1. read the paper
open submission/paper/main.pdf

# 2. rebuild it  (needs pdflatex + bibtex; acl.sty is vendored)
cd submission/paper
pdflatex -interaction=nonstopmode main.tex && bibtex main
pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

# 3. reproduce
export TRITON_DEFAULT_FP_FUSION=0     # mandatory; most GPU scripts exit without it
pytest triadic-gdn-inference/tests/ -v
```

Reproduction needs an **SM86 GPU** (reference: RTX 3050 Ti, 4 GiB), **Python 3.12**,
**torch 2.14.1+cu130**, and **triton 3.9.0** on Windows 11. `pytest` asserts SM86 and will
fail on A100/H100/RTX 40-series. See [`REPRODUCE.md`](REPRODUCE.md) for weights, data, and
the full experiment chain.

---

## What this repository does and does not contain

**Included**: all source, all 763 result JSONs, the pinned manifests that freeze them, the
paper source, and the evidence documentation needed to check every claim.

**Not included** (gitignored, too large or not redistributable): model weights
(`*.safetensors`, ~7 GiB across four checkpoints), generated datasets (~161 MiB), golden
reference tensors (`*.pt`), and the vendored framework clones' histories.
`submission/artifacts/PHASE_II_ARTIFACT_INDEX.md` records their SHA256 and download
locations.

---

## Scope and limitations

The paper's `Limitations` section is authoritative; in short: single-token decoding only
(prefill is not accelerated), single batch, one consumer GPU, 16 generated tokens, greedy
sampling only, and energy consumption unreported. The request-level appendix is explicitly
exploratory — one measurement per cell, no confidence intervals.

Do not compose the headline speedups with each other or with the operator-level ratios:
they come from different models and different protocols.

---

## A note on reproducibility status

Three things are openly incomplete, and they are listed rather than hidden:

1. The golden tensors required by the GPU test files and the operator benchmark are
   gitignored and no generator script is committed.
2. There is no pinned environment file; versions are recorded in
   `results/manifests/environment_manifest.json` and in prose.
3. `protocols/PHASE_III_GDN340M_PROTOCOL.md` has drifted from the hash recorded in its
   sidecar and in the gate artifact.

Details and the exact hashes are in [`REPRODUCE.md` §11](REPRODUCE.md#11-known-gaps).

---

## Citation

```bibtex
@inproceedings{seal2027soar,
  title     = {SOAR: Breaking the Autoregressive Decode Bottleneck in Recurrent Linear Attention},
  author    = {Anonymous},
  booktitle = {Proceedings of the NAACL 2027 Student Research Workshop},
  year      = {2027},
  note      = {Under review}
}
```

The author list is withheld for anonymous review and will be filled in on acceptance.

---

## License and artifact use

No license file is present yet, so default copyright applies. The artifact declaration
states research use only, with no redistribution of model weights. Third-party code under
`triadic-gdn-inference/third_party/` keeps its own upstream licenses:

- `flash-linear-attention` — <https://github.com/fla-org/flash-linear-attention>
- `cute-triadic-gdn` — <https://github.com/OliverSieberling/cute-triadic-gdn>
- `TriadicLinearAttention` — the triadic reference implementation, itself based on
  [nanoGPT](https://github.com/karpathy/nanoGPT); no separate upstream URL is recorded in
  this checkout.

These three are vendored as plain directories, not git submodules, so their own histories
are not part of this repository.
