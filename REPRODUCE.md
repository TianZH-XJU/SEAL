# Reproducing SOAR

Every command below was checked against the code in this checkout. Where a step cannot be
completed from the repository alone, it says so explicitly instead of guessing.

Paper: [`submission/paper/main.tex`](submission/paper/main.tex) ·
Code: [`triadic-gdn-inference/`](triadic-gdn-inference/) ·
Claim-to-evidence map: [`submission/artifacts/TRACEABILITY_REPORT.md`](submission/artifacts/TRACEABILITY_REPORT.md)

---

## 1. What you need

| Requirement | Value | Why it is not negotiable |
|---|---|---|
| GPU | NVIDIA **SM86** (reference: RTX 3050 Ti Laptop, 4 GiB) | `tests/test_minimal_triton_smoke.py::test_device_is_sm86` asserts compute capability `(8, 6)`. It fails on A100/H100/RTX 40-series. |
| OS | Windows 11 | The recorded manifests scope the project to Windows; WSL2/Linux/macOS are stated as unsupported. The pure-CPU steps also run on Linux. |
| Python | 3.12 | Triton kernel compilation fails on other versions. |
| VRAM | ~1.7 GiB per four-arm run | Peak measured: 1658 MiB (confirmatory), 1681 MiB (arena smoke). |
| Disk | ~7 GiB weights + ~161 MiB data | Four checkpoints plus datasets. |

---

## 2. Environment

The environment is specified by [`results/manifests/environment_manifest.json`](triadic-gdn-inference/results/manifests/environment_manifest.json).
There is no `requirements.txt`, `environment.yml`, or `setup.py` in the repository.

| Package | Version |
|---|---|
| torch | `2.14.1+cu130` (CUDA runtime 13.0) |
| triton | `3.9.0` |
| Conda env | `exp` |

```bash
conda create -n exp python=3.12 -y
conda activate exp
# install torch 2.14.1 for CUDA 13.0 and triton 3.9.0 per their own instructions

python -c "import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.get_device_capability(0))"
# expected: 2.14.1+cu130 13.0 3.9.0 (8, 6)
```

**`TRITON_DEFAULT_FP_FUSION=0` is mandatory.** Triton 3.9 defaults FP fusion on. Most GPU
scripts check the variable and exit at import time without it:

```bash
export TRITON_DEFAULT_FP_FUSION=0            # bash
$env:TRITON_DEFAULT_FP_FUSION = "0"          # PowerShell
```

All commands below assume `cd` into the repository root.

---

## 3. Data

Three scripts, all CPU-only (network required). `data/` is gitignored.

```bash
# full set: tokenizer + wikitext-2/103 + LAMBADA + PG19 + RULER/NIAH
python triadic-gdn-inference/scripts/prepare_datasets.py

# smoke subset only: tokenizer + wikitext-2 + RULER  (the fast path)
python triadic-gdn-inference/scripts/prepare_datasets.py --smoke

# verify every file against results/manifests/dataset_manifest.json (non-zero exit on mismatch)
python triadic-gdn-inference/scripts/verify_datasets.py

# quality-evaluation data (LAMBADA + RULER S-NIAH)
python triadic-gdn-inference/scripts/download_quality_data.py \
  --lengths 1024 2048 4096 --n-samples 50 --seed 20261126
```

Revisions are pinned in `dataset_manifest.json` (tokenizer `hf-internal-testing/llama-tokenizer`,
wikitext `Salesforce/wikitext`, LAMBADA `EleutherAI/lambada_openai`, PG19 `deepmind/pg19`).
Total ≈ 161 MiB, dominated by the 157 MB wikitext-103 shard.

> `prepare_datasets.py` writes `results/manifests/dataset_manifest.json` unconditionally,
> overwriting the frozen manifest. Back it up first if you want the committed copy intact.

---

## 4. Model weights

`*.safetensors` and `checkpoints/gdn340m_kestrel/` are gitignored, so a fresh clone has
configs but no weights. No download script is committed; use the HuggingFace CLI.

| Target | Repository | Bytes | SHA256 |
|---|---|---|---|
| `checkpoints/original/` | `OliverSieberling/triadic-gdn-e4-400m-64k` | 1,532,214,360 | `295ecd6605855b3bed9a6be6291064003b6a74bf97c8fca1b64bdc1cb9bdf9d5` |
| `checkpoints/gdn340m/` | `m-a-p/340M-20B-GatedDeltaNet-pure-baseline` | 1,598,174,184 | `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` |
| `checkpoints/gdn1300m/` | `linear-moe-hub/Gated-Deltanet-1.3B` @ `8710793` | 2,427,443,728 | `05aaf44abb487b86e0f5e95f2d3f319e85ac8f08b4b4d6107585810a08152a6d` |
| `checkpoints/gdn340m_kestrel/` | `irodkin/GDN-340M-Kestrel` | 1,467,099,456 | `9a4ef95877a3c2bfbc67e8deedb85cc8d519b4ac24d3f2d756afab6b28c65f52` |

```bash
python -m pip install -U "huggingface_hub[cli]"
C=triadic-gdn-inference/checkpoints

huggingface-cli download OliverSieberling/triadic-gdn-e4-400m-64k      --local-dir $C/original
huggingface-cli download m-a-p/340M-20B-GatedDeltaNet-pure-baseline    --local-dir $C/gdn340m
huggingface-cli download linear-moe-hub/Gated-Deltanet-1.3B \
  --revision 871079371adab842ea82efc56d9c303c45460eee                 --local-dir $C/gdn1300m
huggingface-cli download irodkin/GDN-340M-Kestrel                     --local-dir $C/gdn340m_kestrel

sha256sum $C/*/model.safetensors    # compare against the table above
```

`scripts/_g1b_verify_download.py` re-hashes the 1.3B directory and writes
`SHA256REGISTRATION.json`. It hard-codes a relative path, so run it from the repo root.

Only `original/`, `gdn340m/`, and `gdn340m_kestrel/` are needed for the three headline
numbers. The 1.3B checkpoint supports a non-headline acceptance study.

---

## 5. Correctness suite

```bash
export TRITON_DEFAULT_FP_FUSION=0
pytest triadic-gdn-inference/tests/ -v
```

Reference runs recorded in `results/`: `37 passed` (`final_pytest.log`, 7.02 s) and
`37 passed` (`final_pytest_r2.log`, 8.02 s). That 37 is the four GPU files
(`test_two_pass` 8, `test_fused` 13, `test_ablation_params` 12,
`test_minimal_triton_smoke` 4); the suite has since grown, so a current run may collect
more.

There is **no `smoke` marker** in this suite and no `pytest.ini`/`pyproject.toml`, so
`pytest -m smoke` selects zero tests. To run only the CPU-safe files:

```bash
pytest triadic-gdn-inference/tests/ -v -k "not fused and not two_pass and not ablation_params and not minimal_triton"
```

> **Blocker:** the GPU tests load golden tensors from `results/correctness/golden_*.pt`.
> `*.pt` is gitignored and no generator script is committed, so a fresh clone cannot run
> `test_fused.py`, `test_two_pass.py`, `test_ablation_params.py`, or `benchmark_operator.py`
> until those goldens are restored from the archival bundle described in
> [`submission/artifacts/PHASE_II_ARTIFACT_INDEX.md`](submission/artifacts/PHASE_II_ARTIFACT_INDEX.md).
> `golden_manifest.json` survives and records the expected rows.

---

## 6. Operator microbenchmark — the 1.809x

Script: `triadic-gdn-inference/scripts/benchmark_operator.py`.
The 1.809x is **fused at `block_v=16`/8 warps vs two-pass at the frozen 8/4 defaults**, not
the manifest's frozen config.

```bash
python triadic-gdn-inference/scripts/benchmark_operator.py \
  --kernel fused --block-v 16 --num-warps 8 --repeat 300 --warmup 50 \
  --out /tmp/fused_bv16_w8_rerun.json

python triadic-gdn-inference/scripts/benchmark_operator.py \
  --kernel two_pass --out /tmp/two_pass_rerun.json
```

Expected (`results/microbench/fused_bv16_w8.json`, `two_pass_rerun.json`):

| Key | fused_bv16_w8 | two_pass_rerun |
|---|---|---|
| `us_per_token_p50` | 56.320 | 101.888 |
| `launch_count` | 1 | 2 |
| `state_read_bytes_per_token` | 2,097,152 | 4,194,304 |
| `state_write_bytes_per_token` | 2,097,152 | 2,097,152 |

`101.888 / 56.320 = 1.809x`.

> **This script has no overwrite guard.** Omitting `--out` silently clobbers the frozen
> `results/microbench/fused_bv16_w8.json` that backs the paper's number. Always pass a
> fresh `--out`.

---

## 7. End-to-end four-arm — the 4.774x

Arms: `baseline_two_pass` → `fused_eager` → `fused_conv_eager` → `graph_fused_conv`.

```bash
export TRITON_DEFAULT_FP_FUSION=0
CK=triadic-gdn-inference/checkpoints/original/model.safetensors
O=triadic-gdn-inference/results/phase_ii/p6_end_to_end

# confirmatory timing, aligned v5 protocol, 50 disjoint seeds
python triadic-gdn-inference/scripts/p6_end_to_end_system.py \
  --ckpt $CK --device cuda --n-tokens 16 --state-evidence --prompt-protocol aligned \
  --seeds $(seq 20264302 20264351) \
  --out /tmp/p6_full_v5_rerun.json

# full-state correctness over 5 seeds at steps 1/2/4/8/16
python triadic-gdn-inference/scripts/p6_full_state_correctness.py \
  --ckpt $CK --device cuda --n-tokens 16 --seeds $(seq 20264402 20264406) \
  --out /tmp/p6_full_state_v5_rerun.json

# gate derivation (CPU only, pure JSON)
python triadic-gdn-inference/scripts/p6_gate_derivation.py \
  --artifact /tmp/p6_full_v5_rerun.json \
  --full-state /tmp/p6_full_state_v5_rerun.json \
  --protocol protocols/PHASE_II_P6_V5_PROTOCOL.md \
  --out /tmp/p6_gate_derivation_v5_rerun.json
```

Expected (`results/phase_ii/p6_end_to_end/p6_full_v5_20261208_224416.json`):

| Arm | Speedup vs baseline | 95% CI |
|---|---|---|
| `fused_eager` | 1.041x | [1.025, 1.056] |
| `fused_conv_eager` | 1.101x | [1.084, 1.118] |
| **`graph_fused_conv`** | **4.774x** | **[4.603, 4.940]** |

Graph-vs-fused-conv increment: **4.336x** [4.163, 4.501]. Verdict `SYSTEM_GATE_SUPPORTED`.
A 50-seed run takes ~285 s on the reference GPU.

> Three defaults differ from the confirmatory protocol and must be passed explicitly:
> `--prompt-protocol aligned` (default is `legacy`), `--state-evidence` (without it the
> state-chain check passes vacuously), and `--seeds $(seq 20264302 20264351)` (default
> block is `20263302-20263351`).
> `aggregate.cross_arm_decode_tpot` stores **inverse** time ratios — `0.2306` means `4.336x`.

---

## 8. Cross-model confirmatory — the 2.621x and 2.782x

Same scripts for both models; only `--ckpt` and the seed block change.

### GDN-340M

```bash
export TRITON_DEFAULT_FP_FUSION=0
C=triadic-gdn-inference/checkpoints/gdn340m/model.safetensors
O=triadic-gdn-inference/results/phase_iii

python triadic-gdn-inference/scripts/p8_gdn340m_wp0_geometry.py \
  --model-dir triadic-gdn-inference/checkpoints/gdn340m --out /tmp/gdn340m_wp0.json

python triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py \
  --ckpt $C --n-tokens 16 --out /tmp/gdn340m_confirmatory_rerun.json
  # default seed block already equals the confirmatory block 20266802-20266851

python triadic-gdn-inference/scripts/p8_gdn340m_full_state.py \
  --ckpt $C --device cuda --n-tokens 16 --seeds $(seq 20266902 20266906) \
  --out /tmp/gdn340m_full_state_rerun.json

python triadic-gdn-inference/scripts/p8_gdn340m_gate.py \
  --confirmatory /tmp/gdn340m_confirmatory_rerun.json \
  --full-state   /tmp/gdn340m_full_state_rerun.json \
  --protocol     protocols/PHASE_III_GDN340M_PROTOCOL.md \
  --expected-confirmatory-seeds $(seq 20266802 20266851) \
  --expected-full-state-seeds   $(seq 20266902 20266906) \
  --out /tmp/gdn340m_gate_rerun.json
```

Expected: `fused_eager` 1.056x, `fused_conv_eager` 1.126x,
**`graph_fused_conv` 2.621x [2.594, 2.650]**, graph-only increment 2.328x, peak 1658 MiB,
verdict `SYSTEM_GATE_SUPPORTED`.

### Kestrel

```bash
K=triadic-gdn-inference/checkpoints/gdn340m_kestrel/model.safetensors

python triadic-gdn-inference/scripts/p8_kestrel_wp0_geometry.py \
  --model-dir triadic-gdn-inference/checkpoints/gdn340m_kestrel --out /tmp/kestrel_wp0.json

python triadic-gdn-inference/scripts/p8_gdn340m_four_arm.py \
  --ckpt $K --n-tokens 16 --seeds $(seq 20266402 20266451) \
  --out /tmp/kestrel_confirmatory_rerun.json

python triadic-gdn-inference/scripts/p8_gdn340m_full_state.py \
  --ckpt $K --device cuda --n-tokens 16 --seeds $(seq 20266502 20266506) \
  --out /tmp/kestrel_full_state_rerun.json

python triadic-gdn-inference/scripts/p8_gdn340m_gate.py \
  --confirmatory /tmp/kestrel_confirmatory_rerun.json \
  --full-state   /tmp/kestrel_full_state_rerun.json \
  --protocol     protocols/PHASE_III_KESTREL_PROTOCOL.md \
  --expected-confirmatory-seeds $(seq 20266402 20266451) \
  --expected-full-state-seeds   $(seq 20266502 20266506) \
  --out /tmp/kestrel_gate_rerun.json
```

Expected: **2.782x [2.748, 2.817]**, graph-only increment 2.468x, verdict
`SYSTEM_GATE_SUPPORTED`.

> The Kestrel wrapper scripts default to the **GDN-340M** checkpoint path. Omitting
> `--ckpt`/`--model-dir` silently runs the wrong model.
> `p8_gdn340m_gate.py` hard-checks its preconditions (exactly 50 confirmatory seeds,
> `n_tokens == 16`, `warmup_steps_per_arm == 6`, `capture_steps == [1,2,4,8,16]`,
> aligned protocol, matching checkpoint SHA) and exits otherwise.

---

## 9. Dependency order

```
[1] environment                         CPU
[2] data                                CPU + network
[3] weights + SHA256 check              CPU + network
[4] pytest suite                        GPU (SM86)
[5] operator microbench  -> 1.809x      GPU
[6] E4 end-to-end        -> 4.774x      GPU
       P6 four-arm -> full-state -> gate (gate is CPU-only)
[7] Phase III cross-model               GPU
       GDN-340M -> 2.621x, Kestrel -> 2.782x, then gate (CPU-only)
```

Run **one GPU experiment at a time**. Two recorded runs were quarantined for concurrent
load: the first P3 run (5.638x vs the authoritative idle 5.395x) and the v5 Phase III
confirmatory. The quarantine lists are in `results/manifests/phase_iii_*_manifest_v*.json`
(16 quarantined and 12 superseded entries for GDN-340M). Citing a quarantined artifact
invalidates a reproduction claim.

---

## 10. Pitfalls

| Pitfall | Detail |
|---|---|
| Missing `TRITON_DEFAULT_FP_FUSION=0` | Scripts exit at import with no output. `gemv_microbench.py` is the exception: it imports fine and raises only inside `run()`. |
| Overwrite guards | Every script except `benchmark_operator.py` and `prepare_datasets.py` refuses to overwrite `--out`. Pass a new path; never write into frozen evidence. |
| CWD sensitivity | Most scripts resolve paths from `__file__`, so CWD rarely matters. Exceptions: `_g1b_verify_download.py` (hard-coded relative path) and `p6_end_to_end_system.py`, whose recorded `metadata.git_head` comes from `git rev-parse HEAD` in the current directory. |
| `--ckpt` vs `--model-dir` | `p8_*_wp0_geometry.py` take `--model-dir` (a directory); everything else takes `--ckpt` (a file). |
| Protocol paths moved | The three active protocols now live in `protocols/`. Gate scripts only hash the path given to `--protocol`, so any correct path works, but the recorded `protocol.sha256` must match the file. |
| Frozen-artifact hashes | Manifests record two hashes: `sha256` (LF-normalized) and `worktree_sha256` (raw CRLF). Do not compare a `sha256sum` of the worktree file to `sha256`. |
| Nondeterministic fused reduction | Across 50 seeds, baseline-vs-fused token agreement is 49/50 (one seed at 8/16 tokens), max first-step logit rel-L2 `1.01e-2` on 8/50 seeds. Graph replay itself is exact against the fused-conv eager arm (50/50 state chain, tokens, first-logit SHA). Anchor claims on `fused_conv`, which won 50/50. |
| `third_party/` is read-only | FLA, TriadicLinearAttention, and cute-triadic-gdn are vendored at FLA commit `7e68f3d9`. Patch behaviour through the adapters, never by editing vendored code. |
| Do not compose numbers | 4.774x, 2.621x, 2.782x, 1.809x and the 1.03x operator-to-model ratios come from different models and protocols. Do not multiply or combine them. |

---

## 11. Known gaps

Honest list of what a fresh clone cannot do yet:

1. **Golden tensors are absent.** `results/correctness/*.pt` is gitignored and no generator
   script is committed, blocking the GPU test files and `benchmark_operator.py`.
   `golden_manifest.json` still describes the expected rows.
2. **No pinned environment file.** Versions come from `environment_manifest.json` and
   prose only; there is no `requirements.txt` or `environment.yml`.
3. **One protocol hash has drifted.** `protocols/PHASE_III_GDN340M_PROTOCOL.md` hashes to
   `fd081fac…`, its sidecar records `9cc707bf…`, and the gate artifact recorded
   `dc2d52ef…`. `PHASE_II_P6_V5_PROTOCOL.md` (`ecf6b2ad…`) and
   `PHASE_III_KESTREL_PROTOCOL.md` (`42ceefc1…`) both match their recorded values.
   Regenerate the GDN-340M gate only after resolving which revision is authoritative.
4. **Long runtimes are unrecorded.** Only these are known from artifacts: P6 v5 50 seeds
   ≈ 285 s, P5 v5 50 seeds ≈ 414 s, P3 isolation suite ≈ 89 s.
