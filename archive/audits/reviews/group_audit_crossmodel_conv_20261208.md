# Group Audit: Cross-Model Fused-Conv Probe + Runtime `_head_dim()` Port (E30)

**Date**: 2026-12-08
**Auditor**: code audit (read-only subagent; Windows, conda env `exp`)
**Commit range**: `f031504^..d4d5ba6` (HEAD `d4d5ba6`, tag `v1.7`)
**Verdict**: **CONDITIONAL** — the artifact and every §1.1 number are independently supported; no
CRITICAL/HIGH defect. The fused-conv script is correct and calls the kernel correctly. The
conditions are on the `_head_dim()` port (process-global, no coverage of its stated D=256 purpose,
incomplete for arena runs) and on three documentation statements; none requires a re-run or an
artifact change.

**One-line answer on `E30_DIRECTION_C_EVIDENCE.md` §1.1**: supported, with two wording caveats —
(i) the `E4 | 3136 | 128` row is also a synthetic random-tensor probe (no checkpoint), which §1.1
does not say and §3:85 implicitly denies by listing only D=256 and C=6144 as synthetic; (ii) the
1.3B note is factually correct but omits that the 1.3B adapter substitutes a synthetic identity
conv (T8), so C=3072 is a width coincidence, not a 1.3B conv workload. No number is wrong.

---

## 1. Scope, method, artifacts

| Item | Path | SHA256 | Size |
|---|---|---|---|
| New script | `triadic-gdn-inference/scripts/p4_cross_model_conv.py` | `ca01fc64a9ba9a51e47a4abb260a795ce40c47332c4b8f8b4bbfb2acc122aafa` | 86 lines |
| Artifact | `triadic-gdn-inference/results/phase_ii/p4_fused_conv/p4_cross_model_conv_20261208_152306.json` | `eb766b11729e2d9e46b563b7c93441cc2f96f54b73c8e489466be38f87debd8c` | 1,227 B |
| Bridge (diff) | `triadic-gdn-inference/src/models/triadic_gdn_decode.py` | `405e25b18a54b4951e807864500987197ba96b452ee5b32f41be75e5851474e5` | 278 lines |
| Kernel (existing) | `triadic-gdn-inference/src/kernels/fused_conv_update.py` | `a9f74501b0806aa013672d6bd303e0fba84612372e7da58611592f94f116ca08` | 3,937 B |
| Regression control | `triadic-gdn-inference/results/phase_ii/p6_end_to_end/p6_regression_headdim_20261208_152002.json` | `3739ee13809bf8187a909814f912ac0f72be9d28bf53510e14d823f5c5a89ddd` | 8,068 B |

Provenance checks: the script hash equals `results/manifests/e30_provenance.json:15`; the artifact
hash and byte count equal `results/manifests/e30_run_manifest.json:8-9` (status `current`); the
regression artifact equals `e30_run_manifest.json:134-135` (status `exploratory_control_n1_not_cited`);
the bridge hash equals `reviews/ca_direction_c_20261208.md:26`.

`fused_conv_update.py` is **unchanged** in the range (`git diff f031504^..d4d5ba6` shows no hunk;
last touched at `c200aaa`), so this audit is about its integration, not its math. All three audited
source files compile: `conda run -n exp python -m py_compile` on the script, bridge, and kernel
exits 0.

What I ran (nothing written into the repo; GPU benchmarks intentionally **not** run):

1. `py_compile` on the three files (exit 0).
2. CPU-only import of `triadic_gdn_decode` and an executable probe of `_head_dim()` /
   `install()` with two fake author modules (Section 4.2).
3. Independent arithmetic over the artifact (speedups, thresholds, internal consistency of
   `rel_l2`/`max_abs`), and a cross-check against the earlier `p4_kernel_correctness` stage-2 result.
4. Geometry verification against on-disk configs (`checkpoints/{original,gdn340m,gdn1300m,gdn340m_kestrel}/config.json`).
5. Line-by-line equivalence of `torch_chain` vs the Triton kernel, and of the kernel call site in
   `decode_forward`.

What I did **not** do: re-run the GPU benchmark or recompute `rel_l2` from raw tensors (the
artifact stores only the two scalars per comparison; no tensors or input seed digests are saved).

---

## 2. `p4_cross_model_conv.py` — the shape probe

### 2.1 Is there a real correctness comparison, and is it valid?

Yes. The script computes both arms from the **same** tensors and the **same** initial history:

| Step | Reference (`torch_chain`, `:22-28`) | Kernel (`fused_conv_update.py:43-61`) |
|---|---|---|
| History | `cat([hist, proj], dim=1)` → `[B, CONV, C]` | reads rows `k=0..CONV-2` of `HIST`, then `PROJ` |
| Weight layout | `weight.T` → `[CONV, C]`, `w[k, c] = weight[c, k]` | `W + c*CONV + k` = `weight[c, k]` |
| Reduction order | `(h * w).sum(dim=1)` over `k = 0,1,2,proj` | `k = 0..CONV-2`, then `proj` last |
| SiLU | `conv[:, :act] = silu(conv[:, :act])` | `tl.where(c < ACT, silu, conv)` |
| Shift | `hist[:] = h[:, 1:, :]` | `hist[k] ← hist[k+1]`, `hist[CONV-2] ← proj` |

Inputs are identical by construction: `h_f = h_ref.clone()` at `:67` before `o_ref` is computed at
`:69`, so both start from the same random history; `p = proj1.squeeze(1)` (`:65`) is a view of the
same `proj1` the reference consumes as `[B,1,C]`. Shapes (`proj [1,C]`, `hist [1,CONV-1,C]`,
`weight [C,CONV]`) satisfy the kernel's implicit contract (`fused_conv_update.py:83-93` checks
dtype/contiguity only; see LOW-6). All three cases use one dtype (`bf16`, `:63`), so there is no
mixed-dtype or broadcast artifact.

The `hist` comparison (`:71`) covers the full `[1, CONV-1, C]` buffer, so a wrong row order or a
missed shift would be caught — and it reports 0.0.

**Why 0.0 is credible and not vacuous.** The kernel deliberately reproduces the reference's
rounding schedule: every product is rounded to the compute dtype before the FP32 accumulation
(`fused_conv_update.py:39-49`) and the sum is rounded to the compute dtype before SiLU (`:51-52`).
With bf16 and the same summation order this is bit-exact, which is exactly what
`p4_kernel_correctness_20261208_054520_v3.json` shows independently: bf16 cases are 0.0, fp32 cases
are ~1.5–2.6e-8 (`stage1`, 18 cases). So the `out.max_abs = 0.0` is a real bitwise match of two
distinct code paths, not a self-comparison.

`cmp` (`:31-35`) uses the reference as the denominator and clamps at 1e-12; the pass rule is
`out.rel_l2 <= 1e-3 and hist.rel_l2 <= 1e-3` (`:75`) — reasonable and applied to both tensors.

### 2.2 Artifact arithmetic and the "exact" claim

Artifact is self-consistent: `rel_l2 == 0.0` ⇔ `max_abs == 0.0` in all six comparisons;
`all_pass = true` (`:79`); `pass` agrees with the 1e-3 rule. Recomputed speedups from the stored
milliseconds match the stored `speedup` to the last digit:

| Case | torch ms | fused ms | stored speedup | recomputed | E30 table |
|---|---:|---:|---:|---:|---|
| C=3136 / D=128 | 0.16691200 | 0.05324800 | 3.1346155016657398 | 3.1346155 | 3.13x ✓ |
| C=3072 / D=256 | 0.14316800 | 0.04915200 | 2.9127603617969795 | 2.9127604 | 2.91x ✓ |
| C=6144 / D=512 | 0.14540800 | 0.04995200 | 2.9109545847500553 | 2.9109546 | 2.91x ✓ |

A true independent recompute of rel-L2 is not possible from this artifact (no tensors, no input
digest), and the note at `E30...md:20` correctly says the reference is the script's own
`torch_chain`, "not an independent numerical oracle". That is an accurate scope statement, not a
defect. Two residual limitations: the reference shares the *formula* with the kernel, so it cannot
detect a tap-order convention error common to both (that evidence lives in the adapter test
`tests/test_gdn340m_adapter.py::test_conv_tap_order_matches_spec_formula` and in the prefill
acceptance path, not here); and the artifact records no `dtype`, so "exact" cannot be tied to the
bf16 path that produced it (LOW-3).

### 2.3 Timing: what "single run" actually means

`bench` (`:38-48`) does **30 warmups**, then **100 event-timed iterations**, synchronising after
each iteration, and returns the upper median (`ts[50]`). So each number is *not* a single
iteration; it is one median per arm per geometry in **one process execution**. There is no
run-to-run replication, no range, and no CI — which is what makes 2.91x/3.13x a point estimate.

Honest but imprecise: `E30...md:20` says "Timing is a single run per width", which a reader can
misread as one iteration. The DA report already states the correct fact
(`reviews/da_direction_c_20261208.md:126`); the evidence doc should say "one median of 100 timed
iterations per width, no run-to-run replication".

Methodological notes (none changes the claim):

- The reference is always measured **before** the fused arm within each case (`:72-73`). On a
  4 GB laptop GPU with fluctuating clocks this ordering can bias the second arm favourably; an
  interleaved/ABBA order would remove it.
- Per-iteration `torch.cuda.Event` + `synchronize()` adds a few µs of GPU-side overhead to a
  ~50 µs fused kernel (~4–10%); it inflates the fused arm more than the reference, so the ratio is
  if anything understated. The absolute fused ms in the artifact should not be used as a TPOT
  component.
- The three cases run sequentially in one process with no allocator reset; the 3.13x for case 1 is
  not affected by a trend (case 3 is lower, not higher), so no obvious drift.
- Cross-check against the **independent** earlier run at the same geometry:
  `p4_kernel_correctness_...v3.json` `stage2` gives 0.141216 / 0.048128 ms = **2.934x** at
  C=3136. The new probe gives 3.135x — a 6.8% run-to-run difference (both arms ~11–18% slower in
  the new process). That is consistent with a launch-bound point estimate and supports "~2.9x"
  rather than three-significant-digit precision.

### 2.4 Are the geometries real, and are the synthetic cases truly synthetic?

The script loads **no checkpoint and no tokenizer** (`:8-19` imports only `torch` and the kernel;
`:60-68` uses `torch.randn` under `manual_seed(20261208)`). Therefore **all three** cases,
including the `E4 | 3136 | 128` row, are synthetic random-tensor probes at real geometries.

| Case | C | ACT | D | Verified geometry | Checkpoint |
|---|---:|---:|---:|---|---|
| "E4" | 3136 | 3072 | 128 | `checkpoints/original/config.json`: n_embd 1024, n_head 8, second_key_dim 4, D=128 → qkv `[3·1024 + 2·8·4, 1024] = [3136,1024]`, act 3072 | not loaded |
| "synthetic GDN-340M/Kestrel width" | 3072 | 3072 | 256 | `gdn340m`/`kestrel`: hidden 1024, 4 heads × 256, E=1, conv_size 4 → `[3072,1024]`, act 3072 | not loaded |
| "synthetic wide probe" | 6144 | 6144 | 512 | 2×3072; no checkpoint has D=512 | not loaded |

So the task's specific questions are answered: C=3072/D=256 and C=6144/D=512 are truly synthetic
(no checkpoint instantiated), and the C=3072 row is an exact match to the 340M/Kestrel conv width
and activation split. The `head_dim` field is **metadata only** — `D` is parsed at `:62` and used
only in the output dict at `:74`; the probe's only operative variables are C, ACT and CONV. A
reader must not infer head-dim sensitivity from the `head_dim` column.

The 1.3B note (`E30...md:20`) is **factually correct on every stated point**: its config has
`use_short_conv=false`, `hidden_size=2048`, `num_heads=4`, `head_dim=256`, so q/k/v are
`[1024,2048]` each and the qkv width is 3072. What it omits is that
`gdn1300m_adapter.py:17,216-218,321,613` installs a synthetic identity conv `[0,0,0,1]` (T8)
because the checkpoint has no conv weights. The C=3072 probe therefore shares the 1.3B's *width*
but measures no 1.3B conv workload at all. Since the row is labelled 340M/Kestrel, this is an
incompleteness rather than an over-claim (LOW-5).

### 2.5 Script hygiene

Correct: `TRITON_DEFAULT_FP_FUSION` hard assert (`:12-13`), output-overwrite refusal (`:56-57`),
schema tag (`:59`), `return 0/1` plus `raise SystemExit(main())` (`:82-86`), parent mkdir (`:80`).
Nits: no `torch.cuda.is_available()` guard (fails with a raw CUDA error on a CPU box), no dtype or
env recorded in the artifact, and the module docstring's "all channels SiLU" (`:4`) describes only
the 340M row — the default run's first case has ACT=3072 < C=3136.

---

## 3. `fused_conv_update` integration in `decode_forward`

The call site (`triadic_gdn_decode.py:198-204`):

```python
if _FUSED_CONV["enabled"]:
    from fused_conv_update import fused_conv_update
    conv = fused_conv_update(
        proj.squeeze(1), conv_hist, self.qkv_conv1d.weight,
        self.qkv_conv1d.act_channels,
    ).unsqueeze(1)
```

Checked against the kernel API (`fused_conv_update.py:64-100`) and the author model
(`third_party/TriadicLinearAttention/model.py:69-77,148-151`):

- **Weight layout** — `CausalConv.weight` is `nn.Parameter(torch.empty(channels, CONV_SIZE))`, so
  `[C, 4]` row-major with taps in the last dim; the kernel indexes `W + c*CONV + k`. Correct. The
  non-fused branch uses `weight.T` (`:207`), consistent.
- **`act_channels`** — the author sets `act_channels = 3*H*D`; the kernel applies SiLU to
  `c < ACT`. Matches the reference's `conv[:, :act]` (`:209-210`). For E4 that is 3072 of 3136, not
  all channels — the fused path handles the partial-SiLU split correctly.
- **Contiguity/dtype** — `proj` is a fresh linear output and `conv_hist` is either
  `proj[..., -3:, :].clone()` (prefill, `:175`) or the arena buffer `[B,3,C]`
  (`static_state_arena.py:53`); both contiguous; both bf16 in the bf16 runtime. The kernel raises
  (not silently casts) on a dtype or contiguity mismatch (`:85-93`).
- **State update** — the kernel shifts history in place, and the bridge correctly skips the
  Python-side write-back when fused (`:246-251`), so the two branches cannot disagree about who
  owns the buffer. Switching fused↔non-fused mid-run is safe because the buffer is mutated in
  place and never rebound.
- **Arena path** — `conv_hist = buf.conv_hist` (`:194`) has shape `[B,3,C]` = `[B,CONV-1,C]`,
  which is what the kernel assumes; the arena allocates `conv_size=3` (`p6_end_to_end_system.py:128`,
  `p4_model_level_experiment.py:104`).
- **No aliasing** — `PROJ` is a distinct tensor from `HIST` in both the model and the probe, and
  the kernel computes the full convolution before writing any history row, ascending, so no
  read-after-write race.

Empirical support (independent of the new script):

- `p4_model_smoke_20261208_054917.json:12-17` — E4 checkpoint, model level, one decode step:
  `state_rel_S = 0.0`, `state_rel_conv = 0.0`, `logits_rel_l2 = 0.0`, top-1 agree. The state
  comparison covers the whole `[1,3,3136]` conv buffer (`p4_model_level_experiment.py:128-137`).
- `p6_regression_headdim_20261208_152002.json:124-155` — the `fused_conv_eager` arm
  (`ARM_CFG = ("fused", True)`, `p6_end_to_end_system.py:63`) and the graph-replay fused-conv arm
  (`:51-56`) both match the two-pass baseline with `rel_l2 = 0.0`, `token_agreement = 1.0` over
  4 tokens. This also shows the in-place history update survives CUDA-graph replay with the
  fixed-address arena buffer.

No shape/stride or silent-state bug found in the integration. Two coverage gaps: every model-level
fused-conv artifact uses the **arena** path, so the dict-state branch (`:196-197, :249-251`) has no
artifact or test; and `fused_conv_update` validates dtype/contiguity but not shapes (LOW-6/LOW-7).

---

## 4. The runtime `_head_dim()` port

### 4.1 Diff

`_AUTHOR_MOD = {"mod": None}` (`:38`), `_head_dim(default=128)` (`:41-44`) reading
`getattr(m, "HEAD_DIM", default)` at **forward time**; the four literal-`128` sites are replaced at
`:135` (`_gate_parts`), `:144` (`_project`), `:159` (`prefill_forward`), `:187`
(`decode_forward`); `install()` sets `_AUTHOR_MOD["mod"] = author_model_module` as its first
statement (`:266`). In `_gate_parts`, `D` was already unused, so that substitution is a no-op.

### 4.2 Is it set reliably, and what happens with two models?

`install()` sets it unconditionally, and every bridge caller passes the `model` module object
(`import model as author_model` in `check_model_decode`, `p2_*`, `p3_*`, `p4_*`, `p5_*`,
`p6_end_to_end_system`, `p7_int8_model`, `pluggable_probe`, `profile_model_decode`, `quality_eval`,
`run_quality_eval`, `t4_paired_blocks`), so `getattr(mod, "HEAD_DIM")` is well-defined and returns
128 (the third_party default) for E4. Verified with a CPU-only probe:

```
before install            -> 128
install(module HEAD_DIM=128) -> 128
install(module HEAD_DIM=256) -> 256      # last install wins
install(module HEAD_DIM=128) again -> 128
install(module without HEAD_DIM) -> 128  # default fallback
```

So the global is a **single last-writer value**, not per model. If an E4 model and a 340M model are
installed in one process, both forward paths read the last-installed `HEAD_DIM`. The failure mode is
loud, not silent: `q.view(B,1,H,D)` / `gate_out(...).view(B,T,H,D)` / `o.reshape(B,T,H*D)` all use
the instance's true `H`, so a wrong `D` fails the first reshape or the output projection before any
numerics run, and `scale = D**-0.5` is therefore never reached with a silently wrong value. That
bounds the severity; it does not make the global a good design (MEDIUM-1).

Note the adapters are *not* the contamination source: they patch private module copies
(`gdn340m_adapter.py:116-120`, `gdn1300m_adapter.py:139-155`), so installing the adapter's GPT does
not touch the bridge's `model` module. The contamination requires calling bridge `install()` twice
with the same module object under two geometries — currently nothing does that.

### 4.3 Is the D=256 branch exercised anywhere?

No. This is the main residual:

- `p6_cross_session.py:24` uses the **adapter** `GDN340MSession`, whose decode computes
  `D = attn.qkv_sizes[0] // H` in the adapter (`gdn340m_adapter.py:624,660`), not `_head_dim()`;
  `E30...md:29` correctly says the session is "not the BF16 arena runtime".
- `p6_regression_headdim_20261208_152002.json` is E4 (D=128) only; there `_head_dim()` returns the
  same 128 as the old constant, so it cannot distinguish old from new code.
- No test references `_head_dim`, `install`, or `fused_conv_update`
  (`tests/test_profile_tool.py:46,56` imports the module only; `tests/test_static_state_arena.py`
  exercises the arena directly).

Consequence: the commit's "runtime head_dim" change is behavior-preserving for E4 but its stated
purpose (GDN-340M at D=256) has **zero** coverage in code, tests, or artifacts. The per-instance
derivation already used at `p7_int8_model.py:90` (`D = qkv_sizes[0] // H`) would remove the global
entirely and be self-evidently correct.

### 4.4 E4 keeps 128, and all literal sites are covered

Verified: the E4 config never patches `model.HEAD_DIM`, `_AUTHOR_MOD` is unset before install, and
`_head_dim()` returns 128 in both cases. `grep` finds no remaining literal 128 in the bridge except
the `default=` argument and its docstring; all four operative sites are converted.

Two residual "hardcoded 128" sites outside the bridge:

- `gdn340m_adapter.py:32-35` still documents the bridge as "left untouched: that bridge hard-codes
  D=128 in four places (T5: lines 85/94/109/131)". That sentence is now false in both content and
  line numbers (LOW-2).
- The arena drivers hardcode `K=128, V=128`: `p6_end_to_end_system.py:128`,
  `p4_model_level_experiment.py:104`, `p5_three_way_validation.py:122`, `p5_census.py:106`. A
  D=256 bridge run with the arena would allocate a `[B,H,E,128,128]` state and fail on
  `buf.S[:] = S` (loud). So the port alone does not enable a 340M model-level path (MEDIUM-2).

### 4.5 Regression artifact provenance

`p6_regression_headdim_20261208_152002.json` was generated at `git_head = 88c1746`
(`:13`), an ancestor of the change commit, and its `code_sha256` (`:14`) hashes only
`p6_end_to_end_system.py` (verified: `08cc8c4d…` equals the current driver), **not**
`triadic_gdn_decode.py`. The bridge bytes at run time are therefore not pinned. Behaviorally this
does not matter (old and new code both give 128 for E4, and `rel_l2 = 0.0` + 4-token agreement are
real), but the artifact cannot be used to prove the new code was exercised.

Also, `run_arm(..., state_evidence=False)` (`p6_end_to_end_system.py:143,202`) makes
`state_chain = []` and `first_logit_sha256 = null` for every arm, so the artifact's
`correctness_gate_graph_vs_eager` and `gate_supported` (`p6_end_to_end_system.py:360-374`) compare `[] == []` and
`null == null` — vacuously true on those two terms. The substantive evidence is the
`vs_baseline_first_logits.rel_l2 = 0.0` and `token_agreement = 1.0`. The artifact is correctly
flagged `exploratory_control_n1_not_cited`, so this is a LOW record-hygiene item (LOW-8).

---

## 5. Is any `E30...md` §1.1 claim unsupported?

| §1.1 claim / row | Status | Evidence |
|---|---|---|
| Row 1: C=3136, D=128, rel-L2 0.0, 0.1669/0.0532 ms, 3.13x | **Numbers supported; label incomplete** | Artifact `:5-20`; geometry matches `checkpoints/original/config.json`; but the probe is random-tensor synthetic (script `:60-68`), which the row does not say |
| Row 2: C=3072/D=256, rel-L2 0.0, 2.91x, "synthetic GDN-340M/Kestrel width" | **Supported** | Artifact `:22-38`; 340M/Kestrel config: hidden 1024, 4×256, E=1, conv 4 → C=3072, ACT=3072 exactly |
| Row 3: C=6144/D=512, rel-L2 0.0, 2.91x, "synthetic wide probe" | **Supported** | Artifact `:40-56`; no checkpoint has D=512; 2×3072 |
| "conv rel-L2 0.0" | **Supported, scope-disclosed** | `E30...md:20` says it is vs `torch_chain`, "not an independent numerical oracle"; consistent with `p4_kernel_correctness` bf16 0.0 / fp32 ~2e-8 |
| "Timing is a single run per width" | **Directionally honest, imprecise** | One median per width is correct; it is a median of 100 timed iterations, not one iteration |
| 1.3B note (`use_short_conv=false`, q/k/v `[1024,2048]`, head_dim 256, C=3072) | **All stated facts correct; incomplete** | `checkpoints/gdn1300m/config.json`; omits the T8 identity conv (`gdn1300m_adapter.py:17,321,613`) |
| §3:85 permitted bullet ("synthetic D=256 and C=6144 width probes (no checkpoint instantiated)") | **True but omits row 1** | Inconsistent with `EXPERIMENT_LOG.md:497` and `FINAL_STATUS.md:69`, which say *all* width probes are synthetic |

**Answer**: no numeric claim in §1.1 is unsupported. The unsupported *reading* is that the `E4` row
is a checkpoint measurement; the table and §3:85 should label it synthetic like the others.

---

## 6. Findings

No CRITICAL, no HIGH.

### MEDIUM-1 — `_head_dim()` is a process-global last-writer value with no coverage of its stated purpose

- Evidence: `triadic_gdn_decode.py:38-44` (global), `:266` (install writes it), `:135/:144/:159/:187`
  (forward-time reads); executable probe (Section 4.2) shows 128→256→128 switching; no test
  references `_head_dim`/`install`; `p6_cross_session.py:24` bypasses the bridge entirely;
  `fused_conv_update`/`_head_dim` have no `tests/` coverage.
- Impact: behavior-preserving for E4 (128), but two author models in one process share the last
  `HEAD_DIM`, so one of them computes with the wrong `D`; the failure is a reshape/view error
  before any numerics, so there is no silent numeric corruption. The D=256 branch is dead code
  today, so the change's only observable effect is the (unnecessary) global.
- Fix: derive per instance, `D = self.qkv_sizes[0] // self.n_head` (the author guarantees
  `qkv_sizes = [H*D]*3`, `model.py:148`; the adapter already uses this at `p7_int8_model.py:90`),
  and delete `_AUTHOR_MOD`/`_head_dim`. If the global is kept, add a test that installs a 256-dim
  module and asserts `_head_dim() == 256` and that an E4 forward still works.

### MEDIUM-2 — the port's docstring overpromises: D=256 is not usable in the arena path

- Evidence: `triadic_gdn_decode.py:42` ("128 for E4, 256 for GDN-340M"); arena drivers hardcode
  `K=128, V=128` at `p6_end_to_end_system.py:128`, `p4_model_level_experiment.py:104`,
  `p5_three_way_validation.py:122`, `p5_census.py:106`; CA already records that the FLA chunk needs
  132,612 B > 101,376 B shared memory at D=256 (`reviews/ca_direction_c_20261208.md:153`).
- Impact: a reader of the `_head_dim` docstring can believe the bridge now runs 340M decode; it
  cannot (arena state is 128×128, and the bridge prefill has no stepwise fallback — the FLA chunk
  exceeds SMEM at D=256). Fails loudly, not with wrong numbers.
- Fix: either derive `K/V` from the model in the four drivers and add the stepwise prefill
  fallback, or change the docstring to "E4 only; D=256 untested / requires arena + prefill work"
  and keep the current behavior.

### LOW-1 — §1.1 row 1 ("E4") is not labelled synthetic; §3:85 omits it

- Evidence: `E30...md:16` (row label only "E4"), `:20` (only C=6144 called synthetic), `:85`
  (only D=256 and C=6144 called synthetic); script `:60-68` loads no checkpoint; `EXPERIMENT_LOG.md:497`
  and `FINAL_STATUS.md:69` say all probes are synthetic.
- Fix: label the row "E4 geometry (synthetic tensors)" and extend §3:85 to "all three width
  probes (no checkpoint instantiated)". No number changes.

### LOW-2 — stale adapter comment claims the bridge still hardcodes D=128

- Evidence: `gdn340m_adapter.py:32-35` — "left untouched: that bridge hard-codes D=128 in four
  places (T5: lines 85/94/109/131)". After this change the bridge reads `_head_dim()` at
  `:135/:144/:159/:187`; the quoted line numbers were already stale.
- Fix: update the deviation note to say the bridge now derives `D` at runtime but remains E4-only.

### LOW-3 — the artifact does not record dtype, so "exact" is not tied to bf16

- Evidence: `p4_cross_model_conv.py:63` hardcodes `torch.bfloat16`; the artifact has no `dtype`
  key; `p4_kernel_correctness_...v3.json` `stage1` shows fp32 rel-L2 ≈ 1.5–2.6e-8 (not 0.0)
  because torch's fp32 reduction order differs.
- Fix: add `"dtype": "torch.bfloat16"` (and ideally `git_head`, `gpu`) to the schema; qualify
  "exact" as bf16 in prose if the number is reused.

### LOW-4 — timing wording and ordering

- Evidence: `bench` at `:38-48` (30 warmup / 100 iters / median / per-iter sync); reference always
  benched first (`:72-73`); one process, no replication; 3.135x here vs 2.934x in
  `p4_kernel_correctness_...v3.json` stage2 at the same C.
- Fix: say "median of 100 timed iterations, one run per width"; optionally interleave arms; do not
  quote more than two significant digits.

### LOW-5 — the 1.3B note omits the synthetic identity conv (T8)

- Evidence: `E30...md:20`; `gdn1300m_adapter.py:17` ("T8 synthetic identity conv: qkv_conv1d.weight
  = [0,0,0,1] per channel"), `:216-218`, `:321`, `:613`.
- Impact: C=3072 is a width match to the 1.3B, not a 1.3B conv measurement (the model has no
  trained conv).
- Fix: add "the 1.3B has no trained short conv (T8 identity), so this is a width match only".

### LOW-6 — `fused_conv_update` has no shape assertions

- Evidence: `fused_conv_update.py:83-93` checks dtype, contiguity and weight shape (`[C, CONV]` via
  `weight.shape[1]`) but never asserts `proj.shape == (B, C)` or
  `conv_hist.shape == (B, CONV-1, C)`. The kernel bakes the `[B, CONV-1, C]` stride into its
  addressing (`:44,59-61`).
- Impact: latent only. A `[B, CONV, C]` history (the naming in `static_state_arena.py:20` says
  `[B, conv_size, C]`) would make the kernel read rows 0..2 and ignore the last, silently; today
  all callers happen to use 3 rows and would fail earlier on the prefill slice assignment.
- Fix: add the two shape asserts (cheap, no perf cost) — this also documents the contract the
  bridge relies on.

### LOW-7 — model-level fused-conv evidence covers only the arena path

- Evidence: `p4_model_level_experiment.py:103-107` and `p6_end_to_end_system.py:127-131` always
  call `set_arena`; the dict-state fused branch (`triadic_gdn_decode.py:196-197,249-251`) has no
  artifact or test; `p4_model_smoke` and regression entry 22 both use the arena.
- Impact: low — same kernel call, only the buffer source differs — but the "fused conv is exact"
  claim at model level is arena-specific in the evidence.
- Fix: either note the scope or add one non-arena smoke step (cheap, same kernel).

### LOW-8 — regression artifact's gate flags are partly vacuous and the bridge is unpinned

- Evidence: `p6_regression_headdim_20261208_152002.json:13-14` (`git_head=88c1746` pre-commit,
  `code_sha256` = driver only), `:49,148` (`state_chain: []`), `:50,149`
  (`first_logit_sha256: null`), `:254-255` (`correctness_gate_graph_vs_eager`/`gate_supported`);
  driver `p6_end_to_end_system.py:143,202,360-373`.
- Impact: the "E4 regression PASS" rests on `rel_l2 = 0.0` and 4-token agreement, which are real;
  the gate booleans are degenerate at n=1/4 tokens and must not be cited. Artifact is already
  `exploratory_control_n1_not_cited`.
- Fix: record `state_evidence=true` and a hash of `triadic_gdn_decode.py` in future runs; do not
  cite `gate_supported` from this artifact.

---

## 7. Recommendations (priority order)

1. **MEDIUM-1**: replace `_head_dim()` with `self.qkv_sizes[0] // self.n_head` and delete
   `_AUTHOR_MOD`; or add a 256-dim install test. No artifact changes.
2. **MEDIUM-2**: fix the `_head_dim` docstring and either derive arena `K/V` from the model or
   document "E4 only" for the bridge. No artifact changes.
3. **LOW-1 / LOW-2 / LOW-5**: three documentation edits (`E30...md:16,20,85`;
   `gdn340m_adapter.py:32-35`). No numeric changes, no re-run.
4. **LOW-3 / LOW-4 / LOW-8**: schema/wording hygiene (`dtype`, "median of 100", bridge hash in
   future regression runs). No re-run.
5. **LOW-6 / LOW-7**: add shape asserts to the kernel wrapper and note the arena-only coverage.
   Optional.
6. **Do not** change the artifact, its hash, or the manifest. The 1,227-byte JSON is correct as it
   stands, `all_pass = true`, and the three speedups are reproducible arithmetic from its own
   fields.

---

## 8. Overall

**CONDITIONAL (artifact PASS; code-port conditions).** The probe is a clean, honest operator-level
measurement: same inputs/state/dtype in both arms, history state compared over the full buffer, no
checkpoint masquerading as a model result, medians of 100 event-timed iterations, and 3.13x /
2.91x / 2.91x reproduce exactly from the artifact. The fused-conv integration into
`decode_forward` is correct by inspection and corroborated by two independent model-level artifacts
(`state_rel_conv = 0.0`, `rel_l2 = 0.0`). The runtime `_head_dim()` port preserves E4 behavior but
is a process-global with no test and no D=256 execution; its docstring claims more than the code
can currently do. Fixing MEDIUM-1/MEDIUM-2 and the three documentation statements would make this
an unconditional PASS. Nothing here authorizes a 340M bridge claim, a paper claim, or any change to
the frozen artifacts.

*Read-only audit. The only file written is this report. No source, result, manifest, or signed
report was modified.*

---

## 9. Post-remediation recheck (2026-12-08)

**Snapshot**: the recheck began at `945d487` and was verified against the worktree at `c8c0751`;
HEAD advanced repeatedly while the audit ran (`945d487 -> 611c41e -> d0b159e -> 35959f2 -> 6bb6822
-> c8c0751`, and continued to move afterwards). No in-scope **code** changed across that span
(`git diff 945d487..c8c0751 -- triadic_gdn_decode.py fused_conv_update.py p4_cross_model_conv.py
gdn340m_adapter.py` is empty, and the hashes below were unchanged at the end of the recheck). The
only in-scope doc changes after `945d487` are in `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md`:
the arena-scope sentence at `:22` (commit `611c41e`) and a §4 provenance-wording edit (commit
`26a4f4c`); §1.1 and §3 are unchanged. Snapshot hashes (sha256, first 16 hex; worktree bytes):

| File | Hash | Bytes |
|---|---|---|
| `triadic-gdn-inference/src/models/triadic_gdn_decode.py` | `fe9cc99b...` | 11,156 |
| `triadic-gdn-inference/src/kernels/fused_conv_update.py` | `15b025e7...` | 4,592 |
| `triadic-gdn-inference/scripts/p4_cross_model_conv.py` | `9fdf8c17...` | 4,075 |
| `triadic-gdn-inference/src/models/gdn340m_adapter.py` | `870070b2...` | 72,798 |
| `submission/artifacts/E30_DIRECTION_C_EVIDENCE.md` | `31bee127...` | 12,990 |

### 9.1 Status of the five named items

| Item | Claimed fix | Status | Evidence |
|---|---|---|---|
| **MEDIUM-1** (global `_head_dim`, D=256 untested) | per-instance `attn.qkv_sizes[0] // attn.n_head`; E4=128, 340M=256 | **CLOSED (code)** | `triadic_gdn_decode.py:38-40`; call sites `:131, :140, :155, :183`; `install()` no longer writes a global (`:261`); `_AUTHOR_MOD` absent repo-wide. Executed on CPU: E4 128, GDN-340M 256, 1.3B 256. **No committed test** (`git diff 945d487..HEAD -- triadic-gdn-inference/tests` empty; no `_head_dim` reference under `tests/`) — verified by audit execution only. |
| **MEDIUM-2** (docstring overpromised D=256) | disclose arena K/V + SMEM limit, E4-only | **CLOSED (record)** | `E30...md:22`: "the arena drivers still allocate K=V=128 and the FLA chunk prefill is SMEM-limited at D=256, so this does **not** enable a 340M model-level runtime". The remaining statement in `_head_dim` ("128 for E4, 256 for GDN-340M") is a derivation description, now bounded by that sentence. |
| **LOW-1** (row 1 "E4" not labelled synthetic) | label all three synthetic | **CLOSED** | `E30...md:14` header "Probe (all synthetic; no checkpoint)", rows `:16-18` ("E4 geometry", "GDN-340M/Kestrel width", "wide probe"), `:20` "All three cases use `torch.randn` bf16 tensors with no checkpoint instantiated", `:92` "all three synthetic width probes"; `FINAL_STATUS.md:69` agrees. |
| **LOW-2** (stale adapter comment) | "per-layer D, bridge still E4-only" | **OPEN** | `gdn340m_adapter.py:32-35` still reads "`src/models/triadic_gdn_decode.py`, which is left untouched: that bridge hard-codes D=128 in four places (T5: lines 85/94/109/131)". The file was not touched in `945d487..c8c0751` (empty diff; last change `8639bc0`). The statement is now false and its line refs are stale (the four sites are `:131/:140/:155/:183` and are dynamic). |
| **LOW-5** (1.3B identity conv omitted) | T8 caveat | **CLOSED** | `E30...md:22`: "the adapter also installs a synthetic T8 identity conv (`[0,0,0,1]`), so this is a width match, not a 1.3B trained-conv measurement". |

Also closed as a side effect (not in the five-item list): LOW-3 (dtype) — `p4_cross_model_conv.py:64`
emits `"dtype": "torch.bfloat16"`, `E30...md:20` states bf16, and the status sidecar records it
(`e30_artifact_status_20261208.json:16`); LOW-4 (timing wording) — `E30...md:20` and
`p4_cross_model_conv.py:66` now say 30 warmups + 100 event-timed iterations, upper median, one run
per width, reference benched first; LOW-6 (shape asserts) — `fused_conv_update.py:83-96`; LOW-7
(arena-only model-level evidence) — appended at `E30...md:22` in `611c41e`.

### 9.2 What was re-executed / re-hashed

1. `conda run -n exp python -m py_compile` on the bridge, kernel and script — exit 0.
2. `_head_dim` execution probe: `E4 128`, `340M 256`, `1.3B 256`; `hasattr(d, "_AUTHOR_MOD") == False`.
3. New kernel asserts: five malformed calls (hist rows 2, hist C mismatch, 3-D weight, weight row
   mismatch, 3-D proj) all raise `ValueError` **before** any CUDA work, and valid production shapes
   (C=3136, hist `[1,3,3136]`, weight `[3136,4]`; C=3072) are accepted by the wrapper (kernel
   stubbed). No false rejection of the E4/340M geometry.
4. Provenance v6 is now correct for the script/artifact version split: `scripts_at_generation`
   `p4_cross_model_conv.py = ca01fc64...` (3,438 B) is the v1 producing script — identical to the
   worktree bytes I hashed at `d4d5ba6` and, for this file, also to the Git blob at `5342990`
   (extracted and hashed; the current note correctly calls these actual producing-worktree hashes,
   with `5342990` only the nearest base commit). `scripts = 9fdf8c17...` is the current v2
   worktree, `scripts_blob = 1eec5b67...`/3,980 B is the canonical LF v2 blob. The v1 artifact
   (`eb766b11...`, 1,227 B) is unchanged and its manifest entry also records
   `blob_sha256 e7babfec...`/1,168 B.
5. Status sidecar hash in provenance (`98d4152f...`, 14,207 B) matches the file; the sidecar carries
   `dtype`/`timing_note`/`exit_code` for the v1 artifact (22 entries).
6. `E30...md` §1.1 table numbers still equal the artifact exactly (0.1669/0.0532/3.13x;
   0.1432/0.0492/2.91x; 0.1454/0.0500/2.91x); no artifact was regenerated, which is correct — the
   script change is schema-only for future runs.

### 9.3 Remaining condition

**LOW-2** — `triadic-gdn-inference/src/models/gdn340m_adapter.py:33-34` (whole block `:32-35`).
Required edit: replace "that bridge hard-codes D=128 in four places (T5: lines 85/94/109/131)" with
the per-layer derivation (`D = qkv_sizes[0] // n_head`) and the E4-only scope (arena `K=V=128`, FLA
prefill SMEM-limited at D=256). Everything else in the block ("left untouched", the in-module
sigmoid gate note) is still accurate. Documentation-only; no re-run or artifact change.

### 9.4 Residual notes (not conditions)

- No regression test pins `_head_dim`; the 128/256 derivation is correct today but unprotected
  against a future refactor. A one-line unit test on a fake `attn` would close this permanently.
- `p4_cross_model_conv.py:63` generates `run_id` from wall-clock time independently of the `--out`
  filename, so a future v2 artifact can carry a `run_id` that disagrees with its filename (the
  historical v1 artifact has no `run_id`; the sidecar supplies `20261208_152306` from the filename).
- `EXPERIMENT_LOG.md:497` still attaches the word "synthetic" only to the C=3072/6144 probes; the
  trailing "no checkpoint is instantiated" covers all three, so it is ambiguous rather than false.
  Optional wording fix for symmetry with `E30:14-20`.
- LOW-8 (regression entry 22's vacuous `gate_supported`, driver-only hash) was not part of this
  remediation and remains as recorded; the artifact is uncited, so no action is required.

**Remediation verdict: CONDITIONAL** — MEDIUM-1, MEDIUM-2, LOW-1 and LOW-5 are closed and the
supporting provenance/schema changes check out; LOW-2 remains open at
`triadic-gdn-inference/src/models/gdn340m_adapter.py:33-34`. **Final: CONDITIONAL (remediation).**

---

**Closure addendum (HEAD `232158d`)**: LOW-2 closed at `469d1f0`; all remediation conditions
closed; final remediation verdict **PASS**. Verified at current HEAD: `gdn340m_adapter.py:33-35`
now reads "derives D per layer from qkv_sizes[0] // n_head but remains E4-only (arena K/V and FLA
prefill are not ported to D=256)"; `EXPERIMENT_LOG.md:497` says "three synthetic width probes (no
checkpoint instantiated)"; `tests/test_head_dim.py` passes 2/2 on CPU. This supersedes the §9
LOW-2 OPEN / CONDITIONAL status, which recorded the tree before `469d1f0`.
