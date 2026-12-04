# CA Audit — G1 adapter CODE DIFF (`gdn340m_adapter.py` + `test_gdn340m_adapter.py`)

**Role:** Critical Auditor (CA), SEAL five-role chain. **Date:** 2026-12-01.
**Review object:** `triadic-gdn-inference/src/models/gdn340m_adapter.py` (1209 lines) and
`triadic-gdn-inference/tests/test_gdn340m_adapter.py` (489 lines), both new/untracked.
**Spec:** `triadic-gdn-inference/src/models/gdn340m_weight_map.md` (CA-PASS'd by
`audit/CA_gdn340m_weight_map_review.md`) and `PHASE_G_PLAN.md` G1 (lines 8–33, esp. 22–24).
**Re-run (this audit):** `TRITON_DEFAULT_FP_FUSION=0 python -m pytest tests/ -q` in
`D:\experiment-tzh\triadic-gdn-inference` → **`87 passed in 58.17s`**. Collection confirms
**17 tests in `test_gdn340m_adapter.py`** and **87 total**; no skips/xfail on this machine.
**Independent probes (CA, not the implementer's report):**
- Live plan over the real 1.5 GB checkpoint metadata: `n_source=459`, `n_mapped=435`,
  `n_drop=24`, `n_bridge=24`, `n_target_only=72`, `n_targets=339`, `n_layers=24`; exactly 24
  `attn.D` keys; extra key raises `KeyError: Unmapped HF key`.
- Gate-path probe on a tiny converted model: randomising `gate_out.{weight,bias}` after load
  changes logits by **max|diff| = 0.0**; zeroing `g_proj.weight` changes logits by
  **max|diff| = 17.9066**. This proves the forward uses `g_proj` and ignores `gate_out`.
- Patch-isolation probe: after adapter load at D=8, a separately loaded author `model.py` copy
  has `HEAD_DIM=128` (distinct module object); an E4-style D=128 meta build succeeds after the
  adapter build; the adapter re-patches on every `_build_author_gpt`.
- Checker probe: on 512×17 logits with one position scaled 3×, `mean_positional_rel_l2` returns
  **0.003906 (PASS)** while the per-position relative L2 at that position is **2.0**.
- Red-line check: `git status --porcelain` shows no changes to `third_party/`, `checkpoints/`,
  existing tests, or `src/models/triadic_gdn_decode.py`; only new adapter/test/audit/smoke files
  plus unrelated pre-existing T4 result/log changes.

---

## Numbered findings

### 1. Mapping completeness and hard-error discipline — **PASS (non-blocking)**
- `plan_gdn340m_conversion` hard-errors on any key outside the 3 globals + 19 per-layer rules
  (`gdn340m_adapter.py:330-337`), on layer index outside `n_layer` (`:334-335`), duplicate
  source keys (`:354-356`), unaccounted source keys (`:357-359`), and target-table mismatch
  (`:360-364`).
- `build_gdn340m_state_dict` checks every target shape against the static table (`:426-434`),
  rejects duplicate target keys (`:432-433`), and verifies produced keys == table minus the
  allowed zero-filled `gate_out` pair (`:467-474`).
- Real-checkpoint plan re-run matches the spec accounting 459/459, 24 DROP, 24 BRIDGE; the test
  asserts the same (`test_gdn340m_adapter.py:113-173`, esp. `:121-137`). The extra-key negative
  test is present (`:191-195`).
- No silent skips found.

### 2. Concat orders and per-tensor transforms — **PASS (non-blocking)**
- qkv row order is q, k, v, each `H*D` contiguous (`gdn340m_adapter.py:252-258`; build
  `:452-454`), matching `model.py:148,162` and §B4.
- Conv order is squeeze(1) then q, k, v rows (`:259-265`; build `:455-458`), matching §B6.
- `gate_proj` is `[decay a (H*E) | beta b (H) | gate_rank zeros]` (`:266-271`, `:459-462`),
  matching `model.py:149` and A.2 #9–#11.
- `gate_up_proj` is gate first, up second (`:286-291`, `:463-465`), matching `model.py:183`
  and §B5.
- The patterned-mini test asserts exact constants per block, not only counts
  (`test_gdn340m_adapter.py:202-247`, esp. `:213-231`), and the CA live-plan print confirms the
  same row ranges. No transpose is needed (both sides store `nn.Linear` as (out,in)).

### 3. `attn.D` drop — **PASS (non-blocking)**
- Exactly one DROP rule per layer (`gdn340m_adapter.py:277-279`); build skips DROP (`:441-442`);
  the only allowed missing targets are `gate_out.{weight,bias}` (`:468-474`).
- Real plan: `n_drop=24`, exactly the 24 `model.layers.i.attn.D` keys; test asserts the exact
  DROP set (`test_gdn340m_adapter.py:127,134-135`) and mini conversion asserts no `attn.D`
  survives (`:238`).
- Official side also drops exactly `.attn.D` before loading the FLA model
  (`gdn340m_adapter.py:988-993`), consistent with T4 and the CA weight-map review finding 5.

### 4. `gate_out` zero-fill / T3 gate substitution — **PASS (non-blocking)**
- `gate_out.{weight,bias}` are the only allowed missing author parameters and are explicitly
  zeroed after `load_state_dict` (`gdn340m_adapter.py:526-535`); the plan also records them as
  ZERO_INIT (`:343-351`). The `gate_proj` gate_rank block is zero-filled in the concat
  (`:459-462`) and is not read by the bridge.
- The forward never calls `attn.gate_out` or `attn.o_norm`'s sigmoid path. It computes
  `g = attn.g_proj(x_ln1).view(B,T,H,D)` post-kernel and applies
  `_gated_norm_gated` = `RMSNorm(o) * weight * silu(g)` (`:551-559`, applied at `:627-628` and
  `:670-671`), which is the official FLA `FusedRMSNormGated` swish-gate algebra
  (`fused_norm_gate.py:98-107`). This matches the spec T3 formula
  `o = RMSNormGated_w(silu(g_proj(x_ln1)))`, **not** an ignored gate.
- Empirical proof (CA probe): randomising `gate_out` after load changed logits by 0.0; zeroing
  `g_proj` changed logits by 17.9. The tiny end-to-end test also compares against official FLA
  (`test_gdn340m_adapter.py:459-489`, rel < 1e-3), which would fail if the gate were omitted or
  `gate_out` used.

### 5. Runtime patch T1/T5 (`HEAD_DIM`, `NORM_EPS`) — **PASS (non-blocking, 1 condition)**
- `_configure_author_module` patches module globals before construction
  (`gdn340m_adapter.py:126-136`); `_build_author_gpt` calls it before `mod.GPT(cfg)`
  (`:489-508`). All author uses of `HEAD_DIM` are runtime reads, not import-time captures:
  `model.py:19` (definition), `:118` (`Attention.forward`), `:146` (`TriadicGDN.__init__`),
  `:161` (`TriadicGDN.forward`), `:205` (`GPT.__init__` assert). `NORM_EPS` uses are likewise
  runtime/constructor reads (`model.py:21,55,104-105,190,192,212`). No import-time tensor shape
  or einsum dim is frozen from `HEAD_DIM=128`; the CA weight-map review's T1 feasibility holds.
- Patch isolation: `_author_model_module` loads `model.py` under the private name
  `g1_author_model` (`:113-123`), while the E4 path imports the same file as `model`
  (e.g. `scripts/check_bridge_logits.py:25`). CA probe: after adapter load, a fresh
  `model.py` copy reports `HEAD_DIM=128` and is a different object; an E4-style D=128 meta build
  succeeds after a D=8 adapter build; every `_build_author_gpt` re-patches to the requested
  geometry. Therefore the E4 path is not contaminated by the adapter in the existing process
  pattern.
- Condition: the patch is **not restored**; after a G1 build the private module's globals remain
  `HEAD_DIM=256`/`NORM_EPS=1e-6` (or 8/1e-6 for a mini build). Any future code that reuses the
  same `g1_author_model` object to construct an E4 module without going through
  `_build_author_gpt` would see the leak. Existing E4 code does not do this. Add a save/restore
  context or an explicit assertion that only the requested geometry is built, and document the
  process-global mutation. No `third_party/` file was edited.

### 6. CPU FLA shim (`_fla_cpu_context`) — **PASS (non-blocking, disclose limitation)**
- `fla_cpu_shim` saves and restores `fla.layers.gated_deltanet.{chunk_gated_delta_rule,
  fused_recurrent_gated_delta_rule,causal_conv1d,ShortConvolution,FusedRMSNormGated}` and
  `fla.modules.activations.ops.swiglu_fwd` (`gdn340m_adapter.py:874-900`); restoration is in
  `finally`. `_fla_cpu_context` selects the shim **only** for `device.type == "cpu"`
  (`:910-911`); GPU runs use the unshimmed official FLA model. No GPU masking path exists.
- `_cpu_recurrent` re-derives the official fused_recurrent algebra at E=1: L2 eps 1e-6
  (`:760-761`), beta sigmoid (+`allow_neg_eigval` ×2) (`:763-766`), decay
  `-exp(A_log)*softplus(g+dt_bias)` (`:767-770`), `k2=q2=1` (`:774`), and the official state
  transpose `[N,H,V,K] ↔ [B,H,E,K,V]` (`:776-784`). This matches the Triton kernel lines
  `fused_recurrent.py:114-161` and the wrapper's `state_v_first` allocation
  (`fused_recurrent.py:224-225`).
- Torch ports: conv (`:788-798`, `:801-839`), gated RMSNorm (`:842-866`), swiglu
  (`:869-871`) match the FLA formulas (`fused_norm_gate.py:98-107`,
  `activations/ops.py:533-604`). The conv tap convention is independently unit-tested against
  the spec formula (`test_gdn340m_adapter.py:285-301`), not only via the shim.
- Limitation (disclosed in the adapter docstring `:39-48`): the adapter's CPU prefill and the
  official CPU shim both call `naive_recurrent_triadic_gdn`, and both use the same
  `_depthwise_causal_conv` helper. The CPU smoke therefore validates weight mapping + bridge
  glue, but **cannot** detect a shared recurrence/conv bug or a chunk-vs-recurrent numerical
  difference. This is acceptable only if clearly labelled; the JSON label must not imply the
  pre-registered GPU kernel comparison was run on CPU.

### 7. Acceptance checker integrity — **FAIL (blocking: B1 + B2)**
Core plumbing that does pass:
- Fixed seed and one prompt shared by both sides (`gdn340m_adapter.py:1096-1097`); both greedy
  loops use the same rule, last-position argmax then feed back
  (`GDN340MSession.greedy:723-731`, `FLAReferenceSession.greedy:945-953`).
- (c) is exact shape equality, fp32, finite on **all** states, plus layer-count equality
  (`:1043-1056`); NaN states fail (`:1051-1052`). It intentionally does not compare state
  values (criterion (c) is shape+finite).
- NaN logits make `mean_positional_rel_l2` return NaN, and `NaN <= 1e-2` is False → FAIL
  (`:1021-1023`, `:1103`). `greedy_match_rate` rejects empty or unequal-length lists
  (`:1026-1033`). `write_acceptance_result` refuses overwrite (`:1153-1161`); `main` returns
  2 on overwrite (`:1198-1205`).
- Tests cover pass/fail plumbing and the metric definitions
  (`test_gdn340m_adapter.py:331-400`).

**B1 (blocking): pre-registered criterion (a) is not implemented.**
- `PHASE_G_PLAN.md:24` pre-registers: “(a) 固定 512-token 序列上，我方 fused/two_pass 对 FLA
  官方 fused_recurrent 的逐位置 logits 相对 L2 距离 ≤ 1e-2”.
- Our side: `GDN340MSession.prefill` always calls `_attn_prefill` (`:690-706`), which on CUDA
  uses `chunk_triadic_gdn` (`:617-622`) and on CPU uses `naive_recurrent_triadic_gdn`
  (`:623-626`). The fused/two_pass kernels are only used in `_attn_decode` (`:651-664`).
- Official side: `FLAReferenceSession.prefill` calls the standard FLA model forward
  (`:925-933`). The FLA layer chooses `mode='chunk'` for q_len=512 (the checkpoint config has
  `"attn_mode": "chunk"`, `checkpoints/gdn340m/config.json:7`; mode selection
  `fla/layers/gated_deltanet.py:227-232`), and `load_fla_reference` does not override
  `attn_mode` (`:978-1002`). Thus criterion (a) as coded compares **our chunk prefill vs
  official chunk prefill**, not the pre-registered **our fused/two_pass vs official
  fused_recurrent**. The adapter's docstring claim “the kernel-vs-kernel (fused/two_pass vs
  official fused_recurrent) comparison is the GPU run” (`:46-48`) is not true for (a) with
  this harness.
- Consequence: the reported CPU smoke “(a) rel L2 4.66e-7” (`opt_g1_cpu_smoke.json:2,10,
  349-352`) was run at seq_len=32 / greedy=8, device=cpu, decode_mode=**reference**, i.e. both
  sides use the same `naive_recurrent_triadic_gdn` (ours directly; official via the shim). It
  is a mapping/glue check, not the pre-registered (a), and cannot be counted as kernel
  evidence. A full 512/200 GPU run with the current harness would also compare chunk-vs-chunk
  for (a).

**B2 (blocking until the pre-registration is clarified): the (a) statistic can hide a gross
per-position error.**
- `mean_positional_rel_l2` returns the **mean** of per-position
  `||ours-fla||/||fla||` (`:1015-1023`), and `acceptance_check` passes only that mean
  (`:1102-1103`). CA probe: with 512 positions and one position scaled 3×, mean = 0.003906
  (would PASS ≤1e-2) while the per-position relative L2 at the bad position is 2.0. The test
  only checks scaling (`test_gdn340m_adapter.py:367-373`) and does not cover outliers.
- If “逐位置 … ≤1e-2” means every position, this is a lenient checker: it can report PASS for
  a model that is grossly wrong at one or a few positions. Report both mean and max and enforce
  the pre-registered interpretation; if the intended metric is mean, amend the pre-registration
  in writing before the run (post-hoc metric choice is not acceptable).

### 8. Full-size acceptance readiness — **CONDITION (blocking for the G1 acceptance run, not
for the mapping code)**
- Full-size flags exist and default to the pre-registered sizes: `--seq-len 512`,
  `--greedy-tokens 200`, `--device cpu|cuda`, `--decode-mode fused|two_pass|reference`,
  `--out`, `--no-write` (`gdn340m_adapter.py:1168-1205`; defaults
  `:1171-1181`). The CLI is executable and the tests assert the sizes
  (`test_gdn340m_adapter.py:412-418`).
- Blockers/footguns:
  1. `--device` defaults to **cpu** (`:1173`); a default invocation is not the GPU kernel run.
  2. `--cpu-smoke` only changes sizes (`:1185-1189`); it does **not** change `--out` from
     `opt_g1_acceptance.json` (`DEFAULT_OUT:82`, `:1179-1180`). A 32/8 CPU smoke can therefore
     occupy the pre-registered acceptance path and carry `"overall": "PASS"`.
  3. No G-run wrapper is in this diff (START/END real exit code, abort on exit/memory/finite/
     rel-logits, retry with new run_id, explicit `TRITON_DEFAULT_FP_FUSION=0`), although
     `PHASE_G_PLAN.md:59-65` requires one. The CLI does return 0/1/2 and records `env`, which is
     necessary but not sufficient.
  4. No GPU test exists. The two fp32 340M models plus CUDA context/activations on the 4 GB
     RTX 3050 Ti are a memory risk; the plan's 0.77 GB estimate assumes BF16, while this adapter
     loads both sides fp32 (~1.36 GB each). `acceptance_check` holds both models simultaneously
     (`:1087-1092`).
  5. Criterion (a) remains chunk-vs-chunk even at full size (B1), so a successful 512/200 run
     would not satisfy the pre-registration as written.

### 9. Test quality — **PASS (non-blocking caveats)**
- 87 passed / 17 new / 0 skipped on this machine; exact command above. No xfail.
- Meaningful, not just smoke:
  - Real-checkpoint plan/shape table and exact DROP/BRIDGE sets
    (`test_gdn340m_adapter.py:113-173`); meta-built author module parameter table
    (`:176-188`); exact concat/slice constants (`:202-247`); conv tap formula (`:285-301`);
    acceptance pass/fail and NaN/unsqueezed-state logic (`:331-400`); writer refusal
    (`:403-409`); CLI sizes (`:412-418`); env assertion (`:421-427`); tiny end-to-end
    ours-vs-official cross-check with rel < 1e-3 and greedy >= 0.95 (`:459-489`).
- Weaknesses:
  - `test_docstring_deviations_recorded` only checks `len>=6` and a couple of keywords
    (`:430-435`); it does not catch the truncated `deviations` list (finding 11).
  - No test asserts the criterion (a) kernel pair (B1) or a max/outlier rel-L2 (B2).
  - No CUDA test for `_attn_decode` fused/two_pass; the first real exercise is the full GPU run.
  - The two real-checkpoint tests are `skipif` on checkpoint presence (`:113,176`); on a
    checkpoint-less machine they silently reduce coverage (no `--strict` check).
  - `_save_tiny_fla_model` does not persist a `gate_rank` (`:446-451`), so the cross-check uses
    the default 128 rather than `MINI["gate_rank"]=4`; harmless because the block is unused, but
    the test geometry is not exactly the mini config.

### 10. Red lines (`third_party/`, `checkpoints/`, frozen artifacts, existing tests,
`triadic_gdn_decode.py`) — **PASS (non-blocking)**
- `git status --porcelain` (repo root `D:\experiment-tzh`): the only G1 additions are
  `src/models/gdn340m_adapter.py`, `tests/test_gdn340m_adapter.py`,
  `results/end_to_end/opt_g1_cpu_smoke.json`, and `audit/CA_gdn340m_weight_map_review.md`.
  No changes under `third_party/`, `checkpoints/`, `src/kernels/`, `src/models/triadic_gdn_decode.py`,
  or existing tests; `git diff --stat` shows only unrelated pre-existing T4 result/log changes
  (`opt_t4_...claim` deletion, `phase1_profile_rm_r2.log` modification).
- The runtime `HEAD_DIM`/`NORM_EPS` patch is in-memory only; no third_party file is edited.
- Note: `third_party/` is not tracked by the root repo, so `git status` cannot prove its
  content; the adapter only imports it and monkeypatches module attributes at runtime. If the
  process requires cryptographic proof, add a SHA/`git -C` check for the vendored trees.

### 11. Process condition from the CA weight-map review — **CONDITION (non-blocking code)**
- The CA-PASS review’s condition (i) required the weight map’s header to add an explicit
  “CA-review-gated / do not modify frozen artifacts” statement **before** implementation
  (`audit/CA_gdn340m_weight_map_review.md:42-44,68`). The md still says only
  “Status: evidence-complete, CPU/read-only” (`gdn340m_weight_map.md:3`); it was not amended.
- Condition (iii), spelling the full official reference path
  `fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule` once, is also not met in the
  adapter docstring (it refers to “official fused_recurrent”/`fused_recurrent.py`, e.g.
  `gdn340m_adapter.py:39-48,87`).
- These are process/documentation conditions; they do not change the mapping math, but the
  audit chain should close them before the G1 run is signed.

### 12. Minor code/documentation nits — **CONDITION (non-blocking)**
- `_deviations()` returns only the first physical line of each `DEVIATION:` paragraph
  (`gdn340m_adapter.py:102-106`); multi-line entries are truncated in every report/artifact.
  Confirmed in `opt_g1_cpu_smoke.json:372-378` (e.g. the L2-eps and gate_out paragraphs stop
  mid-sentence). Fix by joining continuation lines and strengthen the test.
- `load_gdn340m` docstring says the geometry side-channel is on `cfg.gdn_geom` (`:511-514`),
  but the code sets `gpt.gdn_cfg` / `gpt.gdn_geom` (`:506-507`); `cfg` itself has no
  `gdn_geom`. Fix the docstring or set the attribute.
- `author_config_and_geometry` validates `second_key_dim`, `expand_k`, `expand_v`, and hidden
  geometry, but does not assert `conv_size==4`, `use_gate/use_short_conv/use_output_norm/use_beta`,
  `qk_activation=="silu"`, `qk_norm=="l2"`, or `tie_word_embeddings==False`
  (`:147-188`). The selected checkpoint matches; a wrong config could silently change the
  forward. Add hard errors (the GDN checkpoint is fixed, so this is hardening).
- `plan_gdn340m_conversion`'s `seen_layers` is populated but unused (`:338`); `_layer_suffix_rules`
  takes `gr` but does not use it (`:245`); harmless dead code.
- `state_criterion` compares state shapes/dtype/finiteness, not values (`:1043-1056`). This is
  consistent with pre-registered (c) (“finite + state shape”), but if a value-level state check
  is later added, remember the official layout is `[N,H,V,K]` and ours is `[B,H,K,V]`
  (K=V=256 makes the shape comparison blind to the transpose; md §D).
- `acceptance_check`’s payload does not record the checkpoint SHA-256, git commit, or GPU name;
  it records torch/fusion/device. For reproducibility, add the registered checkpoint hash
  (`checkpoints/gdn340m/SHA256REGISTRATION.json`) and a `kernel_pair`/`reference_impl` field so
  a reader cannot mistake a CPU shim run or a chunk-vs-chunk run for the pre-registered GPU pair.

---

## Blocking list (must be fixed/closed before G1 acceptance can be claimed)

1. **B1 — pre-registered (a) not implemented.** Implement and run `our fused/two_pass vs
   official fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule` per the pre-registration,
   or obtain a written DA/owner amendment to the criterion. The current harness compares
   chunk-vs-chunk (GPU) or naive-vs-naive (CPU shim) and cannot produce the named evidence.
2. **B2 — rel-L2 aggregation can hide per-position errors.** Report and enforce the
   pre-registered per-position criterion (e.g. max over positions), or formally amend the
   pre-registration to mean. The CA probe shows mean=0.003906 with max=2.0 on a 512-token
   sequence.
3. **B3 — no full-size GPU evidence.** The only executed acceptance is a 32/8 CPU
   reference-vs-shim smoke (`opt_g1_cpu_smoke.json`); no 512/200 GPU fused/two_pass-vs-
   fused_recurrent run exists. Execute it with the G-run wrapper (real exit code, abort/retry,
   `TRITON_DEFAULT_FP_FUSION=0`, memory guard) before any PASS claim. This is blocking for the
   G1 acceptance run; the mapping/forward code itself does not need a GPU rerun to pass this
   diff review.

## Non-blocking conditions (should be fixed, not blockers for the mapping code)

- Restore/guard the runtime `HEAD_DIM`/`NORM_EPS` patch; document the private-module mutation.
- Fix `_deviations()` truncation and strengthen `test_docstring_deviations_recorded`.
- Change `--cpu-smoke` to a distinct default output (or add `smoke: true` and refuse the
  acceptance path); make `--device cuda` explicit for the full run.
- Add config-flag hard errors (`use_gate`, `use_short_conv`, `use_output_norm`, `use_beta`,
  `qk_activation`, `qk_norm`, `conv_size`, `tie_word_embeddings`).
- Add a GPU skipif test for the fused/two_pass decode path and a max/outlier rel-L2 test.
- Add the CA-gated/frozen-artifact header to `gdn340m_weight_map.md` (condition (i)) and spell
  the full official reference path once.
- Add checkpoint SHA/git/GPU metadata to the acceptance payload.

---

## Summary (<=30 lines)

1. Suite re-run: **87 passed in 58.17s**, 17 new, no skips/xfail; the implementer's count is accurate.
2. Mapping **PASS**: 459/459 HF keys, hard errors on unknown keys, q/k/v + conv + gate + gate_up orders correct, 24 `attn.D` dropped.
3. Gate **PASS**: `gate_out` zero/unused (randomise → logit diff 0.0); `g_proj` post-kernel silu (zero → diff 17.9).
4. T1/T5 **PASS**: all `HEAD_DIM`/`NORM_EPS` reads runtime; private `g1_author_model` distinct from E4 `model` (fresh 128; E4 D=128 build works); patch not restored (non-blocking).
5. CPU shim **PASS**: restored/CPU-only; algebra matches; CPU smoke shares naive/conv → weights/glue only, not kernel evidence.
6. **B1 FAIL**: (a) is chunk-vs-chunk, not our fused/two_pass vs official fused_recurrent; CPU smoke is 32/8, device=cpu, reference.
7. **B2 FAIL**: mean rel-L2 PASSes one 2.0 per-position outlier (mean 0.003906); enforce max or amend pre-registration.
8. Basic checker **PASS**: fixed seed/shared prompt, same greedy rule, exact state shape/dtype/finite/layer count, NaN fail, refuse-overwrite, exit codes.
9. Full-size **CONDITION**: flags 512/200; default cpu; `--cpu-smoke` can write acceptance path; no G-run wrapper; no GPU test; two fp32 340M models on 4 GB is tight.
10. Tests **PASS with caveats**: real plan/meta table, exact concat constants, conv tap, pass/fail plumbing, tiny cross-check; deviations test weak; no GPU/outlier test.
11. Red lines **PASS**: no changes to `third_party/`, `checkpoints/`, `src/kernels/`, `triadic_gdn_decode.py`, or existing tests; unrelated pre-existing T4 worktree changes only.
12. Process **CONDITION**: md header from CA weight-map review condition (i) missing; full official reference path not spelled; `cfg.gdn_geom` doc nit; truncated deviations.
13. Verdict: mapping/forward code **PASS**; acceptance evidence **FAIL** on B1/B2; B3 (512/200 GPU run) required before any G1 PASS claim.

CA_VERDICT: FAIL (blocking: (B1) pre-registered acceptance (a) is not implemented — harness compares our chunk prefill vs official chunk prefill, not our fused/two_pass vs official fused_recurrent; (B2) mean rel-L2 can PASS a 2.0 per-position outlier on a 512-token sequence; (B3) only a 32/8 CPU reference-vs-shim smoke exists, no 512/200 GPU fused/two_pass-vs-fused_recurrent evidence. Mapping/forward code itself passes.)
