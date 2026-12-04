# CA Audit — G1 adapter spec `src/models/gdn340m_weight_map.md` (pre-implementation PLAN/diff review)

**CA role:** Critical Auditor, SEAL five-role chain. Date: 2026-12-01. All evidence re-run or read from source; md claims not trusted.
**Re-run:** `python scripts/gdn_key_analyze.py` (workdir `triadic-gdn-inference`) executed successfully — full inventories below are from the live run, not from the md.

---

## Numbered findings

### 1. Weight-mapping rows vs actual tensors — **PASS** (non-blocking)
Re-ran the evidence script: HF `checkpoints/gdn340m/model.safetensors` = **459 keys** (3 global + 24 layers × 19/layer, 19 distinct patterns, layer ids 0..23); E4 `checkpoints/original/model.safetensors` = **315 keys** (3 + 24 × 13). Spot-checked **16 rows** against live `safe_open` reads (requirement ≥8):
- `attn.q/k/v_proj` (1024,1024) ✓; `q/k/v_conv1d` (1024,1,4) ✓; `a_proj` (4,1024) ✓; `b_proj` (4,1024) ✓; `A_log` (4,) ✓; `dt_bias` (4,) ✓; `D` (4,) ✓; `g_proj` (1024,1024) ✓; `o_norm` (256,) ✓; `o_proj` (1024,1024) ✓; `mlp.gate` (2816,1024), `mlp.up` (2816,1024), `mlp.down` (1024,2816) ✓; globals `embeddings/lm_head` (32000,1024), `norm` (1024,) ✓.
- E4: `qkv_proj` (3136,1024) ✓, `qkv_conv1d` (3136,4) ✓, `gate_proj` (168,1024) ✓, `A_log`/`decay_bias` (32,) ✓, `gate_out.w` (1024,128)/`b` (1024,) ✓, `o_norm` (128,) ✓, `gate_up` (5632,1024) ✓.
- Coverage: **459/459 HF keys mapped** (md §A.3 accounting re-verified against script pattern counts). No HF key uncovered. `attn.D` = the only HF DROP, stated with justification (row 14). E4-only keys (`gate_out.*`, `gate_proj[8:136]`, k2/q2 qkv rows) all have stated dispositions (md §A.3, §B7); none silently dropped. No HF `.bias` keys exist (conv bias claim ✓).

### 2. T1 feasibility (D=128→256) — **PASS** (non-blocking)
Citations all exist exactly as claimed: `gdn_joint.py:239` `assert D == 128 and v.shape[-1] == 128` ✓; `sm90_joint_fwd.py:431` `assert KD == 128 and DV == 128` ✓; `sm90_joint_fwd_split.py:440` ✓; `model.py:19` `HEAD_DIM = 128` ✓; `model.py:205` `assert cfg.n_head * HEAD_DIM == cfg.n_embd` ✓. **CRITICAL question answered: neither G1 path needs the author's CuTe kernel** —
- Prefill: FLA `chunk_triadic_gdn` explicitly allows K ≤ 256 (`fla/ops/triadic_gdn/chunk.py:168-169`), scale default `K**-0.5` (:181-182) ✓.
- Decode: our Triton kernels are fully dynamic — `triadic_decode_fused.py:79-91` (`KD=K`, `BLOCK_K=next_power_of_2(K)`, E from `k2.shape[-1]`, **zero head-dim asserts** in file); `triadic_decode_two_pass.py:103-110` same pattern, no asserts. Grep of `src/` for `128` finds **exactly** the 4 bridge literals T5 lists (`triadic_gdn_decode.py:85,94,109,131`) — T5 list is complete.
- Bridge never calls `gdn_joint_call`: `install()` replaces `TriadicGDN.forward` (`triadic_gdn_decode.py:186`) with dispatch that runs FLA chunk / Triton only. So D=256 runs on both G1 paths → feasibility verdict correct.

### 3. T3 gate substitution = bridge-layer, post-kernel — **PASS** (non-blocking)
Gate never touches the state update in either codebase: author `model.py:170` `gdn_joint_call(...)` then `:172` `o = self.o_norm(o, self.gate_out(gate_in)...)`; FLA kernel call `gated_deltanet.py:302-318` then `:348-350` `o = self.o_norm(o, g)`. Our bridge stores state **before** the gate: `triadic_gdn_decode.py:119` (prefill, gate at 120) and `:170` (decode, gate at 174). T3 rewires only those post-kernel lines → legitimate bridge trick under PHASE_G_PLAN.md:23; kernel math/state untouched.

### 4. T2 `second_key_dim=1` branch — **PASS** (non-blocking)
Branch is real, not invented: `model.py:148` `qkv_sizes = [H*D]*3 + [H*E]*2*(E>1)` (→3072 at E=1) and `model.py:167-168` `else: k2 = q2 = torch.ones(B,T,H,1,...)` ✓. E=1 is first-class in every kernel on the G1 path: FLA triadic doc `chunk.py:118` "`E = 1` with `k2 = q2 = 1` is Gated DeltaNet" ✓; `E = k2.shape[-1]` derived at runtime (`chunk.py:156`; `triadic_decode_fused.py:81`; `two_pass` same); author `gdn_joint.py:262` `use_cute = ... k2.shape[-1] in (1,2,4,8,12,16)` (and docstring :255) ✓. E enters as constexpr/shape (BLOCK_EK, grid unaffected) — no dispatch change that E=1 cannot take.

### 5. D-drop (T4) vs official FLA — **PASS** (non-blocking)
`fla/layers/gated_deltanet.py` contains **no `D` token at all** (grep `\bD\b` → only the word "Delta" in docstring line 32): `__init__` (:148-198) defines no `self.D`; both kernel calls (:302-318 chunk, :320-336 fused_recurrent) pass no D. Official logits are D-free → dropping the HF `attn.D` tensor matches official behavior exactly. Not a math change.

### 6. State shape claim (acceptance c) — **PASS** (non-blocking)
- Official: `fused_recurrent.py:224-225` → `state_v_first=True` (set by layer:313/:334) allocates `final_state = q.new_empty(N, HV, V, K, dtype=torch.float32)` = **(1,4,256,256) fp32** ✓ — spec states this with correct file:line evidence.
- Ours: `get_state_snapshot` returns `rec["S"]` (`triadic_gdn_decode.py:79-81`), created at `:119` from `chunk_triadic_gdn` final state, contract `[N,H,E,K,V]` fp32 (`triadic_gdn/chunk.py:138,154`, dtype fp32) → **[1,4,1,256,256]**; T6 E-squeeze → (1,4,256,256), shape-equal to official (K=V=256 makes [K,V] vs [V,K] axis order shape-invisible; spec says transpose (2,3) for value-level compare). 24 MiB total math checks: 24×4×256×256×4B = 25,165,824 B ✓. Conv-cache packing difference disclosed with mapping (md §D).

### 7. Spec completeness (lm_head tying, conv order, gate_up order, transforms) — **PASS** (non-blocking, 1 note)
- lm_head/embedding tying: §A.1 with `tie_word_embeddings=false` config evidence + independent `lm_head.weight` tensor read ✓.
- conv1d q/k/v ordering: §A.2 rows 6-8 + §B6 — row order [q,k,v] aligned with `qkv_proj`; author split order `model.py:148,162` and FLA fused cat `layer:248,249-256,268` both q,k,v ✓; no bias both sides (author `model.py:76`, FLA `layer:103`, no HF bias keys) ✓; tap-order source-identical claim verified (`conv_split_act.py:49` vs `fla/modules/causal_conv1d/ops.py:108`, verbatim `o_w == (i_w + W - 1)`; provenance docstring `conv_split_act.py:7`).
- gate_up concat order: §A.2 row 19 + §B5 — author `gate, up = self.gate_up_proj(x).chunk(2, dim=-1)` (`model.py:183`) = **gate first**; FLA `gate, y = gate_proj(x), up_proj(x)` (`fla/modules/mlp.py:71`) then `swiglu(gate, y)` (:78) = same. Spec's order matches the code ✓. FFN size rule `mlp.py:45-50` → 2816 ✓ (matches tensors).
- Per-tensor transforms: every row carries `direct/rowslice/concat/squeeze1/RENAME/DROP/BRIDGE`; **transposition for nn.Linear is genuinely not needed** (both sides nn.Linear store (out,in); conv (C,1,4)→squeeze→(C,4) matches author (C,W) exactly).
- **Note (non-blocking):** §B3 states bridge L2 uses eps 1e-6 (`model.py:43`), but the bridge code actually calls `F.normalize` with default eps=**1e-12** (`triadic_gdn_decode.py:113,150`). Numerically ≪1e-2 tolerance, but the spec should record this deviation in the diff alongside the NORM_EPS note (§B8).

### 8. Frozen artifacts + CA-review-gating marker — **CONDITION** (non-blocking for content; blocking for implementation start)
- No overwrite: the md is read-only evidence; `git status --porcelain` shows **no** changes under `third_party/`, `checkpoints/`, `src/kernels/`, or golden paths (only unrelated `results/end_to_end/*` entries from parallel work). ✓
- **Gap:** the md's Status line says only "evidence-complete, CPU/read-only" — it does **not** contain an explicit "mapping table is CA-review-gated: no implementation before CA verdict" marker, nor a "do not modify frozen artifacts (E2/E8 golden, third_party, checkpoints)" statement. The gate exists at plan level (`PHASE_G_PLAN.md:21-22` "CA 审 diff / CA 必审") and the invariant boundary at `PHASE_G_PLAN.md:5`, but the spec file itself must add both statements as a header line **before any implementation diff is written**.

### 9. Pre-registered acceptance criteria (a)-(g) mapping — **PASS** (non-blocking)
- (a) rel L2 ≤1e-2, (b) ≥95% greedy, (c) finite+(1,4,256,256): restated verbatim as "Acceptance hooks" (md §D last para) ✓.
- (d) weight-map table required: present, complete, shapes real → criterion (d) **met** (this is the hard FAIL-trigger criterion; not triggered).
- (e) E=1 squeeze/broadcast at bridge only; kernel math untouched: T2/T6 are squeeze/broadcast; T3/T4/T5 are post-kernel/glue; recurrence inputs (q,k,v,k2,q2,log_alpha,beta,scale,L2-eps) algebra re-verified identical (decay `-exp(A_log)·softplus(g+dt_bias)` `fused_recurrent.py:134-137` vs `model.py:169`; beta-sigmoid `chunk.py:289-290`, layer:311 vs `model.py:171`; scale `gated_delta_rule/chunk.py:592` vs triadic `:182`) ✓ — no kernel-math change permitted or claimed.
- (f) CROSS_MODEL_REPLICATED/PARTIAL/NOT_REPLICATED thresholds: not restated in this md — correct scope-wise (they govern OPT-3, pinned at `PHASE_G_PLAN.md:26`); N/A for the weight map. Non-blocking.
- (g) official reference = `fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule`: function exists (`gated_delta_rule/fused_recurrent.py:321`), md sources cite that module and name the function (§D row 3); **no `fla.ops.gdn.*` reference anywhere in the md, and `fla/ops/gdn/` does not exist** (glob confirmed) ✓. Nit: md should spell the full dotted path once — non-blocking.

Minor citation imprecisions (all non-blocking): decay-fusion lines `fused_recurrent.py:134-136` should include :137; `gdn_joint.py:255` is the E-list docstring (code at :262) — both fine as cited.

---

## Summary (≤30 lines)

1. Evidence re-run: `gdn_key_analyze.py` executes clean; 459/459 HF + 315/315 E4 keys inventoried; 16 rows spot-checked against live tensors — all claimed shapes real (Finding 1: PASS).
2. T1: all 5 hard-code citations verified at exact file:line; author CuTe kernel indeed cannot run D=256, but G1 never calls it — FLA `chunk_triadic_gdn` (K≤256, `chunk.py:168-169`) + our Triton fused/two_pass (KD=K dynamic, zero head-dim asserts) both run D=256; T5's 4-literal list is exhaustive in `src/` (Finding 2: PASS).
3. T3: output gate is post-kernel in E4 (`model.py:172`), FLA (`layer:348-350`) and our bridge (state stored at `:119/:170`, gate at `:120/:174`) — no state feedback → legitimate bridge trick (Finding 3: PASS).
4. T2: `k2=q2=ones` branch real at `model.py:167-168`; E=1 first-class in FLA chunk (:118), Triton (E from shape) and CuTe dispatch (:262) (Finding 4: PASS).
5. T4: FLA `gated_deltanet.py` contains no `D` whatsoever — official logits are D-free; DROP matches official (Finding 5: PASS).
6. State: official `(1,4,256,256)` fp32 verified at `fused_recurrent.py:224-225`; ours `[1,4,1,256,256]` → T6 squeeze shape-equals official; 24 MiB math correct (Finding 6: PASS).
7. Completeness: lm_head tying, conv [q,k,v] order (source-identical tap convention), gate-up gate-first (`model.py:183` ↔ `mlp.py:71,78`), per-row transforms all present; no transpose needed (both sides (out,in)) (Finding 7: PASS, 1 non-blocking note: bridge `F.normalize` eps=1e-12 ≠ claimed 1e-6).
8. Frozen artifacts untouched (git status clean on all golden paths); **CONDITION:** md lacks an explicit CA-gated / no-frozen-modification header — must be added before implementation (Finding 8: CONDITION, non-blocking for content).
9. Criteria (a)-(g) all satisfied or correctly scoped out (f→PHASE_G_PLAN:26); no `fla.ops.gdn.*` anywhere (Finding 9: PASS).
10. No blocking defects. Conditions: (i) add CA-review-gated + frozen-artifact header to md pre-implementation; (ii) record the F.normalize eps deviation in the diff; (iii) spell full official reference path once.

CA_VERDICT: PASS
