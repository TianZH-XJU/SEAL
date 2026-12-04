# G1 Weight Map: HF GDN-340M → Author E4 Module Layout + Structural Gap Analysis

**Status:** evidence-complete, CPU/read-only. Every shape below was read from a real tensor via
`safetensors.safe_open` (re-run: `python scripts/gdn_key_analyze.py`) or cited from module source.
Shapes not determinable are marked UNKNOWN with a reason.

**Sources (cited as `file:line`):**
- HF ckpt: `checkpoints/gdn340m/model.safetensors` (459 keys) + `checkpoints/gdn340m/config.json`
- E4 ckpt: `checkpoints/original/model.safetensors` (315 keys) + `checkpoints/original/config.json`
- Author module: `third_party/TriadicLinearAttention/model.py`
- Author decode bridge: `src/models/triadic_gdn_decode.py`
- FLA official layer: `third_party/flash-linear-attention/fla/layers/gated_deltanet.py`
- FLA official model: `third_party/flash-linear-attention/fla/models/gated_deltanet/modeling_gated_deltanet.py`
- FLA kernels: `fla/ops/gated_delta_rule/{chunk.py,fused_recurrent.py}`, `fla/ops/triadic_gdn/chunk.py`
- Our decode kernels: `src/kernels/triadic_decode_{fused,two_pass}.py`
- Author CuTe kernel: `third_party/cute-triadic-gdn/cute_triadic_gdn/ops/gdn_joint.py`
- Acceptance criteria: `../PHASE_G_PLAN.md` §G1 (lines 22–24)

---

## 0. Inventory (actual reads)

**HF GDN-340M: 459 keys = 3 global + 24 layers × 19 keys/layer** (patterns verified by
`gdn_key_analyze.py`: 19 distinct per-layer patterns, layer ids 0..23).

**E4 checkpoint: 315 keys = 3 global + 24 layers × 13 keys/layer** (layer ids 0..23).

Config geometry (read):
- GDN-340M: 24 layers, hidden 1024, **4 heads × head_dim 256**, expand_k=1 expand_v=1, conv_size 4,
  qk_activation silu, qk_norm l2, use_beta/use_gate/use_output_norm/use_short_conv all true,
  hidden_ratio 4 (effective intermediate **2816**, see §B5), vocab 32000, tie_word_embeddings false.
- E4: 24 layers, n_embd 1024, **n_head 8 × HEAD_DIM 128**, **second_key_dim E=4**,
  ffn_intermediate 2816, gate_rank 128, vocab 32000.

### 0.1 What the G1 adapter loads into (target module geometry)

The G1 adapter does **not** load E4-geometry tensors. It reconstructs the author module with the
GDN's geometry (tricks T1/T2 in §C):

```
GPTConfig(n_layer=24, n_embd=1024, vocab_size=32000, mixer='gdn',
          n_head=4, second_key_dim=1, ffn_intermediate_size=2816, gate_rank=128)
+ HEAD_DIM = 256            # model.py:19 must change from 128 (trick T1)
```

Target param shapes derived from `model.py:146–157` with these cfg values (H=4, D=256, E=1):

| param | target shape | derived at |
|---|---|---|
| `qkv_proj.weight` | (3072, 1024)  — `qkv_sizes=[H*D]*3=[1024]*3`, E=1 ⇒ no second-key rows | model.py:148,150 |
| `qkv_conv1d.weight` | (3072, 4) — channels = sum(qkv_sizes), CONV_SIZE=4, no bias | model.py:151,73–76 |
| `gate_proj.weight` | (136, 1024) — `gate_sizes=[H*E, H, gate_rank]=[4,4,128]` | model.py:149,152 |
| `A_log` | (4,) — H*E | model.py:153 |
| `decay_bias` | (4,) — H*E | model.py:154 |
| `gate_out.{weight,bias}` | (1024,128), (1024,) — present but **unused** by G1 bridge (T3) | model.py:155 |
| `o_norm.weight` | (256,) — GatedRMSNorm(HEAD_DIM) | model.py:156,49–51 |
| `o_proj.weight` | (1024, 1024) | model.py:157 |
| `ln_1/ln_2.weight` | (1024,) | model.py:190,192 |
| `mlp.gate_up_proj.weight` | (5632, 1024) = 2×2816 | model.py:179 |
| `mlp.down_proj.weight` | (1024, 2816) | model.py:180 |
| `wte` / `ln_f` / `lm_head` | (32000,1024) / (1024,) / (32000,1024) | model.py:210,212,214 |

For contrast, the **E4 checkpoint as-read** shapes are the H=8/D=128/E=4 instantiations of the same
formulas: `qkv_proj` (3136,1024) = 3×1024 + 2×(8×4), `qkv_conv1d` (3136,4), `gate_proj` (168,1024) =
[32,8,128], `A_log`/`decay_bias` (32,) = H×E, `o_norm` (128,) — **all incompatible with GDN-340M**,
which is why the module must be rebuilt (see §B1/B2).

---

## A. Key-by-key mapping table

Transform legend: `direct` = copy as-is; `rows[a:b]` = slice of dim-0 rows; `concat` = concatenate;
`squeeze1` = reshape (C,1,W)→(C,W); `RENAME` = same tensor, different param name;
`DROP` = intentionally not loaded; `BRIDGE` = consumed outside the module (bridge layer, trick T3).

### A.1 Global (non-layer) keys — 3 HF keys

| HF key | HF shape | → target key | target shape | E4-ckpt shape | transform |
|---|---|---|---|---|---|
| `model.embeddings.weight` | (32000, 1024) | `transformer.wte.weight` | (32000, 1024) | (32000,1024) | direct (model.py:210) |
| `model.norm.weight` | (1024,) | `transformer.ln_f.weight` | (1024,) | (1024,) | direct (model.py:212) |
| `lm_head.weight` | (32000, 1024) | `lm_head.weight` | (32000, 1024) | (32000,1024) | direct (model.py:214) |

lm_head tying: HF `tie_word_embeddings=false` (config.json:30) and an independent `lm_head.weight`
tensor exists; E4 always builds a separate `lm_head` (model.py:214, never tied). **No tying issue.**

### A.2 Per-layer keys — applies identically to layers i = 0..23 (19 HF → target)

| # | HF key (`model.layers.i.…`) | HF shape | → target (`transformer.h.i.…`) | target shape | E4-ckpt shape | transform / note |
|---|---|---|---|---|---|---|
| 1 | `attn_norm.weight` | (1024,) | `ln_1.weight` | (1024,) | (1024,) | direct (model.py:190; FLA modeling:43) |
| 2 | `mlp_norm.weight` | (1024,) | `ln_2.weight` | (1024,) | (1024,) | direct (model.py:192; FLA modeling:61) |
| 3 | `attn.q_proj.weight` | (1024, 1024) | `attn.qkv_proj.weight` **rows[0:1024]** | (3072, 1024) | (3136,1024) | row-slice; q block first (model.py:148 split order q,k,v) |
| 4 | `attn.k_proj.weight` | (1024, 1024) | `attn.qkv_proj.weight` **rows[1024:2048]** | (3072, 1024) | (3136,1024) | row-slice |
| 5 | `attn.v_proj.weight` | (1024, 1024) | `attn.qkv_proj.weight` **rows[2048:3072]** | (3072, 1024) | (3136,1024) | row-slice; q,k,v contiguous ⇒ `reshape(B,T,H,D)` at model.py:164 is valid |
| 6 | `attn.q_conv1d.weight` | (1024, 1, 4) | `attn.qkv_conv1d.weight` **rows[0:1024]** | (3072, 4) | (3136,4) | rowslice + squeeze1; channel order aligned with qkv_proj rows |
| 7 | `attn.k_conv1d.weight` | (1024, 1, 4) | `attn.qkv_conv1d.weight` **rows[1024:2048]** | (3072, 4) | (3136,4) | rowslice + squeeze1 |
| 8 | `attn.v_conv1d.weight` | (1024, 1, 4) | `attn.qkv_conv1d.weight` **rows[2048:3072]** | (3072, 4) | (3136,4) | rowslice + squeeze1; conv has **no bias** on either side (model.py:76; FLA layer:103 conv_bias=False; HF has no `.bias` key) |
| 9 | `attn.a_proj.weight` | (4, 1024) | `attn.gate_proj.weight` **rows[0:4]** (decay block, H*E=4) | (136, 1024) | (168,1024) | rowslice; `gate_sizes[0]=H*E` first (model.py:149); feeds `log_alpha` (model.py:169) ↔ FLA `g=a_proj(x)` (layer:306) |
| 10 | `attn.b_proj.weight` | (4, 1024) | `attn.gate_proj.weight` **rows[4:8]** (beta block, H=4) | (136, 1024) | (168,1024) | rowslice; `gate_sizes[1]=H`; `beta_in.sigmoid()` (model.py:171) ↔ FLA `use_beta_sigmoid_in_kernel=True` (layer:311, chunk.py:290) |
| 11 | — | — | `attn.gate_proj.weight` **rows[8:136]** (gate_rank block) | (136, 1024) | (168,1024) | **no HF counterpart** → zero-init; slice is *not read* by G1 bridge (T3) |
| 12 | `attn.A_log` | (4,) | `attn.A_log` | (4,) | (32,) | direct; H*E = 4×1 (model.py:153); same init formula both sides (model.py:225-226 vs FLA layer:154-155) |
| 13 | `attn.dt_bias` | (4,) | `attn.decay_bias` | (4,) | (32,) | **RENAME**, identical algebra `-exp(A_log)*softplus(g+dt_bias)` (FLA fused_recurrent.py:354-355,134-136 vs model.py:169); identical inverse-softplus init (FLA layer:160-164 vs model.py:227-229) |
| 14 | `attn.D` | (4,) | — | — | — | **DROP** (trick T4). The vendored FLA official layer never defines `self.D` (init:148–198) and passes no `D` to the kernel (call:302–318) → official logits are computed *without* D; dropping matches official behavior |
| 15 | `attn.g_proj.weight` | (1024, 1024) | **bridge tensor** (no in-module slot) | (1024, 1024) | — | **BRIDGE** (T3): full-rank output-gate linear applied post-kernel: `g = silu(g_proj(x_ln1))` per head 256. E4's in-module path (gate slice 128 + `gate_out`) is rank-128 + sigmoid and cannot represent it (§B7) |
| 16 | `attn.o_norm.weight` | (256,) | `attn.o_norm.weight` | (256,) | (128,) | direct, once HEAD_DIM=256 (model.py:156); GatedRMSNorm weight (model.py:51) ↔ FusedRMSNormGated weight (FLA layer:195) |
| 17 | `attn.o_proj.weight` | (1024, 1024) | `attn.o_proj.weight` | (1024, 1024) | (1024,1024) | direct (model.py:157; FLA layer:198) |
| 18 | — | — | `attn.gate_out.weight` / `.bias` | (1024,128) / (1024,) | (1024,128) / (1024,) | **no HF counterpart** → zero-init/unused; G1 bridge bypasses it (T3) |
| 19 | `mlp.gate_proj.weight` | (2816, 1024) | `mlp.gate_up_proj.weight` **rows[0:2816]** | (5632, 1024) | (5632,1024) | concat **gate first**: author `gate, up = chunk(2)` (model.py:183) ↔ FLA `swiglu(gate_proj(x), up_proj(x))` (mlp.py:71,78) |
| — | `mlp.up_proj.weight` | (2816, 1024) | `mlp.gate_up_proj.weight` **rows[2816:5632]** | (5632, 1024) | (5632,1024) | concat **up second** |
| — | `mlp.down_proj.weight` | (1024, 2816) | `mlp.down_proj.weight` | (1024, 2816) | (1024,2816) | direct (model.py:180; FLA mlp.py:62) |

### A.3 Coverage accounting

- HF: 3 global (A.1) + 24 × (rows #1–#10, #12–#17, #19, plus the two unnumbered `mlp.up_proj`/`mlp.down_proj` rows = 19 HF keys/layer) → **459/459 keys accounted** (row #14 `attn.D` is loaded as DROP-by-design with justification; all others are loaded).
- E4 target module: 13/layer keys all addressed: `ln_1, ln_2, qkv_proj, qkv_conv1d, gate_proj (3 blocks), A_log, decay_bias, gate_out.w/b (unused), o_norm, o_proj, gate_up, down` + 3 global.
- HF-only with no E4 slot: `g_proj` (→ bridge, T3), `D` (→ drop, T4). E4-only with no HF source: `gate_out.{weight,bias}`, `gate_proj[gate_rank]` block, and (at E=4 only) the k2/q2 qkv rows — all unused at E=1.

---

## B. Structural gap analysis

### B1. E=4 vs E=1 (second_key_dim) — RESOLVED natively
- Author module documents E=1 *as* Gated DeltaNet: `second_key_dim: int = 1 # E: 1 = Gated DeltaNet` (model.py:33); `qkv_sizes = [H*D]*3 + [H*E]*2*(E > 1)` (model.py:148) ⇒ at E=1 the k2/q2 projection rows **do not exist**, and forward takes the `k2 = q2 = ones(B,T,H,1)` branch (model.py:167–168). So **no zeroing/slicing of a 3136-row layout is needed**: constructing the module with `second_key_dim=1` makes `qkv_proj` exactly 3072 rows = HF q+k+v, and `gate_proj` = [4,4,128].
- `second_key_dim` never enters kernel calls as config: kernels derive `E = k2.shape[-1]` (triadic_decode_fused.py:81, triadic_decode_two_pass.py:94, fla/ops/triadic_gdn/chunk.py:156). E=1 is explicitly supported everywhere: FLA triadic doc "`E = 1` with `k2 = q2 = 1` is Gated DeltaNet" (chunk.py:118); author CuTe kernel `use_cute = ... k2.shape[-1] in (1,2,4,8,12,16)` (gdn_joint.py:255,262).
- This is exactly the pre-authorized "E=1 squeeze/broadcast at decode bridge" of PHASE_G_PLAN.md:23.

### B2. n_head 8×128 vs 4×256 — the hardest gap; kernel-dependent
- Author module **hard-codes** `HEAD_DIM = 128` (model.py:19) and `assert n_head * HEAD_DIM == n_embd` (model.py:205) ⇒ with n_embd=1024 it can only build H=8. GDN's H=4 × 256 **cannot be constructed without changing that constant** (T1).
- Author CuTe kernel hard-codes head dim 128: `assert D == 128 and v.shape[-1] == 128` (gdn_joint.py:239); `assert KD == 128 and DV == 128` (sm90_joint_fwd.py:431, sm90_joint_fwd_split.py:440). **The author training kernel cannot run GDN-340M.**
- But the G1 bridge never calls it: prefill uses FLA `chunk_triadic_gdn`, which supports head dims **up to 256** (`if K > 256 or v.shape[-1] > 256: raise` — triadic chunk.py:168–169) and defaults `scale = K**-0.5` (chunk.py:181–182, matching FLA GDN's `k.shape[-1]**-0.5`, gated_delta_rule/chunk.py:591–592). Decode uses our Triton kernels, fully dynamic in K/E/V (`KD=K`, `BLOCK_K=next_power_of_2(K)` — triadic_decode_fused.py:79–91; two_pass.py:92–111). The decode bridge itself hard-codes `D = 128` in 4 places (triadic_gdn_decode.py:85, 94, 109, 131) — bridge-glue fix (T5).
- **Splitting 4×256 into 8×128 heads is NOT an option**: each head's state S (256×256) couples all 256 channels; two 128-blocks would drop cross-block terms — that would change state math (forbidden). We must run H=4, K=256.

### B3. qk_activation silu + qk_norm l2 — MATCHES, no change
- GDN: short conv applies `activation='silu'` to **q, k and v** (FLA layer:170–187), then `use_qk_l2norm_in_kernel=True` (layer:310) with eps 1e-6 (fused_recurrent.py:119–120). `qk_activation`/`qk_norm` config fields are realized by exactly these two mechanisms.
- Author: `CausalConv(act_channels=3*H*D)` applies SiLU to the first `3*H*D` channels = all of q,k,v at E=1 (model.py:151, 69–79; kernel conv_split_act.py:51–52), then `l2norm(q), l2norm(k)` before the kernel (model.py:170) with eps 1e-6 (model.py:43). No extra activation anywhere.
- ⇒ identical operator sequence: `silu(conv(·))` on q,k,v, L2 on q,k. At E=1, act_channels = 3·4·256 = 3072 = whole qkv vector (matches FLA applying silu to all three convs).

### B4. Fused qkv vs separate q/k/v — order verified
- Author split order is `[q, k, v, (k2, q2)]` from `qkv_sizes` (model.py:148, split at 162). So fused row order = **q-block, k-block, v-block**, each 1024 (H·D) contiguous.
- FLA's *own* fused path concatenates in the same order: `torch.cat([q_proj, k_proj, v_proj], -1)` (FLA layer:248) and `torch.cat([q_conv, k_conv, v_conv].weights, 0)` (layer:249–256), split `[key_dim, key_dim, value_dim]` (layer:268). Convention confirmed identical.

### B5. FFN: fused gate_up vs separate gate/up — verified, 5632 = 2×2816
- HF real shapes: `mlp.gate_proj (2816,1024)`, `mlp.up_proj (2816,1024)`, `mlp.down_proj (1024,2816)` (safe_open read). hidden_ratio 4 → FLA rule `int(h*4*2/3)` rounded up to ×256 = **2816** (mlp.py:45–50), consistent with the tensors (config `intermediate_size: null`).
- E4 `mlp.gate_up_proj (5632,1024)` = **exactly 2×2816** ✓ (safe_open read; `ffn_intermediate_size: 2816`).
- Concat order: author `gate, up = self.gate_up_proj(x).chunk(2, dim=-1)` then `down(silu(gate)*up)` (model.py:183–184) ⇒ **gate first, up second**; FLA `swiglu(gate=gate_proj(x), y=up_proj(x))` (mlp.py:71,78) ⇒ same. Pure concatenation, no math change. `down_proj` direct.

### B6. conv1d: fused vs separate — verified
- Shapes: HF 3× `(1024, 1, 4)` (out=channels, in=1, kernel=4; depthwise) → target `qkv_conv1d (3072, 4)` (author stores `(channels, CONV_SIZE)`, model.py:76). Mapping: `squeeze(1)` then row-concat **[q, k, v]** in the same row order as `qkv_proj` (channel i of conv ↔ row i of the GEMM — CausalConv is applied to `qkv_proj(x)` output, model.py:162).
- Bias: none on either side (no HF `.bias` keys; FLA `conv_bias` default False, layer:103; author CausalConv has only `weight`, model.py:76).
- Time-order of taps is identical by construction: the author conv kernel is copied from FLA — "Kernels adapted from flash-linear-attention's causal_conv1d … per channel the arithmetic is theirs" (conv_split_act.py:7–8), and the tap-index expression `o_w == (i_w + W - 1)` appears verbatim in both (conv_split_act.py:49 vs causal_conv1d/ops.py:108): `y[t] = Σ_j w[j]·x[t-(W-1-j)]…`, weight[0] multiplies the oldest tap in both.
- Original E4 conv (3136,4) additionally carries 64 k2/q2 channels (silu-excluded via act_channels=3072); those do not exist at E=1 (§B1).

### B7. Params with no counterpart (decides "bridge doesn't change kernel math")
| param | side | disposition |
|---|---|---|
| `gate_out.weight` (1024,128), `gate_out.bias` (1024,) | E4-only | unused/zero-init: G1 bridge computes the output gate from `g_proj` directly (T3). Not read ⇒ no effect on math. |
| `gate_proj` gate_rank block (rows 8:136 of 136) | E4-only (structure) | unused/zero-init (same reason). |
| `gate_rank=128` bottleneck itself | E4-only | GDN has no counterpart (its gate is full-rank): structurally **cannot** be fed by `g_proj (1024,1024)` through a rank-128 map — hence T3. |
| Output-gate **activation**: sigmoid (model.py:55) vs swish/silu (FLA config `output_gate_activation="swish"`, configuration:54; fused_norm_gate.py:101–102 `y*g*sigmoid(g)`) | mismatch | not a weight issue; resolved by T3 (bridge implements the FLA gate math inline). `logit(silu(g))` has no exact inverse (silu(g) exceeds 1), so it cannot be absorbed into weights. |
| `g_proj.weight` (1024,1024) | HF-only | loaded as a bridge tensor and applied post-kernel (T3). |
| `D` (4,) | HF-only | dropped (T4): official FLA never uses it (layer init:148–198 defines no `self.D`; kernel call:302–318 passes none). |
| `dt_bias` ↔ `decay_bias` | rename | identical role (see A.2 #13). |
| `a_proj`/`b_proj` ↔ `gate_proj[decay,beta]` | layout | gate_sizes order `[H*E, H, gate_rank]` (model.py:149) puts decay first, beta second — matches FLA `g=a_proj`, `beta=b_proj` semantics. |
Why T3 is a bridge-layer trick and not a kernel change: in **both** codebases the output gate lives *after* the recurrent kernel — FLA: kernel call (layer:302–318) then `o = self.o_norm(o, g_proj(...))` (layer:348–354); author: `gdn_joint_call` (model.py:170) then `o_norm(o, gate_out(gate_in))` (model.py:172), and the bridge owns those exact lines (triadic_gdn_decode.py:120, 174). Rewiring the gate there touches no recurrence/state update. The recurrence inputs (q,k,v,k2,q2,log_alpha,beta,scale) keep identical algebra: decay `-exp(A_log)·softplus(g+decay_bias)` (model.py:169 vs fused_recurrent.py:354–355), `beta=sigmoid(b_proj·x)` (model.py:171 vs layer:311 + chunk.py:290), `scale=head_dim^-0.5` (triadic chunk.py:181–182 vs gated_delta_rule chunk.py:591–592), L2 eps 1e-6 both.

### B8. Norms / other caveats
- `attn_norm`↔`ln_1`, `mlp_norm`↔`ln_2`, `model.norm`↔`ln_f`: all RMSNorm(1024), direct (§A).
- eps differs as a *code constant*: FLA `norm_eps=1e-6` (config.json) vs author `NORM_EPS=1e-5` (model.py:21, used at 190/192; GatedRMSNorm at 21/55). Recommend bridge sets 1e-6 to match official; either is ≪ the 1e-2 acceptance tolerance, but it must be recorded in the diff.
- Mode selection (for the record): decode mode `fused`/`two_pass`/`reference` is the module-level `_MODE` defaulting to `"fused"` (triadic_gdn_decode.py:32), set via `set_mode()`/read via `get_mode()` (60–67), and dispatched per decode step at triadic_gdn_decode.py:157–163; prefill always uses FLA `chunk_triadic_gdn` (112).

---

## C. Mapping verdict

### **FEASIBLE_WITH_BRIDGE_LAYER_TRICKS**

No blocking gap: every HF tensor reaches the model with exact GDN semantics, and every algebraic
operator (conv+silu, L2, decay, beta-sigmoid, scale, delta recurrence, swiglu MLP, RMSNorms) is
already identical between the two codebases. Tricks (each is bridge/module glue — **no kernel math
change**, all to be listed separately in the diff per PHASE_G_PLAN.md:23):

- **T1 — HEAD_DIM 128→256 (+n_head 4):** author module constant/assert change (model.py:19,205).
  Not a kernel change: the CuTe kernel was never G1-eligible anyway (D==128 assert, gdn_joint.py:239)
  and the G1 path is FLA chunk (K≤256 allowed, triadic chunk.py:168–169) + our Triton decode kernels
  (fully dynamic K). Splitting into 8×128 heads is explicitly ruled out (state math change).
- **T2 — `second_key_dim=1`:** selects the author's own existing E=1 branch (`k2=q2=ones`,
  model.py:167–168); qkv/gate shapes then line up 1:1 with HF (3072, [4,4,128]). This is the
  pre-authorized squeeze/broadcast (PHASE_G_PLAN.md:23).
- **T3 — output-gate substitution:** bridge computes `o = RMSNormGated_w(silu(g_proj(x_ln1)))` inline
  (FLA math, fused_norm_gate.py:101–102) instead of `sigmoid(gate_out(gate_proj(x)))`; applies
  post-kernel at the exact call sites the bridge already owns (triadic_gdn_decode.py:120,174).
  `gate_out`/`gate_proj`-gate-block zero-init and unread.
- **T4 — drop `D`:** matches official behavior (FLA layer never reads it).
- **T5 — bridge constant fixes:** `D=128` literals → module HEAD_DIM (triadic_gdn_decode.py:85,94,109,131);
  optionally align RMSNorm eps 1e-5→1e-6 (model.py:21) for exactness vs official.
- **T6 — state packing for acceptance (c):** squeeze E from `[B,H,E,K,V]` → `[B,H,K,V]`, and map fused
  `conv_hist (B,4,3072)` ↔ official 3× `(N,1024,4)` conv caches (layout only; see §D).

Residual risks (non-blocking, must be watched in G1 runs): (i) any path that ends up calling the
author CuTe `gdn_joint_call` at D=256 will assert — keep prefill on FLA chunk, decode on the Triton
kernels; (ii) BF16 kernel cast of q/k/v (model.py:170) vs official fp32 accumulation — tolerance
1e-2 absorbs this, but it must be the *same* dtype discipline as the E4 golden path; (iii) conv
time-order convention is verified at source-identical code level (B6) but should get a one-token
numerical spot-check in the adapter test.

---

## D. State shape expectation (acceptance criterion (c))

| party | recurrent state per layer | dtype | evidence |
|---|---|---|---|
| E4 today (H=8,E=4,D=128) | **[B, 8, 4, 128, 128]** (=2 MiB/layer, 48 MiB/24) | fp32 | bridge docstring:5; `get_state_snapshot` (triadic_gdn_decode.py:79–81); kernel contract `state == (B,H,E,K,V)` (triadic_decode_fused.py:82) |
| **GDN-340M via G1 bridge (H=4,E=1,D=256)** | **[N, 4, 1, 256, 256]** (=1 MiB/layer, **24 MiB/24**) | fp32 | `chunk_triadic_gdn` final state `[N,H,E,K,V]` (fla/ops/triadic_gdn/chunk.py:138,154); bridge persists fp32 (triadic_gdn_decode.py:117–119); decode kernels accept any K/E (fused.py:79–91) |
| **FLA official reference** (`fused_recurrent_gated_delta_rule`, state_v_first=True) | **[N, HV, V, K] = [1, 4, 256, 256]** | fp32 | fused_recurrent.py:224–225 with `state_v_first=True` (FLA layer:313) |

⇒ After the T6 E-squeeze, our state **shape equals official** `(1,4,256,256)` (K=V=256, so the
`[K,V]` vs `[V,K]` axis-order difference is shape-invisible; if value-level comparison is added,
transpose axes (2,3) first). The 24 MiB total independently corroborates PHASE_G_PLAN.md:32
("FP32 state ≈25MB"). Conv-side state: official keeps **3 caches of (N, 1024, 4)** (ShortConvolution
zero-cache `x.new_zeros(N, D, W)`, causal_conv1d/ops.py:1296; tuple at FLA layer:246,344) vs our
fused `conv_hist (B, 4, 3072)` (triadic_gdn_decode.py:119,135) — same values, different packing
(`ours[:, :, 1024c : 1024(c+1)]` ↔ `official[c]` for c = q,k,v); definable as a bridge-level reshape.
If acceptance (c) counts conv caches, apply this mapping before shape comparison.

**Acceptance hooks (PHASE_G_PLAN.md:24):** (a) 512-token logits rel-L2 ≤ 1e-2 vs official
fused_recurrent — all operator algebra verified identical in §B; (b) 200-token greedy ≥95%;
(c) finite + state shape `(1,4,256,256)` fp32 per layer after E-squeeze.
