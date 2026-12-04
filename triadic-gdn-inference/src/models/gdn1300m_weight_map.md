# G1B Weight Map: HF GDN-1.3B (linear-moe-hub) → Author E4 Module Layout + Structural Gap Analysis
> **CA 审状态（条件 #1–#4 已修）**：`audit/CA_gdn1300m_weight_map_review.md` PASS with conditions；本表 CA 门控，**冻结件（third_party/checkpoints）只读**，实现仅限适配器侧；gate_out 形状已按 CA 实测更正为 (1024,128)/(1024,)。


**Status:** evidence-complete, CPU/read-only, CA-gate pending (pre-implementation; plan §2.4 of
`D:\experiment-tzh\G1B_COMMUNITY_PLAN.md`: this table must pass CA review before any implementation).
Every shape below was read from a real tensor via `safetensors.safe_open` (re-run:
`python scripts/gdn1300m_key_analyze.py`) or cited from source `file:line`. Shapes not
determinable are marked UNKNOWN with reason + mitigation.

**Sources (cited as `file:line`):**
- HF ckpt: `checkpoints/gdn1300m/model.safetensors` (363 keys, 1,213,702,432 params bf16 — both read)
  + `checkpoints/gdn1300m/config.json` + `README.md` (MoM paper lineage, SlimPajama-627B sample,
  100B tokens trained) + HF API tree (repo contains **no modeling code**, only safetensors/config/tokenizer — fetched 2026-12-01)
- Author module: `third_party/TriadicLinearAttention/model.py`
- FLA official layer: `third_party/flash-linear-attention/fla/layers/gated_deltanet.py`
- FLA config/model/MLP: `fla/models/gated_deltanet/configuration_gated_deltanet.py`,
  `modeling_gated_deltanet.py`, `fla/modules/mlp.py`
- Prior CA-passed mapping (structure + tricks T1–T6): `src/models/gdn340m_weight_map.md`; CA review
  `../audit/CA_gdn340m_weight_map_review.md` (CA_VERDICT: PASS)
- G1B plan amendments: `../G1B_COMMUNITY_PLAN.md` §2.2 (A1 identity-conv), §2.4 (A4 in-layer flags)
- G1 adapter (guards to be relaxed under T7): `src/models/gdn340m_adapter.py`

---

## 0. Inventory (actual reads; `scripts/gdn1300m_key_analyze.py` output)

**HF GDN-1.3B: 363 keys = 3 global + 24 layers × 15 keys/layer** (layer ids 0..23, all exactly 15,
no orphans). Compare m-a-p 340M: 459 keys = 3 + 24×19.

Config geometry (read `config.json`): 24 layers (l.24), hidden 2048 (l.16), **4 heads (l.23) ×
head_dim 256 (l.13)**, expand_v **1** (l.11; FLA default is 2.0 — configuration:26), conv_size 4
(l.9), **`use_short_conv: false` (l.30)**, `use_gate: true` (l.29), hidden_ratio 4 (l.15),
`intermediate_size: null` (l.18), norm_eps 1e-6 (l.21), attn_mode chunk (l.7),
**`tie_word_embeddings: true` (l.25)**, vocab 32000 (l.31), bf16.

### 0.1 Key inventory — what is actually in the safetensors (all 363)

**Global (3):**

| key | shape | dtype |
|---|---|---|
| `model.embeddings.weight` | (32000, 2048) | BF16 |
| `model.norm.weight` | (2048,) | BF16 |
| `lm_head.weight` | (32000, 2048) | BF16 |

**Tie verification:** `lm_head.weight` **byte-equal** to `model.embeddings.weight` (`torch.equal`
→ True; script output) — both keys are stored (safetensors does not dedup), confirming
`tie_word_embeddings=true` semantics. FLA official supports this: `_tied_weights_keys =
{"lm_head.weight": "model.embeddings.weight"}` (modeling_gated_deltanet.py:246; `lm_head` built at
:252 regardless).

**Per-layer (15 patterns × 24 layers = 360), all real shapes:**

| HF key (`model.layers.i.…`) | count | shape |
|---|---|---|
| `attn_norm.weight` | 24 | (2048,) |
| `mlp_norm.weight` | 24 | (2048,) |
| `attn.q_proj.weight` | 24 | **(1024, 2048)** |
| `attn.k_proj.weight` | 24 | (1024, 2048) |
| `attn.v_proj.weight` | 24 | (1024, 2048) |
| `attn.a_proj.weight` | 24 | (4, 2048) |
| `attn.b_proj.weight` | 24 | (4, 2048) |
| `attn.g_proj.weight` | 24 | (1024, 2048) |
| `attn.A_log` | 24 | (4,) |
| `attn.dt_bias` | 24 | (4,) |
| `attn.D` | 24 | (4,) |
| `attn.o_norm.weight` | 24 | (256,) |
| `attn.o_proj.weight` | 24 | (2048, 1024) |
| `mlp.gate_proj.weight` | 24 | **(11264, 2048)** ← fused, see §B4 |
| `mlp.down_proj.weight` | 24 | (2048, 5632) |

**Negative checks (script probes):** `conv` → 0 keys (**use_short_conv=false: no q/k/v_conv1d
weights — confirmed absent, not just unused**); `up_proj` → 0 (MLP gate/up fused into the single
11264-row `mlp.gate_proj`); `k2_proj`/`q2_proj` → 0 (E=1); no `.bias` keys anywhere (all projections
bias-free, matches FLA layer:148–152,194,198 bias=False).

**Answer to the count question:** 363 keys, **not** "459-minus-conv": 459 − 24×3 (conv) − 24 (up_proj
fused) = 363 — the deltas vs m-a-p are exactly (a) 3 conv keys/layer gone, (b) `mlp.up_proj`
fused into `gate_proj`, everything else structurally parallel (19 → 15 per layer).

### 0.2 Target module geometry (author `model.py` rebuilt with G1B cfg)

```
GPTConfig(n_layer=24, n_embd=2048, vocab_size=32000, mixer='gdn',
          n_head=4, second_key_dim=1, ffn_intermediate_size=5632, gate_rank=128)
+ HEAD_DIM = 256   # model.py:19 runtime patch (trick T1, unchanged from m-a-p)
```

Target shapes derived at `model.py:146–157,179–180,190–192,210–214` with H=4, D=256, E=1,
n_embd=2048, ffn=5632:

| target param | shape | derived at |
|---|---|---|
| `qkv_proj.weight` | (3072, 2048) = [1024]*3, E=1 ⇒ no k2/q2 rows | model.py:148,150 |
| `qkv_conv1d.weight` | (3072, 4) — **synthetic identity**, channels=sum(qkv_sizes), act_channels=3·H·D=3072 (full) | model.py:151,73–76 (§B1) |
| `gate_proj.weight` | (136, 2048) = [H·E, H, gate_rank]=[4,4,128] | model.py:149,152 |
| `A_log` / `decay_bias` | (4,) each = H·E | model.py:153,154 |
| `gate_out.{weight,bias}` | (1024,128), (1024,) — present, **unread by G1 bridge** (T3); shape = H·D=1024 not n_embd (CA spot-check corrected) | model.py:155 |
| `o_norm.weight` | (256,) = head_v_dim (expand_v=1) | model.py:156 |
| `o_proj.weight` | (2048, 1024) = (n_embd, H·D) | model.py:157 |
| `ln_1/ln_2.weight` | (2048,) | model.py:190,192 |
| `mlp.gate_up_proj.weight` | (11264, 2048) = 2×5632 | model.py:179 |
| `mlp.down_proj.weight` | (2048, 5632) | model.py:180 |
| `wte` / `ln_f` / `lm_head` | (32000,2048) / (2048,) / (32000,2048) | model.py:210,212,214 |

`ffn_intermediate_size=5632` must be **explicit**: FLA GatedMLP rule gives 5632
(mlp.py:49–50: `int(2048*4*2/3)=5461 → ceil to 256 → 5632`, matches tensors), while the author's
own default `ceil(8*n_embd/3/128)*128` would give **5504** (model.py:203–204) ⇒ mismatch. The G1
adapter already computes the FLA rule and passes `ffn_intermediate_size` explicitly
(gdn340m_adapter.py:165–176), so this trap is avoided by construction — recorded here as a
verified divergence between the two codebases' default formulas (m-a-p at hidden 1024: both = 2816,
so this never bit before).

---


**T7 BYPASS 机制（CA 条件 #2，冻结件零编辑）**：`model.py:205` 的 `assert n_head*HEAD_DIM==n_embd` 位于 `GPT.__init__` 构造期。绕行 = **先以 n_head=8 构造 GPT（满足断言 8×256=2048），构造后逐层把 `attn.n_head` 与 `qkv_sizes` 重写为非方几何（4 头、q/k/v 1024、o_proj 1024→2048）**——断言只在构造期运行一次，运行期 forward 不再校验（三条执行路径残差加法已由 CA 逐行核过：`o_proj` 输出 H·D=1024→n_embd 与残差同维）。该胶水全部位于适配器侧（桥接层），third_party 零字节改动；实现时须以测试锁定（构造后 n_head/qkv_sizes 断言值 + 一次 forward 冒烟）。


**T7 BYPASS 机制（CA 条件 #2，冻结件零编辑）**：`model.py:205` 的 `assert n_head*HEAD_DIM==n_embd` 位于 `GPT.__init__` 构造期。绕行 = **先以 n_head=8 构造 GPT（满足断言 8×256=2048），构造后逐层把 `attn.n_head` 与 `qkv_sizes` 重写为非方几何（4 头、q/k/v 1024、o_proj 1024→2048）**——断言只在构造期运行一次，运行期 forward 不再校验（三条执行路径残差加法已由 CA 逐行核过：`o_proj` 输出 H·D=1024→n_embd 与残差同维）。该胶水全部位于适配器侧（桥接层），third_party 零字节改动；实现时须以测试锁定（构造后 n_head/qkv_sizes 断言值 + 一次 forward 冒烟）。

## A. Key-by-key mapping table (HF → author module)

Transform legend: `direct` = copy as-is; `rows[a:b]` = slice dim-0 rows; `RENAME` = same tensor,
different param name; `DROP` = intentionally not loaded; `BRIDGE` = consumed outside the module;
`SYNTH` = no HF source, synthetic target value.

### A.1 Global keys — 3 HF keys

| HF key | HF shape | → target | target shape | transform |
|---|---|---|---|---|
| `model.embeddings.weight` | (32000,2048) | `transformer.wte.weight` | (32000,2048) | direct (model.py:210) |
| `model.norm.weight` | (2048,) | `transformer.ln_f.weight` | (2048,) | direct (model.py:212) |
| `lm_head.weight` | (32000,2048) | `lm_head.weight` | (32000,2048) | direct (model.py:214); byte-equal to embeddings (§0.1) ⇒ **load both slots from the same tensor to preserve the tie** (author never ties natively; FLA official ties via modeling:246). No math difference — pure storage/param-count bookkeeping. |

### A.2 Per-layer keys — identical for i = 0..23 (15 HF keys → target; + 1 synthetic + author-only)

| # | HF key (`model.layers.i.…`) | HF shape | → target (`transformer.h.i.…`) | target shape | transform / note |
|---|---|---|---|---|---|
| 1 | `attn_norm.weight` | (2048,) | `ln_1.weight` | (2048,) | direct (model.py:190; FLA modeling:114) |
| 2 | `mlp_norm.weight` | (2048,) | `ln_2.weight` | (2048,) | direct (model.py:192; FLA modeling:142) |
| 3 | `attn.q_proj.weight` | (1024,2048) | `attn.qkv_proj.weight` **rows[0:1024]** | (3072,2048) | row-slice; q block first (model.py:148 split order q,k,v) |
| 4 | `attn.k_proj.weight` | (1024,2048) | `attn.qkv_proj.weight` **rows[1024:2048]** | (3072,2048) | row-slice |
| 5 | `attn.v_proj.weight` | (1024,2048) | `attn.qkv_proj.weight` **rows[2048:3072]** | (3072,2048) | row-slice; q,k,v contiguous ⇒ `reshape(B,T,H,D)` at model.py:164 valid; FLA cat order `[q,k,v]` layer:248 identical |
| 6 | `attn.a_proj.weight` | (4,2048) | `attn.gate_proj.weight` **rows[0:4]** (decay, H·E) | (136,2048) | rowslice; feeds `log_alpha` (model.py:169) ↔ FLA `g=a_proj(x)` (layer:306) |
| 7 | `attn.b_proj.weight` | (4,2048) | `attn.gate_proj.weight` **rows[4:8]** (beta, H) | (136,2048) | rowslice; `beta_in.sigmoid()` (model.py:171) ↔ `use_beta_sigmoid_in_kernel=True` (layer:311,332) |
| 8 | — | — | `attn.gate_proj.weight` **rows[8:136]** (gate_rank block) | (136,2048) | **no HF counterpart → zero-init**; slice not read by G1 bridge (T3) |
| 9 | `attn.A_log` | (4,) | `attn.A_log` | (4,) | direct; H·E=4×1 (model.py:153); init formula identical (model.py:225–226 vs FLA layer:154–155) |
| 10 | `attn.dt_bias` | (4,) | `attn.decay_bias` | (4,) | **RENAME**; identical algebra `-exp(A_log)·softplus(g+dt_bias)` (model.py:169 vs FLA `fused_recurrent` decay) and identical inverse-softplus init (model.py:227–229 vs layer:157–164) |
| 11 | `attn.D` | (4,) | — | — | **DROP (T4)**: the vendored FLA layer never defines `self.D` (grep over `gated_deltanet.py`: zero matches; init 148–198 builds no such param) and both kernel calls pass no D (layer:302–318, 320–336) ⇒ official logits are computed without D; dropping matches official behavior |
| 12 | `attn.g_proj.weight` | (1024,2048) | **bridge tensor** (no in-module slot) | (1024,2048) | **BRIDGE (T3)**: full-rank output gate applied post-kernel: official `g=rearrange(g_proj(x))` → `o_norm(o, g)` (layer:348–350). E4's in-module path (rank-128 `gate_proj` tail + `gate_out`, sigmoid at model.py:55) cannot represent it ⇒ bridge computes the FLA gate math inline (same disposition as m-a-p B7, CA PASS finding 3) |
| 13 | `attn.o_norm.weight` | (256,) | `attn.o_norm.weight` | (256,) | direct (model.py:156 GatedRMSNorm(256)) ↔ `FusedRMSNormGated(head_v_dim=256)` (layer:195); **gate value/activation handled by T3 bridge**, weight is pure scale |
| 14 | `attn.o_proj.weight` | (2048,1024) | `attn.o_proj.weight` | (2048,1024) | direct (model.py:157; layer:198) |
| 15 | `mlp.gate_proj.weight` | **(11264,2048)** | `mlp.gate_up_proj.weight` | (11264,2048) | **direct copy (fused→fused, shape identical) — split order gate-first PROVISIONAL, see §B4/T9** |
| 16 | `mlp.down_proj.weight` | (2048,5632) | `mlp.down_proj.weight` | (2048,5632) | direct (model.py:180; FLA mlp.py:62) |
| — | *(none)* | — | `attn.qkv_conv1d.weight` | (3072,4) | **SYNTH identity `w=[0,0,0,1]` per channel, act_channels=3072 full width (A1 → T8)**, §B1 |
| — | *(none)* | — | `attn.gate_out.weight` / `.bias` | (1024,128) / (1024,) | **author-only (E4 path) → zero-init / unread** (T3) |

### A.3 Coverage accounting (100%)

- HF: 3 global (A.1) + 24 × 15 per-layer rows (#1–#7, #9–#16) = 3 + 360 = **363/363 keys accounted**
  (row #11 `attn.D` = loaded-as-DROP-by-design with official-source justification; all other 362 loaded).
- Author target module: 13 keys/layer + 3 global = 315 slots, all addressed: 15 HF rows map into 12
  of them (`ln_1, ln_2, qkv_proj, gate_proj(3 blocks), A_log, decay_bias, o_norm, o_proj,
  gate_up, down` — #8 covers gate_proj's third block), plus 2 synthetic/author-only slots
  (`qkv_conv1d` SYNTH, `gate_out.w/b` zero-init) + 3 global.
- Loaded-tensor count: 362 HF tensors + 24 synthetic conv weights = 386; never-read author slots:
  `gate_out.{w,b}` ×24 and `gate_proj` rows[8:136] ×24 (both T3 dead weight, zero-init, documented).
- HF-only → no author slot: `g_proj` (→bridge T3), `D` (→DROP T4).
- Author-only → no HF source: `qkv_conv1d` (→SYNTH T8), `gate_out.*` + gate_rank block (→zero, T3),
  and (E=1 only, absent by construction) the k2/q2 qkv rows that exist at E>1.

---

## B. Structural gap analysis (G1B deltas vs the CA-passed m-a-p map)

### B1. `use_short_conv=false` ⇒ no conv weights; synthetic identity conv (A1)
- Official behavior with `use_short_conv=false`: **the conv modules are never created**
  (`if use_short_conv:` layer:168, `else: warnings.warn(...)` 188–192 — no params), and forward goes
  straight to `q = F.silu(self.q_proj(hidden_states))` / same for k, v (layer:290–293), plus
  `conv_state=(...) if self.use_short_conv else None` ⇒ official conv cache is **None** (layer:344).
- A1 bridge-equivalent (plan §2.2, CA-verified against those exact lines): keep the author
  `CausalConv` **present but synthetic**: weight shape unchanged `(channels=3072, CONV_SIZE=4)`
  (model.py:76), `act_channels = 3·H·D = 3072` = full width (model.py:151) so SiLU covers all of
  q,k,v (author splits after conv, model.py:162, and act covers the first 3072 channels = everything
  at E=1), and every channel's 4 taps = **`[0,0,0,1]`** (latest tap). Then
  `silu(conv_identity(x)) = silu(x)` ≡ official layer:291–293 **pointwise, including t=0** (causal
  left-padding multiplies weights [0,0,0], irrelevant). **Bare pass-through without silu would be
  wrong** (plan §2.2) — the synthetic conv must carry the activation.
- Tap-order convention: author `weight[0]` = oldest tap, `weight[3]` = current tap — source-identical
  arithmetic between author `conv_split_act.py:49` and FLA `causal_conv1d/ops.py:108` (CA-passed B6
  of the m-a-p map, carried: same kernel ancestry; with identity weights only tap-3 is used).
- **Bookkeeping unchanged (A1 intent):** hist tensor shape stays `(B,4,3072)` (bridge
  `triadic_gdn_decode.py:119,135`, carried from CA-passed map — same bridge code), the 4
  `D=128`-literal references (T5) and the conv-OFF code path are untouched. Official side has
  `conv_state=None` ⇒ acceptance (c) compares **recurrent state only** on the conv axis (disclosed
  diff: ours keeps a synthetic identity history, values equivalent, shape-vs-None not comparable).

### B2. Non-square projections: n_embd 2048 ≠ n_head×HEAD_DIM = 1024 — **new vs m-a-p** (→ T7)
- Checkpoint geometry: key_dim = 4×256 = **1024 = 0.75×hidden** — explicitly normal for this
  architecture: FLA layer:43 `NOTE: num_heads * head_dim = 0.75 * hidden_size, please make sure to
  set the correct num_heads and head_dim.` Value side: expand_v=1 (config:11) ⇒ value_dim =
  num_v_heads(default→num_heads, layer:123) × head_v_dim(256, layer:126) = 1024 = g/o/v widths ✓.
- The **author module assumes square projections**: `assert cfg.n_head * HEAD_DIM == cfg.n_embd`
  (model.py:205) ⇒ with n_embd=2048, HEAD_DIM=256 it demands n_head=**8**, but the tensors demand
  n_head=**4** (q/k/v = 1024 rows). 4×256=1024≠2048 ⇒ **the assert fails as written**; likewise the
  G1 adapter hard-guards it (gdn340m_adapter.py:153–155 `hidden != n_head*head_dim` and :492–493).
- All other squareness assumptions were audited line-by-line: `qkv_proj Linear(n_embd → 3072)`
  (model.py:150), `gate_proj Linear(n_embd → 136)` (:152), `o_proj Linear(H·D=1024 → n_embd=2048)`
  (:157), residual `x + attn(...)` both (B,T,2048) (model.py:196), reshape `→(B,T,H,D)` uses H·D
  only (:164,:173), MLP in/out n_embd (:179–180), ln/wte/lm_head n_embd (:190,192,210,212,214).
  ⇒ **model.py:205 (and the adapter's two guards) are the only blockers**; relaxing them is pure
  construction-glue, no tensor math touched.
- `n_head=4` is not negotiable (split order/scale/head math all keyed to H·D=1024 and head_dim 256;
  splitting 1024 into 8×128 would change state math — CA finding 2 forbids head re-slicing).

### B3. qk activation / norm / decay / beta / scale — all match (no gap)
- Official (our case, conv-off): `silu` on q,k,v (layer:291–293) then in-kernel L2 on q,k
  (`use_qk_l2norm_in_kernel=True`, layer:310/328). Author: identity-conv + full-width SiLU
  (§B1) then `l2norm(q), l2norm(k)` pre-kernel with eps **1e-6 hardcoded** (model.py:41–43) —
  identical eps to FLA's l2 (carried: CA-passed m-a-p map §B3, FLA l2 eps 1e-6).
- Decay: `-exp(A_log)·softplus(g+dt_bias)` (model.py:169) ≡ official (layer:316–317 pass A_log/dt_bias
  into kernel); beta sigmoid-in-kernel (layer:311,332) ≡ `beta_in.sigmoid()` (model.py:171);
  `scale = D**-0.5` (model.py:171) ≡ official default `k.shape[-1] ** -0.5`
  (gated_delta_rule/chunk.py:592, fused_recurrent.py:454) at K=256.
- Norms: `attn_norm/mlp_norm/model.norm` ↔ `ln_1/ln_2/ln_f`, RMSNorm(2048) both sides; eps: config
  1e-6 vs author `NORM_EPS=1e-5` (model.py:21) — patched at load via module-global override, already
  implemented as T5-optional in gdn340m_adapter.py:126–136 (`mod.NORM_EPS = norm_eps`). Note
  `GatedRMSNorm` (model.py:55) multiplies by `sigmoid(g)` — the official `swish`-gated form differs;
  that is exactly T3 (bridge owns those post-kernel lines), unchanged from m-a-p CA finding 3.

### B4. Fused MLP `mlp.gate_proj` (11264, 2048) — **UNKNOWN order** (→ T9, NLL-gated)
- The HF checkpoint stores **one** (2·ffn, hidden) tensor named `gate_proj`; no `up_proj` key exists
  (probe=0). This matches the author's own fused `gate_up_proj` layout exactly (model.py:179,183
  `gate, up = ....chunk(2, dim=-1)`, **gate first**), and FLA's semantic order is also gate-first
  (mlp.py:71 `gate, y = self.gate_proj(x), self.up_proj(x)`), but FLA's *stored* format is two
  separate (5632,2048) tensors (mlp.py:60–61) — i.e., the checkpoint's storage format belongs to
  the owner's custom code, **which is not published** (HF API tree: no modeling.py in the repo;
  `GatedDeltaNetForCausalLM` does not exist in transformers 4.47.1). **The intra-tensor
  [gate|up] vs [up|gate] order is therefore UNKNOWN.**
- Mitigations: (1) load **gate-first** (2-of-2 convention across both vendored codebases);
  (2) the pre-registered **NLL gate** (plan §3: wikitext-2 val NLL > 9.5 ⇒ abort) is a genuine
  discriminator — a swapped order yields a near-random LM (NLL ≫ 9.5) ⇒ abort rather than silent
  wrongness; (3) **CA note:** the acceptance rel-L2 compares bridge vs official-FLA *reconstruction
  built from this same mapping* ⇒ it CANNOT catch a swapped order — only the NLL gate/LAMBADA floor
  can. Must be listed in the implementation diff.

### B5. Params with no counterpart (mirror of m-a-p B7, dispositions re-confirmed)

| param | side | disposition |
|---|---|---|
| `qkv_conv1d` (3072,4) | author-only | **SYNTH identity [0,0,0,1], full-width act (A1/T8)** — equivalent to official no-conv path (§B1) |
| `gate_out.weight` (1024,128) / `.bias` (1024,) | author-only (E4 gate path) | zero-init, unread (T3) — bridge applies `g_proj` directly (layer:348–350 math inline) |
| `gate_proj` rows[8:136] (gate_rank=128 block) | author-only (E4 structure) | zero-init, unread (T3); GDN's output gate is full-rank `g_proj (1024,2048)` — a rank-128 map structurally cannot carry it |
| output-gate activation: author `sigmoid` (model.py:55) vs official `output_gate_activation='swish'` default (layer:106; configuration:54; ckpt omits it) | mismatch (no weight) | resolved by T3 (bridge implements FLA gate math); not absorbable into weights (silu unbounded) |
| `g_proj` (1024,2048) | HF-only | BRIDGE tensor (T3) |
| `D` (4,) | HF-only | DROP (T4): vendored official layer never reads D (§A.2 #11) |
| `dt_bias` ↔ `decay_bias` | rename | identical role/algebra (A.2 #10) |
| `lm_head` tie | HF-only semantics | load `wte` and `lm_head` from the same tensor (A.1); author builds untied (model.py:214) — storage-level only |

---

## C. In-layer flags (A4) — actual code values this checkpoint inherits

The checkpoint's `config.json` omits these entirely (they are **not config fields** — grep over
`configuration_gated_deltanet.py` finds no `use_beta / qk_activation / qk_norm / use_output_norm /
expand_k / second_key`), so the **in-layer code values are the source of truth** (plan §2.4, A4):

| flag | actual value in vendored FLA layer | evidence (file:line) |
|---|---|---|
| **use_beta** | field does not exist; beta is **always** computed and always sigmoided in-kernel: `beta = self.b_proj(hidden_states)` → `use_beta_sigmoid_in_kernel=True` in **both** modes | gated_deltanet.py:298; :311 (chunk); :332 (fused_recurrent) |
| **qk_activation** | field does not exist; conv-off path ⇒ `q = F.silu(self.q_proj(hidden_states))`, `k = …`, `v = …` ⇒ **SiLU on q, k, v** (conv path would be `activation='silu'` but is not created: `if use_short_conv:` :168 else-warn :188–192) | **gated_deltanet.py:290–293** (the A1-cited lines); :174,:180,:186 (unused) |
| **qk_norm** | field does not exist; hard-coded `use_qk_l2norm_in_kernel=True` at both kernel calls ⇒ **L2-norm q,k inside kernel** (eps 1e-6; author-side identical at model.py:41–43) | gated_deltanet.py:310; :328 |
| **use_output_norm** | field does not exist; `o_norm` is always built and applied: `FusedRMSNormGated(hidden_size=self.head_v_dim, eps=norm_eps, activation=output_gate_activation)` when `use_gate` (config `use_gate:true`), applied with gate `g` post-kernel | gated_deltanet.py:193–195 (build), :348–350 (apply) |
| **output_gate_activation** | default `'swish'` (checkpoint omits) ⇒ **swish ≡ silu** (≠ author's sigmoid — T3) | gated_deltanet.py:106; configuration:54 |
| **expand_k** | field does not exist anywhere in layer or config ⇒ effective **E = 1**: `head_k_dim = head_dim`, `key_dim = num_heads*head_k_dim`, no k2/q2 modules in init, checkpoint has 0 k2/q2 keys | gated_deltanet.py:125,:127,:148–198; script probes k2/q2=0 |
| **expand_v** | config field present = **1** (FLA default 2.0) ⇒ head_v_dim=256, value_dim=1024 | config:11; configuration:26; gated_deltanet.py:126,:128 |
| **use_gate** | config `true` (FLA default true) ⇒ g_proj + gated o_norm present ✓ | config:29; configuration:27; layer:193–194 |
| **allow_neg_eigval** | omitted ⇒ default `False` ⇒ beta-sigmoid scale 1.0 | configuration:29; chunk.py:290 |
| **mode** | `attn_mode: "chunk"` for prefill; official reference = `fused_recurrent` (both accept these, layer:144) | config:7; layer:301,:319 |
| **conv_size** | config 4 — **inert** under use_short_conv=false (no conv module) | config:9; layer:168 |

Every value above is inherited by the checkpoint as-is; none may be read from `config.json`.

---

## D. Geometry check

| check | expectation | evidence / result |
|---|---|---|
| head split | n_embd=2048, HEAD_DIM patched 256 ⇒ **n_head must = 4** (from tensors, NOT 2048/256=8): q/k/v out-rows 1024 = 4×256 ✓, config `num_heads:4` ✓, `o_norm (256)` = head_v_dim ✓ | config:13,:23; shapes §0.1; layer:125–128 |
| author assert | `assert cfg.n_head * HEAD_DIM == cfg.n_embd` ⇒ 4×256=1024 **≠ 2048 → FAILS as written** → **T7: bypass/relax model.py:205** + adapter guards gdn340m_adapter.py:153–155, 492–493. FLA itself blesses 0.75×hidden (layer:43). Audited: no other squareness assumption in the forward path (§B2) | model.py:205; adapter:153,:492 |
| E | `second_key_dim=1` (T2): qkv_sizes=[1024]*3 → `qkv_proj (3072,2048)` = HF q‖k‖v rows exactly; `k2=q2=ones(B,T,4,1)` branch (model.py:167–168); no k2/q2 tensors exist (probe 0) | model.py:148,:167–168; script |
| gate geometry | gate_sizes=[H·E, H, gate_rank]=[4,4,128] → `gate_proj (136,2048)`; HF a_proj(4,2048)→[0:4], b_proj→[4:8] ✓; A_log/decay (4,) = H·E ✓ | model.py:149,:153,:154 |
| FFN | explicit `ffn_intermediate_size=5632` (FLA rule mlp.py:49–50) ⇒ `gate_up (11264,2048)` = HF fused tensor shape exactly, `down (2048,5632)` ✓; author default would be 5504 — explicitly overridden (adapter:165–176) | §0.2; mlp.py:49–50; model.py:203–204 |
| conv width under A1 | synthetic `qkv_conv1d.weight` shape **unchanged (3072,4)** (channels = sum(qkv_sizes), model.py:76) with `act_channels=3072` full (model.py:151); bridge hist bookkeeping `(B,4,3072)` unchanged (triadic_gdn_decode.py:119,135 — carried, same bridge); official conv cache = None (layer:344) → acceptance (c) checks recurrent state only, conv-axis diff disclosed | §B1 |
| recurrent state | ours `[N,4,1,256,256]` (kernel contract `[N,H,E,K,V]`, carried CA-passed map) → **T6 E-squeeze ⇒ (1,4,256,256) fp32**; official `fused_recurrent` with `state_v_first=True` (layer:313,:334) ⇒ `[N,HV,V,K] = (1,4,256,256)` — shape-equal (K=V=256 makes axis order shape-invisible; transpose (2,3) for value compare) | layer:313,:334; plan §3 pins `(1,4,256,256)`; per-layer 1 MiB × 24 = 24 MiB |
| tie | `lm_head` loaded from same tensor as `wte` ⇒ param semantics identical to official tie (modeling:246) | §0.1 byte-equal read |

---

## E. Verdict

### **FEASIBLE_WITH_BRIDGE_TRICKS**

No blocking gap; 363/363 keys fully accounted. Trick list (all bridge/module glue — **no kernel
math change**; T1–T6 are the m-a-p set already CA-PASSed, T7–T9 are new for G1B and each must be
listed separately in the implementation diff per plan §2):

- **T1 — HEAD_DIM 128→256 runtime patch + n_head=4** (model.py:19 global patch via
  gdn340m_adapter.py:126–136; no file edit of third_party) — inherited, unchanged.
- **T2 — `second_key_dim=1`** selects the author's own E=1 branch (model.py:167–168) — inherited.
- **T3 — output-gate substitution**: bridge computes FLA gate math inline from `g_proj`
  post-kernel instead of `sigmoid(gate_out(gate_proj(x)))`; `gate_out.*` and `gate_proj[8:136]`
  zero-init/unread — inherited (CA finding 3).
- **T4 — drop `attn.D`**: matches vendored official behavior (no `self.D` param, no D at kernel
  call) — inherited (CA finding 5).
- **T5 — bridge constant fixes**: `D=128` literals → module HEAD_DIM (triadic_gdn_decode.py:85,94,
  109,131); `NORM_EPS` global 1e-5→config 1e-6 (adapter:126–136) — inherited.
- **T6 — state E-squeeze** `[B,4,1,256,256] → (1,4,256,256)` for acceptance (c) — inherited.
- **T7 (NEW, §B2) — non-square geometry**: bypass/relax `assert n_head*HEAD_DIM == n_embd`
  (model.py:205) and the adapter's twin guards (gdn340m_adapter.py:153–155, 492–493); construction
  glue only — audited that no forward math assumes squareness (key_dim 1024 = 0.75×hidden is the
  architecture's documented norm, FLA layer:43).
- **T8 (NEW, A1 §B1) — synthetic identity conv** `qkv_conv1d.weight = [0,0,0,1]` per channel,
  **full-width act_channels=3072 so SiLU is preserved** (bare pass-through would be wrong);
  pointwise-equivalent to official `F.silu(proj)` (layer:290–293); keeps hist/width bookkeeping
  intact, avoids the conv-OFF switch (4 refs) — per plan §2.2 exactly.
- **T9 (NEW, §B4) — fused-MLP order gate-first PROVISIONAL**: `mlp.gate_proj (11264,2048)` direct →
  `mlp.gate_up_proj`; intra-tensor order **UNKNOWN** (owner modeling code unpublished — HF API tree);
  gate-first per both vendored conventions (model.py:183; mlp.py:71); **NLL gate (plan §3, >9.5
  abort) is the only discriminator** — rel-L2 acceptance cannot catch a swap since both compared
  sides derive from the same mapping. Disclose prominently.
- **T10 (trivial) — tied lm_head**: load `wte` and `lm_head` from the byte-equal single tensor
  (storage-level; author builds untied at model.py:214).

Residual risks (non-blocking): (i) T9 order-swap is invisible to acceptance rel-L2 — NLL gate +
LAMBADA floor must both run before any quality claim; (ii) keep prefill on FLA chunk / decode on
Triton decode kernels — author CuTe `gdn_joint_call` hard-asserts D==128 and must never be hit at
D=256 (CA finding 2); (iii) conv tap-order convention is now nearly moot under identity weights
(only tap-3 is read), but keep the one-token numerical spot-check from m-a-p B6; (iv) bf16 kernel
cast of q/k/v (model.py:170) vs official fp32 accumulation — absorbed by the 1e-2 tolerance, same
discipline as the E4 golden path; (v) official conv cache is `None` (layer:344) vs our synthetic
history — conv-axis shape comparison must be excluded/absorbed in acceptance (c), disclosed.
