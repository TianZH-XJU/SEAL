# Phase III — GDN-340M WP0/WP1 Protocol

**Status**: pre-registered before code smoke; amended 2026-12-09 after WP1 v1 audit (four named arms, FLA oracle state/conv parity, logits finiteness, canonical-LF manifest). v1 artifacts are historical.  
**Date**: 2026-12-09  
**Baseline**: `v1.9` / `ba7ef977…`; branch `phase-iii-gdn340m`  
**Scope**: WP0 geometry/mapping freeze and WP1 canonical D=256 prefill. No 50-seed timing yet.

## 1. Checkpoint

- Path: `triadic-gdn-inference/checkpoints/gdn340m/model.safetensors`
- SHA256: `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551`
- Bytes: 1,598,174,184
- Config: hidden_size=1024, heads=4, head_dim=256, layers=24, E=1, conv_size=4, qkv width=3072, vocab=32000.

## 2. WP0 exit gate

Derive from loaded modules/config, not hardcoded constants:

- H=4, D=256, E=1, K=256, V=256, C=3072, layers=24, conv_size=4.
- Verify qkv_sizes == [1024, 1024, 1024], qkv_proj.out_features == 3072.
- Verify `use_short_conv=true`, `tie_word_embeddings=false`.
- Freeze checkpoint/config/tokenizer SHA and adapter mapping table.
- CPU/meta mapping tests pass; no GPU long run.

## 3. WP1 canonical prefill

### 3.1 Why

The adapter's D=256 chunk prefill exceeds SM86 shared memory (~132,612 B > 101,376 B). Its fallback uses the session's `decode_mode`, so two-pass and fused sessions can build different initial states. Four-arm timing is unfair unless all arms start from one canonical state.

### 3.2 Canonical implementation

One shared **stepwise FP32 reference prefill**, independent of decode arm:

1. `x = wte(input_ids)`;
2. for each token position `t` and each of 24 blocks:
   - `attn_out, cache[i] = _attn_decode(block.attn, ln_1(x), cache[i], decode_mode="reference", kernel_dtype=torch.float32)`;
   - `x = x + attn_out + block.mlp(ln_2(x + attn_out))`;
3. collect full logits;
4. final cache contains per-layer `S` (FP32) and `hist`.

This path is slower than chunk prefill; prefill is timed separately and excluded from steady-state decode TPOT.

### 3.3 Prompt

- Fixed 128-token random prompt with seed `20265001` for WP1 smoke.
- Record token IDs and SHA256.
- Later WP4/WP5 use the aligned 127+1 protocol with fresh seeds.

### 3.4 State contract

For each of 24 layers:

- `S`: `[1, H, E, D, D]` FP32;
- `hist`: `[1, conv_size-1, C]`, dtype matching the prefill activation (FP32 in this path).

Record per-layer SHA256 of full tensors and a combined state SHA.

### 3.5 Arm initialization

Create four independent sessions/arenas from the **same canonical final cache** by deep copy. Before any decode:

- recompute per-layer S/hist hashes in each arm;
- require all four state hashes equal the canonical hash;
- require all tensors finite.

### 3.6 WP1 exit gate

- Geometry/mapping assertions pass.
- Canonical prefill is deterministic across two independent runs (logits and state SHA equal).
- Four named arms (`baseline_two_pass`, `fused_eager`, `fused_conv_eager`, `graph_fused_conv`) initial state hashes are identical.
- Official FLA reference parity on a 32-token prompt: max positional logits rel-L2 <= 1e-2 and top-1 agreement 100%.
- Full logits and all 24 layer states are finite.
- Artifact records checkpoint SHA, prompt, implementation, hashes, timing, peak memory.

If any arm starts from a different state, WP1 fails; do not run WP2/WP3 timing.

## 4. Artifacts

- `results/phase_iii/gdn340m_wp0_geometry_<run>.json`
- `results/phase_iii/gdn340m_canonical_prefill_<run>.json`
- `results/phase_iii/gdn340m_oracle_parity_<run>.json`
- `results/manifests/phase_iii_gdn340m_wp01_manifest_v3.json`
- provenance sidecar.

## 5. Stop rules

- OOM, CUDA reset, non-finite state, state hash mismatch, or geometry mismatch stops the run.
- No blind retries.
- Do not start 50-seed timing until WP1, WP2, WP3 gates pass.
