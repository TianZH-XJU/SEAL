# CA Audit — G1B Adapter v2 Diff Review (`gdn1300m_adapter.py` + tests)

**Date:** 2026-12-01  
**Role:** Critical Auditor, SEAL five-role chain  
**Scope:** Diff review of new G1B adapter v2 against CA-passed `gdn1300m_weight_map.md` and pre-registered `G1B_COMMUNITY_PLAN.md`.  
**Artifacts verified:** triadic-gdn-inference/src/models/gdn1300m_adapter.py, triadic-gdn-inference/tests/test_gdn1300m_adapter.py, gdn1300m_weight_map.md, G1B_COMMUNITY_PLAN.md, prior CA review audit/CA_gdn1300m_weight_map_review.md.

---

## 1. T7 Construction Glue — PASS

- `_apply_t7_glue` rewrites ALL shape-dependent per-block attributes without editing third_party: `qkv_proj`, `qkv_conv1d`, `gate_proj`, `A_log`, `decay_bias`, `gate_out`, `o_proj`, `g_proj`.
- `g_proj.out_features = H*D = 1024` (not 2048), confirmed on all 24 layers.
- Applied to all 24 layers in `_build_author_gpt` via `for block in gpt.transformer.h: _t8_synthetic_identity_conv(block.attn.qkv_conv1d)`.
- Post-construction `n_head=4` on every block.
- T7 smoke test passed: prefill logits shape `(1,8,32000)`, 24 states each `(1,4,256,256)`, all finite.

## 2. T8 Identity Conv — PASS

- `_t8_synthetic_identity_conv` sets weight `[0,0,0,1]` per channel (last tap = 1).
- Applied to ALL 24 layers in `_build_author_gpt` (loop over `gpt.transformer.h`).
- Full-width `act_channels=3*H*D=3072` preserves SiLU; verified weight pattern on every layer.

## 3. T10 Tied lm_head — PASS

- `_t10_tie_lm_head` sets `gpt.lm_head.weight = gpt.transformer.wte.weight`.
- Verified `data_ptr` equality (true Parameter share, not copy).
- Mutation test: modifying `wte.weight[0,0]` propagates to `lm_head.weight[0,0]`.

## 4. Conversion Function — PASS

- `build_gdn1300m_state_dict` qkv concatenation (`q|k|v`) produces shape `(3072, 2048)` for H=4,D=256 (tested with mini fixture: `(96,32)` for H=2,D=16).
- `gate_proj` concatenation (`a|b|zeros(gate_rank)`) produces `(136, 2048)` for H=4,E=1,gr=128 (tested: `(12,32)` for H=2,E=1,gr=8).
- `qkv_conv1d` is NOT in output state dict (SYNTH, set at construction).
- `gate_out.{weight,bias}` is NOT in output state dict (zero-init at load time, like m-a-p).
- Mini round-trip test passed: output keys match expectation table minus allowed `gate_out` slots.

## 5. NLL Gate + Swap-Probe — PASS

- `nll_gate_g1b` implements one-shot swap-probe: fires only when `our_nll > NLL_GATE_THRESHOLD and swap_probe`.
- Dual disclosure: result dict contains both original `nll`/`verdict` and `swap_nll`/`swap_verdict`.
- No result shopping: two fixed verdict branches (`ORDER_SWAP_FLOOR` if swap fixes it, `ABORT_FLOOR` if still failing).
- Functional mock test: NLL gate logic executes correctly; swap probe triggers on untrained model and returns `ABORT_FLOOR` with `swap_probe_done=True`. (Note: `_wikitext2_sample` has a pre-existing edge-case bug when mock dataset yields sub-ctx text; real wikitext-2 validation set is unaffected.)

## 6. A3 Sequential Export-Bundle — PASS

- `export_official_bundle` and `OfficialBundleSession` both exist and are callable.
- `OfficialBundleSession` exposes `prefill`, `greedy`, `decode_one` methods.
- Session replays exported `.npz` bundle (prefill_logits, states, greedy_tokens, step_logits).

## 7. Test Results — PASS / No Regression

- G1B adapter tests: **7 passed** in 11.34s.
- G1 baseline (`test_gdn340m_adapter.py`): **20 passed** in 8.40s.

---

## Blocking Amendments (Ranked)

1. **None.** All 7 verification items pass against live code and re-run evidence.

## Non-Blocking Notes

1. `_wikitext2_sample` (l.1229) uses `torch.randint(0, max(0, len(words)-ctx))` which raises when `len(words) < ctx`. Real wikitext-2 validation text is long enough that this never triggers in production, but mock tests with very short text will hit it. Consider adding `max(len(words)-ctx, 1)` or skipping short samples.

---

CA_VERDICT: PASS (all 7 items re-verified from live code and re-run evidence; T7/T8/T10/conversion/NLL-gate/A3/tests all PASS; zero blocking amendments)
