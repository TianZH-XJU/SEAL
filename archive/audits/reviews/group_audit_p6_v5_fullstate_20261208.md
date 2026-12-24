# Group Audit — P6 v5 Full-State Correctness (graph vs fused-conv eager)

**Date**: 2026-12-08
**Snapshot**: HEAD `7a987bd`; read-only static review plus JSON/SHA recomputation. The full-state script and artifact are byte-identical to the previously audited versions: `git diff b348180..7a987bd` is empty for both. v5 packaging v2 (`p6_v5_manifest_v2.json`, `p6_v5_provenance_v2.json`, `p6_gate_derivation_..._pinned.json`) is new.
**Verdict**: **PASS** — all six checks verify; 5/5 seeds, steps 1/2/4/8/16, 24 layers, full-vocabulary logits and full S/conv_hist, all SHA equal, all rel-L2/max-abs 0.0. No blocker. Remaining items in §3 are evidence-hygiene/documentation only.

## 1. Six-point verification

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Same aligned v5 prefill, seed, input | **PASS** | `p6_full_state_correctness.py:70-73` prefill `input_ids[:, :-1]` (127) and `input_ids[:, -1:]` (128th) for both arms; `:171-177` one `torch.manual_seed(seed)` + one `input_ids` tensor passed to both arms. Same protocol as `p6_end_to_end_system.py:147,169`; `PHASE_II_P6_V5_PROTOCOL.md:19-21`; artifact `:6-12,21-22`. Model is eval (`p6_end_to_end_system.py:121`); decode has no RNG; only `argmax`. |
| 2 | Snapshots at 1/2/4/8/16 are full tensors | **PASS** | `CAPTURE_STEPS=(1,2,4,8,16)` `:33`; 16-step loop `:112`; snapshot after each step `:125-127`; `_state_snapshot` clones full `S` and `conv_hist` for every `len(arena._layers)` layer `:53-61`. Logits are full `lm_head` output (`p6_end_to_end_system.py:98-105`; `third_party/TriadicLinearAttention/model.py:214,280-287`; vocab 32,000). JSON has **25 step records × 24 layers = 600** S and 600 conv_hist comparisons, plus 25 logits records — not summaries. |
| 3 | State restored after capture; no warmup contamination | **PASS** | Graph arm `:71-92`: 127-token prefill → 5 warmups `:80-83` → capture `:84-86` → unpatch `:89` → `reset_states()` `:90` + re-prefill `:91-92`. Eager arm `:97-104` same. `reset_states()` only clears `_STATE` (`triadic_gdn_decode.py:88-89`), but `prefill_forward` fully overwrites `S` and `conv_hist` (`:165-169`); graph kernels write the arena in place (`triadic_decode_fused.py:66-70,92`; `fused_conv_update.py:57-61`), so replay reads post-prefill state, not warmup state. Step-1 and step-2+ equality confirm. Separate arenas (`p6_end_to_end_system.py:128-131`; script `:167-168`). |
| 4 | SHA / rel-L2 / max-abs correct; `pass` strict | **PASS** | `_sha` `:36-38` (detach→fp32→CPU→contiguous→SHA256 bytes); `_cmp` `:41-50`; `compare` `:135-152`. Per-seed `pass` `:193-197` requires token match + all logits SHA + all S/C SHA + logits/S/C rel-L2 exactly 0.0; NaN/Inf would fail. Artifact summary `:9532-9538` = 5/5, 0.0; per-seed `pass` at `:1925,3826,5727,7628,9529`; **1,225/1,225** `max_abs` records are 0.0. |
| 5 | Artifact 5/5, max 0.0; hidden mismatch / dtype / missing layer | **PASS** | Summary `:9533-9535`; 24/24 layers (config `n_layer=24`; `p6_end_to_end_system.py:123,128`). Dtypes: logits bf16 (`p6_end_to_end_system.py:121`), S fp32 (`static_state_arena.py:52`), conv_hist bf16 (`p6_end_to_end_system.py:130`); `_cmp` casts all to fp32 `:42`; bf16→fp32 is injective, so SHA equality is exact, not a dtype-induced false pass. Both arms run the **same** fused recurrent + fused conv kernels (`p6_end_to_end_system.py:61-66`; `triadic_gdn_decode.py:227-233`; `fused_conv_update.py:39-61`), so this is graph-replay equivalence, correctly scoped in artifact `:22` and `E31_P6_V5_ALIGNED.md:44`. |
| 6 | Scope limited to 5 seeds / 16-token protocol | **PASS** | Defaults `:159-160`; artifact `:6-20`; 16 generated tokens per seed; protocol `:19-21,55`; E4 383M / RTX 3050 Ti / batch=1 / BF16. No cross-model, cold-start, or long-sequence claim. |

## 2. Packaging / hash checks (v2)

- Full-state artifact `451a4458...`, 259,616 B; script `ba8c89f3...`, 9,183 B — match `p6_v5_manifest_v2.json:13-16,43-46` and `p6_v5_provenance_v2.json:22-26,28-31`.
- Pinned gate `p6_gate_derivation_v5_20261208_224416_pinned.json:51-63` copies the exact full-state path/SHA/summary and `pass: true`; verdict `SYSTEM_GATE_SUPPORTED` `:65`. Independently verified summary equality and artifact-SHA equality.
- Provenance pins ckpt `295ecd66...` `:8-9`; checkpoint SHA verified, 1,532,214,360 B; config `n_layer=24`, `vocab_size=32000`.
- v2 manifest pins the gate generator `c33b4e0a...` `:49-52`; pinned gate `7035b74e...` `:19-22`; provenance pins both `:18-26`.
- No GPU re-run; static review + JSON/SHA recomputation.

## 3. Non-blocking notes (no verdict change)

1. **LOW — artifact stores comparisons, not hashes/shapes.** `p6_full_state_correctness.py:45-49` emits `rel_l2`/`max_abs`/`sha_equal`/`top1_agree`; JSON metadata `:2-22` has no `n_layers`, `vocab_size`, `input_ids_sha256`, shapes, or dtypes. Evidence is code-review-dependent (stats audit L1). A SHA sidecar would make it self-contained.
2. **LOW — no run-time code/ckpt hash in the full-state JSON.** `:2-22` lacks `git_head`/`code_sha256`/`ckpt_sha256`; v2 provenance pins scripts/ckpt at build time (stats audit L6). No numeric effect.
3. **LOW — exact 5 seeds not pre-registered.** `PHASE_II_P6_V5_PROTOCOL.md:55` says "5 seeds"; artifact `:6-12` records 20264402–20264406 (stats audit L3). One artifact only, so no selection channel.
4. **LOW — `reset_states()` is a no-op for the arena.** `triadic_gdn_decode.py:88-89` only clears `_STATE`; correctness relies on full prefill overwrite `:165-169`. Verified for this run; add `arena.reset()` (`static_state_arena.py:69-73`) or an assert for future-proofing.
5. **LOW — no shape/dtype/layer-count assertion.** `_cmp` `:41-50` subtracts without checking shapes; `compare` `:141` uses `zip`, which would truncate. No actual mismatch: 24/24 layers and 600/600 S/C comparisons verified. Add asserts and record shapes.
6. **LOW — dtype wording.** `E31_P6_V5_ALIGNED.md:46` says "logits FP32"; the model logits are bf16 (`p6_end_to_end_system.py:121`), compared after FP32 cast. `static_state_arena.py:20` says conv_hist fp32 while `p6_end_to_end_system.py:130` builds it bf16. Wording only; SHA equality remains exact.
7. **LOW — `exit_code` is hardcoded 0.** `p6_full_state_correctness.py:225` writes 0 regardless; the process return at `:230` is correct and the gate reads `summary.all_pass`, so no effect here. The JSON field is not a run-time exit capture (`triadic-gdn-inference/results/AGENTS.md:28`).
8. **LOW — E31 still cites the v1 gate in §4.** `E31_P6_V5_ALIGNED.md:62,75` lists `p6_gate_derivation_v5_20261208_224416.json` (`72dbfe52...`); v2 pins the `_pinned` gate `7035b74e...` (E31:80). Numbers are identical; update the table for consistency.

## 4. Overall

**PASS.** The full-state claim is supported end to end: 5/5 seeds, steps 1/2/4/8/16, 24 layers, full-vocabulary logits and full per-layer `S`/`conv_hist`, all SHA equal, rel-L2/max-abs exactly 0.0; no hidden numeric mismatch, dtype-induced false pass, or missing layer. Scope is correctly limited to the 16-token protocol and to graph-replay equivalence of the same fused kernels. The §3 items are evidence-hygiene/documentation and do not block the claim. v2 packaging pins the artifact and the gate.

*Read-only audit; only this report was written.*
