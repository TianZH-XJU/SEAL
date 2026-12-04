# CA G5 rediff2 (F7 focused)

1. **F7 PASS** — `_state_tensors_rebind` (`pluggable_probe.py:188-213`) seeds, prefills a real 32-token prompt via `gpt._hidden`, reads the actual `triadic_gdn_decode._STATE` entries (no snapshot/clone), records `id(rec["S"])`/`id(rec["conv_hist"])`, decodes one zero token, and compares identities. This bridge rebinds both at `triadic_gdn_decode.py:170-171`, so 24/24 layer ids change → `(True, evidence)`; no always-True clone artifact.
2. **Capture branch** — `run_window(graph)` (`:112-144`): rebind → `_infeasible_payload` (no timing); no rebind → seed, `cfg["vocab_size"]` prompt, prefill, warmup, actual `torch.cuda.graph` capture + one replay in `try`; exception → infeasible; replay ok → `capture_attempted_replay_ok_but_semantics_unverified` (no timing). No no-attempt infeasible path when rebind is false.
3. **`cfg` scope** — `gpt, cfg = load_model()` at `:104`; in-place prompt at `:122` uses `cfg`; no NameError. Helper uses fixed vocab 32000, matching the E4 config.
4. **Side effects** — probe prefills/decodes; if rebind true it returns immediately (no timing); if false the capture branch resets the seed and re-prefills, overwriting `_STATE`; no measurement contamination.
5. **Spot checks** — F1: `env_rows` list, no mixed sort (`:336-345`); synthetic tf32 returns both arms, no TypeError. F4: `ci_gain_lo <= 0`→NO_EFFECT (`:260-266`), test `:215` updated. F5: any guardrail failure → no CI (`:322-328`), synthetic 9/10→GUARDRAIL_FAIL. F6: infeasible payload has `wall_us=None` (`:216-237`) and maps to P2_CAPTURE_INFEASIBLE (`:294-299`), synthetic confirmed.
6. **Gates** — `python -m pytest tests/ -q` → 90 passed (37.71 s); AST parse → AST_OK.
7. **Residual non-blocking** — capture branch is outside `torch.inference_mode` and its prefill/warmup is outside `try` (a failure aborts rather than emitting infeasible); the probe treats `S.detach()` object replacement as a rebind even though storage is shared, but this bridge’s `conv_hist` clone is a true rebind. Neither reopens F7 for the current bridge.

CA_VERDICT: PASS
