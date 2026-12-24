# Methods truth audit (Section 3)

**Scope**: `paper-new/main.tex`, `\section{Methods}` (line 77) through `\section{Experiments}` (line 124).
**Build checked**: `main.pdf`, 10 pages, 316,371 bytes, SHA256 `DD348C1E6BB5B0185092C5B54B93E681D8775ECB9D911AE2781D0DA3D1DB9EB8`.
Confirmed: `Get-FileHash` = `DD348C1E...DB9EB8`, length 316371, `main.log:1017` = "Output written on main.pdf (10 pages, 316371 bytes)".

**Overall result: PASS** (no P0/P1; six P2 wording/scope notes).

| # | Claim | Verdict | Severity |
|---|---|---|---|
| 1 | Eq. (1) and symbol definitions | PASS | -- |
| 2 | Two-pass: pass 1 delta, pass 2 query + state write | PASS | -- |
| 3 | Fused grid and one-read/one-write per program | PASS | P2 (head vs batch-head) |
| 4 | Arena: records, zeros, snapshot, load_cache, reset, accessors | PASS | P2 (three wording points) |
| 5 | Decode rejects non-long / non-1x1 token | PASS | -- |
| 6 | Conv grid `(B, ceil(C/BLOCK_C))`, six programs | PASS | -- |
| 7 | Capture-safe patch, warmups, capture-without-execute, unpatch | PASS in the P6 scripts | P2 (not in the E32/E34 harness) |
| 8 | Previously verified numbers | PASS | P2 (20-25 ms capture) |
| 9 | Added phrase overstating ("no accessor returns a new tensor") | P2 | P2 |
| 10 | Claims about what capture executes | PASS | -- |

---

## 1. Eq. (1) and symbol definitions -- PASS

> "$\bar S_t = e^{g_t}\odot S_{t-1},\ \delta_t = \beta_t\,(v_t - \kappa_t^{\top}\bar S_t),\ S_t = \bar S_t + \kappa_t\,\delta_t^{\top},\ o_t = \rho_t^{\top}\bar S_t + (q_t^{\top}k_t)(q_{2,t}^{\top}k_{2,t})\,\delta_t$ ... with $\kappa_t = k_{2,t}\odot k_t$ and $\rho_t = q_{2,t}\odot q_t$."

Evidence, `src/kernels/triadic_decode_fused.py`:
- line 42 `sbar = s * tl.exp(g[:, None])` (decay);
- line 48 `kappa = k2 * k`; line 49 `rho = q2 * q`;
- line 50 `c_k = tl.sum(sbar * kappa[:, None], axis=0)`; line 64 `delta = beta * (v - c_k)`;
- line 66 `s_new = sbar + kappa[:, None] * delta[None, :]`;
- line 51 `c_q = tl.sum(sbar * rho[:, None], axis=0)`; line 65 `o = c_q + qk * q2k2 * delta`;
- line 46 `q = ... * SCALE`, line 84 `scale = (K ** -0.5)` -- K is the head dim D, so D^-1/2.

Same algebra in `triadic_decode_two_pass.py` (lines 35-43, 63-68, 81-83). `gdn340m_arena.py:114` L2-normalizes q/k and :124 passes `scale=D ** -0.5`, matching "L2-normalized query and key (q_t scaled by D^-1/2)". Note (not a finding): for E=1, `second_keys` returns ones (`gdn340m_adapter.py:592-596`) and the arena sets `q2 = k2` (`gdn340m_arena.py:115`), so kappa=k, rho=q and q2^T k2=1; the general equation is still correct.

## 2. Two-pass description -- PASS

> "pass one forms the decayed state and the key contraction and stores $\delta_t$ in global memory, and pass two reads $S$ again to form the query contraction and writes the update."

`triadic_decode_two_pass.py`: pass 1 reads S (line 33), computes `sd = s * exp(g)` (35), `c_k = sum(sd*kappa)` (39), `delta` (42), stores DELTA (43). Pass 2 reads S again (61), recomputes `sd` (63), forms `c_q` (68), loads DELTA (79), computes `s_new` (81) and stores into S (82). Exactly as stated.

## 3. Fused grid -- PASS (P2)

> "The fused kernel assigns each program one (head, $V$-block) pair on a grid of $(B\cdot H,\lceil V/\texttt{block\_v}\rceil)$; the program loads its $S$ tile once, computes both contractions from that tile, writes the updated tile once, and stores the output."

`triadic_decode_fused.py`: `bh = tl.program_id(0)` (30), `voff = tl.program_id(1) * BLOCK_V ...` (31), grid `(B * H, triton.cdiv(V, block_v))` (86); single load (40), both contractions (50-51), single store (69), output (70). True.

**P2**: "one (head, V-block) pair" -- program id 0 is `bh` (batch-head), not head; with decode B=1 they coincide. Fix: "one (batch-head, V-block) pair" (or "with B=1, one (head, V-block) pair").

## 4. Arena claims -- PASS (P2 x3)

> "The arena is a dictionary of 24 frozen records; construction takes the model geometry, allocates $S$ and $C$ with `torch.zeros`, and immediately snapshots the identity and `data_ptr` of all 48 tensors. `load_cache` validates every shape and copies values with `copy_`, `reset` zeroes in place, and `record_snapshot` refreshes the snapshot after a reload; no accessor returns a new tensor for an existing layer."

`src/models/static_state_arena.py`:
- `LayerBuffer` is `@dataclass(frozen=True)` (16); `_layers: dict[int, LayerBuffer]` (49);
- `torch.zeros` for S and conv_hist (52-53);
- snapshot of `id` and `data_ptr` for both tensors of every layer (57-61) -- 24x2 = 48;
- `reset` uses `zero_()` (69-73); `record_snapshot` refreshes (90-94); `get_layer` returns the same LayerBuffer (63-67).

`src/models/gdn340m_arena.py`: `n_layers=len(self.gpt.transformer.h)` (38, 24 for both checkpoints); `load_cache` validates S and hist shapes (51-54) and copies with `copy_` (55-56); `record_snapshot` after reload (57).

**P2 (a)** "The arena is a dictionary of 24 frozen records": the arena is an object whose `_layers` attribute is the dict; each record is a frozen `LayerBuffer` holding two tensors. Fix: "the arena holds one frozen `LayerBuffer` record per layer (24 for these checkpoints) in a dictionary".

**P2 (b)** "no accessor returns a new tensor for an existing layer": true for `get_layer`, but `GDN340MArenaSession.state_hashes()` materializes new CPU float copies (`buf.S.detach().float().cpu().contiguous()`, gdn340m_arena.py 65-66) and `triadic_gdn_decode.get_state_snapshot()` returns `detach().clone()` tensors for the dict path (triadic_gdn_decode.py 92-99). Fix: "no accessor rebinds an existing layer's buffer to a new tensor" or "`get_layer` returns the same buffer objects".

**P2 (c)** Attribution: `load_cache` is a session method (gdn340m_arena.py 46-58), while `reset`/`record_snapshot` are arena methods (static_state_arena.py 69-94). The sentence reads as if all were arena methods. Fix: "the session's `load_cache` validates ... while the arena's `reset` zeroes in place and `record_snapshot` refreshes ...".

## 5. Decode entry point token check -- PASS

> "The decode entry point rejects any token tensor that is not `long` with shape $1\times1$, so the graph input is checked at the boundary."

`gdn340m_arena.py:80-81`: `if token_tensor.shape != (1, 1) or token_tensor.dtype != torch.long: raise ValueError("token_tensor must be long [1,1]")`. Exact.

## 6. Fused convolution grid -- PASS

> "The grid is $(B,\lceil C/\texttt{BLOCK\_C}\rceil)$, so with $C_{\mathrm{ch}}=3072$ and `BLOCK_C=512` each layer uses six programs and each program owns a 512-channel slice; history shifts from low to high $k$, the last row receives the current projection, SiLU applies to all $3HD=3072$ QKV channels, each product is rounded to the compute dtype, and accumulation is FP32."

`src/kernels/fused_conv_update.py`: `grid = (B, triton.cdiv(C, block_c))` (106); `c = tl.program_id(1) * BLOCK_C + ...` (35); 3072/512 = 6; FP32 accumulator (42) with per-product rounding `.to(DT).to(tl.float32)` (46, 49); history shift low-to-high (58-60) and last row = projection (61). `gdn340m_arena.py:102-105` passes `act_channels=3 * H * D` = 3072 = C, so SiLU covers all QKV channels. True.

## 7. Capture-safe patch -- PASS in the P6 scripts (P2 scope note)

> "Capture is bracketed by a capture-safe patch of host-side operations: pre-timed warmups bring the allocator and kernels to steady state, the capture records one forward without executing it, and the patch is removed before timing."

`scripts/p6_end_to_end_system.py`: `_capture_safe_patch` replaces `prepare_doc_batch` and `forward` (69-115); warmups 180-186 (graph) / 193-196 (eager); capture `with torch.cuda.graph(g): gout = gpt(static_idx)` (184-185); `_unpatch` in `finally` (187-188) before the timing loop (212). Same pattern in `p6_full_state_correctness.py` (77-89 and 94-101). True.

**P2**: the E32/E34 harness `p8_gdn340m_four_arm.py` captures `sess.decode_step(static)` directly (`capture()` 67-78) with **no** capture-safe patch; and the "reloaded before and after capture" wording is true there (`load_cache` at 72, 77, 101), whereas `p6_end_to_end_system.py` restores state only after capture, by re-running `prefill()` (189). The sentence combines two implementations. Fix: scope it ("in the P6 harness ...") or rewrite it to the p8 procedure (direct capture of the arena decode step, warmups, canonical-cache reload before and after capture).

## 8. Previously verified numbers -- PASS (one P2 rounding note)

All unchanged and consistent with the evidence docs:
- **1,658 MiB** peak: E32 §4, E34 §5; `p8_gdn340m_four_arm.py:250` uses `max_memory_allocated`.
- **24 MiB + 0.84 MiB**: 24 layers x 4 x 1 x 256 x 256 x 4 B = 24 MiB for S; 24 x 3 x 3072 x 4 B = 884,736 B = 0.84 MiB for C (fp32 arena, `gdn340m_arena.py:40`).
- **~1.5%**: 24.84 / 1658 = 1.50%.
- **200-step stress**: `p8_gdn340m_graph_stress.py:29` `STEPS = (1, 2, 8, 32, 200)`, `--n-steps` default 200.
- **127-token prefill**: `p8_gdn340m_four_arm.py:201` `canonical_prefill(gpt, prompt[:, :-1], ...)` with a 128-token prompt.
- **Six warmups**: `p8_gdn340m_four_arm.py:85-99` (3 base + 3 capture/extra), metadata `warmup_steps_per_arm: 6` (237); E32 §4.
- **16 timed steps**: `--n-tokens` default 16.
- **20-25 ms capture**: measured `capture_ms` medians 19.5/20.1/23.3 ms in `results/phase_iii/gdn340m_amortization_v2_20261209_033520.json` (individual cells 18.2-29.4 ms), Kestrel 20.6-23.8 ms (E34 §6b).

**P2**: "about 20-25 ms" is a fair summary but the upper bound is not a measured maximum (one GDN cell is 29.4 ms). Fix: "about 20-24 ms in the request study" or keep "about 20-25 ms" only with "individual captures up to ~30 ms".

## 9. Overstated added phrase -- P2

See 4(b): "no accessor returns a new tensor for an existing layer". It is true for the arena getter, but audit paths do materialize copies (`state_hashes`, `get_state_snapshot`). It should be phrased as a no-rebinding claim.

## 10. What capture executes -- PASS

> "the capture records one forward without executing it" ... "Capture records one forward but does not execute it or write $S/C$."

This matches CUDA stream-capture semantics and the code: `p8_gdn340m_four_arm.py:74-75` and `p6_end_to_end_system.py:184-185` capture inside `torch.cuda.graph(g)`; both then reload/restore state (`p8` 77 and 101; `p6` 189; `p6_full_state` 90-92), and `p7_int8_graph.py:93` states "capture does not execute". No code path relies on the captured forward having executed. No contradiction.

---

**PASS** (with the six P2 wording/scope fixes above; no P0/P1).

---

## Re-check of the revised Methods

**Build**: `main.pdf`, 10 pages, 318,630 bytes, SHA256 `D0C3D8748B66C9662B06ECC7604F2631201F836E23A69E0A4395FA68D72ECBBB` -- confirmed by `Get-FileHash` and `main.log:1012`. All cross-references resolve (`sec:experiment` line 125 and `sec:results` line 164 exist; no undefined-reference warnings).

**P2 status after revision**
- P2 "head vs batch-head": **resolved** (line 90: "(batch-head, $V$-block)", with B=1, V=D, block_v defined; matches `triadic_decode_fused.py:30,86` and `gdn340m_arena.py:38`).
- P2 "arena is a dictionary": **resolved** (line 93: "The arena holds a dictionary of 24 frozen records").
- P2 "load_cache attribution": **resolved** (line 93: "The session's `load_cache` ..."; `reset`/`record_snapshot` remain arena methods).
- P2 "no accessor returns a new tensor": **resolved** (line 93: "no accessor rebinds a buffer for an existing layer"; true for `get_layer`, `static_state_arena.py:63-67`).
- P2 "capture patch implies the confirmatory harness": **resolved** (line 102 is now conditional: "Where host-side operations cannot be captured ..."; true for the P6 scripts, and no longer asserted of the p8/E32-E34 harness).
- P2 "20-25 ms capture": unchanged; still an approximate range (`capture_ms` medians 19.5/20.1/23.3 ms, Kestrel 20.6-23.8 ms, E34), not a P1.

**Story edits -- no new factual problem**
- 3.2 "allocated from the model geometry, initialized from the canonical cache, and released with the session": true (`gdn340m_arena.py:37-41`, `load_cache` 46-58, `del sess` in `p8_gdn340m_four_arm.py:150`). Removing the six-warmup/16-step count from Methods is not a regression: both remain in Section 5 ("six pre-timed steps", "16 greedy decode steps").
- 3.2 "each layer is validated and tracked independently": true (`load_cache` shape checks per layer; `pointer_stable` per layer, `static_state_arena.py:75-88`).
- 3.3 "The graph itself contains no host synchronization; the timed region around it still includes one per token": true (`p8_gdn340m_four_arm.py:110-123`; one `torch.cuda.synchronize()` inside the timed region, `.item()` after `t1`).
- 3.5 failure-mode framing and 3.6 "allocation and lifetime -> arena/session, writer -> in-place kernels, binding -> one capture": consistent with the Table 1 rows and with the code (`gdn340m_arena.py:46-58`, `static_state_arena.py:69-94`, `fused_conv_update.py:58-61`, `triadic_decode_fused.py:69`).
- 3.5 "capture neither executes nor mutates S/C": true for CUDA stream capture; both harnesses reload/restore state afterwards (`p8_gdn340m_four_arm.py:72,77,101`; `p6_end_to_end_system.py:189`).

**One residual P2 (not a regression)**: 3.5 "replay matches the eager path numerically". Exactness is established for A2, the same-kernel eager path; A0/A1 diverge on 1/50 seeds (Section 5 scopes exactness to graph vs A2). Fix: "matches the same-kernel eager path (A2) numerically". The same phrase in 3.1 is equally ambiguous but was already present.

**PASS** -- no P0/P1; all requested P2s resolved; one residual P2 wording note ("eager path" -> A2).
