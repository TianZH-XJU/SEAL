# Group Audit: P6 v5 Process, Provenance, and Docs (HEAD `7a987bd`)

**Date**: 2026-12-08  
**Commit**: HEAD `7a987bd82b8ac1b27d33a6b500f4e86ec9cda5d2`; run base `ee17855`; packaging build `367b601`  
**Verdict**: **PASS at HEAD `b257eff`** — H1 closed; this supersedes the `7a987bd` CONDITIONAL assessment below. No numeric, correctness, gate, or scope blocker.

**One-line answer**: v4 is untouched, the protocol freeze hash and new seed/run IDs verify, and the v2 manifest/provenance plus pinned gate are structurally correct and verify 10/10 **on the current working tree**. But the v2 manifest pins CRLF working-tree hashes for three `.py` files while the committed blobs are LF (`.gitattributes:3`), so a fresh checkout cannot reproduce the script pins; the “reproducible packaging” claim is therefore false until the hash function normalizes newlines and the v2 files are regenerated.

---

## 1. Verification of the requested items

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | v4 artifact unchanged | **PASS** | `p6_full_v4_20261208_081043.json` SHA256 `e583fa56…962b86`, 671,090 B; matches `p6_gate_derivation_v4_20261208_081552.json:5` and `e28_run_manifest.json`; `git diff HEAD` empty; last touch `c200aaa` |
| 1 | New v5 / full-state run IDs | **PASS** | `p6_full_v5_20261208_224416.json:18029`; `p6_full_state_v5_20261208_224939.json`; no collision |
| 2 | Protocol sidecar hash | **PASS** | `PHASE_II_P6_V5_PROTOCOL.md` = `ecf6b2ad…e35e`, 2,919 B; `PHASE_II_P6_V5_PROTOCOL.md.sha256:1-3`; frozen 14:41:37Z, run 14:44:16Z |
| 2 | Aligned prefill 127 + 128th token + 16 decode / new seeds / gate | **PASS** | `PHASE_II_P6_V5_PROTOCOL.md:16-26,45,49-58`; run metadata `p6_full_v5…json:69-71`; 50 seeds `20264302-20264351` |
| 3 | v2 manifest 10 entries hashes/bytes | **PASS on disk** | `p6_v5_manifest_v2.json:4`; all 10 entries recomputed equal; see blocker H1 for checkout reproducibility |
| 3 | Provenance v2 fields | **PASS** | `p6_v5_provenance_v2.json:5-37`; ckpt `295ecd66…` recomputed; GPU/torch/triton match `environment_manifest.json`; protocol/scripts/gate-generator/artifacts hashes match the working tree |
| 3 | Pinned gate generator | **PASS structurally; hash pin affected by H1** | `p6_v5_provenance_v2.json:18-21`; `p6_v5_manifest_v2.json:49-51`; generator supports `--full-state`, `source_sha256`, `baseline_vs_fused_disclosure`; pinned artifact `p6_gate_derivation_v5_20261208_224416_pinned.json:4-5,43-62` |
| 4 | E31 numbers vs artifacts | **PASS exact** | 1.041 [1.025,1.056], 1.101 [1.084,1.118], 4.774 [4.603,4.940]; 4.336 [4.163,4.501], 4.588 [4.429,4.739], 1.058 [1.042,1.075]; 50/50 correctness; 5/5 full-state; gate lower 4.603 > 1.2 (`E31_P6_V5_ALIGNED.md:24-67`) |
| 4 | Scope / no composition | **PASS** | `E31_P6_V5_ALIGNED.md:5,82-87`; no Phase I/E7 composition; no cross-model/cold-start claim |
| 5 | Plain-language audit accuracy | **PASS** | P6 prompt issue, full-state gap, cross-model gap, INT8 STOP all match `P6_AUDIT_PLAIN_LANGUAGE_20261208.md:13-20,28-31,121-160`; numbers reproduce |
| 5 | Cross-model blockers concrete | **PASS** | `P6_CROSS_MODEL_RUNTIME_BLOCKERS_20261208.md:14-46` cites adapter lines, K=V=128 hardcodes, 24-layer/D=256 geometry, 132,612 B FLA smem, and a concrete test order |
| 6 | No stale v4 / “128+16” in v5 docs | **PASS** | E31/protocol use v5 numbers only; v4 is described only as the historical misalignment (`PHASE_II_P6_V5_PROTOCOL.md:9-12`) |
| 6 | v5 not in paper; paper unchanged | **PASS** | `submission/paper/main.tex` has no `v5`/`4.774`/`20264302`/`aligned`; last touch `fe25f96`; PDF still 156,842 B / `A8B7160B…` |

**Earlier findings now closed**: the v1 manifest/provenance drift (M1) and unpinned gate generator (M2) are fixed by v2; the pinned gate now records `source_sha256` and the baseline-vs-fused disclosure (`p6_gate_derivation_v5…_pinned.json:4-5,43-49`), including the 1/50 token-divergent seed.

---

## 2. Blocker H1 — v2 hashes pin CRLF working-tree bytes, not committed LF bytes

`build_p6_v5_manifest_v2.py:23-24` hashes `p.read_bytes()` with no newline normalization. On this Windows working tree the three `.py` files are CRLF; the committed blobs are LF because `.gitattributes:3` sets `*.py text eol=lf`. A fresh checkout therefore produces different hashes than the v2 manifest/provenance pin:

| File | v2 pin (CRLF, on disk) | Committed HEAD blob (LF, fresh checkout) |
|---|---|---|
| `p6_end_to_end_system.py` | `2367a06a…7535b`, 20,187 B (`p6_v5_manifest_v2.json:38-39`; `p6_v5_provenance_v2.json:23`) | `2dd7b8b4…d5e`, 19,718 B |
| `p6_full_state_correctness.py` | `ba8c89f3…05e8`, 9,183 B (`p6_v5_manifest_v2.json:44-45`; `p6_v5_provenance_v2.json:24`) | `a17b8f5e…a8e60`, 8,949 B |
| `p6_gate_derivation.py` (pinned gate generator) | `c33b4e0a…dde1`, 5,557 B (`p6_v5_manifest_v2.json:50-51`; `p6_v5_provenance_v2.json:20,25`) | `e50dee13…ddf38`, 5,421 B |

Consequences:

- `p6_v5_provenance_v2.json:7` says “artifact code_sha256 and this manifest pin the exact bytes”; the exact committed gate-generator bytes are **not** pinned.
- Running the committed builder on a fresh checkout would emit LF hashes for the three scripts above, so it would **not** regenerate `p6_v5_manifest_v2.json` as committed. The builder’s own entry (`p6_v5_manifest_v2.json:56-57`, `5d92d3fa…`, 4,456 B) is LF and stable, which makes the mismatch self-evident.
- The same issue affects the JSON entries: `p6_v5_manifest_v2.json:8-9` (`01a09972…`, 671,142 B), `:14-15` (`451a4458…`, 259,616 B), `:20-21` (`7035b74e…`, 2,331 B) and `p6_v5_provenance_v2.json:29-31` are CRLF; committed blobs are `6c20351a…`/653,112 B, `8b2a660b…`/250,076 B, `e84f24f9…`/2,266 B. These match only when `core.autocrlf=true`; with `false` (or on Linux) they fail. The `.py` entries fail on any fresh checkout regardless of `core.autocrlf`, because `eol=lf` is explicit.
- The protocol itself is stable (`PHASE_II_P6_V5_PROTOCOL.md` is LF and hashes identically in the working tree and blob), so the freeze hash is unaffected. The v1 manifest has the same CRLF convention (`p6_full_v4…json` 671,090 B CRLF vs 653,063 B LF), i.e. this is inherited, but v2’s “reproducible packaging” claim makes it a blocker now.

**Fix**: normalize in `build_p6_v5_manifest_v2.py:23-24` (hash `p.read_bytes().replace(b"\r\n", b"\n")`, or hash the `git cat-file` blob), then regenerate `p6_v5_manifest_v2.json`, `p6_v5_provenance_v2.json`, and the pinned gate artifact/its pins. No rerun is required.

---

## 3. Non-blocking notes

- **L1 — canonical v1 name**: `p6_v5_manifest.json` (7 entries) and `p6_v5_provenance.json` remain under the names cited by the frozen protocol (`PHASE_II_P6_V5_PROTOCOL.md:64`); E31 line 80 correctly calls them historical and points to v2. Add a `superseded_by` marker to the v1 files when convenient.
- **L2 — E31 baseline disclosure**: E31 `:38,65` correctly scopes 50/50 to graph-vs-fused-conv, but does not repeat the 1/50 baseline token divergence; the pinned gate does (`p6_gate_derivation_v5…_pinned.json:43-49`). Adding one sentence to E31 would close the transparency gap.
- **L3 — paper pending**: `submission/paper/main.tex:186` still states the v4 “128-token prefill + 16 greedy tokens” and “128+16 loop 3.843×” with 4.838×. This is expected while v5 is audit-pending, but it must be updated to v5 or explicitly qualified before submission; it is not a v5 artifact defect.
- **L4 — blockers doc citations**: `P6_CROSS_MODEL_RUNTIME_BLOCKERS_20261208.md:27` cites `p6_end_to_end_system.py:128` for the K=V=128 hardcode; the actual line is 129. Line 17 says “`.to(device)`”, while `gdn340m_adapter.py:773` constructs the tensor directly on device. The blockers themselves are concrete and correct.
- **L5 — full-state hash detail**: the full-state artifact stores comparison booleans/rel-L2, not the SHA values or shapes (`p6_full_state_v5…json`), so the 24-layer full-tensor claim remains code-review-dependent; the pinned gate records the artifact hash. This is unchanged from the earlier audit.

---

## 4. Overall

**CONDITIONAL at `7a987bd`; PASS at `b257eff`.** The P6 v5 result, gate, v4 immutability, protocol freeze, seed hygiene, E31 numbers, and documentation are all sound. The sole blocker at `7a987bd` was the v2 hash pinning defect in §2; it is closed at `b257eff` (closure below). No GPU rerun was needed.

**Closure (HEAD `b257eff`)**: H1 closed — `build_p6_v5_manifest_v2.py:23-31` hashes canonical LF-normalized text bytes and records `worktree_sha256`; all 10 `sha256` values match the `git show HEAD:<path>` blobs (builder and provenance included), so fresh-checkout pins reproduce. Final verdict: **PASS**. Non-blocking: the manifest `bytes` fields and `E31_P6_V5_ALIGNED.md:73-78` still show the worktree CRLF form (equal to `worktree_sha256`/worktree size), not the canonical `sha256`.

*Read-only audit. This report is the only repository file written.*
