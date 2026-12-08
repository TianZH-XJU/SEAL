# CA Sign — Phase III WP7 Kestrel

**Role**: CA (code/artifact auditor)  
**Date**: 2026-12-09  
**Snapshot**: `phase-iii-wp6-wp7` at HEAD `4a9421d4ff4df74887760c8261f3181bc2427186`; working tree clean.  
**Mode**: read-only static audit; no GPU replay; only this report written.

**Verdict: SIGN.**

| # | Check | Result |
|---|---|---|
| 1 | WP0 geometry/checkpoint/mapping | **PASS** — `kestrel_wp0_geometry_v2_20261209_034427.json` (canonical `4f67be0c…`, raw `74810558…`) records geometry 24/4/1/256/3072/conv4, `pass=true`, `exit_code=0`; counts `n_source=434`, `n_mapped=434`, `n_drop=0`; `tie_word_embeddings=true`, `tied_copy=true`; sole `TIED_COPY` entry is `lm_head.weight` from `model.embeddings.weight`; config says `use_short_conv=true`. |
| 2 | WP1 canonical prefill + oracle | **PASS** — `kestrel_canonical_prefill_v2_20261209_034535.json` (canonical `23cbbc9a…`): `logits_finite=true`, determinism run-2 hashes equal, all four arms' `combined_state_sha256` = `11f828dc3b4c9f9d191acb553dacba68d87b5e615be04c236b0e41915e3725e8`, `arm_initial_state_match=true`, `pass=true`. Oracle `kestrel_oracle_parity_20261209_034455.json` (canonical `a4b79b38…`): max positional logits rel-L2 **6.259674592001829e-7**, top-1 agree, state max rel-L2 8.1e-7, `pass=true`. |
| 3 | WP2/WP3 preconditions | **PASS** — smoke `ed0ea833…` pass/pointers stable; stress `215298ef…` 200 steps finite + pointer-stable; isolation `67ae2d9e…` C0/C2 exact, pass; full-state WP3 `4275593c…` 5/5 (`summary.all_pass=true`, per-seed `pass=true`), max logits/S/C rel-L2 **0.0**. |
| 4 | Frozen GDN v6 scripts / no relaxation | **PASS** — sidecar `PHASE_III_KESTREL_PROTOCOL.md.sha256` values match current raw bytes: `four_arm=262f6c5fe4f0c8da…`, `full_state=0df1b34917a47e93…`, `gate=d465a80111e934dd…`; normalized hashes `4a84ecf2…` (gate) etc. also match manifest/provenance and the v6 manifest v4 entries. `p8_gdn340m_gate.py:61` enforces `all_pass AND n_seeds==5 AND n_pass==5`; `:48-50` enforces 50 confirmatory seeds; `:58` enforces CI lower > 1.2; no relaxed threshold or Kestrel-specific branch. |
| 5 | Kestrel confirmatory / full-state / gate | **PASS** — `kestrel_confirmatory_50seed_20261209_034848.json` (canonical `bb5bd95c…`, raw `cec00080…`): geometric mean **2.7815637592650497**, 95% bootstrap CI **[2.7481614342654006, 2.8172904501393767]**, median 2.744660 [2.703641, 2.806248]; recomputed geomean from the 50 per-seed ratios is identical. 50 unique seeds 20266402–20266451; **50/50** seeds exact on tokens, 17-hash state chain, and first-logit SHA; **200/200** arm rows `pointer_stable`, `logits_finite`, `all_steps_finite`; `pass=true`, `exit_code=0`. Full-state WP5 `d08634e4…`: 5/5, rel-L2 0.0. Gate `7bcad7c0…`: `SYSTEM_GATE_SUPPORTED`, correctness/full-state/health all true, `ckpt_sha_match=true`. |
| 6 | Manifest v1 | **PASS** — `phase_iii_kestrel_manifest_v1.json` (`f8e84af0…`): 21/21 entries current, independently recomputed canonical hashes **21/21** match and canonical byte counts match; 16 raw `worktree_sha256` fields **16/16** match. Exactly **1 quarantine** (`kestrel_wp0_geometry_20261209_034352.json`, untied-pass first run) and **1 superseded** (`PHASE_III_KESTREL_PROTOCOL_DRAFT.md`). Provenance recomputed from disk: ckpt `9a4ef95877a3c2bf…`, config `69958e3836076866…`, tokenizer `a2699839c243202a…`, all matching WP0/protocol; protocol `42ceefc1…` matches its freeze sidecar. |

**Non-blocking notes.**
- WP0/WP1 artifacts were produced before the protocol-freeze commit and record `branch=phase-iii-gdn340m`, `git_head=212db76` (the Kestrel scripts were then untracked working-tree files). Freeze `e8c4fc0` is 12 s before the WP5 run start; script hashes and the manifest anchor the audited content, so provenance is intact. The WP5 confirmatory/full-state/gate artifacts are post-freeze.
- `triadic-gdn-inference/src/models/gdn340m_adapter.py:237-238` retains a stale reason string on the embeddings entry (“HF tie_word_embeddings=false”); the actual Kestrel mapping report carries `tie_word_embeddings=true` and a correct `TIED_COPY` entry for `lm_head.weight`. Documentation-only, no numeric effect.
- Manifest text hashes are BOM/CRLF-normalized while the gate records raw file hashes; both modes are documented and independently verify. No blocker.
